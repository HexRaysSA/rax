mod alignment;
mod atomic;
mod cluster;
pub use cluster::HexagonCore;
mod copy;
mod debugger;
mod destinations;
mod dma;
mod events;
mod execute;
mod hardware;
mod indexed;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod jit;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use jit::HexagonJitStats;
mod mapping;
mod predicates;
mod transaction;

use std::sync::Arc;

use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::decode::{
    AddrMode, CmpKind, CombineOperand, DecodedInsn, ExtendKind, MemOpKind, MemOpSrc, MemSign,
    MemWidth, PredCond, ShiftKind, SpliceAmount, VLoadMode, decode_duplex, isa_supports_insn,
};
use super::opcode::Opcode;
use crate::config::{Endianness, HexagonIsa};
use crate::devices::comet_timer::CometTimer;
use crate::error::{Error, Result};
use crate::vm::memory::reservations::{self, MemoryDomain, Monitor, Reservation};
use crate::vm::vcpu::{CpuState, HexagonRegisters, VCpu, VcpuExit};

use super::memory_access::external_limit;
#[cfg(test)]
use super::memory_access::{DEBUG_MMIO_BASE, SERIAL_MMIO_BASE};

/// 32-bit register-amount shift (`asl`/`asr`/`lsr`(Rs,Rt)).
///
/// The shift amount is the low 7 bits of `rt` sign-extended to a signed value
/// in `[-64, 63]` (`fSXTN(7,32,RtV)`); a negative amount reverses the shift
/// direction (`fBIDIR_*` macros). The shift is evaluated in 64 bits then
/// truncated, so amounts up to 63 are well defined and saturate to all-zero or
/// all-sign as the spec requires.
fn hex_reg_shift32(val: u32, rt: u32, kind: ShiftKind) -> u32 {
    let raw = rt & 0x7f;
    let shamt = ((raw as i32) << 25) >> 25; // sign-extend bit 6
    let result: i64 = match kind {
        // asl: signed source, left-biased (negative amount -> arithmetic right).
        ShiftKind::Lsl => {
            let s = val as i32 as i64;
            if shamt < 0 {
                (s >> ((-shamt) - 1)) >> 1
            } else {
                s << shamt
            }
        }
        // asr: signed source, right-biased (negative amount -> left).
        ShiftKind::Asr => {
            let s = val as i32 as i64;
            if shamt < 0 {
                (s << ((-shamt) - 1)) << 1
            } else {
                s >> shamt
            }
        }
        // lsr: unsigned source, right-biased (negative amount -> logical left).
        ShiftKind::Lsr => {
            let u = val as u64;
            (if shamt < 0 {
                (u << ((-shamt) - 1)) << 1
            } else {
                u >> shamt
            }) as i64
        }
    };
    result as u32
}

/// Bit-reverse the low 16 bits of `addr`, keeping the upper 16 bits intact
/// (`fbrev`/`fEA_BREVR`). Used by bit-reverse post-increment addressing, where
/// the FFT-style address is `brev(Rx)`.
fn hex_brev(addr: u32) -> u32 {
    let low = (addr & 0xffff) as u16;
    let rev = low.reverse_bits() as u32;
    (addr & 0xffff_0000) | rev
}

/// Hexagon circular-buffer post-increment (`fcirc_add`). `reg` is the current
/// pointer, `incr` the signed byte increment, `m` the modifier register
/// (M0/M1: bits 0..16 are the buffer length, bits 24..27 the K field), and
/// `cs` the circular-start register (CS0/CS1). The pointer wraps within
/// `[start, start+length)`. With `K==0` (the common case) `start` is exactly
/// `cs`; otherwise the start is derived from the masked pointer (matching
/// hardware behavior, which is only well-defined for K==0 / length>=4).
fn hex_circ_add(reg: u32, incr: i32, m: u32, cs: u32) -> u32 {
    let length = m & 0x0001_ffff;
    let k_const = (m >> 24) & 0xf;
    let new_ptr = reg.wrapping_add(incr as u32);
    let (start_addr, end_addr) = if k_const == 0 && length >= 4 {
        (cs, cs.wrapping_add(length))
    } else {
        let mask = (1u32 << (k_const + 2)).wrapping_sub(1);
        let start = reg & !mask;
        (start, start | (length & mask))
    };
    if new_ptr >= end_addr {
        new_ptr.wrapping_sub(length)
    } else if new_ptr < start_addr {
        new_ptr.wrapping_add(length)
    } else {
        new_ptr
    }
}

/// Read the I field of a modifier register (`fREAD_IREG`): an 11-bit signed
/// value packed as `((M & 0xf0000000) >> 21) | ((M >> 17) & 0x7f)`.
fn hex_read_ireg(m: u32) -> i32 {
    let packed = ((m & 0xf000_0000) >> 21) | ((m >> 17) & 0x7f);
    // Sign-extend the 11-bit value.
    ((packed << 21) as i32) >> 21
}

/// An HVX vector's 32 little-endian words as a flat 128-byte array.
fn vec_to_bytes(v: &[u32; 32]) -> [u8; 128] {
    let mut b = [0u8; 128];
    for i in 0..32 {
        b[i * 4..i * 4 + 4].copy_from_slice(&v[i].to_le_bytes());
    }
    b
}

/// Inverse of [`vec_to_bytes`].
fn bytes_to_vec(b: &[u8; 128]) -> [u32; 32] {
    let mut v = [0u32; 32];
    for i in 0..32 {
        v[i] = u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
    }
    v
}

/// Resolve encoded Nt/Ns distances before the store or jump can observe an
/// address writeback. Source registers still read the buffered packet value.
fn resolve_new_value(insn: DecodedInsn, history: &[Option<u8>]) -> Result<DecodedInsn> {
    let Some(field) = super::decode::scalar_new_field(&insn) else {
        return Ok(insn);
    };
    let src = super::decode::scalar_new_source(history, field)
        .ok_or_else(|| Error::Emulator(format!("invalid Hexagon scalar .new field {field:#x}")))?;
    let mut resolved = insn;
    match &mut resolved {
        DecodedInsn::StoreNew {
            addr, width, pred, ..
        } => {
            resolved = DecodedInsn::Store {
                src,
                addr: *addr,
                width: *width,
                pred: *pred,
                src_new: true,
                high_half: false,
            };
        }
        DecodedInsn::Store { src: register, .. } => *register = src,
        DecodedInsn::CompoundCmpJump { src1, .. } => *src1 = src,
        _ => {
            return Err(Error::Emulator(
                "unknown Hexagon scalar .new consumer".into(),
            ));
        }
    }
    Ok(resolved)
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct MmioPending {
    addr: u32,
    dst: u8,
    size: u8,
    signed: bool,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct BranchTarget {
    target: u32,
    is_call: bool,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct PacketState {
    packet_pc: u32,
    pc: u32,
    immext: Option<u32>,
    new_r: [Option<u32>; 32],
    new_p: [Option<u8>; 4],
    branch: Option<BranchTarget>,
    inst_index: usize,
    first_parse: Option<u32>,
    second_parse: Option<u32>,
    pending_duplex: Option<u32>,
    pending_end: bool,
}

impl PacketState {
    fn new(pc: u32) -> Self {
        PacketState {
            packet_pc: pc,
            pc,
            immext: None,
            new_r: [None; 32],
            new_p: [None; 4],
            branch: None,
            inst_index: 0,
            first_parse: None,
            second_parse: None,
            pending_duplex: None,
            pending_end: false,
        }
    }
}

pub struct HexagonVcpu {
    id: u32,
    regs: HexagonRegisters,
    mem: Arc<GuestMemoryMmap>,
    hvm: Option<super::hvm::Hvm>,
    hardware: Option<Box<super::hardware::Hardware>>,
    core: Option<super::HexagonCore>,
    dma: super::HexagonDma,
    halted: bool,
    pending_mmio: Option<MmioPending>,
    pending_packet: Option<PacketState>,
    effects: transaction::PacketEffects,
    debugger: debugger::DebugState,
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    jit: jit::Cache,
    /// Effective USR[29:25] while a control write awaits isync.
    fp_trap_enables: Option<u8>,
    user_packet_count_access: Option<bool>,
    clocks: super::HexagonClockControls,
    // One entry per non-extender instruction, preserved across MMIO.
    packet_producers: Vec<Option<u8>>,
    _isa: HexagonIsa,
    endian: Endianness,
    /// In-flight HVX vector writes for the current packet (committed at packet
    /// end so vector reads observe old values, matching VLIW semantics).
    new_v: [Option<[u32; 32]>; 32],
    new_q: [Option<[u32; 4]>; 4],
    /// Forwarded inputs from a temporary assignment or vector load. Ordinary
    /// V operands use these for this packet only. No implicit writeback.
    new_v_tmp: [Option<[u32; 32]>; 32],
    /// Per-packet HVX gather scratch (`vtmp`, qemu `tmp_VRegs[0]`): the result of
    /// the packet's `vgather`, consumed by the paired `vmem(Rs+#k)=vtmp.new`
    /// store. A packet has at most one gather. Cleared each packet.
    ///
    /// `(data, valid)`: byte `b` of `data` is meaningful only where `valid[b]`.
    /// On hardware the gather temp is initialised from the destination memory and
    /// only in-range / predicate-on lanes are overwritten; the paired store thus
    /// writes only the `valid` bytes, leaving the rest of the destination intact.
    gather_tmp: Option<([u8; 128], [bool; 128])>,
    /// The one register selected by the packet's slot-0 vector .new store.
    /// Preflight resolves it before scalar MMIO can suspend the packet.
    vector_store_source: Option<u8>,
    /// Physical byte-range monitor. Every tracked writer to the same
    /// backing allocation can invalidate the LL, including aliased mappings.
    monitor: Monitor,
    domain: Arc<MemoryDomain>,
    /// Packets committed, reported as the vCPU instruction count.
    packets: u64,
    checkpoint_publication: Option<PendingPublication>,
    /// Asynchronous wakeup/exit-request handle shared with VMM / HVM cluster.
    kick: Arc<crate::vm::sync::VcpuKick>,
    /// Optional multi-VP HVM cluster shared across Hexagon VPs in SMP mode.
    hvm_cluster: Option<Arc<super::hvm::cluster::HvmCluster>>,
}

struct PendingPublication {
    completed: Arc<std::sync::atomic::AtomicBool>,
    physical: Option<Reservation>,
}

impl HexagonVcpu {
    pub fn new(id: u32, mem: Arc<GuestMemoryMmap>, isa: HexagonIsa, endian: Endianness) -> Self {
        let domain = MemoryDomain::for_memory(&mem);
        HexagonVcpu {
            id,
            regs: HexagonRegisters::default(),
            mem,
            hvm: None,
            hardware: None,
            core: None,
            dma: Default::default(),
            halted: false,
            pending_mmio: None,
            pending_packet: None,
            effects: Default::default(),
            debugger: Default::default(),
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            jit: Default::default(),
            fp_trap_enables: None,
            user_packet_count_access: None,
            clocks: Default::default(),
            packet_producers: Vec::new(),
            _isa: isa,
            endian,
            new_v: [None; 32],
            new_q: [None; 4],
            new_v_tmp: [None; 32],
            gather_tmp: None,
            vector_store_source: None,
            monitor: domain.register_exact(),
            domain,
            packets: 0,
            checkpoint_publication: None,
            kick: Arc::new(crate::vm::sync::VcpuKick::new()),
            hvm_cluster: None,
        }
    }

    /// Return the asynchronous wakeup handle for this Hexagon VP.
    pub fn kick_handle(&self) -> Arc<crate::vm::sync::VcpuKick> {
        self.kick.clone()
    }

    /// Attach a shared multi-VP HVM cluster to this Hexagon VP and bind its kick handle.
    pub fn attach_hvm_cluster(&mut self, cluster: Arc<super::hvm::cluster::HvmCluster>) {
        if let Some(kick) = cluster.kick_for(self.id) {
            self.kick = kick;
        }
        if let Some(hvm) = &mut self.hvm {
            hvm.attach_cluster(self.id, cluster.clone());
        }
        self.hvm_cluster = Some(cluster);
    }

    // Scalar helpers take issued logical addresses. Effective-address
    // calculation, writeback and alignment checking use virtual addresses.
    fn read_u8(&self, addr: u64) -> Result<u8> {
        let mut buf = [0u8; 1];
        self.read_packet_data(addr, &mut buf)?;
        Ok(buf[0])
    }

    fn read_u16(&self, addr: u64) -> Result<u16> {
        let mut buf = [0u8; 2];
        self.read_packet_data(addr, &mut buf)?;
        Ok(match self.endian {
            Endianness::Little => u16::from_le_bytes(buf),
            Endianness::Big => u16::from_be_bytes(buf),
        })
    }

    fn read_u32(&self, addr: u64) -> Result<u32> {
        let mut buf = [0u8; 4];
        if let Some(vm) = &self.hvm
            && CometTimer::word(addr as u32)
        {
            buf = self.packet_timer(vm.time.timer).read(addr as u32);
        } else if let Some(hw) = self.issued_hardware().filter(|hw| hw.device_word(addr)) {
            buf = self.packet_device_read(hw, addr).to_le_bytes();
        } else {
            self.read_packet_data(addr, &mut buf)?;
        }
        Ok(match self.endian {
            Endianness::Little => u32::from_le_bytes(buf),
            Endianness::Big => u32::from_be_bytes(buf),
        })
    }

    fn read_u64(&self, addr: u64) -> Result<u64> {
        let mut buf = [0u8; 8];
        self.read_packet_data(addr, &mut buf)?;
        Ok(match self.endian {
            Endianness::Little => u64::from_le_bytes(buf),
            Endianness::Big => u64::from_be_bytes(buf),
        })
    }

    fn write_u8(&self, addr: u64, value: u8) -> Result<()> {
        self.write_packet_memory(addr, &[value])?;
        Ok(())
    }

    fn write_u16(&self, addr: u64, value: u16) -> Result<()> {
        let bytes = match self.endian {
            Endianness::Little => value.to_le_bytes(),
            Endianness::Big => value.to_be_bytes(),
        };
        self.write_packet_memory(addr, &bytes)?;
        Ok(())
    }

    fn write_u32(&self, addr: u64, value: u32) -> Result<()> {
        let bytes = match self.endian {
            Endianness::Little => value.to_le_bytes(),
            Endianness::Big => value.to_be_bytes(),
        };
        if (self.hvm.is_some() && CometTimer::word(addr as u32))
            || self
                .issued_hardware()
                .is_some_and(|hw| hw.device_word(addr))
        {
            self.stage_device(addr as u32, bytes);
        } else {
            self.write_packet_memory(addr, &bytes)?;
        }
        Ok(())
    }

    fn write_u64(&self, addr: u64, value: u64) -> Result<()> {
        let bytes = match self.endian {
            Endianness::Little => value.to_le_bytes(),
            Endianness::Big => value.to_be_bytes(),
        };
        self.write_packet_memory(addr, &bytes)?;
        Ok(())
    }

    /// Read a 128-byte HVX vector from memory as 32 little-endian words. HVX
    /// vmem is byte-transparent (the vector's byte order is memory order), so
    /// the words use the same LE packing as the `v[]` register storage.
    fn read_vec(&self, addr: u32) -> Result<[u32; 32]> {
        let mut buf = [0u8; 128];
        self.read_virtual(addr, &mut buf, true)?;
        let mut v = [0u32; 32];
        for i in 0..32 {
            v[i] = u32::from_le_bytes([buf[i * 4], buf[i * 4 + 1], buf[i * 4 + 2], buf[i * 4 + 3]]);
        }
        Ok(v)
    }

    fn fetch_word(&mut self, pc: u32) -> Result<u32> {
        if pc & 3 != 0 {
            return Err(Error::AlignmentFault {
                pc: pc as u64,
                address: pc as u64,
                alignment: 4,
                access: crate::error::MemoryAccessKind::Fetch,
            });
        }
        if self.hardware.is_some() {
            return self.fetch_hardware_word(pc);
        }
        // Instruction words belong to the packet-entry image even when a
        // pending store overlaps a later word of this same packet.
        let mut bytes = [0; 4];
        let logical = self.logical_address(pc, crate::error::MemoryAccessKind::Fetch)?;
        self.read_packet_ram(logical, &mut bytes)?;
        Ok(match self.endian {
            Endianness::Little => u32::from_le_bytes(bytes),
            Endianness::Big => u32::from_be_bytes(bytes),
        })
    }

    fn ensure_isa_supports(
        &self,
        word: u32,
        insn: &DecodedInsn,
        opcode: Option<Opcode>,
    ) -> Result<()> {
        if isa_supports_insn(self._isa, insn, opcode) {
            return Ok(());
        }
        Err(Error::Emulator(format!(
            "hexagon instruction 0x{word:08x} not supported by ISA {:?}",
            self._isa
        )))
    }

    fn is_mmio(addr: u64) -> bool {
        external_limit(addr).is_none()
    }

    fn set_pc(&mut self, pc: u32) {
        self.regs.set_pc(pc);
    }

    /// USR.LPCFG (bits 9:8): software-pipelined loop config. Counts the number of
    /// loop iterations remaining before the pipeline predicate (P3) is set.
    fn get_lpcfg(&self) -> u32 {
        (self.regs.c[8] >> 8) & 0x3
    }

    fn set_lpcfg(&mut self, value: u32) {
        self.regs.c[8] = (self.regs.c[8] & !(0x3 << 8)) | ((value & 0x3) << 8);
    }

    fn load_mem(&self, addr: u64, width: MemWidth, sign: MemSign) -> Result<u32> {
        match width {
            MemWidth::Byte => {
                let val = self.read_u8(addr)?;
                Ok(match sign {
                    MemSign::Signed => (val as i8 as i32) as u32,
                    MemSign::Unsigned => val as u32,
                })
            }
            MemWidth::Half => {
                let val = self.read_u16(addr)?;
                Ok(match sign {
                    MemSign::Signed => (val as i16 as i32) as u32,
                    MemSign::Unsigned => val as u32,
                })
            }
            MemWidth::Word => self.read_u32(addr),
            MemWidth::Double => Err(Error::Emulator(
                "doubleword load not supported yet".to_string(),
            )),
        }
    }

    fn store_mem(&self, addr: u64, width: MemWidth, value: u32) -> Result<()> {
        match width {
            MemWidth::Byte => self.write_u8(addr, value as u8),
            MemWidth::Half => self.write_u16(addr, value as u16),
            MemWidth::Word => self.write_u32(addr, value),
            MemWidth::Double => Err(Error::Emulator(
                "doubleword store not supported yet".to_string(),
            )),
        }
    }

    fn commit_packet(&mut self, new_r: &[Option<u32>; 32], new_p: &[Option<u8>; 4]) {
        for (idx, val) in new_r.iter().enumerate() {
            if let Some(value) = val {
                self.regs.r[idx] = *value;
            }
        }
        for (idx, val) in new_p.iter().enumerate() {
            if let Some(value) = val {
                self.regs.set_predicate(idx, *value);
            }
        }
        // Commit in-flight HVX vector / vector-predicate writes. `.tmp` loads
        // (new_v_tmp) are scratch: discard them without writing the register file.
        // A shared core needs the exact write set until device acknowledgement,
        // including writes that reproduce the packet-entry value. discard_packet
        // clears the buffers after publication.
        for idx in 0..32 {
            if let Some(value) = self.new_v[idx] {
                self.regs.v[idx] = value;
                if self.core.is_none() {
                    self.new_v[idx] = None;
                }
            }
            self.new_v_tmp[idx] = None;
        }
        for idx in 0..4 {
            if let Some(value) = self.new_q[idx] {
                self.regs.q[idx] = value;
                if self.core.is_none() {
                    self.new_q[idx] = None;
                }
            }
        }
    }

    fn eval_pred(&self, cond: PredCond, new_p: &[Option<u8>; 4]) -> bool {
        let val = if cond.pred_new {
            new_p[cond.pred as usize].unwrap_or(self.old_regs().p[cond.pred as usize])
        } else {
            self.old_regs().p[cond.pred as usize]
        };
        // Conditional execution tests only the least-significant bit.
        let lsb = val & 1 != 0;
        if cond.sense { lsb } else { !lsb }
    }

    fn read_reg_with_new(&self, reg: u8, new_r: &[Option<u32>; 32]) -> u32 {
        new_r[reg as usize].unwrap_or(self.regs.r[reg as usize])
    }

    /// Modifier register value for `modsel` (0 -> M0/C6, 1 -> M1/C7).
    fn modifier(&self, modsel: u8) -> u32 {
        self.old_regs().control(if modsel & 1 == 0 { 6 } else { 7 })
    }

    /// Circular-start register for `modsel` (0 -> CS0/C12, 1 -> CS1/C13).
    fn circ_start(&self, modsel: u8) -> u32 {
        self.old_regs()
            .control(if modsel & 1 == 0 { 12 } else { 13 })
    }

    /// Resolve a load/store `AddrMode` to `(effective_addr, base_update)`,
    /// where `base_update` is the post-increment write-back `(reg, value)`.
    fn resolve_addr(&self, addr: AddrMode) -> (u32, Option<(u8, u32)>) {
        match addr {
            AddrMode::Offset { base, offset } => {
                let base_val = self.regs.r[base as usize];
                (base_val.wrapping_add(offset as u32), None)
            }
            AddrMode::PostIncImm { base, offset } => {
                let base_val = self.regs.r[base as usize];
                let new_base = base_val.wrapping_add(offset as u32);
                (base_val, Some((base, new_base)))
            }
            AddrMode::GpOffset { offset } => {
                let gp = self.old_regs().control(11);
                (gp.wrapping_add(offset as u32), None)
            }
            AddrMode::Abs { addr } => (addr, None),
            AddrMode::PostIncReg { base, modsel } => {
                let base_val = self.regs.r[base as usize];
                let new_base = base_val.wrapping_add(self.modifier(modsel));
                (base_val, Some((base, new_base)))
            }
            AddrMode::PostIncBrev { base, modsel } => {
                let base_val = self.regs.r[base as usize];
                let ea = hex_brev(base_val);
                let new_base = base_val.wrapping_add(self.modifier(modsel));
                (ea, Some((base, new_base)))
            }
            AddrMode::PostIncCircImm { base, modsel, incr } => {
                let base_val = self.regs.r[base as usize];
                let new_base = hex_circ_add(
                    base_val,
                    incr,
                    self.modifier(modsel),
                    self.circ_start(modsel),
                );
                (base_val, Some((base, new_base)))
            }
            AddrMode::PostIncCircReg {
                base,
                modsel,
                shift,
            } => {
                let base_val = self.regs.r[base as usize];
                let m = self.modifier(modsel);
                let incr = hex_read_ireg(m).wrapping_shl(shift as u32);
                let new_base = hex_circ_add(base_val, incr, m, self.circ_start(modsel));
                (base_val, Some((base, new_base)))
            }
            AddrMode::RegScaled { base, index, shift } => {
                let base_val = self.regs.r[base as usize];
                let idx = self.regs.r[index as usize].wrapping_shl(shift as u32);
                (base_val.wrapping_add(idx), None)
            }
            // `memX(Re=##U6)`: EA is the absolute address; the address register
            // Re is also written with that same absolute (a base "update").
            AddrMode::AbsSet { areg, addr } => (addr, Some((areg, addr))),
            // `memX(Ru<<#u2+##U6)`: EA = abs + (Ru << shift); no register update.
            AddrMode::IndexAbs { index, shift, addr } => {
                let idx = self.regs.r[index as usize].wrapping_shl(shift as u32);
                (addr.wrapping_add(idx), None)
            }
        }
    }

    // The pair is validated before taking any branch. In encoded order the
    // first taken jump wins, including its call/link side effect (V68 §8.7).
    fn set_branch(&self, branch: &mut Option<BranchTarget>, target: u32, is_call: bool) {
        branch.get_or_insert(BranchTarget { target, is_call });
    }

    fn semantic_inputs<'a>(
        &'a self,
        immext: Option<u32>,
        new_r: &'a mut [Option<u32>; 32],
        new_p: &'a mut [Option<u8>; 4],
    ) -> super::semantics::SemCtx<'a> {
        super::semantics::SemCtx {
            isa: self._isa,
            regs: self.effects.initial.as_deref().unwrap_or(&self.regs),
            new_r: &mut *new_r,
            new_p: &mut *new_p,
            vnew: &self.new_v,
            vtmp: &self.new_v_tmp,
            v_writes: Vec::new(),
            q_writes: Vec::new(),
            invalid_hvx_access: std::cell::Cell::new(false),
            immext,
            usr_or: 0,
        }
    }

    /// Execute an admitted generated opcode with its original operand fields.
    /// Returns `Ok(true)` if a handler ran, `Ok(false)` if the opcode is not yet
    /// modelled there (caller treats it as a genuine decode failure).
    fn try_sem(
        &mut self,
        dop: &super::opcode::DecodedOp,
        immext: Option<u32>,
        new_r: &mut [Option<u32>; 32],
        new_p: &mut [Option<u8>; 4],
    ) -> Result<bool> {
        super::decode::check_opcode(dop, self._isa)
            .map_err(|why| Error::Emulator(format!("Hexagon {why} on {:?}", self._isa)))?;
        let mut floating_point = false;
        let (usr_or, v_writes, q_writes) = {
            let mut ctx = self.semantic_inputs(immext, new_r, new_p);
            if !super::semantics::dispatch(dop, &mut ctx, &mut floating_point) {
                if ctx.invalid_hvx_access() {
                    return Err(Error::Emulator(format!(
                        "invalid HVX register operand for {:?}",
                        dop.opcode
                    )));
                }
                return Ok(false);
            }
            (ctx.usr_or, ctx.v_writes, ctx.q_writes)
        };
        if dop.opcode == Opcode::Y2_icinva {
            let Some(rs) = dop.field(b's') else {
                return Ok(false);
            };
            let address = self.old_regs().r[rs.value as usize];
            self.effects.cache = self.instruction_invalidation(address)?;
        }
        self.effects.floating_point |= floating_point;
        self.effects.isync |= dop.opcode == Opcode::Y2_isync;
        if let Some((i, _)) = v_writes
            .iter()
            .find(|(i, _)| (*i as usize) >= self.new_v.len())
        {
            return Err(Error::Emulator(format!(
                "invalid HVX vector register write V{i}"
            )));
        }
        if let Some((i, _)) = q_writes
            .iter()
            .find(|(i, _)| (*i as usize) >= self.new_q.len())
        {
            return Err(Error::Emulator(format!(
                "invalid HVX predicate register write Q{i}"
            )));
        }
        for (i, val) in v_writes {
            self.new_v[i as usize] = Some(val);
        }
        for (i, val) in q_writes {
            self.new_q[i as usize] = Some(val);
        }
        if usr_or != 0 {
            self.regs.c[8] |= usr_or;
        }
        Ok(true)
    }

    fn finish_packet(
        &mut self,
        pc: u32,
        packet_pc: u32,
        new_r: [Option<u32>; 32],
        new_p: [Option<u8>; 4],
        branch: Option<BranchTarget>,
        first_parse: Option<u32>,
        second_parse: Option<u32>,
    ) {
        self.commit_packet(&new_r, &new_p);
        let packet_end = pc;

        let (loop0_end, loop1_end) = super::decode::loop_ends(first_parse, second_parse);

        // Software-pipelined loop predicate (P3) maintenance: at every `endloop0`
        // (and the loop0 half of `endloop01`), if USR.LPCFG is non-zero then
        // when it reaches 1 P3 is set to 0xff, after which LPCFG is decremented.
        // This runs regardless of whether the back-edge is taken (`sp*loop0`
        // presets P3=0 at setup; the kernel predicate goes true on the final
        // prologue iterations).
        if loop0_end {
            let lpcfg = self.get_lpcfg();
            if lpcfg != 0 {
                if lpcfg == 1 {
                    self.regs.set_predicate(3, 0xff);
                }
                self.set_lpcfg(lpcfg - 1);
            }
        }

        if let Some(branch) = branch {
            if branch.is_call {
                self.regs.r[31] = packet_end;
            }
            self.set_pc(branch.target);
        } else if loop0_end && self.regs.c[1] > 1 {
            self.regs.c[1] = self.regs.c[1].wrapping_sub(1);
            self.set_pc(self.regs.c[0]);
        } else if loop1_end && self.regs.c[3] > 1 {
            self.regs.c[3] = self.regs.c[3].wrapping_sub(1);
            self.set_pc(self.regs.c[2]);
        } else {
            self.set_pc(packet_end);
        }
    }

    fn save_packet_state(
        &mut self,
        packet_pc: u32,
        pc: u32,
        immext: Option<u32>,
        new_r: [Option<u32>; 32],
        new_p: [Option<u8>; 4],
        branch: Option<BranchTarget>,
        inst_index: usize,
        first_parse: Option<u32>,
        second_parse: Option<u32>,
        pending_duplex: Option<u32>,
        pending_end: bool,
    ) {
        self.pending_packet = Some(PacketState {
            packet_pc,
            pc,
            immext,
            new_r,
            new_p,
            branch,
            inst_index,
            first_parse,
            second_parse,
            pending_duplex,
            pending_end,
        });
        self.set_pc(pc);
    }

    fn step_packet(&mut self) -> Result<Option<VcpuExit>> {
        let resuming = self.pending_packet.is_some();
        let mut state = self
            .pending_packet
            .take()
            .unwrap_or_else(|| PacketState::new(self.regs.pc()));
        // Execute the exact word image whose order and resource constraints
        // were admitted. A second fetch could pick up a different operation.
        let mut admitted_words = self.effects.admitted_words;
        // Fresh packet: clear the in-flight HVX vector write buffers (they
        // persist across an MMIO suspend/resume of the same packet).
        if !resuming {
            self.packet_producers.clear();
            self.new_v = [None; 32];
            self.new_q = [None; 4];
            self.new_v_tmp = [None; 32];
            self.gather_tmp = None;
            self.vector_store_source = None;
            // Forwarded reads issue once, after admission. The value is
            // also retained if an intervening scalar slot suspends on MMIO.
            let mut vector_inputs = Vec::new();
            let mut scan_pc = state.pc;
            let mut rules = super::decode::PacketRules::default();
            let mut claims = destinations::PacketClaims::default();
            let mut forwarded = predicates::Forwarding::default();
            let mut extension = None;
            for entry in &mut admitted_words {
                let w = self.fetch_word(scan_pc)?;
                *entry = Some(w);
                let pb = (w >> 14) & 0x3;
                let illegal = || {
                    self.invalid_packet(
                        state.packet_pc,
                        format!("invalid Hexagon packet at {:#010x}", state.packet_pc),
                    )
                };
                if !rules.word(w) {
                    return Err(illegal());
                }
                if pb == 0 {
                    let (high, low) = super::decode::decode_duplex_extended(
                        w, self._isa, extension,
                    )
                    .ok_or_else(|| {
                        self.invalid_packet(
                            state.packet_pc,
                            format!("invalid Hexagon duplex at {scan_pc:#010x}"),
                        )
                    })?;
                    if !rules.accept(&high.insn, high.opcode, self._isa)
                        || !rules.accept(&low.insn, low.opcode, self._isa)
                    {
                        return Err(illegal());
                    }
                    forwarded.observe(&high.insn, extension);
                    forwarded.observe(&low.insn, None);
                    claims.record(self, &high.insn);
                    claims.record(self, &low.insn);
                    scan_pc = scan_pc.wrapping_add(4);
                    break;
                }
                let prefix = extension.take();
                let (decoded, _) =
                    super::decode::packet_word(w, prefix, self._isa).map_err(|why| {
                        self.invalid_packet(
                            state.packet_pc,
                            format!("Hexagon {why} on {:?} at {scan_pc:#010x}", self._isa),
                        )
                    })?;
                let insn = decoded.insn;
                if self.hvm.is_some() && matches!(insn, DecodedInsn::Unknown(_)) {
                    return Err(illegal());
                }
                if !rules.accept(&insn, decoded.opcode, self._isa) {
                    return Err(illegal());
                }
                if scan_pc != state.packet_pc || pb != 0b11 {
                    forwarded.observe(&insn, prefix);
                    claims.record(self, &insn);
                }
                match insn {
                    DecodedInsn::ImmExt { value } => extension = Some(value),
                    DecodedInsn::VTemp { dst, low, high } => {
                        // Read both sources from the entry file, even for
                        // crossed pairs and consumers earlier in memory.
                        self.new_v_tmp[dst as usize] = Some(self.regs.v[low as usize]);
                        if let Some(high) = high {
                            self.new_v_tmp[(dst ^ 1) as usize] = Some(self.regs.v[high as usize]);
                        }
                    }
                    DecodedInsn::VLoad {
                        dst,
                        base,
                        offset,
                        aligned,
                        pred,
                        mode: VLoadMode::Temporary | VLoadMode::Current,
                        ..
                    } => {
                        if pred.is_none_or(|p| self.eval_pred(p, &[None; 4])) {
                            let mut ea = self.regs.r[base as usize].wrapping_add(offset as u32);
                            if aligned {
                                ea &= !127;
                            }
                            vector_inputs.push((dst, ea));
                        }
                    }
                    _ => {}
                }
                scan_pc = scan_pc.wrapping_add(4);
                if pb == 0b11 {
                    break;
                }
            }
            if !admitted_words
                .iter()
                .flatten()
                .any(|w| matches!((w >> 14) & 3, 0 | 3))
            {
                return Err(
                    self.invalid_packet(self.regs.pc(), "Hexagon packet exceeds four words".into())
                );
            }
            if let Some(error) = rules.predicate_error() {
                return Err(self.invalid_packet(
                    state.packet_pc,
                    format!(
                        "invalid Hexagon packet at {:#010x}: {}",
                        state.packet_pc,
                        error.diagnostic()
                    ),
                ));
            }
            if !rules.valid_histogram() {
                return Err(
                    self.invalid_packet(self.regs.pc(), "invalid HVX histogram packet".into())
                );
            }
            if matches!(
                rules.machine,
                Some(super::decode::SystemOperation::MemoryCopy { .. })
            ) && !self.hardware().is_some_and(|hw| hw.vtcm_range().is_some())
            {
                return Ok(Some(VcpuExit::Exception(0x15)));
            }
            // V69 PRM Table 8-15. Check XE after structural validation,
            // before privilege, multiple writes and speculative VMEM reads.
            if rules.uses_hvx() && self.hardware().is_some_and(|hw| !hw.hvx_enabled()) {
                return Ok(Some(VcpuExit::Exception(0x16)));
            }
            // Table 8-15. An invalid packet takes priority. A valid
            // supervisor access faults before write conflicts, speculative
            // vector inputs or any memory operation in another slot.
            if (rules.rte && !self.hardware().is_some_and(|hw| hw.monitor()))
                || rules.machine.is_some_and(|op| !self.admit_system(op))
                || rules
                    .supervisor
                    .is_some_and(|access| !self.admit_supervisor(access))
            {
                return Ok(Some(VcpuExit::Exception(
                    super::decode::SUPERVISOR_PRIVILEGE,
                )));
            }
            if let Some(super::decode::SystemOperation::Dma(op)) = rules.machine {
                if let Some(exit) = self.prepare_dma(op.command)? {
                    return Ok(Some(exit));
                }
                if self.effects.dma_retry {
                    return Ok(None);
                }
            }
            self.effects.rte = rules.rte;
            if let Some(super::decode::SystemOperation::Tlb(op)) = rules.machine
                && self
                    .hardware
                    .as_deref_mut()
                    .is_some_and(|hw| hw.queue_lock(op.command))
            {
                return Ok(Some(VcpuExit::Hlt));
            }
            if let Some(transfer) = rules.guest {
                let permission = if let Some(hw) = self.hardware() {
                    hw.check_guest_register(transfer.guest)
                } else if let Some(vm) = &self.hvm {
                    vm.check_guest_register(transfer.guest)
                } else {
                    Err(super::hardware::GUEST_PRIVILEGE)
                };
                if let Err(cause) = permission {
                    return Ok(Some(VcpuExit::Exception(cause)));
                }
            }
            self.effects.admitted_words = admitted_words;
            if claims.conflict || rules.vector_write_conflict(&self.regs.p) {
                return Ok(Some(VcpuExit::Exception(
                    super::decode::MULTIPLE_REGISTER_WRITES,
                )));
            }
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            if let Some(outcome) = self.try_native(state.packet_pc, &admitted_words, &rules)? {
                if let crate::smir::lower::cross::hexagon::Outcome::Exception(cause) = outcome {
                    return Ok(Some(VcpuExit::Exception(cause)));
                }
                self.effects.floating_point = rules.has_fp_operation();
                // The native leaf has selected the next packet PC and link.
                // HVM time, counters, FP traps and debugger exits still
                // retire exactly once in the normal packet transaction.
                return Ok(None);
            }
            forwarded.resolve(self, &mut state)?;
            self.effects.paired_gather =
                rules.vector_source() == Some(super::decode::VectorSource::Gather);
            if let Some(super::decode::VectorSource::Register(reg)) = rules.vector_source() {
                self.vector_store_source = Some(reg);
            }
            for (dst, ea) in vector_inputs {
                self.new_v_tmp[dst as usize] = Some(self.read_vec(ea)?);
            }
        }

        let mut pc = state.pc;
        let packet_pc = state.packet_pc;
        let mut immext = state.immext;
        let mut new_r = state.new_r;
        let mut new_p = state.new_p;
        let mut branch = state.branch;
        let mut inst_index = state.inst_index;
        let mut first_parse = state.first_parse;
        let mut second_parse = state.second_parse;
        let mut pending_duplex = state.pending_duplex;
        let mut pending_end = state.pending_end;

        loop {
            if let Some(word) = pending_duplex.take() {
                // Retain the original word across a pause: guest code may have
                // changed since slot 1 ran, and decoded enums are derived state.
                let (_, sub) = decode_duplex(word, self._isa).ok_or_else(|| {
                    Error::Emulator("invalid retained Hexagon duplex word".into())
                })?;
                self.ensure_isa_supports(word, &sub.insn, sub.opcode)?;
                if let Some(exit) = self.execute_aligned_insn(
                    sub.insn,
                    packet_pc,
                    None,
                    &mut new_r,
                    &mut new_p,
                    &mut branch,
                )? {
                    if matches!(exit, VcpuExit::Shutdown) {
                        self.finish_packet(
                            pc,
                            packet_pc,
                            new_r,
                            new_p,
                            branch,
                            first_parse,
                            second_parse,
                        );
                        return Ok(Some(exit));
                    }

                    self.save_packet_state(
                        packet_pc,
                        pc,
                        immext,
                        new_r,
                        new_p,
                        branch,
                        inst_index,
                        first_parse,
                        second_parse,
                        None,
                        pending_end,
                    );
                    return Ok(Some(exit));
                }

                if pending_end {
                    self.finish_packet(
                        pc,
                        packet_pc,
                        new_r,
                        new_p,
                        branch,
                        first_parse,
                        second_parse,
                    );
                    return Ok(None);
                }

                continue;
            }

            if pending_end {
                break;
            }
            if inst_index >= 4 {
                return Err(
                    self.invalid_packet(self.regs.pc(), "Hexagon packet exceeds four words".into())
                );
            }
            let word = admitted_words[inst_index]
                .ok_or_else(|| Error::Emulator("missing admitted Hexagon packet word".into()))?;
            let parse = (word >> 14) & 0x3;

            if inst_index == 0 {
                first_parse = Some(parse);
            } else if inst_index == 1 {
                second_parse = Some(parse);
            }
            inst_index += 1;

            if parse == 0 {
                let (slot1, slot0) =
                    super::decode::decode_duplex_extended(word, self._isa, immext.take())
                        .ok_or_else(|| {
                            Error::Emulator(format!(
                                "unknown duplex instruction 0x{word:08x} at pc=0x{pc:08x}"
                            ))
                        })?;
                self.ensure_isa_supports(word, &slot1.insn, slot1.opcode)?;
                self.ensure_isa_supports(word, &slot0.insn, slot0.opcode)?;

                if let Some(exit) = self.execute_aligned_insn(
                    slot1.insn,
                    packet_pc,
                    None,
                    &mut new_r,
                    &mut new_p,
                    &mut branch,
                )? {
                    if matches!(exit, VcpuExit::Shutdown) {
                        self.finish_packet(
                            pc.wrapping_add(4),
                            packet_pc,
                            new_r,
                            new_p,
                            branch,
                            first_parse,
                            second_parse,
                        );
                        return Ok(Some(exit));
                    }

                    pc = pc.wrapping_add(4);
                    pending_end = true;
                    pending_duplex = Some(word);
                    self.save_packet_state(
                        packet_pc,
                        pc,
                        immext,
                        new_r,
                        new_p,
                        branch,
                        inst_index,
                        first_parse,
                        second_parse,
                        pending_duplex,
                        pending_end,
                    );
                    return Ok(Some(exit));
                }

                if let Some(exit) = self.execute_aligned_insn(
                    slot0.insn,
                    packet_pc,
                    None,
                    &mut new_r,
                    &mut new_p,
                    &mut branch,
                )? {
                    if matches!(exit, VcpuExit::Shutdown) {
                        self.finish_packet(
                            pc.wrapping_add(4),
                            packet_pc,
                            new_r,
                            new_p,
                            branch,
                            first_parse,
                            second_parse,
                        );
                        return Ok(Some(exit));
                    }

                    pc = pc.wrapping_add(4);
                    pending_end = true;
                    self.save_packet_state(
                        packet_pc,
                        pc,
                        immext,
                        new_r,
                        new_p,
                        branch,
                        inst_index,
                        first_parse,
                        second_parse,
                        None,
                        pending_end,
                    );
                    return Ok(Some(exit));
                }

                pc = pc.wrapping_add(4);
                pending_end = true;
                break;
            }

            let cur_immext = immext;
            let (decoded, result_gpr) = super::decode::packet_word(word, immext, self._isa)
                .map_err(|why| {
                    Error::Emulator(format!("Hexagon {why} on {:?} at {pc:#010x}", self._isa))
                })?;
            immext = None;
            self.ensure_isa_supports(word, &decoded.insn, decoded.opcode)?;

            match decoded.insn {
                DecodedInsn::ImmExt { value } => {
                    // Admission guarantees a following consumer.
                    immext = Some(value);
                    pc = pc.wrapping_add(4);
                    continue;
                }
                insn => {
                    if (resuming || parse != 3)
                        && matches!(
                            insn,
                            DecodedInsn::LoadLocked { .. }
                                | DecodedInsn::StoreCond {
                                    success_pred: Some(_),
                                    ..
                                }
                        )
                    {
                        return Err(Error::Emulator(
                            "invalid suspended or nonterminal locked access".into(),
                        ));
                    }
                    let insn = resolve_new_value(insn, &self.packet_producers)?;
                    // Capture the data destination before execution. Predicate
                    // cancellation cannot change Nt distances, and an MMIO resume
                    // must not record a pending load twice.
                    self.packet_producers.push(result_gpr);
                    if let Some(exit) = self.execute_aligned_insn(
                        insn,
                        packet_pc,
                        cur_immext,
                        &mut new_r,
                        &mut new_p,
                        &mut branch,
                    )? {
                        if matches!(exit, VcpuExit::Shutdown) {
                            self.finish_packet(
                                pc.wrapping_add(4),
                                packet_pc,
                                new_r,
                                new_p,
                                branch,
                                first_parse,
                                second_parse,
                            );
                            return Ok(Some(exit));
                        }

                        pc = pc.wrapping_add(4);
                        pending_end = parse == 0x3;
                        self.save_packet_state(
                            packet_pc,
                            pc,
                            immext,
                            new_r,
                            new_p,
                            branch,
                            inst_index,
                            first_parse,
                            second_parse,
                            None,
                            pending_end,
                        );
                        return Ok(Some(exit));
                    }
                }
            }

            pc = pc.wrapping_add(4);
            if parse == 0x3 {
                break;
            }
        }

        self.finish_packet(
            pc,
            packet_pc,
            new_r,
            new_p,
            branch,
            first_parse,
            second_parse,
        );
        Ok(None)
    }
}

#[path = "cpu_vcpu.rs"]
mod vcpu_impl;
