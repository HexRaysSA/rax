//! Hexagon vCPU state, packet stepping and commit.

mod cluster;
mod debugger;
mod decoded;
mod dma;
mod hardware;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod image;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod regions;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod services;
mod transaction;
mod vcpu;

pub use cluster::HexagonCore;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) use image::StateImage;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) use services::Service;

use std::sync::Arc;

use vm_memory::GuestMemoryMmap;

use crate::HexagonPrivilege;
use crate::decode::{self, DecodedInsn, VLoadMode, decode_duplex, isa_supports_insn};
use crate::execute::{Forwarding, PacketClaims};
use crate::hvm::mmu::AddressSpace;
use crate::opcode::Opcode;
use rax_contracts::{StopRanges, VCpu, VcpuExit};
use rax_core::attempt::{AttemptLog, Domain, Tables};
use rax_core::error::{Error, Result};
use rax_core::guest::{Endianness, HexagonIsa};
use rax_memory::reservations::{MemoryDomain, Monitor, Reservation};
use rax_state::snapshot::{CpuState, HexagonRegisters};

/// Resolve encoded Nt/Ns distances before the store or jump can observe an
/// address writeback. Source registers still read the buffered packet value.
fn resolve_new_value(insn: DecodedInsn, history: &[Option<u8>]) -> Result<DecodedInsn> {
    let Some(field) = decode::scalar_new_field(&insn) else {
        return Ok(insn);
    };
    let src = decode::scalar_new_source(history, field)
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
pub(crate) struct MmioPending {
    pub(crate) addr: u32,
    pub(crate) dst: u8,
    pub(crate) size: u8,
    pub(crate) signed: bool,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct BranchTarget {
    pub(crate) target: u32,
    pub(crate) is_call: bool,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct PacketState {
    pub(crate) packet_pc: u32,
    pc: u32,
    immext: Option<u32>,
    new_r: [Option<u32>; 32],
    pub(crate) new_p: [Option<u8>; 4],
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
    pub(crate) regs: HexagonRegisters,
    pub(crate) mem: Arc<GuestMemoryMmap>,
    pub(crate) hvm: Option<crate::hvm::Hvm>,
    pub(crate) hardware: Option<Box<crate::hardware::Hardware>>,
    core: Option<HexagonCore>,
    /// The caller has the lock of `core`, and `hardware` is newer than it.
    holds_core: bool,
    pub(crate) dma: crate::HexagonDma,
    pub(crate) halted: bool,
    pub(crate) pending_mmio: Option<MmioPending>,
    pending_packet: Option<PacketState>,
    pub(crate) effects: transaction::PacketEffects,
    /// Allocation for the next image of the registers at a packet boundary.
    spare_registers: Option<Box<HexagonRegisters>>,
    debugger: debugger::DebugState,
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(crate) jit: crate::jit::Cache,
    /// Effective USR[29:25] while a control write awaits isync.
    fp_trap_enables: Option<u8>,
    user_packet_count_access: Option<bool>,
    pub(crate) clocks: crate::HexagonClockControls,
    // One entry per non-extender instruction, preserved across MMIO.
    packet_producers: Vec<Option<u8>>,
    decoded_words: decoded::DecodedWords,
    pub(crate) _isa: HexagonIsa,
    pub(crate) endian: Endianness,
    /// In-flight HVX vector writes for the current packet (committed at packet
    /// end so vector reads observe old values, matching VLIW semantics).
    pub(crate) new_v: [Option<[u32; 32]>; 32],
    pub(crate) new_q: [Option<[u32; 4]>; 4],
    /// Forwarded inputs from a temporary assignment or vector load. Ordinary
    /// V operands use these for this packet only. No implicit writeback.
    pub(crate) new_v_tmp: [Option<[u32; 32]>; 32],
    /// Per-packet HVX gather scratch (`vtmp`, qemu `tmp_VRegs[0]`): the result of
    /// the packet's `vgather`, consumed by the paired `vmem(Rs+#k)=vtmp.new`
    /// store. A packet has at most one gather. Cleared each packet.
    ///
    /// `(data, valid)`: byte `b` of `data` is meaningful only where `valid[b]`.
    /// On hardware the gather temp is initialised from the destination memory and
    /// only in-range / predicate-on lanes are overwritten; the paired store thus
    /// writes only the `valid` bytes, leaving the rest of the destination intact.
    pub(crate) gather_tmp: Option<([u8; 128], [bool; 128])>,
    /// The one register selected by the packet's slot-0 vector .new store.
    /// Preflight resolves it before scalar MMIO can suspend the packet.
    pub(crate) vector_store_source: Option<u8>,
    /// Physical byte-range monitor. Every tracked writer to the same
    /// backing allocation can invalidate the LL, including aliased mappings.
    pub(crate) monitor: Monitor,
    domain: Arc<MemoryDomain>,
    /// Packets committed, reported as the vCPU instruction count.
    packets: u64,
    checkpoint_publication: Option<PendingPublication>,
    /// The stores outside of a transaction, while `RAX_JIT_VERIFY` is going to
    /// take them back.
    store_log: Option<transaction::StoreLog>,
    /// Asynchronous wakeup/exit-request handle shared with VMM / HVM cluster.
    kick: Arc<rax_core::sync::VcpuKick>,
    /// Addresses in front of which `VCpu::step_insns` stops.
    pub(crate) stop_ranges: Arc<StopRanges>,
    /// The packets that `step_packet` attempts, for an owner that observes
    /// execution.
    pub(crate) attempts: AttemptLog,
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
            holds_core: false,
            dma: Default::default(),
            halted: false,
            pending_mmio: None,
            pending_packet: None,
            effects: Default::default(),
            spare_registers: None,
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
            decoded_words: Default::default(),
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
            store_log: None,
            kick: Arc::new(rax_core::sync::VcpuKick::new()),
            stop_ranges: Arc::default(),
            attempts: AttemptLog::default(),
        }
    }

    /// Return the asynchronous wakeup handle for this Hexagon VP.
    pub fn kick_handle(&self) -> Arc<rax_core::sync::VcpuKick> {
        self.kick.clone()
    }

    /// Attach a shared multi-VP HVM cluster to this Hexagon VP and bind its kick handle.
    pub fn attach_hvm_cluster(&mut self, cluster: Arc<crate::hvm::cluster::HvmCluster>) {
        if let Some(kick) = cluster.kick_for(self.id) {
            self.kick = kick;
        }
        if let Some(hvm) = &mut self.hvm {
            hvm.attach_cluster(self.id, cluster);
        }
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

    pub(crate) fn set_pc(&mut self, pc: u32) {
        self.regs.set_pc(pc);
    }

    /// USR.LPCFG (bits 9:8): software-pipelined loop config. Counts the number of
    /// loop iterations remaining before the pipeline predicate (P3) is set.
    fn get_lpcfg(&self) -> u32 {
        (self.regs.c[8] >> 8) & 0x3
    }

    pub(crate) fn set_lpcfg(&mut self, value: u32) {
        self.regs.c[8] = (self.regs.c[8] & !(0x3 << 8)) | ((value & 0x3) << 8);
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

    fn finish_packet(
        &mut self,
        pc: u32,
        new_r: [Option<u32>; 32],
        new_p: [Option<u8>; 4],
        branch: Option<BranchTarget>,
        first_parse: Option<u32>,
        second_parse: Option<u32>,
    ) {
        self.commit_packet(&new_r, &new_p);
        let packet_end = pc;

        let (loop0_end, loop1_end) = decode::loop_ends(first_parse, second_parse);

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

    /// Add the words of the packet that is being attempted to the log.
    fn describe_attempt(&mut self, words: &[Option<u32>; 4]) {
        if !self.attempts.is_on() {
            return;
        }
        let mut code = [0; 16];
        let mut length = 0;
        for (word, bytes) in words.iter().flatten().zip(code.chunks_exact_mut(4)) {
            bytes.copy_from_slice(&match self.endian {
                Endianness::Little => word.to_le_bytes(),
                Endianness::Big => word.to_be_bytes(),
            });
            length += 4;
        }
        self.attempts.fetched(&code[..length]);
    }

    /// Log the packet that retires. A device access can have suspended it, and
    /// then the step that retires it does not fetch it.
    fn log_retired_packet(&mut self) {
        if self.attempts.is_on() {
            let words = self.effects.admitted_words;
            // The packet can have changed the privilege for the next one.
            let fetched = self.attempts.last().map(|last| last.domain);
            let domain = fetched.unwrap_or_else(|| self.domain());
            let pc = self.old_regs().pc();
            self.attempts.begin(u64::from(pc), 0, || domain);
            self.describe_attempt(&words);
        }
    }

    /// The privilege of the current packet and its translations.
    fn domain(&self) -> Domain {
        if let Some(hardware) = self.hardware() {
            let tag = u64::from(hardware.read(6) >> 8 & 0x7f);
            // Software fills the TLB, so there is no table.
            let tables = || Tables {
                tag,
                ..Tables::default()
            };
            return Domain {
                privilege: match hardware.privilege() {
                    HexagonPrivilege::User => 0,
                    HexagonPrivilege::Guest => 1,
                    HexagonPrivilege::Monitor => 2,
                },
                tables: hardware.mmu_enabled().then(tables),
            };
        }
        let Some(vm) = &self.hvm else {
            return Domain::default();
        };
        let tables = match vm.map {
            AddressSpace::Bootstrap => None,
            AddressSpace::Linear(root) | AddressSpace::Table(root) => Some(Tables {
                root: root.into(),
                ..Tables::default()
            }),
        };
        Domain {
            privilege: (!vm.user).into(),
            tables,
        }
    }

    fn malformed_packet(&self, pc: u32) -> Error {
        self.invalid_packet(pc, format!("invalid Hexagon packet at {pc:#010x}"))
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
            self.clear_vector_writes();
            // Forwarded reads issue once, after admission. The value is
            // also retained if an intervening scalar slot suspends on MMIO.
            let mut vector_inputs = Vec::new();
            let mut scan_pc = state.pc;
            let mut rules = decode::PacketRules::default();
            let mut claims = PacketClaims::default();
            let mut forwarded = Forwarding::default();
            let mut extension = None;
            if self.attempts.is_on() {
                let domain = self.domain();
                let pc = u64::from(state.packet_pc);
                self.attempts.begin(pc, 0, || domain);
            }
            for index in 0..admitted_words.len() {
                let w = self.fetch_word(scan_pc)?;
                admitted_words[index] = Some(w);
                self.describe_attempt(&admitted_words);
                let pb = (w >> 14) & 0x3;
                if !rules.word(w) {
                    return Err(self.malformed_packet(state.packet_pc));
                }
                if pb == 0 {
                    let (high, low) = decode::decode_duplex_extended(w, self._isa, extension)
                        .ok_or_else(|| {
                            self.invalid_packet(
                                state.packet_pc,
                                format!("invalid Hexagon duplex at {scan_pc:#010x}"),
                            )
                        })?;
                    if !rules.accept(&high.insn, high.opcode, self._isa)
                        || !rules.accept(&low.insn, low.opcode, self._isa)
                    {
                        return Err(self.malformed_packet(state.packet_pc));
                    }
                    forwarded.observe(&high.insn, extension);
                    forwarded.observe(&low.insn, None);
                    claims.record(self, &high.insn);
                    claims.record(self, &low.insn);
                    break;
                }
                let prefix = extension.take();
                let decoded = self.decoded_words.get(w, prefix, self._isa);
                let (decoded, _) = decoded.map_err(|why| {
                    self.invalid_packet(
                        state.packet_pc,
                        format!("Hexagon {why} on {:?} at {scan_pc:#010x}", self._isa),
                    )
                })?;
                let insn = decoded.insn;
                if self.hvm.is_some() && matches!(insn, DecodedInsn::Unknown(_)) {
                    return Err(self.malformed_packet(state.packet_pc));
                }
                if !rules.accept(&insn, decoded.opcode, self._isa) {
                    return Err(self.malformed_packet(state.packet_pc));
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
                Some(decode::SystemOperation::MemoryCopy { .. })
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
                return Ok(Some(VcpuExit::Exception(decode::SUPERVISOR_PRIVILEGE)));
            }
            if let Some(decode::SystemOperation::Dma(op)) = rules.machine {
                if let Some(exit) = self.prepare_dma(op.command)? {
                    return Ok(Some(exit));
                }
                if self.effects.dma_retry {
                    return Ok(None);
                }
            }
            self.effects.rte = rules.rte;
            if let Some(decode::SystemOperation::Tlb(op)) = rules.machine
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
                    Err(crate::hardware::GUEST_PRIVILEGE)
                };
                if let Err(cause) = permission {
                    return Ok(Some(VcpuExit::Exception(cause)));
                }
            }
            self.effects.admitted_words = admitted_words;
            if claims.conflict || rules.vector_write_conflict(&self.regs.p) {
                return Ok(Some(VcpuExit::Exception(decode::MULTIPLE_REGISTER_WRITES)));
            }
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            if let Some(outcome) = self.try_native(state.packet_pc, &admitted_words, &rules)? {
                if let rax_smir::lower::cross::hexagon::Outcome::Exception(cause) = outcome {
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
                rules.vector_source() == Some(decode::VectorSource::Gather);
            if let Some(decode::VectorSource::Register(reg)) = rules.vector_source() {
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
                        self.finish_packet(pc, new_r, new_p, branch, first_parse, second_parse);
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
                    self.finish_packet(pc, new_r, new_p, branch, first_parse, second_parse);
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
                let (slot1, slot0) = decode::decode_duplex_extended(word, self._isa, immext.take())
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
                break;
            }

            let cur_immext = immext;
            let (decoded, result_gpr) =
                self.decoded_words
                    .get(word, immext, self._isa)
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

        self.finish_packet(pc, new_r, new_p, branch, first_parse, second_parse);
        Ok(None)
    }
}
