//! Private packet images, admitted before a detached CPU can execute.
use super::*;
use crate::isa::hexagon::HexagonTraceInstruction as Trace;
use crate::isa::hexagon::fp;
use crate::isa::hexagon::hardware::{Hardware, Transfer};
use crate::vm::memory::checkpoint::{CheckpointBindings, CheckpointPublication, CpuPublication};
use crate::vm::snapshot::{BackendContext, EmulatorState, HEXAGON_CONTEXT};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

const LEGACY_TAG: &[u8; 8] = b"RAXHX001";
const V2_TAG: &[u8; 8] = b"RAXHX002";
const V3_TAG: &[u8; 8] = b"RAXHX003";
const V4_TAG: &[u8; 8] = b"RAXHX004";
const V5_TAG: &[u8; 8] = b"RAXHX005";
const TAG: &[u8; 8] = b"RAXHX006";
const HVM_V1_TAG: &[u8; 8] = b"RAXHM001";
const HVM_V2_TAG: &[u8; 8] = b"RAXHM002";
const HVM_V3_TAG: &[u8; 8] = b"RAXHM003";
const HVM_V4_TAG: &[u8; 8] = b"RAXHM004";
const HVM_TAG: &[u8; 8] = b"RAXHM005";
// An unsynchronized USR write needs an extra byte. The rest of
// each record is exactly its V6 flat or V5 HVM payload.
const FP_TAG: &[u8; 8] = b"RAXHX007";
const HVM_FP_TAG: &[u8; 8] = b"RAXHM006";
// DIAG also retains the admitted words after the last device access.
// Its mask byte is 0xff if USR and the effective enables already agree.
const TRACE_TAG: &[u8; 8] = b"RAXHX008";
const HVM_TRACE_TAG: &[u8; 8] = b"RAXHM007";
// Explicit User permission or a PKTCOUNT write suspended at MMIO.
// One flags byte, then the active FP mask and the RAXHX006/HM005 body.
const COUNTER_TAG: &[u8; 8] = b"RAXHX009";
const HVM_COUNTER_TAG: &[u8; 8] = b"RAXHM008";
// Two additional bytes for clock grants and the Qtimer phase bias.
const CLOCK_TAG: &[u8; 8] = b"RAXHX010";
const HVM_CLOCK_TAG: &[u8; 8] = b"RAXHM009";
// The monitor record always includes clock and access flags. An in-flight
// transfer is re-derived from the admitted words and register snapshot.
const HARDWARE_V1_TAG: &[u8; 8] = b"RAXHS001";
const HARDWARE_TAG: &[u8; 8] = b"RAXHS002";
const BUS_TAG: &[u8; 8] = b"RAXHS003";
// HS004 adds a bus-presence byte and four full-width guest registers.
// Keep the original format when G0..3 are zero and no G4 is in flight.
const GUEST_TAG: &[u8; 8] = b"RAXHS004";
const ICACHE_TAG: &[u8; 8] = b"RAXHS005";
const FETCH_TAG: &[u8; 8] = b"RAXHS006";
const IDLE_TAG: &[u8; 8] = b"RAXHS007";
const CACHE_TAG: &[u8; 8] = b"RAXHS008";
const GLOBAL_TAG: &[u8; 8] = b"RAXHS009";
const CORE_TAG: &[u8; 8] = b"RAXHS010";
const VECTOR_TAG: &[u8; 8] = b"RAXHS011";
const BOARD_TAG: &[u8; 8] = b"RAXHS012";
#[path = "checkpoint_bus.rs"]
mod bus;
#[path = "checkpoint_dma.rs"]
mod dma_envelope;
#[path = "checkpoint_hardware.rs"]
mod monitor;

#[derive(Default)]
struct Retained {
    paired_gather: bool,
    trace: Option<Trace>,
    count_write: [Option<u32>; 2],
    supervisor: Option<Transfer>,
    guest: Option<crate::isa::hexagon::decode::GuestTransfer>,
    rte: bool,
}
const NO_SCALAR_RESULT: u8 = 0xff;
const MAX_PAYLOAD: usize = 16 * 1024 * 1024 - 8;
const MAX_WRITES: usize = 4096;
const MAX_WRITE_BYTES: usize = 65536;
const MAX_OUTPUTS: usize = 16;
fn invalid(message: impl std::fmt::Display) -> Error {
    Error::InvalidConfig(format!("Hexagon checkpoint: {message}"))
}
fn bytes<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Vec<u8>, D::Error> {
    crate::devices::checkpoint_serde::vector::<u8, D, MAX_WRITE_BYTES>(d)
}
fn output_bytes<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Vec<u8>, D::Error> {
    crate::devices::checkpoint_serde::vector::<u8, D, 4>(d)
}
fn writes<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Vec<WriteImage>, D::Error> {
    crate::devices::checkpoint_serde::vector::<WriteImage, D, MAX_WRITES>(d)
}
fn outputs<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Vec<OutputImage>, D::Error> {
    crate::devices::checkpoint_serde::vector::<OutputImage, D, MAX_OUTPUTS>(d)
}
fn producers<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Vec<u8>, D::Error> {
    crate::devices::checkpoint_serde::vector::<u8, D, 4>(d)
}
#[derive(Serialize, Deserialize)]
struct WriteImage {
    address: u32,
    #[serde(skip)]
    upper: u8,
    #[serde(deserialize_with = "bytes")]
    data: Vec<u8>,
}
#[derive(Serialize, Deserialize)]
struct OutputImage {
    address: u32,
    #[serde(deserialize_with = "output_bytes")]
    data: Vec<u8>,
}
#[derive(Serialize, Deserialize)]
enum Finished {
    Continue,
    Shutdown,
}
#[derive(Serialize, Deserialize)]
struct Gather {
    data: [u32; 32],
    valid: [u32; 4],
}
// Keep one packet image on the heap through every version envelope.
// Each includes three vector files. Copying that storage into every
// decoder variant exhausts the default debug-test stack during restore.
// Box is transparent to the legacy fixed-width wire codec.
//
/// V3 adds the FP packet classification, which cannot be inferred from
/// the working USR alone when an exact operation sees an old sticky bit.
#[derive(Serialize, Deserialize)]
struct V3Image {
    core: Box<Image>,
    floating_point: bool,
}

/// V4 adds the size of the physical reservation. The earlier address
/// alone cannot distinguish a word LL from a doubleword LL.
#[derive(Serialize, Deserialize)]
struct V4Image {
    core: Box<Image>,
    floating_point: bool,
    reservation_size: Option<u8>,
}

/// V5 binds unfinished packets to their admitted words. When a store is
/// still to issue, last_v identifies its selected producer, if any.
#[derive(Serialize, Deserialize)]
struct V5Image {
    admitted: [Option<u32>; 4],
    core: Box<Image>,
    floating_point: bool,
    reservation_size: Option<u8>,
}

/// A V6 terminal scatter-accumulate stores addends instead of speculative
/// sums. Only a suffix of the write log can belong to slot zero.
#[derive(Serialize, Deserialize)]
struct CurrentImage {
    scatter_adds: u8,
    admitted: [Option<u32>; 4],
    core: Box<Image>,
    floating_point: bool,
    reservation_size: Option<u8>,
}

// Freeze the V3/V4 wire layout without skipping time in standalone
// Hvm serialization. V5 appends both clocks after the V4 packet image.
#[derive(Serialize, Deserialize)]
#[serde(remote = "crate::isa::hexagon::hvm::Hvm")]
struct HvmPrefix {
    endian: Endianness,
    map: crate::isa::hexagon::hvm::mmu::AddressSpace,
    user: bool,
    events: crate::isa::hexagon::hvm::events::EventState,
    interrupts: crate::isa::hexagon::hvm::interrupts::Interrupts,
    #[serde(skip)]
    time: crate::isa::hexagon::hvm::time::Time,
    #[serde(skip)]
    vp_id: u32,
    #[serde(skip)]
    cluster: crate::isa::hexagon::hvm::cluster::ClusterHandle,
}

#[derive(Serialize, Deserialize)]
struct HvmV5Image {
    previous: HvmV4Image,
    time: crate::isa::hexagon::hvm::time::Time,
}

/// Flat and HVM memory environments are not interchangeable. The HVM
/// envelope embeds the unchanged V6 packet image. Addresses already in
/// the pending store log and the LL witness are logical, never re-walked.
#[derive(Serialize, Deserialize)]
struct HvmImage {
    #[serde(with = "HvmPrefix")]
    vm: crate::isa::hexagon::hvm::Hvm,
    cpu: CurrentImage,
}

// V4 also retains a staged G4 write when the final MMIO operation
// has already issued. The retired GPRs are not necessarily its inputs.
#[derive(Serialize, Deserialize)]
struct HvmV4Image {
    previous: HvmImage,
    guest_write: Option<crate::isa::hexagon::decode::GuestTransfer>,
}

impl HvmV4Image {
    fn validate(&self) -> Result<()> {
        let cpu = &self.previous.cpu;
        let vm = &self.previous.vm;
        if let Some(access) = self.guest_write {
            if !access.to_guest
                || access.gpr >= 32
                || vm.check_guest_register(access.guest).is_err()
                || (access.pair && (access.guest | access.gpr) & 1 != 0)
                || cpu.core.initial.is_none()
                || cpu.core.packet.as_ref().is_some_and(|p| p.inst_index < 2)
            {
                return Err(invalid("invalid pending guest-register transfer"));
            }
        }
        if let Some(word) = cpu.admitted[0] {
            let insn = crate::isa::hexagon::decode::decode(word, None, cpu.core.isa).insn;
            let write = match insn {
                DecodedInsn::GuestTransfer(access) => {
                    if vm.check_guest_register(access.guest).is_err() {
                        return Err(invalid("unavailable retained guest register"));
                    }
                    access.to_guest.then_some(access)
                }
                _ => None,
            };
            if write != self.guest_write {
                return Err(invalid("retained guest-register write differs"));
            }
        }
        Ok(())
    }
}

// V2 predates the interrupt controller. Preserve the serialized field
// order of its Hvm followed by the V6 packet envelope.
#[derive(Serialize, Deserialize)]
struct HvmV2Image {
    endian: Endianness,
    map: crate::isa::hexagon::hvm::mmu::AddressSpace,
    user: bool,
    events: crate::isa::hexagon::hvm::events::EventState,
    cpu: CurrentImage,
}

// V1 had no event table, G registers or interrupt state.
#[derive(Serialize, Deserialize)]
struct HvmV1Image {
    endian: Endianness,
    map: crate::isa::hexagon::hvm::mmu::AddressSpace,
    user: bool,
    cpu: CurrentImage,
}

#[derive(Serialize, Deserialize)]
struct Image {
    id: u32,
    isa: HexagonIsa,
    endian: Endianness,
    registers: HexagonRegisters,
    halted: bool,
    mmio: Option<MmioPending>,
    packet: Option<PacketState>,
    initial: Option<Box<HexagonRegisters>>,
    initial_reservation: Option<u32>,
    #[serde(deserialize_with = "writes")]
    writes: Vec<WriteImage>,
    #[serde(deserialize_with = "outputs")]
    outputs: Vec<OutputImage>,
    finished: Option<Finished>,
    #[serde(deserialize_with = "producers")]
    producers: Vec<u8>,
    new_v: [Option<[u32; 32]>; 32],
    new_q: [Option<[u32; 4]>; 4],
    new_v_tmp: [Option<[u32; 32]>; 32],
    gather: Option<Gather>,
    last_v: Option<u8>,
    reservation: Option<u32>,
    packets: u64,
}
impl Image {
    fn capture(cpu: &HexagonVcpu) -> Result<Self> {
        let writes = cpu
            .effects
            .writes
            .lock()
            .map_err(|_| invalid("store log lock poisoned"))?;
        let total = writes
            .iter()
            .try_fold(0usize, |n, w| n.checked_add(w.data.len()))
            .ok_or_else(|| invalid("store log length overflow"))?;
        if writes.len() > MAX_WRITES
            || writes.iter().any(|w| w.data.len() > MAX_WRITE_BYTES)
            || total > MAX_PAYLOAD
            || cpu.effects.outputs.len() > MAX_OUTPUTS
            || cpu.packet_producers.len() > 4
        {
            return Err(invalid("packet collections exceed budget"));
        }
        let outputs = cpu
            .effects
            .outputs
            .iter()
            .map(|exit| match exit {
                VcpuExit::MmioWrite { addr, data }
                    if *addr <= u64::from(u32::MAX) && data.len() <= 4 =>
                {
                    Ok(OutputImage {
                        address: *addr as u32,
                        data: data.clone(),
                    })
                }
                _ => Err(invalid("unsupported queued packet exit")),
            })
            .collect::<Result<Vec<_>>>()?;
        let finished = cpu
            .effects
            .finished
            .as_ref()
            .map(|f| match &f.exit {
                None => Ok(Finished::Continue),
                Some(VcpuExit::Shutdown) => Ok(Finished::Shutdown),
                _ => Err(invalid("unsupported finished packet exit")),
            })
            .transpose()?;
        Ok(Self {
            id: cpu.id,
            isa: cpu._isa,
            endian: cpu.endian,
            registers: cpu.regs.clone(),
            halted: cpu.halted,
            mmio: cpu.pending_mmio.clone(),
            packet: cpu.pending_packet.clone(),
            initial: cpu.effects.initial.clone(),
            // Kept in the common V1-V4 wire prefix. Locked accesses are
            // terminal and cannot be suspended alongside an MMIO request.
            initial_reservation: None,
            writes: writes
                .iter()
                .map(|w| WriteImage {
                    address: w.address as u32,
                    upper: (w.address >> 32) as u8,
                    data: w.data.clone(),
                })
                .collect(),
            outputs,
            finished,
            producers: cpu
                .packet_producers
                .iter()
                .map(|r| r.unwrap_or(NO_SCALAR_RESULT))
                .collect(),
            new_v: cpu.new_v,
            new_q: cpu.new_q,
            new_v_tmp: cpu.new_v_tmp,
            gather: cpu.gather_tmp.as_ref().map(|(data, valid)| {
                let mut mask = [0; 4];
                for (i, set) in valid.iter().enumerate() {
                    if *set {
                        mask[i / 32] |= 1 << (i % 32);
                    }
                }
                Gather {
                    data: bytes_to_vec(data),
                    valid: mask,
                }
            }),
            last_v: cpu.vector_store_source,
            reservation: None,
            packets: cpu.packets,
        })
    }
    fn validate(&self, target: &HexagonVcpu, entry: Option<&Hardware>) -> Result<()> {
        if self.id != target.id || self.isa != target._isa || self.endian != target.endian {
            return Err(invalid("CPU identity or ISA/endian profile differs"));
        }
        if self.producers.len() > 4
            || self
                .producers
                .iter()
                .any(|r| *r >= 32 && *r != NO_SCALAR_RESULT)
            || self.last_v.is_some_and(|r| r >= 32)
            || self.writes.len() > MAX_WRITES
            || self.outputs.len() > MAX_OUTPUTS
        {
            return Err(invalid("register indices or collection counts differ"));
        }
        if self.initial_reservation.is_some() {
            return Err(invalid("ambiguous suspended reservation"));
        }
        let mut total = 0usize;
        for write in &self.writes {
            total = total
                .checked_add(write.data.len())
                .ok_or_else(|| invalid("store log length overflow"))?;
            if write.data.len() > MAX_WRITE_BYTES || total > MAX_PAYLOAD {
                return Err(invalid("store log exceeds budget"));
            }
            if let Some(hw) = entry.filter(|hw| hw.device_word(write.physical())) {
                // Check the issued access mask, even if a peer changed
                // the live register while the packet awaited the UART.
                if write.data.len() != 4
                    || hw
                        .device_extent(
                            write.physical(),
                            4,
                            crate::isa::hexagon::memory_access::Target::ScalarWord,
                            crate::error::MemoryAccessKind::Write,
                        )
                        .is_err()
                {
                    return Err(invalid("invalid suspended Monitor device access"));
                }
                continue;
            }
            if target.hvm.is_some() && CometTimer::word(write.address) && write.data.len() == 4 {
                continue;
            }
            target
                .require_ram_span(write.physical(), write.data.len())
                .map_err(invalid)?;
            if !target
                .mem
                .check_range(GuestAddress(write.physical()), write.data.len())
            {
                return Err(invalid("deferred store range differs"));
            }
        }
        for output in &self.outputs {
            if !matches!(output.data.len(), 1 | 2 | 4)
                || !HexagonVcpu::is_mmio(output.address.into())
                || output.address as usize % output.data.len() != 0
            {
                return Err(invalid("queued MMIO output differs"));
            }
        }
        if self.initial.is_none() {
            if self.mmio.is_some()
                || self.packet.is_some()
                || self.finished.is_some()
                || !self.writes.is_empty()
                || !self.outputs.is_empty()
                || !self.producers.is_empty()
                || self.new_v.iter().any(Option::is_some)
                || self.new_q.iter().any(Option::is_some)
                || self.new_v_tmp.iter().any(Option::is_some)
                || self.gather.is_some()
                || self.last_v.is_some()
            {
                return Err(invalid("idle CPU retains an in-flight packet image"));
            }
            return Ok(());
        }
        if self
            .initial
            .as_ref()
            .is_some_and(|entry| entry.c[18..20] != self.registers.c[18..20])
        {
            // A prior writer could update C18 or C19 while issuing an
            // instruction. Such a partial value cannot supply the write
            // mask or establish whether a carry was still outstanding.
            return Err(invalid("PKTCOUNT changed before retirement"));
        }
        if self.initial.as_ref().is_some_and(|entry| {
            entry.c[14..16] != self.registers.c[14..16]
                || entry.c[30..32] != self.registers.c[30..32]
        }) {
            return Err(invalid("clock changed before retirement"));
        }
        if self.packet.is_some() == self.finished.is_some()
            || (self.mmio.is_some() && self.packet.is_none())
        {
            return Err(invalid("packet phase graph differs"));
        }
        if let Some(packet) = &self.packet {
            if self.halted
                || !self.outputs.is_empty()
                || !(1..=4).contains(&packet.inst_index)
                || self.producers.len() > packet.inst_index
                || packet.pc != packet.packet_pc.wrapping_add(4 * packet.inst_index as u32)
                || self.registers.pc() != packet.pc
                || self.initial.as_ref().unwrap().pc() != packet.packet_pc
                || !matches!(packet.first_parse, Some(0..=3))
                || (packet.inst_index == 1 && packet.second_parse.is_some())
                || (packet.inst_index > 1 && !matches!(packet.second_parse, Some(0..=3)))
            {
                return Err(invalid("pending packet cursor or phase differs"));
            }
            if let Some(word) = packet.pending_duplex {
                if (word >> 14) & 3 != 0 {
                    return Err(invalid("retained word is not duplex"));
                }
                let (_, sub) = decode_duplex(word, self.isa)
                    .ok_or_else(|| invalid("invalid retained duplex word"))?;
                if !packet.pending_end || !isa_supports_insn(self.isa, &sub.insn, sub.opcode) {
                    return Err(invalid("retained duplex profile differs"));
                }
            }
        }
        if let Some(mmio) = &self.mmio {
            if mmio.dst >= 32
                || !matches!(mmio.size, 1 | 2 | 4)
                || (mmio.signed && mmio.size == 4)
                || !HexagonVcpu::is_mmio(mmio.addr.into())
                || mmio.addr % u32::from(mmio.size) != 0
            {
                return Err(invalid("pending input descriptor differs"));
            }
        }
        Ok(())
    }
    /// Reconstruct packet structure from the retained image, never from
    /// target RAM. A pre-V5 image cannot identify unissued normal words.
    fn validate_words(
        &self,
        words: [Option<u32>; 4],
        tracing: bool,
        counting: bool,
        hardware: Option<&Hardware>,
    ) -> Result<Retained> {
        use crate::isa::hexagon::decode::{
            PacketRules, VectorSource, decode_duplex_extended, packet_word,
        };
        let packet = self.packet.as_ref();
        if !tracing
            && !counting
            && !(hardware.is_some() && self.initial.is_some())
            && packet.is_none_or(|p| p.pending_end)
        {
            return if words == [None; 4] {
                Ok(Retained::default())
            } else {
                Err(invalid("unexpected retained words"))
            };
        }
        let mut trace = None;
        let mut count_write = [None; 2];
        let mut has_io = false;
        let mut rules = PacketRules::default();
        let mut extension = None;
        let mut forwarded = [false; 32];
        let initial = self
            .initial
            .as_ref()
            .ok_or_else(|| invalid("missing packet entry"))?;
        for (index, word) in words.iter().enumerate() {
            let w = word.ok_or_else(|| invalid("unfinished packet lacks admitted words"))?;
            let parse = (w >> 14) & 3;
            if !rules.word(w)
                || packet.is_some_and(|p| {
                    (index == 0 && Some(parse) != p.first_parse)
                        || (index == 1 && p.inst_index > 1 && Some(parse) != p.second_parse)
                })
            {
                return Err(invalid("retained packet parse differs"));
            }
            if parse == 0 {
                let (high, low) = decode_duplex_extended(w, self.isa, extension.take())
                    .ok_or_else(|| invalid("invalid retained duplex"))?;
                if !rules.accept(&high.insn, high.opcode, self.isa)
                    || !rules.accept(&low.insn, low.opcode, self.isa)
                {
                    return Err(invalid("invalid retained duplex group"));
                }
                match packet {
                    Some(p) if p.inst_index == index + 1 => {
                        has_io = if let Some(retained) = p.pending_duplex {
                            retained == w && self.matches_input(&high.insn)
                        } else {
                            self.matches_input(&low.insn)
                        };
                    }
                    None => {
                        has_io |= Self::device_store(&high.insn) || Self::device_store(&low.insn)
                    }
                    _ => {}
                }
            } else {
                let (op, _) = packet_word(w, extension.take(), self.isa).map_err(invalid)?;
                if !rules.accept(&op.insn, op.opcode, self.isa) {
                    return Err(invalid("invalid retained packet"));
                }
                match packet {
                    Some(p) if p.inst_index == index + 1 => {
                        has_io = p.pending_duplex.is_none() && self.matches_input(&op.insn);
                    }
                    None => has_io |= Self::device_store(&op.insn),
                    _ => {}
                }
                match op.insn {
                    DecodedInsn::System(_) => {
                        return Err(invalid("retained solo monitor instruction"));
                    }
                    DecodedInsn::GuestTransfer(access)
                        if hardware
                            .is_some_and(|hw| hw.check_guest_register(access.guest).is_err()) =>
                    {
                        return Err(invalid("retained privileged G4"));
                    }
                    DecodedInsn::Rte | DecodedInsn::SupervisorTransfer(_)
                        if !hardware.is_some_and(Hardware::monitor) =>
                    {
                        return Err(invalid("retained supervisor transfer"));
                    }
                    DecodedInsn::Rte => {
                        let elr = hardware
                            .ok_or_else(|| invalid("missing Monitor ELR"))?
                            .read(3);
                        let valid = match packet {
                            // A suspended input retains the branch only
                            // if the return has already issued.
                            Some(p) if index < p.inst_index => p
                                .branch
                                .as_ref()
                                .is_some_and(|b| !b.is_call && b.target == elr),
                            Some(p) => p.branch.is_none(),
                            None => self.registers.pc() == elr,
                        };
                        if !valid {
                            return Err(invalid("retained RTE target differs from entry ELR"));
                        }
                    }
                    DecodedInsn::Trace(instruction) => trace = Some(instruction),
                    DecodedInsn::TfrRrCr {
                        dst: dst @ (18 | 19),
                        src,
                    } if packet.is_none_or(|p| index < p.inst_index) => {
                        count_write[(dst - 18) as usize] = Some(initial.r[src as usize]);
                    }
                    DecodedInsn::TfrRrCrPair { dst: 18, src }
                        if packet.is_none_or(|p| index < p.inst_index) =>
                    {
                        count_write = [
                            Some(initial.r[src as usize]),
                            Some(initial.r[src as usize + 1]),
                        ];
                    }
                    DecodedInsn::ImmExt { value } => extension = Some(value),
                    DecodedInsn::VTemp { dst, high, .. } => {
                        forwarded[dst as usize] = true;
                        if high.is_some() {
                            forwarded[(dst ^ 1) as usize] = true;
                        }
                    }
                    DecodedInsn::VLoad {
                        dst,
                        pred,
                        mode: VLoadMode::Temporary | VLoadMode::Current,
                        ..
                    } if pred.is_none_or(|p| (initial.p[p.pred as usize] & 1 != 0) == p.sense) => {
                        forwarded[dst as usize] = true;
                    }
                    _ => {}
                }
            }
            if packet.is_some_and(|p| index + 1 == p.inst_index && extension != p.immext) {
                return Err(invalid("retained immediate extension differs"));
            }
            if matches!(parse, 0 | 3) {
                let selected = match rules.vector_source() {
                    Some(VectorSource::Register(reg)) => Some(reg),
                    _ => None,
                };
                if (count_write != [None; 2]) != counting || (counting && !has_io) {
                    return Err(invalid("invalid suspended PKTCOUNT write or device phase"));
                }
                if trace.is_some() != tracing
                    || (tracing && (!has_io || matches!(trace, Some(Trace::Etm(_)))))
                {
                    return Err(invalid("invalid pending trace instruction or device phase"));
                }
                if let Some(error) = rules.predicate_error() {
                    return Err(invalid(error.diagnostic()));
                }
                if rules.uses_hvx() && hardware.is_some_and(|hw| !hw.hvx_enabled()) {
                    return Err(invalid("disabled HVX in suspended packet"));
                }
                if rules.vector_write_conflict(&self.registers.p) {
                    return Err(invalid("conflicting suspended vector writes"));
                }
                if !rules.valid_histogram()
                    || packet.is_some_and(|p| {
                        if p.pending_end {
                            index + 1 != p.inst_index
                        } else {
                            index < p.inst_index
                        }
                    })
                    || words[index + 1..].iter().any(Option::is_some)
                    || self.last_v != selected
                    || !self
                        .new_v_tmp
                        .iter()
                        .zip(forwarded)
                        .all(|(value, expected)| value.is_some() == (packet.is_some() && expected))
                {
                    return Err(invalid(
                        "retained packet cursor or vector forwarding differs",
                    ));
                }
                if hardware.is_some() && !has_io {
                    return Err(invalid("retained hardware packet has no device access"));
                }
                let supervisor = rules
                    .supervisor
                    .zip(hardware)
                    .map(|(access, hw)| Transfer::new(access, hw, initial));
                return Ok(Retained {
                    rte: rules.rte,
                    guest: rules.guest,
                    paired_gather: rules.vector_source() == Some(VectorSource::Gather),
                    trace,
                    count_write,
                    supervisor,
                });
            }
        }
        Err(invalid("unterminated retained packet"))
    }
    // Reads suspend at the requesting slot, even if a completion has
    // already arrived. Writes suspend only after the whole packet ran.
    fn matches_input(&self, insn: &DecodedInsn) -> bool {
        let DecodedInsn::Load {
            dst, width, sign, ..
        } = insn
        else {
            return false;
        };
        let size = match width {
            MemWidth::Byte => 1,
            MemWidth::Half => 2,
            MemWidth::Word => 4,
            MemWidth::Double => return false,
        };
        self.mmio.as_ref().is_none_or(|input| {
            input.dst == *dst
                && input.size == size
                && input.signed == (size < 4 && matches!(sign, MemSign::Signed))
        })
    }

    fn device_store(insn: &DecodedInsn) -> bool {
        // The admitted word still has its Nt field. Execution resolved
        // StoreNew to Store before buffering the device output.
        matches!(insn, DecodedInsn::Store {width,..} | DecodedInsn::StoreImm {width,..}
            | DecodedInsn::StoreNew {width,..} if *width != MemWidth::Double)
    }
    fn validate_increments(&self, cpu: &HexagonVcpu, count: u8) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let count = usize::from(count);
        if count > self.writes.len() || self.finished.is_none() {
            return Err(invalid("invalid scatter accumulation phase or count"));
        }
        let increments = &self.writes[self.writes.len() - count..];
        let size = increments[0].data.len();
        if !matches!(size, 2 | 4) || count > 128 / size {
            return Err(invalid("invalid scatter accumulation width"));
        }
        for increment in increments {
            let addr = increment.physical();
            if increment.data.len() != size || addr % (size as u64) != 0 {
                return Err(invalid("inconsistent scatter accumulation alignment"));
            }
            cpu.require_ram_span(addr, size).map_err(invalid)?;
            reservations::preflight_read(&cpu.mem, addr, size).map_err(invalid)?;
        }
        Ok(())
    }

    fn install(
        self,
        cpu: &mut HexagonVcpu,
        floating_point: bool,
        admitted_words: [Option<u32>; 4],
        paired_gather: bool,
        scatter_adds: u8,
    ) {
        cpu.regs = self.registers;
        cpu.halted = self.halted;
        cpu.pending_mmio = self.mmio;
        cpu.pending_packet = self.packet;
        cpu.effects = PacketEffects {
            multiple: AtomicBool::new(false),
            isync: false,
            breakpoint: false,
            trace: None,
            software_trap: false,
            packet_count_write: [None; 2],
            guest_write: None,
            supervisor: None,
            rte: false,
            hardware_trap: None,
            thread: None,
            dma: None,
            dma_retry: false,
            cache: None,
            tlb: None,
            paired_gather,
            scatter_adds,
            admitted_words,
            floating_point,
            initial: self.initial,
            issued: None,
            writes: Mutex::new(
                self.writes
                    .into_iter()
                    .map(|w| MemoryWrite {
                        address: w.physical(),
                        data: w.data,
                    })
                    .collect(),
            ),
            outputs: self
                .outputs
                .into_iter()
                .map(|o| VcpuExit::MmioWrite {
                    addr: u64::from(o.address),
                    data: o.data,
                })
                .collect(),
            finished: self.finished.map(|f| FinishedPacket {
                exit: match f {
                    Finished::Continue => None,
                    Finished::Shutdown => Some(VcpuExit::Shutdown),
                },
            }),
        };
        cpu.packet_producers = self
            .producers
            .into_iter()
            .map(|r| (r != NO_SCALAR_RESULT).then_some(r))
            .collect();
        cpu.new_v = self.new_v;
        cpu.new_q = self.new_q;
        cpu.new_v_tmp = self.new_v_tmp;
        cpu.gather_tmp = self.gather.map(|g| {
            (
                vec_to_bytes(&g.data),
                std::array::from_fn(|i| g.valid[i / 32] & (1 << (i % 32)) != 0),
            )
        });
        cpu.vector_store_source = self.last_v;
        cpu.packets = self.packets;
    }
}
impl HexagonVcpu {
    fn check_publication(&self) -> Result<()> {
        if self
            .checkpoint_publication
            .as_ref()
            .is_some_and(|p| !p.completed.load(Ordering::Acquire))
        {
            return Err(invalid("detached CPU has not been published"));
        }
        Ok(())
    }
    pub(crate) fn finish_publication(&mut self) -> Result<()> {
        self.check_publication()?;
        self.checkpoint_publication = None;
        Ok(())
    }
    pub(crate) fn capture_private(&self, remap: bool) -> Result<BackendContext> {
        self.capture_with_reservation(if remap { None } else { self.monitor.get() })
    }

    pub(crate) fn capture_with_reservation(
        &self,
        right: Option<Reservation>,
    ) -> Result<BackendContext> {
        self.check_publication()?;
        let mut image = Image::capture(self)?;
        let shared = self.coherent_hardware()?;
        let hardware = shared.as_deref().or_else(|| self.hardware());
        let issued = self.effects.issued.as_deref();
        if issued.is_some() != (shared.is_some() && image.initial.is_some()) {
            return Err(invalid("missing or unexpected shared packet inputs"));
        }
        let entry = issued.or(hardware);
        if let Some(hw) = shared.as_deref()
            && issued.is_none()
        {
            hw.project_clocks(&mut image.registers.c);
            hw.select_vectors(hw.vector_index(), &mut image.registers);
        }
        image.reservation = right.map(|r| r.address as u32);
        let bus = bus::capture(self, &image, right)?;
        image.validate(self, entry)?;
        let tracing = self.effects.trace.is_some();
        let counting = self.effects.packet_count_write != [None; 2];
        let admitted = if tracing
            || counting
            || (self.hardware.is_some() && image.initial.is_some())
            || image.packet.as_ref().is_some_and(|p| !p.pending_end)
        {
            self.effects.admitted_words
        } else {
            [None; 4]
        };
        let Retained {
            trace,
            count_write,
            rte,
            guest,
            supervisor,
            ..
        } = image.validate_words(admitted, tracing, counting, entry)?;
        if self.hardware.is_some()
            && guest
                .filter(|g| g.to_guest)
                .map(|g| (g, g.source(&self.old_regs().r)))
                != self.effects.guest_write
        {
            return Err(invalid(
                "pending G transfer differs from admitted instruction",
            ));
        }
        if rte != self.effects.rte || supervisor != self.effects.supervisor {
            return Err(invalid(
                "pending S transfer differs from admitted instruction",
            ));
        }
        if count_write != self.effects.packet_count_write {
            return Err(invalid(
                "pending PKTCOUNT write differs from admitted instruction",
            ));
        }
        if trace != self.effects.trace {
            return Err(invalid("pending trace differs from admitted instruction"));
        }
        image.validate_increments(self, self.effects.scatter_adds)?;
        let current = CurrentImage {
            scatter_adds: self.effects.scatter_adds,
            admitted,
            core: Box::new(image),
            floating_point: self.effects.floating_point,
            reservation_size: right.map(|r| r.size),
        };
        let (tag, payload) = if let Some(hw) = hardware {
            if self.hvm.is_some()
                || !hw.valid(self._isa)
                || !issued
                    .unwrap_or(hw)
                    .matches_clocks(&current.core.registers.c)
            {
                return Err(invalid("invalid hardware register file"));
            }
            if hw.idle()
                && (current.core.initial.is_some() || current.core.halted || !bus.is_empty())
            {
                return Err(invalid("suspended or halted idle thread"));
            }
            monitor::encode(hw, issued, &current, guest.is_some())
        } else if let Some(vm) = &self.hvm {
            if !vm.valid(self.endian) {
                return Err(invalid("invalid HVM execution state"));
            }
            let image = HvmV4Image {
                previous: HvmImage {
                    vm: vm.clone(),
                    cpu: current,
                },
                guest_write: self.effects.guest_write.map(|(access, _)| access),
            };
            image.validate()?;
            let image = HvmV5Image {
                previous: image,
                time: vm.time,
            };
            (
                HVM_TAG,
                crate::codec::serialize_limited(&image, MAX_PAYLOAD),
            )
        } else {
            (TAG, crate::codec::serialize_limited(&current, MAX_PAYLOAD))
        };
        let payload = payload.map_err(invalid)?;
        let clock_image = self.hardware.is_some() || self.clocks != Default::default();
        let mut data = if clock_image || counting || self.user_packet_count_access.is_some() {
            let prefix = if clock_image { 4 } else { 2 };
            if payload.len() > MAX_PAYLOAD - prefix {
                return Err(invalid("record exceeds budget"));
            }
            let mut data = match (self.hvm.is_some(), clock_image) {
                (true, true) => HVM_CLOCK_TAG,
                (false, true) if self.hardware.is_some() => HARDWARE_TAG,
                (false, true) => CLOCK_TAG,
                (true, false) => HVM_COUNTER_TAG,
                (false, false) => COUNTER_TAG,
            }
            .to_vec();
            if clock_image {
                data.extend_from_slice(&self.clocks.encode());
            }
            let permission = match self.user_packet_count_access {
                None => 0,
                Some(false) => 1,
                Some(true) => 2,
            };
            data.push((permission << 2) | (u8::from(counting) << 1) | u8::from(tracing));
            data.push(self.fp_trap_enables.unwrap_or(0xff));
            data
        } else if tracing || self.fp_trap_enables.is_some() {
            if payload.len() >= MAX_PAYLOAD {
                return Err(invalid("record exceeds budget"));
            }
            let mut data = match (self.hvm.is_some(), tracing) {
                (true, true) => HVM_TRACE_TAG,
                (false, true) => TRACE_TAG,
                (true, false) => HVM_FP_TAG,
                (false, false) => FP_TAG,
            }
            .to_vec();
            data.push(self.fp_trap_enables.unwrap_or(0xff));
            data
        } else {
            tag.to_vec()
        };
        let carries_bus_flag = tag == GUEST_TAG || monitor::array_image(tag);
        if carries_bus_flag {
            data[..8].copy_from_slice(tag);
            data.push(u8::from(!bus.is_empty()));
        }
        if data.len() + bus.len() + payload.len() > MAX_PAYLOAD + 8 {
            return Err(invalid("record exceeds budget"));
        }
        if !bus.is_empty() {
            if !carries_bus_flag {
                data[..8].copy_from_slice(BUS_TAG);
            }
            data.extend_from_slice(&bus);
        }
        data.extend_from_slice(&payload);
        Ok(BackendContext {
            kind: HEXAGON_CONTEXT,
            data: dma_envelope::encode(self, data)?,
        })
    }
    /// Identify the saved execution profile before constructing the machine.
    /// Full payload validation still precedes publication of CPU or RAM state.
    pub(crate) fn checkpoint_is_hardware(raw: &BackendContext) -> bool {
        raw.kind == HEXAGON_CONTEXT
            && dma_envelope::decode(&raw.data).is_ok_and(|(_, data)| monitor::image(data))
    }

    pub(crate) fn checkpoint_is_hvm(raw: &BackendContext) -> Result<bool> {
        if raw.kind != HEXAGON_CONTEXT {
            return Err(invalid("producer differs"));
        }
        let (_, data) = dma_envelope::decode(&raw.data)?;
        let (tag, payload) = data
            .split_at_checked(TAG.len())
            .ok_or_else(|| invalid("short tag"))?;
        let virtual_image = tag == HVM_TAG
            || tag == HVM_FP_TAG
            || tag == HVM_TRACE_TAG
            || tag == HVM_COUNTER_TAG
            || tag == HVM_CLOCK_TAG
            || tag == HVM_V4_TAG
            || tag == HVM_V1_TAG
            || tag == HVM_V2_TAG
            || tag == HVM_V3_TAG;
        let legacy = tag == LEGACY_TAG;
        if !virtual_image
            && !legacy
            && tag != V2_TAG
            && tag != V3_TAG
            && tag != V4_TAG
            && tag != V5_TAG
            && tag != TAG
            && tag != FP_TAG
            && tag != TRACE_TAG
            && tag != COUNTER_TAG
            && tag != GUEST_TAG
            && !monitor::array_image(tag)
            && tag != BUS_TAG
            && tag != HARDWARE_TAG
            && tag != HARDWARE_V1_TAG
            && tag != CLOCK_TAG
        {
            return Err(invalid("tag differs"));
        }
        if payload.len() > MAX_PAYLOAD {
            return Err(invalid("record exceeds budget"));
        }
        Ok(virtual_image)
    }

    pub(crate) fn prepare_private(
        &self,
        state: &CpuState,
        emulator: &EmulatorState,
        raw: &BackendContext,
    ) -> Result<Self> {
        let virtual_image = Self::checkpoint_is_hvm(raw)?;
        if crate::codec::serialize(emulator).map_err(invalid)?
            != crate::codec::serialize(&EmulatorState::default()).map_err(invalid)?
        {
            return Err(invalid("legacy emulator projection differs"));
        }
        let (dma, data) = dma_envelope::restore(self, &raw.data)?;
        let (tag, payload) = data.split_at(TAG.len());
        // Keep the original hardware version across the generic clock,
        // counter and FP envelope removal below.
        let hardware_tag = tag;
        let legacy_hardware = tag == HARDWARE_V1_TAG;
        let bus_image = tag == BUS_TAG;
        let icache_image = monitor::array_image(tag);
        let guest_image = tag == GUEST_TAG || icache_image;
        let hardware_image = tag == HARDWARE_TAG || legacy_hardware || bus_image || guest_image;
        if hardware_image != self.hardware.is_some() {
            return Err(invalid("hardware execution profile differs"));
        }
        let clock_image = hardware_image || tag == CLOCK_TAG || tag == HVM_CLOCK_TAG;
        let (payload, clocks) = if clock_image {
            let (bytes, rest) = payload
                .split_first_chunk::<2>()
                .ok_or_else(|| invalid("missing clock state"))?;
            // HX010/HM009 are optional extensions and reject redundant
            // default clocks. HS001 always stores the two bytes.
            let clocks = if hardware_image && *bytes == [0, 0] {
                Default::default()
            } else {
                crate::isa::hexagon::HexagonClockControls::decode(*bytes, self._isa)
                    .ok_or_else(|| invalid("invalid clock grants or Qtimer phase"))?
            };
            (rest, clocks)
        } else {
            (payload, Default::default())
        };
        let extended = clock_image || tag == COUNTER_TAG || tag == HVM_COUNTER_TAG;
        let (payload, tracing, counting, grant) = if extended {
            let (&flags, rest) = payload
                .split_first()
                .ok_or_else(|| invalid("missing PKTCOUNT flags"))?;
            let grant = match flags >> 2 {
                0 => None,
                1 => Some(false),
                2 => Some(true),
                _ => return Err(invalid("reserved PKTCOUNT flags")),
            };
            let counting = flags & 2 != 0;
            let tracing = flags & 1 != 0;
            if (counting && tracing) || (!clock_image && !counting && grant.is_none()) {
                return Err(invalid("inconsistent PKTCOUNT flags"));
            }
            (rest, tracing, counting, grant)
        } else {
            (
                payload,
                tag == TRACE_TAG || tag == HVM_TRACE_TAG,
                false,
                None,
            )
        };
        let (tag, payload, active) = if extended || tracing || tag == FP_TAG || tag == HVM_FP_TAG {
            let (&mask, body) = payload
                .split_first()
                .ok_or_else(|| invalid("missing FP enable mask"))?;
            if mask > 0x1f && !((tracing || extended) && mask == 0xff) {
                return Err(invalid("reserved FP enable bits"));
            }
            let previous = if virtual_image { HVM_TAG } else { TAG };
            (previous.as_slice(), body, (mask != 0xff).then_some(mask))
        } else {
            (tag, payload, None)
        };
        if virtual_image != self.hvm.is_some() {
            return Err(invalid("HVM execution profile differs"));
        }
        let (bus_image, payload) = if guest_image {
            match payload.split_first() {
                Some((&flag @ 0..=1, rest)) => (flag != 0, rest),
                _ => return Err(invalid("invalid guest hardware flags")),
            }
        } else {
            (bus_image, payload)
        };
        if hardware_tag == IDLE_TAG && bus_image {
            return Err(invalid("device prefix on an idle thread"));
        }
        let (bus, payload) = bus::split(bus_image, payload)?;
        let legacy = tag == LEGACY_TAG;
        let mut hvm = None;
        let mut hardware = None;
        let mut issued = None;
        let mut guest_write = None;
        let CurrentImage {
            scatter_adds,
            admitted,
            core: mut image,
            floating_point,
            reservation_size,
        } = if hardware_image {
            let (mut hw, mut entry, cpu) = monitor::restore(hardware_tag, payload, self._isa)?;
            let target = self.hardware().expect("checked hardware profile");
            if hw.devices.is_some() && target.devices.is_none() {
                return Err(invalid("Monitor peripherals absent on target"));
            }
            if hw.devices.is_none() && target.devices.is_some() {
                // Older images stored the integer counter in S56:S57
                // but carried no comparator, phase or interrupt router.
                if cpu.core.writes.iter().any(|w| {
                    crate::devices::hexagon::extent(w.physical(), w.data.len()) < w.data.len()
                }) {
                    return Err(invalid("legacy RAM write overlaps Monitor peripheral"));
                }
                hw.devices = Some(Box::default());
                if let Some(old) = &mut entry {
                    old.devices = Some(Box::default());
                }
            }
            issued = entry;
            if hw.thread_mask() != target.thread_mask() || hw.read(8) != target.read(8) {
                return Err(invalid("Monitor thread identity or topology differs"));
            }
            hardware = Some(hw);
            cpu
        } else if virtual_image {
            let envelope: HvmImage = if tag == HVM_TAG || tag == HVM_V4_TAG {
                let v4: HvmV4Image = if tag == HVM_TAG {
                    let mut v5: HvmV5Image =
                        crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload)
                            .map_err(invalid)?;
                    v5.previous.previous.vm.time = v5.time;
                    v5.previous
                } else {
                    crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?
                };
                v4.validate()?;
                guest_write = v4.guest_write;
                v4.previous
            } else if tag == HVM_V1_TAG {
                let v1: HvmV1Image = crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload)
                    .map_err(invalid)?;
                HvmImage {
                    vm: crate::isa::hexagon::hvm::Hvm {
                        endian: v1.endian,
                        map: v1.map,
                        user: v1.user,
                        ..Default::default()
                    },
                    cpu: v1.cpu,
                }
            } else if tag == HVM_V2_TAG {
                let v2: HvmV2Image = crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload)
                    .map_err(invalid)?;
                HvmImage {
                    vm: crate::isa::hexagon::hvm::Hvm {
                        endian: v2.endian,
                        map: v2.map,
                        user: v2.user,
                        events: v2.events,
                        ..Default::default()
                    },
                    cpu: v2.cpu,
                }
            } else {
                crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?
            };
            // An old packet could have targeted ordinary RAM in what
            // is now the Comet aperture. Never turn it into a device write.
            if tag != HVM_TAG
                && envelope
                    .cpu
                    .core
                    .writes
                    .iter()
                    .any(|w| CometTimer::contains(w.address))
            {
                return Err(invalid("legacy store overlaps Comet timer"));
            }
            if !envelope.vm.valid(self.endian)
                || ((envelope.vm.events.stopped || envelope.vm.interrupts.waiting)
                    && envelope.cpu.core.initial.is_some())
            {
                return Err(invalid("invalid HVM execution state"));
            }
            hvm = Some(envelope.vm);
            envelope.cpu
        } else if tag == TAG {
            crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?
        } else if tag == V5_TAG {
            let V5Image {
                core,
                admitted,
                floating_point,
                reservation_size,
            } = crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
            CurrentImage {
                core,
                admitted,
                floating_point,
                reservation_size,
                scatter_adds: 0,
            }
        } else if tag == V4_TAG {
            let V4Image {
                core,
                floating_point,
                reservation_size,
            } = crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
            CurrentImage {
                scatter_adds: 0,
                core,
                floating_point,
                reservation_size,
                admitted: [None; 4],
            }
        } else if tag == V3_TAG {
            let V3Image {
                core,
                floating_point,
            } = crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
            CurrentImage {
                scatter_adds: 0,
                admitted: [None; 4],
                core,
                floating_point,
                reservation_size: None,
            }
        } else {
            let core: Box<Image> =
                crate::codec::deserialize_limited::<_, MAX_PAYLOAD>(payload).map_err(invalid)?;
            // Old images did not record an FP operation before suspension.
            // Without a matching enable and sticky there is no pending trap
            // to lose. A later FP operation will mark the packet itself.
            if core.initial.is_some()
                && core.packet.as_ref().is_none_or(|p| p.inst_index > 1)
                && fp::trap_pending(core.registers.usr(), None)
            {
                return Err(invalid("ambiguous legacy floating-point trap"));
            }
            CurrentImage {
                scatter_adds: 0,
                admitted: [None; 4],
                core,
                floating_point: false,
                reservation_size: None,
            }
        };
        let (upper, multiple) =
            bus::apply(bus, &mut image, issued.as_deref().or(hardware.as_deref()))?;
        let physical = match (image.reservation, reservation_size) {
            (None, None) => None,
            (Some(addr), Some(size @ (4 | 8))) => {
                let address = upper | u64::from(addr);
                let right = Reservation { address, size };
                if !right.valid() {
                    return Err(invalid("unaligned reservation"));
                }
                self.require_ram_span(address, usize::from(size))
                    .map_err(invalid)?;
                reservations::preflight_read(&self.mem, address, usize::from(size))
                    .map_err(invalid)?;
                Some(right)
            }
            _ => return Err(invalid("missing or ambiguous reservation width")),
        };
        if floating_point
            && (image.initial.is_none() || image.packet.as_ref().is_some_and(|p| p.inst_index < 2))
        {
            return Err(invalid("floating-point state without an issued FP slot"));
        }
        if legacy {
            // V1 stored only the lowest newly-written GPR per instruction.
            // If more words can consume these entries, a gap or an additional
            // write makes the original instruction positions unknowable.
            if image.producers.iter().any(|r| *r >= 32) {
                return Err(invalid("legacy producer is not a GPR"));
            }
            if let Some(packet) = &image.packet
                && !packet.pending_end
            {
                let ready = packet.new_r.iter().filter(|v| v.is_some()).count();
                if image.producers.len() != packet.inst_index
                    || ready + usize::from(image.mmio.is_some()) != image.producers.len()
                    || image
                        .mmio
                        .as_ref()
                        .is_some_and(|mmio| image.producers.last() != Some(&mmio.dst))
                {
                    return Err(invalid("ambiguous legacy scalar forwarding history"));
                }
            }
        }
        image.validate(self, issued.as_deref().or(hardware.as_deref()))?;
        let mut candidate = Self::new(self.id, self.mem.clone(), self._isa, self.endian);
        candidate.hvm = hvm;
        candidate.hardware = hardware;
        if let Some(core) = &self.core {
            candidate.core = Some(core.detached(candidate.hardware().expect("Monitor thread"))?);
        }
        candidate.dma = dma;
        // Debugger attachment belongs to the receiving host session.
        candidate.debugger = self.debugger.clone();
        let Retained {
            paired_gather,
            trace,
            count_write,
            rte,
            guest,
            supervisor,
        } = image.validate_words(
            admitted,
            tracing,
            counting,
            issued.as_deref().or(candidate.hardware()),
        )?;
        if let Some(hw) = candidate.hardware() {
            if hw.idle() && bus_image {
                return Err(invalid("device prefix on an idle thread"));
            }
            if !icache_image && guest_image != (guest.is_some() || hw.guest != [0; 4]) {
                return Err(invalid("guest register version differs"));
            }
            guest_write = guest.filter(|g| g.to_guest);
        }
        image.validate_increments(self, scatter_adds)?;
        image.install(
            &mut candidate,
            floating_point,
            admitted,
            paired_gather,
            scatter_adds,
        );
        candidate.effects.issued = issued;
        *candidate.effects.multiple.get_mut() = multiple;
        candidate.effects.guest_write =
            guest_write.map(|access| (access, access.source(&candidate.old_regs().r)));
        candidate.effects.supervisor = supervisor;
        candidate.effects.rte = rte;
        candidate.effects.trace = trace;
        candidate.effects.packet_count_write = count_write;
        candidate.user_packet_count_access = grant;
        candidate.clocks = clocks;
        // A suspended control transfer can have a different working USR.
        // The effective mask belongs to the last retired packet.
        if active == Some(fp::programmed_enables(candidate.old_regs().usr())) {
            return Err(invalid("redundant FP enable mask"));
        }
        candidate.fp_trap_enables = active;
        if crate::codec::serialize(&candidate.get_state()?).map_err(invalid)?
            != crate::codec::serialize(state).map_err(invalid)?
        {
            return Err(invalid("public registers disagree with private record"));
        }
        candidate.checkpoint_publication = Some(PendingPublication {
            completed: Arc::new(AtomicBool::new(false)),
            physical,
        });
        Ok(candidate)
    }
    pub(crate) fn publication<'scope, 'bindings>(
        &self,
        scope: &'scope CheckpointPublication<'bindings>,
    ) -> Result<CpuPublication<'scope, 'bindings>> {
        match &self.checkpoint_publication {
            Some(pending) if !pending.completed.load(Ordering::Acquire) => scope.prepare_memory(
                self.monitor.clone(),
                pending.physical,
                pending.completed.clone(),
            ),
            _ => Ok(scope.empty()),
        }
    }
    pub(crate) fn restore_private(
        &mut self,
        state: &CpuState,
        emulator: &EmulatorState,
        raw: &BackendContext,
    ) -> Result<()> {
        let mut candidate = self.prepare_private(state, emulator, raw)?;
        let bindings = CheckpointBindings::new(&self.mem, vec![]);
        let scope = bindings.enter()?;
        let publication = candidate.publication(&scope)?;
        if let Some(core) = &self.core {
            if !core.matches(candidate.hardware().expect("validated Monitor thread"))? {
                return Err(invalid(
                    "changing shared Monitor state requires a complete core checkpoint",
                ));
            }
            candidate.core = Some(core.clone());
        }
        publication.commit();
        *self = candidate;
        Ok(())
    }
}

#[cfg(test)]
#[path = "checkpoint_tests.rs"]
mod tests;
