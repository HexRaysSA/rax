//! Word decoding and scalar packet data dependencies.

use super::*;

mod control;
mod extenders;
pub(crate) mod frames;
mod predicates;
mod resources;
mod slots;
mod system;

/// V69 Table 8-15, precise multiple writes to one destination register.
pub(crate) const MULTIPLE_REGISTER_WRITES: u8 = 0x1d;

/// Guard the entire architectural write, including a load's base update.
/// A select used to implement min/max or a mux is an unconditional write,
/// even when one operand happens to be the destination register.
pub(crate) fn scalar_write_predicate(insn: &DecodedInsn) -> Option<PredCond> {
    match insn {
        DecodedInsn::Load { pred, .. }
        | DecodedInsn::LoadAlign { pred, .. }
        | DecodedInsn::LoadUnpack { pred, .. }
        | DecodedInsn::Store { pred, .. }
        | DecodedInsn::StoreImm { pred, .. }
        | DecodedInsn::StoreNew { pred, .. }
        | DecodedInsn::DeallocReturn { pred, .. }
        | DecodedInsn::VLoad { pred, .. }
        | DecodedInsn::VStore { pred, .. } => *pred,
        DecodedInsn::ClearCond { pred, .. } => Some(*pred),
        DecodedInsn::Generated(decoded) => {
            let (sense, pred_new) = opcode::scalar_alu_predicate(decoded.opcode)?;
            Some(PredCond {
                pred: field_u8(decoded, b'u')?,
                sense,
                pred_new,
            })
        }
        _ => None,
    }
}

/// A compound comparison both produces a predicate and transfers on
/// the complete packet aggregate. Its transfer counts as a .new read.
pub(crate) fn new_predicate_source(insn: &DecodedInsn) -> Option<usize> {
    let condition: Option<PredCond> = match insn {
        DecodedInsn::CompoundCmpJump {
            write_pred: Some(pred),
            ..
        } => return Some(*pred as usize),
        DecodedInsn::JumpCond {
            pred,
            pred_new: true,
            ..
        }
        | DecodedInsn::JumpRegCond {
            pred,
            pred_new: true,
            ..
        } => return Some(*pred as usize),
        DecodedInsn::Call { pred, .. } | DecodedInsn::CallReg { pred, .. } => *pred,
        _ => scalar_write_predicate(insn),
    };
    condition
        .filter(|condition| condition.pred_new)
        .map(|condition| condition.pred as usize)
}

/// Predicate-only computations depend on entry registers and immediates.
/// A compare-jump has a separate control effect which stays in slot order.
pub(crate) fn predicate_producer(insn: &DecodedInsn) -> Option<usize> {
    let pred = match *insn {
        DecodedInsn::Cmp { pred, .. } | DecodedInsn::CmpImm { pred, .. } => pred,
        DecodedInsn::CompoundCmpJump {
            write_pred: Some(pred),
            new_value: false,
            ..
        } => pred,
        DecodedInsn::Generated(op) => {
            let &[field] = opcode::scalar_predicate_result(op.opcode) else {
                return None;
            };
            field_u8(&op, field)?
        }
        _ => return None,
    };
    (pred < 4).then_some(pred as usize)
}

/// Raw opcode identification precedes profile admission. Only a word
/// that passes these checks can reach the generated semantic handlers.
#[derive(Clone, Copy, Debug)]
pub(crate) enum OpcodeRestriction {
    Extension(extenders::Violation),
    Revision { opcode: Opcode, minimum: u16 },
    PairOrder,
    RegisterTrap,
    ReservedTrap,
    ReservedGuest,
    ReservedSupervisor,
    InstructionCacheData,
    ThreadPriority,
    ThreadWait,
    Dma,
    MemoryCopy,
    ReservedControl { index: u8, read: bool },
    ControlEncoding,
    ReservedTrace,
    FrameRegister,
    PacketCounter,
    CycleCounter,
    Qtimer,
    FramePair,
}

impl OpcodeRestriction {
    pub(crate) fn warning(self) -> &'static str {
        match self {
            Self::Revision { .. }
            | Self::InstructionCacheData
            | Self::ThreadPriority
            | Self::Dma
            | Self::MemoryCopy
            | Self::ThreadWait
            | Self::RegisterTrap
            | Self::FrameRegister
            | Self::PacketCounter
            | Self::CycleCounter
            | Self::Qtimer => "unsupported_hexagon_revision",
            Self::Extension(why) => why.warning(),
            Self::PairOrder => "unsupported_hvx_pair_order",
            Self::ReservedTrap => "reserved_trap_encoding",
            Self::ReservedGuest => "reserved_guest_register_encoding",
            Self::ReservedSupervisor => "reserved_supervisor_register_encoding",
            Self::ReservedControl { .. } => "reserved_control_register",
            Self::ControlEncoding => "reserved_control_register_encoding",
            Self::ReservedTrace => "reserved_trace_encoding",
            Self::FramePair => "reserved_frame_pair",
        }
    }
}

impl std::fmt::Display for OpcodeRestriction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Revision { opcode, minimum } => {
                write!(f, "{} requires V{minimum}", opcode::opcode_name(*opcode))
            }
            Self::Extension(why) => f.write_str(why.diagnostic()),
            Self::ReservedTrap => f.write_str("reserved bits in trap0"),
            Self::ReservedGuest => f.write_str("reserved G4 fields or odd register pair"),
            Self::ReservedSupervisor => f.write_str("odd supervisor register pair"),
            Self::ReservedControl { index, read } => {
                let access = if *read { "read" } else { "write" };
                write!(f, "reserved control-register {access} C{index}")
            }
            Self::ControlEncoding => {
                f.write_str("reserved control-transfer bits or odd register pair")
            }
            Self::ReservedTrace => f.write_str("reserved trace subfunction or odd register pair"),
            Self::MemoryCopy => f.write_str("MEMCPY requires V66 or later"),
            Self::Dma => f.write_str("DMA requires V68 or later"),
            Self::ThreadWait => f.write_str("WAIT requires V62 or later"),
            Self::ThreadPriority => f.write_str("SETPRIO requires V66 or later"),
            Self::InstructionCacheData => f.write_str("ICDATAW requires V66 or later with ECC"),
            Self::RegisterTrap => f.write_str("register-mapped trap1 requires V65"),
            Self::FrameRegister => {
                f.write_str("FRAMELIMIT and FRAMEKEY require V62 or later among public profiles")
            }
            Self::PacketCounter => {
                f.write_str("PKTCOUNT requires V62 or later among public profiles")
            }
            Self::CycleCounter => f.write_str("UPCYCLE requires V55 or later"),
            Self::Qtimer => f.write_str("UTIMER requires V62 or later among public profiles"),
            Self::FramePair => f.write_str("odd Hexagon frame destination pair"),
            Self::PairOrder => f.write_str("invalid HVX pair order before V69"),
        }
    }
}

pub(crate) fn check_opcode(op: &DecodedOp, isa: HexagonIsa) -> Result<(), OpcodeRestriction> {
    let minimum = opcode::opcode_min_version(op.opcode);
    if isa_version(isa) < minimum {
        return Err(OpcodeRestriction::Revision {
            opcode: op.opcode,
            minimum,
        });
    }
    control::check_operand(op, isa)?;
    frames::check_operand(op)?;
    if !op.supports_hvx_pairs(isa) {
        return Err(OpcodeRestriction::PairOrder);
    }
    Ok(())
}

impl DecodedWord {
    pub(crate) fn unknown(word: u32) -> Self {
        Self {
            insn: DecodedInsn::Unknown(word),
            used_ext: false,
            opcode: None,
        }
    }
}

/// Preserve the public single-word decoder's unknown result for unavailable
/// opcodes. Packet execution and analysis also need the rejection reason.
pub fn decode(word: u32, immext: Option<u32>, isa: HexagonIsa) -> DecodedWord {
    match packet_word(word, immext, isa) {
        Ok((decoded, _)) if immext.is_none() || decoded.used_ext => decoded,
        _ => DecodedWord::unknown(word),
    }
}

pub(crate) fn packet_word(
    word: u32,
    immext: Option<u32>,
    isa: HexagonIsa,
) -> Result<(DecodedWord, Option<u8>), OpcodeRestriction> {
    if let Some(insn) = SystemOperation::decode(word)
        .or(SystemOperation::decode_global(word)?)
        .or(DmaOperation::decode(word, isa)?.map(SystemOperation::Dma))
        .or(IcacheOperation::decode(word, isa)?.map(SystemOperation::InstructionCache))
        .or(TagOperation::decode(word).map(SystemOperation::CacheTag))
        .or(TlbOperation::decode(word)?.map(SystemOperation::Tlb))
        .map(DecodedInsn::System)
        .or(system::decode_exit(word, isa)?)
    {
        if matches!(
            insn,
            DecodedInsn::System(SystemOperation::MemoryCopy { .. })
        ) && isa_version(isa) < 66
        {
            return Err(OpcodeRestriction::MemoryCopy);
        }
        if matches!(
            insn,
            DecodedInsn::System(SystemOperation::Thread {
                command: ThreadCommand::Wait,
                ..
            })
        ) && isa_version(isa) < 62
        {
            return Err(OpcodeRestriction::ThreadWait);
        }
        return Ok((
            DecodedWord {
                insn,
                used_ext: false,
                opcode: None,
            },
            None,
        ));
    }
    if let Some(access) = SupervisorTransfer::decode(word)? {
        if matches!(access.operation, SupervisorOperation::SetPriority { .. })
            && isa_version(isa) < 66
        {
            return Err(OpcodeRestriction::ThreadPriority);
        }
        return Ok(access.decoded());
    }
    if let Some(access) = GuestTransfer::decode(word)? {
        return Ok(access.decoded());
    }
    let Some(mut op) = opcode::decode_word(word) else {
        return Ok((DecodedWord::unknown(word), None));
    };
    op.opcode = branches::for_revision(op.opcode, isa);
    check_opcode(&op, isa)?;
    let used_ext = op.extension_operand(immext)?;
    let insn = if op.opcode == Opcode::J2_trap0 {
        system::trap0(word, &op)?
    } else {
        decode_main(&op, word, immext.filter(|_| used_ext)).0
    };
    if matches!(insn, DecodedInsn::Unknown(_)) {
        // A missing required operand must not select a generic handler.
        return Ok((DecodedWord::unknown(word), None));
    }
    let dst = match insn {
        DecodedInsn::JumpSet { dst, .. } => Some(dst),
        _ => match opcode::SCALAR_RESULT_FIELD[op.opcode as usize] {
            0 => None,
            letter => field_u8(&op, letter),
        },
    };
    Ok((
        DecodedWord {
            insn,
            // Generated opcodes consume the field in their semantic
            // handlers. Their public decode still records the prefix.
            used_ext,
            opcode: Some(op.opcode),
        },
        dst,
    ))
}

/// Every non-extender instruction occupies one position, even on cancellation
/// or when it produces no GPR. V68 PRM §10.10 reserves zero distance and
/// Nt[0]. Reject such fields instead of selecting an unrelated register.
pub(crate) fn scalar_new_source(history: &[Option<u8>], field: u8) -> Option<u8> {
    if !matches!(field, 2 | 4 | 6) {
        return None;
    }
    let index = history.len().checked_sub(usize::from(field >> 1))?;
    history[index]
}

pub(crate) fn scalar_new_field(insn: &DecodedInsn) -> Option<u8> {
    match *insn {
        DecodedInsn::StoreNew { nt, .. } => Some(nt),
        DecodedInsn::Store {
            src, src_new: true, ..
        } => Some(src),
        DecodedInsn::CompoundCmpJump {
            src1,
            new_value: true,
            ..
        } => Some(src1),
        _ => None,
    }
}

/// The JR slot consumed by hintjr participates in issue constraints even
/// though the hint has no control-flow effect (V69 §§3.3.4, 8.7–8.8, p.204).
#[derive(Clone, Copy)]
enum FlowWord {
    Conditional,
    Direct,
    Call,
    ConditionalCall,
    Hint,
    Exclusive,
}

impl FlowWord {
    fn permits(self, next: Self) -> bool {
        use FlowWord::*;
        match self {
            Conditional => matches!(next, Conditional | Direct | Call | ConditionalCall | Hint),
            // After a slot-2 hint only jumps executable in slots 0/1 fit.
            Hint => matches!(next, Conditional | Direct),
            ConditionalCall => matches!(next, Hint),
            Direct | Call | Exclusive => false,
        }
    }
}

/// Transfer positions in the encoded packet, independent of predicate values.
/// V68 Programmer's Reference Manual §8.7, Table 8-12.
#[derive(Default)]
pub(crate) struct PacketRules {
    words: u8,
    slots: u8,
    issue: slots::Slots,
    predicates: predicates::Dependencies,
    pub(crate) issue_error: Option<resources::Violation>,
    end_loops: u8,
    modified_loops: u8,
    setup: bool,
    illegal_with_setup: bool,
    flow: Option<FlowWord>,
    final_word: bool,
    iclass: u8,
    extended: Option<u32>,
    pub(crate) extension_error: Option<extenders::Violation>,
    system: system::Grouping,
    pub(crate) system_error: Option<system::Violation>,
    pub(crate) rte: bool,
    pub(crate) supervisor: Option<SupervisorTransfer>,
    pub(crate) machine: Option<SystemOperation<u8>>,
    pub(crate) guest: Option<GuestTransfer>,
    pub(crate) invalid_guest_group: bool,
    vectors: vector_new::VectorHistory,
    pub(crate) invalid_vector_source: bool,
    temporary: bool,
    pub(crate) invalid_temporary_group: bool,
}

impl PacketRules {
    /// Parse 10 is a loop marker in word zero or one, never an end-of-packet.
    /// A final duplex is a word, including when it immediately follows 10.
    pub(crate) fn word(&mut self, word: u32) -> bool {
        let parse = (word >> 14) & 3;
        self.final_word = parse == 3;
        // For SYSTEM grouping, a class-3 duplex supplies two ALU32
        // companions. All other duplex classes include a load or store.
        self.iclass = if parse == 0 {
            self.issue.duplex();
            if duplex::duplex_iclass(word) == 3 {
                7
            } else {
                3
            }
        } else {
            (word >> 28) as u8
        };
        if self.words >= 4 || (parse == 2 && self.words >= 2) {
            return false;
        }
        if parse == 2 {
            self.end_loops |= 1 << self.words;
        }
        self.words += 1;
        self.end_loops == 0
            || (self.flow.is_none() && !self.setup && self.end_loops & self.modified_loops == 0)
    }

    pub(crate) fn loop_ends(&self) -> (bool, bool) {
        (self.end_loops & 1 != 0, self.end_loops & 2 != 0)
    }

    pub(crate) fn uses_hvx(&self) -> bool {
        self.issue.uses_hvx
    }

    pub(crate) fn valid_histogram(&self) -> bool {
        self.vectors.valid_histogram()
    }

    pub(crate) fn vector_write_conflict(&self, predicates: &[u8; 4]) -> bool {
        self.vectors.write_conflict(predicates)
    }

    pub(crate) fn contested_vectors(&self) -> impl Iterator<Item = (u32, Option<(u8, bool)>)> + '_ {
        self.vectors.contested()
    }

    pub(crate) fn vector_source(&self) -> Option<VectorSource> {
        self.vectors.resolved
    }

    pub(crate) fn accept(
        &mut self,
        insn: &DecodedInsn,
        op: Option<Opcode>,
        isa: HexagonIsa,
    ) -> bool {
        if let DecodedInsn::ImmExt { value } = insn {
            self.extended = Some(*value);
            return true;
        }
        if !self.accept_group(insn, op, isa) {
            return false;
        }
        if op == Some(Opcode::V6_extractw) && !(self.words == 1 && self.final_word) {
            self.issue_error
                .get_or_insert(resources::Violation::Extract);
            return false;
        }
        if let Err(error) = self.issue.claim(
            insn,
            op,
            isa,
            self.final_word,
            self.vectors.resolved == Some(VectorSource::Gather),
        ) {
            self.issue_error.get_or_insert(error);
            return false;
        }
        self.predicates.observe(insn, op);
        true
    }

    fn accept_group(&mut self, insn: &DecodedInsn, op: Option<Opcode>, isa: HexagonIsa) -> bool {
        self.rte |= matches!(insn, DecodedInsn::Rte);
        let extended = self.extended.take().is_some();
        if let Err(error) = self.check_system(insn, op, isa, extended) {
            self.system_error.get_or_insert(error);
            return false;
        }
        if let DecodedInsn::System(operation) = insn {
            self.machine = Some(*operation);
        }
        if let DecodedInsn::SupervisorTransfer(transfer) = insn {
            self.supervisor = Some(*transfer);
        }
        // LLVM G4 TypeCR uses only slot 3, the first occupied slot.
        // Neither the guest transfer nor its operands take an extender.
        if let DecodedInsn::GuestTransfer(transfer) = insn {
            if self.slots != 0 || extended {
                self.invalid_guest_group = true;
                return false;
            }
            self.guest = Some(*transfer);
        } else if self.guest.is_some()
            && matches!(
                insn,
                DecodedInsn::TfrCrR { .. }
                    | DecodedInsn::TfrCrRPair { .. }
                    | DecodedInsn::TfrRrCr { .. }
                    | DecodedInsn::TfrRrCrPair { .. }
                    | DecodedInsn::LoopStartImm { .. }
                    | DecodedInsn::LoopStartReg { .. }
            )
        {
            self.invalid_guest_group = true;
            return false;
        }
        if extended && op.and_then(opcode::extension_field).is_none() {
            self.extension_error = Some(extenders::Violation::Unexpected);
            return false;
        }
        if self.slots >= 4 {
            return false;
        }
        self.slots += 1;
        if !self.vectors.observe(insn, self.final_word) {
            self.invalid_vector_source = true;
            return false;
        }
        // A register rename, temporary load and gather all use the one
        // packet temporary. A paired assignment occupies it just once.
        if matches!(
            insn,
            DecodedInsn::VTemp { .. }
                | DecodedInsn::VLoad {
                    mode: VLoadMode::Temporary,
                    ..
                }
                | DecodedInsn::VGather { .. }
        ) {
            if self.temporary {
                self.invalid_temporary_group = true;
                return false;
            }
            self.temporary = true;
        }
        // The loop-specific destination check works in either encounter
        // order, including a write preceding the word-1 endloop1 marker.
        match insn {
            DecodedInsn::LoopStartImm { .. } | DecodedInsn::LoopStartReg { .. } => {
                self.setup = true
            }
            DecodedInsn::TfrRrCr { dst, .. } | DecodedInsn::TfrRrCrPair { dst, .. } if *dst < 4 => {
                self.modified_loops |= 1 << (*dst / 2)
            }
            DecodedInsn::JumpRegCond { pred_new: true, .. }
            | DecodedInsn::CompoundCmpJump {
                new_value: true, ..
            }
            | DecodedInsn::DeallocReturn { .. } => self.illegal_with_setup = true,
            _ => {}
        }
        if (self.setup && (self.illegal_with_setup || self.end_loops != 0))
            || self.end_loops & self.modified_loops != 0
        {
            return false;
        }
        let next = match insn {
            DecodedInsn::JumpCond { .. }
            | DecodedInsn::CompoundCmpJump {
                new_value: false,
                write_pred: Some(_),
                ..
            } => FlowWord::Conditional,
            DecodedInsn::Jump { .. } => FlowWord::Direct,
            DecodedInsn::Call { pred: None, .. } => FlowWord::Call,
            DecodedInsn::Call { pred: Some(_), .. } => FlowWord::ConditionalCall,
            DecodedInsn::HintJumpReg { .. } => {
                // Slots descend in encoding order. Only slot 3 can precede
                // a slot-2 hint, and the hint takes no extended immediate.
                if self.slots > 2 || extended {
                    return false;
                }
                FlowWord::Hint
            }
            DecodedInsn::JumpReg { .. }
            | DecodedInsn::JumpRegCond { .. }
            | DecodedInsn::CallReg { .. }
            | DecodedInsn::DeallocReturn { .. }
            | DecodedInsn::CompoundCmpJump { .. }
            | DecodedInsn::JumpSet { .. }
            | DecodedInsn::JumpRegZero { .. }
            | DecodedInsn::Trap1 { .. }
            | DecodedInsn::Rte
            | DecodedInsn::Trap0 { .. } => FlowWord::Exclusive,
            _ => return true,
        };
        if self.end_loops != 0 {
            return false;
        }
        self.flow = Some(match self.flow {
            None => next,
            Some(first) if first.permits(next) => FlowWord::Exclusive,
            Some(_) => return false,
        });
        true
    }
}

/// The suspended direct packet already stores the first two Parse fields.
/// Its final word can be either an ordinary word (11) or a duplex (00).
pub(crate) fn loop_ends(first: Option<u32>, second: Option<u32>) -> (bool, bool) {
    (first == Some(2) && second.is_some(), second == Some(2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trap1_register_forms_and_split_service_immediate() {
        use HexagonIsa::*;
        // LLVM 22 J2_trap1: Rx bits 20..16 and Ii bits 12..8,4..2.
        // Old assemblers also emit the implicit R0 encoding.
        for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
            for reg in 0..32u8 {
                for imm in 0..=u8::MAX {
                    let word = 0x5480_c000
                        | u32::from(reg) * 65536
                        | u32::from(imm / 8) * 256
                        | u32::from(imm % 8) * 4;
                    if reg != 0 && matches!(isa, V4 | V5 | V55 | V60 | V62) {
                        assert!(matches!(
                            packet_word(word, None, isa),
                            Err(OpcodeRestriction::RegisterTrap)
                        ));
                    } else {
                        assert!(matches!(decode(word, None, isa).insn,
                            DecodedInsn::Trap1 { reg: r, imm: i } if r == reg && i == imm));
                    }
                }
            }
        }
        for bit in [0, 1, 5, 6, 7, 13, 21, 22] {
            assert!(!matches!(
                decode(0x5480_c10c | (1 << bit), None, V69).insn,
                DecodedInsn::Trap1 { .. }
            ));
        }
    }

    #[test]
    fn scalar_revision_inventory_enforces_all_public_profiles() {
        use super::opcode::{ENCODINGS_BY_ICLASS, ENCODINGS_MISC, EncClass, opcode_name};
        use HexagonIsa::*;
        let profiles = [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69];
        // Count full-width words independently of packet grouping. The
        // four old-predicate hint words already have a plain pre-V60 form.
        let mut totals = [0; 10];
        let mut words = 0;
        for enc in ENCODINGS_BY_ICLASS
            .into_iter()
            .flatten()
            .chain(ENCODINGS_MISC)
        {
            if enc.class != EncClass::Normal {
                continue;
            }
            words += 1;
            let parse = if enc.opcode == Opcode::A4_ext {
                0x4000
            } else {
                0xc000
            };
            let word = enc.value | parse;
            let prefix = opcode::extension_field(enc.opcode)
                .and_then(|(_, mandatory)| mandatory.then_some(0));
            let mut recognized = false;
            for (index, isa) in profiles.into_iter().enumerate() {
                match packet_word(word, prefix, isa) {
                    Ok((decoded, _)) => {
                        let expected = match (isa, enc.opcode) {
                            (V4 | V5 | V55, Opcode::J2_jumptpt) => Opcode::J2_jumpt,
                            (V4 | V5 | V55, Opcode::J2_jumpfpt) => Opcode::J2_jumpf,
                            (V4 | V5 | V55, Opcode::J2_jumprtpt) => Opcode::J2_jumprt,
                            (V4 | V5 | V55, Opcode::J2_jumprfpt) => Opcode::J2_jumprf,
                            _ => enc.opcode,
                        };
                        assert_eq!(decoded.opcode, Some(expected), "{word:#x} {isa:?}");
                        totals[index] += 1;
                        recognized = true;
                    }
                    Err(OpcodeRestriction::Revision { opcode, .. }) => {
                        assert_eq!(opcode, enc.opcode);
                        assert!(!recognized, "non-monotone {} {isa:?}", opcode_name(opcode));
                        assert!(decode(word, None, isa).opcode.is_none());
                    }
                    Err(other) => panic!("{} {isa:?}: {other}", opcode_name(enc.opcode)),
                }
            }
        }
        assert_eq!(words, 1596);
        assert_eq!(
            totals,
            [1469, 1536, 1537, 1549, 1555, 1556, 1560, 1586, 1594, 1594]
        );
    }

    #[test]
    fn hvx_revision_inventory_enforces_all_public_profiles() {
        use super::opcode::{ENCODINGS_BY_ICLASS, ENCODINGS_MISC, EncClass};
        use HexagonIsa::*;
        let profiles = [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69];
        // Cumulative opcode counts from the pinned LLVM UseHVXVnn
        // predicates. This checks word recognition independently of packet
        // grouping, e.g. a .new store still needs a same-packet producer.
        let mut totals = [0; 10];
        for enc in ENCODINGS_BY_ICLASS
            .into_iter()
            .flatten()
            .chain(ENCODINGS_MISC)
        {
            if enc.class != EncClass::ExtMmvec {
                continue;
            }
            let word = enc.value | 0xc000;
            let mut first = None;
            for (index, isa) in profiles.into_iter().enumerate() {
                let recognized = decode(word, None, isa).opcode;
                if let Some(op) = recognized {
                    assert_eq!(op, enc.opcode);
                    first.get_or_insert(isa);
                    totals[index] += 1;
                } else {
                    assert!(
                        first.is_none(),
                        "non-monotone HVX gate {:?} {isa:?}",
                        enc.opcode
                    );
                    assert!(
                        matches!(
                            packet_word(word, None, isa),
                            Err(OpcodeRestriction::Revision { .. })
                        ),
                        "{:?} {isa:?}",
                        enc.opcode
                    );
                }
            }
        }
        assert_eq!(totals, [0, 0, 0, 380, 471, 513, 519, 519, 590, 597]);
    }

    #[test]
    fn scalar_new_fields_address_instructions_without_wrap_or_pair_selection() {
        let history = [Some(31), None, Some(0)];
        for field in 0..8 {
            let expected = match field {
                2 => Some(0),
                6 => Some(31),
                _ => None,
            };
            assert_eq!(scalar_new_source(&history, field), expected);
            assert_eq!(scalar_new_source(&[], field), None);
        }
    }

    #[test]
    fn scalar_destinations_exclude_address_updates_and_pairs() {
        for (word, dst) in [
            (0x9b81_4024, Some(4)), // R4=memw(R1++#4)
            (0x9b81_5404, Some(4)), // R4=memw(R1=##0x10)
            (0x7505_4000, None),    // predicate only
            (0x7e00_4045, Some(5)), // if(P0) R5=#2
            (0xef02_c3c1, Some(1)), // Rx+=sfmpy(Rs,Rt):lib
            (0x9201_d004, None),    // R5:4=memd_locked(R1)
            (0xa1a2_d200, None),    // memw(R2)=R4.new
        ] {
            assert_eq!(
                packet_word(word, (word == 0x9b81_5404).then_some(0), HexagonIsa::V68)
                    .unwrap()
                    .1,
                dst,
                "{word:08x}"
            );
        }
    }
}
