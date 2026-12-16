//! V69 §§6.1.3–4. A predicate result can be ready for .new without
//! being eligible for auto-AND. Accesses are checked after both duplex
//! halves and every ordinary slot, independently of encounter order.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Violation {
    Missing,
    Late,
    Packed,
    Conflict,
    Loop,
}

impl Violation {
    pub(crate) fn warning(self) -> &'static str {
        match self {
            Self::Missing => "unresolved_new_predicate",
            Self::Late => "late_new_predicate",
            Self::Packed => "packed_new_predicate",
            Self::Conflict => "conflicting_predicate_writes",
            Self::Loop => "endloop_p3_auto_and",
        }
    }

    pub(crate) fn diagnostic(self) -> &'static str {
        match self {
            Self::Missing => "missing Hexagon .new predicate producer",
            Self::Late => "ineligible Hexagon .new predicate producer",
            Self::Packed => "packed predicate control write is not a .new producer",
            Self::Conflict => "conflicting Hexagon predicate writes",
            Self::Loop => "endloop forbids predicate auto-AND on P3",
        }
    }
}

/// Four-bit sets, one bit per predicate register.
#[derive(Default)]
pub(super) struct Dependencies {
    reads: u8,
    writes: u8,
    repeated: u8,
    exclusive: u8,
    late: u8,
    packed: bool,
}

impl Dependencies {
    fn record(&mut self, mask: u8, can_forward: bool, can_and: bool) {
        self.repeated |= mask & self.writes;
        self.writes |= mask;
        if !can_forward {
            self.late |= mask;
        }
        if !can_and {
            self.exclusive |= mask;
        }
    }

    pub(super) fn observe(&mut self, insn: &DecodedInsn, op: Option<Opcode>) {
        use Opcode::*;
        // Ordinary fallback arithmetic has no predicate operands. Avoid
        // decoding the same opaque word again for unrelated instructions.
        let opaque = matches!(insn, DecodedInsn::Unknown(_));
        if (!opaque || op.is_some_and(|code| opcode::scalar_alu_predicate(code).is_some()))
            && let Some(index) = new_predicate_source(insn)
        {
            self.reads |= 1 << index;
        }
        if (!opaque || op.is_some_and(|code| !opcode::scalar_predicate_result(code).is_empty()))
            && let Some(index) = predicate_producer(insn)
        {
            let exclusive = matches!(
                op,
                Some(
                    C2_tfrrp
                        | F2_sfcmpeq
                        | F2_sfcmpge
                        | F2_sfcmpgt
                        | F2_sfcmpuo
                        | F2_dfcmpeq
                        | F2_dfcmpge
                        | F2_dfcmpgt
                        | F2_dfcmpuo
                )
            );
            self.record(1 << index, true, !exclusive);
            return;
        }

        // Each of these writes is too late for .new and cannot auto-AND.
        let mask = match *insn {
            DecodedInsn::TfrRrCr { dst: 4, .. } | DecodedInsn::TfrRrCrPair { dst: 4, .. } => {
                self.packed = true;
                0xf
            }
            DecodedInsn::LoopStartImm { lpcfg: Some(_), .. }
            | DecodedInsn::LoopStartReg { lpcfg: Some(_), .. } => 1 << 3,
            DecodedInsn::System(SystemOperation::L2Address {
                predicate: Some(p), ..
            }) => 1 << p,
            DecodedInsn::StoreCond {
                success_pred: Some(p),
                ..
            } => 1 << p,
            DecodedInsn::Unknown(word) => {
                let field = match op {
                    Some(S2_cabacdecbin) => return self.record(1, false, false),
                    Some(A4_addp_c | A4_subp_c) => b'x',
                    Some(A5_ACS | A6_vminub_RdP | F2_sfinvsqrta | F2_sfrecipa) => b'e',
                    Some(A4_tlbmatch) => b'd',
                    _ => return,
                };
                let Some(p) = opcode::decode_word(word).and_then(|op| field_u8(&op, field)) else {
                    return;
                };
                1 << p
            }
            _ => return,
        };
        self.record(mask, false, false);
    }
}

impl PacketRules {
    /// Actual packet results, excluding temporary old/new views created
    /// by the lifter for ordinary predicate reads.
    pub(crate) fn predicate_writes(&self) -> u8 {
        self.predicates.writes
    }

    pub(crate) fn predicate_error(&self) -> Option<Violation> {
        let p = &self.predicates;
        if p.repeated & p.exclusive != 0 {
            Some(Violation::Conflict)
        } else if self.end_loops != 0 && p.repeated & (1 << 3) != 0 {
            Some(Violation::Loop)
        } else if p.reads & p.late != 0 {
            Some(if p.packed {
                Violation::Packed
            } else {
                Violation::Late
            })
        } else if p.reads & !p.writes != 0 {
            Some(Violation::Missing)
        } else {
            None
        }
    }
}
