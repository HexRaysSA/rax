//! Word decoding and scalar packet data dependencies.

use super::*;

/// V68 Table 8-15, precise multiple writes to a general register.
pub(crate) const MULTIPLE_GPR_WRITES: u8 = 0x1d;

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
        DecodedInsn::Unknown(word) => {
            let decoded = opcode::decode_word(*word)?;
            let (sense, pred_new) = opcode::scalar_alu_predicate(decoded.opcode)?;
            Some(PredCond {
                pred: field_u8(&decoded, b'u')?,
                sense,
                pred_new,
            })
        }
        _ => None,
    }
}

/// Preserve the public single-word decoder. Packet consumers also need the
/// architectural destination encoded by this word, independently of writeback.
pub fn decode(word: u32, immext: Option<u32>, isa: HexagonIsa) -> DecodedWord {
    packet_word(word, immext, isa).0
}

pub(crate) fn packet_word(
    word: u32,
    immext: Option<u32>,
    isa: HexagonIsa,
) -> (DecodedWord, Option<u8>) {
    let Some(op) = opcode::decode_word(word).filter(|op| op.supports_hvx_pairs(isa)) else {
        return (
            DecodedWord {
                insn: DecodedInsn::Unknown(word),
                used_ext: false,
                opcode: None,
            },
            None,
        );
    };
    let (insn, used_ext) = decode_main(&op, word, immext);
    let dst = match insn {
        DecodedInsn::JumpSet { dst, .. } => Some(dst),
        _ => match opcode::SCALAR_RESULT_FIELD[op.opcode as usize] {
            0 => None,
            letter => field_u8(&op, letter),
        },
    };
    (
        DecodedWord {
            insn,
            used_ext,
            opcode: Some(op.opcode),
        },
        dst,
    )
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

/// Transfer positions in the encoded packet, independent of predicate values.
/// Only a conditional direct jump or predicate-producing compare-jump may
/// precede another jump. An ordinary direct jump or direct call may follow it.
/// V68 Programmer's Reference Manual §8.7, Table 8-12.
#[derive(Default)]
pub(crate) struct PacketRules {
    words: u8,
    slots: u8,
    end_loops: u8,
    modified_loops: u8,
    setup: bool,
    illegal_with_setup: bool,
    seen: bool,
    permits_second: bool,
    final_word: bool,
    alu_class: bool,
    extended: bool,
    incompatible_with_locked: bool,
    pub(crate) invalid_locked_group: bool,
}

impl PacketRules {
    /// Parse 10 is a loop marker in word zero or one, never an end-of-packet.
    /// A final duplex is a word, including when it immediately follows 10.
    pub(crate) fn word(&mut self, word: u32) -> bool {
        let parse = (word >> 14) & 3;
        self.final_word = parse == 3;
        // V68 Table 10-6, ALU32 and XTYPE. F2 operations in the latter
        // class are excluded below. Extenders do not occupy a slot.
        // Slot order is descending. Only the first two occupied slots
        // can be 3 or 2, the legal XTYPE positions.
        self.alu_class = matches!(word >> 28, 7 | 0xb | 0xf)
            || (self.slots < 2 && matches!(word >> 28, 8 | 0xc..=0xe));
        if self.words >= 4 || (parse == 2 && self.words >= 2) {
            return false;
        }
        if parse == 2 {
            self.end_loops |= 1 << self.words;
        }
        self.words += 1;
        self.end_loops == 0
            || (!self.seen && !self.setup && self.end_loops & self.modified_loops == 0)
    }

    pub(crate) fn loop_ends(&self) -> (bool, bool) {
        (self.end_loops & 1 != 0, self.end_loops & 2 != 0)
    }

    pub(crate) fn accept(&mut self, insn: &DecodedInsn) -> bool {
        if matches!(insn, DecodedInsn::ImmExt { .. }) {
            self.extended = true;
            return true;
        }
        let extended = std::mem::take(&mut self.extended);
        if self.slots >= 4 {
            return false;
        }
        self.slots += 1;
        // V68 §3.3.4. Locked operations execute in slot 0 (last word).
        // No other memory access, jump or FP instruction may co-issue.
        if matches!(
            insn,
            DecodedInsn::LoadLocked { .. }
                | DecodedInsn::StoreCond {
                    success_pred: Some(_),
                    ..
                }
        ) && (extended || !self.final_word || self.incompatible_with_locked)
        {
            self.invalid_locked_group = true;
            return false;
        }
        self.incompatible_with_locked |= !self.alu_class
            || matches!(insn,
            DecodedInsn::Unknown(word) if opcode::decode_word(*word)
                .is_none_or(|decoded| opcode::opcode_name(decoded.opcode).starts_with("F2_")));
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
        let (first, second) = match insn {
            DecodedInsn::JumpCond { .. }
            | DecodedInsn::CompoundCmpJump {
                new_value: false,
                write_pred: Some(_),
                ..
            } => (true, true),
            DecodedInsn::Jump { .. } | DecodedInsn::Call { .. } => (false, true),
            DecodedInsn::JumpReg { .. }
            | DecodedInsn::JumpRegCond { .. }
            | DecodedInsn::CallReg { .. }
            | DecodedInsn::DeallocReturn { .. }
            | DecodedInsn::CompoundCmpJump { .. }
            | DecodedInsn::JumpSet { .. }
            | DecodedInsn::JumpRegZero { .. }
            | DecodedInsn::Trap0 => (false, false),
            _ => return true,
        };
        let valid = self.end_loops == 0 && (!self.seen || self.permits_second && second);
        self.permits_second = !self.seen && first;
        self.seen = true;
        valid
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
                packet_word(word, None, HexagonIsa::V68).1,
                dst,
                "{word:08x}"
            );
        }
    }
}
