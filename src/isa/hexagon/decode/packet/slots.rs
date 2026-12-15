//! V69 §§3.3.4, 3.3.6 and 10.3. The binary packet is already ordered
//! by decreasing slot number. Never reshuffle it to make it fit.
use super::*;

include!("../../generated/issue.rs");

pub(super) fn allowed(insn: &DecodedInsn, op: Option<Opcode>, isa: HexagonIsa) -> u8 {
    match insn {
        // These formats are decoded outside the imported user-mode table.
        DecodedInsn::GuestTransfer(_) | DecodedInsn::Trace(_) => 0b1000,
        DecodedInsn::Breakpoint | DecodedInsn::Trap1 { .. } => 0b0100,
        // A missing opcode has a separate unsupported-instruction path.
        _ => op.map_or(0b1111, |code| core_slots(code, isa_version(isa))),
    }
}

#[derive(Default)]
pub(super) struct Slots {
    unavailable: u8,
    duplex_remaining: u8,
    memory_in_one: bool,
}

impl Slots {
    pub(super) fn duplex(&mut self) {
        self.duplex_remaining = 2;
    }

    fn assign(&mut self, mask: u8) -> Option<u8> {
        let candidates = mask & !self.unavailable;
        if candidates == 0 {
            return None;
        }
        // Taking the highest candidate leaves every lower choice available
        // to the suffix. This is sufficient for a fixed-order sequence.
        let bit = 1u8 << candidates.ilog2();
        self.unavailable = !(bit - 1);
        Some(bit)
    }

    pub(super) fn claim(
        &mut self,
        insn: &DecodedInsn,
        op: Option<Opcode>,
        isa: HexagonIsa,
        final_word: bool,
    ) -> bool {
        let mut mask = allowed(insn, op, isa);
        let duplex = self.duplex_remaining != 0;
        if duplex {
            self.duplex_remaining -= 1;
            mask &= 1 << self.duplex_remaining;
        }
        // A lone memory instruction must occupy slot 0. A second memory
        // instruction or a dedicated slot-0 operation can force it into
        // slot 1 (e.g. the load in a load-compare-jump packet, §8.6).
        // Duplex halves already have their positions fixed by the format.
        let memory = matches!(
            insn,
            DecodedInsn::VLoad { .. }
                | DecodedInsn::VStore { .. }
                | DecodedInsn::VScatter { .. }
                | DecodedInsn::VGather { .. }
        ) || crate::isa::hexagon::memory_access::scalar_memory_access(insn).is_some();
        if final_word && memory && !matches!(insn, DecodedInsn::VGather { .. }) {
            mask &= 1;
        }
        if self.memory_in_one && !memory && mask != 1 {
            return false;
        }
        let Some(slot) = self.assign(mask) else {
            return false;
        };
        self.memory_in_one = !duplex && slot == 2 && memory;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descending_slot_assignment_matches_every_ordered_subset() {
        // Independent reference: select any subset of the four physical
        // slots, then put the words into its strictly descending order.
        for len in 1..=4usize {
            let layouts: Vec<Vec<u8>> = (0..16u8)
                .filter(|bits| bits.count_ones() as usize == len)
                .map(|bits| {
                    (0..4)
                        .rev()
                        .map(|n| 1u8 << n)
                        .filter(|b| bits & b != 0)
                        .collect()
                })
                .collect();
            for packed in 0..1u32 << (4 * len) {
                let masks = [0, 4, 8, 12].map(|shift| ((packed >> shift) & 0xf) as u8);
                let exists = layouts
                    .iter()
                    .any(|layout| layout.iter().zip(masks).all(|(&bit, mask)| bit & mask != 0));
                let mut slots = Slots::default();
                let accepted = masks[..len]
                    .iter()
                    .all(|&mask| slots.assign(mask).is_some());
                assert_eq!(accepted, exists, "{:?}", &masks[..len]);
            }
        }
    }

    #[test]
    fn only_direct_jump_and_compound_compare_forms_widen_in_v62() {
        let mut widened = 0;
        for encoding in opcode::ENCODINGS_BY_ICLASS
            .iter()
            .flat_map(|group| group.iter())
        {
            let op = encoding.opcode;
            let early = core_slots(op, 60);
            let late = core_slots(op, 62);
            if early != late {
                assert_eq!((early, late), (0xc, 0xf));
                assert!(matches!(encoding.value >> 28, 1 | 5), "{op:?}");
                widened += 1;
            }
        }
        assert_eq!(widened, 81);
    }
}
