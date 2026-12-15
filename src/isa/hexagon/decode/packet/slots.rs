//! V69 §§3.3.4, 3.3.6 and 10.3. The binary packet is already ordered
//! by decreasing slot number. Never reshuffle it to make it fit.
use super::resources::{Compute, Port, Resources, Slot, Violation};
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

// This constraint applies even when the compute allocator could place
// both operations on disjoint units. Keep the first non-neutral kind.
#[derive(Clone, Copy, Default)]
enum NarrowPeer {
    #[default]
    Other,
    Shift,
    Conflict,
}

impl NarrowPeer {
    fn observe(&mut self, opcode: Opcode) -> Result<(), Violation> {
        use NarrowPeer::*;
        match (*self, narrow_peer(opcode)) {
            (Shift, Conflict) | (Conflict, Shift) => Err(Violation::Compute),
            (Other, current) => {
                *self = current;
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

#[derive(Default)]
pub(super) struct Slots {
    unavailable: u8,
    duplex_remaining: u8,
    one: Slot,
    resources: Resources,
    narrow: NarrowPeer,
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
        gather_source: bool,
    ) -> Result<(), Violation> {
        let revision = isa_version(isa);
        let mut mask = allowed(insn, op, isa);
        let duplex = self.duplex_remaining != 0;
        if duplex {
            self.duplex_remaining -= 1;
            mask &= 1 << self.duplex_remaining;
        }
        let issue = op.and_then(|code| vector_issue(code, revision));
        let current = Slot::classify(insn, issue.map_or(Port::None, |(_, port)| port));
        // Gather always issues in slot 1. Its per-instruction definition
        // drops a lone gather, without an implicit memory transaction.
        if current == Slot::Gather {
            if self.one != Slot::Empty {
                return Err(Violation::Indexed);
            }
            mask &= 2;
        } else if current == Slot::Scatter && !final_word {
            return Err(Violation::Indexed);
        } else if final_word && current.memory() {
            mask &= 1;
        }
        // Check the memory pairing before placement to diagnose an
        // unavailable second VMEM slot even if the core mask also fails.
        if self.one != Slot::Empty || current == Slot::Unaligned {
            self.one.check_pair(current, revision, gather_source)?;
        }
        // A single scalar memory access occupies slot 0 unless a dedicated
        // slot-0 operation follows (e.g. a new-value compare-jump, §8.6).
        // Duplex halves already have their positions fixed by the format.
        if !duplex && self.one.memory() && !current.memory() && mask != 1 {
            return Err(Violation::Slots);
        }
        let slot = self.assign(mask).ok_or(Violation::Slots)?;
        if slot == 2 {
            self.one = current;
        }
        if let (Some((compute, _)), Some(code)) = (issue, op) {
            if revision >= 69 {
                self.narrow.observe(code)?;
            }
            self.resources.claim(compute)?;
        }
        Ok(())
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

#[cfg(test)]
#[test]
fn hvx_issue_classes_match_decoded_memory_ports_for_every_revision() {
    use HexagonIsa::*;
    let mut total = 0;
    for encoding in opcode::ENCODINGS_BY_ICLASS
        .iter()
        .flat_map(|group| group.iter())
    {
        let op = encoding.opcode;
        let vector = encoding.class == opcode::EncClass::ExtMmvec;
        assert_eq!(vector_issue(op, 69).is_some(), vector, "{op:?}");
        if !vector {
            continue;
        }
        total += 1;
        for isa in [V60, V62, V65, V66, V67, V68, V69] {
            let revision = isa_version(isa);
            if revision < opcode::opcode_min_version(op) {
                continue;
            }
            let decoded = decode(encoding.value | 0xc000, None, isa);
            assert_eq!(decoded.opcode, Some(op), "{isa:?} {op:?}");
            let port = match decoded.insn {
                DecodedInsn::VLoad { aligned: false, .. }
                | DecodedInsn::VStore { aligned: false, .. } => Port::Unaligned,
                DecodedInsn::VLoad { .. } | DecodedInsn::VGather { .. } => Port::Load,
                DecodedInsn::VStore { .. } | DecodedInsn::VScatter { .. } => Port::Store,
                _ => Port::None,
            };
            assert_eq!(
                vector_issue(op, revision).unwrap().1,
                port,
                "{isa:?} {op:?}"
            );
        }
    }
    assert_eq!(total, 530);
}
