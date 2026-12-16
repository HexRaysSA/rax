//! V69 §§3.3.4, 3.3.6 and 10.3. The binary packet is already ordered
//! by decreasing slot number. Never reshuffle it to make it fit.
use super::resources::{Compute, Port, Resources, Slot, Violation};
use super::*;

include!("../../generated/issue.rs");

pub(super) fn allowed(insn: &DecodedInsn, op: Option<Opcode>, isa: HexagonIsa) -> u8 {
    match insn {
        // These formats are decoded outside the imported user-mode table.
        DecodedInsn::System(operation) => operation.slots(),
        DecodedInsn::SupervisorTransfer(_)
        | DecodedInsn::GuestTransfer(_)
        | DecodedInsn::Trace(_) => 0b1000,
        DecodedInsn::Rte | DecodedInsn::Breakpoint | DecodedInsn::Trap1 { .. } => 0b0100,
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

#[derive(Clone, Copy)]
enum Dependency {
    None,
    Predicate(u8),
    Single,
    Pair,
}

#[derive(Default)]
struct VectorDependencies {
    q: u8,
    load: u32,
    assignment: u32,
    accumulators: u32,
    matrix: u32,
}

impl VectorDependencies {
    fn observe(&mut self, insn: &DecodedInsn, opcode: Opcode) -> Result<(), Violation> {
        let pair = |base: u8| 3u32 << (base & !1);
        match *insn {
            DecodedInsn::VLoad {
                dst,
                mode: VLoadMode::Temporary,
                ..
            } => self.load |= 1 << dst,
            DecodedInsn::VTemp { dst, high, .. } => {
                self.assignment |= if high.is_some() { pair(dst) } else { 1 << dst };
            }
            DecodedInsn::Unknown(word) => {
                let dependency = vector_dependency(opcode);
                if matches!(dependency, Dependency::None) {
                    return Ok(());
                }
                let op = opcode::decode_word(word).ok_or(Violation::Slots)?;
                let field = |letter| field_u8(&op, letter).ok_or(Violation::Slots);
                match dependency {
                    Dependency::Predicate(letter) => {
                        let bit = 1u8 << field(letter)?;
                        if self.q & bit != 0 {
                            return Err(Violation::PredicateWrite);
                        }
                        self.q |= bit;
                    }
                    Dependency::Single => self.accumulators |= 1 << field(b'x')?,
                    Dependency::Pair => {
                        let mask = pair(field(b'x')?);
                        self.accumulators |= mask;
                        if matches!(
                            opcode,
                            Opcode::V6_v6mpyhubs10_vxx | Opcode::V6_v6mpyvubs10_vxx
                        ) {
                            self.matrix |= mask;
                        }
                    }
                    Dependency::None => {}
                }
            }
            _ => {}
        }
        // V69 HVX §4.2 excludes temporary loads. The 3×3 multiply in
        // §6.7 also excludes a temporary assignment as the accumulator.
        if self.load & self.accumulators != 0 || self.assignment & self.matrix != 0 {
            return Err(Violation::TemporaryAccumulator);
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Slots {
    pub(super) uses_hvx: bool,
    unavailable: u8,
    duplex_remaining: u8,
    one: Slot,
    resources: Resources,
    narrow: NarrowPeer,
    dependencies: VectorDependencies,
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
        self.uses_hvx |= issue.is_some();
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
        // V69 §§5.4–5.7 and 8.6. A second memory effect need not
        // be an ST-class operation. Check the encoding before evaluating
        // predicates or resolving a forwarded data register.
        if self.one == Slot::ScalarStore && op.is_some_and(excludes_slot_one_store) {
            return Err(Violation::StoreCompanion);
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
            self.dependencies.observe(insn, code)?;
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
fn scalar_store_companions_match_the_decoded_instruction_classes() {
    // Check the schedule independently of the generated opcode names.
    // Predicate forwarding by itself does not select the NV class.
    let mut total = 0;
    for enc in opcode::ENCODINGS_BY_ICLASS
        .iter()
        .flat_map(|group| group.iter())
        .chain(opcode::ENCODINGS_MISC)
    {
        let op = enc.opcode;
        let prefix = opcode::extension_field(op).and_then(|(_, mandatory)| mandatory.then_some(0));
        let word = decode(enc.value | 0xc000, prefix, HexagonIsa::V69);
        let restricted = scalar_new_field(&word.insn).is_some()
            || matches!(
                word.insn,
                DecodedInsn::MemOp { .. } | DecodedInsn::DeallocReturn { .. }
            )
            || op == Opcode::Y2_dcfetchbo;
        assert_eq!(excludes_slot_one_store(op), restricted, "{op:?}");
        total += usize::from(restricted);
    }
    assert_eq!(total, 154);
    let mut returns = 0;
    for enc in opcode::SUBINSN_L2 {
        // Class 5 has an ALU companion and an L2 subinstruction in slot 0.
        let word = 0x4855_2000 | enc.value;
        let (_, low) = decode_duplex(word, HexagonIsa::V69).unwrap();
        assert_eq!(low.opcode, Some(enc.opcode));
        let restricted = matches!(low.insn, DecodedInsn::DeallocReturn { .. });
        assert_eq!(
            excludes_slot_one_store(enc.opcode),
            restricted,
            "{:?}",
            enc.opcode
        );
        returns += usize::from(restricted);
    }
    assert_eq!(returns, 5);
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
    assert_eq!(total, 597);
}
