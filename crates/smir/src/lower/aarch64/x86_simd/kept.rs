//! Values that stay in V16 to V31 from one instruction to the next.
//!
//! Most of the vector state is in memory, and every instruction writes its
//! results back. The scratch registers still hold the values that the
//! instruction loaded or stored last. The region emitter carries this knowledge
//! to the next instruction, which then does not load them again.
//!
//! A kept value always equals its copy in memory, so code can leave the region
//! or forget the value at any point without a write.

use crate::abi::aarch64::x86_guest::X86A64ExtState;

use super::super::{A64_STATE_REG, Aarch64Lowerer};

/// A value of 16 bytes that later code can use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KeptValue {
    /// The part of a vector register at this offset in the extension state.
    Field(u16),
    Const([u8; 16]),
}

impl KeptValue {
    /// The value of a field of the extension state, if it is one that can be
    /// kept: a complete 128-bit part of ZMM0 to ZMM31.
    pub(super) fn field(offset: u16, bytes: u8) -> Option<Self> {
        let is_part = bytes == 16 && i32::from(offset) < X86A64ExtState::K_OFFSET;
        is_part.then_some(Self::Field(offset))
    }

    /// The number of the ZMM register that the value is a part of.
    fn vector(self) -> Option<u8> {
        const ZMM_HIGH: u16 = X86A64ExtState::ZMM_HIGH_OFFSET as u16;
        const ZMM_EXT: u16 = X86A64ExtState::ZMM_EXT_OFFSET as u16;
        let Self::Field(offset) = self else {
            return None;
        };
        let register = match offset {
            0..ZMM_HIGH => offset / 16,
            ZMM_HIGH..ZMM_EXT => (offset - ZMM_HIGH) / 32,
            _ => 16 + (offset - ZMM_EXT) / 64,
        };
        Some(register as u8)
    }
}

/// The values in V16 to V31 at one position of a region.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in super::super) struct KeptValues {
    /// Values and their registers. The values that code used last are at the
    /// end. Each value occurs once, but a register can hold equal values.
    entries: Vec<(KeptValue, u8)>,
}

impl KeptValues {
    /// The register with a value.
    pub(super) fn register(&self, value: KeptValue) -> Option<u8> {
        let entry = self.entries.iter().find(|(other, _)| *other == value);
        entry.map(|(_, register)| *register)
    }

    /// Record that `register` holds `value`.
    pub(super) fn insert(&mut self, value: KeptValue, register: u8) {
        self.entries.retain(|(other, _)| *other != value);
        self.entries.push((value, register));
    }

    /// Forget what a register holds, because it receives another value.
    pub(in super::super) fn forget_register(&mut self, register: u8) {
        self.entries.retain(|(_, other)| *other != register);
    }

    /// Forget a value, because the field gets another one.
    pub(super) fn forget_value(&mut self, value: KeptValue) {
        self.entries.retain(|(other, _)| *other != value);
    }

    /// Forget the parts of the ZMM registers in a bit mask.
    pub(super) fn forget_vectors(&mut self, registers: u32) {
        self.entries.retain(|(value, _)| {
            let vector = value.vector();
            vector.is_none_or(|vector| registers >> vector & 1 == 0)
        });
    }

    pub(in super::super) fn clear(&mut self) {
        self.entries.clear();
    }

    /// The register among those in a bit mask whose value is the least useful
    /// one: a register without a kept value, or else the one that code has not
    /// used for the longest time.
    pub(super) fn coldest(&self, registers: u32) -> Option<u8> {
        (0..32)
            .filter(|register| registers >> register & 1 != 0)
            .min_by_key(|register| {
                let last_use = self
                    .entries
                    .iter()
                    .rposition(|(_, other)| other == register);
                last_use.map_or(0, |position| position + 1)
            })
    }

    /// Whether a register holds a kept value.
    pub(super) fn is_used(&self, register: u8) -> bool {
        self.entries.iter().any(|(_, other)| *other == register)
    }

    /// Whether the registers hold all values of `other` where it has them.
    pub(in super::super) fn includes(&self, other: &Self) -> bool {
        other
            .entries
            .iter()
            .all(|entry| self.entries.contains(entry))
    }

    /// The values that two states have in the same registers.
    pub(in super::super) fn intersection(&self, other: &Self) -> Self {
        let entries = self.entries.iter();
        Self {
            entries: entries
                .filter(|entry| other.entries.contains(entry))
                .copied()
                .collect(),
        }
    }

    /// What code has to load if it skips an instruction that turns `before`
    /// into this state and writes the V registers in the bit mask `written`.
    pub(super) fn missing_after(&self, before: &Self, written: u32) -> KeptLoads {
        let mut loads: Vec<(KeptValue, u8)> = Vec::new();
        for (value, register) in &self.entries {
            let is_present =
                written >> register & 1 == 0 && before.entries.contains(&(*value, *register));
            // Values in the same register are equal.
            if !is_present && loads.iter().all(|(_, other)| other != register) {
                loads.push((*value, *register));
            }
        }
        KeptLoads(loads)
    }
}

/// Loads that establish kept values on a path around an instruction.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in super::super) struct KeptLoads(Vec<(KeptValue, u8)>);

/// The values that an instruction had to load, because no register held them,
/// and the ones that it stored.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in super::super) struct KeptUse {
    pub(super) loaded: Vec<KeptValue>,
    pub(super) stored: Vec<KeptValue>,
}

/// Values that a loop loads before it changes them, in the order of the loads.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in super::super) struct LoopValues(Vec<KeptValue>);

impl LoopValues {
    /// Leaves some registers for the results of the loop.
    const LIMIT: usize = 12;

    /// The values of a loop whose instructions `uses` describes.
    pub(in super::super) fn of_loop<'a>(uses: impl Iterator<Item = &'a KeptUse>) -> Self {
        let mut values = Vec::new();
        let mut stored = Vec::new();
        for instruction in uses {
            for value in &instruction.loaded {
                if !values.contains(value) && !stored.contains(value) {
                    values.push(*value);
                }
                if values.len() == Self::LIMIT {
                    return Self(values);
                }
            }
            for value in &instruction.stored {
                if !stored.contains(value) {
                    stored.push(*value);
                }
            }
        }
        Self(values)
    }

    pub(in super::super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Aarch64Lowerer {
    /// Emit the code in front of a loop that loads what registers do not hold
    /// yet. Returns the state in which each iteration has to begin.
    pub(in super::super) fn enter_x86_loop(
        &mut self,
        kept: &KeptValues,
        values: &LoopValues,
    ) -> KeptValues {
        let mut free = 0xffff_0000u32;
        let mut take = |register: u8| {
            let is_free = free >> register & 1 != 0;
            free &= !(1 << register);
            is_free.then_some(register)
        };
        let present: Vec<Option<u8>> = values
            .0
            .iter()
            .map(|value| kept.register(*value).and_then(&mut take))
            .collect();
        let mut state = KeptValues::default();
        let mut loads = KeptLoads::default();
        // The loop needs the first value first, so that one is the last entry.
        for (value, register) in values.0.iter().zip(present).rev() {
            let register = register.unwrap_or_else(|| {
                // Instructions prefer low numbers for their temporary values.
                let register = 31 - free.leading_zeros() as u8;
                free &= !(1 << register);
                loads.0.push((*value, register));
                register
            });
            state.insert(*value, register);
        }
        self.load_kept_x86_values(&loads);
        state
    }

    /// Emit the code that turns the state `current` at the end of an iteration
    /// into the state `target` in which the next one begins.
    pub(in super::super) fn continue_x86_loop(
        &mut self,
        current: &KeptValues,
        target: &KeptValues,
    ) {
        let mut moves: Vec<(KeptValue, u8, u8)> = Vec::new();
        let mut loads = KeptLoads::default();
        for (value, to) in &target.entries {
            match current.register(*value) {
                Some(from) if from == *to => {}
                Some(from) => moves.push((*value, from, *to)),
                None => loads.0.push((*value, *to)),
            }
        }
        while !moves.is_empty() {
            let is_source = |register: u8| moves.iter().any(|(_, from, _)| *from == register);
            let ready = moves.iter().position(|(_, _, to)| !is_source(*to));
            let (value, from, to) = moves.remove(ready.unwrap_or(0));
            if ready.is_some() {
                self.v_mov(to, from);
            } else {
                // The moves form a cycle. Memory holds the values too.
                loads.0.push((value, to));
            }
        }
        self.load_kept_x86_values(&loads);
    }

    /// Emit the loads. They change no flags and no general-purpose register.
    pub(in super::super) fn load_kept_x86_values(&mut self, loads: &KeptLoads) {
        for (value, register) in &loads.0 {
            match value {
                KeptValue::Field(offset) => {
                    let offset = X86A64ExtState::DISTANCE as u32 + u32::from(*offset);
                    self.v_ldst(*register, A64_STATE_REG, offset, 16, true);
                }
                KeptValue::Const(bytes) => self.v_literal(*register, *bytes),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::emit::zmm_offset;
    use super::*;
    use crate::lower::SmirLowerer;

    #[test]
    fn every_part_of_a_vector_register_knows_its_register() {
        for register in 0..32 {
            for piece in 0..4 {
                if register < 16 && piece == 0 {
                    continue;
                }
                let value = KeptValue::field(zmm_offset(register, piece), 16);
                assert_eq!(value.and_then(KeptValue::vector), Some(register));
            }
        }
        assert_eq!(KeptValue::field(X86A64ExtState::MM_OFFSET as u16, 16), None);
    }

    #[test]
    fn an_iteration_ends_with_the_values_in_their_registers() {
        let values = [0, 16, 32, 48].map(KeptValue::Field);
        let state = |registers: [Option<u8>; 4]| {
            let mut state = KeptValues::default();
            for (value, register) in values.iter().zip(registers) {
                if let Some(register) = register {
                    state.insert(*value, register);
                }
            }
            state
        };
        let target = state([Some(16), Some(17), Some(18), Some(19)]);
        // Two values in place, a chain, a cycle, and nothing in a register.
        for registers in [
            [Some(16), Some(20), Some(18), Some(21)],
            [Some(17), Some(18), Some(20), Some(16)],
            [Some(17), Some(16), Some(19), Some(18)],
            [None; 4],
        ] {
            let mut lowerer = Aarch64Lowerer::new();
            lowerer.continue_x86_loop(&state(registers), &target);
            // Number i stands for value i, and memory holds all of them.
            let mut contents = [None; 32];
            for (index, register) in registers.iter().enumerate() {
                if let Some(register) = register {
                    contents[usize::from(*register)] = Some(index);
                }
            }
            for word in lowerer.finalize().unwrap().chunks_exact(4) {
                let word = u32::from_le_bytes(word.try_into().unwrap());
                let [d, n] = [word & 31, word >> 5 & 31].map(|field| field as usize);
                contents[d] = if word & 0xffe0_fc00 == 0x4ea0_1c00 {
                    contents[n] // mov
                } else {
                    assert_eq!(word & 0xffc0_0000, 0x3dc0_0000, "ldr q");
                    let field = (word >> 10 & 0xfff) as usize - X86A64ExtState::DISTANCE / 16;
                    Some(field)
                };
            }
            assert_eq!(contents[16..20], [Some(0), Some(1), Some(2), Some(3)]);
        }
    }

    #[test]
    fn a_path_around_an_instruction_loads_what_the_instruction_changed() {
        let [a, b, c] = [0, 16, 32].map(KeptValue::Field);
        let mut before = KeptValues::default();
        before.insert(a, 16);
        before.insert(b, 17);
        // The instruction copies `a` to `c` and computes a new `b` in V17.
        let mut after = before.clone();
        after.insert(c, 16);
        after.forget_register(17);
        after.insert(b, 17);
        let loads = after.missing_after(&before, 1 << 17);
        assert_eq!(loads, KeptLoads(vec![(c, 16), (b, 17)]));
        assert_eq!(after.missing_after(&after, 0), KeptLoads::default());

        assert_eq!(after.intersection(&before), before);
        assert_eq!(after.coldest(0x7 << 16), Some(18));
        assert_eq!(after.coldest(0x3 << 16), Some(16));
        after.forget_vectors(1 << 2);
        assert_eq!(after, before);
    }
}
