//! Map from registers to values that seldom needs a hash.

use crate::hash::FastHashMap;
use crate::ir::types::{ArchReg, ArmReg, EbpfReg, HexagonReg, RiscVReg, VReg};

/// General-purpose registers with a place of their own.
const GENERAL: usize = 32;

/// Virtual registers with a place of their own, from the first one on that a
/// map contains. Lifters number them in the order of the instructions.
const VIRTUAL: u32 = 4096;

/// Index of a general-purpose register. Registers of different guests share
/// indexes.
fn general_index(register: ArchReg) -> Option<usize> {
    let index = match register {
        ArchReg::X86(register) => register.gpr_index()?,
        ArchReg::Arm(ArmReg::X(index))
        | ArchReg::RiscV(RiscVReg::X(index))
        | ArchReg::Hexagon(HexagonReg::R(index))
        | ArchReg::Ebpf(EbpfReg::R(index)) => index,
        _ => return None,
    };
    let index = usize::from(index);
    (index < GENERAL).then_some(index)
}

/// Map from registers to `T`.
///
/// The entries have consecutive positions in the order of their insertion.
/// Removing an entry moves the last one to its position.
#[derive(Clone)]
pub(in crate::optimize) struct RegisterMap<T> {
    entries: Vec<(VReg, T)>,
    /// One more than the position of the entry of each general-purpose
    /// register, or zero.
    general: [u32; GENERAL],
    /// The same for the virtual registers from `first_virtual` on.
    virtuals: Vec<u32>,
    first_virtual: u32,
    /// Positions of the registers without a place above.
    others: FastHashMap<VReg, u32>,
}

impl<T> Default for RegisterMap<T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            general: [0; GENERAL],
            virtuals: Vec::new(),
            first_virtual: 0,
            others: FastHashMap::default(),
        }
    }
}

impl<T> RegisterMap<T> {
    /// The place of `register` in the index, if it has one. `None` for a
    /// virtual register that needs a longer index.
    fn place(&self, register: VReg) -> Option<u32> {
        match register {
            VReg::Arch(register) => general_index(register).map(|index| self.general[index]),
            VReg::Virtual(id) => {
                let index = id.0.checked_sub(self.first_virtual)?;
                self.virtuals.get(index as usize).copied()
            }
            VReg::Imm(_) => None,
        }
    }

    /// Position of the entry of `register`.
    pub(in crate::optimize) fn position(&self, register: VReg) -> Option<usize> {
        if let Some(position) = self.place(register).and_then(|place| place.checked_sub(1)) {
            let position = position as usize;
            // Another guest can have a register with the same index.
            if self.entries[position].0 == register {
                return Some(position);
            }
        }
        if self.others.is_empty() {
            return None;
        }
        self.others
            .get(&register)
            .map(|&position| position as usize)
    }

    /// Let the index lead from `register` to `position`, or to nothing.
    fn index(&mut self, register: VReg, position: Option<usize>) {
        let value = position.map_or(0, |position| position as u32 + 1);
        let place = match register {
            VReg::Arch(name) => general_index(name).map(|index| &mut self.general[index]),
            VReg::Virtual(id) => {
                if self.virtuals.is_empty() {
                    self.first_virtual = id.0;
                }
                let index = id.0.checked_sub(self.first_virtual);
                index.filter(|&index| index < VIRTUAL).map(|index| {
                    let index = index as usize;
                    if self.virtuals.len() <= index {
                        self.virtuals.resize(index + 1, 0);
                    }
                    &mut self.virtuals[index]
                })
            }
            VReg::Imm(_) => None,
        };
        if let Some(place) = place {
            let owner = place.checked_sub(1).map(|owner| owner as usize);
            let is_free = owner.is_none_or(|owner| {
                Some(owner) == position
                    || self
                        .entries
                        .get(owner)
                        .is_none_or(|entry| entry.0 == register)
            });
            if is_free && !self.others.contains_key(&register) {
                *place = value;
                return;
            }
        }
        if value == 0 {
            self.others.remove(&register);
        } else {
            self.others.insert(register, value - 1);
        }
    }

    pub(in crate::optimize) fn get(&self, register: VReg) -> Option<&T> {
        self.position(register)
            .map(|position| &self.entries[position].1)
    }

    /// The register and the value at `position`.
    pub(in crate::optimize) fn entry(&self, position: usize) -> (VReg, &T) {
        let (register, value) = &self.entries[position];
        (*register, value)
    }

    pub(in crate::optimize) fn value_mut(&mut self, position: usize) -> &mut T {
        &mut self.entries[position].1
    }

    /// Add an entry for a register that has none. Returns its position.
    pub(in crate::optimize) fn push(&mut self, register: VReg, value: T) -> usize {
        debug_assert!(self.position(register).is_none());
        let position = self.entries.len();
        self.entries.push((register, value));
        self.index(register, Some(position));
        position
    }

    pub(in crate::optimize) fn insert(&mut self, register: VReg, value: T) {
        match self.position(register) {
            Some(position) => self.entries[position].1 = value,
            None => {
                self.push(register, value);
            }
        }
    }

    pub(in crate::optimize) fn remove(&mut self, register: VReg) -> Option<T> {
        let position = self.position(register)?;
        self.index(register, None);
        let (_, value) = self.entries.swap_remove(position);
        if let Some(&(moved, _)) = self.entries.get(position) {
            self.index(moved, Some(position));
        }
        Some(value)
    }

    /// Remove the entries whose value `keep` rejects.
    pub(in crate::optimize) fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        let mut position = 0;
        while let Some((register, value)) = self.entries.get(position) {
            if keep(value) {
                position += 1;
            } else {
                let register = *register;
                self.remove(register);
            }
        }
    }

    pub(in crate::optimize) fn clear(&mut self) {
        self.entries.clear();
        self.general = [0; GENERAL];
        self.virtuals.clear();
        self.others.clear();
    }

    pub(in crate::optimize) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(in crate::optimize) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl<T: Default> RegisterMap<T> {
    /// The value of `register`, which gets the default one if it has none.
    pub(in crate::optimize) fn get_or_default(&mut self, register: VReg) -> &mut T {
        let position = match self.position(register) {
            Some(position) => position,
            None => self.push(register, T::default()),
        };
        &mut self.entries[position].1
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::ir::types::X86Reg;

    /// Registers with and without a place in the index, with equal indexes,
    /// and virtual registers below, in and above the window of the first one.
    fn registers() -> Vec<VReg> {
        let named = [
            ArchReg::X86(X86Reg::Rax),
            ArchReg::X86(X86Reg::R31),
            ArchReg::X86(X86Reg::Xmm(0)),
            ArchReg::X86(X86Reg::Rflags),
            ArchReg::Arm(ArmReg::X(0)),
            ArchReg::Arm(ArmReg::X(31)),
            ArchReg::Arm(ArmReg::V(0)),
            ArchReg::RiscV(RiscVReg::X(0)),
            ArchReg::RiscV(RiscVReg::F(31)),
            ArchReg::Hexagon(HexagonReg::R(31)),
            ArchReg::Ebpf(EbpfReg::R(200)),
        ];
        let numbered = [0, 99, 100, 101, 100 + VIRTUAL - 1, 100 + VIRTUAL, u32::MAX];
        named
            .into_iter()
            .map(VReg::Arch)
            .chain(numbered.into_iter().map(VReg::virt))
            .chain([VReg::Imm(0), VReg::Imm(-1)])
            .collect()
    }

    #[test]
    fn a_map_agrees_with_a_hash_map() {
        let registers = registers();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 16) as usize % bound
        };
        for _ in 0..200 {
            let mut map = RegisterMap::default();
            let mut model = HashMap::new();
            // The first virtual register decides where the window begins.
            for register in [VReg::virt(100), VReg::Arch(ArchReg::Arm(ArmReg::X(0)))] {
                map.insert(register, 1u32);
                model.insert(register, 1u32);
            }
            for step in 0..100 {
                let register = registers[random(registers.len())];
                match random(8) {
                    0..=3 => {
                        map.insert(register, step);
                        model.insert(register, step);
                    }
                    4 | 5 => assert_eq!(map.remove(register), model.remove(&register)),
                    6 => {
                        *map.get_or_default(register) += 7;
                        *model.entry(register).or_default() += 7;
                    }
                    _ if random(8) == 0 => {
                        map.clear();
                        model.clear();
                    }
                    _ => {
                        let divisor = 2 + random(3) as u32;
                        map.retain(|value| value % divisor != 0);
                        model.retain(|_, value| *value % divisor != 0);
                    }
                }
                assert_eq!(map.len(), model.len());
                assert_eq!(map.is_empty(), model.is_empty());
                for &register in &registers {
                    assert_eq!(map.get(register), model.get(&register), "{register:?}");
                    if let Some(position) = map.position(register) {
                        assert_eq!(map.entry(position), (register, &model[&register]));
                    }
                }
            }
        }
    }
}
