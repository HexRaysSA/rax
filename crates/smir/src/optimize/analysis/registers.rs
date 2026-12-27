//! Dense numbering of the registers of a function, and sets over it.

use crate::hash::FastHashMap;
use crate::ir::types::{ArchReg, ArmReg, EbpfReg, HexagonReg, RiscVReg, VReg, X86Reg};

use super::register_map::RegisterMap;

/// Storage that several register names share, or `None` for a register with a
/// single name.
///
/// The returned name stands for the group. A write to one name of a group can
/// change what the others read.
fn shared_storage(register: VReg) -> Option<VReg> {
    let VReg::Arch(register) = register else {
        return None;
    };
    let group = match register {
        ArchReg::X86(X86Reg::Xmm(index) | X86Reg::Ymm(index) | X86Reg::Zmm(index)) => {
            ArchReg::X86(X86Reg::Zmm(index))
        }
        ArchReg::Arm(ArmReg::Nzcv | ArmReg::Pstate | ArmReg::Sp | ArmReg::SpEl(_)) => {
            ArchReg::Arm(ArmReg::Pstate)
        }
        ArchReg::Hexagon(HexagonReg::R(29) | HexagonReg::Sp) => ArchReg::Hexagon(HexagonReg::Sp),
        ArchReg::Hexagon(HexagonReg::R(30) | HexagonReg::Fp) => ArchReg::Hexagon(HexagonReg::Fp),
        ArchReg::Hexagon(HexagonReg::R(31) | HexagonReg::Lr) => ArchReg::Hexagon(HexagonReg::Lr),
        // fflags and frm are fields of fcsr; vxsat and vxrm are fields of vcsr.
        ArchReg::RiscV(RiscVReg::Csr(0x001..=0x003)) => ArchReg::RiscV(RiscVReg::Csr(0x003)),
        ArchReg::RiscV(RiscVReg::Csr(0x009 | 0x00a | 0x00f)) => {
            ArchReg::RiscV(RiscVReg::Csr(0x00f))
        }
        _ => return None,
    };
    Some(VReg::Arch(group))
}

/// Whether `register` is another name of the status flags.
pub(in crate::optimize) fn holds_status_flags(register: VReg) -> bool {
    matches!(
        register,
        VReg::Arch(
            ArchReg::X86(X86Reg::Rflags)
                | ArchReg::Arm(ArmReg::Nzcv)
                | ArchReg::Arm(ArmReg::Pstate)
        )
    )
}

/// Whether `register` keeps a written value until the next write to the same
/// name, so that a pass may replace a read by the value or by a copy.
///
/// Status flags and system registers change without a write to their name. In a
/// Hexagon packet, a read returns the value from before the packet even after a
/// write, so no Hexagon register qualifies.
pub(in crate::optimize) fn holds_plain_value(register: VReg) -> bool {
    match register {
        VReg::Virtual(_) => true,
        VReg::Arch(ArchReg::X86(register)) => register.gpr_index().is_some(),
        VReg::Arch(ArchReg::Arm(ArmReg::X(0..=30) | ArmReg::Sp)) => true,
        VReg::Arch(ArchReg::RiscV(RiscVReg::X(1..=31))) => true,
        VReg::Arch(ArchReg::Ebpf(EbpfReg::R(_))) => true,
        VReg::Arch(_) | VReg::Imm(_) => false,
    }
}

/// Whether operations can read `register` without naming it.
///
/// Floating-point and vector operations follow the rounding mode and the other
/// controls of the guest, and memory operations follow its address controls. A
/// write to such a register counts even when a later one replaces it before any
/// operation names the register.
pub(in crate::optimize) fn has_implicit_readers(register: VReg) -> bool {
    let VReg::Arch(register) = register else {
        return false;
    };
    match register {
        ArchReg::X86(register) => {
            let is_data = matches!(
                register,
                X86Reg::Rflags
                    | X86Reg::Mm(_)
                    | X86Reg::Xmm(_)
                    | X86Reg::Ymm(_)
                    | X86Reg::Zmm(_)
                    | X86Reg::K(_)
            );
            !is_data && register.gpr_index().is_none()
        }
        ArchReg::Arm(register) => !matches!(
            register,
            ArmReg::X(_) | ArmReg::Sp | ArmReg::Nzcv | ArmReg::V(_)
        ),
        ArchReg::RiscV(register) => matches!(register, RiscVReg::Csr(_) | RiscVReg::Pc),
        ArchReg::Hexagon(register) => !matches!(
            register,
            HexagonReg::R(_)
                | HexagonReg::Sp
                | HexagonReg::Fp
                | HexagonReg::Lr
                | HexagonReg::P(_)
                | HexagonReg::V(_)
                | HexagonReg::Q(_)
        ),
        ArchReg::Ebpf(register) => matches!(register, EbpfReg::Pc),
    }
}

/// Numbers from zero for the registers that a function names.
///
/// Immediates have no number: the interpreter ignores a write to one, and a
/// read never depends on program state.
#[derive(Default)]
pub(in crate::optimize) struct RegisterTable {
    /// The number of a register is its position. The values form rings of the
    /// names with shared storage: each is the number of the next name of the
    /// group, or of the register itself when it has no other name.
    next_names: RegisterMap<u32>,
    /// One member of each group, by the name that stands for the group.
    groups: FastHashMap<VReg, u32>,
    /// Registers that are other names of the status flags.
    flag_names: Vec<u32>,
}

impl RegisterTable {
    /// Number of `register`, assigning the next free one on first use.
    pub(in crate::optimize) fn intern(&mut self, register: VReg) -> Option<u32> {
        if matches!(register, VReg::Imm(_)) {
            return None;
        }
        if let Some(number) = self.number(register) {
            return Some(number);
        }
        let number = self.len() as u32;
        self.next_names.push(register, number);
        if holds_status_flags(register) {
            self.flag_names.push(number);
        }
        if let Some(group) = shared_storage(register) {
            match self.groups.get(&group) {
                Some(&member) => {
                    let next = self.next_name(member);
                    *self.next_names.value_mut(number as usize) = next;
                    *self.next_names.value_mut(member as usize) = number;
                }
                None => {
                    self.groups.insert(group, number);
                }
            }
        }
        Some(number)
    }

    /// Number of `register`, or `None` when the function does not name it.
    pub(in crate::optimize) fn number(&self, register: VReg) -> Option<u32> {
        self.next_names
            .position(register)
            .map(|position| position as u32)
    }

    pub(in crate::optimize) fn register(&self, number: u32) -> VReg {
        self.next_names.entry(number as usize).0
    }

    fn next_name(&self, number: u32) -> u32 {
        *self.next_names.entry(number as usize).1
    }

    pub(in crate::optimize) fn len(&self) -> usize {
        self.next_names.len()
    }

    /// Registers that are other names of the status flags.
    pub(in crate::optimize) fn flag_names(&self) -> &[u32] {
        &self.flag_names
    }

    /// The other registers that share storage with `number`.
    pub(in crate::optimize) fn other_names(&self, number: u32) -> impl Iterator<Item = u32> + '_ {
        let mut next = self.next_name(number);
        std::iter::from_fn(move || {
            (next != number).then(|| {
                let current = next;
                next = self.next_name(next);
                current
            })
        })
    }
}

/// Words of a register set over `registers` numbers.
pub(in crate::optimize) fn set_words(registers: usize) -> usize {
    registers.div_ceil(64)
}

/// Whether `set` contains `number`. A number beyond the set is absent.
pub(in crate::optimize) fn contains(set: &[u64], number: u32) -> bool {
    set.get(number as usize / 64)
        .is_some_and(|word| word >> (number % 64) & 1 != 0)
}

pub(in crate::optimize) fn insert(set: &mut [u64], number: u32) {
    set[number as usize / 64] |= 1 << (number % 64);
}

pub(in crate::optimize) fn remove(set: &mut [u64], number: u32) {
    set[number as usize / 64] &= !(1 << (number % 64));
}

/// Numbers in `set`, in ascending order.
pub(in crate::optimize) fn members(set: &[u64]) -> impl Iterator<Item = u32> + '_ {
    set.iter().enumerate().flat_map(|(index, &word)| {
        let mut remaining = word;
        std::iter::from_fn(move || {
            (remaining != 0).then(|| {
                let bit = remaining.trailing_zeros();
                remaining &= remaining - 1;
                index as u32 * 64 + bit
            })
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arm(register: ArmReg) -> VReg {
        VReg::Arch(ArchReg::Arm(register))
    }

    #[test]
    fn numbers_are_dense_and_stable() {
        let mut table = RegisterTable::default();
        assert_eq!(table.intern(VReg::virt(7)), Some(0));
        assert_eq!(table.intern(arm(ArmReg::X(3))), Some(1));
        assert_eq!(table.intern(VReg::virt(7)), Some(0));
        assert_eq!(table.intern(VReg::Imm(4)), None);
        assert_eq!(table.len(), 2);
        assert_eq!(table.register(1), arm(ArmReg::X(3)));
        assert_eq!(table.number(arm(ArmReg::X(4))), None);
        assert_eq!(table.other_names(1).count(), 0);
    }

    #[test]
    fn every_name_of_shared_storage_reaches_the_others() {
        let groups: [&[VReg]; 4] = [
            &[
                arm(ArmReg::Nzcv),
                arm(ArmReg::Pstate),
                arm(ArmReg::Sp),
                arm(ArmReg::SpEl(1)),
            ],
            &[
                VReg::Arch(ArchReg::X86(X86Reg::Xmm(4))),
                VReg::Arch(ArchReg::X86(X86Reg::Ymm(4))),
                VReg::Arch(ArchReg::X86(X86Reg::Zmm(4))),
            ],
            &[
                VReg::Arch(ArchReg::Hexagon(HexagonReg::R(29))),
                VReg::Arch(ArchReg::Hexagon(HexagonReg::Sp)),
            ],
            &[
                VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(1))),
                VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(2))),
                VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(3))),
            ],
        ];
        let mut table = RegisterTable::default();
        // Interleave the groups so that their numbers are not contiguous.
        for position in 0..4 {
            for group in groups {
                if let Some(&register) = group.get(position) {
                    table.intern(register);
                }
            }
        }
        for group in groups {
            for &register in group {
                let mut names: Vec<_> =
                    table.other_names(table.number(register).unwrap()).collect();
                names.sort_unstable();
                let mut expected: Vec<_> = group
                    .iter()
                    .filter(|&&other| other != register)
                    .map(|&other| table.number(other).unwrap())
                    .collect();
                expected.sort_unstable();
                assert_eq!(names, expected, "{register:?}");
            }
        }
    }

    #[test]
    fn sets_report_their_members_in_order() {
        let mut set = vec![0; set_words(130)];
        for number in [129, 0, 63, 64] {
            insert(&mut set, number);
        }
        assert_eq!(members(&set).collect::<Vec<_>>(), [0, 63, 64, 129]);
        remove(&mut set, 63);
        assert!(!contains(&set, 63));
        assert!(contains(&set, 129));
        assert!(!contains(&set, 4096));
    }
}
