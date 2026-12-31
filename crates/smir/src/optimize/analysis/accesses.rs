//! Memory accesses of a block that lie close to each other.
//!
//! The accesses of a function to its stack frame or to one object use the same
//! base register with small displacements. [`access_runs`] finds them without
//! knowing the value of the register: it describes every address as a root value
//! plus a constant and collects the accesses with one root. A lowerer that has
//! translated the addresses of a whole run at once needs no translation of its
//! own for each access.

use crate::hash::FastHashMap;
use crate::ir::ops::{ArmHostAccess, OpKind};
use crate::ir::types::{Address, ArchReg, ArmReg, OpWidth, SrcOperand, VReg};
use crate::optimize::analysis::register_map::RegisterMap;
use crate::optimize::analysis::registers::holds_plain_value;

/// Access of one operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RunAccess {
    /// Position of the operation in its block.
    pub position: usize,
    /// Distance of the first byte from the root of the run.
    pub offset: i64,
    pub bytes: u32,
    pub writes: bool,
}

/// Accesses of one block to `root + offset` for one unknown value `root`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AccessRun {
    /// The accesses in the order of their operations.
    pub accesses: Vec<RunAccess>,
    /// Distances of the first byte and of the end from the root.
    pub range: (i64, i64),
}

impl AccessRun {
    /// Number of bytes between the first and the last one.
    pub fn span(&self) -> i64 {
        self.range.1 - self.range.0
    }

    /// Add `access` unless the run would then span more than `limit` bytes.
    fn extend(&mut self, access: RunAccess, limit: i64) -> bool {
        let Some(end) = access.offset.checked_add(i64::from(access.bytes)) else {
            return false;
        };
        let range = (self.range.0.min(access.offset), self.range.1.max(end));
        if range.1.checked_sub(range.0).is_none_or(|span| span > limit) {
            return false;
        }
        self.accesses.push(access);
        self.range = range;
        true
    }
}

/// Address, size and direction of an ordinary access.
pub(in crate::optimize) fn ordinary_access(kind: &OpKind) -> Option<(&Address, u32, bool)> {
    Some(match kind {
        OpKind::Load { addr, width, .. } => (addr, width.bytes(), false),
        OpKind::Store { addr, width, .. } => (addr, width.bytes(), true),
        OpKind::LoadPair { addr, width, .. } => (addr, 2 * width.bytes(), false),
        OpKind::StorePair { addr, width, .. } => (addr, 2 * width.bytes(), true),
        OpKind::VLoad { addr, width, .. } => (addr, width.bytes(), false),
        OpKind::VStore { addr, width, .. } => (addr, width.bytes(), true),
        OpKind::ArmHostAccess(access) if access.writeback.is_none() => host_access(access)?,
        _ => return None,
    })
}

/// Address, size and direction of an A64 access in its encoding, whose writeback
/// follows it. `None` if it has other rules than an ordinary one.
pub(in crate::optimize) fn host_access(access: &ArmHostAccess) -> Option<(&Address, u32, bool)> {
    let bytes = access.bytes().filter(|_| access.is_ordinary())?;
    Some((&access.address, bytes, access.stores()))
}

/// Value as a distance from a root.
pub(in crate::optimize) type Value = (u32, i64);

/// Root of the constant addresses, whose distance is the address.
pub(in crate::optimize) const ABSOLUTE: u32 = 0;

/// Values of the registers.
#[derive(Default)]
pub(in crate::optimize) struct Values {
    known: RegisterMap<Value>,
    roots: u32,
    /// Roots of the sums of a base, if there is one, and a scaled index.
    sums: FastHashMap<(Option<u32>, u32, u8), u32>,
}

impl Values {
    fn fresh(&mut self) -> Value {
        self.roots += 1;
        (self.roots, 0)
    }

    /// The same as [`Self::address`], also for a constant address and for one with
    /// an index. All registers of an address have 64 bits.
    pub(in crate::optimize) fn location(&mut self, address: &Address) -> Option<Value> {
        let (base, index, scale, displacement) = match *address {
            Address::Absolute(address) => return Some((ABSOLUTE, address as i64)),
            Address::PcRel {
                offset,
                base: Some(base),
                ..
            } => return Some((ABSOLUTE, base.wrapping_add_signed(offset) as i64)),
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => (base, index, scale, disp),
            _ => return self.address(address),
        };
        if !base.is_none_or(holds_plain_value) || !holds_plain_value(index) {
            return None;
        }
        let base = base.map(|base| self.read(base));
        let index = self.read(index);
        let sum = (base.map(|(root, _)| root), index.0, scale);
        let root = match self.sums.get(&sum) {
            Some(&root) => root,
            None => {
                let (root, _) = self.fresh();
                self.sums.insert(sum, root);
                root
            }
        };
        let scaled = index.1.checked_mul(i64::from(scale))?;
        let distance = base.map_or(0, |(_, distance)| distance);
        let distance = distance.checked_add(scaled)?;
        Some((root, distance.checked_add(i64::from(displacement))?))
    }

    /// Apply the register writes of an operation that names them.
    pub(in crate::optimize) fn step(&mut self, kind: &OpKind) {
        let result = self.result(kind);
        for destination in kind.dests() {
            let value = match result {
                Some((dst, value)) if dst == destination => value,
                _ => self.fresh(),
            };
            self.write(destination, value);
        }
    }

    fn read(&mut self, register: VReg) -> Value {
        // Status and system registers can change without a write to their name,
        // so each read has a root of its own.
        if !holds_plain_value(register) {
            return self.fresh();
        }
        if let Some(&value) = self.known.get(register) {
            return value;
        }
        let value = self.fresh();
        self.known.insert(register, value);
        value
    }

    fn address(&mut self, address: &Address) -> Option<Value> {
        let (base, offset) = match *address {
            Address::Direct(base) => (base, 0),
            Address::BaseOffset { base, offset, .. } => (base, offset),
            _ => return None,
        };
        if !holds_plain_value(base) {
            return None;
        }
        let (root, distance) = self.read(base);
        Some((root, distance.checked_add(offset)?))
    }

    fn write(&mut self, register: VReg, value: Value) {
        // Another name of the stack pointer can stand for the same register.
        if let VReg::Arch(ArchReg::Arm(ArmReg::SpEl(_) | ArmReg::Pstate)) = register {
            self.known.remove(VReg::Arch(ArchReg::Arm(ArmReg::Sp)));
        }
        self.known.insert(register, value);
    }

    /// The value of a sum with a constant or of a copy.
    fn result(&mut self, kind: &OpKind) -> Option<(VReg, Value)> {
        let constant = |operand: &SrcOperand| match operand {
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => Some(*value),
            _ => None,
        };
        match kind {
            OpKind::Add {
                dst,
                src1,
                src2,
                width: OpWidth::W64,
                ..
            } => {
                let (root, distance) = self.read(*src1);
                Some((*dst, (root, distance.checked_add(constant(src2)?)?)))
            }
            OpKind::Sub {
                dst,
                src1,
                src2,
                width: OpWidth::W64,
                ..
            } => {
                let (root, distance) = self.read(*src1);
                Some((*dst, (root, distance.checked_sub(constant(src2)?)?)))
            }
            OpKind::Mov {
                dst,
                src: SrcOperand::Reg(src),
                width: OpWidth::W64,
            } => Some((*dst, self.read(*src))),
            OpKind::Inc {
                dst,
                src,
                width: OpWidth::W64,
                ..
            } => {
                let (root, distance) = self.read(*src);
                Some((*dst, (root, distance.checked_add(1)?)))
            }
            OpKind::Dec {
                dst,
                src,
                width: OpWidth::W64,
                ..
            } => {
                let (root, distance) = self.read(*src);
                Some((*dst, (root, distance.checked_sub(1)?)))
            }
            OpKind::Lea { dst, addr }
            | OpKind::X86Lea {
                dst,
                addr,
                width: OpWidth::W64,
            } => Some((*dst, self.address(addr)?)),
            _ => None,
        }
    }
}

/// Accesses of operations that execute in this order, by their root value and in
/// the order of their first operations. The operations are those of a block, or of
/// several blocks. One run spans at most `limit` bytes. An operation for which
/// `ends` holds ends every run and belongs to none; it has to hold for the ones
/// that write registers without naming them. O(N) for `N` operations.
///
/// An access at a position for which `joins` does not hold belongs to no run, but
/// a load there still replaces its destination. Addresses that are no sum of a
/// register and a constant have no run.
pub(crate) fn access_runs<'a>(
    kinds: impl IntoIterator<Item = &'a OpKind>,
    limit: i64,
    ends: impl Fn(&OpKind) -> bool,
    joins: impl Fn(usize) -> bool,
) -> Vec<AccessRun> {
    let mut values = Values::default();
    // The last run of each root.
    let mut open: FastHashMap<u32, usize> = FastHashMap::default();
    let mut runs: Vec<AccessRun> = Vec::new();
    for (position, kind) in kinds.into_iter().enumerate() {
        if ends(kind) {
            open.clear();
            values.known.clear();
        } else if joins(position)
            && let Some((address, bytes, writes)) = ordinary_access(kind)
            && let Some((root, offset)) = values.address(address)
        {
            let access = RunAccess {
                position,
                offset,
                bytes,
                writes,
            };
            let joined = open
                .get(&root)
                .is_some_and(|&run| runs[run].extend(access, limit));
            if !joined && let Some(end) = offset.checked_add(i64::from(bytes)) {
                open.insert(root, runs.len());
                runs.push(AccessRun {
                    accesses: vec![access],
                    range: (offset, end),
                });
            }
        }
        values.step(kind);
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::flags::FlagUpdate;
    use crate::ir::types::{DispSize, FenceKind, MemWidth, RiscVReg, SignExtend};

    fn x(index: u8) -> VReg {
        VReg::Arch(ArchReg::RiscV(RiscVReg::X(index)))
    }

    fn at(base: u8, offset: i64) -> Address {
        Address::BaseOffset {
            base: x(base),
            offset,
            disp_size: DispSize::Auto,
        }
    }

    fn load(dst: u8, base: u8, offset: i64) -> OpKind {
        OpKind::Load {
            dst: x(dst),
            addr: at(base, offset),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        }
    }

    fn store(base: u8, offset: i64) -> OpKind {
        OpKind::Store {
            src: x(5),
            addr: at(base, offset),
            width: MemWidth::B4,
        }
    }

    fn add(dst: u8, src: u8, value: i64) -> OpKind {
        OpKind::Add {
            dst: x(dst),
            src1: x(src),
            src2: SrcOperand::Imm(value),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        }
    }

    /// Positions and ranges of the runs of `kinds` with at most 64 bytes.
    fn runs(kinds: Vec<OpKind>) -> Vec<(Vec<usize>, (i64, i64))> {
        let ends = |kind: &OpKind| matches!(kind, OpKind::Fence { .. });
        access_runs(&kinds, 64, ends, |_| true)
            .into_iter()
            .map(|run| {
                let positions = run.accesses.iter().map(|access| access.position);
                (positions.collect(), run.range)
            })
            .collect()
    }

    #[test]
    fn a_moved_base_keeps_its_root() {
        // The frame of a function: sp -= 32, two stores, a copy of sp, sp += 32.
        let program = vec![
            add(2, 2, -32),
            store(2, 24),
            store(2, 16),
            add(8, 2, 32),
            store(8, -20),
            add(2, 2, 32),
            load(1, 2, -8),
        ];
        assert_eq!(runs(program), [(vec![1, 2, 4, 6], (-20, 0))]);
    }

    #[test]
    fn a_base_that_x86_instructions_move_keeps_its_root() {
        let flags = FlagUpdate::None;
        let increment = |dst, src, width| OpKind::Inc {
            dst: x(dst),
            src: x(src),
            width,
            flags,
        };
        let decrement = |dst, src, width| OpKind::Dec {
            dst: x(dst),
            src: x(src),
            width,
            flags,
        };
        let lea = |dst, base, width| OpKind::X86Lea {
            dst: x(dst),
            addr: at(base, 32),
            width,
        };
        for (width, positions) in [
            (OpWidth::W64, vec![vec![0, 2, 4, 6]]),
            // Results of 32 bits are other values.
            (OpWidth::W32, vec![vec![0], vec![2], vec![4], vec![6]]),
        ] {
            let program = vec![
                load(4, 2, 0),
                increment(3, 2, width),
                load(4, 3, 7),
                decrement(6, 2, width),
                load(4, 6, 9),
                lea(8, 2, width),
                load(4, 8, 0),
            ];
            let runs = runs(program).into_iter();
            let found: Vec<_> = runs.map(|(positions, _)| positions).collect();
            assert_eq!(found, positions, "{width:?}");
        }
    }

    #[test]
    fn a_new_value_starts_another_run() {
        // The first load replaces its own base.
        let program = vec![load(3, 3, 0), load(4, 3, 8), load(4, 3, 16), load(4, 6, 0)];
        let expected = [(vec![0], (0, 8)), (vec![1, 2], (8, 24)), (vec![3], (0, 8))];
        assert_eq!(runs(program), expected);
    }

    #[test]
    fn a_load_outside_of_the_runs_replaces_its_destination() {
        let program = [store(3, 0), load(3, 6, 0), store(3, 4), store(3, 8)];
        let runs = access_runs(&program, 64, |_| false, |position| position != 1);
        let positions = runs.iter().map(|run| {
            let accesses = run.accesses.iter();
            accesses.map(|access| access.position).collect()
        });
        assert_eq!(positions.collect::<Vec<Vec<_>>>(), [vec![0], vec![2, 3]]);
    }

    #[test]
    fn copies_of_a_status_register_have_different_roots() {
        // The comparison changes NZCV without naming it as a destination.
        let copy = |dst| OpKind::Mov {
            dst: x(dst),
            src: SrcOperand::Reg(VReg::Arch(ArchReg::Arm(ArmReg::Nzcv))),
            width: OpWidth::W64,
        };
        let compare = OpKind::Cmp {
            src1: x(7),
            src2: SrcOperand::Imm(0),
            width: OpWidth::W64,
        };
        let program = vec![copy(5), compare, copy(6), load(4, 5, 0), load(4, 6, 8)];
        let expected = [(vec![3], (0, 8)), (vec![4], (8, 16))];
        assert_eq!(runs(program), expected);
    }

    #[test]
    fn a_run_ends_at_the_limit_and_at_other_operations() {
        let program = vec![load(4, 2, 0), load(4, 2, 56), load(4, 2, 64), load(4, 2, 8)];
        assert_eq!(
            runs(program),
            [(vec![0, 1], (0, 64)), (vec![2, 3], (8, 72))]
        );

        let fence = OpKind::Fence {
            kind: FenceKind::Full,
        };
        let program = vec![load(4, 2, 0), fence, load(4, 2, 8)];
        assert_eq!(runs(program), [(vec![0], (0, 8)), (vec![2], (8, 16))]);
    }
}
