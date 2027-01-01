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

    /// Add `access` unless the run would then span more than `limit` bytes. A run of
    /// constant addresses stays in one page.
    fn extend(&mut self, access: RunAccess, limit: i64, is_constant: bool) -> bool {
        const PAGE: i64 = !0xFFF;
        let Some(end) = access.offset.checked_add(i64::from(access.bytes)) else {
            return false;
        };
        let range = (self.range.0.min(access.offset), self.range.1.max(end));
        if range.1.checked_sub(range.0).is_none_or(|span| span > limit) {
            return false;
        }
        if is_constant && range.0 & PAGE != range.1.wrapping_sub(1) & PAGE {
            return false;
        }
        self.accesses.push(access);
        self.range = range;
        true
    }
}

/// Whether the access of an operation, if it is an ordinary one, has a register plus
/// a constant as its address.
pub(crate) fn has_displaced_base(kind: &OpKind) -> bool {
    ordinary_access(kind).is_some_and(|(address, ..)| {
        matches!(address, Address::Direct(_) | Address::BaseOffset { .. })
    })
}

/// Address, size and direction of an ordinary access.
pub(crate) fn ordinary_access(kind: &OpKind) -> Option<(&Address, u32, bool)> {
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

/// Runs of one root that an access can join.
const OPEN_RUNS: usize = 4;

/// Accesses of operations that execute in this order, by their root value and in
/// the order of their first operations. The operations are those of a block, or of
/// several blocks. One run spans at most `limit` bytes. Code can alternate between
/// distant parts of one object, so a root can have several runs, and an access joins
/// the last one of the latest [`OPEN_RUNS`] that it fits. An operation for which
/// `ends` holds ends every run and belongs to none; it has to hold for the ones
/// that write registers without naming them. O(N) for `N` operations.
///
/// An access at a position for which `joins` does not hold belongs to no run, but
/// a load there still replaces its destination. Addresses that are no sum of
/// registers and a constant have no run.
pub(crate) fn access_runs<'a>(
    kinds: impl IntoIterator<Item = &'a OpKind>,
    limit: i64,
    ends: impl Fn(&OpKind) -> bool,
    joins: impl Fn(usize) -> bool,
) -> Vec<AccessRun> {
    let mut values = Values::default();
    // The runs of each root, the latest one at the end.
    let mut open: FastHashMap<u32, Vec<usize>> = FastHashMap::default();
    let mut runs: Vec<AccessRun> = Vec::new();
    for (position, kind) in kinds.into_iter().enumerate() {
        if ends(kind) {
            open.clear();
            values.known.clear();
        } else if joins(position)
            && let Some((address, bytes, writes)) = ordinary_access(kind)
            && let Some((root, offset)) = values.location(address)
        {
            let access = RunAccess {
                position,
                offset,
                bytes,
                writes,
            };
            let is_constant = root == ABSOLUTE;
            let known = open.entry(root).or_default();
            let mut latest = known.iter().rev().take(OPEN_RUNS);
            let joined = latest.any(|&run| runs[run].extend(access, limit, is_constant));
            if !joined && let Some(end) = offset.checked_add(i64::from(bytes)) {
                known.push(runs.len());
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

    /// A load from the sum of a base, a scaled index and a constant.
    fn indexed(base: Option<u8>, index: u8, scale: u8, disp: i32) -> OpKind {
        OpKind::Load {
            dst: x(9),
            addr: Address::BaseIndexScale {
                base: base.map(x),
                index: x(index),
                scale,
                disp,
                disp_size: DispSize::Auto,
            },
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        }
    }

    #[test]
    fn addresses_with_the_same_index_have_a_constant_distance() {
        let program = vec![
            indexed(Some(2), 3, 8, 0),
            indexed(Some(2), 3, 8, 16),
            // Another sum, and one without the base.
            indexed(Some(2), 3, 4, 8),
            indexed(None, 3, 8, 8),
            add(3, 3, 2),
            add(2, 2, -8),
            indexed(Some(2), 3, 8, 0),
            add(3, 4, 0),
            indexed(Some(2), 3, 8, 0),
        ];
        let expected = [
            (vec![0, 1, 6], (0, 24)),
            (vec![2], (8, 16)),
            (vec![3], (8, 16)),
            (vec![8], (-8, 0)),
        ];
        assert_eq!(runs(program), expected);
    }

    #[test]
    fn distant_parts_of_an_object_have_runs_of_their_own() {
        let near_and_far = vec![
            load(4, 2, 0),
            load(4, 2, 1000),
            load(4, 2, 8),
            load(4, 2, 1008),
            load(4, 2, 16),
        ];
        let expected = [(vec![0, 2, 4], (0, 24)), (vec![1, 3], (1000, 1016))];
        assert_eq!(runs(near_and_far), expected);

        // An access joins none of the runs in front of the latest ones.
        let far = (0..=OPEN_RUNS as i64).map(|part| load(4, 2, 1000 * part));
        let program: Vec<OpKind> = far.chain([load(4, 2, 1008), load(4, 2, 8)]).collect();
        let found = runs(program);
        assert_eq!(found[1].0, [1, OPEN_RUNS + 1]);
        assert_eq!(found[0].0, [0]);
        assert_eq!(found.len(), OPEN_RUNS + 2);
    }

    #[test]
    fn constant_addresses_of_two_pages_have_two_runs() {
        let constant = |address| OpKind::Load {
            dst: x(9),
            addr: Address::Absolute(address),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        };
        let program = vec![constant(0x1FF0), constant(0x1FF8), constant(0x2000)];
        let expected = [(vec![0, 1], (0x1FF0, 0x2000)), (vec![2], (0x2000, 0x2008))];
        assert_eq!(runs(program), expected);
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
