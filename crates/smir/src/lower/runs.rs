//! Accesses of a block that can share one address translation.
//!
//! A lowerer translates the whole range of a run at its first access, keeps the
//! host address of the lowest byte in a register, and adds a constant for the
//! accesses behind it.

use crate::ir::SmirBlock;
use crate::ir::ops::OpKind;
use crate::ir::types::{Address, DispSize};
use crate::optimize::{access_runs, has_displaced_base};

/// Most bytes that one translation covers. A longer range crosses a page more
/// often.
const MAX_SPAN: i64 = 256;

/// Accesses of a block to one range.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Run {
    /// Number of bytes from the lowest to the highest one.
    pub span: u32,
    /// An access of the run writes, so the range needs entries for writes.
    pub writes: bool,
    /// Position of the last access.
    pub last: usize,
}

/// An access that belongs to a run.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Member {
    /// Position of the operation in its block.
    pub position: usize,
    /// Number of the run in its block.
    pub run: usize,
    /// Distance from the lowest byte of the run.
    pub offset: u32,
    pub bytes: u32,
    /// Another access of the run comes before this one.
    follows: bool,
}

/// Runs of one block with at least two accesses.
#[derive(Default)]
pub(crate) struct BlockRuns {
    runs: Vec<Run>,
    /// Accesses of all runs by position.
    members: Vec<Member>,
}

impl BlockRuns {
    /// The runs of `block`. No run has accesses on both sides of an operation
    /// for which `ends` holds; see [`access_runs`].
    pub fn new(block: &SmirBlock, ends: impl Fn(&OpKind) -> bool) -> Self {
        Self::of_accesses(block, ends, |_| true)
    }

    /// [`Self::new`] for the accesses at the positions for which `joins` holds. The
    /// others have a translation already. Only addresses without an index belong to
    /// a run.
    pub fn of_accesses(
        block: &SmirBlock,
        ends: impl Fn(&OpKind) -> bool,
        joins: impl Fn(usize) -> bool,
    ) -> Self {
        let mut result = Self::default();
        let joins =
            |position: usize| joins(position) && has_displaced_base(&block.ops[position].kind);
        let kinds = block.ops.iter().map(|op| &op.kind);
        for run in access_runs(kinds, MAX_SPAN, ends, joins) {
            let [_, .., last] = run.accesses[..] else {
                continue;
            };
            let index = result.runs.len();
            result.runs.push(Run {
                span: run.span() as u32,
                writes: run.accesses.iter().any(|access| access.writes),
                last: last.position,
            });
            let members = run.accesses.iter().map(|access| Member {
                position: access.position,
                run: index,
                offset: (access.offset - run.range.0) as u32,
                bytes: access.bytes,
                follows: access.position != run.accesses[0].position,
            });
            result.members.extend(members);
        }
        result.members.sort_by_key(|member| member.position);
        result
    }

    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// Accesses of all runs by position.
    pub fn members(&self) -> &[Member] {
        &self.members
    }

    /// Positions of the accesses of run `run`.
    pub fn positions(&self, run: usize) -> impl Iterator<Item = usize> + '_ {
        let members = self.members.iter().filter(move |member| member.run == run);
        members.map(|member| member.position)
    }

    pub fn member(&self, position: usize) -> Option<Member> {
        let index = self
            .members
            .binary_search_by_key(&position, |member| member.position)
            .ok()?;
        Some(self.members[index])
    }

    pub fn run(&self, member: &Member) -> Run {
        self.runs[member.run]
    }

    /// Position of the last access of run `run`.
    pub fn last(&self, run: usize) -> usize {
        self.runs[run].last
    }

    /// Whether the access at `position` can use the translation of an earlier
    /// one.
    pub fn follows(&self, position: usize) -> bool {
        self.member(position).is_some_and(|member| member.follows)
    }

    /// Number of accesses that use an earlier translation if at most
    /// `registers` runs are active at a time.
    pub fn shared_accesses(&self, registers: usize) -> u64 {
        let mut active = Vec::new();
        let mut result = 0;
        for member in &self.members {
            let last = self.last(member.run) == member.position;
            if active.contains(&member.run) {
                result += 1;
                if last {
                    active.retain(|&run| run != member.run);
                }
            } else if !last && active.len() < registers {
                active.push(member.run);
            }
        }
        result
    }
}

/// The address of the lowest byte of the run of `member`, whose own address is
/// `address`.
pub(crate) fn lowest_address(address: &Address, member: &Member) -> Option<Address> {
    let (base, offset) = match *address {
        Address::Direct(base) => (base, 0),
        Address::BaseOffset { base, offset, .. } => (base, offset),
        _ => return None,
    };
    Some(Address::BaseOffset {
        base,
        offset: offset.wrapping_sub(i64::from(member.offset)),
        disp_size: DispSize::Auto,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ops::SmirOp;
    use crate::ir::types::{ArchReg, BlockId, MemWidth, OpId, RiscVReg, SignExtend, VReg};

    fn x(number: u8) -> VReg {
        VReg::Arch(ArchReg::RiscV(RiscVReg::X(number)))
    }

    fn at(base: u8, offset: i64) -> Address {
        Address::BaseOffset {
            base: x(base),
            offset,
            disp_size: DispSize::Auto,
        }
    }

    fn load(base: u8, offset: i64) -> OpKind {
        OpKind::Load {
            dst: x(5),
            addr: at(base, offset),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        }
    }

    fn runs(kinds: Vec<OpKind>) -> BlockRuns {
        let mut block = SmirBlock::new(BlockId(0), 0);
        for (index, kind) in kinds.into_iter().enumerate() {
            block.push_op(SmirOp::new(OpId(index as u16), index as u64 * 4, kind));
        }
        BlockRuns::new(&block, |kind| matches!(kind, OpKind::Fence { .. }))
    }

    #[test]
    fn interleaved_runs_need_a_register_each() {
        let accesses = (0..4).flat_map(|i| [load(10, 8 * i), load(11, 8 * i)]);
        let runs = runs(accesses.collect());
        assert_eq!(runs.shared_accesses(0), 0);
        assert_eq!(runs.shared_accesses(1), 3);
        assert_eq!(runs.shared_accesses(2), 6);
        assert_eq!(runs.shared_accesses(3), 6);
        assert!(!runs.follows(0) && !runs.follows(1));
        assert!((2..8).all(|position| runs.follows(position)));
    }

    #[test]
    fn a_run_starts_at_its_lowest_byte() {
        let store = OpKind::Store {
            src: x(6),
            addr: at(10, -16),
            width: MemWidth::B4,
        };
        let runs = runs(vec![load(10, 8), store, load(11, 0)]);
        assert_eq!(runs.members().len(), 2);
        let first = runs.member(0).unwrap();
        let run = runs.run(&first);
        assert_eq!((run.span, run.writes, run.last), (32, true, 1));
        assert_eq!((first.offset, first.bytes), (24, 8));
        assert_eq!(lowest_address(&at(10, 8), &first), Some(at(10, -16)));
        assert_eq!(runs.member(1).unwrap().offset, 0);
        assert!(runs.member(2).is_none());
    }
}
