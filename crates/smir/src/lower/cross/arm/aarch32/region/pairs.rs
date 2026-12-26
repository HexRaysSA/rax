//! Exclusive loads and stores that act as one atomic operation.
//!
//! Other CPUs that share the memory can store to the reserved bytes between
//! the two instructions, and the store has to fail then even if they restored
//! the old value. If no instruction between the two accesses memory, nobody
//! can tell the pair from one that loaded the value right before the store.
//! The store is then a comparison of the memory with the loaded value and an
//! exchange, in one access of the host.
//!
//! The pair can span blocks: a comparison often leaves the straight line
//! between the instructions. The compiler emits the instructions up to the
//! store a second time then, because the block of the store can also be
//! entered without the load.

use super::Region;
use super::op::{Exclusive, Op};

/// Blocks after that of the load in which the store is searched for.
const FOLLOWING_BLOCKS: usize = 2;

/// Block index and position in it.
pub(super) type Position = (usize, usize);

/// An exclusive load and the store that uses its reservation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ExclusivePair {
    pub(super) load: Position,
    pub(super) store: Position,
    /// The blocks after that of the load up to that of the store. Each one
    /// falls through into the next.
    pub(super) following: Vec<usize>,
}

/// The pairs of a region. `is_inline` tells whether an operation runs without
/// the runtime.
pub(super) fn find(region: &Region, is_inline: impl Fn(&Op) -> bool) -> Vec<ExclusivePair> {
    let mut pairs = Vec::new();
    for (index, block) in region.blocks.iter().enumerate() {
        for (position, insn) in block.insns.iter().enumerate() {
            let Op::LoadExclusive(access) = &insn.op else {
                continue;
            };
            // The address of the store is computed again after the load. A
            // load that did not run would leave an unpaired store.
            let keeps_base = access.rt != access.rn && access.rt2 != Some(access.rn);
            if insn.condition.is_none() && keeps_base {
                pairs.extend(pair_at(region, (index, position), access, &is_inline));
            }
        }
    }
    pairs
}

/// Follows the straight line after the load to its store.
fn pair_at(
    region: &Region,
    load: Position,
    access: &Exclusive,
    is_inline: impl Fn(&Op) -> bool,
) -> Option<ExclusivePair> {
    let (mut index, mut position) = (load.0, load.1 + 1);
    let mut following = Vec::new();
    loop {
        let block = &region.blocks[index];
        for (at, insn) in block.insns.iter().enumerate().skip(position) {
            if let Op::StoreExclusive { access: store, .. } = &insn.op {
                let is_same =
                    (store.rn, store.offset, store.size) == (access.rn, access.offset, access.size);
                // If the store does not run, the reservation could still
                // serve another one.
                let is_last = insn.condition.is_none()
                    || !block.insns[at + 1..]
                        .iter()
                        .any(|insn| matches!(insn.op, Op::StoreExclusive { .. }));
                return (is_same && is_last).then_some(ExclusivePair {
                    load,
                    store: (index, at),
                    following,
                });
            }
            let is_register_only = match &insn.op {
                Op::Branch { link: None, .. } | Op::CompareBranch { .. } => true,
                Op::Barrier => false,
                op => !op.is_control() && is_inline(op),
            };
            if !is_register_only || insn.op.registers_written() >> access.rn & 1 != 0 {
                return None;
            }
        }
        if block.is_closed() || following.len() == FOLLOWING_BLOCKS {
            return None;
        }
        index = region
            .blocks
            .iter()
            .position(|next| next.pc == block.end() && next.thumb == block.thumb)?;
        following.push(index);
        position = 0;
    }
}
