//! Basic blocks and control-flow edges.

use super::ops::SmirOp;
use super::types::*;
use super::{CallTarget, TrapKind};

/// Bounding interval of decoded guest bytes. A merged block can jump backwards,
/// so the last instruction need not be at the highest address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestExtent {
    pub start: GuestAddr,
    pub end: GuestAddr,
    pub last_pc: GuestAddr,
}

impl GuestExtent {
    /// A synthetic exit without guest bytes.
    pub fn empty(pc: GuestAddr) -> Self {
        Self {
            start: pc,
            end: pc,
            last_pc: pc,
        }
    }

    pub fn append(&mut self, next: Self) {
        if next.start < next.end {
            if self.start == self.end {
                *self = next;
            } else {
                self.start = self.start.min(next.start);
                self.end = self.end.max(next.end);
            }
        }
        self.last_pc = next.last_pc;
    }

    /// Return the exclusive byte end, before any guest PC wrapping.
    pub fn record(&mut self, pc: GuestAddr, bytes: u64) -> Result<GuestAddr, &'static str> {
        let end = pc.checked_add(bytes).ok_or("guest byte extent overflow")?;
        self.append(Self {
            start: pc,
            end,
            last_pc: pc,
        });
        Ok(end)
    }
}

/// A basic block
#[derive(Clone, Debug)]
pub struct SmirBlock {
    /// Block identifier
    pub id: BlockId,
    /// Guest PC at block entry
    pub guest_pc: GuestAddr,
    /// Phi nodes (for SSA, may be empty)
    pub phis: Vec<PhiNode>,
    /// Operations in this block
    pub ops: Vec<SmirOp>,
    /// Block terminator
    pub terminator: Terminator,
    /// Exact decoded extent, or None for IR constructed without source lengths.
    pub extent: Option<GuestExtent>,
    /// Estimated execution count (for hot path detection)
    pub exec_count: u64,
}

impl SmirBlock {
    /// Create a new block
    pub fn new(id: BlockId, guest_pc: GuestAddr) -> Self {
        SmirBlock {
            id,
            guest_pc,
            phis: Vec::new(),
            ops: Vec::new(),
            terminator: Terminator::Unreachable,
            extent: None,
            exec_count: 0,
        }
    }

    /// PC of the guest instruction responsible for the transfer.
    pub fn terminal_pc(&self) -> GuestAddr {
        self.extent.map_or_else(
            || self.ops.last().map_or(self.guest_pc, |op| op.guest_pc),
            |extent| extent.last_pc,
        )
    }

    /// For hand-built IR, cover each known PC with at least one byte.
    pub fn guest_extent(&self) -> Result<GuestExtent, &'static str> {
        if let Some(extent) = self.extent {
            return Ok(extent);
        }
        let mut extent = GuestExtent::empty(self.guest_pc);
        extent.record(self.guest_pc, 1)?;
        for op in &self.ops {
            extent.record(op.guest_pc, 1)?;
        }
        Ok(extent)
    }

    /// Add an operation to the block
    pub fn push_op(&mut self, op: SmirOp) {
        self.ops.push(op);
    }

    /// Set the terminator
    pub fn set_terminator(&mut self, term: Terminator) {
        self.terminator = term;
    }

    /// Get successor block IDs
    pub fn successors(&self) -> Vec<BlockId> {
        self.terminator.successors()
    }

    /// Check if block is empty (no ops, unreachable terminator)
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty() && matches!(self.terminator, Terminator::Unreachable)
    }
}

/// Phi node (SSA)
#[derive(Clone, Debug)]
pub struct PhiNode {
    pub dst: VReg,
    pub sources: Vec<(BlockId, VReg)>,
}

// ============================================================================
// Terminator
// ============================================================================

/// Block terminator
#[derive(Clone, Debug)]
pub enum Terminator {
    /// Unconditional branch
    Branch { target: BlockId },

    /// Conditional branch
    CondBranch {
        cond: VReg,
        true_target: BlockId,
        false_target: BlockId,
    },

    /// Multi-way branch (switch)
    Switch {
        index: VReg,
        targets: Vec<BlockId>,
        default: BlockId,
    },

    /// Indirect branch (computed goto)
    IndirectBranch {
        target: VReg,
        /// Possible targets (for analysis, may be incomplete)
        possible_targets: Vec<BlockId>,
    },

    /// Indirect branch through memory
    IndirectBranchMem {
        addr: Address,
        /// Possible targets (for analysis, may be incomplete)
        possible_targets: Vec<BlockId>,
    },

    /// For x86, a single value is the already-loaded return address.
    /// An empty return uses the current stack top. Other guests use their
    /// architecture-specific return convention.
    Return { values: Vec<VReg> },

    /// Call with continuation
    Call {
        target: CallTarget,
        args: Vec<VReg>,
        continuation: BlockId,
    },

    /// Tail call (no return)
    TailCall { target: CallTarget, args: Vec<VReg> },

    /// Trap (undefined, breakpoint, etc.)
    Trap { kind: TrapKind },

    /// Unreachable (for dead code)
    Unreachable,
}

impl Terminator {
    /// Return to a value already computed by the block, without a stack read.
    pub fn return_to(target: VReg) -> Self {
        Self::Return {
            values: vec![target],
        }
    }

    /// Get successor block IDs
    pub fn successors(&self) -> Vec<BlockId> {
        match self {
            Terminator::Branch { target } => vec![*target],
            Terminator::CondBranch {
                true_target,
                false_target,
                ..
            } => vec![*true_target, *false_target],
            Terminator::Switch {
                targets, default, ..
            } => {
                let mut v = targets.clone();
                v.push(*default);
                v
            }
            Terminator::IndirectBranch {
                possible_targets, ..
            } => possible_targets.clone(),
            Terminator::IndirectBranchMem {
                possible_targets, ..
            } => possible_targets.clone(),
            Terminator::Call { continuation, .. } => vec![*continuation],
            Terminator::Return { .. }
            | Terminator::TailCall { .. }
            | Terminator::Trap { .. }
            | Terminator::Unreachable => vec![],
        }
    }

    /// Check if this is a return
    pub fn is_return(&self) -> bool {
        matches!(self, Terminator::Return { .. })
    }

    /// Check if this is a trap
    pub fn is_trap(&self) -> bool {
        matches!(self, Terminator::Trap { .. })
    }

    /// Check if this terminates the function (no successors)
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Terminator::Return { .. }
                | Terminator::TailCall { .. }
                | Terminator::Trap { .. }
                | Terminator::Unreachable
        )
    }
}
