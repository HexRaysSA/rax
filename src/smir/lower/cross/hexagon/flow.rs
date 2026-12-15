//! Keep the next packet PC live through optimization. A complete packet
//! has exactly one exit, even with two ordered jumps or nested loop ends.
use super::*;
use crate::smir::ir::CallTarget;
use crate::smir::ir::types::VReg;

fn address(pc: u64) -> Option<VReg> {
    Some(VReg::imm(i64::from(u32::try_from(pc).ok()?)))
}

/// The lifter already captures indirect targets from packet-entry sources,
/// writes LR under the winning guard and computes hardware-loop priority.
pub(super) fn destination(
    flow: ControlFlow,
    end: u32,
    ctx: &mut LiftContext,
    ops: &mut Vec<SmirOp>,
) -> Option<VReg> {
    let commit = ops.last()?;
    commit.kind.hexagon_clock_profile()?;
    match flow {
        ControlFlow::Fallthrough => Some(VReg::imm(i64::from(end))),
        ControlFlow::Branch { target }
        | ControlFlow::DirectBranch(target)
        | ControlFlow::Call {
            target: CallTarget::GuestAddr(target),
        } => address(target),
        ControlFlow::Call {
            target: CallTarget::Indirect(target),
        }
        | ControlFlow::IndirectBranch { target } => Some(target),
        ControlFlow::CondBranchReg {
            cond,
            taken,
            not_taken,
        } => {
            // Select before packet commit. The resulting virtual register
            // remains live as the sole input of the exit terminator.
            let dst = ctx.alloc_vreg();
            let select = SmirOp::new(
                commit.id,
                commit.guest_pc,
                OpKind::Select {
                    dst,
                    cond,
                    src_true: address(taken)?,
                    src_false: address(not_taken)?,
                    width: OpWidth::W32,
                },
            );
            ops.insert(ops.len() - 1, select);
            Some(dst)
        }
        // Memory exits, traps and ABI returns have additional effects.
        _ => None,
    }
}
