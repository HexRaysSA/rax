//! Production admission gates for AArch32 / Thumb guest SMIR lowered to
//! state-backed x86-64 native code via [`Aarch32X86_64Lowerer`](crate::smir::lower::cross::aarch32_guest_to_x86_64_host::Aarch32X86_64Lowerer).

use std::collections::HashMap;

use crate::smir::ir::SmirFunction;
use crate::smir::ir::flags::{FlagSet, FlagUpdate};
use crate::smir::ir::ops::{OpKind, SmirOp};
use crate::smir::ir::types::{BlockId, OpWidth, SrcOperand, VReg};

use super::aarch64::{aarch32_aarch64_native_op_shape_valid, aarch32_native_function_shape_valid};

/// Decide whether register-only AArch32 / Thumb SMIR is safe to lower and run
/// on an x86-64 host via [`ExecMem::run_aarch32_exit`](crate::smir::lower::runtime::ExecMem::run_aarch32_exit).
///
/// Frontier blocks named in `excluded` emit native exits and are not executed.
pub fn is_aarch32_x86_64_native_safe_excluding(
    func: &SmirFunction,
    excluded: &HashMap<BlockId, u64>,
) -> bool {
    is_aarch32_x86_64_native_safe_excluding_with_mem(func, excluded, false)
}

/// Memory-aware form of [`is_aarch32_x86_64_native_safe_excluding`].
///
/// Validates the exact AArch32 / Thumb SMIR subset implemented by
/// `Aarch32X86_64Lowerer`, including strict `FlagUpdate` checks on arithmetic
/// ops (`None`, `All`, or `Specific(NZCV)`).
pub fn is_aarch32_x86_64_native_safe_excluding_with_mem(
    func: &SmirFunction,
    excluded: &HashMap<BlockId, u64>,
    allow_mem: bool,
) -> bool {
    if !aarch32_native_function_shape_valid(func, excluded, |ops| {
        ops.chunk_by(|lhs, rhs| lhs.guest_pc == rhs.guest_pc)
            .all(|instruction| {
                instruction
                    .iter()
                    .all(|op| aarch32_aarch64_native_op_shape_valid(&op.kind, allow_mem))
                    || (allow_mem && has_local_load_writeback(instruction))
            })
    }) {
        return false;
    }

    let full_or_none = |flags: FlagUpdate| {
        flags == FlagUpdate::None
            || flags == FlagUpdate::All
            || flags == FlagUpdate::Specific(FlagSet::NZCV)
    };

    func.blocks
        .iter()
        .filter(|block| !excluded.contains_key(&block.id))
        .all(|block| {
            block.ops.iter().all(|op| match &op.kind {
                OpKind::Add { flags, .. }
                | OpKind::Sub { flags, .. }
                | OpKind::Adc { flags, .. }
                | OpKind::Sbb { flags, .. }
                | OpKind::Neg { flags, .. } => full_or_none(*flags),
                _ => true,
            })
        })
}

fn has_local_load_writeback(ops: &[SmirOp]) -> bool {
    let [save, load, writeback] = ops else {
        return false;
    };
    let OpKind::Mov {
        dst: saved @ VReg::Virtual(_),
        src: SrcOperand::Reg(original),
        width: OpWidth::W32,
    } = &save.kind
    else {
        return false;
    };
    let aliases_destination = match &load.kind {
        OpKind::Load { dst, .. } => dst == original,
        OpKind::LoadPair { dst1, dst2, .. } => dst1 == original || dst2 == original,
        _ => false,
    };
    if !aliases_destination || !aarch32_aarch64_native_op_shape_valid(&load.kind, true) {
        return false;
    }

    // The x86 lowerer spills the saved index in its frame across the load
    // callback. Validate the remaining writeback as ordinary A32 arithmetic.
    let mut restored = writeback.kind.clone();
    let (OpKind::Add {
        dst,
        src1,
        src2,
        flags: FlagUpdate::None,
        ..
    }
    | OpKind::Sub {
        dst,
        src1,
        src2,
        flags: FlagUpdate::None,
        ..
    }) = &mut restored
    else {
        return false;
    };
    let (SrcOperand::Reg(index) | SrcOperand::Shifted { reg: index, .. }) = src2 else {
        return false;
    };
    if dst != src1 || index != saved {
        return false;
    }
    *index = *original;
    aarch32_aarch64_native_op_shape_valid(&restored, true)
}

/// Fast per-instruction pre-check used by the multi-block AArch32/Thumb user
/// JIT CFG builder before committing an instruction to a native basic block.
///
/// The complete `SmirFunction` is still validated against the host's fail-closed
/// production gate (`is_aarch32_x86_64_native_safe_excluding_with_mem` or
/// `is_aarch32_aarch64_native_clobber_safe_excluding_with_mem`) before lowering.
pub(crate) fn is_aarch32_host_insn_admitted(
    pc: u32,
    len: u32,
    thumb: bool,
    ops: &[SmirOp],
    cf: &crate::smir::lift::ControlFlow,
) -> bool {
    use crate::smir::ir::CallTarget;
    use crate::smir::ir::types::{ArchReg, ArmReg, Condition};
    use crate::smir::lift::ControlFlow;

    let gpr15 =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::Arm(ArmReg::X(index))) if *index < 15);
    let gpr14 =
        |reg: &VReg| matches!(reg, VReg::Arch(ArchReg::Arm(ArmReg::X(index))) if *index < 14);
    let aligned_same_mode = |addr: u64| {
        addr <= u64::from(u32::MAX) && if thumb { addr & 1 == 0 } else { addr & 3 == 0 }
    };
    let cont_pc = u64::from(pc.wrapping_add(len));

    let ordinary_ok = |slice: &[SmirOp]| -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            let full_or_none = |flags: FlagUpdate| {
                flags == FlagUpdate::None
                    || flags == FlagUpdate::All
                    || flags == FlagUpdate::Specific(FlagSet::NZCV)
            };
            let shape_ok = slice
                .iter()
                .all(|op| aarch32_aarch64_native_op_shape_valid(&op.kind, true))
                || has_local_load_writeback(slice);
            shape_ok
                && slice.iter().all(|op| match &op.kind {
                    OpKind::Add { flags, .. }
                    | OpKind::Sub { flags, .. }
                    | OpKind::Adc { flags, .. }
                    | OpKind::Sbb { flags, .. }
                    | OpKind::Neg { flags, .. } => full_or_none(*flags),
                    _ => true,
                })
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            slice
                .iter()
                .all(|op| aarch32_aarch64_native_op_shape_valid(&op.kind, true))
        }
    };

    match cf {
        ControlFlow::Fallthrough | ControlFlow::NextInsn => ordinary_ok(ops),
        ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
            aligned_same_mode(*target) && ordinary_ok(ops)
        }
        ControlFlow::CondBranch {
            cond,
            target,
            fallthrough,
        } => {
            !matches!(cond, Condition::Parity | Condition::NoParity)
                && aligned_same_mode(*target)
                && aligned_same_mode(*fallthrough)
                && ordinary_ok(ops)
        }
        ControlFlow::CondBranchReg {
            cond,
            taken,
            not_taken,
        } => {
            gpr15(cond)
                && aligned_same_mode(*taken)
                && aligned_same_mode(*not_taken)
                && ordinary_ok(ops)
        }
        ControlFlow::IndirectBranch { target } => gpr15(target) && ordinary_ok(ops),
        ControlFlow::Call { target } => {
            if cont_pc > u64::from(u32::MAX) || (cont_pc & 1) != 0 {
                return false;
            }
            let link_ok = |link: &SmirOp, expected_opt: Option<u64>| {
                let OpKind::Mov {
                    dst: VReg::Arch(ArchReg::Arm(ArmReg::X(14))),
                    src: SrcOperand::Imm(imm),
                    width: OpWidth::W32,
                } = &link.kind
                else {
                    return false;
                };
                match expected_opt {
                    Some(exp) => *imm == exp as i64,
                    None => *imm == cont_pc as i64 || *imm == (cont_pc | 1) as i64,
                }
            };
            match target {
                CallTarget::GuestAddr(addr) => {
                    let Some((link, prefix)) = ops.split_last() else {
                        return false;
                    };
                    *addr <= u64::from(u32::MAX)
                        && (*addr & 1) == 0
                        && link_ok(link, None)
                        && ordinary_ok(prefix)
                }
                CallTarget::GuestAddrInterworking { addr, thumb: dst_t } => {
                    let Some((link, prefix)) = ops.split_last() else {
                        return false;
                    };
                    *addr <= u64::from(u32::MAX)
                        && (if *dst_t {
                            *addr & 1 == 0
                        } else {
                            *addr & 3 == 0
                        })
                        && link_ok(link, Some(cont_pc | u64::from(!*dst_t)))
                        && ordinary_ok(prefix)
                }
                CallTarget::IndirectInterworking(reg) if gpr14(reg) => {
                    let Some((link, prefix)) = ops.split_last() else {
                        return false;
                    };
                    link_ok(link, None) && ordinary_ok(prefix)
                }
                CallTarget::IndirectInterworking(VReg::Virtual(snap)) => {
                    let [prefix @ .., snap_op, link] = ops else {
                        return false;
                    };
                    matches!(
                        &snap_op.kind,
                        OpKind::Mov {
                            dst: VReg::Virtual(id),
                            src: SrcOperand::Reg(VReg::Arch(ArchReg::Arm(ArmReg::X(14)))),
                            width: OpWidth::W32,
                        } if id == snap
                    ) && link_ok(link, None)
                        && ordinary_ok(prefix)
                }
                _ => false,
            }
        }
        _ => false,
    }
}
