//! Legacy 32-bit compatibility/protected-mode (`X86LiftMode::Mode32`) BCD
//! adjustment instruction lifting: `DAA`, `DAS`, `AAA`, `AAS`, `AAM`, and `AAD`.

use crate::smir::ir::TrapKind;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::{OpKind, SmirOp};
use crate::smir::ir::types::{Condition, OpId, OpWidth, SrcOperand, VReg};
use crate::smir::lift::x86_64::{X86_64Lifter, X86Prefix};
use crate::smir::lift::{ControlFlow, LiftContext, LiftError, LiftResult};

fn push_op(ops: &mut Vec<SmirOp>, pc: u64, kind: OpKind) {
    ops.push(SmirOp::new(OpId(ops.len() as u16), pc, kind));
}

/// Compute `SF`, `ZF`, `PF` from `al_val` (low 8 bits) and merge them with
/// `flags_in` (clearing `clear_mask`) plus optional `extra_flags` (e.g. `AF|CF`).
fn emit_szp_flags_merge(
    ops: &mut Vec<SmirOp>,
    pc: u64,
    ctx: &mut LiftContext,
    flags_in: VReg,
    al_val: VReg,
    clear_mask: i64,
    extra_flags: &[VReg],
) {
    push_op(
        ops,
        pc,
        OpKind::Test {
            src1: al_val,
            src2: SrcOperand::Reg(al_val),
            width: OpWidth::W8,
        },
    );
    let szp_raw = ctx.alloc_vreg();
    push_op(ops, pc, OpKind::ReadFlags { dst: szp_raw });
    let szp = ctx.alloc_vreg();
    push_op(
        ops,
        pc,
        OpKind::And {
            dst: szp,
            src1: szp_raw,
            src2: SrcOperand::Imm(0xC4), // SF(7) | ZF(6) | PF(2)
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    );
    let preserved = ctx.alloc_vreg();
    push_op(
        ops,
        pc,
        OpKind::And {
            dst: preserved,
            src1: flags_in,
            src2: SrcOperand::Imm(!clear_mask),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    );
    let mut acc = ctx.alloc_vreg();
    push_op(
        ops,
        pc,
        OpKind::Or {
            dst: acc,
            src1: preserved,
            src2: SrcOperand::Reg(szp),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    );
    for &extra in extra_flags {
        let next = ctx.alloc_vreg();
        push_op(
            ops,
            pc,
            OpKind::Or {
                dst: next,
                src1: acc,
                src2: SrcOperand::Reg(extra),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        acc = next;
    }
    push_op(ops, pc, OpKind::WriteFlags { src: acc });
}

impl X86_64Lifter {
    /// Lift Mode32 `DAA` (`27`) and `DAS` (`2F`) into branchless pure SMIR.
    pub(crate) fn lift_daa_das(
        &self,
        is_das: bool,
        prefix: &X86Prefix,
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if prefix.lock {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: vec![if is_das { 0x2F } else { 0x27 }],
            });
        }
        let mut ops = Vec::with_capacity(32);

        let flags_in = ctx.alloc_vreg();
        push_op(&mut ops, pc, OpKind::ReadFlags { dst: flags_in });

        let old_al = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::And {
                dst: old_al,
                src1: self.gpr(0),
                src2: SrcOperand::Imm(0xFF),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let low_nib = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::And {
                dst: low_nib,
                src1: old_al,
                src2: SrcOperand::Imm(0x0F),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let old_cf = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::And {
                dst: old_cf,
                src1: flags_in,
                src2: SrcOperand::Imm(1),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let old_af_raw = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Shr {
                dst: old_af_raw,
                src: flags_in,
                amount: SrcOperand::Imm(4),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let old_af = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::And {
                dst: old_af,
                src1: old_af_raw,
                src2: SrcOperand::Imm(1),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );

        // cond1 = (low_nib > 9) | old_af
        push_op(
            &mut ops,
            pc,
            OpKind::Cmp {
                src1: low_nib,
                src2: SrcOperand::Imm(9),
                width: OpWidth::W64,
            },
        );
        let nib_gt9 = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::SetCC {
                dst: nib_gt9,
                cond: Condition::Ugt,
                width: OpWidth::W64,
            },
        );
        let cond1 = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Or {
                dst: cond1,
                src1: nib_gt9,
                src2: SrcOperand::Reg(old_af),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );

        // Step 1: al_adj1 = old_al ± 6; carry1 = overflow/borrow out of 8 bits.
        let al_step1_wide = ctx.alloc_vreg();
        let carry1 = ctx.alloc_vreg();
        if is_das {
            push_op(
                &mut ops,
                pc,
                OpKind::Sub {
                    dst: al_step1_wide,
                    src1: old_al,
                    src2: SrcOperand::Imm(6),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
            );
            push_op(
                &mut ops,
                pc,
                OpKind::Cmp {
                    src1: old_al,
                    src2: SrcOperand::Imm(6),
                    width: OpWidth::W64,
                },
            );
            push_op(
                &mut ops,
                pc,
                OpKind::SetCC {
                    dst: carry1,
                    cond: Condition::Ult,
                    width: OpWidth::W64,
                },
            );
        } else {
            push_op(
                &mut ops,
                pc,
                OpKind::Add {
                    dst: al_step1_wide,
                    src1: old_al,
                    src2: SrcOperand::Imm(6),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
            );
            let shifted_c1 = ctx.alloc_vreg();
            push_op(
                &mut ops,
                pc,
                OpKind::Shr {
                    dst: shifted_c1,
                    src: al_step1_wide,
                    amount: SrcOperand::Imm(8),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
            );
            push_op(
                &mut ops,
                pc,
                OpKind::And {
                    dst: carry1,
                    src1: shifted_c1,
                    src2: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
            );
        }
        let al_step1_byte = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::And {
                dst: al_step1_byte,
                src1: al_step1_wide,
                src2: SrcOperand::Imm(0xFF),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let al1 = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Select {
                dst: al1,
                cond: cond1,
                src_true: al_step1_byte,
                src_false: old_al,
                width: OpWidth::W64,
            },
        );
        let zero = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Mov {
                dst: zero,
                src: SrcOperand::Imm(0),
                width: OpWidth::W64,
            },
        );
        let cf_if_cond1 = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Or {
                dst: cf_if_cond1,
                src1: old_cf,
                src2: SrcOperand::Reg(carry1),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let cf1 = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Select {
                dst: cf1,
                cond: cond1,
                src_true: cf_if_cond1,
                src_false: zero,
                width: OpWidth::W64,
            },
        );

        // Step 2: cond2 = (old_al > 0x99) | old_cf
        push_op(
            &mut ops,
            pc,
            OpKind::Cmp {
                src1: old_al,
                src2: SrcOperand::Imm(0x99),
                width: OpWidth::W64,
            },
        );
        let al_gt99 = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::SetCC {
                dst: al_gt99,
                cond: Condition::Ugt,
                width: OpWidth::W64,
            },
        );
        let cond2 = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Or {
                dst: cond2,
                src1: al_gt99,
                src2: SrcOperand::Reg(old_cf),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let al_step2_wide = ctx.alloc_vreg();
        if is_das {
            push_op(
                &mut ops,
                pc,
                OpKind::Sub {
                    dst: al_step2_wide,
                    src1: al1,
                    src2: SrcOperand::Imm(0x60),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
            );
        } else {
            push_op(
                &mut ops,
                pc,
                OpKind::Add {
                    dst: al_step2_wide,
                    src1: al1,
                    src2: SrcOperand::Imm(0x60),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
            );
        }
        let al_step2_byte = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::And {
                dst: al_step2_byte,
                src1: al_step2_wide,
                src2: SrcOperand::Imm(0xFF),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let al_final = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Select {
                dst: al_final,
                cond: cond2,
                src_true: al_step2_byte,
                src_false: al1,
                width: OpWidth::W64,
            },
        );
        let one = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Mov {
                dst: one,
                src: SrcOperand::Imm(1),
                width: OpWidth::W64,
            },
        );
        let cf_final = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Select {
                dst: cf_final,
                cond: cond2,
                src_true: one,
                src_false: cf1,
                width: OpWidth::W64,
            },
        );

        // Commit AL (preserving bits [63:8] of RAX).
        push_op(
            &mut ops,
            pc,
            OpKind::Mov {
                dst: self.gpr(0),
                src: SrcOperand::Reg(al_final),
                width: OpWidth::W8,
            },
        );

        let af_shifted = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Shl {
                dst: af_shifted,
                src: cond1,
                amount: SrcOperand::Imm(4),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        emit_szp_flags_merge(
            &mut ops,
            pc,
            ctx,
            flags_in,
            al_final,
            0xD5, // SF|ZF|AF|PF|CF
            &[af_shifted, cf_final],
        );

        Ok(LiftResult::fallthrough(ops, prefix.cursor))
    }

    /// Lift Mode32 `AAA` (`37`) and `AAS` (`3F`) into branchless pure SMIR.
    pub(crate) fn lift_aaa_aas(
        &self,
        is_aas: bool,
        prefix: &X86Prefix,
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if prefix.lock {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: vec![if is_aas { 0x3F } else { 0x37 }],
            });
        }
        let mut ops = Vec::with_capacity(24);

        let flags_in = ctx.alloc_vreg();
        push_op(&mut ops, pc, OpKind::ReadFlags { dst: flags_in });

        let ax = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::And {
                dst: ax,
                src1: self.gpr(0),
                src2: SrcOperand::Imm(0xFFFF),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let low_nib = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::And {
                dst: low_nib,
                src1: ax,
                src2: SrcOperand::Imm(0x0F),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let old_af_raw = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Shr {
                dst: old_af_raw,
                src: flags_in,
                amount: SrcOperand::Imm(4),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let old_af = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::And {
                dst: old_af,
                src1: old_af_raw,
                src2: SrcOperand::Imm(1),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        push_op(
            &mut ops,
            pc,
            OpKind::Cmp {
                src1: low_nib,
                src2: SrcOperand::Imm(9),
                width: OpWidth::W64,
            },
        );
        let nib_gt9 = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::SetCC {
                dst: nib_gt9,
                cond: Condition::Ugt,
                width: OpWidth::W64,
            },
        );
        let cond = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Or {
                dst: cond,
                src1: nib_gt9,
                src2: SrcOperand::Reg(old_af),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );

        let adj_raw = ctx.alloc_vreg();
        if is_aas {
            // AX := AX - 6; AH := AH - 1; (mod 16-bit: AX - 0x0106)
            push_op(
                &mut ops,
                pc,
                OpKind::Sub {
                    dst: adj_raw,
                    src1: ax,
                    src2: SrcOperand::Imm(0x0106),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
            );
        } else {
            // AX := AX + 0x0106
            push_op(
                &mut ops,
                pc,
                OpKind::Add {
                    dst: adj_raw,
                    src1: ax,
                    src2: SrcOperand::Imm(0x0106),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
            );
        }
        let adj_ax = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::And {
                dst: adj_ax,
                src1: adj_raw,
                src2: SrcOperand::Imm(0xFF0F),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let unadj_ax = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::And {
                dst: unadj_ax,
                src1: ax,
                src2: SrcOperand::Imm(0xFF0F),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let final_ax = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Select {
                dst: final_ax,
                cond,
                src_true: adj_ax,
                src_false: unadj_ax,
                width: OpWidth::W64,
            },
        );
        push_op(
            &mut ops,
            pc,
            OpKind::Mov {
                dst: self.gpr(0),
                src: SrcOperand::Reg(final_ax),
                width: OpWidth::W16,
            },
        );

        let cf_af_set = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Mov {
                dst: cf_af_set,
                src: SrcOperand::Imm(0x11), // AF(4) | CF(0)
                width: OpWidth::W64,
            },
        );
        let zero = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Mov {
                dst: zero,
                src: SrcOperand::Imm(0),
                width: OpWidth::W64,
            },
        );
        let cf_af = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Select {
                dst: cf_af,
                cond,
                src_true: cf_af_set,
                src_false: zero,
                width: OpWidth::W64,
            },
        );
        let preserved = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::And {
                dst: preserved,
                src1: flags_in,
                src2: SrcOperand::Imm(!0x11i64),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let flags_out = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Or {
                dst: flags_out,
                src1: preserved,
                src2: SrcOperand::Reg(cf_af),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        push_op(&mut ops, pc, OpKind::WriteFlags { src: flags_out });

        Ok(LiftResult::fallthrough(ops, prefix.cursor))
    }

    /// Lift Mode32 `AAM imm8` (`D4 ib`): `AH = AL / imm8; AL = AL % imm8` (`#DE` on `imm8 == 0`).
    pub(crate) fn lift_aam(
        &self,
        bytes: &[u8],
        prefix: &X86Prefix,
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if prefix.lock {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: vec![0xD4],
            });
        }
        if bytes.is_empty() {
            return Err(LiftError::Incomplete {
                addr: pc,
                have: 0,
                need: 1,
            });
        }
        let imm8 = bytes[0];
        let bytes_consumed = prefix.cursor + 1;
        if imm8 == 0 {
            return Ok(LiftResult {
                ops: Vec::new(),
                bytes_consumed,
                control_flow: ControlFlow::Trap {
                    kind: TrapKind::DivideByZero,
                },
                branch_targets: Vec::new(),
            });
        }
        // Exact reciprocal multiplication for all al in 0..=255 and d in 1..=255:
        // m = (65535 / d) + 1 => (al * m) >> 16 == al / d.
        let d = i64::from(imm8);
        let magic = (65535 / d) + 1;

        let mut ops = Vec::with_capacity(16);

        let flags_in = ctx.alloc_vreg();
        push_op(&mut ops, pc, OpKind::ReadFlags { dst: flags_in });
        let al = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::And {
                dst: al,
                src1: self.gpr(0),
                src2: SrcOperand::Imm(0xFF),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let prod = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::MulS {
                dst_lo: prod,
                dst_hi: None,
                src1: al,
                src2: SrcOperand::Imm(magic),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );
        let ah = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Shr {
                dst: ah,
                src: prod,
                amount: SrcOperand::Imm(16),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );
        let ah_times_d = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::MulS {
                dst_lo: ah_times_d,
                dst_hi: None,
                src1: ah,
                src2: SrcOperand::Imm(d),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );
        let new_al = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Sub {
                dst: new_al,
                src1: al,
                src2: SrcOperand::Reg(ah_times_d),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );
        let ah_shifted = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Shl {
                dst: ah_shifted,
                src: ah,
                amount: SrcOperand::Imm(8),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );
        let new_ax = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Or {
                dst: new_ax,
                src1: ah_shifted,
                src2: SrcOperand::Reg(new_al),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );
        push_op(
            &mut ops,
            pc,
            OpKind::Mov {
                dst: self.gpr(0),
                src: SrcOperand::Reg(new_ax),
                width: OpWidth::W16,
            },
        );
        emit_szp_flags_merge(&mut ops, pc, ctx, flags_in, new_al, 0xC4, &[]);

        Ok(LiftResult::fallthrough(ops, bytes_consumed))
    }

    /// Lift Mode32 `AAD imm8` (`D5 ib`): `AL = (AL + AH * imm8) & 0xFF; AH = 0`.
    pub(crate) fn lift_aad(
        &self,
        bytes: &[u8],
        prefix: &X86Prefix,
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if prefix.lock {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: vec![0xD5],
            });
        }
        if bytes.is_empty() {
            return Err(LiftError::Incomplete {
                addr: pc,
                have: 0,
                need: 1,
            });
        }
        let imm8 = i64::from(bytes[0]);
        let bytes_consumed = prefix.cursor + 1;

        let mut ops = Vec::with_capacity(14);

        let flags_in = ctx.alloc_vreg();
        push_op(&mut ops, pc, OpKind::ReadFlags { dst: flags_in });
        let al = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::And {
                dst: al,
                src1: self.gpr(0),
                src2: SrcOperand::Imm(0xFF),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let ah_shifted = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Shr {
                dst: ah_shifted,
                src: self.gpr(0),
                amount: SrcOperand::Imm(8),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let ah = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::And {
                dst: ah,
                src1: ah_shifted,
                src2: SrcOperand::Imm(0xFF),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let prod = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::MulS {
                dst_lo: prod,
                dst_hi: None,
                src1: ah,
                src2: SrcOperand::Imm(imm8),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );
        let sum = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::Add {
                dst: sum,
                src1: al,
                src2: SrcOperand::Reg(prod),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );
        let new_al = ctx.alloc_vreg();
        push_op(
            &mut ops,
            pc,
            OpKind::And {
                dst: new_al,
                src1: sum,
                src2: SrcOperand::Imm(0xFF),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        // W16 write sets AL = new_al and AH = 0, preserving upper bits of EAX.
        push_op(
            &mut ops,
            pc,
            OpKind::Mov {
                dst: self.gpr(0),
                src: SrcOperand::Reg(new_al),
                width: OpWidth::W16,
            },
        );
        emit_szp_flags_merge(&mut ops, pc, ctx, flags_in, new_al, 0xC4, &[]);

        Ok(LiftResult::fallthrough(ops, bytes_consumed))
    }
}
