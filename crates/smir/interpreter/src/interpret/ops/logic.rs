//! Bitwise logical op execution

use crate::context::SmirContext;
use crate::interpret::*;
use rax_smir::ir::flags::{FlagUpdate, LazyFlags};
use rax_smir::ir::memory::{MemoryError, SmirMemory};
use rax_smir::ir::ops::{OpKind, SmirOp};

impl SmirInterpreter {
    pub(crate) fn execute_op_logic(
        &self,
        ctx: &mut SmirContext,
        memory: &mut dyn SmirMemory,
        op: &SmirOp,
    ) -> Result<(), MemoryError> {
        match &op.kind {
            // ==================================================================
            // BITWISE LOGICAL
            // ==================================================================
            OpKind::And {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                let a = ctx.read_vreg(*src1);
                let b = self.read_src_operand_width(ctx, src2, *width);
                let result = (a & b) & width.mask();

                Self::write_gpr(ctx, *dst, result, *width);

                ctx.flags
                    .set_lazy_with_update(LazyFlags::logic(result, *width), *flags);
            }

            OpKind::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                let a = ctx.read_vreg(*src1);
                let b = self.read_src_operand_width(ctx, src2, *width);
                let result = (a | b) & width.mask();

                Self::write_gpr(ctx, *dst, result, *width);

                ctx.flags
                    .set_lazy_with_update(LazyFlags::logic(result, *width), *flags);
            }

            OpKind::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                let a = ctx.read_vreg(*src1);
                let b = self.read_src_operand_width(ctx, src2, *width);
                let result = (a ^ b) & width.mask();

                Self::write_gpr(ctx, *dst, result, *width);

                ctx.flags
                    .set_lazy_with_update(LazyFlags::logic(result, *width), *flags);
            }

            OpKind::Not { dst, src, width } => {
                let a = ctx.read_vreg(*src);
                let result = (!a) & width.mask();
                Self::write_gpr(ctx, *dst, result, *width);
            }

            OpKind::Test { src1, src2, width } => {
                let a = ctx.read_vreg(*src1);
                let b = self.read_src_operand_width(ctx, src2, *width);
                let result = (a & b) & width.mask();

                ctx.flags.set_lazy_logic(result, *width);
            }

            OpKind::AndNot {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                let a = ctx.read_vreg(*src1);
                let b = self.read_src_operand_width(ctx, src2, *width);
                let result = (a & !b) & width.mask();

                Self::write_gpr(ctx, *dst, result, *width);

                let lazy = if matches!(flags, FlagUpdate::Specific(_)) {
                    LazyFlags::andn(result, *width)
                } else {
                    LazyFlags::logic(result, *width)
                };
                ctx.flags.set_lazy_with_update(lazy, *flags);
            }

            _ => return self.execute_op_shift(ctx, memory, op),
        }

        Ok(())
    }
}
