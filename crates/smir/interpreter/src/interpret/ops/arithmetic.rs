//! Integer arithmetic op execution

use crate::context::{ArchRegState, ExitReason, SmirContext};
use crate::interpret::*;
use rax_smir::ir::flags::{LazyFlagOp, LazyFlags};
use rax_smir::ir::memory::{MemoryError, SmirMemory};
use rax_smir::ir::ops::{OpKind, SmirOp, X86GprOperand};

impl SmirInterpreter {
    /// Complete a division by zero, or leave at `pc` when it traps.
    ///
    /// `UDIV` and `SDIV` of the Arm A profile have the quotient zero (Arm ARM
    /// DDI 0487, C6.2, "UDIV"). RISC-V has a quotient with all bits set and the
    /// dividend as remainder (unprivileged ISA, "Division Operations"). x86
    /// raises #DE and SBPF a trap. The lifters of the other guests replace a
    /// divisor of zero before the operation.
    fn divide_by_zero(
        ctx: &mut SmirContext,
        pc: GuestAddr,
        quotient: VReg,
        remainder: Option<VReg>,
        dividend: u64,
        width: OpWidth,
    ) {
        match ctx.arch_regs {
            ArchRegState::Aarch64(_) | ArchRegState::RiscV(_) => {
                let all_ones = matches!(ctx.arch_regs, ArchRegState::RiscV(_));
                let value = if all_ones { width.mask() } else { 0 };
                Self::write_gpr(ctx, quotient, value, width);
                if let Some(remainder) = remainder {
                    Self::write_gpr(ctx, remainder, dividend, width);
                }
            }
            ArchRegState::Ebpf(_) => ctx.request_exit(ExitReason::EbpfTrap(
                rax_model_ebpf::EbpfTrap::DivideByZero { pc },
            )),
            _ => ctx.request_exit(ExitReason::Undefined {
                addr: pc,
                opcode: 0,
            }),
        }
    }

    pub(crate) fn execute_op_arithmetic(
        &self,
        ctx: &mut SmirContext,
        memory: &mut dyn SmirMemory,
        op: &SmirOp,
    ) -> Result<(), MemoryError> {
        match &op.kind {
            // ==================================================================
            // INTEGER ARITHMETIC
            // ==================================================================
            OpKind::Add {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                let a = ctx.read_vreg(*src1);
                let b = self.read_src_operand_width(ctx, src2, *width);
                let result = a.wrapping_add(b) & width.mask();

                Self::write_gpr(ctx, *dst, result, *width);

                if flags.updates_any() {
                    ctx.flags.set_lazy_add(a, b, result, *width);
                }
            }

            OpKind::X86Xadd(xadd) => {
                let read = |operand: X86GprOperand| {
                    let value = ctx.read_vreg(operand.vreg());
                    if operand.high_byte {
                        (value >> 8) & 0xFF
                    } else {
                        value & xadd.width.mask()
                    }
                };
                let old_dst = read(xadd.dst);
                let old_src = read(xadd.src);
                let sum = old_dst.wrapping_add(old_src) & xadd.width.mask();
                let write = |ctx: &mut SmirContext, operand: X86GprOperand, value: u64| {
                    if operand.high_byte {
                        let old_parent = ctx.read_vreg(operand.vreg());
                        ctx.write_vreg(
                            operand.vreg(),
                            (old_parent & !0xFF00) | ((value & 0xFF) << 8),
                        );
                    } else {
                        Self::write_x86_partial(ctx, operand.vreg(), value, xadd.width);
                    }
                };
                write(ctx, xadd.src, old_dst);
                write(ctx, xadd.dst, sum);
                if xadd.flags.updates_any() {
                    ctx.flags.set_lazy_add(old_dst, old_src, sum, xadd.width);
                }
            }

            OpKind::X86Cmpxchg(cmpxchg) => {
                let read = |operand: X86GprOperand| {
                    let value = ctx.read_vreg(operand.vreg());
                    if operand.high_byte {
                        (value >> 8) & 0xFF
                    } else {
                        value & cmpxchg.width.mask()
                    }
                };
                let accumulator = X86GprOperand::low(X86Reg::Rax);
                let old_accumulator = read(accumulator);
                let old_dst = read(cmpxchg.dst);
                let old_src = read(cmpxchg.src);
                let difference = old_accumulator.wrapping_sub(old_dst) & cmpxchg.width.mask();
                let write = |ctx: &mut SmirContext, operand: X86GprOperand, value: u64| {
                    if operand.high_byte {
                        let old_parent = ctx.read_vreg(operand.vreg());
                        ctx.write_vreg(
                            operand.vreg(),
                            (old_parent & !0xFF00) | ((value & 0xFF) << 8),
                        );
                    } else {
                        Self::write_x86_partial(ctx, operand.vreg(), value, cmpxchg.width);
                    }
                };
                if old_accumulator == old_dst {
                    write(ctx, cmpxchg.dst, old_src);
                } else {
                    write(ctx, accumulator, old_dst);
                }
                if cmpxchg.flags.updates_any() {
                    ctx.flags
                        .set_lazy_sub(old_accumulator, old_dst, difference, cmpxchg.width);
                }
            }

            OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                let a = ctx.read_vreg(*src1);
                let b = self.read_src_operand_width(ctx, src2, *width);
                let result = a.wrapping_sub(b) & width.mask();

                Self::write_gpr(ctx, *dst, result, *width);

                if flags.updates_any() {
                    ctx.flags.set_lazy_sub(a, b, result, *width);
                }
            }

            OpKind::Adc {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                let a = ctx.read_vreg(*src1);
                let b = self.read_src_operand_width(ctx, src2, *width);
                let carry_in = match &ctx.arch_regs {
                    ArchRegState::Aarch64(_) => !ctx.flags.get_cf(),
                    _ => ctx.flags.get_cf(),
                };
                let cf = u64::from(carry_in);
                let result = a.wrapping_add(b).wrapping_add(cf) & width.mask();

                Self::write_gpr(ctx, *dst, result, *width);

                if flags.updates_any() {
                    // Original operands + carry-in: CF/AF/OF must account for the
                    // carry (folding cf into `b` loses the carry-out).
                    ctx.flags.set_lazy_adc(a, b, cf, result, *width);
                }
            }

            OpKind::Sbb {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                let a = ctx.read_vreg(*src1);
                let b = self.read_src_operand_width(ctx, src2, *width);
                let cf = if ctx.flags.get_cf() { 1u64 } else { 0 };
                let result = a.wrapping_sub(b).wrapping_sub(cf) & width.mask();

                Self::write_gpr(ctx, *dst, result, *width);

                if flags.updates_any() {
                    ctx.flags.set_lazy_sbb(a, b, cf, result, *width);
                }
            }

            OpKind::Neg {
                dst,
                src,
                width,
                flags,
            } => {
                let a = ctx.read_vreg(*src);
                let result = (0u64.wrapping_sub(a)) & width.mask();

                Self::write_gpr(ctx, *dst, result, *width);

                if flags.updates_any() {
                    ctx.flags.lazy = Some(LazyFlags {
                        op: LazyFlagOp::Neg,
                        result,
                        left: a,
                        right: 0,
                        width: *width,
                        high: 0,
                    });
                }
            }

            OpKind::Inc {
                dst,
                src,
                width,
                flags,
            } => {
                let a = ctx.read_vreg(*src);
                let result = a.wrapping_add(1) & width.mask();
                Self::write_x86_partial(ctx, *dst, result, *width);

                if flags.updates_any() {
                    ctx.flags
                        .set_lazy_partial(LazyFlags::inc(a, result, *width));
                }
            }

            OpKind::Dec {
                dst,
                src,
                width,
                flags,
            } => {
                let a = ctx.read_vreg(*src);
                let result = a.wrapping_sub(1) & width.mask();
                Self::write_x86_partial(ctx, *dst, result, *width);

                if flags.updates_any() {
                    ctx.flags
                        .set_lazy_partial(LazyFlags::dec(a, result, *width));
                }
            }

            OpKind::Cmp { src1, src2, width } => {
                let a = ctx.read_vreg(*src1);
                let b = self.read_src_operand_width(ctx, src2, *width);
                let result = a.wrapping_sub(b) & width.mask();

                ctx.flags.set_lazy_sub(a, b, result, *width);
            }

            OpKind::Cmn { src1, src2, width } => {
                let a = ctx.read_vreg(*src1);
                let b = self.read_src_operand_width(ctx, src2, *width);
                let result = a.wrapping_add(b) & width.mask();

                ctx.flags.set_lazy_add(a, b, result, *width);
            }

            OpKind::MulU {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } => {
                let a = ctx.read_vreg(*src1) & width.mask();
                let b = self.read_src_operand_width(ctx, src2, *width) & width.mask();

                let (result_lo, result_hi) = match width {
                    OpWidth::W8 => {
                        let r = (a as u16) * (b as u16);
                        ((r & 0xFF) as u64, ((r >> 8) & 0xFF) as u64)
                    }
                    OpWidth::W16 => {
                        let r = (a as u32) * (b as u32);
                        ((r & 0xFFFF) as u64, ((r >> 16) & 0xFFFF) as u64)
                    }
                    OpWidth::W32 => {
                        let r = (a as u64) * (b as u64);
                        (r & 0xFFFF_FFFF, (r >> 32) & 0xFFFF_FFFF)
                    }
                    OpWidth::W64 => {
                        let r = (a as u128) * (b as u128);
                        (r as u64, (r >> 64) as u64)
                    }
                    OpWidth::W128 => {
                        // 128-bit multiply not supported
                        (a.wrapping_mul(b), 0)
                    }
                };

                if *width == OpWidth::W8 {
                    // 8-bit MUL: the full 16-bit product lives in AX (AH:AL);
                    // DX is untouched. Merge the 16-bit product into AX.
                    Self::write_gpr(ctx, *dst_lo, result_lo | (result_hi << 8), OpWidth::W16);
                } else {
                    Self::write_gpr(ctx, *dst_lo, result_lo, *width);
                    if let Some(hi) = dst_hi {
                        Self::write_gpr(ctx, *hi, result_hi, *width);
                    }
                }

                ctx.flags.set_lazy_with_update(
                    LazyFlags {
                        op: LazyFlagOp::Mul,
                        result: result_lo,
                        left: a,
                        right: b,
                        width: *width,
                        high: result_hi,
                    },
                    *flags,
                );
            }

            OpKind::MulS {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } => {
                let a = self.sign_extend(ctx.read_vreg(*src1), *width);
                let b = self.sign_extend(self.read_src_operand_width(ctx, src2, *width), *width);

                let (result_lo, result_hi) = match width {
                    OpWidth::W8 => {
                        let r = (a as i8 as i16) * (b as i8 as i16);
                        ((r as u16 & 0xFF) as u64, (((r as u16) >> 8) & 0xFF) as u64)
                    }
                    OpWidth::W16 => {
                        let r = (a as i16 as i32) * (b as i16 as i32);
                        (
                            (r as u32 & 0xFFFF) as u64,
                            (((r as u32) >> 16) & 0xFFFF) as u64,
                        )
                    }
                    OpWidth::W32 => {
                        let r = (a as i32 as i64) * (b as i32 as i64);
                        ((r as u64 & 0xFFFF_FFFF), ((r as u64) >> 32) & 0xFFFF_FFFF)
                    }
                    OpWidth::W64 => {
                        let r = (a as i64 as i128) * (b as i64 as i128);
                        (r as u64, (r >> 64) as u64)
                    }
                    OpWidth::W128 => ((a as i64).wrapping_mul(b as i64) as u64, 0),
                };

                if *width == OpWidth::W8 {
                    // 8-bit IMUL: the full 16-bit product lives in AX (AH:AL);
                    // DX is untouched.
                    Self::write_gpr(ctx, *dst_lo, result_lo | (result_hi << 8), OpWidth::W16);
                } else {
                    Self::write_gpr(ctx, *dst_lo, result_lo, *width);
                    if let Some(hi) = dst_hi {
                        Self::write_gpr(ctx, *hi, result_hi, *width);
                    }
                }

                ctx.flags.set_lazy_with_update(
                    LazyFlags {
                        // Signed: CF/OF iff the product isn't the sign-extension
                        // of the low half (distinct from unsigned Mul's high!=0).
                        op: LazyFlagOp::Imul,
                        result: result_lo,
                        left: a as u64,
                        right: b as u64,
                        width: *width,
                        high: result_hi,
                    },
                    *flags,
                );
            }

            OpKind::MulAdd {
                dst,
                acc,
                src1,
                src2,
                width,
            } => {
                let a = ctx.read_vreg(*src1) & width.mask();
                let b = ctx.read_vreg(*src2) & width.mask();
                let c = ctx.read_vreg(*acc) & width.mask();
                let result = c.wrapping_add(a.wrapping_mul(b)) & width.mask();
                Self::write_gpr(ctx, *dst, result, *width);
            }

            OpKind::MulSub {
                dst,
                acc,
                src1,
                src2,
                width,
            } => {
                let a = ctx.read_vreg(*src1) & width.mask();
                let b = ctx.read_vreg(*src2) & width.mask();
                let c = ctx.read_vreg(*acc) & width.mask();
                let result = c.wrapping_sub(a.wrapping_mul(b)) & width.mask();
                Self::write_gpr(ctx, *dst, result, *width);
            }

            OpKind::DivU {
                quot,
                rem,
                src1,
                src2,
                width,
                ..
            } => {
                let mask = width.mask();
                let b = (self.read_src_operand_width(ctx, src2, *width) & mask) as u128;
                if b == 0 {
                    let dividend = ctx.read_vreg(*src1) & mask;
                    Self::divide_by_zero(ctx, op.guest_pc, *quot, *rem, dividend, *width);
                    return Ok(());
                }
                // x86 DIV divides the double-width RDX:RAX (AX for 8-bit) by the
                // operand; non-x86 contexts have no high half (single-width div).
                let lo = ctx.read_vreg(*src1) & mask;
                let is_x86 = matches!(ctx.arch_regs, ArchRegState::X86_64(_));
                let dividend: u128 = if !is_x86 {
                    lo as u128
                } else if *width == OpWidth::W8 {
                    (ctx.read_arch_reg(ArchReg::X86(X86Reg::Rax)) & 0xFFFF) as u128
                } else {
                    let hi = ctx.read_arch_reg(ArchReg::X86(X86Reg::Rdx)) & mask;
                    ((hi as u128) << width.bits()) | (lo as u128)
                };
                let q = dividend / b;
                let r = dividend % b;
                if q > mask as u128 {
                    // Quotient overflow -> #DE.
                    ctx.request_exit(ExitReason::Undefined {
                        addr: op.guest_pc,
                        opcode: 0,
                    });
                    return Ok(());
                }
                let (q, r) = (q as u64, r as u64);
                if is_x86 && *width == OpWidth::W8 {
                    // 8-bit: quotient -> AL, remainder -> AH.
                    let rax = ctx.read_arch_reg(ArchReg::X86(X86Reg::Rax));
                    let new = (rax & !0xFFFF) | ((r & 0xFF) << 8) | (q & 0xFF);
                    ctx.write_arch_reg(ArchReg::X86(X86Reg::Rax), new);
                } else {
                    Self::write_gpr(ctx, *quot, q, *width);
                    if let Some(rem_reg) = rem {
                        Self::write_gpr(ctx, *rem_reg, r, *width);
                    }
                }
            }

            OpKind::DivS {
                quot,
                rem,
                src1,
                src2,
                width,
                ..
            } => {
                let mask = width.mask();
                let bits = width.bits();
                let b = self.sign_extend(self.read_src_operand_width(ctx, src2, *width), *width)
                    as i64 as i128;
                if b == 0 {
                    let dividend = ctx.read_vreg(*src1) & mask;
                    Self::divide_by_zero(ctx, op.guest_pc, *quot, *rem, dividend, *width);
                    return Ok(());
                }
                let is_x86 = matches!(ctx.arch_regs, ArchRegState::X86_64(_));
                // Signed double-width dividend: RDX:RAX (AX for 8-bit) on x86.
                let dividend: i128 = if !is_x86 {
                    self.sign_extend(ctx.read_vreg(*src1), *width) as i64 as i128
                } else if *width == OpWidth::W8 {
                    ((ctx.read_arch_reg(ArchReg::X86(X86Reg::Rax)) & 0xFFFF) as u16) as i16 as i128
                } else {
                    let lo = ctx.read_vreg(*src1) & mask;
                    let hi = ctx.read_arch_reg(ArchReg::X86(X86Reg::Rdx)) & mask;
                    let combined = ((hi as u128) << bits) | (lo as u128);
                    Self::sext128(combined, bits * 2)
                };
                let q = dividend.wrapping_div(b);
                let r = dividend.wrapping_rem(b);
                // x86 IDIV and Solana SBPF SDIV/SREM raise a trap when the
                // quotient does not fit (RFC 9669 SDIV/SMOD sanitizes MIN/-1
                // before DivS).
                if is_x86 || matches!(ctx.arch_regs, ArchRegState::Ebpf(_)) {
                    let qmax = (1i128 << (bits - 1)) - 1;
                    let qmin = -(1i128 << (bits - 1));
                    if q < qmin || q > qmax {
                        ctx.request_exit(if matches!(ctx.arch_regs, ArchRegState::Ebpf(_)) {
                            ExitReason::EbpfTrap(rax_model_ebpf::EbpfTrap::DivideOverflow {
                                pc: op.guest_pc,
                            })
                        } else {
                            ExitReason::Undefined {
                                addr: op.guest_pc,
                                opcode: 0,
                            }
                        });
                        return Ok(());
                    }
                }
                let (q, r) = ((q as u64) & mask, (r as u64) & mask);
                if is_x86 && *width == OpWidth::W8 {
                    let rax = ctx.read_arch_reg(ArchReg::X86(X86Reg::Rax));
                    let new = (rax & !0xFFFF) | ((r & 0xFF) << 8) | (q & 0xFF);
                    ctx.write_arch_reg(ArchReg::X86(X86Reg::Rax), new);
                } else {
                    Self::write_gpr(ctx, *quot, q, *width);
                    if let Some(rem_reg) = rem {
                        Self::write_gpr(ctx, *rem_reg, r, *width);
                    }
                }
            }

            _ => return self.execute_op_logic(ctx, memory, op),
        }

        Ok(())
    }
}
