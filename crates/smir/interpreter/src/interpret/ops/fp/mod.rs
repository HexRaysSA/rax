//! Floating-point op execution

mod conversion;

use crate::context::{ArchRegState, ExitReason, SmirContext};
use crate::interpret::*;
use rax_smir::ir::memory::{MemoryError, SmirMemory};
use rax_smir::ir::ops::{OpKind, SmirOp};

impl SmirInterpreter {
    pub(crate) fn execute_op_fp(
        &self,
        ctx: &mut SmirContext,
        memory: &mut dyn SmirMemory,
        op: &SmirOp,
    ) -> Result<(), MemoryError> {
        match &op.kind {
            // ==================================================================
            // FLOATING POINT
            // ==================================================================
            OpKind::FAdd {
                dst,
                src1,
                src2,
                precision,
            } => {
                let a = self.read_fp(ctx, *src1, *precision);
                let b = self.read_fp(ctx, *src2, *precision);
                self.write_fp(ctx, *dst, a + b, *precision);
            }

            OpKind::FSub {
                dst,
                src1,
                src2,
                precision,
            } => {
                let a = self.read_fp(ctx, *src1, *precision);
                let b = self.read_fp(ctx, *src2, *precision);
                self.write_fp(ctx, *dst, a - b, *precision);
            }

            OpKind::FMul {
                dst,
                src1,
                src2,
                precision,
            } => {
                let a = self.read_fp(ctx, *src1, *precision);
                let b = self.read_fp(ctx, *src2, *precision);
                self.write_fp(ctx, *dst, a * b, *precision);
            }

            OpKind::FDiv {
                dst,
                src1,
                src2,
                precision,
            } => {
                let a = self.read_fp(ctx, *src1, *precision);
                let b = self.read_fp(ctx, *src2, *precision);
                self.write_fp(ctx, *dst, a / b, *precision);
            }

            OpKind::FFma {
                dst,
                src1,
                src2,
                src3,
                precision,
            } => {
                let a = self.read_fp(ctx, *src1, *precision);
                let b = self.read_fp(ctx, *src2, *precision);
                let c = self.read_fp(ctx, *src3, *precision);
                self.write_fp(ctx, *dst, a.mul_add(b, c), *precision);
            }

            OpKind::FAbs {
                dst,
                src,
                precision,
            } => {
                let a = self.read_fp(ctx, *src, *precision);
                self.write_fp(ctx, *dst, a.abs(), *precision);
            }

            OpKind::FNeg {
                dst,
                src,
                precision,
            } => {
                let a = self.read_fp(ctx, *src, *precision);
                self.write_fp(ctx, *dst, -a, *precision);
            }

            OpKind::FSqrt {
                dst,
                src,
                precision,
            } => {
                let a = self.read_fp(ctx, *src, *precision);
                self.write_fp(ctx, *dst, a.sqrt(), *precision);
            }

            OpKind::FMin {
                dst,
                src1,
                src2,
                precision,
            } => {
                let a = self.read_fp(ctx, *src1, *precision);
                let b = self.read_fp(ctx, *src2, *precision);
                self.write_fp(ctx, *dst, a.min(b), *precision);
            }

            OpKind::FMax {
                dst,
                src1,
                src2,
                precision,
            } => {
                let a = self.read_fp(ctx, *src1, *precision);
                let b = self.read_fp(ctx, *src2, *precision);
                self.write_fp(ctx, *dst, a.max(b), *precision);
            }

            // This path computes values only; it does not model the FP status
            // that `signaling` affects.
            OpKind::FCmp {
                src1,
                src2,
                precision,
                signaling: _,
            } => {
                let a = self.read_fp(ctx, *src1, *precision);
                let b = self.read_fp(ctx, *src2, *precision);
                // Set flags based on comparison
                let result = if a < b {
                    u64::MAX
                } else if a > b {
                    1
                } else {
                    0
                };
                ctx.flags.set_lazy_sub(
                    if a >= b { 1 } else { 0 },
                    if a <= b { 1 } else { 0 },
                    result,
                    OpWidth::W64,
                );
            }

            OpKind::X86FpCompare {
                src1,
                src2,
                elem,
                signaling,
                suppress_exceptions,
            } => {
                self.execute_x86_fp_compare(
                    ctx,
                    *src1,
                    *src2,
                    *elem,
                    *signaling,
                    *suppress_exceptions,
                );
            }

            OpKind::X86VectorFpCompare {
                dst,
                src1,
                src2,
                mask,
                elem,
                width,
                lanes,
                predicate,
                scalar,
                mask_destination,
                zero_upper,
                suppress_exceptions,
            } => {
                self.execute_x86_vector_fp_compare(
                    ctx,
                    *dst,
                    *src1,
                    *src2,
                    *mask,
                    *elem,
                    *width,
                    *lanes,
                    *predicate,
                    *scalar,
                    *mask_destination,
                    *zero_upper,
                    *suppress_exceptions,
                );
            }

            OpKind::X86GetExponent {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                scalar,
                mask_zeroing,
                suppress_exceptions,
            } => {
                let format = match elem {
                    VecElementType::F16 => X86_SIMD_F16,
                    VecElementType::F32 => X86_SIMD_F32,
                    VecElementType::F64 => X86_SIMD_F64,
                    _ => {
                        ctx.request_exit(ExitReason::Undefined {
                            addr: ctx.pc,
                            opcode: 0,
                        });
                        return Ok(());
                    }
                };
                if *scalar != merge.is_some()
                    || (*scalar && (*width != VecWidth::V128 || *lanes != 1))
                    || (!*scalar && *lanes != width.lanes(*elem) as u8)
                {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }

                let source = Self::read_vec(ctx, *src);
                let old = Self::read_vec(ctx, *dst);
                let mut result = if let Some(merge) = merge {
                    Self::read_vec(ctx, *merge)
                } else {
                    old
                };
                if *scalar {
                    result[2..].fill(0);
                } else {
                    result[(width.bytes() / 8) as usize..].fill(0);
                }
                let active = mask.map_or(u64::MAX, |reg| ctx.read_vreg(reg));
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let elem_bits = elem.bytes() * 8;
                let mut status = 0;
                for lane in 0..*lanes {
                    if active & (1u64 << lane) == 0 {
                        if *mask_zeroing {
                            Self::set_lane(&mut result, lane, elem_bits, 0);
                        } else {
                            Self::set_lane(
                                &mut result,
                                lane,
                                elem_bits,
                                Self::get_lane(&old, lane, elem_bits),
                            );
                        }
                        continue;
                    }
                    let source_bits = Self::get_lane(&source, lane, elem_bits);
                    let converted = Self::x86_simd_get_exponent(source_bits, format, mxcsr);
                    status |= converted.status;
                    Self::set_lane(&mut result, lane, elem_bits, converted.bits);
                }
                if !*suppress_exceptions {
                    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                        x86.mxcsr |= status;
                    }
                    if Self::x86_simd_fp_unmasked(status, mxcsr) {
                        ctx.request_exit(ExitReason::SimdFloatingPoint { addr: ctx.pc });
                        return Ok(());
                    }
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::X86GetMantissa {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                imm,
                scalar,
                mask_zeroing,
                suppress_exceptions,
            } => {
                let format = match elem {
                    VecElementType::F16 => X86_SIMD_F16,
                    VecElementType::F32 => X86_SIMD_F32,
                    VecElementType::F64 => X86_SIMD_F64,
                    _ => {
                        ctx.request_exit(ExitReason::Undefined {
                            addr: ctx.pc,
                            opcode: 0,
                        });
                        return Ok(());
                    }
                };
                if *scalar != merge.is_some()
                    || (*scalar && (*width != VecWidth::V128 || *lanes != 1))
                    || (!*scalar && *lanes != width.lanes(*elem) as u8)
                {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }

                let source = Self::read_vec(ctx, *src);
                let old = Self::read_vec(ctx, *dst);
                let mut result = if let Some(merge) = merge {
                    Self::read_vec(ctx, *merge)
                } else {
                    old
                };
                if *scalar {
                    result[2..].fill(0);
                } else {
                    result[(width.bytes() / 8) as usize..].fill(0);
                }
                let active = mask.map_or(u64::MAX, |reg| ctx.read_vreg(reg));
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let elem_bits = elem.bytes() * 8;
                let mut status = 0;
                for lane in 0..*lanes {
                    if active & (1u64 << lane) == 0 {
                        if *mask_zeroing {
                            Self::set_lane(&mut result, lane, elem_bits, 0);
                        } else {
                            Self::set_lane(
                                &mut result,
                                lane,
                                elem_bits,
                                Self::get_lane(&old, lane, elem_bits),
                            );
                        }
                        continue;
                    }
                    let source_bits = Self::get_lane(&source, lane, elem_bits);
                    let converted = Self::x86_simd_get_mantissa(source_bits, format, mxcsr, *imm);
                    status |= converted.status;
                    Self::set_lane(&mut result, lane, elem_bits, converted.bits);
                }
                if !*suppress_exceptions {
                    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                        x86.mxcsr |= status;
                    }
                    if Self::x86_simd_fp_unmasked(status, mxcsr) {
                        ctx.request_exit(ExitReason::SimdFloatingPoint { addr: ctx.pc });
                        return Ok(());
                    }
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::X86RoundScale {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                imm,
                scalar,
                mask_zeroing,
                suppress_exceptions,
            } => {
                let format = match elem {
                    VecElementType::F16 => X86_SIMD_F16,
                    VecElementType::F32 => X86_SIMD_F32,
                    VecElementType::F64 => X86_SIMD_F64,
                    _ => {
                        ctx.request_exit(ExitReason::Undefined {
                            addr: ctx.pc,
                            opcode: 0,
                        });
                        return Ok(());
                    }
                };
                if *scalar != merge.is_some()
                    || (*scalar && (*width != VecWidth::V128 || *lanes != 1))
                    || (!*scalar && *lanes != width.lanes(*elem) as u8)
                {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }

                let source = Self::read_vec(ctx, *src);
                let old = Self::read_vec(ctx, *dst);
                let mut result = if let Some(merge) = merge {
                    Self::read_vec(ctx, *merge)
                } else {
                    old
                };
                if *scalar {
                    result[2..].fill(0);
                } else {
                    result[(width.bytes() / 8) as usize..].fill(0);
                }
                let active = mask.map_or(u64::MAX, |reg| ctx.read_vreg(reg));
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let elem_bits = elem.bytes() * 8;
                let mut status = 0;
                for lane in 0..*lanes {
                    if active & (1u64 << lane) == 0 {
                        if *mask_zeroing {
                            Self::set_lane(&mut result, lane, elem_bits, 0);
                        } else {
                            Self::set_lane(
                                &mut result,
                                lane,
                                elem_bits,
                                Self::get_lane(&old, lane, elem_bits),
                            );
                        }
                        continue;
                    }
                    let source_bits = Self::get_lane(&source, lane, elem_bits);
                    let converted = Self::x86_simd_round_scale(source_bits, format, mxcsr, *imm);
                    status |= converted.status;
                    Self::set_lane(&mut result, lane, elem_bits, converted.bits);
                }
                if !*suppress_exceptions {
                    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                        x86.mxcsr |= status;
                    }
                    if Self::x86_simd_fp_unmasked(status, mxcsr) {
                        ctx.request_exit(ExitReason::SimdFloatingPoint { addr: ctx.pc });
                        return Ok(());
                    }
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::X86Reduce {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                imm,
                scalar,
                mask_zeroing,
                suppress_exceptions,
            } => {
                let format = match elem {
                    VecElementType::F16 => X86_SIMD_F16,
                    VecElementType::F32 => X86_SIMD_F32,
                    VecElementType::F64 => X86_SIMD_F64,
                    _ => {
                        ctx.request_exit(ExitReason::Undefined {
                            addr: ctx.pc,
                            opcode: 0,
                        });
                        return Ok(());
                    }
                };
                if *scalar != merge.is_some()
                    || (*scalar && (*width != VecWidth::V128 || *lanes != 1))
                    || (!*scalar && *lanes != width.lanes(*elem) as u8)
                {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }

                let source = Self::read_vec(ctx, *src);
                let old = Self::read_vec(ctx, *dst);
                let mut result = if let Some(merge) = merge {
                    Self::read_vec(ctx, *merge)
                } else {
                    old
                };
                if *scalar {
                    result[2..].fill(0);
                } else {
                    result[(width.bytes() / 8) as usize..].fill(0);
                }
                let active = mask.map_or(u64::MAX, |reg| ctx.read_vreg(reg));
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let elem_bits = elem.bytes() * 8;
                let mut status = 0;
                for lane in 0..*lanes {
                    if active & (1u64 << lane) == 0 {
                        if *mask_zeroing {
                            Self::set_lane(&mut result, lane, elem_bits, 0);
                        } else {
                            Self::set_lane(
                                &mut result,
                                lane,
                                elem_bits,
                                Self::get_lane(&old, lane, elem_bits),
                            );
                        }
                        continue;
                    }
                    let source_bits = Self::get_lane(&source, lane, elem_bits);
                    let converted = Self::x86_simd_reduce(source_bits, format, mxcsr, *imm);
                    status |= converted.status;
                    Self::set_lane(&mut result, lane, elem_bits, converted.bits);
                }
                if !*suppress_exceptions {
                    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                        x86.mxcsr |= status;
                    }
                    if Self::x86_simd_fp_unmasked(status, mxcsr) {
                        ctx.request_exit(ExitReason::SimdFloatingPoint { addr: ctx.pc });
                        return Ok(());
                    }
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::X86Range {
                dst,
                src1,
                src2,
                mask,
                elem,
                width,
                lanes,
                imm,
                scalar,
                mask_zeroing,
                suppress_exceptions,
            } => {
                let format = match elem {
                    VecElementType::F32 => X86_SIMD_F32,
                    VecElementType::F64 => X86_SIMD_F64,
                    _ => {
                        ctx.request_exit(ExitReason::Undefined {
                            addr: ctx.pc,
                            opcode: 0,
                        });
                        return Ok(());
                    }
                };
                if *imm > 0x0F
                    || (*scalar && (*width != VecWidth::V128 || *lanes != 1))
                    || (!*scalar && *lanes != width.lanes(*elem) as u8)
                    || (*mask_zeroing && mask.is_none())
                {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }

                let first = Self::read_vec(ctx, *src1);
                let second = Self::read_vec(ctx, *src2);
                let old = Self::read_vec(ctx, *dst);
                let mut result = if *scalar { first } else { old };
                if *scalar {
                    result[2..].fill(0);
                } else {
                    result[(width.bytes() / 8) as usize..].fill(0);
                }
                let active = mask.map_or(u64::MAX, |reg| ctx.read_vreg(reg));
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let elem_bits = elem.bytes() * 8;
                let mut status = 0;
                for lane in 0..*lanes {
                    if active & (1u64 << lane) == 0 {
                        if *mask_zeroing {
                            Self::set_lane(&mut result, lane, elem_bits, 0);
                        } else {
                            Self::set_lane(
                                &mut result,
                                lane,
                                elem_bits,
                                Self::get_lane(&old, lane, elem_bits),
                            );
                        }
                        continue;
                    }
                    let converted = Self::x86_simd_range(
                        Self::get_lane(&first, lane, elem_bits),
                        Self::get_lane(&second, lane, elem_bits),
                        format,
                        mxcsr,
                        *imm,
                    );
                    status |= converted.status;
                    Self::set_lane(&mut result, lane, elem_bits, converted.bits);
                }
                if !*suppress_exceptions {
                    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                        x86.mxcsr |= status;
                    }
                    if Self::x86_simd_fp_unmasked(status, mxcsr) {
                        ctx.request_exit(ExitReason::SimdFloatingPoint { addr: ctx.pc });
                        return Ok(());
                    }
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::X86FixupImm {
                dst,
                src1,
                src2,
                mask,
                elem,
                width,
                lanes,
                imm,
                scalar,
                mask_zeroing,
                suppress_exceptions,
            } => {
                let format = match elem {
                    VecElementType::F32 => X86_SIMD_F32,
                    VecElementType::F64 => X86_SIMD_F64,
                    _ => {
                        ctx.request_exit(ExitReason::Undefined {
                            addr: ctx.pc,
                            opcode: 0,
                        });
                        return Ok(());
                    }
                };
                if (*scalar && (*width != VecWidth::V128 || *lanes != 1))
                    || (!*scalar && *lanes != width.lanes(*elem) as u8)
                    || (*mask_zeroing && mask.is_none())
                {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }

                let first = Self::read_vec(ctx, *src1);
                let table = Self::read_vec(ctx, *src2);
                let old = Self::read_vec(ctx, *dst);
                let mut result = if *scalar { first } else { old };
                if *scalar {
                    result[2..].fill(0);
                } else {
                    result[(width.bytes() / 8) as usize..].fill(0);
                }
                let active = mask.map_or(u64::MAX, |reg| ctx.read_vreg(reg));
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let elem_bits = elem.bytes() * 8;
                let mut status = 0;
                for lane in 0..*lanes {
                    if active & (1u64 << lane) == 0 {
                        if *mask_zeroing {
                            Self::set_lane(&mut result, lane, elem_bits, 0);
                        } else {
                            Self::set_lane(
                                &mut result,
                                lane,
                                elem_bits,
                                Self::get_lane(&old, lane, elem_bits),
                            );
                        }
                        continue;
                    }
                    let converted = Self::x86_simd_fixup_imm(
                        Self::get_lane(&old, lane, elem_bits),
                        Self::get_lane(&first, lane, elem_bits),
                        Self::get_lane(&table, lane, elem_bits),
                        format,
                        mxcsr,
                        *imm,
                    );
                    status |= converted.status;
                    Self::set_lane(&mut result, lane, elem_bits, converted.bits);
                }
                // VFIXUPIMM treats MXCSR exception masks as set: reporting can
                // update the IE/ZE sticky flags but never raises #XM.
                if !*suppress_exceptions {
                    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                        x86.mxcsr |= status;
                    }
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::X86Exp2 {
                dst,
                src,
                mask,
                elem,
                width,
                lanes,
                mask_zeroing,
                suppress_exceptions,
            } => {
                let format = match elem {
                    VecElementType::F32 => X86_SIMD_F32,
                    VecElementType::F64 => X86_SIMD_F64,
                    _ => {
                        ctx.request_exit(ExitReason::Undefined {
                            addr: ctx.pc,
                            opcode: 0,
                        });
                        return Ok(());
                    }
                };
                if *width != VecWidth::V512
                    || *lanes != width.lanes(*elem) as u8
                    || (*mask_zeroing && mask.is_none())
                {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }

                let source = Self::read_vec(ctx, *src);
                let old = Self::read_vec(ctx, *dst);
                let mut result = old;
                let active = mask.map_or(u64::MAX, |reg| ctx.read_vreg(reg));
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let elem_bits = elem.bytes() * 8;
                let mut status = 0;
                for lane in 0..*lanes {
                    if active & (1u64 << lane) == 0 {
                        if *mask_zeroing {
                            Self::set_lane(&mut result, lane, elem_bits, 0);
                        }
                        continue;
                    }
                    let converted =
                        Self::x86_simd_exp2(Self::get_lane(&source, lane, elem_bits), format);
                    status |= converted.status;
                    Self::set_lane(&mut result, lane, elem_bits, converted.bits);
                }
                if !*suppress_exceptions {
                    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                        x86.mxcsr |= status;
                    }
                    if Self::x86_simd_fp_unmasked(status, mxcsr) {
                        ctx.request_exit(ExitReason::SimdFloatingPoint { addr: ctx.pc });
                        return Ok(());
                    }
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::X86Recip14 {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                scalar,
                mask_zeroing,
            }
            | OpKind::X86Rsqrt14 {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                scalar,
                mask_zeroing,
            } => {
                let rsqrt = matches!(op.kind, OpKind::X86Rsqrt14 { .. });
                let format = match elem {
                    VecElementType::F32 => X86_SIMD_F32,
                    VecElementType::F64 => X86_SIMD_F64,
                    _ => {
                        ctx.request_exit(ExitReason::Undefined {
                            addr: ctx.pc,
                            opcode: 0,
                        });
                        return Ok(());
                    }
                };
                if *scalar != merge.is_some()
                    || (*scalar && (*width != VecWidth::V128 || *lanes != 1))
                    || (!*scalar
                        && (!matches!(width, VecWidth::V128 | VecWidth::V256 | VecWidth::V512)
                            || *lanes != width.lanes(*elem) as u8))
                    || (*mask_zeroing && mask.is_none())
                {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }

                let source = Self::read_vec(ctx, *src);
                let old = Self::read_vec(ctx, *dst);
                let mut result = if let Some(merge) = merge {
                    Self::read_vec(ctx, *merge)
                } else {
                    old
                };
                if *scalar {
                    result[2..].fill(0);
                } else {
                    result[(width.bytes() / 8) as usize..].fill(0);
                }
                let active = mask.map_or(u64::MAX, |reg| ctx.read_vreg(reg));
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let elem_bits = elem.bytes() * 8;
                for lane in 0..*lanes {
                    if active & (1u64 << lane) == 0 {
                        if *mask_zeroing {
                            Self::set_lane(&mut result, lane, elem_bits, 0);
                        } else {
                            Self::set_lane(
                                &mut result,
                                lane,
                                elem_bits,
                                Self::get_lane(&old, lane, elem_bits),
                            );
                        }
                        continue;
                    }
                    let bits = Self::get_lane(&source, lane, elem_bits);
                    let converted = if rsqrt {
                        Self::x86_simd_rsqrt14(bits, format, mxcsr)
                    } else {
                        Self::x86_simd_recip14(bits, format, mxcsr)
                    };
                    Self::set_lane(&mut result, lane, elem_bits, converted.bits);
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::X86RecipFp16 {
                dst,
                merge,
                src,
                mask,
                width,
                lanes,
                scalar,
                mask_zeroing,
            }
            | OpKind::X86RsqrtFp16 {
                dst,
                merge,
                src,
                mask,
                width,
                lanes,
                scalar,
                mask_zeroing,
            } => {
                let rsqrt = matches!(op.kind, OpKind::X86RsqrtFp16 { .. });
                if *scalar != merge.is_some()
                    || (*scalar && (*width != VecWidth::V128 || *lanes != 1))
                    || (!*scalar
                        && (!matches!(width, VecWidth::V128 | VecWidth::V256 | VecWidth::V512)
                            || *lanes != width.lanes(VecElementType::F16) as u8))
                    || (*mask_zeroing && mask.is_none())
                {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }

                let source = Self::read_vec(ctx, *src);
                let old = Self::read_vec(ctx, *dst);
                let mut result = if let Some(merge) = merge {
                    Self::read_vec(ctx, *merge)
                } else {
                    old
                };
                if *scalar {
                    result[2..].fill(0);
                } else {
                    result[(width.bytes() / 8) as usize..].fill(0);
                }
                let active = mask.map_or(u64::MAX, |reg| ctx.read_vreg(reg));
                for lane in 0..*lanes {
                    if active & (1u64 << lane) == 0 {
                        let inactive = if *mask_zeroing {
                            0
                        } else {
                            Self::get_lane(&old, lane, 16)
                        };
                        Self::set_lane(&mut result, lane, 16, inactive);
                        continue;
                    }
                    let bits = Self::get_lane(&source, lane, 16) as u16;
                    Self::set_lane(
                        &mut result,
                        lane,
                        16,
                        u64::from(Self::x86_fp16_approx(bits, rsqrt)),
                    );
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::X86Recip28 {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                scalar,
                mask_zeroing,
                suppress_exceptions,
            } => {
                let format = match elem {
                    VecElementType::F32 => X86_SIMD_F32,
                    VecElementType::F64 => X86_SIMD_F64,
                    _ => {
                        ctx.request_exit(ExitReason::Undefined {
                            addr: ctx.pc,
                            opcode: 0,
                        });
                        return Ok(());
                    }
                };
                if *scalar != merge.is_some()
                    || (*scalar && (*width != VecWidth::V128 || *lanes != 1))
                    || (!*scalar
                        && (*width != VecWidth::V512 || *lanes != width.lanes(*elem) as u8))
                    || (*mask_zeroing && mask.is_none())
                {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }

                let source = Self::read_vec(ctx, *src);
                let old = Self::read_vec(ctx, *dst);
                let mut result = if let Some(merge) = merge {
                    Self::read_vec(ctx, *merge)
                } else {
                    old
                };
                if *scalar {
                    result[2..].fill(0);
                }
                let active = mask.map_or(u64::MAX, |reg| ctx.read_vreg(reg));
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let elem_bits = elem.bytes() * 8;
                let mut status = 0;
                for lane in 0..*lanes {
                    if active & (1u64 << lane) == 0 {
                        if *mask_zeroing {
                            Self::set_lane(&mut result, lane, elem_bits, 0);
                        } else {
                            Self::set_lane(
                                &mut result,
                                lane,
                                elem_bits,
                                Self::get_lane(&old, lane, elem_bits),
                            );
                        }
                        continue;
                    }
                    let converted =
                        Self::x86_simd_recip28(Self::get_lane(&source, lane, elem_bits), format);
                    status |= converted.status;
                    Self::set_lane(&mut result, lane, elem_bits, converted.bits);
                }
                if !*suppress_exceptions {
                    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                        x86.mxcsr |= status;
                    }
                    if Self::x86_simd_fp_unmasked(status, mxcsr) {
                        ctx.request_exit(ExitReason::SimdFloatingPoint { addr: ctx.pc });
                        return Ok(());
                    }
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::X86Rsqrt28 {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                scalar,
                mask_zeroing,
                suppress_exceptions,
            } => {
                let format = match elem {
                    VecElementType::F32 => X86_SIMD_F32,
                    VecElementType::F64 => X86_SIMD_F64,
                    _ => {
                        ctx.request_exit(ExitReason::Undefined {
                            addr: ctx.pc,
                            opcode: 0,
                        });
                        return Ok(());
                    }
                };
                if *scalar != merge.is_some()
                    || (*scalar && (*width != VecWidth::V128 || *lanes != 1))
                    || (!*scalar
                        && (*width != VecWidth::V512 || *lanes != width.lanes(*elem) as u8))
                    || (*mask_zeroing && mask.is_none())
                {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }

                let source = Self::read_vec(ctx, *src);
                let old = Self::read_vec(ctx, *dst);
                let mut result = if let Some(merge) = merge {
                    Self::read_vec(ctx, *merge)
                } else {
                    old
                };
                if *scalar {
                    result[2..].fill(0);
                }
                let active = mask.map_or(u64::MAX, |reg| ctx.read_vreg(reg));
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let elem_bits = elem.bytes() * 8;
                let mut status = 0;
                for lane in 0..*lanes {
                    if active & (1u64 << lane) == 0 {
                        if *mask_zeroing {
                            Self::set_lane(&mut result, lane, elem_bits, 0);
                        } else {
                            Self::set_lane(
                                &mut result,
                                lane,
                                elem_bits,
                                Self::get_lane(&old, lane, elem_bits),
                            );
                        }
                        continue;
                    }
                    let converted =
                        Self::x86_simd_rsqrt28(Self::get_lane(&source, lane, elem_bits), format);
                    status |= converted.status;
                    Self::set_lane(&mut result, lane, elem_bits, converted.bits);
                }
                if !*suppress_exceptions {
                    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                        x86.mxcsr |= status;
                    }
                    if Self::x86_simd_fp_unmasked(status, mxcsr) {
                        ctx.request_exit(ExitReason::SimdFloatingPoint { addr: ctx.pc });
                        return Ok(());
                    }
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::X86ScaleF {
                dst,
                src1,
                src2,
                mask,
                elem,
                width,
                lanes,
                scalar,
                mask_zeroing,
                round,
                suppress_exceptions,
            } => {
                let format = match elem {
                    VecElementType::F16 => X86_SIMD_F16,
                    VecElementType::F32 => X86_SIMD_F32,
                    VecElementType::F64 => X86_SIMD_F64,
                    _ => {
                        ctx.request_exit(ExitReason::Undefined {
                            addr: ctx.pc,
                            opcode: 0,
                        });
                        return Ok(());
                    }
                };
                if (*scalar && (*width != VecWidth::V128 || *lanes != 1))
                    || (!*scalar && *lanes != width.lanes(*elem) as u8)
                    || (*mask_zeroing && mask.is_none())
                    || (*suppress_exceptions != (*round != FpRoundMode::Dynamic))
                    || matches!(round, FpRoundMode::RoundNearestTiesAway)
                {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }

                let first = Self::read_vec(ctx, *src1);
                let second = Self::read_vec(ctx, *src2);
                let old = Self::read_vec(ctx, *dst);
                let mut result = if *scalar { first } else { old };
                if *scalar {
                    result[2..].fill(0);
                } else {
                    result[(width.bytes() / 8) as usize..].fill(0);
                }
                let active = mask.map_or(u64::MAX, |reg| ctx.read_vreg(reg));
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let mode = if *round == FpRoundMode::Dynamic {
                    self.dynamic_fp_round_mode(ctx)
                } else {
                    *round
                };
                let elem_bits = elem.bytes() * 8;
                let mut status = 0;
                for lane in 0..*lanes {
                    if active & (1u64 << lane) == 0 {
                        if *mask_zeroing {
                            Self::set_lane(&mut result, lane, elem_bits, 0);
                        } else {
                            Self::set_lane(
                                &mut result,
                                lane,
                                elem_bits,
                                Self::get_lane(&old, lane, elem_bits),
                            );
                        }
                        continue;
                    }
                    let first_bits = Self::get_lane(&first, lane, elem_bits);
                    let second_bits = Self::get_lane(&second, lane, elem_bits);
                    let converted = Self::x86_simd_scale_f(
                        first_bits,
                        second_bits,
                        format,
                        mode,
                        mxcsr,
                        *scalar,
                    );
                    status |= converted.status;
                    Self::set_lane(&mut result, lane, elem_bits, converted.bits);
                }
                if !*suppress_exceptions {
                    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                        x86.mxcsr |= status;
                    }
                    if Self::x86_simd_fp_unmasked(status, mxcsr) {
                        ctx.request_exit(ExitReason::SimdFloatingPoint { addr: ctx.pc });
                        return Ok(());
                    }
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::FConvert { dst, src, from, to } => {
                let a = self.read_fp(ctx, *src, *from);
                self.write_fp(ctx, *dst, a, *to);
            }

            OpKind::HexFp {
                dst,
                src1,
                src2,
                op,
            } => {
                let a = ctx.read_vreg(*src1);
                let b = ctx.read_vreg(*src2);
                let r = with_hexagon_fp(ctx, |status| status.eval(*op, a, b));
                ctx.write_vreg(*dst, r);
            }

            OpKind::HexFp3 {
                dst,
                src1,
                src2,
                src3,
                negate_product,
                lib,
            } => {
                let a = ctx.read_vreg(*src1) as u32;
                let b = ctx.read_vreg(*src2) as u32;
                let c = ctx.read_vreg(*src3) as u32;
                let r = with_hexagon_fp(ctx, |status| status.fused(a, b, c, *negate_product, *lib));
                ctx.write_vreg(*dst, r as u64);
            }

            OpKind::HexFpRecip {
                dst,
                pred,
                src1,
                src2,
                kind,
            } => {
                let rs = ctx.read_vreg(*src1) as u32;
                let rt = ctx.read_vreg(*src2) as u32;
                let (rd, pe) = with_hexagon_fp(ctx, |status| status.reciprocal(*kind, rs, rt));
                ctx.write_vreg(*dst, rd as u64);
                if let Some(p) = pred {
                    // The seed ops (sfrecipa/sfinvsqrta) write the FULL Hexagon
                    // predicate byte Pe; the harness compares the whole byte.
                    ctx.write_vreg(*p, pe as u64);
                }
            }

            OpKind::HexFpDf {
                dst,
                src1,
                src2,
                src3,
                op,
            } => {
                let a = ctx.read_vreg(*src1);
                let b = ctx.read_vreg(*src2);
                let acc = match op {
                    rax_smir::ir::ops::HexDfOp::DfMpyHh => ctx.read_vreg(*src3),
                    rax_smir::ir::ops::HexDfOp::DfMpyFix => 0,
                };
                let r = with_hexagon_fp(ctx, |status| status.double_product(*op, a, b, acc));
                ctx.write_vreg(*dst, r);
            }

            OpKind::HexFpScFma {
                dst,
                src1,
                src2,
                src3,
                scale,
            } => {
                let rs = ctx.read_vreg(*src1) as u32;
                let rt = ctx.read_vreg(*src2) as u32;
                let rx = ctx.read_vreg(*src3) as u32;
                let pu = ctx.read_vreg(*scale) as u8;
                let r = with_hexagon_fp(ctx, |status| status.scaled_fma(rs, rt, rx, pu));
                ctx.write_vreg(*dst, r as u64);
            }

            OpKind::HexCabacDecBin {
                dst,
                pred,
                src1,
                src2,
            } => {
                let rss = ctx.read_vreg(*src1);
                let rtt = ctx.read_vreg(*src2);
                let (rdd, p0) = hex_cabac_decbin(rss, rtt);
                ctx.write_vreg(*dst, rdd);
                ctx.write_vreg(*pred, p0 as u64);
            }

            OpKind::HexTlbMatch { dst, src1, src2 } => {
                let rss = ctx.read_vreg(*src1);
                let rt = ctx.read_vreg(*src2) as u32;
                let p = hex_tlbmatch(rss, rt);
                ctx.write_vreg(*dst, p as u64);
            }

            OpKind::RvFp {
                dst,
                fcsr_dst,
                src1,
                src2,
                src3,
                fcsr_src,
                op: fp_op,
                rm_field,
                xlen,
            } => {
                let a = ctx.read_vreg(*src1);
                let b = ctx.read_vreg(*src2);
                let c = ctx.read_vreg(*src3);
                let fcsr = ctx.read_vreg(*fcsr_src) as u32;
                let malformed = !matches!(*xlen, 32 | 64)
                    || *rm_field > 7
                    || (*xlen == 32 && rax_model_riscv::float::fp_requires_rv64(*fp_op));
                // Bit-exact against the qemu-verified RISC-V interpreter.
                let evaluated = if malformed {
                    None
                } else {
                    rax_model_riscv::float::eval_scalar_fp(*fp_op, *rm_field, fcsr, a, b, c)
                };
                match evaluated {
                    Some((res, new_fcsr)) => {
                        let res =
                            if *xlen == 32 && rax_model_riscv::float::fp_writes_int_dst(*fp_op) {
                                res & 0xffff_ffff
                            } else {
                                res
                            };
                        ctx.write_vreg(*dst, res);
                        ctx.write_vreg(*fcsr_dst, new_fcsr as u64);
                    }
                    None => {
                        // Illegal rounding-mode fields trap with no architectural
                        // state change.
                        ctx.request_exit(ExitReason::Undefined {
                            addr: op.guest_pc,
                            opcode: 0,
                        });
                    }
                }
            }

            OpKind::RvIntCrypto {
                dst,
                src1,
                src2,
                op,
                imm,
                xlen,
            } => {
                let a = ctx.read_vreg(*src1);
                let b = ctx.read_vreg(*src2);
                if let Some(res) =
                    rax_model_riscv::crypto::eval_int_crypto(*op, a, b, *imm, *xlen as u32)
                {
                    ctx.write_vreg(*dst, res);
                }
            }

            #[cfg(feature = "guest-riscv")]
            OpKind::RvVector {
                insn, xlen, state, ..
            } => {
                exec_rv_vector(ctx, memory, *insn, *xlen, op.guest_pc, state);
            }

            #[cfg(not(feature = "guest-riscv"))]
            OpKind::RvVector { .. } => ctx.request_exit(ExitReason::Unsupported {
                addr: op.guest_pc,
                operation: "RISC-V vector instruction without the guest-riscv feature",
            }),

            _ => return self.execute_fp_conversion(ctx, memory, op),
        }

        Ok(())
    }
}
