//! Integer and floating-point conversion, rounding and dot products.

use super::*;

impl SmirInterpreter {
    pub(super) fn execute_fp_conversion(
        &self,
        ctx: &mut SmirContext,
        memory: &mut dyn SmirMemory,
        op: &SmirOp,
    ) -> Result<(), MemoryError> {
        match &op.kind {
            OpKind::IntToFp {
                dst,
                src,
                int_width,
                fp_precision,
                signed,
            } => {
                let val = ctx.read_vreg(*src) & int_width.mask();
                let f = if *signed {
                    self.sign_extend(val, *int_width) as i64 as f64
                } else {
                    val as f64
                };
                self.write_fp(ctx, *dst, f, *fp_precision);
            }

            OpKind::FpToInt {
                dst,
                src,
                fp_precision,
                int_width,
                signed,
                round,
            } => {
                let f = self.read_fp(ctx, *src, *fp_precision);
                let rounded = self.round_fp_value(ctx, f, *round);
                let val = if *signed {
                    (rounded as i64) as u64
                } else {
                    rounded as u64
                };
                ctx.write_vreg(*dst, val & int_width.mask());
            }

            OpKind::X86FpToInt {
                dst,
                src,
                elem,
                int_width,
                signed,
                truncate,
                round,
                suppress_exceptions,
            } => {
                self.execute_x86_fp_to_int(
                    ctx,
                    *dst,
                    *src,
                    *elem,
                    *int_width,
                    *signed,
                    false,
                    *truncate,
                    *round,
                    *suppress_exceptions,
                );
            }

            OpKind::X86ScalarFpToIntSat {
                dst,
                src,
                elem,
                int_width,
                signed,
                suppress_exceptions,
            } => {
                self.execute_x86_fp_to_int(
                    ctx,
                    *dst,
                    *src,
                    *elem,
                    *int_width,
                    *signed,
                    true,
                    true,
                    FpRoundMode::RoundTowardZero,
                    *suppress_exceptions,
                );
            }

            OpKind::X86IntToFp {
                dst,
                merge,
                src,
                elem,
                int_width,
                signed,
                round,
                suppress_exceptions,
                zero_upper,
            } => {
                self.execute_x86_int_to_fp(
                    ctx,
                    *dst,
                    *merge,
                    *src,
                    *elem,
                    *int_width,
                    *signed,
                    *round,
                    *suppress_exceptions,
                    *zero_upper,
                );
            }

            OpKind::X86FpConvert {
                dst,
                merge,
                src,
                mask,
                from,
                to,
                mask_zeroing,
                round,
                suppress_exceptions,
                zero_upper,
            } => {
                self.execute_x86_fp_convert(
                    ctx,
                    *dst,
                    *merge,
                    *src,
                    *mask,
                    *from,
                    *to,
                    *mask_zeroing,
                    *round,
                    *suppress_exceptions,
                    *zero_upper,
                );
            }

            OpKind::X86PackedFpConvert {
                dst,
                src,
                mask,
                from,
                to,
                lanes,
                dst_width,
                mask_zeroing,
                zero_upper,
                round,
                suppress_exceptions,
                report_fp16_denormal,
            } => {
                let source = Self::read_vec(ctx, *src);
                let old = Self::read_vec(ctx, *dst);
                let mut result = old;
                if *zero_upper {
                    result[(dst_width.bytes() / 8) as usize..].fill(0);
                }
                result[..(dst_width.bytes() / 8) as usize].fill(0);
                let mask_bits = mask.map(|reg| ctx.read_vreg(reg));
                let mxcsr = Self::x86_masked_mxcsr(ctx, *suppress_exceptions);
                let mode = if *round == FpRoundMode::Dynamic {
                    self.dynamic_fp_round_mode(ctx)
                } else {
                    *round
                };
                let (from_format, to_format) = match (*from, *to) {
                    (VecElementType::F16, VecElementType::F32) => (X86_SIMD_F16, X86_SIMD_F32),
                    (VecElementType::F16, VecElementType::F64) => (X86_SIMD_F16, X86_SIMD_F64),
                    (VecElementType::F32, VecElementType::F16) => (X86_SIMD_F32, X86_SIMD_F16),
                    (VecElementType::F32, VecElementType::F64) => (X86_SIMD_F32, X86_SIMD_F64),
                    (VecElementType::F64, VecElementType::F16) => (X86_SIMD_F64, X86_SIMD_F16),
                    (VecElementType::F64, VecElementType::F32) => (X86_SIMD_F64, X86_SIMD_F32),
                    _ => {
                        ctx.request_exit(ExitReason::Undefined {
                            addr: ctx.pc,
                            opcode: 0,
                        });
                        return Ok(());
                    }
                };
                let mut status = 0;
                for lane in 0..*lanes {
                    if mask_bits.is_some_and(|bits| bits & (1u64 << lane) == 0) {
                        if !*mask_zeroing {
                            let preserved = Self::get_lane(&old, lane, to.bytes() * 8);
                            Self::set_lane(&mut result, lane, to.bytes() * 8, preserved);
                        }
                        continue;
                    }
                    let source_bits = Self::get_lane(&source, lane, from.bytes() * 8);
                    let converted = Self::x86_simd_fp_convert_precision(
                        source_bits,
                        from_format,
                        to_format,
                        mode,
                        if *to == VecElementType::F16 {
                            // VCVTPD2PH/VCVTPS2PHX produce FP16 denormals
                            // regardless of MXCSR.FTZ.
                            mxcsr & !(1 << 15)
                        } else {
                            mxcsr
                        },
                        *report_fp16_denormal,
                    );
                    status |= converted.status;
                    Self::set_lane(&mut result, lane, to.bytes() * 8, converted.bits);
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

            OpKind::X86PackedIntToFp {
                dst,
                src,
                mask,
                int_elem,
                fp_elem,
                signed,
                lanes,
                dst_width,
                mask_zeroing,
                zero_upper,
                round,
                suppress_exceptions,
                ..
            } => {
                let format = match fp_elem {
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
                if !matches!(int_elem, VecElementType::I32 | VecElementType::I64) {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }
                let source = Self::read_vec(ctx, *src);
                let old = Self::read_vec(ctx, *dst);
                let mut result = old;
                if *zero_upper {
                    result[(dst_width.bytes() / 8) as usize..].fill(0);
                }
                result[..(dst_width.bytes() / 8) as usize].fill(0);
                let mask_bits = mask.map(|reg| ctx.read_vreg(reg));
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let mode = if *round == FpRoundMode::Dynamic {
                    self.dynamic_fp_round_mode(ctx)
                } else {
                    *round
                };
                if mode == FpRoundMode::RoundNearestTiesAway {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }
                let int_bits = int_elem.bytes() * 8;
                let int_mask = if int_bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << int_bits) - 1
                };
                let fp_bits = fp_elem.bytes() * 8;
                let mut status = 0;
                for lane in 0..*lanes {
                    if mask_bits.is_some_and(|bits| bits & (1u64 << lane) == 0) {
                        if !*mask_zeroing {
                            let preserved = Self::get_lane(&old, lane, fp_bits);
                            Self::set_lane(&mut result, lane, fp_bits, preserved);
                        }
                        continue;
                    }
                    let raw = Self::get_lane(&source, lane, int_bits) & int_mask;
                    let value = if *signed {
                        let shift = 128 - int_bits;
                        (i128::from(raw) << shift) >> shift
                    } else {
                        i128::from(raw)
                    };
                    let negative = value < 0;
                    let magnitude = if negative {
                        (-value) as u128
                    } else {
                        value as u128
                    };
                    let converted = Self::x86_simd_fp_round_exact(
                        negative, magnitude, 0, false, format, mode, mxcsr,
                    );
                    status |= converted.status;
                    Self::set_lane(&mut result, lane, fp_bits, converted.bits);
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

            OpKind::X86PackedFpToInt {
                dst,
                src,
                mask,
                fp_elem,
                int_elem,
                signed,
                truncate,
                lanes,
                dst_width,
                mask_zeroing,
                zero_upper,
                round,
                suppress_exceptions,
                ..
            } => {
                let format = match fp_elem {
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
                if !matches!(int_elem, VecElementType::I32 | VecElementType::I64) {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }
                let source = Self::read_vec(ctx, *src);
                let old = Self::read_vec(ctx, *dst);
                let mut result = old;
                if *zero_upper {
                    result[(dst_width.bytes() / 8) as usize..].fill(0);
                }
                result[..(dst_width.bytes() / 8) as usize].fill(0);
                let mask_bits = mask.map(|reg| ctx.read_vreg(reg));
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let mode = if *round == FpRoundMode::Dynamic {
                    self.dynamic_fp_round_mode(ctx)
                } else {
                    *round
                };
                if mode == FpRoundMode::RoundNearestTiesAway
                    || (*truncate && mode != FpRoundMode::RoundTowardZero)
                {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }
                let fp_bits = fp_elem.bytes() * 8;
                let int_bits = int_elem.bytes() * 8;
                let mut status = 0;
                for lane in 0..*lanes {
                    if mask_bits.is_some_and(|bits| bits & (1u64 << lane) == 0) {
                        if !*mask_zeroing {
                            let preserved = Self::get_lane(&old, lane, int_bits);
                            Self::set_lane(&mut result, lane, int_bits, preserved);
                        }
                        continue;
                    }
                    let mut source_bits = Self::get_lane(&source, lane, fp_bits);
                    // Intel specifies only Invalid and Precision for these
                    // conversions. DAZ still substitutes a signed zero, but a
                    // preserved denormal does not independently raise DE.
                    if mxcsr & (1 << 6) != 0 && Self::x86_simd_fp_is_denormal(source_bits, format) {
                        let (sign, _, _, _) = Self::x86_simd_fp_masks(format);
                        source_bits &= sign;
                    }
                    let converted =
                        Self::x86_simd_fp_to_int(source_bits, format, int_bits, *signed, mode);
                    status |= converted.status;
                    Self::set_lane(&mut result, lane, int_bits, converted.bits);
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

            OpKind::X86PackedIntToFp16 {
                dst,
                src,
                mask,
                int_elem,
                signed,
                lanes,
                dst_width,
                mask_zeroing,
                zero_upper,
                round,
                suppress_exceptions,
                ..
            } => {
                let source = Self::read_vec(ctx, *src);
                let old = Self::read_vec(ctx, *dst);
                let mut result = old;
                if *zero_upper {
                    result[(dst_width.bytes() / 8) as usize..].fill(0);
                }
                result[..(dst_width.bytes() / 8) as usize].fill(0);
                let mask_bits = mask.map(|reg| ctx.read_vreg(reg));
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let mode = if *round == FpRoundMode::Dynamic {
                    self.dynamic_fp_round_mode(ctx)
                } else {
                    *round
                };
                if mode == FpRoundMode::RoundNearestTiesAway {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }
                let elem_bits = int_elem.bytes() * 8;
                let elem_mask = if elem_bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << elem_bits) - 1
                };
                let mut status = 0;
                for lane in 0..*lanes {
                    if mask_bits.is_some_and(|bits| bits & (1u64 << lane) == 0) {
                        if !*mask_zeroing {
                            Self::set_lane(&mut result, lane, 16, Self::get_lane(&old, lane, 16));
                        }
                        continue;
                    }
                    let raw = Self::get_lane(&source, lane, elem_bits) & elem_mask;
                    let value = if *signed {
                        let shift = 128 - elem_bits;
                        (i128::from(raw) << shift) >> shift
                    } else {
                        i128::from(raw)
                    };
                    let negative = value < 0;
                    let magnitude = if negative {
                        (-value) as u128
                    } else {
                        value as u128
                    };
                    let converted = Self::x86_simd_fp_round_exact(
                        negative,
                        magnitude,
                        0,
                        false,
                        X86_SIMD_F16,
                        mode,
                        mxcsr,
                    );
                    status |= converted.status;
                    Self::set_lane(&mut result, lane, 16, converted.bits);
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

            OpKind::X86PackedFp16ToInt {
                dst,
                src,
                mask,
                int_elem,
                signed,
                truncate,
                lanes,
                dst_width,
                mask_zeroing,
                zero_upper,
                round,
                suppress_exceptions,
                ..
            } => {
                let source = Self::read_vec(ctx, *src);
                let old = Self::read_vec(ctx, *dst);
                let mut result = old;
                if *zero_upper {
                    result[(dst_width.bytes() / 8) as usize..].fill(0);
                }
                result[..(dst_width.bytes() / 8) as usize].fill(0);
                let mask_bits = mask.map(|reg| ctx.read_vreg(reg));
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let mode = if *round == FpRoundMode::Dynamic {
                    self.dynamic_fp_round_mode(ctx)
                } else {
                    *round
                };
                if mode == FpRoundMode::RoundNearestTiesAway
                    || (*truncate && mode != FpRoundMode::RoundTowardZero)
                {
                    ctx.request_exit(ExitReason::Undefined {
                        addr: ctx.pc,
                        opcode: 0,
                    });
                    return Ok(());
                }
                let elem_bits = int_elem.bytes() * 8;
                let mut status = 0;
                for lane in 0..*lanes {
                    if mask_bits.is_some_and(|bits| bits & (1u64 << lane) == 0) {
                        if !*mask_zeroing {
                            let preserved = Self::get_lane(&old, lane, elem_bits);
                            Self::set_lane(&mut result, lane, elem_bits, preserved);
                        }
                        continue;
                    }
                    let source_bits = Self::get_lane(&source, lane, 16);
                    let converted = Self::x86_simd_fp_to_int(
                        source_bits,
                        X86_SIMD_F16,
                        elem_bits,
                        *signed,
                        mode,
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

            OpKind::X86PackedFpConvertStore {
                addr,
                src,
                mask,
                lanes,
                round,
            } => {
                let effective_addr = self.compute_address(ctx, addr);
                let source = Self::read_vec(ctx, *src);
                let mask_bits = mask.map(|reg| ctx.read_vreg(reg));

                // E11 fault suppression is per destination element. Probe all
                // active lanes before conversion so a late address fault cannot
                // leave either partial stores or premature MXCSR status updates.
                for lane in 0..*lanes {
                    if mask_bits.is_some_and(|bits| bits & (1u64 << lane) == 0) {
                        continue;
                    }
                    memory.probe(effective_addr.wrapping_add(u64::from(lane) * 2), 2, true)?;
                }

                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let mode = if *round == FpRoundMode::Dynamic {
                    self.dynamic_fp_round_mode(ctx)
                } else {
                    *round
                };
                let mut converted_lanes = [0u16; 16];
                let mut status = 0;
                for lane in 0..*lanes {
                    if mask_bits.is_some_and(|bits| bits & (1u64 << lane) == 0) {
                        continue;
                    }
                    let source_bits = Self::get_lane(&source, lane, 32);
                    let converted = Self::x86_simd_fp_convert_precision(
                        source_bits,
                        X86_SIMD_F32,
                        X86_SIMD_F16,
                        mode,
                        // VCVTPS2PH produces FP16 denormals even when FTZ is set.
                        mxcsr & !(1 << 15),
                        false,
                    );
                    status |= converted.status;
                    converted_lanes[usize::from(lane)] = converted.bits as u16;
                }
                if Self::x86_simd_fp_unmasked(status, mxcsr) {
                    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                        x86.mxcsr |= status;
                    }
                    ctx.request_exit(ExitReason::SimdFloatingPoint { addr: ctx.pc });
                    return Ok(());
                }

                for lane in 0..*lanes {
                    if mask_bits.is_some_and(|bits| bits & (1u64 << lane) == 0) {
                        continue;
                    }
                    memory.write(
                        effective_addr.wrapping_add(u64::from(lane) * 2),
                        &converted_lanes[usize::from(lane)].to_le_bytes(),
                    )?;
                }
                if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                    x86.mxcsr |= status;
                }
            }

            OpKind::FRound {
                dst,
                src,
                precision,
                mode,
            } => {
                let a = self.read_fp(ctx, *src, *precision);
                self.write_fp(ctx, *dst, self.round_fp_value(ctx, a, *mode), *precision);
            }

            OpKind::X86Round {
                dst,
                merge,
                src,
                elem,
                width,
                lanes,
                scalar_source,
                zero_upper,
                mode,
                suppress_precision,
            } => {
                let source = if *scalar_source && matches!(src, VReg::Virtual(_)) {
                    let mut value = [0u64; 16];
                    value[0] = ctx.read_vreg(*src);
                    value
                } else {
                    Self::read_vec(ctx, *src)
                };
                let old = Self::read_vec(ctx, *dst);
                let mut result = if u32::from(*lanes) * elem.bytes() < width.bytes() {
                    Self::read_vec(ctx, *merge)
                } else {
                    old
                };
                if *zero_upper {
                    result[(width.bytes() / 8) as usize..].fill(0);
                }
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let daz = mxcsr & (1 << 6) != 0;
                let mut status = 0u32;
                for lane in 0..*lanes {
                    let raw = Self::get_lane(&source, lane, elem.bytes() * 8);
                    let rounded = match elem {
                        VecElementType::F32 => {
                            let mut bits = raw as u32;
                            let exponent = bits & 0x7F80_0000;
                            let fraction = bits & 0x007F_FFFF;
                            if exponent == 0 && fraction != 0 && daz {
                                bits &= 0x8000_0000;
                            }
                            let exponent = bits & 0x7F80_0000;
                            let fraction = bits & 0x007F_FFFF;
                            if exponent == 0x7F80_0000 && fraction != 0 {
                                if fraction & 0x0040_0000 == 0 {
                                    status |= 1;
                                    bits |= 0x0040_0000;
                                }
                                u64::from(bits)
                            } else {
                                let value = f32::from_bits(bits);
                                let rounded =
                                    self.round_fp_value(ctx, f64::from(value), *mode) as f32;
                                let rounded_bits = rounded.to_bits();
                                if rounded_bits != bits && !*suppress_precision {
                                    status |= 1 << 5;
                                }
                                u64::from(rounded_bits)
                            }
                        }
                        VecElementType::F64 => {
                            let mut bits = raw;
                            let exponent = bits & 0x7FF0_0000_0000_0000;
                            let fraction = bits & 0x000F_FFFF_FFFF_FFFF;
                            if exponent == 0 && fraction != 0 && daz {
                                bits &= 0x8000_0000_0000_0000;
                            }
                            let exponent = bits & 0x7FF0_0000_0000_0000;
                            let fraction = bits & 0x000F_FFFF_FFFF_FFFF;
                            if exponent == 0x7FF0_0000_0000_0000 && fraction != 0 {
                                if fraction & 0x0008_0000_0000_0000 == 0 {
                                    status |= 1;
                                    bits |= 0x0008_0000_0000_0000;
                                }
                                bits
                            } else {
                                let value = f64::from_bits(bits);
                                let rounded = self.round_fp_value(ctx, value, *mode);
                                let rounded_bits = rounded.to_bits();
                                if rounded_bits != bits && !*suppress_precision {
                                    status |= 1 << 5;
                                }
                                rounded_bits
                            }
                        }
                        _ => {
                            ctx.request_exit(ExitReason::Undefined {
                                addr: ctx.pc,
                                opcode: 0,
                            });
                            return Ok(());
                        }
                    };
                    Self::set_lane(&mut result, lane, elem.bytes() * 8, rounded);
                }
                if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                    x86.mxcsr |= status;
                }
                let invalid_unmasked = status & 1 != 0 && mxcsr & (1 << 7) == 0;
                let precision_unmasked = status & (1 << 5) != 0 && mxcsr & (1 << 12) == 0;
                if invalid_unmasked || precision_unmasked {
                    ctx.request_exit(ExitReason::SimdFloatingPoint { addr: ctx.pc });
                } else {
                    Self::write_vec(ctx, *dst, result);
                }
            }

            OpKind::X86DotProduct {
                dst,
                src1,
                src2,
                elem,
                width,
                imm,
            } => {
                let first = Self::read_vec(ctx, *src1);
                let second = Self::read_vec(ctx, *src2);
                let mxcsr = match &ctx.arch_regs {
                    ArchRegState::X86_64(x86) => x86.mxcsr,
                    _ => 0x1F80,
                };
                let mode = match (mxcsr >> 13) & 3 {
                    0 => FpRoundMode::RoundNearest,
                    1 => FpRoundMode::RoundDown,
                    2 => FpRoundMode::RoundUp,
                    _ => FpRoundMode::RoundTowardZero,
                };
                let (format, lanes_per_group, groups) = match (*elem, *width) {
                    (VecElementType::F32, VecWidth::V128) => (X86_SIMD_F32, 4u8, 1u8),
                    (VecElementType::F32, VecWidth::V256) => (X86_SIMD_F32, 4, 2),
                    (VecElementType::F64, VecWidth::V128) => (X86_SIMD_F64, 2, 1),
                    _ => {
                        ctx.request_exit(ExitReason::Undefined {
                            addr: ctx.pc,
                            opcode: 0,
                        });
                        return Ok(());
                    }
                };
                let commit_stage = |ctx: &mut SmirContext, stage_status: u32| -> bool {
                    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                        x86.mxcsr |= stage_status;
                    }
                    if Self::x86_simd_fp_unmasked(stage_status, mxcsr) {
                        ctx.request_exit(ExitReason::SimdFloatingPoint { addr: ctx.pc });
                        true
                    } else {
                        false
                    }
                };

                let mut products = vec![[0u64; 4]; groups as usize];
                let mut stage_status = 0u32;
                for group in 0..groups {
                    for lane in 0..lanes_per_group {
                        if imm & (1 << (lane + 4)) == 0 {
                            continue;
                        }
                        let vector_lane = group * lanes_per_group + lane;
                        let a = Self::get_lane(&first, vector_lane, elem.bytes() * 8);
                        let b = Self::get_lane(&second, vector_lane, elem.bytes() * 8);
                        let product = Self::x86_simd_fp_mul(a, b, format, mode, mxcsr);
                        products[group as usize][lane as usize] = product.bits;
                        stage_status |= product.status;
                    }
                }
                if commit_stage(ctx, stage_status) {
                    return Ok(());
                }

                // The last sum, for the lower and the upper lanes of a group. The
                // order of its operands only decides which of two NaNs remains.
                // Intel SDM Vol. 2A, DPPS, leaves that to the implementation.
                // Intel processors return the NaN of the lower pair in lanes 0
                // and 1 and that of the upper pair in lanes 2 and 3. DPPD, for
                // which there is no measurement, follows the same rule.
                let add_last = |lower: u64, upper: u64| {
                    let sum = Self::x86_simd_fp_add(lower, upper, format, mode, mxcsr);
                    let swapped = Self::x86_simd_fp_add(upper, lower, format, mode, mxcsr);
                    ([sum.bits, swapped.bits], sum.status)
                };
                let mut totals = vec![[0u64; 2]; groups as usize];
                if *elem == VecElementType::F64 {
                    stage_status = 0;
                    for group in 0..groups {
                        let [lower, upper, ..] = products[group as usize];
                        let (sums, status) = add_last(lower, upper);
                        totals[group as usize] = sums;
                        stage_status |= status;
                    }
                    if commit_stage(ctx, stage_status) {
                        return Ok(());
                    }
                } else {
                    let mut low = vec![0u64; groups as usize];
                    let mut high = vec![0u64; groups as usize];
                    stage_status = 0;
                    for group in 0..groups {
                        let sum = Self::x86_simd_fp_add(
                            products[group as usize][0],
                            products[group as usize][1],
                            format,
                            mode,
                            mxcsr,
                        );
                        low[group as usize] = sum.bits;
                        stage_status |= sum.status;
                    }
                    if commit_stage(ctx, stage_status) {
                        return Ok(());
                    }
                    stage_status = 0;
                    for group in 0..groups {
                        let sum = Self::x86_simd_fp_add(
                            products[group as usize][2],
                            products[group as usize][3],
                            format,
                            mode,
                            mxcsr,
                        );
                        high[group as usize] = sum.bits;
                        stage_status |= sum.status;
                    }
                    if commit_stage(ctx, stage_status) {
                        return Ok(());
                    }
                    stage_status = 0;
                    for group in 0..groups {
                        let (sums, status) = add_last(low[group as usize], high[group as usize]);
                        totals[group as usize] = sums;
                        stage_status |= status;
                    }
                    if commit_stage(ctx, stage_status) {
                        return Ok(());
                    }
                }

                let mut result = [0u64; 16];
                for group in 0..groups {
                    for lane in 0..lanes_per_group {
                        if imm & (1 << lane) != 0 {
                            let is_upper = lane >= lanes_per_group / 2;
                            Self::set_lane(
                                &mut result,
                                group * lanes_per_group + lane,
                                elem.bytes() * 8,
                                totals[group as usize][usize::from(is_upper)],
                            );
                        }
                    }
                }
                Self::write_vec(ctx, *dst, result);
            }

            _ => return self.execute_op_simd(ctx, memory, op),
        }

        Ok(())
    }
}
