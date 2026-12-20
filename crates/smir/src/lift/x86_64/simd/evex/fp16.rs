//! EVEX half-precision conversion, scalar arithmetic and square root.

use crate::lift::x86_64::*;

impl X86_64Lifter {
    pub(crate) fn lift_evex_fp16_to_int(
        &self,
        prefix: VecPrefix,
        opcode: u8,
        bytes: &[u8],
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if prefix.encoding != VecEncodingKind::Evex
            || prefix.map != X86VecMap::Map5
            || prefix.pp != X86SsePrefix::Rep
            || prefix.vvvv != 0
            || prefix.v_high
            || prefix.reg_high
            || prefix.aaa != 0
            || prefix.zeroing
            || !matches!(opcode, 0x2C | 0x2D | 0x78 | 0x79)
        {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }

        let cursor = prefix.bytes + 1;
        let modrm_prefix = prefix.modrm_prefix(cursor);
        let modrm = decode_modrm(&bytes[cursor..], &modrm_prefix, pc)?;
        if prefix.b && modrm.is_memory {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }

        let next_pc = pc + cursor as u64 + modrm.bytes_consumed as u64;
        let mut ops = Vec::new();
        let src = if modrm.is_memory {
            let (addr, pre_ops) = self.vec_scalar_addr_to_smir(
                prefix,
                modrm.addr.as_ref().unwrap(),
                next_pc,
                VecElementType::F16,
                ctx,
            );
            ops.extend(pre_ops);
            let scalar = ctx.alloc_vreg();
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::Load {
                    dst: scalar,
                    addr,
                    width: MemWidth::B2,
                    sign: SignExtend::Zero,
                },
            ));
            scalar
        } else {
            self.xmm(modrm.rm + if prefix.rm_high { 16 } else { 0 })
        };
        let signed = matches!(opcode, 0x2C | 0x2D);
        let truncate = matches!(opcode, 0x2C | 0x78);
        let round = if truncate {
            FpRoundMode::RoundTowardZero
        } else if prefix.b {
            match prefix.l_bits {
                0 => FpRoundMode::RoundNearest,
                1 => FpRoundMode::RoundDown,
                2 => FpRoundMode::RoundUp,
                _ => FpRoundMode::RoundTowardZero,
            }
        } else {
            FpRoundMode::Dynamic
        };
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::X86FpToInt {
                dst: self.gpr(modrm.reg),
                src,
                elem: VecElementType::F16,
                int_width: if prefix.w { OpWidth::W64 } else { OpWidth::W32 },
                signed,
                truncate,
                round,
                suppress_exceptions: prefix.b,
            },
        ));
        Ok(LiftResult::fallthrough(ops, cursor + modrm.bytes_consumed))
    }

    pub(crate) fn lift_evex_int_to_fp16(
        &self,
        prefix: VecPrefix,
        opcode: u8,
        bytes: &[u8],
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if prefix.encoding != VecEncodingKind::Evex
            || prefix.map != X86VecMap::Map5
            || prefix.pp != X86SsePrefix::Rep
            || prefix.aaa != 0
            || prefix.zeroing
            || !matches!(opcode, 0x2A | 0x7B)
        {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }

        let cursor = prefix.bytes + 1;
        let modrm_prefix = prefix.modrm_prefix(cursor);
        let modrm = decode_modrm(&bytes[cursor..], &modrm_prefix, pc)?;
        if (prefix.b && modrm.is_memory) || (!modrm.is_memory && prefix.rm_high) {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }

        let signed = opcode == 0x2A;
        let int_width = if prefix.w { OpWidth::W64 } else { OpWidth::W32 };
        let mem_width = if prefix.w { MemWidth::B8 } else { MemWidth::B4 };
        let next_pc = pc + cursor as u64 + modrm.bytes_consumed as u64;
        let mut ops = Vec::new();
        let src = if modrm.is_memory {
            let (addr, pre_ops) = self.vec_disp8_addr_to_smir(
                prefix,
                modrm.addr.as_ref().unwrap(),
                next_pc,
                mem_width.bytes(),
                ctx,
            );
            ops.extend(pre_ops);
            let value = ctx.alloc_vreg();
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::Load {
                    dst: value,
                    addr,
                    width: mem_width,
                    sign: if signed {
                        SignExtend::Sign
                    } else {
                        SignExtend::Zero
                    },
                },
            ));
            value
        } else {
            self.gpr(modrm.rm)
        };
        let round = if prefix.b {
            match prefix.l_bits {
                0 => FpRoundMode::RoundNearest,
                1 => FpRoundMode::RoundDown,
                2 => FpRoundMode::RoundUp,
                _ => FpRoundMode::RoundTowardZero,
            }
        } else {
            FpRoundMode::Dynamic
        };
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::X86IntToFp {
                dst: self.xmm(modrm.reg + if prefix.reg_high { 16 } else { 0 }),
                merge: self.xmm(prefix.vvvv + if prefix.v_high { 16 } else { 0 }),
                src,
                elem: VecElementType::F16,
                int_width,
                signed,
                round,
                suppress_exceptions: prefix.b,
                zero_upper: true,
            },
        ));
        Ok(LiftResult::fallthrough(ops, cursor + modrm.bytes_consumed))
    }

    pub(crate) fn lift_evex_fp16_scalar_move(
        &self,
        prefix: VecPrefix,
        opcode: u8,
        bytes: &[u8],
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if prefix.encoding != VecEncodingKind::Evex
            || prefix.map != X86VecMap::Map5
            || prefix.pp != X86SsePrefix::Rep
            || prefix.w
            || prefix.b
            || !matches!(opcode, 0x10 | 0x11)
            || (prefix.zeroing && prefix.aaa == 0)
        {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }

        let cursor = prefix.bytes + 1;
        let modrm_prefix = prefix.modrm_prefix(cursor);
        let modrm = decode_modrm(&bytes[cursor..], &modrm_prefix, pc)?;
        let next_pc = pc + cursor as u64 + modrm.bytes_consumed as u64;
        let reg_index = modrm.reg + if prefix.reg_high { 16 } else { 0 };
        let rm_index = modrm.rm + if prefix.rm_high { 16 } else { 0 };
        let merge_index = prefix.vvvv + if prefix.v_high { 16 } else { 0 };
        let mut ops = Vec::new();
        let mask_cond = self.append_evex_mask_condition(prefix, pc, ctx, &mut ops);

        if modrm.is_memory {
            if prefix.vvvv != 0 || prefix.v_high || (opcode == 0x11 && prefix.zeroing) {
                return Err(LiftError::InvalidEncoding {
                    addr: pc,
                    bytes: bytes.to_vec(),
                });
            }
            let (addr, pre_ops) = self.vec_scalar_addr_to_smir(
                prefix,
                modrm.addr.as_ref().unwrap(),
                next_pc,
                VecElementType::F16,
                ctx,
            );
            ops.extend(pre_ops);
            if opcode == 0x10 {
                let scalar = ctx.alloc_vreg();
                if let Some(cond) = mask_cond {
                    ops.push(SmirOp::new(
                        OpId(ops.len() as u16),
                        pc,
                        OpKind::Mov {
                            dst: scalar,
                            src: SrcOperand::Imm(0),
                            width: OpWidth::W16,
                        },
                    ));
                    ops.push(SmirOp::new(
                        OpId(ops.len() as u16),
                        pc,
                        OpKind::PredLoad {
                            dst: scalar,
                            cond,
                            addr,
                            width: MemWidth::B2,
                            signed: SignExtend::Zero,
                        },
                    ));
                } else {
                    ops.push(SmirOp::new(
                        OpId(ops.len() as u16),
                        pc,
                        OpKind::Load {
                            dst: scalar,
                            addr,
                            width: MemWidth::B2,
                            sign: SignExtend::Zero,
                        },
                    ));
                }
                let dst = self.xmm(reg_index);
                let scalar = self.append_evex_scalar_select(
                    prefix,
                    mask_cond,
                    dst,
                    scalar,
                    VecElementType::F16,
                    pc,
                    ctx,
                    &mut ops,
                );
                ops.push(SmirOp::new(
                    OpId(ops.len() as u16),
                    pc,
                    OpKind::VBroadcast {
                        dst,
                        scalar,
                        elem: VecElementType::F16,
                        lanes: 1,
                    },
                ));
            } else {
                let scalar = ctx.alloc_vreg();
                ops.push(SmirOp::new(
                    OpId(ops.len() as u16),
                    pc,
                    OpKind::VExtractLane {
                        dst: scalar,
                        vec: self.xmm(reg_index),
                        lane: 0,
                        elem: VecElementType::F16,
                        sign: SignExtend::Zero,
                    },
                ));
                if let Some(cond) = mask_cond {
                    ops.push(SmirOp::new(
                        OpId(ops.len() as u16),
                        pc,
                        OpKind::PredStore {
                            src: SrcOperand::Reg(scalar),
                            cond,
                            addr,
                            width: MemWidth::B2,
                        },
                    ));
                } else {
                    ops.push(SmirOp::new(
                        OpId(ops.len() as u16),
                        pc,
                        OpKind::Store {
                            src: scalar,
                            addr,
                            width: MemWidth::B2,
                        },
                    ));
                }
            }
        } else {
            let (dst, low_src) = if opcode == 0x10 {
                (self.xmm(reg_index), self.xmm(rm_index))
            } else {
                (self.xmm(rm_index), self.xmm(reg_index))
            };
            let scalar = ctx.alloc_vreg();
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::VExtractLane {
                    dst: scalar,
                    vec: low_src,
                    lane: 0,
                    elem: VecElementType::F16,
                    sign: SignExtend::Zero,
                },
            ));
            let scalar = self.append_evex_scalar_select(
                prefix,
                mask_cond,
                dst,
                scalar,
                VecElementType::F16,
                pc,
                ctx,
                &mut ops,
            );
            self.append_vex_scalar_result(
                dst,
                self.xmm(merge_index),
                scalar,
                VecElementType::F16,
                pc,
                ctx,
                &mut ops,
            );
        }

        Ok(LiftResult::fallthrough(ops, cursor + modrm.bytes_consumed))
    }

    pub(crate) fn lift_evex_fp16_scalar_arithmetic(
        &self,
        prefix: VecPrefix,
        opcode: u8,
        bytes: &[u8],
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if prefix.encoding != VecEncodingKind::Evex
            || prefix.map != X86VecMap::Map5
            || prefix.pp != X86SsePrefix::Rep
            || prefix.w
            || (prefix.zeroing && prefix.aaa == 0)
        {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }
        let op = match opcode {
            0x58 => Avx10FP16Op::Add,
            0x59 => Avx10FP16Op::Mul,
            0x5C => Avx10FP16Op::Sub,
            0x5D => Avx10FP16Op::Min,
            0x5E => Avx10FP16Op::Div,
            0x5F => Avx10FP16Op::Max,
            _ => unreachable!("MAP5 scalar FP16 arithmetic dispatch filtered opcode"),
        };
        let cursor = prefix.bytes + 1;
        let modrm_prefix = prefix.modrm_prefix(cursor);
        let modrm = decode_modrm(&bytes[cursor..], &modrm_prefix, pc)?;
        if prefix.b && modrm.is_memory {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }
        let round = if prefix.b {
            match prefix.l_bits {
                0 => FpRoundMode::RoundNearest,
                1 => FpRoundMode::RoundDown,
                2 => FpRoundMode::RoundUp,
                _ => FpRoundMode::RoundTowardZero,
            }
        } else {
            FpRoundMode::Dynamic
        };
        let next_pc = pc + cursor as u64 + modrm.bytes_consumed as u64;
        let dst = self.xmm(modrm.reg + if prefix.reg_high { 16 } else { 0 });
        let merge = self.xmm(prefix.vvvv + if prefix.v_high { 16 } else { 0 });
        let mut ops = Vec::new();
        let mask_cond = self.append_evex_mask_condition(prefix, pc, ctx, &mut ops);

        let first_raw = ctx.alloc_vreg();
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::VExtractLane {
                dst: first_raw,
                vec: merge,
                lane: 0,
                elem: VecElementType::F16,
                sign: SignExtend::Zero,
            },
        ));
        let first = if let Some(cond) = mask_cond {
            let zero = ctx.alloc_vreg();
            let selected = ctx.alloc_vreg();
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::Mov {
                    dst: zero,
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W16,
                },
            ));
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::Select {
                    dst: selected,
                    cond,
                    src_true: first_raw,
                    src_false: zero,
                    width: OpWidth::W16,
                },
            ));
            selected
        } else {
            first_raw
        };

        // Inactive DIV lanes use 0/1 rather than 0/0 so a future MXCSR-aware
        // interpreter cannot report an exception for a masked-off operation.
        let inactive_second = if op == Avx10FP16Op::Div { 0x3C00 } else { 0 };
        let second = if modrm.is_memory {
            let (addr, pre_ops) = self.vec_scalar_addr_to_smir(
                prefix,
                modrm.addr.as_ref().unwrap(),
                next_pc,
                VecElementType::F16,
                ctx,
            );
            ops.extend(pre_ops);
            let value = ctx.alloc_vreg();
            if let Some(cond) = mask_cond {
                ops.push(SmirOp::new(
                    OpId(ops.len() as u16),
                    pc,
                    OpKind::Mov {
                        dst: value,
                        src: SrcOperand::Imm(inactive_second),
                        width: OpWidth::W16,
                    },
                ));
                ops.push(SmirOp::new(
                    OpId(ops.len() as u16),
                    pc,
                    OpKind::PredLoad {
                        dst: value,
                        cond,
                        addr,
                        width: MemWidth::B2,
                        signed: SignExtend::Zero,
                    },
                ));
            } else {
                ops.push(SmirOp::new(
                    OpId(ops.len() as u16),
                    pc,
                    OpKind::Load {
                        dst: value,
                        addr,
                        width: MemWidth::B2,
                        sign: SignExtend::Zero,
                    },
                ));
            }
            value
        } else {
            let raw = ctx.alloc_vreg();
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::VExtractLane {
                    dst: raw,
                    vec: self.xmm(modrm.rm + if prefix.rm_high { 16 } else { 0 }),
                    lane: 0,
                    elem: VecElementType::F16,
                    sign: SignExtend::Zero,
                },
            ));
            if let Some(cond) = mask_cond {
                let inactive = ctx.alloc_vreg();
                let selected = ctx.alloc_vreg();
                ops.push(SmirOp::new(
                    OpId(ops.len() as u16),
                    pc,
                    OpKind::Mov {
                        dst: inactive,
                        src: SrcOperand::Imm(inactive_second),
                        width: OpWidth::W16,
                    },
                ));
                ops.push(SmirOp::new(
                    OpId(ops.len() as u16),
                    pc,
                    OpKind::Select {
                        dst: selected,
                        cond,
                        src_true: raw,
                        src_false: inactive,
                        width: OpWidth::W16,
                    },
                ));
                selected
            } else {
                raw
            }
        };

        let first_vec = ctx.alloc_vreg();
        let second_vec = ctx.alloc_vreg();
        for (dst, scalar) in [(first_vec, first), (second_vec, second)] {
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::VBroadcast {
                    dst,
                    scalar,
                    elem: VecElementType::F16,
                    lanes: 1,
                },
            ));
        }
        let raw = ctx.alloc_vreg();
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::VFP16Arith {
                dst: raw,
                src1: first_vec,
                src2: second_vec,
                mask: None,
                op,
                round,
                width: VecWidth::V128,
                lanes: 1,
                zeroing: false,
            },
        ));
        let low = ctx.alloc_vreg();
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::VExtractLane {
                dst: low,
                vec: raw,
                lane: 0,
                elem: VecElementType::F16,
                sign: SignExtend::Zero,
            },
        ));
        let low = self.append_evex_scalar_select(
            prefix,
            mask_cond,
            dst,
            low,
            VecElementType::F16,
            pc,
            ctx,
            &mut ops,
        );
        self.append_vex_scalar_result(dst, merge, low, VecElementType::F16, pc, ctx, &mut ops);
        Ok(LiftResult::fallthrough(ops, cursor + modrm.bytes_consumed))
    }

    pub(crate) fn lift_evex_fp16_sqrt(
        &self,
        prefix: VecPrefix,
        bytes: &[u8],
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        let scalar = prefix.pp == X86SsePrefix::Rep;
        if prefix.encoding != VecEncodingKind::Evex
            || prefix.map != X86VecMap::Map5
            || !matches!(prefix.pp, X86SsePrefix::None | X86SsePrefix::Rep)
            || prefix.w
            || (prefix.zeroing && prefix.aaa == 0)
        {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }

        let cursor = prefix.bytes + 1;
        let modrm_prefix = prefix.modrm_prefix(cursor);
        let modrm = decode_modrm(&bytes[cursor..], &modrm_prefix, pc)?;
        let embedded_rounding = prefix.b && !modrm.is_memory;
        if (scalar && prefix.b && modrm.is_memory)
            || (!scalar
                && (prefix.vvvv != 0
                    || prefix.v_high
                    || (!embedded_rounding && prefix.l_bits == 3)))
        {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }

        let width = if scalar {
            VecWidth::V128
        } else if embedded_rounding {
            VecWidth::V512
        } else {
            prefix.width
        };
        let round = if embedded_rounding {
            match prefix.l_bits {
                0 => FpRoundMode::RoundNearest,
                1 => FpRoundMode::RoundDown,
                2 => FpRoundMode::RoundUp,
                _ => FpRoundMode::RoundTowardZero,
            }
        } else {
            FpRoundMode::Dynamic
        };
        let next_pc = pc + cursor as u64 + modrm.bytes_consumed as u64;
        let mask = (prefix.aaa != 0).then_some(VReg::Arch(ArchReg::X86(X86Reg::K(prefix.aaa))));
        let mut ops = Vec::new();

        if scalar {
            let dst = self.xmm(modrm.reg + if prefix.reg_high { 16 } else { 0 });
            let merge = self.xmm(prefix.vvvv + if prefix.v_high { 16 } else { 0 });
            let mask_cond = self.append_evex_mask_condition(prefix, pc, ctx, &mut ops);
            let source_scalar = if modrm.is_memory {
                let (addr, pre_ops) = self.vec_scalar_addr_to_smir(
                    prefix,
                    modrm.addr.as_ref().unwrap(),
                    next_pc,
                    VecElementType::F16,
                    ctx,
                );
                ops.extend(pre_ops);
                let value = ctx.alloc_vreg();
                if let Some(cond) = mask_cond {
                    ops.push(SmirOp::new(
                        OpId(ops.len() as u16),
                        pc,
                        OpKind::Mov {
                            dst: value,
                            src: SrcOperand::Imm(0),
                            width: OpWidth::W16,
                        },
                    ));
                    ops.push(SmirOp::new(
                        OpId(ops.len() as u16),
                        pc,
                        OpKind::PredLoad {
                            dst: value,
                            cond,
                            addr,
                            width: MemWidth::B2,
                            signed: SignExtend::Zero,
                        },
                    ));
                } else {
                    ops.push(SmirOp::new(
                        OpId(ops.len() as u16),
                        pc,
                        OpKind::Load {
                            dst: value,
                            addr,
                            width: MemWidth::B2,
                            sign: SignExtend::Zero,
                        },
                    ));
                }
                value
            } else {
                let value = ctx.alloc_vreg();
                ops.push(SmirOp::new(
                    OpId(ops.len() as u16),
                    pc,
                    OpKind::VExtractLane {
                        dst: value,
                        vec: self.xmm(modrm.rm + if prefix.rm_high { 16 } else { 0 }),
                        lane: 0,
                        elem: VecElementType::F16,
                        sign: SignExtend::Zero,
                    },
                ));
                if let Some(cond) = mask_cond {
                    let zero = ctx.alloc_vreg();
                    let selected = ctx.alloc_vreg();
                    ops.push(SmirOp::new(
                        OpId(ops.len() as u16),
                        pc,
                        OpKind::Mov {
                            dst: zero,
                            src: SrcOperand::Imm(0),
                            width: OpWidth::W16,
                        },
                    ));
                    ops.push(SmirOp::new(
                        OpId(ops.len() as u16),
                        pc,
                        OpKind::Select {
                            dst: selected,
                            cond,
                            src_true: value,
                            src_false: zero,
                            width: OpWidth::W16,
                        },
                    ));
                    selected
                } else {
                    value
                }
            };
            let source = ctx.alloc_vreg();
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::VBroadcast {
                    dst: source,
                    scalar: source_scalar,
                    elem: VecElementType::F16,
                    lanes: 1,
                },
            ));
            let raw = ctx.alloc_vreg();
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::VFP16Arith {
                    dst: raw,
                    src1: source,
                    src2: source,
                    mask: None,
                    op: Avx10FP16Op::Sqrt,
                    round,
                    width,
                    lanes: 1,
                    zeroing: false,
                },
            ));
            let low = ctx.alloc_vreg();
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::VExtractLane {
                    dst: low,
                    vec: raw,
                    lane: 0,
                    elem: VecElementType::F16,
                    sign: SignExtend::Zero,
                },
            ));
            let low = self.append_evex_scalar_select(
                prefix,
                mask_cond,
                dst,
                low,
                VecElementType::F16,
                pc,
                ctx,
                &mut ops,
            );
            self.append_vex_scalar_result(dst, merge, low, VecElementType::F16, pc, ctx, &mut ops);
            return Ok(LiftResult::fallthrough(ops, cursor + modrm.bytes_consumed));
        }

        let dst = self.vec_reg(modrm.reg + if prefix.reg_high { 16 } else { 0 }, width);
        let broadcast = prefix.b && modrm.is_memory;
        let source = if modrm.is_memory {
            let (addr, pre_ops) = self.vec_disp8_addr_to_smir(
                prefix,
                modrm.addr.as_ref().unwrap(),
                next_pc,
                if broadcast { 2 } else { width.bytes() },
                ctx,
            );
            ops.extend(pre_ops);
            if let Some(mask) = mask {
                if broadcast {
                    self.append_masked_broadcast_memory_source(
                        addr,
                        VecElementType::F16,
                        width,
                        mask,
                        pc,
                        ctx,
                        &mut ops,
                    )
                } else {
                    self.append_evex_masked_vector_source(
                        addr,
                        VecElementType::F16,
                        width,
                        false,
                        mask,
                        pc,
                        ctx,
                        &mut ops,
                    )
                }
            } else if broadcast {
                self.append_broadcast_memory_source(
                    addr,
                    VecElementType::F16,
                    width,
                    pc,
                    ctx,
                    &mut ops,
                )
            } else {
                let source = ctx.alloc_vreg();
                ops.push(SmirOp::new(
                    OpId(ops.len() as u16),
                    pc,
                    OpKind::VLoad {
                        dst: source,
                        addr,
                        width,
                    },
                ));
                source
            }
        } else {
            self.vec_reg(modrm.rm + if prefix.rm_high { 16 } else { 0 }, width)
        };
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::VFP16Arith {
                dst,
                src1: source,
                src2: source,
                mask,
                op: Avx10FP16Op::Sqrt,
                round,
                width,
                lanes: width.lanes(VecElementType::F16) as u8,
                zeroing: prefix.zeroing,
            },
        ));
        Ok(LiftResult::fallthrough(ops, cursor + modrm.bytes_consumed))
    }

    pub(crate) fn lift_evex_packed_int_to_fp16(
        &self,
        prefix: VecPrefix,
        bytes: &[u8],
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        let opcode = bytes[prefix.bytes];
        let (int_elem, signed) = match (opcode, prefix.pp, prefix.w) {
            (0x5B, X86SsePrefix::None, false) => (VecElementType::I32, true),
            (0x5B, X86SsePrefix::None, true) => (VecElementType::I64, true),
            (0x7A, X86SsePrefix::Repne, false) => (VecElementType::I32, false),
            (0x7A, X86SsePrefix::Repne, true) => (VecElementType::I64, false),
            (0x7D, X86SsePrefix::Rep, false) => (VecElementType::I16, true),
            (0x7D, X86SsePrefix::Repne, false) => (VecElementType::I16, false),
            _ => {
                return Err(LiftError::InvalidEncoding {
                    addr: pc,
                    bytes: bytes.to_vec(),
                });
            }
        };
        if prefix.encoding != VecEncodingKind::Evex
            || prefix.map != X86VecMap::Map5
            || prefix.vvvv != 0
            || prefix.v_high
            || (prefix.zeroing && prefix.aaa == 0)
        {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }

        let cursor = prefix.bytes + 1;
        let modrm_prefix = prefix.modrm_prefix(cursor);
        let modrm = decode_modrm(&bytes[cursor..], &modrm_prefix, pc)?;
        let embedded_rounding = prefix.b && !modrm.is_memory;
        if !embedded_rounding && prefix.l_bits == 3 {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }

        let src_width = if embedded_rounding {
            VecWidth::V512
        } else {
            prefix.width
        };
        let lanes = src_width.lanes(int_elem) as u8;
        let dst_bytes = u32::from(lanes) * VecElementType::F16.bytes();
        let dst_width = match dst_bytes {
            0..=8 => VecWidth::V64,
            9..=16 => VecWidth::V128,
            17..=32 => VecWidth::V256,
            _ => VecWidth::V512,
        };
        let mask = (prefix.aaa != 0).then_some(VReg::Arch(ArchReg::X86(X86Reg::K(prefix.aaa))));
        let broadcast = prefix.b && modrm.is_memory;
        let next_pc = pc + cursor as u64 + modrm.bytes_consumed as u64;
        let mut ops = Vec::new();
        let src = if modrm.is_memory {
            let (addr, pre_ops) = self.vec_disp8_addr_to_smir(
                prefix,
                modrm.addr.as_ref().unwrap(),
                next_pc,
                if broadcast {
                    int_elem.bytes()
                } else {
                    src_width.bytes()
                },
                ctx,
            );
            ops.extend(pre_ops);
            if let Some(mask_reg) = mask {
                self.append_evex_masked_vector_source(
                    addr, int_elem, src_width, broadcast, mask_reg, pc, ctx, &mut ops,
                )
            } else if broadcast {
                self.append_broadcast_memory_source(addr, int_elem, src_width, pc, ctx, &mut ops)
            } else {
                let value = ctx.alloc_vreg();
                ops.push(SmirOp::new(
                    OpId(ops.len() as u16),
                    pc,
                    OpKind::VLoad {
                        dst: value,
                        addr,
                        width: src_width,
                    },
                ));
                value
            }
        } else {
            self.vec_reg(modrm.rm + if prefix.rm_high { 16 } else { 0 }, src_width)
        };
        let dst = self.vec_reg(modrm.reg + if prefix.reg_high { 16 } else { 0 }, dst_width);
        let round = if embedded_rounding {
            match prefix.l_bits {
                0 => FpRoundMode::RoundNearest,
                1 => FpRoundMode::RoundDown,
                2 => FpRoundMode::RoundUp,
                _ => FpRoundMode::RoundTowardZero,
            }
        } else {
            FpRoundMode::Dynamic
        };
        ops.push(SmirOp::with_hint(
            OpId(ops.len() as u16),
            pc,
            OpKind::X86PackedIntToFp16 {
                dst,
                src,
                mask,
                int_elem,
                signed,
                lanes,
                src_width,
                dst_width,
                mask_zeroing: prefix.zeroing,
                zero_upper: true,
                round,
                suppress_exceptions: embedded_rounding,
            },
            X86OpHint::EvexOp {
                map: prefix.map,
                pp: prefix.pp,
                opcode,
                width: src_width,
                w: prefix.w,
            },
        ));
        Ok(LiftResult::fallthrough(ops, cursor + modrm.bytes_consumed))
    }

    pub(crate) fn lift_evex_packed_fp16_to_int(
        &self,
        prefix: VecPrefix,
        bytes: &[u8],
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        let opcode = bytes[prefix.bytes];
        let (int_elem, signed, truncate) = match (opcode, prefix.pp, prefix.w) {
            (0x5B, X86SsePrefix::OpSize, false) => (VecElementType::I32, true, false),
            (0x5B, X86SsePrefix::Rep, false) => (VecElementType::I32, true, true),
            (0x7B, X86SsePrefix::OpSize, false) => (VecElementType::I64, true, false),
            (0x7A, X86SsePrefix::OpSize, false) => (VecElementType::I64, true, true),
            (0x79, X86SsePrefix::None, false) => (VecElementType::I32, false, false),
            (0x78, X86SsePrefix::None, false) => (VecElementType::I32, false, true),
            (0x79, X86SsePrefix::OpSize, false) => (VecElementType::I64, false, false),
            (0x78, X86SsePrefix::OpSize, false) => (VecElementType::I64, false, true),
            (0x7D, X86SsePrefix::OpSize, false) => (VecElementType::I16, true, false),
            (0x7C, X86SsePrefix::OpSize, false) => (VecElementType::I16, true, true),
            (0x7D, X86SsePrefix::None, false) => (VecElementType::I16, false, false),
            (0x7C, X86SsePrefix::None, false) => (VecElementType::I16, false, true),
            _ => {
                return Err(LiftError::InvalidEncoding {
                    addr: pc,
                    bytes: bytes.to_vec(),
                });
            }
        };
        if prefix.encoding != VecEncodingKind::Evex
            || prefix.map != X86VecMap::Map5
            || prefix.vvvv != 0
            || prefix.v_high
            || (prefix.zeroing && prefix.aaa == 0)
        {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }

        let cursor = prefix.bytes + 1;
        let modrm_prefix = prefix.modrm_prefix(cursor);
        let modrm = decode_modrm(&bytes[cursor..], &modrm_prefix, pc)?;
        let embedded_control = prefix.b && !modrm.is_memory;
        if !embedded_control && prefix.l_bits == 3 {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }

        let dst_width = if embedded_control {
            VecWidth::V512
        } else {
            prefix.width
        };
        let lanes = dst_width.lanes(int_elem) as u8;
        let src_bytes = u32::from(lanes) * VecElementType::F16.bytes();
        let src_width = match src_bytes {
            0..=8 => VecWidth::V64,
            9..=16 => VecWidth::V128,
            17..=32 => VecWidth::V256,
            _ => VecWidth::V512,
        };
        let mask = (prefix.aaa != 0).then_some(VReg::Arch(ArchReg::X86(X86Reg::K(prefix.aaa))));
        let broadcast = prefix.b && modrm.is_memory;
        let next_pc = pc + cursor as u64 + modrm.bytes_consumed as u64;
        let mut ops = Vec::new();
        let src = if modrm.is_memory {
            let (addr, pre_ops) = self.vec_disp8_addr_to_smir(
                prefix,
                modrm.addr.as_ref().unwrap(),
                next_pc,
                if broadcast { 2 } else { src_bytes },
                ctx,
            );
            ops.extend(pre_ops);
            self.append_evex_fp16_to_int_source(
                addr, lanes, src_width, broadcast, mask, pc, ctx, &mut ops,
            )
        } else {
            self.vec_reg(modrm.rm + if prefix.rm_high { 16 } else { 0 }, src_width)
        };
        let dst = self.vec_reg(modrm.reg + if prefix.reg_high { 16 } else { 0 }, dst_width);
        let round = if truncate {
            FpRoundMode::RoundTowardZero
        } else if embedded_control {
            match prefix.l_bits {
                0 => FpRoundMode::RoundNearest,
                1 => FpRoundMode::RoundDown,
                2 => FpRoundMode::RoundUp,
                _ => FpRoundMode::RoundTowardZero,
            }
        } else {
            FpRoundMode::Dynamic
        };
        ops.push(SmirOp::with_hint(
            OpId(ops.len() as u16),
            pc,
            OpKind::X86PackedFp16ToInt {
                dst,
                src,
                mask,
                int_elem,
                signed,
                truncate,
                lanes,
                src_width,
                dst_width,
                mask_zeroing: prefix.zeroing,
                zero_upper: true,
                round,
                suppress_exceptions: embedded_control,
            },
            X86OpHint::EvexOp {
                map: prefix.map,
                pp: prefix.pp,
                opcode,
                width: dst_width,
                w: prefix.w,
            },
        ));
        Ok(LiftResult::fallthrough(ops, cursor + modrm.bytes_consumed))
    }
}
