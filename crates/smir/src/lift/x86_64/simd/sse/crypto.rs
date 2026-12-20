//! crypto.rs

use crate::lift::x86_64::*;

use crate::ir::ops::{OpKind, SmirOp, X86Sha32Op};

impl X86_64Lifter {
    /// Lift one of the seven legacy SHA-NI operations. Their NP encodings
    /// tolerate redundant 66/F2/F3 prefixes, use a legacy read/write XMM
    /// destination, and require a 16-byte-aligned memory source.
    pub(crate) fn lift_sse_sha32(
        &self,
        opcode: u8,
        bytes: &[u8],
        prefix: &X86Prefix,
        has_imm: bool,
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        let op = match (has_imm, opcode) {
            (false, 0xC8) => X86Sha32Op::Sha1Nexte,
            (false, 0xC9) => X86Sha32Op::Sha1Msg1,
            (false, 0xCA) => X86Sha32Op::Sha1Msg2,
            (false, 0xCB) => X86Sha32Op::Sha256Rounds2,
            (false, 0xCC) => X86Sha32Op::Sha256Msg1,
            (false, 0xCD) => X86Sha32Op::Sha256Msg2,
            (true, 0xCC) => X86Sha32Op::Sha1Rounds4,
            _ => {
                return Err(LiftError::InvalidEncoding {
                    addr: pc,
                    bytes: bytes.to_vec(),
                });
            }
        };
        if prefix.lock || prefix.rex2.is_some() {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }

        let modrm = decode_modrm(bytes, prefix, pc)?;
        let imm_offset = modrm.bytes_consumed;
        if has_imm && bytes.len() <= imm_offset {
            return Err(LiftError::Incomplete {
                addr: pc,
                have: prefix.cursor + bytes.len(),
                need: prefix.cursor + imm_offset + 1,
            });
        }
        let imm = if has_imm { bytes[imm_offset] } else { 0 };
        let bytes_consumed = prefix.cursor + imm_offset + usize::from(has_imm);
        let next_pc = pc + bytes_consumed as u64;
        let mut ops = Vec::new();
        let src2 = if modrm.is_memory {
            let (addr, pre_ops) = self.x86_addr_to_smir(modrm.addr.as_ref().unwrap(), next_pc, ctx);
            ops.extend(pre_ops);
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::X86CheckAlignment {
                    addr: addr.clone(),
                    alignment: 16,
                },
            ));
            let loaded = ctx.alloc_vreg();
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::VLoad {
                    dst: loaded,
                    addr,
                    width: VecWidth::V128,
                },
            ));
            loaded
        } else {
            self.xmm(modrm.rm)
        };
        let dst = self.xmm(modrm.reg);
        let raw = ctx.alloc_vreg();
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::X86Sha32 {
                dst: raw,
                src1: dst,
                src2,
                wk: (op == X86Sha32Op::Sha256Rounds2).then(|| self.xmm(0)),
                op,
                imm,
            },
        ));
        self.append_legacy_packed_result(dst, raw, VecElementType::I32, pc, ctx, &mut ops);
        Ok(LiftResult::fallthrough(ops, bytes_consumed))
    }

    pub(crate) fn lift_sse_gfni(
        &self,
        opcode: u8,
        bytes: &[u8],
        prefix: &X86Prefix,
        affine: bool,
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if !prefix.operand_size_override
            || prefix.rep_prefix.is_some()
            || prefix.lock
            || prefix.rex2.is_some()
            || (affine && !matches!(opcode, 0xCE | 0xCF))
            || (!affine && opcode != 0xCF)
        {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }
        let modrm = decode_modrm(bytes, prefix, pc)?;
        let imm_offset = modrm.bytes_consumed;
        if affine && bytes.len() <= imm_offset {
            return Err(LiftError::Incomplete {
                addr: pc,
                have: prefix.cursor + bytes.len(),
                need: prefix.cursor + imm_offset + 1,
            });
        }
        let bytes_consumed = prefix.cursor + imm_offset + usize::from(affine);
        let next_pc = pc + bytes_consumed as u64;
        let mut ops = Vec::new();
        let src2 = if modrm.is_memory {
            let (addr, pre_ops) = self.x86_addr_to_smir(modrm.addr.as_ref().unwrap(), next_pc, ctx);
            ops.extend(pre_ops);
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::X86CheckAlignment {
                    addr: addr.clone(),
                    alignment: 16,
                },
            ));
            let loaded = ctx.alloc_vreg();
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::VLoad {
                    dst: loaded,
                    addr,
                    width: VecWidth::V128,
                },
            ));
            loaded
        } else {
            self.xmm(modrm.rm)
        };
        let dst = self.xmm(modrm.reg);
        let raw = if affine {
            self.append_gf2p8_affine_vector(
                dst,
                src2,
                VecWidth::V128,
                bytes[imm_offset],
                opcode == 0xCF,
                pc,
                ctx,
                &mut ops,
            )
        } else {
            self.append_gf2p8_mul_vector(dst, src2, VecWidth::V128, pc, ctx, &mut ops)
        };
        self.append_legacy_packed_result(dst, raw, VecElementType::I8, pc, ctx, &mut ops);
        Ok(LiftResult::fallthrough(ops, bytes_consumed))
    }

    pub(crate) fn lift_sse_aes_round(
        &self,
        opcode: u8,
        bytes: &[u8],
        prefix: &X86Prefix,
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if !prefix.operand_size_override
            || prefix.rep_prefix.is_some()
            || prefix.lock
            || prefix.rex2.is_some()
        {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }
        let modrm = decode_modrm(bytes, prefix, pc)?;
        let next_pc = pc + prefix.cursor as u64 + modrm.bytes_consumed as u64;
        let mut ops = Vec::new();
        let src = if modrm.is_memory {
            let (addr, pre_ops) = self.x86_addr_to_smir(modrm.addr.as_ref().unwrap(), next_pc, ctx);
            ops.extend(pre_ops);
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::X86CheckAlignment {
                    addr: addr.clone(),
                    alignment: 16,
                },
            ));
            let loaded = ctx.alloc_vreg();
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::VLoad {
                    dst: loaded,
                    addr,
                    width: VecWidth::V128,
                },
            ));
            loaded
        } else {
            self.xmm(modrm.rm)
        };
        let dst = self.xmm(modrm.reg);
        let raw = ctx.alloc_vreg();
        let (op, src2) = match opcode {
            0xDB => (X86AesOp::InvMixColumns, None),
            0xDC => (X86AesOp::Enc, Some(src)),
            0xDD => (X86AesOp::EncLast, Some(src)),
            0xDE => (X86AesOp::Dec, Some(src)),
            0xDF => (X86AesOp::DecLast, Some(src)),
            _ => unreachable!(),
        };
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::X86Aes {
                dst: raw,
                src1: if opcode == 0xDB { src } else { dst },
                src2,
                width: VecWidth::V128,
                op,
                imm: 0,
            },
        ));
        self.append_legacy_packed_result(dst, raw, VecElementType::I64, pc, ctx, &mut ops);
        Ok(LiftResult::fallthrough(
            ops,
            prefix.cursor + modrm.bytes_consumed,
        ))
    }

    pub(crate) fn lift_sse_aes_keygen(
        &self,
        bytes: &[u8],
        prefix: &X86Prefix,
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if !prefix.operand_size_override
            || prefix.rep_prefix.is_some()
            || prefix.lock
            || prefix.rex2.is_some()
        {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: bytes.to_vec(),
            });
        }
        let modrm = decode_modrm(bytes, prefix, pc)?;
        let imm_offset = modrm.bytes_consumed;
        if bytes.len() <= imm_offset {
            return Err(LiftError::Incomplete {
                addr: pc,
                have: prefix.cursor + imm_offset,
                need: prefix.cursor + imm_offset + 1,
            });
        }
        let next_pc = pc + prefix.cursor as u64 + imm_offset as u64 + 1;
        let mut ops = Vec::new();
        let src = if modrm.is_memory {
            let (addr, pre_ops) = self.x86_addr_to_smir(modrm.addr.as_ref().unwrap(), next_pc, ctx);
            ops.extend(pre_ops);
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::X86CheckAlignment {
                    addr: addr.clone(),
                    alignment: 16,
                },
            ));
            let loaded = ctx.alloc_vreg();
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::VLoad {
                    dst: loaded,
                    addr,
                    width: VecWidth::V128,
                },
            ));
            loaded
        } else {
            self.xmm(modrm.rm)
        };
        let dst = self.xmm(modrm.reg);
        let raw = ctx.alloc_vreg();
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::X86Aes {
                dst: raw,
                src1: src,
                src2: None,
                width: VecWidth::V128,
                op: X86AesOp::KeygenAssist,
                imm: bytes[imm_offset],
            },
        ));
        self.append_legacy_packed_result(dst, raw, VecElementType::I64, pc, ctx, &mut ops);
        Ok(LiftResult::fallthrough(ops, prefix.cursor + imm_offset + 1))
    }
}
