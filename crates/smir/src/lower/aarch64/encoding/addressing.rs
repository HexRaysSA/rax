use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn mem_size(width: MemWidth) -> Result<u32, LowerError> {
        match width {
            MemWidth::B1 => Ok(0),
            MemWidth::B2 => Ok(1),
            MemWidth::B4 => Ok(2),
            MemWidth::B8 => Ok(3),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native scalar memory width {other:?}"),
            }),
        }
    }

    pub(in crate::lower::aarch64) fn pair_width(width: MemWidth) -> Result<(u32, i64), LowerError> {
        match width {
            MemWidth::B4 => Ok((0b00, 4)),
            MemWidth::B8 => Ok((0b10, 8)),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native pair memory width {other:?}"),
            }),
        }
    }

    pub(in crate::lower::aarch64) fn load_opc(
        width: MemWidth,
        sign: SignExtend,
    ) -> Result<u32, LowerError> {
        match (sign, width) {
            (SignExtend::Zero, _) | (SignExtend::Sign, MemWidth::B8) => Ok(0b01),
            (SignExtend::Sign, MemWidth::B1 | MemWidth::B2 | MemWidth::B4) => Ok(0b10),
            _ => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native signed load width {width:?}"),
            }),
        }
    }

    pub(in crate::lower::aarch64) fn mem_access_parts(
        kind: &OpKind,
    ) -> Result<Option<(u8, &Address, u32, u32)>, LowerError> {
        match kind {
            OpKind::Load {
                dst,
                addr,
                width,
                sign,
            } => Ok(Some((
                Self::dst_gpr_arm_or_x86(*dst)?,
                addr,
                Self::mem_size(*width)?,
                Self::load_opc(*width, *sign)?,
            ))),
            OpKind::Store {
                src: VReg::Imm(_), ..
            } => Ok(None),
            OpKind::Store { src, addr, width } => Ok(Some((
                Self::gpr_arm_or_x86(*src)?,
                addr,
                Self::mem_size(*width)?,
                0b00,
            ))),
            _ => Ok(None),
        }
    }

    pub(in crate::lower::aarch64) fn mem_access_sequence_parts(
        ops: &[SmirOp],
    ) -> Result<Option<(u8, &Address, u32, u32, usize)>, LowerError> {
        if let [load, extend, ..] = ops {
            if let Some((rt, addr, size, opc)) =
                Self::signed_load_w_parts(&load.kind, &extend.kind)?
            {
                return Ok(Some((rt, addr, size, opc, 2)));
            }
        }

        if let [access, ..] = ops {
            if let Some((rt, addr, size, opc)) = Self::mem_access_parts(&access.kind)? {
                return Ok(Some((rt, addr, size, opc, 1)));
            }
        }

        Ok(None)
    }

    /// Operands of a general-purpose register pair. A V-register pair has no
    /// raw indexed form here and is not a fusion candidate.
    pub(in crate::lower::aarch64) fn pair_access_parts(
        kind: &OpKind,
    ) -> Result<Option<(u8, u8, &Address, MemWidth, bool)>, LowerError> {
        match kind {
            OpKind::LoadPair {
                dst1: first,
                dst2: second,
                ..
            }
            | OpKind::StorePair {
                src1: first,
                src2: second,
                ..
            } if Self::is_vector_register(*first) || Self::is_vector_register(*second) => Ok(None),
            OpKind::LoadPair {
                dst1,
                dst2,
                addr,
                width,
            } => Ok(Some((
                Self::dst_gpr_arm_or_x86(*dst1)?,
                Self::dst_gpr_arm_or_x86(*dst2)?,
                addr,
                *width,
                true,
            ))),
            OpKind::StorePair {
                src1,
                src2,
                addr,
                width,
            } => Ok(Some((
                Self::gpr_arm_or_x86(*src1)?,
                Self::gpr_arm_or_x86(*src2)?,
                addr,
                *width,
                false,
            ))),
            _ => Ok(None),
        }
    }

    pub(in crate::lower::aarch64) fn addr_base_offset(addr: &Address) -> Option<(VReg, i64)> {
        match addr {
            Address::Direct(base) => Some((*base, 0)),
            Address::BaseOffset { base, offset, .. } => Some((*base, *offset)),
            _ => None,
        }
    }

    pub(in crate::lower::aarch64) fn addr_plus_eq(
        base_addr: &Address,
        plus_addr: &Address,
        delta: i64,
    ) -> bool {
        match (
            Self::addr_base_offset(base_addr),
            Self::addr_base_offset(plus_addr),
        ) {
            (Some((base, offset)), Some((plus_base, plus_offset))) => {
                base == plus_base && plus_offset == offset + delta
            }
            _ => false,
        }
    }

    pub(in crate::lower::aarch64) fn src_operand_is_zero(src: &SrcOperand) -> bool {
        match src {
            SrcOperand::Reg(VReg::Imm(0)) => true,
            SrcOperand::Shifted { reg, shift, .. } => {
                *reg == VReg::Imm(0)
                    && matches!(
                        shift,
                        ShiftOp::Lsl | ShiftOp::Lsr | ShiftOp::Asr | ShiftOp::Ror
                    )
            }
            SrcOperand::Extended { reg, .. } => *reg == VReg::Imm(0),
            _ => false,
        }
    }

    pub(in crate::lower::aarch64) fn mem_extend_option(
        from_width: OpWidth,
        signed: bool,
    ) -> Option<u32> {
        match (from_width, signed) {
            (OpWidth::W32, false) => Some(0b010),
            (OpWidth::W64, false) => Some(0b011),
            (OpWidth::W32, true) => Some(0b110),
            (OpWidth::W64, true) => Some(0b111),
            _ => None,
        }
    }

    pub(in crate::lower::aarch64) fn mem_extend_parts(kind: &OpKind) -> Option<(VReg, VReg, u32)> {
        match kind {
            OpKind::ZeroExtend {
                dst,
                src,
                from_width,
                to_width: OpWidth::W64,
            } => Some((*dst, *src, Self::mem_extend_option(*from_width, false)?)),
            OpKind::SignExtend {
                dst,
                src,
                from_width,
                to_width: OpWidth::W64,
            } => Some((*dst, *src, Self::mem_extend_option(*from_width, true)?)),
            _ => None,
        }
    }
}
