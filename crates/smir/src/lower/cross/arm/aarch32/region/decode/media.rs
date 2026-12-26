//! Bitfield, saturating, packing and parallel instructions.

use super::super::op::{ExtendKind, Op, ParallelMode, ParallelShape, SaturatingKind, ShiftKind};
use super::{Decoder, core_register};
use rax_model_arm::decoder::Mnemonic;

impl Decoder<'_> {
    pub(super) fn media(&self) -> Option<Op> {
        match self.insn.mnemonic {
            Mnemonic::CLZ => self.unary(|rd, rm| Op::CountLeadingZeros { rd, rm }),
            Mnemonic::REV => self.unary(|rd, rm| Op::ReverseBytes { rd, rm }),
            Mnemonic::REV16 => self.unary(|rd, rm| Op::ReverseBytes16 { rd, rm }),
            Mnemonic::REVSH => self.unary(|rd, rm| Op::ReverseBytesSignedHalf { rd, rm }),
            Mnemonic::RBIT => self.unary(|rd, rm| Op::ReverseBits { rd, rm }),
            Mnemonic::SXTB => self.plain_extend(ExtendKind::Byte, true),
            Mnemonic::SXTH => self.plain_extend(ExtendKind::Half, true),
            Mnemonic::UXTB => self.plain_extend(ExtendKind::Byte, false),
            Mnemonic::UXTH => self.plain_extend(ExtendKind::Half, false),
            Mnemonic::A32_EXTEND => self.extend(),
            Mnemonic::UBFX => self.bitfield_extract(false),
            Mnemonic::SBFX => self.bitfield_extract(true),
            Mnemonic::BFI => self.bitfield_insert(true),
            Mnemonic::BFC => self.bitfield_insert(false),
            Mnemonic::SSAT => self.saturate(true),
            Mnemonic::USAT => self.saturate(false),
            Mnemonic::A32_SAT16 => self.saturate_halves(),
            Mnemonic::A32_SAT_ADDSUB => self.saturating_add_sub(),
            Mnemonic::A32_PKH => self.pack_halves(),
            Mnemonic::A32_SEL => {
                let (rd, rn, rm) = self.media_registers()?;
                Some(Op::SelectBytes { rd, rn, rm })
            }
            Mnemonic::A32_PARALLEL => self.parallel(),
            _ => None,
        }
    }

    /// Rd, Rn and Rm of the three-register media instructions.
    fn media_registers(&self) -> Option<(u8, u8, u8)> {
        let rd = if self.thumb { 8 } else { 12 };
        Some((
            core_register(self.field(rd, 4))?,
            core_register(self.field(16, 4))?,
            core_register(self.field(0, 4))?,
        ))
    }

    /// Rd and Rm of a two-register instruction.
    fn unary_registers(&self) -> Option<(u8, u8)> {
        let (rd, rm) = if self.thumb {
            let [rd, rm] = self.thumb_registers()?;
            (rd, rm)
        } else {
            (self.field(12, 4), self.field(0, 4))
        };
        Some((core_register(rd)?, core_register(rm)?))
    }

    fn unary(&self, make: impl FnOnce(u8, u8) -> Op) -> Option<Op> {
        let (rd, rm) = self.unary_registers()?;
        Some(make(rd, rm))
    }

    /// The extensions that T32 names without an addend.
    fn plain_extend(&self, kind: ExtendKind, signed: bool) -> Option<Op> {
        let (rd, rm, rotate) = if self.thumb && self.insn.size == 4 {
            (
                core_register(self.field(8, 4))?,
                core_register(self.field(0, 4))?,
                self.field(4, 2) * 8,
            )
        } else {
            let (rd, rm) = self.unary_registers()?;
            let rotate = if self.thumb { 0 } else { self.field(10, 2) * 8 };
            (rd, rm, rotate)
        };
        Some(Op::Extend {
            rd,
            rn: None,
            rm,
            rotate: rotate as u8,
            kind,
            signed,
        })
    }

    fn extend(&self) -> Option<Op> {
        let (unsigned, kind, rotate, rd) = if self.thumb {
            let kind = match self.field(21, 2) {
                0 => ExtendKind::Half,
                1 => ExtendKind::TwoBytes,
                _ => ExtendKind::Byte,
            };
            (self.bit(20), kind, self.field(4, 2) * 8, self.field(8, 4))
        } else {
            let kind = match self.field(20, 2) {
                0b10 => ExtendKind::Byte,
                0b11 => ExtendKind::Half,
                _ => ExtendKind::TwoBytes,
            };
            (self.bit(22), kind, self.field(10, 2) * 8, self.field(12, 4))
        };
        Some(Op::Extend {
            rd: core_register(rd)?,
            rn: core_register(self.field(16, 4)),
            rm: core_register(self.field(0, 4))?,
            rotate: rotate as u8,
            kind,
            signed: !unsigned,
        })
    }

    /// Rd, the source, the least significant bit and the last field.
    fn bitfield_fields(&self) -> (u32, u32, u32, u32) {
        if self.thumb {
            (
                self.field(8, 4),
                self.field(16, 4),
                self.field(12, 3) << 2 | self.field(6, 2),
                self.field(0, 5),
            )
        } else {
            (
                self.field(12, 4),
                self.field(0, 4),
                self.field(7, 5),
                self.field(16, 5),
            )
        }
    }

    fn bitfield_extract(&self, signed: bool) -> Option<Op> {
        let (rd, rn, lsb, last) = self.bitfield_fields();
        let width = last + 1;
        if lsb + width > 32 {
            return None;
        }
        Some(Op::BitfieldExtract {
            rd: core_register(rd)?,
            rn: core_register(rn)?,
            lsb: lsb as u8,
            width: width as u8,
            signed,
        })
    }

    fn bitfield_insert(&self, has_source: bool) -> Option<Op> {
        let (rd, rn, lsb, msb) = self.bitfield_fields();
        if msb < lsb {
            return None;
        }
        Some(Op::BitfieldInsert {
            rd: core_register(rd)?,
            rn: if has_source {
                Some(core_register(rn)?)
            } else {
                None
            },
            lsb: lsb as u8,
            width: (msb - lsb + 1) as u8,
        })
    }

    fn saturate(&self, signed: bool) -> Option<Op> {
        let (rd, rn, bits, arithmetic, amount) = if self.thumb {
            (
                self.field(8, 4),
                self.field(16, 4),
                self.field(0, 5),
                self.bit(21),
                self.field(12, 3) << 2 | self.field(6, 2),
            )
        } else {
            (
                self.field(12, 4),
                self.field(0, 4),
                self.field(16, 5),
                self.bit(6),
                self.field(7, 5),
            )
        };
        let shift = match (arithmetic, amount) {
            (true, 0) => (ShiftKind::Asr, 32),
            (true, amount) => (ShiftKind::Asr, amount as u8),
            (false, amount) => (ShiftKind::Lsl, amount as u8),
        };
        Some(Op::Saturate {
            rd: core_register(rd)?,
            rn: core_register(rn)?,
            shift,
            bits: bits as u8 + u8::from(signed),
            signed,
        })
    }

    fn saturate_halves(&self) -> Option<Op> {
        let (rd, rn, bits, unsigned) = if self.thumb {
            (
                self.field(8, 4),
                self.field(16, 4),
                self.field(0, 4),
                self.bit(23),
            )
        } else {
            (
                self.field(12, 4),
                self.field(0, 4),
                self.field(16, 4),
                self.bit(22),
            )
        };
        Some(Op::SaturateHalves {
            rd: core_register(rd)?,
            rn: core_register(rn)?,
            bits: bits as u8 + u8::from(!unsigned),
            signed: !unsigned,
        })
    }

    fn saturating_add_sub(&self) -> Option<Op> {
        let (rd, rn, rm) = self.media_registers()?;
        let kind = if self.thumb {
            // T32 exchanges the subtract and doubling bits.
            self.field(4, 1) << 1 | self.field(5, 1)
        } else {
            self.field(21, 2)
        };
        let kind = match kind {
            0 => SaturatingKind::Add,
            1 => SaturatingKind::Sub,
            2 => SaturatingKind::DoubleAdd,
            _ => SaturatingKind::DoubleSub,
        };
        Some(Op::SaturatingAddSub { rd, rn, rm, kind })
    }

    fn pack_halves(&self) -> Option<Op> {
        let (rd, rn, rm) = self.media_registers()?;
        let (bottom_from_shift, amount) = if self.thumb {
            (self.bit(5), self.field(12, 3) << 2 | self.field(6, 2))
        } else {
            (self.bit(6), self.field(7, 5))
        };
        let shift = if bottom_from_shift && amount == 0 {
            32
        } else {
            amount as u8
        };
        Some(Op::PackHalves {
            rd,
            rn,
            rm,
            shift,
            top_from_shift: !bottom_from_shift,
        })
    }

    fn parallel(&self) -> Option<Op> {
        let (rd, rn, rm) = self.media_registers()?;
        let (mode, shape) = if self.thumb {
            let mode = match self.field(4, 3) {
                0 => ParallelMode::Signed,
                1 => ParallelMode::SignedSaturating,
                2 => ParallelMode::SignedHalving,
                4 => ParallelMode::Unsigned,
                5 => ParallelMode::UnsignedSaturating,
                6 => ParallelMode::UnsignedHalving,
                _ => return None,
            };
            let shape = match self.field(20, 3) {
                0 => ParallelShape::Add8,
                1 => ParallelShape::Add16,
                2 => ParallelShape::AddSubExchange,
                4 => ParallelShape::Sub8,
                5 => ParallelShape::Sub16,
                6 => ParallelShape::SubAddExchange,
                _ => return None,
            };
            (mode, shape)
        } else {
            let mode = match self.field(20, 3) {
                1 => ParallelMode::Signed,
                2 => ParallelMode::SignedSaturating,
                3 => ParallelMode::SignedHalving,
                5 => ParallelMode::Unsigned,
                6 => ParallelMode::UnsignedSaturating,
                7 => ParallelMode::UnsignedHalving,
                _ => return None,
            };
            let shape = match self.field(5, 3) {
                0 => ParallelShape::Add16,
                1 => ParallelShape::AddSubExchange,
                2 => ParallelShape::SubAddExchange,
                3 => ParallelShape::Sub16,
                4 => ParallelShape::Add8,
                7 => ParallelShape::Sub8,
                _ => return None,
            };
            (mode, shape)
        };
        Some(Op::Parallel {
            rd,
            rn,
            rm,
            mode,
            shape,
        })
    }
}
