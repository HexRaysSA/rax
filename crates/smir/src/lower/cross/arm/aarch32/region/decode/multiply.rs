//! Multiplies, divides and the halfword and dual multiplies.

use super::super::op::{HalfMultiply, LongAccumulate, Op};
use super::{Decoder, core_register};
use rax_model_arm::decoder::Mnemonic;

/// The registers of a multiply in the order the interpreter names them.
struct MultiplyRegisters {
    rd: u32,
    ra: u32,
    rm: u32,
    rn: u32,
}

impl Decoder<'_> {
    pub(super) fn multiply(&self) -> Option<Op> {
        let flags = self.insn.sets_flags && !(self.in_it && self.insn.size == 2);
        match self.insn.mnemonic {
            Mnemonic::MUL | Mnemonic::MULS => self.multiply_word(None, false, flags),
            Mnemonic::MLA => self.multiply_word(Some(()), false, flags),
            Mnemonic::MLS => self.multiply_word(Some(()), true, false),
            Mnemonic::UMULL | Mnemonic::UMULLS => {
                self.multiply_long(false, LongAccumulate::None, flags)
            }
            Mnemonic::SMULL | Mnemonic::SMULLS => {
                self.multiply_long(true, LongAccumulate::None, flags)
            }
            Mnemonic::UMLAL => self.multiply_long(false, LongAccumulate::Pair, flags),
            Mnemonic::SMLAL => self.multiply_long(true, LongAccumulate::Pair, flags),
            Mnemonic::UMAAL => self.multiply_long(false, LongAccumulate::Halves, false),
            Mnemonic::SDIV => self.divide(true),
            Mnemonic::UDIV => self.divide(false),
            Mnemonic::A32_HMUL => self.multiply_half(),
            Mnemonic::A32_DUAL => self.multiply_dual(),
            Mnemonic::A32_SMLALD => self.multiply_dual_long(),
            Mnemonic::A32_SMMUL => self.multiply_high(),
            Mnemonic::A32_USAD => self.sum_absolute_differences(),
            _ => None,
        }
    }

    fn multiply_word(&self, accumulate: Option<()>, subtract: bool, flags: bool) -> Option<Op> {
        let (rd, rn, rm, ra) = if self.thumb {
            if accumulate.is_some() {
                let [rd, rn, rm, ra] = self.thumb_registers()?;
                (rd, rn, rm, ra)
            } else {
                let [rd, rn, rm] = self.thumb_registers()?;
                (rd, rn, rm, 0)
            }
        } else {
            (
                self.field(16, 4),
                self.field(0, 4),
                self.field(8, 4),
                self.field(12, 4),
            )
        };
        Some(Op::Multiply {
            rd: core_register(rd)?,
            rn: core_register(rn)?,
            rm: core_register(rm)?,
            ra: match accumulate {
                Some(()) => Some(core_register(ra)?),
                None => None,
            },
            subtract,
            flags,
        })
    }

    fn multiply_long(&self, signed: bool, accumulate: LongAccumulate, flags: bool) -> Option<Op> {
        let (lo, hi, rn, rm) = if self.thumb {
            let [lo, hi, rn, rm] = self.thumb_registers()?;
            (lo, hi, rn, rm)
        } else {
            (
                self.field(12, 4),
                self.field(16, 4),
                self.field(0, 4),
                self.field(8, 4),
            )
        };
        Some(Op::MultiplyLong {
            lo: core_register(lo)?,
            hi: core_register(hi)?,
            rn: core_register(rn)?,
            rm: core_register(rm)?,
            signed,
            accumulate,
            flags,
        })
    }

    fn divide(&self, signed: bool) -> Option<Op> {
        let (rd, rn, rm) = if self.thumb {
            let [rd, rn, rm] = self.thumb_registers()?;
            (rd, rn, rm)
        } else {
            (self.field(16, 4), self.field(0, 4), self.field(8, 4))
        };
        Some(Op::Divide {
            rd: core_register(rd)?,
            rn: core_register(rn)?,
            rm: core_register(rm)?,
            signed,
        })
    }

    /// The register layout of the DSP multiplies.
    fn dsp_registers(&self) -> MultiplyRegisters {
        if self.thumb {
            MultiplyRegisters {
                rd: self.field(8, 4),
                ra: self.field(12, 4),
                rm: self.field(0, 4),
                rn: self.field(16, 4),
            }
        } else {
            MultiplyRegisters {
                rd: self.field(16, 4),
                ra: self.field(12, 4),
                rm: self.field(8, 4),
                rn: self.field(0, 4),
            }
        }
    }

    fn multiply_half(&self) -> Option<Op> {
        let registers = self.dsp_registers();
        let rd = core_register(registers.rd)?;
        let rn = core_register(registers.rn)?;
        let rm = core_register(registers.rm)?;
        let ra = core_register(registers.ra);
        let accumulated = |kind| {
            Some(Op::MultiplyHalf {
                rd,
                rn,
                rm,
                ra: Some(ra?),
                kind,
            })
        };
        let plain = |kind| {
            Some(Op::MultiplyHalf {
                rd,
                rn,
                rm,
                ra: None,
                kind,
            })
        };
        let n_top = self.bit(5);
        let m_top = self.bit(if self.thumb { 4 } else { 6 });
        let long = || {
            Some(Op::MultiplyHalfLong {
                lo: ra?,
                hi: rd,
                rn,
                rm,
                n_top,
                m_top,
            })
        };
        if self.thumb {
            let kind = match self.field(20, 3) {
                0b001 => HalfMultiply::Halves { n_top, m_top },
                0b100 => return long(),
                _ => HalfMultiply::Wide { m_top },
            };
            return if registers.ra == 15 {
                plain(kind)
            } else {
                accumulated(kind)
            };
        }
        match self.field(21, 2) {
            0b00 => accumulated(HalfMultiply::Halves { n_top, m_top }),
            0b01 if n_top => plain(HalfMultiply::Wide { m_top }),
            0b01 => accumulated(HalfMultiply::Wide { m_top }),
            0b10 => long(),
            _ => plain(HalfMultiply::Halves { n_top, m_top }),
        }
    }

    fn multiply_dual(&self) -> Option<Op> {
        let registers = self.dsp_registers();
        let (exchange, subtract) = if self.thumb {
            (self.bit(4), self.field(20, 3) == 0b100)
        } else {
            (self.bit(5), self.bit(6))
        };
        Some(Op::MultiplyDual {
            rd: core_register(registers.rd)?,
            rn: core_register(registers.rn)?,
            rm: core_register(registers.rm)?,
            ra: core_register(registers.ra),
            exchange,
            subtract,
        })
    }

    fn multiply_dual_long(&self) -> Option<Op> {
        let registers = self.dsp_registers();
        let (exchange, subtract) = if self.thumb {
            (self.bit(4), self.field(20, 3) == 0b101)
        } else {
            (self.bit(5), self.bit(6))
        };
        Some(Op::MultiplyDualLong {
            lo: core_register(registers.ra)?,
            hi: core_register(registers.rd)?,
            rn: core_register(registers.rn)?,
            rm: core_register(registers.rm)?,
            exchange,
            subtract,
        })
    }

    fn multiply_high(&self) -> Option<Op> {
        let registers = self.dsp_registers();
        let (round, subtract) = if self.thumb {
            (self.bit(4), self.field(20, 3) == 0b110)
        } else {
            (self.bit(5), self.bit(6))
        };
        Some(Op::MultiplyHigh {
            rd: core_register(registers.rd)?,
            rn: core_register(registers.rn)?,
            rm: core_register(registers.rm)?,
            ra: core_register(registers.ra),
            round,
            subtract,
        })
    }

    fn sum_absolute_differences(&self) -> Option<Op> {
        let registers = self.dsp_registers();
        Some(Op::SumAbsoluteDifferences {
            rd: core_register(registers.rd)?,
            rn: core_register(registers.rn)?,
            rm: core_register(registers.rm)?,
            ra: core_register(registers.ra),
        })
    }
}
