//! Coprocessors other than those of the system and the floating-point unit: the
//! accumulator and the Wireless MMX unit of XScale cores.

use super::super::Accumulators;
use super::super::op::{Accumulator, LongProduct, Op};
use super::{Decoder, core_register};
use rax_model_arm::decoder::Mnemonic;

impl Decoder<'_> {
    /// MIA, MIAPH, MIAxy, MAR and MRA. Wireless MMX has them for its data
    /// registers, with the names TMIA, TMIAPH, TMIAxy, TMCRR and TMRRC.
    pub(super) fn accumulate(&self) -> Option<Op> {
        if self.thumb || self.field(28, 4) == 15 {
            return None;
        }
        match self.insn.mnemonic {
            Mnemonic::MCR => self.add_product(),
            Mnemonic::MCRR | Mnemonic::MRRC => self.move_accumulator(),
            _ => None,
        }
    }

    /// `cccc 1110 0010 op Rs 000d dddd..1 Rm`, where bit 8 and bits 7:5 are the
    /// number of the accumulator.
    fn add_product(&self) -> Option<Op> {
        if self.field(9, 3) != 0 || self.field(21, 3) != 1 {
            return None;
        }
        let product = match self.field(16, 4) {
            0b0000 => LongProduct::Words,
            0b1000 => LongProduct::Pairs,
            0b1100..=0b1111 => LongProduct::Halves {
                n_top: self.bit(17),
                m_top: self.bit(16),
            },
            _ => return None,
        };
        Some(Op::Accumulate {
            accumulator: self.accumulator(self.field(8, 1) << 3 | self.field(5, 3))?,
            rn: core_register(self.field(0, 4))?,
            rm: core_register(self.field(12, 4))?,
            product,
        })
    }

    /// `cccc 1100 010L RdHi RdLo 0000 0000 number`.
    fn move_accumulator(&self) -> Option<Op> {
        if self.field(4, 8) != 0 {
            return None;
        }
        let accumulator = self.accumulator(self.field(0, 4))?;
        let lo = core_register(self.field(12, 4))?;
        let hi = core_register(self.field(16, 4))?;
        if self.insn.mnemonic == Mnemonic::MCRR {
            Some(Op::WriteAccumulator {
                accumulator,
                lo,
                hi,
            })
        } else {
            (lo != hi).then_some(Op::ReadAccumulator {
                accumulator,
                lo,
                hi,
            })
        }
    }

    fn accumulator(&self, number: u32) -> Option<Accumulator> {
        match self.config.accumulators {
            Accumulators::None => None,
            Accumulators::Acc0 => (number == 0).then_some(Accumulator::Acc0),
            Accumulators::DataRegisters => Some(Accumulator::Data(number as u8)),
        }
    }

    /// Whether the instruction is for a coprocessor that the CPU does not have
    /// or that it cannot access. The rules for the system coprocessors 14 and
    /// 15 and for the floating-point unit are elsewhere.
    pub(super) fn is_for_missing_coprocessor(&self) -> bool {
        let coprocessor = self.field(8, 4);
        let accumulators = self.config.accumulators;
        let is_xscale = coprocessor < 2 && accumulators != Accumulators::None;
        match self.insn.mnemonic {
            Mnemonic::CDP | Mnemonic::CDP2 | Mnemonic::LDC | Mnemonic::STC => {
                !is_xscale || accumulators != Accumulators::DataRegisters
            }
            Mnemonic::MCR | Mnemonic::MRC => {
                // From ARMv6 on, privileged modes can access any coprocessor
                // without an effect.
                let is_ignored = !self.config.profile.is_pre_v6() && self.config.privileged;
                !is_xscale && !is_ignored && !matches!(coprocessor, 10 | 11 | 14 | 15)
            }
            Mnemonic::MCRR | Mnemonic::MRRC => !is_xscale && !matches!(coprocessor, 10 | 11 | 15),
            Mnemonic::MCR2 | Mnemonic::MRC2 => true,
            _ => false,
        }
    }
}
