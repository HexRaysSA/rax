//! Multiplies and divisions.
//!
//! Sums that can overflow 32 bits are formed in 64-bit registers, where the
//! exact value shows both the wrapped result and the overflow.

use super::asm::{
    Bitfield, LogicalImmediate, Multiply, Plain, Reg, Shift, Shifted, System, Transfer, ZR,
};
use super::{Class, Emitter, STATE, T0, T1, T2, T3, T4, T5};
use crate::abi::aarch32::region::A32NativeState;
use crate::lower::cross::arm::aarch32::region::op::{
    Accumulator, HalfMultiply, Insn, LongAccumulate, LongProduct, Op, flags,
};
use core::mem::offset_of;
use rax_model_arm::aarch32::xscale::{WCON_MUP, XscaleState};

impl Emitter {
    pub(super) fn multiply(&mut self, insn: &Insn, live: u8) -> Option<Class> {
        match insn.op {
            Op::Multiply {
                rd,
                rn,
                rm,
                ra,
                subtract,
                flags,
            } => {
                let op = if subtract {
                    Multiply::Msub
                } else {
                    Multiply::Madd
                };
                self.asm.multiply(op, rd, rn, rm, ra.unwrap_or(ZR));
                if flags {
                    self.set_nz(live, |emitter| {
                        emitter.asm.rrr(Shifted::Ands, ZR, rd, rd);
                    });
                }
            }
            Op::MultiplyLong {
                lo,
                hi,
                rn,
                rm,
                signed,
                accumulate,
                flags,
            } => {
                let op = if signed {
                    Multiply::Smaddl
                } else {
                    Multiply::Umaddl
                };
                let addend = match accumulate {
                    LongAccumulate::None => ZR,
                    LongAccumulate::Pair => {
                        self.join(T2, lo, hi);
                        T2
                    }
                    LongAccumulate::Halves => hi,
                };
                self.asm.multiply(op, T0, rn, rm, addend);
                if accumulate == LongAccumulate::Halves {
                    self.asm.shifted_x(Shifted::Add, T0, T0, lo, Shift::Lsl, 0);
                }
                self.split(T0, lo, hi);
                if flags {
                    self.set_nz(live, |emitter| {
                        emitter
                            .asm
                            .shifted_x(Shifted::Ands, ZR, T0, T0, Shift::Lsl, 0);
                    });
                }
            }
            Op::Divide { rd, rn, rm, signed } => {
                // Both architectures define division by zero as zero.
                let op = if signed { Plain::Sdiv } else { Plain::Udiv };
                self.asm.plain(op, rd, rn, rm);
            }
            Op::MultiplyHalf {
                rd,
                rn,
                rm,
                ra,
                kind,
            } => self.multiply_half(rd, rn, rm, ra, kind),
            Op::MultiplyHalfLong {
                lo,
                hi,
                rn,
                rm,
                n_top,
                m_top,
            } => {
                self.half(T0, rn, n_top);
                self.half(T2, rm, m_top);
                self.join(T3, lo, hi);
                self.asm.multiply(Multiply::Smaddl, T0, T0, T2, T3);
                self.split(T0, lo, hi);
            }
            Op::MultiplyDual {
                rd,
                rn,
                rm,
                ra,
                exchange,
                subtract,
            } => {
                let addend = match ra {
                    Some(ra) => {
                        self.asm.sxtw(T5, ra);
                        T5
                    }
                    None => ZR,
                };
                self.dual_products(rn, rm, addend, exchange, subtract);
                self.asm.mov(rd, T0);
                self.accumulate_overflow();
            }
            Op::MultiplyDualLong {
                lo,
                hi,
                rn,
                rm,
                exchange,
                subtract,
            } => {
                self.join(T5, lo, hi);
                self.dual_products(rn, rm, T5, exchange, subtract);
                self.split(T0, lo, hi);
            }
            Op::MultiplyHigh {
                rd,
                rn,
                rm,
                ra,
                round,
                subtract,
            } => {
                let addend = match ra {
                    Some(ra) => {
                        self.asm.shifted_x(Shifted::Orr, T3, ZR, ra, Shift::Lsl, 32);
                        T3
                    }
                    None => ZR,
                };
                let op = if subtract {
                    Multiply::Smsubl
                } else {
                    Multiply::Smaddl
                };
                self.asm.multiply(op, T0, rn, rm, addend);
                if round {
                    self.asm.constant(T2, 0x8000_0000);
                    self.asm.shifted_x(Shifted::Add, T0, T0, T2, Shift::Lsl, 0);
                }
                self.asm.lsr_x(rd, T0, 32);
            }
            Op::Accumulate {
                accumulator,
                rn,
                rm,
                product,
            } => {
                self.find_accumulators();
                self.asm
                    .transfer(Transfer::LdrX, T5, T1, accumulator.offset());
                match product {
                    LongProduct::Words => self.asm.multiply(Multiply::Smaddl, T0, rn, rm, T5),
                    LongProduct::Pairs => self.dual_products(rn, rm, T5, false, false),
                    LongProduct::Halves { n_top, m_top } => {
                        self.half(T0, rn, n_top);
                        self.half(T2, rm, m_top);
                        self.asm.multiply(Multiply::Smaddl, T0, T0, T2, T5);
                    }
                }
                self.store_accumulator(accumulator);
            }
            Op::ReadAccumulator {
                accumulator,
                lo,
                hi,
            } => {
                self.find_accumulators();
                self.asm
                    .transfer(Transfer::LdrX, T0, T1, accumulator.offset());
                self.split(T0, lo, hi);
            }
            Op::WriteAccumulator {
                accumulator,
                lo,
                hi,
            } => {
                self.find_accumulators();
                self.join(T0, lo, hi);
                self.store_accumulator(accumulator);
            }
            _ => return None,
        }
        Some(Class::Native)
    }

    fn multiply_half(&mut self, rd: Reg, rn: Reg, rm: Reg, ra: Option<Reg>, kind: HalfMultiply) {
        match kind {
            HalfMultiply::Halves { n_top, m_top } => {
                self.half(T0, rn, n_top);
                self.half(T2, rm, m_top);
                self.asm.multiply(Multiply::Smaddl, T0, T0, T2, ZR);
            }
            HalfMultiply::Wide { m_top } => {
                self.half(T2, rm, m_top);
                self.asm.multiply(Multiply::Smaddl, T0, rn, T2, ZR);
                self.asm.asr_x(T0, T0, 16);
            }
        }
        let Some(ra) = ra else {
            self.asm.mov(rd, T0);
            return;
        };
        self.asm.sxtw(T3, ra);
        self.asm.shifted_x(Shifted::Add, T0, T0, T3, Shift::Lsl, 0);
        self.asm.mov(rd, T0);
        self.accumulate_overflow();
    }

    /// `T0 = addend + rn.low * rm.low +/- rn.high * rm.high`, with the halves
    /// of `rm` exchanged first if requested.
    fn dual_products(&mut self, rn: Reg, rm: Reg, addend: Reg, exchange: bool, subtract: bool) {
        self.half(T0, rn, false);
        self.half(T2, rm, exchange);
        self.half(T3, rn, true);
        self.half(T4, rm, !exchange);
        self.asm.multiply(Multiply::Smaddl, T0, T0, T2, addend);
        let op = if subtract {
            Multiply::Smsubl
        } else {
            Multiply::Smaddl
        };
        self.asm.multiply(op, T0, T3, T4, T0);
    }

    /// `T1` = the address of the registers of the XScale coprocessors.
    fn find_accumulators(&mut self) {
        let xscale = A32NativeState::XSCALE_OFFSET;
        self.asm.transfer(Transfer::LdrX, T1, STATE, xscale);
    }

    /// Stores [`T0`] after [`Self::find_accumulators`]. Uses [`T2`].
    fn store_accumulator(&mut self, accumulator: Accumulator) {
        if accumulator == Accumulator::Acc0 {
            self.asm.bitfield(Bitfield::SignedX, T0, T0, 0, 39);
        } else {
            // wCon.MUP tells that a data register has changed.
            let control = offset_of!(XscaleState, wcon) as u32;
            self.asm.transfer(Transfer::Ldr, T2, T1, control);
            self.logical_constant(LogicalImmediate::Orr, T2, T2, WCON_MUP);
            self.asm.transfer(Transfer::Str, T2, T1, control);
        }
        self.asm
            .transfer(Transfer::StrX, T0, T1, accumulator.offset());
    }

    /// The sign-extended bottom or top halfword.
    fn half(&mut self, rd: Reg, rn: Reg, top: bool) {
        self.asm.sbfx(rd, rn, if top { 16 } else { 0 }, 16);
    }

    /// `rd = hi:lo`.
    pub(super) fn join(&mut self, rd: Reg, lo: Reg, hi: Reg) {
        self.asm.shifted_x(Shifted::Orr, rd, lo, hi, Shift::Lsl, 32);
    }

    /// `hi:lo = rn`.
    pub(super) fn split(&mut self, rn: Reg, lo: Reg, hi: Reg) {
        self.asm.mov(lo, rn);
        self.asm.lsr_x(hi, rn, 32);
    }

    /// Sets Q if the 33-bit signed value in [`T0`] does not fit 32 bits.
    fn accumulate_overflow(&mut self) {
        self.asm.shifted_x(Shifted::Eor, T2, T0, T0, Shift::Lsr, 1);
        self.asm.ubfx(T2, T2, 31, 1);
        self.or_saturated(T2);
    }

    /// Ors 0 or 1 into Q. Uses [`T3`].
    pub(super) fn or_saturated(&mut self, bit: Reg) {
        let offset = A32NativeState::SATURATED_OFFSET;
        self.asm.transfer(Transfer::Ldr, T3, STATE, offset);
        self.asm.rrr(Shifted::Orr, T3, T3, bit);
        self.asm.transfer(Transfer::Str, T3, STATE, offset);
    }

    /// Runs `test`, an ANDS, and keeps C and V if they are live.
    fn set_nz(&mut self, live: u8, test: impl FnOnce(&mut Self)) {
        const KEPT: u8 = flags::C | flags::V;
        if live & (flags::N | flags::Z) == 0 {
            return;
        }
        if live & KEPT == 0 {
            test(self);
            return;
        }
        self.asm.mrs(T3, System::Nzcv);
        test(self);
        if self.features.flagm {
            self.asm.rmif(T3, 28, KEPT);
            return;
        }
        self.asm.mrs(T2, System::Nzcv);
        self.asm.ubfx(T3, T3, 28, 2);
        self.asm.bfi(T2, T3, 28, 2);
        self.asm.msr(System::Nzcv, T2);
    }
}
