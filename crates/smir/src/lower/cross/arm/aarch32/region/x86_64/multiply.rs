//! Multiplies and divisions.
//!
//! Sums of products are formed in 64 bits, where they cannot overflow, and
//! compared with their low half to find Q.

use super::super::op::{Accumulator, HalfMultiply, Insn, LongAccumulate, LongProduct, Op, flags};
use super::asm::{Arith, Cond, RAX, RCX, RDX, Reg, Rm, ShiftOp, mem};
use super::{Class, Emitter, HostFlags, LiveFlags, state};
use crate::abi::aarch32::region::A32NativeState;
use core::mem::offset_of;
use rax_model_arm::aarch32::xscale::{WCON_MUP, XscaleState};

/// The address of the registers of the XScale coprocessors.
const XSCALE: Rm = state(A32NativeState::XSCALE_OFFSET);

impl Emitter {
    pub(super) fn multiply(&mut self, insn: &Insn, live: LiveFlags) -> Option<Class> {
        const LOW: Rm = Rm::Reg(RAX);
        match insn.op {
            Op::Multiply {
                rd,
                rn,
                rm,
                ra,
                subtract,
                flags,
            } => {
                self.multiply_words(rd, (rn, rm), ra, subtract);
                if flags && live.stored & (flags::N | flags::Z) != 0 {
                    self.asm.arith_imm(Arith::Cmp, self.guest(rd), 0);
                    self.finish_flags(HostFlags::Logical, live.stored);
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
                self.widen(RAX, rn, signed);
                self.widen(RCX, rm, signed);
                self.asm.imul_64(RAX, Rm::Reg(RCX));
                match accumulate {
                    LongAccumulate::None => {}
                    LongAccumulate::Pair => self.add_pair(lo, hi),
                    LongAccumulate::Halves => {
                        for half in [lo, hi] {
                            self.asm.mov(RCX, self.guest(half));
                            self.asm.arith_64(Arith::Add, RAX, Rm::Reg(RCX));
                        }
                    }
                }
                if flags && live.stored & (flags::N | flags::Z) != 0 {
                    self.asm.test_64(LOW, RAX);
                    self.finish_flags(HostFlags::Logical, live.stored);
                }
                self.split(lo, hi);
            }
            Op::Divide { rd, rn, rm, signed } => self.divide(rd, rn, rm, signed),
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
                self.half(RAX, rn, n_top);
                self.half(RCX, rm, m_top);
                self.asm.imul_64(RAX, Rm::Reg(RCX));
                self.add_pair(lo, hi);
                self.split(lo, hi);
            }
            Op::MultiplyDual {
                rd,
                rn,
                rm,
                ra,
                exchange,
                subtract,
            } => {
                self.dual_products(rn, rm, exchange, subtract);
                if let Some(ra) = ra {
                    self.asm.sign_extend_32(RCX, self.guest(ra));
                    self.asm.arith_64(Arith::Add, RAX, Rm::Reg(RCX));
                }
                self.store_with_overflow(rd);
            }
            Op::MultiplyDualLong {
                lo,
                hi,
                rn,
                rm,
                exchange,
                subtract,
            } => {
                self.dual_products(rn, rm, exchange, subtract);
                self.add_pair(lo, hi);
                self.split(lo, hi);
            }
            Op::MultiplyHigh {
                rd,
                rn,
                rm,
                ra,
                round,
                subtract,
            } => {
                self.widen(RAX, rn, true);
                self.widen(RCX, rm, true);
                self.asm.imul_64(RAX, Rm::Reg(RCX));
                if subtract {
                    self.asm.neg_64(LOW);
                }
                if let Some(ra) = ra {
                    self.asm.mov(RCX, self.guest(ra));
                    self.asm.shift_imm_64(ShiftOp::Shl, Rm::Reg(RCX), 32);
                    self.asm.arith_64(Arith::Add, RAX, Rm::Reg(RCX));
                }
                if round {
                    self.asm.mov_imm(Rm::Reg(RCX), 0x8000_0000);
                    self.asm.arith_64(Arith::Add, RAX, Rm::Reg(RCX));
                }
                self.asm.shift_imm_64(ShiftOp::Shr, LOW, 32);
                self.asm.store(self.guest(rd), RAX);
            }
            Op::Accumulate {
                accumulator,
                rn,
                rm,
                product,
            } => {
                match product {
                    LongProduct::Words => {
                        self.widen(RAX, rn, true);
                        self.widen(RCX, rm, true);
                        self.asm.imul_64(RAX, Rm::Reg(RCX));
                    }
                    LongProduct::Pairs => self.dual_products(rn, rm, false, false),
                    LongProduct::Halves { n_top, m_top } => {
                        self.half(RAX, rn, n_top);
                        self.half(RCX, rm, m_top);
                        self.asm.imul_64(RAX, Rm::Reg(RCX));
                    }
                }
                self.asm.mov_64(RCX, XSCALE);
                self.asm
                    .arith_64(Arith::Add, RAX, mem(RCX, accumulator.offset()));
                self.store_accumulator(accumulator);
            }
            Op::ReadAccumulator {
                accumulator,
                lo,
                hi,
            } => {
                self.asm.mov_64(RCX, XSCALE);
                self.asm.mov_64(RAX, mem(RCX, accumulator.offset()));
                self.split(lo, hi);
            }
            Op::WriteAccumulator {
                accumulator,
                lo,
                hi,
            } => {
                self.asm.mov(RAX, self.guest(hi));
                self.asm.shift_imm_64(ShiftOp::Shl, LOW, 32);
                self.asm.mov(RCX, self.guest(lo));
                self.asm.arith_64(Arith::Or, RAX, Rm::Reg(RCX));
                self.asm.mov_64(RCX, XSCALE);
                self.store_accumulator(accumulator);
            }
            _ => return None,
        }
        Some(Class::Native)
    }

    /// `rd = ra + rn * rm`, `rd = ra - rn * rm` or the product alone.
    fn multiply_words(&mut self, rd: u8, factors: (u8, u8), ra: Option<u8>, subtract: bool) {
        // The product starts with a factor that is in its place already.
        let (rn, rm) = match factors {
            (rn, rm) if rm == rd => (rm, rn),
            factors => factors,
        };
        let later: &[u8] = if rn == rd { &[] } else { &[rm] };
        let product = match ra {
            Some(ra) if subtract || ra == rd => RAX,
            _ => self.result_register(rd, later),
        };
        self.asm.mov(product, self.guest(rn));
        self.asm.imul(product, self.guest(rm));
        let op = if subtract { Arith::Sub } else { Arith::Add };
        match ra {
            Some(ra) if ra == rd => self.asm.arith_store(op, self.guest(rd), RAX),
            Some(ra) if subtract => {
                self.asm.mov(RCX, self.guest(ra));
                self.asm.arith(Arith::Sub, RCX, Rm::Reg(RAX));
                self.asm.store(self.guest(rd), RCX);
            }
            _ => {
                if let Some(ra) = ra {
                    self.asm.arith(Arith::Add, product, self.guest(ra));
                }
                self.asm.store(self.guest(rd), product);
            }
        }
    }

    /// Divides in 64 bits, where the quotient of the smallest integer and
    /// minus one does not trap. Its low half is the result Arm defines.
    fn divide(&mut self, rd: u8, rn: u8, rm: u8, signed: bool) {
        let done = self.asm.new_label();
        self.asm.arith(Arith::Xor, RAX, Rm::Reg(RAX));
        self.widen(RCX, rm, signed);
        self.asm.test(Rm::Reg(RCX), RCX);
        self.asm.jcc(Cond::Equal, done);
        self.widen(RAX, rn, signed);
        if signed {
            self.asm.cqo();
            self.asm.idiv_64(Rm::Reg(RCX));
        } else {
            self.asm.arith(Arith::Xor, RDX, Rm::Reg(RDX));
            self.asm.div(Rm::Reg(RCX));
        }
        self.asm.bind(done);
        self.asm.store(self.guest(rd), RAX);
    }

    fn multiply_half(&mut self, rd: u8, rn: u8, rm: u8, ra: Option<u8>, kind: HalfMultiply) {
        match kind {
            HalfMultiply::Halves { n_top, m_top } => {
                self.half(RAX, rn, n_top);
                self.half(RCX, rm, m_top);
                self.asm.imul_64(RAX, Rm::Reg(RCX));
            }
            HalfMultiply::Wide { m_top } => {
                self.widen(RAX, rn, true);
                self.half(RCX, rm, m_top);
                self.asm.imul_64(RAX, Rm::Reg(RCX));
                self.asm.shift_imm_64(ShiftOp::Sar, Rm::Reg(RAX), 16);
            }
        }
        let Some(ra) = ra else {
            self.asm.store(self.guest(rd), RAX);
            return;
        };
        self.asm.sign_extend_32(RCX, self.guest(ra));
        self.asm.arith_64(Arith::Add, RAX, Rm::Reg(RCX));
        self.store_with_overflow(rd);
    }

    /// `RAX = rn.low * rm.low +/- rn.high * rm.high`, with the halves of
    /// `rm` exchanged first if requested. Uses RCX and RDX.
    fn dual_products(&mut self, rn: u8, rm: u8, exchange: bool, subtract: bool) {
        self.half(RAX, rn, false);
        self.half(RCX, rm, exchange);
        self.asm.imul_64(RAX, Rm::Reg(RCX));
        self.half(RCX, rn, true);
        self.half(RDX, rm, !exchange);
        self.asm.imul_64(RCX, Rm::Reg(RDX));
        let op = if subtract { Arith::Sub } else { Arith::Add };
        self.asm.arith_64(op, RAX, Rm::Reg(RCX));
    }

    /// Stores RAX to a register of the state at RCX.
    fn store_accumulator(&mut self, accumulator: Accumulator) {
        const SUM: Rm = Rm::Reg(RAX);
        if accumulator == Accumulator::Acc0 {
            // The register has 40 bits.
            self.asm.shift_imm_64(ShiftOp::Shl, SUM, 24);
            self.asm.shift_imm_64(ShiftOp::Sar, SUM, 24);
        } else {
            // wCon.MUP tells that a data register has changed.
            let control = mem(RCX, offset_of!(XscaleState, wcon) as u32);
            self.asm.arith_imm(Arith::Or, control, WCON_MUP);
        }
        self.asm.store_64(mem(RCX, accumulator.offset()), RAX);
    }

    /// Extends a guest register to 64 bits.
    fn widen(&mut self, rd: Reg, register: u8, signed: bool) {
        if signed {
            self.asm.sign_extend_32(rd, self.guest(register));
        } else {
            self.asm.mov(rd, self.guest(register));
        }
    }

    /// The bottom or top halfword, sign-extended to 64 bits.
    fn half(&mut self, rd: Reg, register: u8, top: bool) {
        self.asm.sign_extend_32(rd, self.guest(register));
        if top {
            self.asm.shift_imm_64(ShiftOp::Sar, Rm::Reg(rd), 16);
        } else {
            self.asm.sign_extend_16_64(rd, Rm::Reg(rd));
        }
    }

    /// Adds `hi:lo` to RAX. Uses RCX and RDX.
    fn add_pair(&mut self, lo: u8, hi: u8) {
        self.asm.mov(RCX, self.guest(hi));
        self.asm.shift_imm_64(ShiftOp::Shl, Rm::Reg(RCX), 32);
        self.asm.mov(RDX, self.guest(lo));
        self.asm.arith_64(Arith::Add, RAX, Rm::Reg(RCX));
        self.asm.arith_64(Arith::Add, RAX, Rm::Reg(RDX));
    }

    /// `hi:lo = RAX`.
    pub(super) fn split(&mut self, lo: u8, hi: u8) {
        self.asm.store(self.guest(lo), RAX);
        self.asm.shift_imm_64(ShiftOp::Shr, Rm::Reg(RAX), 32);
        self.asm.store(self.guest(hi), RAX);
    }

    /// Stores the low half of RAX and sets Q if the value does not fit it.
    fn store_with_overflow(&mut self, rd: u8) {
        self.asm.sign_extend_32(RDX, Rm::Reg(RAX));
        self.asm.arith_64(Arith::Cmp, RDX, Rm::Reg(RAX));
        self.set_saturated_if(Cond::NotEqual);
        self.asm.store(self.guest(rd), RAX);
    }
}
