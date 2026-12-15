//! Widened products with exact binary scaling (V69 pp. 468–469) and
//! carry-less polynomial products (pp. 525 and 552).
use super::*;

const TERM0: usize = SCRATCH;
const TERM1: usize = SCRATCH + 1;
const FRACTION: usize = SCRATCH + 2;
const LEFT: usize = SCRATCH + 3;
const RIGHT: usize = SCRATCH + 4;
const PARTIAL: usize = SCRATCH + 5;

impl<H: Host> Compiler<'_, H> {
    pub(super) fn product(&mut self, op: &OpKind) -> Option<()> {
        match *op {
            OpKind::CmpyW128Sat {
                dst,
                rss_lo,
                rss_hi,
                rtt_lo,
                rtt_hi,
                w0,
                w1,
                w2,
                w3,
                add,
                rnd,
            } => {
                let s = [rss_lo, rss_hi];
                let t = [rtt_lo, rtt_hi];
                for (i, j, cell) in [(w0, w1, TERM0), (w2, w3, TERM1)] {
                    self.read(A, *s.get(usize::from(i))?)?;
                    self.extract(0, 32, true)?;
                    self.host.copy(C, A, W64);
                    self.read(A, *t.get(usize::from(j))?)?;
                    self.extract(0, 32, true)?;
                    self.host.copy(B, C, W64);
                    self.host.binary(Mul, W64);
                    if cell == TERM1 && !add {
                        // Each product has magnitude at most 2^62.
                        self.host.copy(B, A, W64);
                        self.host.immediate(A, 0);
                        self.host.binary(Sub, W64);
                    }
                    self.host.store(cell, A);
                }
                self.scaled_sum(rnd);
                self.clamp(32, true, true)?;
                self.write(dst, W32)
            }
            OpKind::ClMul {
                dst,
                dst_hi: Some(hi),
                ref src1,
                ref src2,
                elem_bits,
                lanes,
                acc,
            } if matches!((elem_bits, lanes), (32, 1) | (16, 2)) && dst != hi => {
                // Materialize the product before any write, even if a
                // source aliases the accumulator or its high word.
                self.polynomial(src1, src2, 0, u32::from(elem_bits))?;
                if lanes == 2 {
                    self.host.store(TERM0, A);
                    self.polynomial(src1, src2, 16, 16)?;
                    self.constant(Shl, 32);
                    self.host.load(B, TERM0);
                    self.host.binary(Or, W64);
                    // Exchange the middle two halfwords. Each output
                    // word gets the same half from both lane products.
                    self.host.store(TERM0, A);
                    self.constant(Shr, 16);
                    self.host.load(B, TERM0);
                    self.host.binary(Xor, W64);
                    self.constant(And, 0xffff_0000);
                    self.host.copy(C, A, W64);
                    self.constant(Shl, 16);
                    self.host.copy(B, C, W64);
                    self.host.binary(Or, W64);
                    self.host.load(B, TERM0);
                    self.host.binary(Xor, W64);
                }
                self.host.store(TERM0, A);
                if acc {
                    self.read(B, dst)?;
                    self.host.binary(Xor, W32);
                }
                self.write(dst, W32)?;
                self.host.load(A, TERM0);
                self.constant(Shr, 32);
                if acc {
                    self.read(B, hi)?;
                    self.host.binary(Xor, W32);
                }
                self.write(hi, W32)
            }
            _ => None,
        }
    }

    /// The sum of two signed 32x32 products can be +2^63. Split each
    /// signed term into q*2^31 + r, with 0 <= r < 2^31. Add both floor
    /// quotients and the carry from the rounded remainder sum. The latter
    /// is below 2^33 and both quotients together fit in signed 34 bits.
    fn scaled_sum(&mut self, rnd: bool) {
        self.host.load(A, TERM0);
        self.constant(And, 0x7fff_ffff);
        self.host.copy(C, A, W64);
        self.host.load(A, TERM1);
        self.constant(And, 0x7fff_ffff);
        self.host.copy(B, C, W64);
        self.host.binary(Add, W64);
        if rnd {
            self.constant(Add, 0x4000_0000);
        }
        self.constant(Shr, 31);
        self.host.store(FRACTION, A);
        self.host.load(A, TERM0);
        self.constant(Sar, 31);
        self.host.copy(C, A, W64);
        self.host.load(A, TERM1);
        self.constant(Sar, 31);
        self.host.copy(B, C, W64);
        self.host.binary(Add, W64);
        self.host.load(B, FRACTION);
        self.host.binary(Add, W64);
    }

    /// Unroll one constant-length XOR reduction. No guest data controls
    /// a host branch, shift count or memory address.
    fn polynomial(&mut self, a: &SrcOperand, b: &SrcOperand, lsb: u32, bits: u32) -> Option<()> {
        for (src, cell) in [(a, LEFT), (b, RIGHT)] {
            self.operand(A, src)?;
            self.extract(lsb, bits, false)?;
            self.host.store(cell, A);
        }
        for i in 0..bits {
            self.host.load(A, RIGHT);
            self.constant(And, 1u64 << i);
            self.host.copy(C, A, W64);
            self.host.load(A, LEFT);
            if i != 0 {
                self.constant(Shl, u64::from(i));
            }
            self.host.immediate(B, 0);
            self.host.select();
            if i != 0 {
                self.host.load(B, PARTIAL);
                self.host.binary(Xor, W64);
            }
            if i + 1 < bits {
                self.host.store(PARTIAL, A);
            }
        }
        Some(())
    }
}
