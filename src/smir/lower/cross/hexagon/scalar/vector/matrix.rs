//! V69 byte matrix multiplies. Phase and orientation are compile-time
//! inputs. All coefficient unpacking and arithmetic run in the host leaf.
use super::*;

impl<H: Host> Compiler<'_, H> {
    pub(super) fn matrix_product(&mut self, op: &OpKind) -> Option<()> {
        let K::V6Mpy {
            dst_lo,
            dst_hi,
            src_lo,
            src_hi,
            src2_lo,
            src2_hi,
            horizontal,
            phase,
            acc,
        } = *op
        else {
            return None;
        };
        if phase > 3 {
            return None;
        }
        let terms = crate::smir::ir::ops::v6mpy_terms(horizontal, phase);
        let e = Expr::default();
        let data = self.vector_pair([src_lo, src_hi])?;
        let packed = self.vector_pair([src2_lo, src2_hi])?;
        let old = [
            self.vector_accumulator(dst_lo, acc)?,
            self.vector_accumulator(dst_hi, acc)?,
        ];
        let mut results = [Value::Constant(0); 2];
        for offset in [0u32, 32] {
            // Each word holds three low bytes and three two-bit high
            // fields in byte 3. Sign extend only after assembling 10 bits.
            let coefficients: [Value; 6] = std::array::from_fn(|i| {
                let word = packed[i / 3];
                let j = (i % 3) as u32;
                let lo = lane(&e, word, offset + 8 * j, 8, false);
                let hi = lane(&e, word, offset + 24 + 2 * j, 2, false);
                let raw = e.bin(Or, lo, e.bin(Shl, hi, 8));
                lane(&e, raw, 0, 10, true)
            });
            let mut sums = old.map(|input| lane(&e, input, offset, 32, true));
            for &(vector, byte, coefficient, target) in terms {
                let x = lane(
                    &e,
                    data[usize::from(vector)],
                    offset + 8 * u32::from(byte),
                    8,
                    false,
                );
                let product = e.bin(Mul, x, coefficients[usize::from(coefficient)]);
                let sum = &mut sums[usize::from(target)];
                *sum = e.bin(Add, *sum, product);
            }
            for (dst, sum) in results.iter_mut().zip(sums) {
                let word = e.bin(And, sum, u64::from(u32::MAX));
                *dst = e.bin(Or, *dst, e.bin(Shl, word, u64::from(offset)));
            }
        }
        self.result_pair([dst_lo, dst_hi], e, results)
    }
}
