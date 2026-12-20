//! Pack concatenates the selected lanes of Vv and Vu. Narrowing shifts
//! interleave the two sources instead (V69 HVX pp.234–239, 253–259).
use super::*;

fn output_bits(elem: VecElementType) -> Option<u32> {
    match elem {
        VecElementType::I16 => Some(8),
        VecElementType::I32 => Some(16),
        _ => None,
    }
}

enum Count {
    Uniform(Value),
    PerLane(Value),
}

impl<H: Host> Compiler<'_, H> {
    pub(super) fn narrow_operation(&mut self, op: &OpKind) -> Option<()> {
        let e = Expr::default();
        let (dst, result) = match *op {
            K::VPack {
                dst,
                src1,
                src2,
                elem,
                odd,
            } => {
                let bits = match elem {
                    VecElementType::I8 => 8,
                    VecElementType::I16 => 16,
                    _ => return None,
                };
                return self.pack_vector(dst, [src2, src1], bits, odd, None);
            }
            K::VPackSat {
                dst,
                src1,
                src2,
                src_elem,
                to_unsigned,
                src_lanes,
                block_lanes,
            } => {
                if src_lanes != block_lanes {
                    return None;
                }
                lane_bits(src_elem, src_lanes)?;
                return self.pack_vector(
                    dst,
                    [src2, src1],
                    output_bits(src_elem)?,
                    false,
                    Some(!to_unsigned),
                );
            }
            K::VNarrowShiftSat {
                dst,
                src_lo,
                src_hi,
                src_elem,
                ref amount,
                arith,
                round,
                sat,
                set_ovf: false,
            } => {
                let bits = output_bits(src_elem)?;
                let n = match *amount {
                    SrcOperand::Reg(_) => shifts::scalar_count(&e, amount, bits)?,
                    // Unlike register amounts, vround shifts by exactly
                    // the output width and vsat has no shift.
                    SrcOperand::Imm(n) | SrcOperand::Imm64(n) if n == 0 || n == i64::from(bits) => {
                        (n as u64).into()
                    }
                    _ => return None,
                };
                let result = self.narrow_lanes(
                    &e,
                    [src_lo, src_hi],
                    bits,
                    Count::Uniform(n),
                    arith,
                    round,
                    sat,
                )?;
                (dst, result)
            }
            K::VNarrowShiftV {
                dst,
                src_lo,
                src_hi,
                amount,
                src_elem,
                arith,
                round,
            } => {
                let bits = output_bits(src_elem)?;
                if arith != (bits == 16) {
                    return None;
                }
                let counts = Chunk(self.vectors.read(amount, Vector)?);
                let result = self.narrow_lanes(
                    &e,
                    [src_lo, src_hi],
                    bits,
                    Count::PerLane(counts),
                    arith,
                    round,
                    2,
                )?;
                (dst, result)
            }
            K::VSatDW {
                dst,
                src_lo,
                src_hi,
            } => {
                let lo = Chunk(self.vectors.read(src_lo, Vector)?);
                let hi = Chunk(self.vectors.read(src_hi, Vector)?);
                let result = pack(&e, 32, |offset| {
                    let upper = e.bin(Shl, lane(&e, hi, offset, 32, false), 32);
                    let full = e.bin(Or, upper, lane(&e, lo, offset, 32, false));
                    Some(lanes::clamp(&e, full, 32, true))
                })?;
                (dst, result)
            }
            _ => return None,
        };
        self.result_vector(dst, Vector, e, result)
    }

    fn narrow_lanes(
        &mut self,
        e: &Expr,
        sources: [VReg; 2],
        bits: u32,
        count: Count,
        arith: bool,
        round: bool,
        sat: u8,
    ) -> Option<Value> {
        let inputs = [
            Chunk(self.vectors.read(sources[0], Vector)?),
            Chunk(self.vectors.read(sources[1], Vector)?),
        ];
        pack(e, bits, |offset| {
            let side = usize::from(offset & bits != 0);
            let wide_offset = offset & !bits;
            let mut x = lane(e, inputs[side], wide_offset, bits * 2, arith);
            let n = match count {
                Count::Uniform(amount) => amount,
                Count::PerLane(controls) => lane(e, controls, offset, bits.ilog2(), false),
            };
            if round {
                // (1 << n) >> 1 also yields zero when n is zero.
                let bias = e.bin(Shr, e.bin(Shl, 1, n), 1);
                x = e.bin(Add, x, bias);
            }
            let shifted = e.bin(if arith { Sar } else { Shr }, x, n);
            Some(match sat {
                0 => shifted,
                1 | 2 => lanes::clamp(e, shifted, bits, sat == 1),
                _ => return None,
            })
        })
    }

    fn pack_vector(
        &mut self,
        dst: VReg,
        sources: [VReg; 2],
        bits: u32,
        odd: bool,
        signed_result: Option<bool>,
    ) -> Option<()> {
        let lo = self.vectors.read(sources[0], Vector)?;
        let hi = self.vectors.read(sources[1], Vector)?;
        let e = Expr::default();
        // Eight output cells per source. Each consumes two adjacent
        // source cells. Both reads stay in the checked immutable spans.
        let second = e.bit(Value::ChunkIndex, 3);
        let start = e.bin(Shl, e.bin(And, Value::ChunkIndex, 7), 1);
        let cells = [start, e.bin(Add, start, 1)]
            .map(|index| e.select(second, e.indexed(hi, index), e.indexed(lo, index)));
        let result = pack(&e, bits, |offset| {
            let cell = cells[(offset / 32) as usize];
            let pos = (offset % 32) * 2;
            Some(if let Some(signed) = signed_result {
                let wide = lane(&e, cell, pos, 2 * bits, true);
                lanes::clamp(&e, wide, bits, signed)
            } else {
                lane(&e, cell, pos + bits * u32::from(odd), bits, false)
            })
        })?;
        self.result_vector(dst, Vector, e, result)
    }
}
