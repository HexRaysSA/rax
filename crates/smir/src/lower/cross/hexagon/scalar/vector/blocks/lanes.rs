//! Operations on the lanes of one position, and predicates. The mask of a
//! predicate has a byte of 0x00 or 0xff for every bit.
use super::*;
use VLaneOp as L;

fn binary(k: &mut Kernel, op: L, bits: u8, signed: bool, [a, b]: [V; 2]) -> Option<V> {
    Some(match op {
        L::And => k.and(a, b),
        L::AndNot => k.clear(a, b),
        L::Or => k.or(a, b),
        L::OrNot => {
            let b = k.not(b);
            k.or(a, b)
        }
        L::Xor => k.xor(a, b),
        L::Not => k.not(a),
        L::Add => k.add(bits, a, b),
        L::Sub => k.sub(bits, a, b),
        L::Mul => k.mul(bits, a, b),
        L::Min => k.min(bits, signed, a, b),
        L::Max => k.max(bits, signed, a, b),
        L::AddSat => k.add_sat(bits, signed, a, b),
        L::SubSat => k.sub_sat(bits, signed, a, b),
        L::Avg => k.average(bits, signed, false, a, b),
        L::AvgRnd => k.average(bits, signed, true, a, b),
        L::AbsDiff => k.difference(bits, signed, a, b),
        _ => return None,
    })
}

fn unary(k: &mut Kernel, op: u8, bits: u8, signed: bool, a: V) -> Option<V> {
    Some(match op {
        0 => k.not(a),
        1 if signed => k.abs(bits, a),
        2 if signed => {
            // Only the least value is not in range.
            let abs = k.abs(bits, a);
            let greatest = k.fill(bits, (1 << (bits - 1)) - 1);
            k.min(bits, false, abs, greatest)
        }
        3 => k.count_leading(bits, false, a),
        4 => k.count_ones(bits, a),
        5 => k.count_leading(bits, true, a),
        7 => {
            let copies = k.count_leading(bits, true, a);
            let one = k.fill(bits, 1);
            k.add(bits, copies, one)
        }
        _ => return None,
    })
}

impl<H: Host> Compiler<'_, H> {
    fn binary_blocks(
        &mut self,
        dst: VReg,
        src: [VReg; 2],
        elem: VecElementType,
        lanes: u8,
        op: L,
        signed: bool,
    ) -> Option<()> {
        let logical = matches!(op, L::And | L::AndNot | L::Or | L::OrNot | L::Xor | L::Not);
        let (shape, bits) = if elem == VecElementType::I64 && lanes == 2 && logical {
            (Predicate, 64)
        } else {
            (Vector, lane_bits(elem, lanes)? as u8)
        };
        let inputs = [self.line(src[0], shape)?, self.line(src[1], shape)?];
        if inputs[0] == inputs[1] && matches!(op, L::Or | L::And) {
            // A copy only names the same line again.
            return None;
        }
        self.vertical(inputs, [(dst, shape)], |k, [a, b]| {
            Some([binary(k, op, bits, signed, [a, b])?])
        })
    }

    fn conditional_move(
        &mut self,
        dst: [Option<VReg>; 2],
        src: [VReg; 2],
        pred: VReg,
        negate: bool,
    ) -> Option<()> {
        let e = Expr::default();
        let bit = e.bin(And, pred, 1);
        let mask = if negate {
            e.bin(Sub, bit, 1)
        } else {
            e.negate(bit)
        };
        let [mask] = self.scalars(e, [mask])?;
        let low = dst[0]?;
        let choose = |k: &mut Kernel, new, old| {
            let mask = k.splat(64, mask);
            k.select(mask, new, old)
        };
        if let Some(high) = dst[1] {
            if high == low {
                return None;
            }
            let inputs = [
                self.vector(low)?,
                self.vector(src[0])?,
                self.vector(high)?,
                self.vector(src[1])?,
            ];
            self.vertical(
                inputs,
                [(low, Vector), (high, Vector)],
                |k, [old_low, new_low, old_high, new_high]| {
                    Some([choose(k, new_low, old_low), choose(k, new_high, old_high)])
                },
            )
        } else {
            let inputs = [self.vector(low)?, self.vector(src[0])?];
            self.vertical(inputs, [(low, Vector)], |k, [old, new]| {
                Some([choose(k, new, old)])
            })
        }
    }

    fn broadcast(&mut self, dst: VReg, scalar: VReg, bits: u8) -> Option<()> {
        let [scalar] = self.scalars(Expr::default(), [scalar.into()])?;
        self.vertical([], [(dst, Vector)], |k, []| Some([k.splat(bits, scalar)]))?;
        let cell = self.vector(dst)?;
        self.vectors.mark_uniform(cell);
        Some(())
    }

    fn carry_blocks(
        &mut self,
        dst: VReg,
        src: [VReg; 2],
        q: VReg,
        sub: bool,
        has_cin: bool,
    ) -> Option<()> {
        let inputs = [self.vector(src[0])?, self.vector(src[1])?];
        // Without a carry input a subtraction adds one and nothing else does.
        let carry = if has_cin {
            Some(self.line(q, Predicate)?)
        } else {
            None
        };
        let results = [(dst, Vector), (q, Predicate)];
        self.vertical(
            [inputs[0], inputs[1], carry.unwrap_or(inputs[0])],
            results,
            |k, [a, b, q]| {
                let b = if sub { k.not(b) } else { b };
                // All bits of a lane with a carry are set. That is minus one.
                let input = if carry.is_some() {
                    let first = k.shl(32, q, 31);
                    k.shr(32, true, first, 31)
                } else {
                    k.fill(8, if sub { 0xff } else { 0 })
                };
                let sum = k.add(32, a, b);
                let sum = k.sub(32, sum, input);
                let (both, either) = (k.and(a, b), k.or(a, b));
                let passed = k.clear(either, sum);
                let output = k.or(both, passed);
                Some([sum, k.shr(32, true, output, 31)])
            },
        )
    }

    /// The first `limit` bytes of a predicate.
    fn prefix_mask(&mut self, dst: VReg, scalar: VReg, v2: bool) -> Option<()> {
        let e = Expr::default();
        let limit = if v2 {
            e.bin(Add, e.bin(And, e.bin(Sub, scalar, 1), 127), 1)
        } else {
            e.bin(And, scalar, 127)
        };
        let [limit] = self.scalars(e, [limit])?;
        let mut kernel = Kernel::new(self.host.vector_machine()?, false);
        let span = self.vectors.allocate(Predicate)?;
        let limit = kernel.splat(8, limit);
        for block in 0..BLOCKS {
            let positions = std::array::from_fn(|index| (16 * block + index) as u8);
            let positions = kernel.table(positions);
            let mask = kernel.greater(8, false, limit, positions);
            kernel.store(cell(span)?, block, mask);
        }
        self.finish_blocks(kernel, [(dst, span)])
    }

    /// Number of set predicate bits up to the end of every lane.
    pub(super) fn prefix_sum_blocks(&mut self, dst: VReg, mask: VReg, bits: u8) -> Option<()> {
        let mask = self.line(mask, Predicate)?;
        let bytes = bits / 8;
        let mut previous = None;
        self.crossing([dst], |k, block| {
            let set = k.load(mask, block);
            let mut sums = k.negate(8, set);
            for width in [8, 16] {
                if width < bits {
                    sums = k.pair_sums(width, false, sums);
                }
            }
            let zero = k.fill(8, 0);
            for distance in [1, 2, 4, 8] {
                if distance >= bytes {
                    let lower = k.extract(zero, sums, 16 - distance);
                    sums = k.add(bits, sums, lower);
                }
            }
            if let Some(previous) = previous {
                let last = k.table(std::array::from_fn(|n| 16 - bytes + n as u8 % bytes));
                let total = k.shuffle(previous, last);
                sums = k.add(bits, sums, total);
            }
            previous = Some(sums);
            Some([sums])
        })
    }

    pub(super) fn lane_blocks(&mut self, op: &OpKind) -> Option<()> {
        match *op {
            K::VCondMove {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                pred,
                negate,
            } => {
                if !matches!(
                    pred,
                    VReg::Arch(ArchReg::Hexagon(HexagonReg::P(0..=3)))
                        | VReg::Virtual(_)
                        | VReg::Imm(_)
                ) {
                    return None;
                }
                self.conditional_move([Some(dst_lo), dst_hi], [src_lo, src_hi], pred, negate)
            }
            K::VBroadcast {
                dst,
                scalar,
                elem,
                lanes,
            } => self.broadcast(dst, scalar, lane_bits(elem, lanes)? as u8),
            K::VLane {
                dst,
                src1,
                src2,
                elem,
                lanes,
                op,
                signed,
                set_ovf: false,
            } => self.binary_blocks(dst, [src1, src2], elem, lanes, op, signed),
            K::VAdd {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => self.binary_blocks(dst, [src1, src2], elem, lanes, L::Add, false),
            K::VSub {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => self.binary_blocks(dst, [src1, src2], elem, lanes, L::Sub, false),
            K::VMul {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => self.binary_blocks(dst, [src1, src2], elem, lanes, L::Mul, false),
            K::VMax {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => self.binary_blocks(dst, [src1, src2], elem, lanes, L::Max, false),
            K::VMin {
                dst,
                src1,
                src2,
                elem,
                lanes,
                signed,
            } => self.binary_blocks(dst, [src1, src2], elem, lanes, L::Min, signed),
            K::VNavg {
                dst,
                src1,
                src2,
                elem,
                lanes,
                signed,
            } => {
                let bits = lane_bits(elem, lanes)? as u8;
                let inputs = [self.vector(src1)?, self.vector(src2)?];
                self.vertical(inputs, [(dst, Vector)], |k, [a, b]| {
                    Some([k.halving_sub(bits, signed, a, b)])
                })
            }
            K::VLaneUnary {
                dst,
                src,
                elem,
                lanes,
                op,
                signed,
            } => {
                let bits = lane_bits(elem, lanes)? as u8;
                let inputs = [self.vector(src)?];
                self.vertical(inputs, [(dst, Vector)], |k, [a]| {
                    Some([unary(k, op, bits, signed, a)?])
                })
            }
            K::VAddSubMixedSat {
                dst,
                src1,
                src2,
                sub,
            } => {
                let inputs = [self.vector(src1)?, self.vector(src2)?];
                self.vertical(inputs, [(dst, Vector)], |k, [a, b]| {
                    // One of the two parts of the signed term is zero.
                    let zero = k.fill(8, 0);
                    let negative = k.greater(8, true, zero, b);
                    let size = k.abs(8, b);
                    let (below, above) = (k.and(size, negative), k.clear(size, negative));
                    let (more, less) = if sub { (below, above) } else { (above, below) };
                    let raised = k.add_sat(8, false, a, more);
                    Some([k.sub_sat(8, false, raised, less)])
                })
            }
            K::VSatDW {
                dst,
                src_lo,
                src_hi,
            } => {
                let inputs = [self.vector(src_lo)?, self.vector(src_hi)?];
                self.vertical(inputs, [(dst, Vector)], |k, [low, high]| {
                    let sign = k.shr(32, true, low, 31);
                    let fits = k.equal(32, high, sign);
                    let sign = k.shr(32, true, high, 31);
                    let greatest = k.fill(32, 0x7fff_ffff);
                    let limit = k.xor(sign, greatest);
                    Some([k.select(fits, low, limit)])
                })
            }
            _ => self.predicate_blocks(op),
        }
    }

    fn predicate_blocks(&mut self, op: &OpKind) -> Option<()> {
        match *op {
            K::VCmpToQ {
                dst,
                src1,
                src2,
                cond,
                elem,
                lanes,
                accumulate,
            } => {
                let bits = lane_bits(elem, lanes)? as u8;
                let inputs = [self.vector(src1)?, self.vector(src2)?];
                let old = match accumulate {
                    Some(L::And | L::Or | L::Xor) => self.line(dst, Predicate)?,
                    Some(_) => return None,
                    None => inputs[0],
                };
                self.vertical(
                    [inputs[0], inputs[1], old],
                    [(dst, Predicate)],
                    |k, [a, b, old]| {
                        let mask = match cond {
                            VecCmpCond::Eq => k.equal(bits, a, b),
                            VecCmpCond::Gt => k.greater(bits, true, a, b),
                            VecCmpCond::Gtu => k.greater(bits, false, a, b),
                            _ => return None,
                        };
                        Some([match accumulate {
                            Some(op) => binary(k, op, 64, false, [old, mask])?,
                            None => mask,
                        }])
                    },
                )
            }
            K::VQFromVAndR {
                dst,
                src1,
                src2,
                oracc,
            } => {
                let inputs = [self.vector(src1)?, self.vector(src2)?];
                let old = if oracc {
                    self.line(dst, Predicate)?
                } else {
                    inputs[0]
                };
                self.vertical(
                    [inputs[0], inputs[1], old],
                    [(dst, Predicate)],
                    |k, [a, b, old]| {
                        let common = k.and(a, b);
                        let clear = k.is_zero(8, common);
                        let mask = k.not(clear);
                        Some([if oracc { k.or(mask, old) } else { mask }])
                    },
                )
            }
            K::VMaskZero {
                dst,
                mask_q,
                src,
                negate,
                oracc,
            } => {
                let inputs = [self.line(mask_q, Predicate)?, self.vector(src)?];
                let old = if oracc { self.vector(dst)? } else { inputs[1] };
                self.vertical(
                    [inputs[0], inputs[1], old],
                    [(dst, Vector)],
                    |k, [mask, value, old]| {
                        let kept = if negate {
                            k.clear(value, mask)
                        } else {
                            k.and(value, mask)
                        };
                        Some([if oracc { k.or(kept, old) } else { kept }])
                    },
                )
            }
            K::VBlend {
                dst,
                mask_q,
                src_true,
                src_false,
            } => {
                let inputs = [
                    self.line(mask_q, Predicate)?,
                    self.vector(src_true)?,
                    self.vector(src_false)?,
                ];
                self.vertical(inputs, [(dst, Vector)], |k, [mask, yes, no]| {
                    Some([k.select(mask, yes, no)])
                })
            }
            K::VLaneCond {
                dst,
                src,
                mask_q,
                elem,
                lanes,
                sub,
                negate,
            } => {
                let bits = lane_bits(elem, lanes)? as u8;
                let inputs = [
                    self.line(mask_q, Predicate)?,
                    self.vector(dst)?,
                    self.vector(src)?,
                ];
                self.vertical(inputs, [(dst, Vector)], |k, [mask, old, value]| {
                    // Carries can cross a byte that keeps its old value.
                    let full = if sub {
                        k.sub(bits, old, value)
                    } else {
                        k.add(bits, old, value)
                    };
                    Some([if negate {
                        k.select(mask, old, full)
                    } else {
                        k.select(mask, full, old)
                    }])
                })
            }
            K::VShuffEqQ {
                dst,
                src1,
                src2,
                stride: stride @ 1..=2,
            } => {
                let inputs = [self.line(src1, Predicate)?, self.line(src2, Predicate)?];
                self.vertical(inputs, [(dst, Predicate)], |k, [a, b]| {
                    Some([k.merge(8 * stride, b, a)])
                })
            }
            K::VSetPredQ { dst, scalar, v2 } => self.prefix_mask(dst, scalar, v2),
            K::VCarry {
                dst,
                src1,
                src2,
                q_inout,
                sub,
                has_cin,
                cin0,
                has_cout: true,
                sat: false,
            } if cin0 == (sub && !has_cin) => {
                self.carry_blocks(dst, [src1, src2], q_inout, sub, has_cin)
            }
            K::VCarry {
                dst,
                src1,
                src2,
                q_inout,
                sub: false,
                has_cin: true,
                cin0: false,
                has_cout: false,
                sat: true,
            } => {
                let inputs = [
                    self.vector(src1)?,
                    self.vector(src2)?,
                    self.line(q_inout, Predicate)?,
                ];
                self.vertical(inputs, [(dst, Vector)], |k, [a, b, q]| {
                    let first = k.shl(32, q, 31);
                    let carry = k.shr(32, true, first, 31);
                    let sum = k.add(32, a, b);
                    let sum = k.sub(32, sum, carry);
                    // Only terms of the same sign can exceed the range, and
                    // then the sum has the other sign.
                    let (terms, changed) = (k.xor(a, b), k.xor(a, sum));
                    let exceeds = k.clear(changed, terms);
                    let exceeds = k.shr(32, true, exceeds, 31);
                    let sign = k.shr(32, true, a, 31);
                    let greatest = k.fill(32, 0x7fff_ffff);
                    let limit = k.xor(sign, greatest);
                    Some([k.select(exceeds, limit, sum)])
                })
            }
            _ => None,
        }
    }
}
