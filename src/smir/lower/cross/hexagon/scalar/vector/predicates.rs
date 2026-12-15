//! Byte masks are canonical 0x00/0xff in every native Q cell. A
//! comparison replicates the same bit across the whole element. A
//! consuming instruction may nevertheless see a partial element mask.
use super::*;
use crate::smir::ir::types::VecCmpCond;

pub(super) fn blend(e: &Expr, mask: Value, yes: Value, no: Value) -> Value {
    e.bin(Xor, no, e.bin(And, mask, e.bin(Xor, yes, no)))
}

fn compare(e: &Expr, cond: VecCmpCond, bits: u32, left: Value, right: Value) -> Option<Value> {
    let (test, signed) = match cond {
        VecCmpCond::Eq => (Condition::Eq, false),
        VecCmpCond::Gt => (Condition::Sgt, true),
        VecCmpCond::Gtu => (Condition::Ugt, false),
        _ => return None,
    };
    pack(e, bits, |offset| {
        let x = lane(e, left, offset, bits, signed);
        let y = lane(e, right, offset, bits, signed);
        Some(e.negate(e.cmp(test, x, y)))
    })
}

impl<H: Host> Compiler<'_, H> {
    fn mask_input(&mut self, e: &Expr, reg: VReg, negate: bool) -> Option<Value> {
        let mask = Chunk(self.vectors.read(reg, Predicate)?);
        Some(if negate {
            e.bin(Xor, mask, u64::MAX)
        } else {
            mask
        })
    }

    fn set_mask(&mut self, dst: VReg, scalar: VReg, v2: bool) -> Option<()> {
        // V69 HVX p.203. At a length multiple of 128, vsetq produces
        // zero active bytes while vsetq2 activates the complete vector.
        let e = Expr::default();
        let limit = if v2 {
            e.bin(Add, e.bin(And, e.bin(Sub, scalar, 1), 127), 1)
        } else {
            e.bin(And, scalar, 127)
        };
        let start = e.bin(Shl, Value::ChunkIndex, 3);
        let value = pack(&e, 8, |offset| {
            let index = e.bin(Add, start, u64::from(offset / 8));
            Some(e.negate(e.cmp(Condition::Ult, index, limit)))
        })?;
        self.result_vector(dst, Predicate, e, value)
    }

    fn prefix_sum(&mut self, dst: VReg, mask_q: VReg, bits: u32) -> Option<()> {
        // Count all constituent bytes, including those of the current
        // lane. At most 128 bits contribute, so even the byte form fits.
        let q = Chunk(self.vectors.read(mask_q, Predicate)?);
        let e = Expr::default();
        let mut acc = Value::Prefix;
        let value = pack(&e, bits, |offset| {
            for bit in (offset..offset + bits).step_by(8) {
                acc = e.bin(Add, acc, e.bit(q, bit));
            }
            Some(acc)
        })?;
        let output = self.vectors.allocate(Vector)?;
        e.emit_scan(self, &[(output, value)], Some(acc))?;
        self.bind_vector(dst, output)
    }

    pub(super) fn predicate_operation(&mut self, op: &OpKind) -> Option<()> {
        let e = Expr::default();
        let (dst, shape, value) = match *op {
            K::VCmpToQ {
                dst,
                src1,
                src2,
                cond,
                elem,
                lanes,
                accumulate,
            } => {
                let bits = lane_bits(elem, lanes)?;
                let a = Chunk(self.vectors.read(src1, Vector)?);
                let b = Chunk(self.vectors.read(src2, Vector)?);
                let mut value = compare(&e, cond, bits, a, b)?;
                if let Some(op) = accumulate {
                    let binary = match op {
                        VLaneOp::And => And,
                        VLaneOp::Or => Or,
                        VLaneOp::Xor => Xor,
                        _ => return None,
                    };
                    let prior = Chunk(self.vectors.read(dst, Predicate)?);
                    value = e.bin(binary, prior, value);
                }
                (dst, Predicate, value)
            }
            K::VQFromVAndR {
                dst,
                src1,
                src2,
                oracc,
            } => {
                let a = Chunk(self.vectors.read(src1, Vector)?);
                let b = Chunk(self.vectors.read(src2, Vector)?);
                let x = e.bin(And, a, b);
                let mut result = pack(&e, 8, |offset| {
                    let byte = lane(&e, x, offset, 8, false);
                    Some(e.negate(e.cmp(Condition::Ne, byte, 0)))
                })?;
                if oracc {
                    result = e.bin(Or, result, Chunk(self.vectors.read(dst, Predicate)?));
                }
                (dst, Predicate, result)
            }
            K::VMaskZero {
                dst,
                mask_q,
                src,
                negate,
                oracc,
            } => {
                let q = self.mask_input(&e, mask_q, negate)?;
                let mut result = e.bin(And, q, Chunk(self.vectors.read(src, Vector)?));
                if oracc {
                    result = e.bin(Or, result, Chunk(self.vectors.read(dst, Vector)?));
                }
                (dst, Vector, result)
            }
            K::VBlend {
                dst,
                mask_q,
                src_true,
                src_false,
            } => {
                let q = Chunk(self.vectors.read(mask_q, Predicate)?);
                let a = Chunk(self.vectors.read(src_true, Vector)?);
                let b = Chunk(self.vectors.read(src_false, Vector)?);
                (dst, Vector, blend(&e, q, a, b))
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
                let bits = lane_bits(elem, lanes)?;
                let q = self.mask_input(&e, mask_q, negate)?;
                let old = Chunk(self.vectors.read(dst, Vector)?);
                let x = Chunk(self.vectors.read(src, Vector)?);
                // Compute the full-width sum first. Carries may cross a
                // disabled byte into a selected one in the same lane.
                let full = pack(&e, bits, |offset| {
                    let a = lane(&e, old, offset, bits, false);
                    let b = lane(&e, x, offset, bits, false);
                    Some(e.bin(if sub { Sub } else { Add }, a, b))
                })?;
                (dst, Vector, blend(&e, q, full, old))
            }
            K::VShuffEqQ {
                dst,
                src1,
                src2,
                stride,
            } => {
                let m = match stride {
                    1 => 0xff00_ff00_ff00_ff00u64,
                    2 => 0xffff_0000_ffff_0000u64,
                    _ => return None,
                };
                let a = Chunk(self.vectors.read(src1, Predicate)?);
                let b = Chunk(self.vectors.read(src2, Predicate)?);
                (
                    dst,
                    Predicate,
                    blend(&e, m.into(), e.bin(Shl, a, 8 * u64::from(stride)), b),
                )
            }
            K::VSetPredQ { dst, scalar, v2 } => return self.set_mask(dst, scalar, v2),
            K::VPrefixSumQ {
                dst,
                mask_q,
                elem,
                lanes,
            } => return self.prefix_sum(dst, mask_q, lane_bits(elem, lanes)?),
            K::VCarry {
                dst,
                src1,
                src2,
                q_inout,
                sub,
                has_cin,
                cin0,
                has_cout,
                sat,
            } => {
                return self
                    .vector_carry(dst, src1, src2, q_inout, sub, has_cin, cin0, has_cout, sat);
            }
            _ => return None,
        };
        self.result_vector(dst, shape, e, value)
    }
}
