//! SIMD/vector op execution

mod arithmetic;

use crate::context::{ExitReason, SmirContext, VecValue};
use crate::interpret::*;
use rax_smir::ir::memory::{MemoryError, SmirMemory};
use rax_smir::ir::ops::{OpKind, SmirOp, X86OpHint};

impl SmirInterpreter {
    pub(crate) fn execute_op_simd(
        &self,
        ctx: &mut SmirContext,
        memory: &mut dyn SmirMemory,
        op: &SmirOp,
    ) -> Result<(), MemoryError> {
        let x86_hint = op.x86_hint;
        match &op.kind {
            OpKind::ArmSimdSaturating(operation) => {
                Self::execute_arm_simd_saturating(ctx, operation, op.guest_pc)
            }
            OpKind::ArmSimdLong(operation) => {
                Self::execute_arm_simd_long(ctx, operation, op.guest_pc)
            }
            OpKind::ArmSimdNarrow(operation) => {
                Self::execute_arm_simd_narrow(ctx, operation, op.guest_pc)
            }
            // ==================================================================
            // SIMD / VECTOR (simplified)
            // ==================================================================
            OpKind::VAdd {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => {
                let old = Self::legacy_xmm_snapshot(ctx, *dst, op.x86_hint);
                match elem {
                    VecElementType::F32 => {
                        self.vec_binary_op_f32(ctx, *dst, *src1, *src2, *lanes, |a, b| a + b);
                    }
                    VecElementType::F64 => {
                        self.vec_binary_op_f64(ctx, *dst, *src1, *src2, *lanes, |a, b| a + b);
                    }
                    _ => {
                        self.vec_binary_op(ctx, *dst, *src1, *src2, *elem, *lanes, |a, b| {
                            a.wrapping_add(b)
                        });
                    }
                }
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
            }

            OpKind::VSub {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => {
                let old = Self::legacy_xmm_snapshot(ctx, *dst, op.x86_hint);
                match elem {
                    VecElementType::F32 => {
                        self.vec_binary_op_f32(ctx, *dst, *src1, *src2, *lanes, |a, b| a - b);
                    }
                    VecElementType::F64 => {
                        self.vec_binary_op_f64(ctx, *dst, *src1, *src2, *lanes, |a, b| a - b);
                    }
                    _ => {
                        self.vec_binary_op(ctx, *dst, *src1, *src2, *elem, *lanes, |a, b| {
                            a.wrapping_sub(b)
                        });
                    }
                }
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
            }

            OpKind::VMax {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => {
                let old = Self::legacy_xmm_snapshot(ctx, *dst, op.x86_hint);
                match elem {
                    // VMax is architectural vector FMAX: NaN-PROPAGATING (a lone
                    // quiet NaN wins), distinct from the numeric VFMinMaxNm. Rust's
                    // `a.max(b)` is numeric (drops a lone NaN), so propagate
                    // explicitly. (#159)
                    VecElementType::F32 => {
                        self.vec_binary_op_f32(ctx, *dst, *src1, *src2, *lanes, |a, b| {
                            if a.is_nan() {
                                a
                            } else if b.is_nan() {
                                b
                            } else {
                                a.max(b)
                            }
                        });
                    }
                    VecElementType::F64 => {
                        self.vec_binary_op_f64(ctx, *dst, *src1, *src2, *lanes, |a, b| {
                            if a.is_nan() {
                                a
                            } else if b.is_nan() {
                                b
                            } else {
                                a.max(b)
                            }
                        });
                    }
                    _ => {
                        self.vec_binary_op(ctx, *dst, *src1, *src2, *elem, *lanes, |a, b| a.max(b));
                    }
                }
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
            }

            OpKind::VX86MinMax {
                dst,
                src1,
                src2,
                elem,
                lanes,
                min,
            } => {
                let old = Self::legacy_xmm_snapshot(ctx, *dst, op.x86_hint);
                match elem {
                    VecElementType::F32 => {
                        self.vec_binary_op_f32(ctx, *dst, *src1, *src2, *lanes, |a, b| {
                            if (*min && a < b) || (!*min && a > b) {
                                a
                            } else {
                                b
                            }
                        });
                    }
                    VecElementType::F64 => {
                        self.vec_binary_op_f64(ctx, *dst, *src1, *src2, *lanes, |a, b| {
                            if (*min && a < b) || (!*min && a > b) {
                                a
                            } else {
                                b
                            }
                        });
                    }
                    _ => {
                        ctx.request_exit(ExitReason::Undefined {
                            addr: ctx.pc,
                            opcode: 0,
                        });
                    }
                }
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
            }

            OpKind::VAddSubSat {
                dst,
                src1,
                src2,
                elem,
                lanes,
                subtract,
                signed,
            } => {
                let old = Self::legacy_xmm_snapshot(ctx, *dst, op.x86_hint);
                let lhs = Self::read_vec(ctx, *src1);
                let rhs = Self::read_vec(ctx, *src2);
                let bits = elem.bytes() * 8;
                let mask = if bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
                let mut result = [0u64; 16];
                for lane in 0..*lanes {
                    let a = Self::get_lane(&lhs, lane, bits);
                    let b = Self::get_lane(&rhs, lane, bits);
                    let value = if *signed {
                        let shift = 64 - bits;
                        let a = ((a << shift) as i64 >> shift) as i128;
                        let b = ((b << shift) as i64 >> shift) as i128;
                        let raw = if *subtract { a - b } else { a + b };
                        let min = -(1i128 << (bits - 1));
                        let max = (1i128 << (bits - 1)) - 1;
                        raw.clamp(min, max) as u64 & mask
                    } else if *subtract {
                        a.saturating_sub(b)
                    } else {
                        (u128::from(a) + u128::from(b)).min(u128::from(mask)) as u64
                    };
                    Self::set_lane(&mut result, lane, bits, value);
                }
                Self::write_vec(ctx, *dst, result);
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
            }

            OpKind::VMul {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => {
                let old = Self::legacy_xmm_snapshot(ctx, *dst, op.x86_hint);
                match elem {
                    VecElementType::F32 => {
                        self.vec_binary_op_f32(ctx, *dst, *src1, *src2, *lanes, |a, b| a * b);
                    }
                    VecElementType::F64 => {
                        self.vec_binary_op_f64(ctx, *dst, *src1, *src2, *lanes, |a, b| a * b);
                    }
                    _ => {
                        self.vec_binary_op(ctx, *dst, *src1, *src2, *elem, *lanes, |a, b| {
                            a.wrapping_mul(b)
                        });
                    }
                }
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
            }

            OpKind::VDiv {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => {
                let old = Self::legacy_xmm_snapshot(ctx, *dst, op.x86_hint);
                match elem {
                    VecElementType::F32 => {
                        self.vec_binary_op_f32(ctx, *dst, *src1, *src2, *lanes, |a, b| a / b);
                    }
                    VecElementType::F64 => {
                        self.vec_binary_op_f64(ctx, *dst, *src1, *src2, *lanes, |a, b| a / b);
                    }
                    _ => {
                        // Integer vector divide is not a NEON op; guard against
                        // division-by-zero in case a malformed op reaches here.
                        self.vec_binary_op(ctx, *dst, *src1, *src2, *elem, *lanes, |a, b| {
                            if b == 0 { 0 } else { a.wrapping_div(b) }
                        });
                    }
                }
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
            }

            OpKind::VReduce {
                dst,
                src,
                elem,
                lanes,
                op,
            } => {
                let a = Self::read_vec(ctx, *src);
                let bits = elem.bytes() * 8;
                let mask = if bits >= 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
                let lane = |i: u8| Self::get_lane(&a, i, bits) & mask;
                let sext = |v: u64| {
                    let shift = 64 - bits;
                    ((v << shift) as i64) >> shift
                };
                let n = *lanes;
                let value = match op {
                    VecReduceOp::Add => {
                        let mut acc = 0u64;
                        for i in 0..n {
                            acc = acc.wrapping_add(lane(i));
                        }
                        acc & mask
                    }
                    VecReduceOp::SMax => {
                        let mut acc = sext(lane(0));
                        for i in 1..n {
                            acc = acc.max(sext(lane(i)));
                        }
                        acc as u64 & mask
                    }
                    VecReduceOp::SMin => {
                        let mut acc = sext(lane(0));
                        for i in 1..n {
                            acc = acc.min(sext(lane(i)));
                        }
                        acc as u64 & mask
                    }
                    VecReduceOp::UMax => {
                        let mut acc = lane(0);
                        for i in 1..n {
                            acc = acc.max(lane(i));
                        }
                        acc
                    }
                    VecReduceOp::UMin => {
                        let mut acc = lane(0);
                        for i in 1..n {
                            acc = acc.min(lane(i));
                        }
                        acc
                    }
                    // FP reductions. NaN-quiet (FMaxNm/FMinNm) use Rust min/max
                    // (maxNum/minNum); NaN-propagating (FMax/FMin) yield NaN if
                    // any lane is NaN.
                    VecReduceOp::FMax
                    | VecReduceOp::FMin
                    | VecReduceOp::FMaxNm
                    | VecReduceOp::FMinNm => {
                        let nm = matches!(op, VecReduceOp::FMaxNm | VecReduceOp::FMinNm);
                        let is_min = matches!(op, VecReduceOp::FMin | VecReduceOp::FMinNm);
                        if bits == 32 {
                            let lf = |i: u8| f32::from_bits(Self::get_lane(&a, i, 32) as u32);
                            let mut acc = lf(0);
                            for i in 1..n {
                                let x = lf(i);
                                acc = if !nm && (acc.is_nan() || x.is_nan()) {
                                    f32::NAN
                                } else if is_min {
                                    acc.min(x)
                                } else {
                                    acc.max(x)
                                };
                            }
                            acc.to_bits() as u64
                        } else {
                            let lf = |i: u8| f64::from_bits(Self::get_lane(&a, i, 64));
                            let mut acc = lf(0);
                            for i in 1..n {
                                let x = lf(i);
                                acc = if !nm && (acc.is_nan() || x.is_nan()) {
                                    f64::NAN
                                } else if is_min {
                                    acc.min(x)
                                } else {
                                    acc.max(x)
                                };
                            }
                            acc.to_bits()
                        }
                    }
                    // Widening add: sum sign/zero-extended lanes; result is 2x
                    // the element width.
                    VecReduceOp::SAddLong => {
                        let mut acc = 0i128;
                        for i in 0..n {
                            acc += i128::from(sext(lane(i)));
                        }
                        acc as u64
                    }
                    VecReduceOp::UAddLong => {
                        let mut acc = 0u128;
                        for i in 0..n {
                            acc += u128::from(lane(i));
                        }
                        acc as u64
                    }
                };
                // Widening reductions write a result 2x the element width.
                let result_bits = if matches!(op, VecReduceOp::SAddLong | VecReduceOp::UAddLong) {
                    (bits * 2).min(64)
                } else {
                    bits
                };
                let rmask = if result_bits >= 64 {
                    u64::MAX
                } else {
                    (1u64 << result_bits) - 1
                };
                let mut result = [0u64; 16];
                Self::set_lane(&mut result, 0, result_bits, value & rmask);
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VFMinMaxNm {
                dst,
                src1,
                src2,
                elem,
                lanes,
                min,
            } => {
                // IEEE maxNum/minNum: Rust f32/f64 max/min return the numeric
                // operand when one is NaN, matching FMAXNM/FMINNM.
                match elem {
                    VecElementType::F32 => {
                        self.vec_binary_op_f32(ctx, *dst, *src1, *src2, *lanes, |a, b| {
                            if *min { a.min(b) } else { a.max(b) }
                        });
                    }
                    VecElementType::F64 => {
                        self.vec_binary_op_f64(ctx, *dst, *src1, *src2, *lanes, |a, b| {
                            if *min { a.min(b) } else { a.max(b) }
                        });
                    }
                    _ => {
                        // FMAXNM/FMINNM are FP-only; ignore otherwise.
                    }
                }
            }

            OpKind::VPermute2 {
                dst,
                src1,
                src2,
                elem,
                lanes,
                kind,
            } => {
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                let bits = elem.bytes() * 8;
                let n = *lanes as usize;
                let half = n / 2;
                let geta = |i: usize| Self::get_lane(&a, i as u8, bits);
                let getb = |i: usize| Self::get_lane(&b, i as u8, bits);
                let mut result = [0u64; 16];
                for d in 0..n {
                    let v = match kind {
                        VecPermuteKind::Zip1 => {
                            if d % 2 == 0 {
                                geta(d / 2)
                            } else {
                                getb(d / 2)
                            }
                        }
                        VecPermuteKind::Zip2 => {
                            if d % 2 == 0 {
                                geta(half + d / 2)
                            } else {
                                getb(half + d / 2)
                            }
                        }
                        VecPermuteKind::Uzp1 => {
                            let idx = 2 * d;
                            if idx < n { geta(idx) } else { getb(idx - n) }
                        }
                        VecPermuteKind::Uzp2 => {
                            let idx = 2 * d + 1;
                            if idx < n { geta(idx) } else { getb(idx - n) }
                        }
                        VecPermuteKind::Trn1 => {
                            if d % 2 == 0 {
                                geta(d)
                            } else {
                                getb(d - 1)
                            }
                        }
                        VecPermuteKind::Trn2 => {
                            if d % 2 == 0 {
                                geta(d + 1)
                            } else {
                                getb(d)
                            }
                        }
                    };
                    Self::set_lane(&mut result, d as u8, bits, v);
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VTableLookup {
                dst,
                table,
                num_tables,
                index,
                lanes,
                is_tbx,
            } => {
                // Build the byte table from `num_tables` consecutive registers
                // (table, table+1, ... mod 32).
                let base = match table {
                    VReg::Arch(ArchReg::Arm(ArmReg::V(n))) => u32::from(*n),
                    _ => 0,
                };
                let mut tbl = [0u8; 64];
                for t in 0..u32::from(*num_tables) {
                    let reg = VReg::Arch(ArchReg::Arm(ArmReg::V(((base + t) % 32) as u8)));
                    let rv = Self::read_vec(ctx, reg);
                    for byte in 0..16u8 {
                        tbl[(t * 16 + u32::from(byte)) as usize] =
                            Self::get_lane(&rv, byte, 8) as u8;
                    }
                }
                let table_size = usize::from(*num_tables) * 16;
                let idx_v = Self::read_vec(ctx, *index);
                let mut out = [0u8; 16];
                if *is_tbx {
                    let cur = Self::read_vec(ctx, *dst);
                    for byte in 0..16u8 {
                        out[byte as usize] = Self::get_lane(&cur, byte, 8) as u8;
                    }
                }
                let n = *lanes as usize;
                for byte in 0..n {
                    let idx = Self::get_lane(&idx_v, byte as u8, 8) as usize;
                    if idx < table_size {
                        out[byte] = tbl[idx];
                    } else if !*is_tbx {
                        out[byte] = 0;
                    }
                }
                // Q==0 (8 lanes) zeroes the upper 64 bits.
                if n == 8 {
                    for byte in &mut out[8..16] {
                        *byte = 0;
                    }
                }
                let mut result = [0u64; 16];
                for byte in 0..16u8 {
                    Self::set_lane(&mut result, byte, 8, u64::from(out[byte as usize]));
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VAnd {
                dst,
                src1,
                src2,
                width,
            } => {
                let old = Self::legacy_xmm_snapshot(ctx, *dst, op.x86_hint);
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                let mut result = [0u64; 16];
                let word_count = (width.bytes() / 8) as usize;
                for i in 0..word_count {
                    result[i] = a[i] & b[i];
                }
                Self::write_vec(ctx, *dst, result);
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
            }

            OpKind::VAndNot {
                dst,
                src1,
                src2,
                width,
            } => {
                let old = Self::legacy_xmm_snapshot(ctx, *dst, op.x86_hint);
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                let mut result = [0u64; 16];
                let word_count = (width.bytes() / 8) as usize;
                for i in 0..word_count {
                    result[i] = !a[i] & b[i];
                }
                Self::write_vec(ctx, *dst, result);
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
            }

            OpKind::VOr {
                dst,
                src1,
                src2,
                width,
            } => {
                let old = Self::legacy_xmm_snapshot(ctx, *dst, op.x86_hint);
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                let mut result = [0u64; 16];
                let word_count = (width.bytes() / 8) as usize;
                for i in 0..word_count {
                    result[i] = a[i] | b[i];
                }
                Self::write_vec(ctx, *dst, result);
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
            }

            OpKind::VXor {
                dst,
                src1,
                src2,
                width,
            } => {
                let old = Self::legacy_xmm_snapshot(ctx, *dst, op.x86_hint);
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                let mut result = [0u64; 16];
                let word_count = (width.bytes() / 8) as usize;
                for i in 0..word_count {
                    result[i] = a[i] ^ b[i];
                }
                Self::write_vec(ctx, *dst, result);
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
            }

            OpKind::VBitSelect {
                dst,
                mask,
                src_true,
                src_false,
                width,
            } => {
                let m = Self::read_vec(ctx, *mask);
                let t = Self::read_vec(ctx, *src_true);
                let f = Self::read_vec(ctx, *src_false);
                let mut result = [0u64; 16];
                let word_count = (width.bytes() / 8) as usize;
                for i in 0..word_count {
                    result[i] = (t[i] & m[i]) | (f[i] & !m[i]);
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VLane {
                dst,
                src1,
                src2,
                elem,
                lanes,
                op,
                signed,
                set_ovf,
            } => {
                let old = Self::legacy_xmm_snapshot(ctx, *dst, x86_hint);
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                let elem_bits = elem.bytes() * 8;
                let mut result = [0u64; 16];
                let mut ovf = false;
                for lane in 0..*lanes {
                    let av = Self::get_lane(&a, lane, elem_bits);
                    let bv = Self::get_lane(&b, lane, elem_bits);
                    let rv = Self::apply_lane_op(*op, av, bv, elem_bits, *signed);
                    if *set_ovf {
                        ovf |= Self::lane_sat_clamped(*op, av, bv, elem_bits, *signed);
                    }
                    Self::set_lane(&mut result, lane, elem_bits, rv);
                }
                Self::write_vec(ctx, *dst, result);
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
                if *set_ovf && ovf {
                    Self::set_hex_ovf(ctx);
                }
            }

            OpKind::VWidenMul {
                dst_lo,
                dst_hi,
                src1,
                src2,
                src_elem,
                signed1,
                signed2,
                acc,
            } => {
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                let nbits = src_elem.bytes() * 8;
                let wbits = nbits * 2;
                let wide_lanes = (1024 / nbits as usize) / 2; // wide lanes per output vector
                let mut lo = if *acc {
                    Self::read_vec(ctx, *dst_lo)
                } else {
                    [0u64; 16]
                };
                let mut hi = if *acc {
                    Self::read_vec(ctx, *dst_hi)
                } else {
                    [0u64; 16]
                };
                // Sign- or zero-extend an `nbits` zero-extended lane value to i64.
                let ext = |v: u64, signed: bool| -> i64 {
                    if signed {
                        let shift = 64 - nbits;
                        ((v << shift) as i64) >> shift
                    } else {
                        v as i64
                    }
                };
                for i in 0..wide_lanes {
                    let even = i as u8 * 2;
                    let odd = even + 1;
                    let pe = ext(Self::get_lane(&a, even, nbits), *signed1)
                        .wrapping_mul(ext(Self::get_lane(&b, even, nbits), *signed2));
                    let po = ext(Self::get_lane(&a, odd, nbits), *signed1)
                        .wrapping_mul(ext(Self::get_lane(&b, odd, nbits), *signed2));
                    let ae = if *acc {
                        Self::get_lane(&lo, i as u8, wbits) as i64
                    } else {
                        0
                    };
                    let ao = if *acc {
                        Self::get_lane(&hi, i as u8, wbits) as i64
                    } else {
                        0
                    };
                    Self::set_lane(&mut lo, i as u8, wbits, ae.wrapping_add(pe) as u64);
                    Self::set_lane(&mut hi, i as u8, wbits, ao.wrapping_add(po) as u64);
                }
                Self::write_vec(ctx, *dst_lo, lo);
                Self::write_vec(ctx, *dst_hi, hi);
            }

            OpKind::VWidenAddSub {
                dst_lo,
                dst_hi,
                src1,
                src2,
                src_elem,
                signed1,
                signed2,
                sub,
                acc,
            } => {
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                let nbits = src_elem.bytes() * 8;
                let wbits = nbits * 2;
                let wide_lanes = (1024 / nbits as usize) / 2; // wide lanes per output vector
                let mut lo = if *acc {
                    Self::read_vec(ctx, *dst_lo)
                } else {
                    [0u64; 16]
                };
                let mut hi = if *acc {
                    Self::read_vec(ctx, *dst_hi)
                } else {
                    [0u64; 16]
                };
                // Sign- or zero-extend an `nbits` zero-extended lane value to i64.
                let ext = |v: u64, signed: bool| -> i64 {
                    if signed {
                        let shift = 64 - nbits;
                        ((v << shift) as i64) >> shift
                    } else {
                        v as i64
                    }
                };
                let combine = |x: i64, y: i64| -> i64 {
                    if *sub {
                        x.wrapping_sub(y)
                    } else {
                        x.wrapping_add(y)
                    }
                };
                for i in 0..wide_lanes {
                    let even = i as u8 * 2;
                    let odd = even + 1;
                    let re = combine(
                        ext(Self::get_lane(&a, even, nbits), *signed1),
                        ext(Self::get_lane(&b, even, nbits), *signed2),
                    );
                    let ro = combine(
                        ext(Self::get_lane(&a, odd, nbits), *signed1),
                        ext(Self::get_lane(&b, odd, nbits), *signed2),
                    );
                    let ae = if *acc {
                        // sign-extend the existing wide lane so accumulate wraps signed
                        let v = Self::get_lane(&lo, i as u8, wbits);
                        let s = 64 - wbits;
                        ((v << s) as i64) >> s
                    } else {
                        0
                    };
                    let ao = if *acc {
                        let v = Self::get_lane(&hi, i as u8, wbits);
                        let s = 64 - wbits;
                        ((v << s) as i64) >> s
                    } else {
                        0
                    };
                    Self::set_lane(&mut lo, i as u8, wbits, ae.wrapping_add(re) as u64);
                    Self::set_lane(&mut hi, i as u8, wbits, ao.wrapping_add(ro) as u64);
                }
                Self::write_vec(ctx, *dst_lo, lo);
                Self::write_vec(ctx, *dst_hi, hi);
            }

            OpKind::VLaneUnary {
                dst,
                src,
                elem,
                lanes,
                op,
                signed,
            } => {
                let a = Self::read_vec(ctx, *src);
                let elem_bits = elem.bytes() * 8;
                let mask: u64 = if elem_bits >= 64 {
                    u64::MAX
                } else {
                    (1u64 << elem_bits) - 1
                };
                // Sign-extend a zero-extended `elem_bits` lane value to i64.
                let sx = |v: u64| -> i64 {
                    if elem_bits >= 64 {
                        v as i64
                    } else {
                        let shift = 64 - elem_bits;
                        ((v << shift) as i64) >> shift
                    }
                };
                let smax: i64 = if elem_bits >= 64 {
                    i64::MAX
                } else {
                    (1i64 << (elem_bits - 1)) - 1
                };
                let mut result = [0u64; 16];
                for lane in 0..*lanes {
                    let av = Self::get_lane(&a, lane, elem_bits);
                    let rv: u64 = match op {
                        // Not
                        0 => !av,
                        // Abs (wrapping: MIN -> MIN)
                        1 => (sx(av).wrapping_abs()) as u64,
                        // AbsSat: clamp |a| to the signed max (MIN -> MAX)
                        2 => {
                            let s = sx(av);
                            // wrapping_abs of MIN stays MIN (negative); clamp via i128
                            ((s as i128).abs().min(smax as i128)) as u64
                        }
                        // Clz within the elem-wide lane
                        3 => {
                            let v = av & mask;
                            (v << (64 - elem_bits)).leading_zeros().min(elem_bits) as u64
                        }
                        // Popcount of the elem-wide lane
                        4 => (av & mask).count_ones() as u64,
                        // NormAmt: max(clz(a), clz(!a)) - 1 within the lane
                        5 => {
                            let v = (av & mask) << (64 - elem_bits);
                            let nv = (!av & mask) << (64 - elem_bits);
                            let n = v
                                .leading_zeros()
                                .min(elem_bits)
                                .max(nv.leading_zeros().min(elem_bits));
                            (n - 1) as u64
                        }
                        // Neg (two's complement)
                        6 => sx(av).wrapping_neg() as u64,
                        // Clb: count leading sign bits = max(clz, clo) capped at
                        // the element width, on the left-justified lane value.
                        7 => {
                            let lj = (av & mask) << (64 - elem_bits);
                            let zeros = lj.leading_zeros().min(elem_bits);
                            let ones = lj.leading_ones().min(elem_bits);
                            zeros.max(ones) as u64
                        }
                        _ => av,
                    };
                    let _ = signed;
                    Self::set_lane(&mut result, lane, elem_bits, rv & mask);
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VNavg {
                dst,
                src1,
                src2,
                elem,
                lanes,
                signed,
            } => {
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                let elem_bits = elem.bytes() * 8;
                let mask: u64 = if elem_bits >= 64 {
                    u64::MAX
                } else {
                    (1u64 << elem_bits) - 1
                };
                let ext = |v: u64| -> i64 {
                    if *signed {
                        if elem_bits >= 64 {
                            v as i64
                        } else {
                            let shift = 64 - elem_bits;
                            ((v << shift) as i64) >> shift
                        }
                    } else {
                        (v & mask) as i64
                    }
                };
                let mut result = [0u64; 16];
                for lane in 0..*lanes {
                    let av = ext(Self::get_lane(&a, lane, elem_bits));
                    let bv = ext(Self::get_lane(&b, lane, elem_bits));
                    let r = (av.wrapping_sub(bv)) >> 1; // arithmetic, like sem `>> 1`
                    Self::set_lane(&mut result, lane, elem_bits, (r as u64) & mask);
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VShiftAcc {
                dst,
                src,
                amount,
                shift,
                elem,
                lanes,
            } => {
                let amt = match amount {
                    SrcOperand::Imm(val) => *val as u32,
                    SrcOperand::Reg(reg) => ctx.read_vreg(*reg) as u32,
                    _ => 0,
                };
                let elem_bits = elem.bytes() * 8;
                let mask = if elem_bits >= 64 {
                    u64::MAX
                } else {
                    (1u64 << elem_bits) - 1
                };
                let sh = amt % elem_bits;
                let src_val = Self::read_vec(ctx, *src);
                let mut result = Self::read_vec(ctx, *dst);
                for lane in 0..*lanes {
                    let val = Self::get_lane(&src_val, lane, elem_bits);
                    let shifted = match shift {
                        ShiftOp::Lsl => (val << sh) & mask,
                        ShiftOp::Lsr => (val >> sh) & mask,
                        ShiftOp::Asr => {
                            let sv = if elem_bits >= 64 {
                                val as i64
                            } else {
                                let s = 64 - elem_bits;
                                ((val << s) as i64) >> s
                            };
                            ((sv >> sh) as u64) & mask
                        }
                        _ => val & mask,
                    };
                    let prev = Self::get_lane(&result, lane, elem_bits);
                    Self::set_lane(
                        &mut result,
                        lane,
                        elem_bits,
                        prev.wrapping_add(shifted) & mask,
                    );
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VLut16 {
                dst_lo,
                dst_hi,
                src_idx,
                table,
                sel,
                nomatch,
                oracc,
            } => {
                let vu = Self::read_vec(ctx, *src_idx);
                let vv = Self::read_vec(ctx, *table);
                let sel_v = match sel {
                    SrcOperand::Imm(v) => *v as u32,
                    SrcOperand::Reg(r) => ctx.read_vreg(*r) as u32,
                    _ => 0,
                };
                let matchval = (sel_v & 0xF) as u8;
                let oh = ((sel_v >> 1) & 0x1) as u8;
                let mut lo = if *oracc {
                    Self::read_vec(ctx, *dst_lo)
                } else {
                    [0u64; 16]
                };
                let mut hi = if *oracc {
                    Self::read_vec(ctx, *dst_hi)
                } else {
                    [0u64; 16]
                };
                let look = |idx: u8| -> u16 {
                    if *nomatch {
                        let k = ((idx & 0x0F) | (matchval << 4)) as usize;
                        Self::get_lane(&vv, ((k % 32) * 2) as u8 + oh, 16) as u16
                    } else if (idx & 0xF0) == (matchval << 4) {
                        let k = idx as usize;
                        Self::get_lane(&vv, ((k % 32) * 2) as u8 + oh, 16) as u16
                    } else {
                        0
                    }
                };
                for i in 0..64u8 {
                    let v_lo = look(Self::get_lane(&vu, i * 2, 8) as u8);
                    let v_hi = look(Self::get_lane(&vu, i * 2 + 1, 8) as u8);
                    if *oracc {
                        let plo = Self::get_lane(&lo, i, 16) as u16;
                        let phi = Self::get_lane(&hi, i, 16) as u16;
                        Self::set_lane(&mut lo, i, 16, (plo | v_lo) as u64);
                        Self::set_lane(&mut hi, i, 16, (phi | v_hi) as u64);
                    } else {
                        Self::set_lane(&mut lo, i, 16, v_lo as u64);
                        Self::set_lane(&mut hi, i, 16, v_hi as u64);
                    }
                }
                Self::write_vec(ctx, *dst_lo, lo);
                Self::write_vec(ctx, *dst_hi, hi);
            }

            OpKind::VLut {
                dst,
                src_idx,
                table,
                sel,
                nomatch,
                oracc,
            } => {
                let vu = Self::read_vec(ctx, *src_idx);
                let vv = Self::read_vec(ctx, *table);
                let sel_v = match sel {
                    SrcOperand::Imm(v) => *v as u32,
                    SrcOperand::Reg(r) => ctx.read_vreg(*r) as u32,
                    _ => 0,
                };
                let matchval = (sel_v & 0x7) as u8;
                let oh = ((sel_v >> 1) & 0x1) as u8;
                let mut out = if *oracc {
                    Self::read_vec(ctx, *dst)
                } else {
                    [0u64; 16]
                };
                for i in 0..128u8 {
                    let idx = Self::get_lane(&vu, i, 8) as u8;
                    let val: u8 = if *nomatch {
                        let lut_idx = ((idx & 0x1f) | (matchval << 5)) as usize;
                        Self::get_lane(&vv, ((lut_idx % 64) * 2) as u8 + oh, 8) as u8
                    } else if (idx & 0xe0) == (matchval << 5) {
                        let lut_idx = idx as usize;
                        Self::get_lane(&vv, ((lut_idx % 64) * 2) as u8 + oh, 8) as u8
                    } else {
                        0
                    };
                    if *oracc {
                        let prev = Self::get_lane(&out, i, 8) as u8;
                        Self::set_lane(&mut out, i, 8, (prev | val) as u64);
                    } else {
                        Self::set_lane(&mut out, i, 8, val as u64);
                    }
                }
                Self::write_vec(ctx, *dst, out);
            }

            OpKind::VDelta {
                dst,
                src,
                control,
                ascending,
            } => {
                let mut cur = Self::read_vec(ctx, *src);
                let ctrl = Self::read_vec(ctx, *control);
                let mut offsets = [1u8, 2, 4, 8, 16, 32, 64];
                if !*ascending {
                    offsets.reverse();
                }
                for &offset in offsets.iter() {
                    let off = offset as usize;
                    let prev = cur;
                    for k in 0..128usize {
                        let cb = Self::get_lane(&ctrl, k as u8, 8);
                        let src_k = if cb & (off as u64) != 0 {
                            (k ^ off) as u8
                        } else {
                            k as u8
                        };
                        Self::set_lane(&mut cur, k as u8, 8, Self::get_lane(&prev, src_k, 8));
                    }
                }
                Self::write_vec(ctx, *dst, cur);
            }

            OpKind::VShuffVdd {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                amount,
            } => {
                let mut lo = Self::read_vec(ctx, *src_lo);
                let mut hi = Self::read_vec(ctx, *src_hi);
                let rt = match amount {
                    SrcOperand::Imm(v) => *v as usize,
                    SrcOperand::Reg(r) => ctx.read_vreg(*r) as usize,
                    _ => 0,
                };
                let mut offset = 1usize;
                while offset < 128 {
                    if rt & offset != 0 {
                        for k in 0..128usize {
                            if k & offset == 0 {
                                let a = Self::get_lane(&hi, k as u8, 8);
                                let b = Self::get_lane(&lo, (k + offset) as u8, 8);
                                Self::set_lane(&mut hi, k as u8, 8, b);
                                Self::set_lane(&mut lo, (k + offset) as u8, 8, a);
                            }
                        }
                    }
                    offset <<= 1;
                }
                Self::write_vec(ctx, *dst_lo, lo);
                Self::write_vec(ctx, *dst_hi, hi);
            }

            OpKind::VDealB4W { dst, src1, src2 } => {
                let u = Self::read_vec(ctx, *src1);
                let v = Self::read_vec(ctx, *src2);
                let mut result = [0u64; 16];
                for i in 0..32u8 {
                    Self::set_lane(&mut result, i, 8, Self::get_lane(&v, i * 4, 8));
                    Self::set_lane(&mut result, 32 + i, 8, Self::get_lane(&v, i * 4 + 2, 8));
                    Self::set_lane(&mut result, 64 + i, 8, Self::get_lane(&u, i * 4, 8));
                    Self::set_lane(&mut result, 96 + i, 8, Self::get_lane(&u, i * 4 + 2, 8));
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VAlign {
                dst,
                src1,
                src2,
                amount,
                left,
            } => {
                let amt = match amount {
                    SrcOperand::Imm(v) => *v as usize,
                    SrcOperand::Reg(r) => ctx.read_vreg(*r) as usize,
                    _ => 0,
                };
                let shift = if *left { 128 - (amt & 127) } else { amt & 127 };
                let u = Self::read_vec(ctx, *src1);
                let v = Self::read_vec(ctx, *src2);
                let mut result = [0u64; 16];
                for i in 0..128u8 {
                    let j = i as usize + shift;
                    let byte = if j < 128 {
                        Self::get_lane(&v, j as u8, 8)
                    } else {
                        Self::get_lane(&u, (j - 128) as u8, 8)
                    };
                    Self::set_lane(&mut result, i, 8, byte);
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VShuffle2 {
                dst,
                src,
                elem,
                deal,
            } => {
                let s = Self::read_vec(ctx, *src);
                let nbits = elem.bytes() * 8;
                let total = (1024 / nbits) as u8;
                let half = total / 2;
                let mut result = [0u64; 16];
                for i in 0..half {
                    if *deal {
                        Self::set_lane(&mut result, i, nbits, Self::get_lane(&s, i * 2, nbits));
                        Self::set_lane(
                            &mut result,
                            i + half,
                            nbits,
                            Self::get_lane(&s, i * 2 + 1, nbits),
                        );
                    } else {
                        Self::set_lane(&mut result, i * 2, nbits, Self::get_lane(&s, i, nbits));
                        Self::set_lane(
                            &mut result,
                            i * 2 + 1,
                            nbits,
                            Self::get_lane(&s, i + half, nbits),
                        );
                    }
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VShuffleEO {
                dst,
                src1,
                src2,
                elem,
                odd,
            } => {
                let u = Self::read_vec(ctx, *src1);
                let v = Self::read_vec(ctx, *src2);
                let nbits = elem.bytes() * 8;
                let total = (1024 / nbits) as u8;
                let half = total / 2;
                let parity = if *odd { 1 } else { 0 };
                let mut result = [0u64; 16];
                for i in 0..half {
                    let sel = i * 2 + parity;
                    Self::set_lane(&mut result, i * 2, nbits, Self::get_lane(&v, sel, nbits));
                    Self::set_lane(
                        &mut result,
                        i * 2 + 1,
                        nbits,
                        Self::get_lane(&u, sel, nbits),
                    );
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VPack {
                dst,
                src1,
                src2,
                elem,
                odd,
            } => {
                let u = Self::read_vec(ctx, *src1);
                let v = Self::read_vec(ctx, *src2);
                let nbits = elem.bytes() * 8;
                let total = (1024 / nbits) as u8;
                let half = total / 2;
                let parity = if *odd { 1 } else { 0 };
                let mut result = [0u64; 16];
                for i in 0..half {
                    let sel = i * 2 + parity;
                    Self::set_lane(&mut result, i, nbits, Self::get_lane(&v, sel, nbits));
                    Self::set_lane(&mut result, i + half, nbits, Self::get_lane(&u, sel, nbits));
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VPackSat {
                dst,
                src1,
                src2,
                src_elem,
                to_unsigned,
                src_lanes,
                block_lanes,
            } => {
                let old = Self::legacy_xmm_snapshot(ctx, *dst, x86_hint);
                let u = Self::read_vec(ctx, *src1);
                let v = Self::read_vec(ctx, *src2);
                let wbits = src_elem.bytes() * 8;
                let nbits = wbits / 2;
                let (lo_b, hi_b) = if *to_unsigned {
                    (0i64, ((1i64 << nbits) - 1))
                } else {
                    (-(1i64 << (nbits - 1)), (1i64 << (nbits - 1)) - 1)
                };
                let sat = |raw: u64| -> u64 {
                    let sh = 64 - wbits;
                    let sv = ((raw << sh) as i64) >> sh; // sign-extend wide source
                    sv.clamp(lo_b, hi_b) as u64
                };
                let mut result = [0u64; 16];
                debug_assert!(*block_lanes != 0 && *src_lanes % *block_lanes == 0);
                for block_base in (0..*src_lanes).step_by(*block_lanes as usize) {
                    let output_base = block_base * 2;
                    for i in 0..*block_lanes {
                        let source_lane = block_base + i;
                        Self::set_lane(
                            &mut result,
                            output_base + i,
                            nbits,
                            sat(Self::get_lane(&v, source_lane, wbits)),
                        );
                        Self::set_lane(
                            &mut result,
                            output_base + *block_lanes + i,
                            nbits,
                            sat(Self::get_lane(&u, source_lane, wbits)),
                        );
                    }
                }
                Self::write_vec(ctx, *dst, result);
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
            }

            OpKind::VWidenExt {
                dst_lo,
                dst_hi,
                src,
                src_elem,
                signed,
                interleave,
            } => {
                let s = Self::read_vec(ctx, *src);
                let nbits = src_elem.bytes() * 8;
                let wbits = nbits * 2;
                let wide_lanes = (1024 / wbits) as u8; // wide lanes per output vector
                let ext = |raw: u64| -> u64 {
                    if *signed {
                        let sh = 64 - nbits;
                        (((raw << sh) as i64) >> sh) as u64
                    } else {
                        raw
                    }
                };
                let mut lo = [0u64; 16];
                let mut hi = [0u64; 16];
                for i in 0..wide_lanes {
                    let (lo_idx, hi_idx) = if *interleave {
                        (i * 2, i * 2 + 1)
                    } else {
                        (i, i + wide_lanes)
                    };
                    Self::set_lane(&mut lo, i, wbits, ext(Self::get_lane(&s, lo_idx, nbits)));
                    Self::set_lane(&mut hi, i, wbits, ext(Self::get_lane(&s, hi_idx, nbits)));
                }
                Self::write_vec(ctx, *dst_lo, lo);
                Self::write_vec(ctx, *dst_hi, hi);
            }

            OpKind::VCmpToQ {
                dst,
                src1,
                src2,
                cond,
                elem,
                lanes,
                accumulate,
            } => {
                self.execute_vec_compare_to_q(
                    ctx,
                    *dst,
                    *src1,
                    *src2,
                    *cond,
                    *elem,
                    *lanes,
                    *accumulate,
                );
            }

            OpKind::VQFromVAndR {
                dst,
                src1,
                src2,
                oracc,
            } => {
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                // vandvrt_acc OR-accumulates into the existing dst Q; otherwise
                // overwrite (start from a clean Q).
                let mut q = if *oracc {
                    Self::read_vec(ctx, *dst)
                } else {
                    [0u64; 16]
                };
                for byte in 0..128usize {
                    let av = Self::get_lane(&a, byte as u8, 8);
                    let bv = Self::get_lane(&b, byte as u8, 8);
                    if (av & bv) != 0 {
                        q[byte >> 6] |= 1u64 << (byte & 63);
                    }
                }
                Self::write_vec(ctx, *dst, q);
            }

            OpKind::VMaskZero {
                dst,
                mask_q,
                src,
                negate,
                oracc,
            } => {
                let m = Self::read_vec(ctx, *mask_q);
                let s = Self::read_vec(ctx, *src);
                // vandqrt_acc OR-accumulates the gated bytes into the existing
                // dst; the plain forms overwrite (unselected bytes -> 0).
                let mut result = if *oracc {
                    Self::read_vec(ctx, *dst)
                } else {
                    [0u64; 16]
                };
                for byte in 0..128usize {
                    let bit = (m[byte >> 6] >> (byte & 63)) & 1 != 0;
                    if bit ^ *negate {
                        let sv = Self::get_lane(&s, byte as u8, 8);
                        if *oracc {
                            let prev = Self::get_lane(&result, byte as u8, 8);
                            Self::set_lane(&mut result, byte as u8, 8, prev | sv);
                        } else {
                            Self::set_lane(&mut result, byte as u8, 8, sv);
                        }
                    }
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VLaneCond {
                dst,
                src,
                mask_q,
                elem,
                lanes,
                sub,
                negate,
            } => {
                let x = Self::read_vec(ctx, *dst);
                let u = Self::read_vec(ctx, *src);
                let m = Self::read_vec(ctx, *mask_q);
                let elem_bits = elem.bytes() * 8;
                let ebytes = elem.bytes() as usize;
                let mut result = x;
                for lane in 0..*lanes {
                    let a = Self::get_lane(&x, lane, elem_bits);
                    let b = Self::get_lane(&u, lane, elem_bits);
                    let r = if *sub {
                        a.wrapping_sub(b)
                    } else {
                        a.wrapping_add(b)
                    };
                    let rb = r.to_le_bytes();
                    let base = lane as usize * ebytes;
                    // Per-byte select: each Q bit covering this lane's bytes
                    // chooses op-result vs unchanged dst (fCONDMASK{8,16,32}).
                    for byte in 0..ebytes {
                        let bidx = base + byte;
                        let qb = (m[bidx >> 6] >> (bidx & 63)) & 1 != 0;
                        if qb ^ *negate {
                            Self::set_lane(&mut result, bidx as u8, 8, rb[byte] as u64);
                        }
                    }
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VCarry {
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
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                let qin = if *has_cin {
                    Self::read_vec(ctx, *q_inout)
                } else {
                    [0u64; 16]
                };
                let mut out = [0u64; 16];
                let mut qout = [0u64; 16];
                for i in 0..32usize {
                    let av = Self::get_lane(&a, i as u8, 32) as u32;
                    let bv0 = Self::get_lane(&b, i as u8, 32) as u32;
                    let bv = if *sub { !bv0 } else { bv0 };
                    let cin = if *has_cin {
                        let bit = i * 4;
                        ((qin[bit >> 6] >> (bit & 63)) & 1) as u32
                    } else {
                        *cin0 as u32
                    };
                    if *sat {
                        // vaddcarrysat: signed sat_32 of Vu + Vv + cin (no
                        // carry-out). `sub` is never set for the sat form.
                        let s = av as i32 as i64 + bv0 as i32 as i64 + cin as i64;
                        let clamped = s.clamp(i32::MIN as i64, i32::MAX as i64) as u32;
                        Self::set_lane(&mut out, i as u8, 32, clamped as u64);
                    } else {
                        let full = av as u64 + bv as u64 + cin as u64;
                        Self::set_lane(&mut out, i as u8, 32, full & 0xffff_ffff);
                        let carry = (full >> 32) != 0;
                        if *has_cout {
                            for byte in 0..4 {
                                let bit = i * 4 + byte;
                                if carry {
                                    qout[bit >> 6] |= 1u64 << (bit & 63);
                                }
                            }
                        }
                    }
                }
                Self::write_vec(ctx, *dst, out);
                if *has_cout {
                    Self::write_vec(ctx, *q_inout, qout);
                }
            }

            OpKind::VSwap {
                dst_lo,
                dst_hi,
                mask_q,
                src1,
                src2,
            } => {
                let m = Self::read_vec(ctx, *mask_q);
                let u = Self::read_vec(ctx, *src1);
                let v = Self::read_vec(ctx, *src2);
                let mut lo = [0u64; 16];
                let mut hi = [0u64; 16];
                for byte in 0..128usize {
                    let qb = (m[byte >> 6] >> (byte & 63)) & 1 != 0;
                    let uv = Self::get_lane(&u, byte as u8, 8);
                    let vv = Self::get_lane(&v, byte as u8, 8);
                    if qb {
                        Self::set_lane(&mut lo, byte as u8, 8, uv);
                        Self::set_lane(&mut hi, byte as u8, 8, vv);
                    } else {
                        Self::set_lane(&mut lo, byte as u8, 8, vv);
                        Self::set_lane(&mut hi, byte as u8, 8, uv);
                    }
                }
                Self::write_vec(ctx, *dst_lo, lo);
                Self::write_vec(ctx, *dst_hi, hi);
            }

            // HVX vshufoeb/vshufoeh: even shuffle -> dst_lo, odd shuffle -> dst_hi.
            // out_lo[2i]=src2[2i], out_lo[2i+1]=src1[2i]; out_hi uses sub-lane 2i+1.
            OpKind::VShuffleEOPair {
                dst_lo,
                dst_hi,
                src1,
                src2,
                elem,
            } => {
                let u = Self::read_vec(ctx, *src1);
                let v = Self::read_vec(ctx, *src2);
                let nbits = elem.bytes() * 8;
                let total = (1024 / nbits) as u8;
                let half = total / 2;
                let mut lo = [0u64; 16];
                let mut hi = [0u64; 16];
                for i in 0..half {
                    let e = i * 2;
                    let o = i * 2 + 1;
                    Self::set_lane(&mut lo, i * 2, nbits, Self::get_lane(&v, e, nbits));
                    Self::set_lane(&mut lo, i * 2 + 1, nbits, Self::get_lane(&u, e, nbits));
                    Self::set_lane(&mut hi, i * 2, nbits, Self::get_lane(&v, o, nbits));
                    Self::set_lane(&mut hi, i * 2 + 1, nbits, Self::get_lane(&u, o, nbits));
                }
                Self::write_vec(ctx, *dst_lo, lo);
                Self::write_vec(ctx, *dst_hi, hi);
            }

            // HVX in-place dual-register byte shuffle/deal: swap Vy.b[k] <-> Vx.b[k+offset].
            OpKind::VShuffleDeal {
                dst_y,
                dst_x,
                amount,
                deal,
            } => {
                let mut vy = Self::read_vec(ctx, *dst_y);
                let mut vx = Self::read_vec(ctx, *dst_x);
                let rt = match amount {
                    SrcOperand::Imm(v) => *v as usize,
                    SrcOperand::Reg(r) => ctx.read_vreg(*r) as usize,
                    _ => 0,
                };
                // shuffle: offset ascending 1..64; deal: descending 64..1.
                let offsets: [usize; 7] = if *deal {
                    [64, 32, 16, 8, 4, 2, 1]
                } else {
                    [1, 2, 4, 8, 16, 32, 64]
                };
                for &offset in offsets.iter() {
                    if rt & offset != 0 {
                        for k in 0..128usize {
                            if k & offset == 0 {
                                let a = Self::get_lane(&vy, k as u8, 8);
                                let b = Self::get_lane(&vx, (k + offset) as u8, 8);
                                Self::set_lane(&mut vy, k as u8, 8, b);
                                Self::set_lane(&mut vx, (k + offset) as u8, 8, a);
                            }
                        }
                    }
                }
                Self::write_vec(ctx, *dst_y, vy);
                Self::write_vec(ctx, *dst_x, vx);
            }

            // HVX vdealvdd: deal-direction byte swap network over a pair (lo=Vv, hi=Vu).
            OpKind::VDealVdd {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                amount,
            } => {
                let mut lo = Self::read_vec(ctx, *src_lo);
                let mut hi = Self::read_vec(ctx, *src_hi);
                let rt = match amount {
                    SrcOperand::Imm(v) => *v as usize,
                    SrcOperand::Reg(r) => ctx.read_vreg(*r) as usize,
                    _ => 0,
                };
                let mut offset = 64usize;
                while offset > 0 {
                    if rt & offset != 0 {
                        for k in 0..128usize {
                            if k & offset == 0 {
                                let a = Self::get_lane(&hi, k as u8, 8);
                                let b = Self::get_lane(&lo, (k + offset) as u8, 8);
                                Self::set_lane(&mut hi, k as u8, 8, b);
                                Self::set_lane(&mut lo, (k + offset) as u8, 8, a);
                            }
                        }
                    }
                    offset >>= 1;
                }
                Self::write_vec(ctx, *dst_lo, lo);
                Self::write_vec(ctx, *dst_hi, hi);
            }

            // HVX vunpackob/oh: Vxx.<2w>[i] |= ZE(Vu.<w>[i]) << nbits (sequential split).
            OpKind::VUnpackOAcc {
                dst_lo,
                dst_hi,
                src,
                src_elem,
            } => {
                let s = Self::read_vec(ctx, *src);
                let nbits = src_elem.bytes() * 8;
                let wbits = nbits * 2;
                let total = 1024 / nbits as usize; // narrow lanes total
                let half = (total / 2) as u8;
                let mut lo = Self::read_vec(ctx, *dst_lo);
                let mut hi = Self::read_vec(ctx, *dst_hi);
                for i in 0..total as u8 {
                    let add = Self::get_lane(&s, i, nbits) << nbits;
                    if i < half {
                        let cur = Self::get_lane(&lo, i, wbits);
                        Self::set_lane(&mut lo, i, wbits, cur | add);
                    } else {
                        let cur = Self::get_lane(&hi, i - half, wbits);
                        Self::set_lane(&mut hi, i - half, wbits, cur | add);
                    }
                }
                Self::write_vec(ctx, *dst_lo, lo);
                Self::write_vec(ctx, *dst_hi, hi);
            }

            // HVX vinsertwr: Vx.w[0] = Rt (other words preserved).
            OpKind::VInsertWordR { dst, scalar } => {
                let mut v = Self::read_vec(ctx, *dst);
                let rt = ctx.read_vreg(*scalar) as u32 as u64;
                Self::set_lane(&mut v, 0, 32, rt);
                Self::write_vec(ctx, *dst, v);
            }

            // HVX extractw: Rd = Vu.uw[(Rs & 127) >> 2].
            OpKind::VExtractWord { dst, src, sel } => {
                let v = Self::read_vec(ctx, *src);
                let rs = ctx.read_vreg(*sel) as u32;
                let idx = ((rs & 127) >> 2) as u8;
                let word = Self::get_lane(&v, idx, 32);
                ctx.write_vreg(*dst, word & 0xffff_ffff);
            }

            // HVX vlut4: Vd.h[i] = Rtt.h[(Vu.uh[i] >> 14) & 3].
            OpKind::VLut4 { dst, src, table } => {
                let u = Self::read_vec(ctx, *src);
                let rtt = ctx.read_vreg(*table);
                let mut out = [0u64; 16];
                for i in 0..64u8 {
                    let sel = (Self::get_lane(&u, i, 16) >> 14) & 3;
                    let entry = (rtt >> (sel * 16)) & 0xffff;
                    Self::set_lane(&mut out, i, 16, entry);
                }
                Self::write_vec(ctx, *dst, out);
            }

            // HVX vrotr: Vd.uw[i] = rotate_right(Vu.uw[i], Vv.uw[i] & 0x1f).
            OpKind::VRotr { dst, src, amount } => {
                let u = Self::read_vec(ctx, *src);
                let v = Self::read_vec(ctx, *amount);
                let mut out = [0u64; 16];
                for i in 0..32u8 {
                    let amt = (Self::get_lane(&v, i, 32) & 0x1f) as u32;
                    let val = Self::get_lane(&u, i, 32) as u32;
                    Self::set_lane(&mut out, i, 32, val.rotate_right(amt) as u64);
                }
                Self::write_vec(ctx, *dst, out);
            }

            _ => return self.execute_simd_arithmetic(ctx, memory, op),
        }

        Ok(())
    }
}
