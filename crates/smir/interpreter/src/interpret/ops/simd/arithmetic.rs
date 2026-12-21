//! Vector arithmetic, selection, comparison and memory operations.

use super::*;

impl SmirInterpreter {
    pub(super) fn execute_simd_arithmetic(
        &self,
        ctx: &mut SmirContext,
        memory: &mut dyn SmirMemory,
        op: &SmirOp,
    ) -> Result<(), MemoryError> {
        let x86_hint = op.x86_hint;
        match &op.kind {
            // HVX vaddububb_sat/vsubububb_sat: Vd.ub = sat_u8(Vu.ub +/- Vv.b).
            OpKind::VAddSubMixedSat {
                dst,
                src1,
                src2,
                sub,
            } => {
                let u = Self::read_vec(ctx, *src1);
                let v = Self::read_vec(ctx, *src2);
                let mut out = [0u64; 16];
                for i in 0..128u8 {
                    let a = Self::get_lane(&u, i, 8) as i32; // unsigned byte
                    let b = Self::get_lane(&v, i, 8) as u8 as i8 as i32; // signed byte
                    let r = if *sub { a - b } else { a + b };
                    let s = r.clamp(0, 255) as u64;
                    Self::set_lane(&mut out, i, 8, s);
                }
                Self::write_vec(ctx, *dst, out);
            }

            // HVX vsetq / vsetq2: build a Q vector predicate from a scalar length.
            OpKind::VSetPredQ { dst, scalar, v2 } => {
                let rt = ctx.read_vreg(*scalar) as u32;
                let mut q = [0u64; 16];
                if *v2 {
                    // vsetq2: set bits 0..=((Rt-1) & 127) (Rt==0 -> all 128).
                    let last = (rt.wrapping_sub(1) & 127) as usize;
                    for i in 0..=last {
                        q[i >> 6] |= 1u64 << (i & 63);
                    }
                } else {
                    // vsetq: set the low (Rt & 127) bits.
                    let n = (rt & 127) as usize;
                    for i in 0..n {
                        q[i >> 6] |= 1u64 << (i & 63);
                    }
                }
                Self::write_vec(ctx, *dst, q);
            }

            // HVX shuffeqh/shuffeqw: Q-predicate shrink/shuffle.
            OpKind::VShuffEqQ {
                dst,
                src1,
                src2,
                stride,
            } => {
                let qs = Self::read_vec(ctx, *src1);
                let qt = Self::read_vec(ctx, *src2);
                let qbit = |q: &VecValue, i: usize| (q[i >> 6] >> (i & 63)) & 1 != 0;
                let st = *stride as usize;
                let mut q = [0u64; 16];
                for i in 0..128usize {
                    let bit = if i & st != 0 {
                        qbit(&qs, i - st)
                    } else {
                        qbit(&qt, i)
                    };
                    if bit {
                        q[i >> 6] |= 1u64 << (i & 63);
                    }
                }
                Self::write_vec(ctx, *dst, q);
            }

            // HVX vmpahhsat/vmpauhuhsat/vmpsuhuhsat: saturating halfword mpa pair-scalar.
            OpKind::VMpaHhSat {
                dst,
                src,
                table,
                signed_u,
                signed_t,
                shl,
                sub,
            } => {
                let vx = Self::read_vec(ctx, *dst);
                let vu = Self::read_vec(ctx, *src);
                let rtt = ctx.read_vreg(*table);
                let mut out = [0u64; 16];
                for i in 0..64u8 {
                    let x = Self::get_lane(&vx, i, 16) as u16 as i16 as i64; // Vx.h signed
                    let raw = Self::get_lane(&vu, i, 16) as u16;
                    let u = if *signed_u {
                        raw as i16 as i64
                    } else {
                        raw as i64
                    };
                    let idx = ((raw >> 14) & 3) as u64;
                    let t_raw = ((rtt >> (idx * 16)) & 0xffff) as u16;
                    let t = if *signed_t {
                        t_raw as i16 as i64
                    } else {
                        t_raw as i64
                    };
                    let addend = t << 15;
                    // vmps subtracts the scalar term; vmpa adds it.
                    let prod = ((x * u) << *shl) + if *sub { -addend } else { addend };
                    let v = prod >> 16;
                    let r = v.clamp(-(1i64 << 15), (1i64 << 15) - 1);
                    Self::set_lane(&mut out, i, 16, r as u64 & 0xffff);
                }
                Self::write_vec(ctx, *dst, out);
            }

            // HVX vmpyhsat_acc: Vxx.w[i] += sat32(Vu.h[2i/2i+1] * Rt.h[0/1]).
            OpKind::VMpyHsatAcc {
                dst_lo,
                dst_hi,
                src,
                scalar,
            } => {
                let vu = Self::read_vec(ctx, *src);
                let rt = ctx.read_vreg(*scalar) as u32;
                let rt0 = (rt & 0xffff) as u16 as i16 as i64;
                let rt1 = ((rt >> 16) & 0xffff) as u16 as i16 as i64;
                let mut lo = Self::read_vec(ctx, *dst_lo);
                let mut hi = Self::read_vec(ctx, *dst_hi);
                let smin = -(1i64 << 31);
                let smax = (1i64 << 31) - 1;
                for i in 0..32u8 {
                    let p0 = (Self::get_lane(&vu, 2 * i, 16) as u16 as i16 as i64) * rt0;
                    let p1 = (Self::get_lane(&vu, 2 * i + 1, 16) as u16 as i16 as i64) * rt1;
                    let a0 = Self::get_lane(&lo, i, 32) as u32 as i32 as i64;
                    let a1 = Self::get_lane(&hi, i, 32) as u32 as i32 as i64;
                    let r0 = a0 + p0;
                    let r1 = a1 + p1;
                    let s0 = r0.clamp(smin, smax);
                    let s1 = r1.clamp(smin, smax);
                    Self::set_lane(&mut lo, i, 32, s0 as u64 & 0xffff_ffff);
                    Self::set_lane(&mut hi, i, 32, s1 as u64 & 0xffff_ffff);
                }
                Self::write_vec(ctx, *dst_lo, lo);
                Self::write_vec(ctx, *dst_hi, hi);
            }

            // HVX vasr_into: shift Vu.w into the running accumulator pair Vxx.
            OpKind::VAsrInto {
                dst_lo,
                dst_hi,
                src,
                amount,
            } => {
                let vu = Self::read_vec(ctx, *src);
                let vv = Self::read_vec(ctx, *amount);
                let mut x0 = Self::read_vec(ctx, *dst_lo); // Vxx.v[0]
                let mut x1 = Self::read_vec(ctx, *dst_hi); // Vxx.v[1]
                for i in 0..32u8 {
                    // fSE32_64(Vu.w[i]) << 32 — Vu.w is SIGN-extended in the sem.
                    let shift = ((Self::get_lane(&vu, i, 32) as u32 as i32 as i64) << 32) as i64;
                    let xlo = Self::get_lane(&x0, i, 32) as u32 as i64; // ZE lo
                    // SE hi: (fSE32_64(x0.w[i]) << 32) | ZE lo (matches sem's get_w<<32).
                    let xhi = (Self::get_lane(&x0, i, 32) as u32 as i32 as i64) << 32;
                    let mask = xhi | xlo;
                    let lomask: i64 = (1i64 << 32) - 1;
                    let vvw = Self::get_lane(&vv, i, 32) as u32 as i32;
                    let count = -(0x40 & vvw) + (vvw & 0x3f);
                    let result: i64 = if count == -0x40 {
                        0
                    } else if count < 0 {
                        let n = (-count) as u32;
                        (shift << n) | (mask & (lomask << n))
                    } else {
                        let n = count as u32;
                        (shift >> n) | (mask & ((lomask as u64 >> n) as i64))
                    };
                    Self::set_lane(&mut x1, i, 32, ((result >> 32) & 0xffff_ffff) as u64);
                    Self::set_lane(&mut x0, i, 32, (result & 0xffff_ffff) as u64);
                }
                Self::write_vec(ctx, *dst_lo, x0);
                Self::write_vec(ctx, *dst_hi, x1);
            }

            // HVX v6mpy: V69 byte-matrix multiply with packed signed-10-bit coeffs.
            OpKind::V6Mpy {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                src2_lo,
                src2_hi,
                horizontal,
                phase,
                acc,
            } => {
                let u0 = Self::read_vec(ctx, *src_lo); // Vuu.v[0]
                let u1 = Self::read_vec(ctx, *src_hi); // Vuu.v[1]
                let cv0 = Self::read_vec(ctx, *src2_lo); // Vvv.v[0] -> c0j
                let cv1 = Self::read_vec(ctx, *src2_hi); // Vvv.v[1] -> c1j
                // unsigned byte k (0..3) of word lane i.
                let ub = |b: &VecValue, i: u8, k: u8| -> i64 {
                    (Self::get_lane(b, i * 4 + k, 8) & 0xff) as i64
                };
                // signed 10-bit coeff j (0..2) of word lane i: lo8 from ub[j], hi2 from ub[3]>>(2j).
                let coeff = |b: &VecValue, i: u8, j: u8| -> i64 {
                    let hi2 = (ub(b, i, 3) >> (2 * j)) & 3;
                    let lo8 = ub(b, i, j);
                    let v10 = (hi2 << 8) | lo8;
                    ((v10 & 0x3ff) << 54) >> 54
                };
                let terms = rax_smir::ir::ops::v6mpy_terms(*horizontal, *phase);
                let mut o0 = if *acc {
                    Self::read_vec(ctx, *dst_lo)
                } else {
                    [0u64; 16]
                };
                let mut o1 = if *acc {
                    Self::read_vec(ctx, *dst_hi)
                } else {
                    [0u64; 16]
                };
                for i in 0..32u8 {
                    let c = [
                        coeff(&cv0, i, 0),
                        coeff(&cv0, i, 1),
                        coeff(&cv0, i, 2),
                        coeff(&cv1, i, 0),
                        coeff(&cv1, i, 1),
                        coeff(&cv1, i, 2),
                    ];
                    let mut s0 = if *acc {
                        Self::get_lane(&o0, i, 32) as u32 as i32 as i64
                    } else {
                        0
                    };
                    let mut s1 = if *acc {
                        Self::get_lane(&o1, i, 32) as u32 as i32 as i64
                    } else {
                        0
                    };
                    for &(vsel, byte, ci, osel) in terms {
                        let uv = if vsel == 0 { &u0 } else { &u1 };
                        let prod = ub(uv, i, byte) * c[ci as usize];
                        if osel == 0 {
                            s0 = s0.wrapping_add(prod);
                        } else {
                            s1 = s1.wrapping_add(prod);
                        }
                    }
                    Self::set_lane(&mut o0, i, 32, s0 as u64 & 0xffff_ffff);
                    Self::set_lane(&mut o1, i, 32, s1 as u64 & 0xffff_ffff);
                }
                Self::write_vec(ctx, *dst_lo, o0);
                Self::write_vec(ctx, *dst_hi, o1);
            }

            OpKind::VCondMove {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                pred,
                negate,
            } => {
                if (ctx.read_vreg(*pred) & 1 != 0) != *negate {
                    // Both sources can alias the opposite destination.
                    let lo = Self::read_vec(ctx, *src_lo);
                    let hi = dst_hi.map(|dst| (dst, Self::read_vec(ctx, *src_hi)));
                    Self::write_vec(ctx, *dst_lo, lo);
                    if let Some((dst, value)) = hi {
                        Self::write_vec(ctx, dst, value);
                    }
                }
            }

            OpKind::VPrefixSumQ {
                dst,
                mask_q,
                elem,
                lanes,
            } => {
                let m = Self::read_vec(ctx, *mask_q);
                let elem_bits = elem.bytes() * 8;
                let ebytes = elem.bytes() as usize;
                let mut result = [0u64; 16];
                let mut acc: u64 = 0;
                for lane in 0..*lanes {
                    let base = lane as usize * ebytes;
                    for byte in 0..ebytes {
                        let bidx = base + byte;
                        acc = acc.wrapping_add((m[bidx >> 6] >> (bidx & 63)) & 1);
                    }
                    Self::set_lane(&mut result, lane, elem_bits, acc);
                }
                Self::write_vec(ctx, *dst, result);
            }

            // HVX histogram family. Read-modify-writes the WHOLE V0..V31 register
            // file (treated as a 32 x 128-byte bin matrix), tallying values from
            // the 128-byte input vector (re-read from the `.tmp` load's address in
            // guest memory). Ported exactly from sem/hvx_hist.rs.
            OpKind::VHist {
                input,
                aligned,
                mask_q,
                use_q,
                imm_match,
                sat,
                kind,
            } => {
                // 1) Read the 128 input bytes from memory at the .tmp address.
                let mut ea = self.compute_address(ctx, input);
                if *aligned {
                    ea &= !127u64;
                }
                let mut inp = [0u8; 128];
                memory.read(ea, &mut inp)?;

                Self::hvx_histogram(ctx, &inp, use_q.then_some(*mask_q), *imm_match, *sat, *kind);
            }

            OpKind::VHistReg {
                input,
                mask_q,
                imm_match,
                sat,
                kind,
            } => {
                let mut inp = [0; 128];
                for (bytes, word) in inp.chunks_exact_mut(8).zip(Self::read_vec(ctx, *input)) {
                    bytes.copy_from_slice(&word.to_le_bytes());
                }
                Self::hvx_histogram(ctx, &inp, *mask_q, *imm_match, *sat, *kind);
            }

            OpKind::VBlend {
                dst,
                mask_q,
                src_true,
                src_false,
            } => {
                let m = Self::read_vec(ctx, *mask_q);
                let t = Self::read_vec(ctx, *src_true);
                let f = Self::read_vec(ctx, *src_false);
                let mut result = [0u64; 16];
                for byte in 0..128usize {
                    let bit_set = (m[byte >> 6] >> (byte & 63)) & 1 != 0;
                    let src = if bit_set { &t } else { &f };
                    Self::set_lane(
                        &mut result,
                        byte as u8,
                        8,
                        Self::get_lane(src, byte as u8, 8),
                    );
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VShiftV {
                dst,
                src,
                amount,
                elem,
                lanes,
                kind,
            } => {
                let s = Self::read_vec(ctx, *src);
                let amt = Self::read_vec(ctx, *amount);
                let nbits = elem.bytes() * 8;
                let n_amt = nbits.trailing_zeros() + 1; // 16->5, 32->6
                let mut result = [0u64; 16];
                for i in 0..*lanes {
                    let raw = Self::get_lane(&s, i, nbits);
                    // sign-extend the low n_amt bits of the amount lane.
                    let araw = Self::get_lane(&amt, i, nbits) & ((1u64 << n_amt) - 1);
                    let sh = 64 - n_amt;
                    let shamt = (((araw << sh) as i64) >> sh) as i32;
                    let sext = |v: u64| -> i64 {
                        let sh = 64 - nbits;
                        ((v << sh) as i64) >> sh
                    };
                    let out: u64 = match kind {
                        VShiftVKind::AshiftL => {
                            let sa = sext(raw);
                            if shamt >= 0 {
                                (sa << shamt) as u64
                            } else {
                                (sa >> (-shamt)) as u64
                            }
                        }
                        VShiftVKind::AshiftR => {
                            let sa = sext(raw);
                            if shamt >= 0 {
                                (sa >> shamt) as u64
                            } else {
                                (sa << (-shamt)) as u64
                            }
                        }
                        VShiftVKind::LshiftR => {
                            if shamt >= 0 {
                                raw >> shamt
                            } else {
                                raw << (-shamt)
                            }
                        }
                    };
                    Self::set_lane(&mut result, i, nbits, out);
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VMulShiftSat {
                dst,
                src1,
                src2,
                src_elem,
                lanes,
                signed1,
                signed2,
                shift_left,
                round,
                sat_bits,
                out_shift,
            } => {
                let old = Self::legacy_xmm_snapshot(ctx, *dst, x86_hint);
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                let nbits = src_elem.bytes() * 8;
                let ext = |raw: u64, signed: bool| -> i64 {
                    if signed {
                        let sh = 64 - nbits;
                        ((raw << sh) as i64) >> sh
                    } else {
                        raw as i64
                    }
                };
                let mut result = [0u64; 16];
                for i in 0..*lanes {
                    let mut p = ext(Self::get_lane(&a, i, nbits), *signed1)
                        .wrapping_mul(ext(Self::get_lane(&b, i, nbits), *signed2));
                    p <<= *shift_left;
                    if *round {
                        p += 1i64 << (*out_shift - 1);
                    }
                    if *sat_bits != 0 {
                        let lo = -(1i64 << (*sat_bits - 1));
                        let hi = (1i64 << (*sat_bits - 1)) - 1;
                        p = p.clamp(lo, hi);
                    }
                    Self::set_lane(&mut result, i, nbits, (p >> *out_shift) as u64);
                }
                Self::write_vec(ctx, *dst, result);
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
            }

            OpKind::VNarrowShiftSat {
                dst,
                src_lo,
                src_hi,
                src_elem,
                amount,
                arith,
                round,
                sat,
                set_ovf,
            } => {
                let lo_src = Self::read_vec(ctx, *src_lo);
                let hi_src = Self::read_vec(ctx, *src_hi);
                let wbits = src_elem.bytes() * 8; // wide source element bits
                let nbits = wbits / 2; // narrow output element bits
                let wide_lanes = (1024 / wbits) as u8;
                // Rt-sourced shift amounts are masked to narrow_bits-1 bits
                // (sem: `rt & 0xF` for word->half, `rt & 0x7` for half->byte);
                // immediates (vround/vsat) are used verbatim.
                let shamt: u32 = match amount {
                    SrcOperand::Reg(r) => (ctx.read_vreg(*r) as u32) & (nbits - 1),
                    SrcOperand::Imm(v) | SrcOperand::Imm64(v) => *v as u32,
                    _ => 0,
                };
                // Extend a wide lane to i64 per signedness.
                let ext = |raw: u64| -> i64 {
                    if *arith {
                        let sh = 64 - wbits;
                        ((raw << sh) as i64) >> sh
                    } else {
                        raw as i64
                    }
                };
                // Return the narrowed lane and whether saturation changed it.
                let narrow = |raw: u64| -> (u64, bool) {
                    let mut v = ext(raw);
                    if *round && shamt > 0 {
                        v += 1i64 << (shamt - 1);
                    }
                    v >>= shamt;
                    match sat {
                        // signed narrow
                        1 => {
                            let lo = -(1i64 << (nbits - 1));
                            let hi = (1i64 << (nbits - 1)) - 1;
                            let c = v < lo || v > hi;
                            ((v.clamp(lo, hi) as u64) & ((1u64 << nbits) - 1), c)
                        }
                        // unsigned narrow
                        2 => {
                            let hi = (1i64 << nbits) - 1;
                            let c = v < 0 || v > hi;
                            ((v.clamp(0, hi) as u64) & ((1u64 << nbits) - 1), c)
                        }
                        // truncate
                        _ => ((v as u64) & ((1u64 << nbits) - 1), false),
                    }
                };
                let mut result = [0u64; 16];
                let mut ovf = false;
                for i in 0..wide_lanes {
                    // even/low sub-lane <- src_lo (Vv); odd/high <- src_hi (Vu)
                    let (lv, lc) = narrow(Self::get_lane(&lo_src, i, wbits));
                    Self::set_lane(&mut result, 2 * i, nbits, lv);
                    let (hv, hc) = narrow(Self::get_lane(&hi_src, i, wbits));
                    Self::set_lane(&mut result, 2 * i + 1, nbits, hv);
                    ovf |= lc | hc;
                }
                Self::write_vec(ctx, *dst, result);
                if *set_ovf && ovf {
                    Self::set_hex_ovf(ctx);
                }
            }

            OpKind::VSatDW {
                dst,
                src_lo,
                src_hi,
            } => {
                let lo = Self::read_vec(ctx, *src_lo);
                let hi = Self::read_vec(ctx, *src_hi);
                let mut result = [0u64; 16];
                for i in 0..32u8 {
                    let h = Self::get_lane(&hi, i, 32) as i32 as i64; // sign-extended high word
                    let l = Self::get_lane(&lo, i, 32); // zero-extended low word
                    let val = (h << 32) | (l as i64);
                    let s = val.clamp(i32::MIN as i64, i32::MAX as i64) as i32 as u32;
                    Self::set_lane(&mut result, i, 32, s as u64);
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VNarrowShiftV {
                dst,
                src_lo,
                src_hi,
                amount,
                src_elem,
                arith,
                round,
            } => {
                let lo_src = Self::read_vec(ctx, *src_lo);
                let hi_src = Self::read_vec(ctx, *src_hi);
                let amt = Self::read_vec(ctx, *amount);
                let wbits = src_elem.bytes() * 8;
                let nbits = wbits / 2;
                let wide_lanes = (1024 / wbits) as u8;
                let ext = |raw: u64| -> i64 {
                    if *arith {
                        let sh = 64 - wbits;
                        ((raw << sh) as i64) >> sh
                    } else {
                        raw as i64
                    }
                };
                // amount sub-lanes are narrow-width; mask to log2(narrow_bits).
                let amask = nbits - 1;
                let narrow = |raw: u64, s: u32| -> u64 {
                    let mut v = ext(raw);
                    if *round && s > 0 {
                        v += 1i64 << (s - 1);
                    }
                    v >>= s;
                    let hi = (1i64 << nbits) - 1;
                    v.clamp(0, hi) as u64
                };
                let mut result = [0u64; 16];
                for i in 0..wide_lanes {
                    let s0 = (Self::get_lane(&amt, 2 * i, nbits) as u32) & amask;
                    let v0 = narrow(Self::get_lane(&lo_src, i, wbits), s0);
                    Self::set_lane(&mut result, 2 * i, nbits, v0);
                    let s1 = (Self::get_lane(&amt, 2 * i + 1, nbits) as u32) & amask;
                    let v1 = narrow(Self::get_lane(&hi_src, i, wbits), s1);
                    Self::set_lane(&mut result, 2 * i + 1, nbits, v1);
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VPairPairReduceMul {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                src2_lo,
                src2_hi,
                narrow_elem,
                out_elem,
                signed1,
                signed2,
            } => {
                let u0 = Self::read_vec(ctx, *src_lo);
                let u1 = Self::read_vec(ctx, *src_hi);
                let v0 = Self::read_vec(ctx, *src2_lo);
                let v1 = Self::read_vec(ctx, *src2_hi);
                let nbits = narrow_elem.bytes() * 8;
                let obits = out_elem.bytes() * 8;
                let olanes = (1024 / obits) as u8;
                let ex = |v: u64, signed: bool| -> i64 {
                    if signed {
                        let sh = 64 - nbits;
                        ((v << sh) as i64) >> sh
                    } else {
                        v as i64
                    }
                };
                let mut lo = [0u64; 16];
                let mut hi = [0u64; 16];
                for i in 0..olanes {
                    let plo = ex(Self::get_lane(&u0, i * 2, nbits), *signed1)
                        * ex(Self::get_lane(&v0, i * 2, nbits), *signed2)
                        + ex(Self::get_lane(&u1, i * 2, nbits), *signed1)
                            * ex(Self::get_lane(&v1, i * 2, nbits), *signed2);
                    let phi = ex(Self::get_lane(&u0, i * 2 + 1, nbits), *signed1)
                        * ex(Self::get_lane(&v0, i * 2 + 1, nbits), *signed2)
                        + ex(Self::get_lane(&u1, i * 2 + 1, nbits), *signed1)
                            * ex(Self::get_lane(&v1, i * 2 + 1, nbits), *signed2);
                    Self::set_lane(&mut lo, i, obits, plo as u64);
                    Self::set_lane(&mut hi, i, obits, phi as u64);
                }
                Self::write_vec(ctx, *dst_lo, lo);
                Self::write_vec(ctx, *dst_hi, hi);
            }

            OpKind::VPairReduceMul {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                src2,
                pair_elem,
                rt_elem,
                out_elem,
                signed1,
                signed2,
                acc,
            } => {
                let u0 = Self::read_vec(ctx, *src_lo);
                let u1 = Self::read_vec(ctx, *src_hi);
                let r = Self::read_vec(ctx, *src2);
                let pbits = pair_elem.bytes() * 8;
                let rbits = rt_elem.bytes() * 8;
                let obits = out_elem.bytes() * 8;
                let olanes = (1024 / obits) as u8;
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
                let exg = |v: u64, bits: u32, signed: bool| -> i64 {
                    if signed {
                        let sh = 64 - bits;
                        ((v << sh) as i64) >> sh
                    } else {
                        v as i64
                    }
                };
                let rt = |k: u8| exg(Self::get_lane(&r, k, rbits), rbits, *signed2);
                for i in 0..olanes {
                    let plo = exg(Self::get_lane(&u0, i * 2, pbits), pbits, *signed1) * rt(0)
                        + exg(Self::get_lane(&u1, i * 2, pbits), pbits, *signed1) * rt(1);
                    let phi = exg(Self::get_lane(&u0, i * 2 + 1, pbits), pbits, *signed1) * rt(2)
                        + exg(Self::get_lane(&u1, i * 2 + 1, pbits), pbits, *signed1) * rt(3);
                    let alo = if *acc {
                        Self::get_lane(&lo, i, obits) as i64
                    } else {
                        0
                    };
                    let ahi = if *acc {
                        Self::get_lane(&hi, i, obits) as i64
                    } else {
                        0
                    };
                    Self::set_lane(&mut lo, i, obits, alo.wrapping_add(plo) as u64);
                    Self::set_lane(&mut hi, i, obits, ahi.wrapping_add(phi) as u64);
                }
                Self::write_vec(ctx, *dst_lo, lo);
                Self::write_vec(ctx, *dst_hi, hi);
            }

            OpKind::VSlideReduceMul {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                src2,
                src_elem,
                rt_elem,
                out_elem,
                mode,
                signed1,
                signed2,
                sat,
                set_ovf,
                acc,
            } => {
                let v0 = Self::read_vec(ctx, *src_lo);
                let v1 = Self::read_vec(ctx, *src_hi);
                let r = Self::read_vec(ctx, *src2);
                let nbits = src_elem.bytes() * 8; // multiplicand width
                let rbits = rt_elem.bytes() * 8; // Rt sub-lane width
                let obits = out_elem.bytes() * 8; // output width
                let olanes = (1024 / obits) as u8;
                let ext = |v: u64, bits: u32, signed: bool| -> i64 {
                    if signed {
                        let sh = 64 - bits;
                        ((v << sh) as i64) >> sh
                    } else {
                        v as i64
                    }
                };
                // narrow multiplicand lane reader
                let m = |vec: &VecValue, lane: u8| {
                    ext(Self::get_lane(vec, lane, nbits), nbits, *signed1)
                };
                // Rt sub-lane reader (from the I32-broadcast `src2`)
                let rt = |lane: u8| ext(Self::get_lane(&r, lane, rbits), rbits, *signed2);
                let mut lo = if *acc {
                    Self::read_vec(ctx, *dst_lo)
                } else {
                    [0u64; 16]
                };
                let mut hi = if *acc && *mode != 2 {
                    Self::read_vec(ctx, *dst_hi)
                } else {
                    [0u64; 16]
                };
                let satn = |s: i64| -> (i64, bool) {
                    if *sat && obits < 64 {
                        let l = -(1i64 << (obits - 1));
                        let h = (1i64 << (obits - 1)) - 1;
                        (s.clamp(l, h), s < l || s > h)
                    } else {
                        (s, false)
                    }
                };
                let mut ovf = false;
                for i in 0..olanes {
                    let n0 = (2 * i) as u8; // narrow lane 2i
                    let n1 = (2 * i + 1) as u8; // narrow lane 2i+1
                    let rb0 = rt(n0); // Rt[(2i)%subs] via broadcast
                    let rb1 = rt(n1); // Rt[(2i+1)%subs]
                    match *mode {
                        0 => {
                            // _dv 2-tap sliding (pair -> pair)
                            let alo = if *acc {
                                Self::get_lane(&lo, i, obits) as i64
                            } else {
                                0
                            };
                            let s0 = alo
                                .wrapping_add(m(&v0, n0).wrapping_mul(rb0))
                                .wrapping_add(m(&v0, n1).wrapping_mul(rb1));
                            Self::set_lane(&mut lo, i, obits, s0 as u64);
                            let ahi = if *acc {
                                Self::get_lane(&hi, i, obits) as i64
                            } else {
                                0
                            };
                            let s1 = ahi
                                .wrapping_add(m(&v0, n1).wrapping_mul(rb0))
                                .wrapping_add(m(&v1, n0).wrapping_mul(rb1));
                            Self::set_lane(&mut hi, i, obits, s1 as u64);
                        }
                        1 => {
                            // vtmpy 3-tap sliding with a free (un-multiplied) addend tap
                            let alo = if *acc {
                                Self::get_lane(&lo, i, obits) as i64
                            } else {
                                0
                            };
                            let s0 = alo
                                .wrapping_add(m(&v0, n0).wrapping_mul(rb0))
                                .wrapping_add(m(&v0, n1).wrapping_mul(rb1))
                                .wrapping_add(m(&v1, n0));
                            Self::set_lane(&mut lo, i, obits, s0 as u64);
                            let ahi = if *acc {
                                Self::get_lane(&hi, i, obits) as i64
                            } else {
                                0
                            };
                            let s1 = ahi
                                .wrapping_add(m(&v0, n1).wrapping_mul(rb0))
                                .wrapping_add(m(&v1, n0).wrapping_mul(rb1))
                                .wrapping_add(m(&v1, n1));
                            Self::set_lane(&mut hi, i, obits, s1 as u64);
                        }
                        _ => {
                            // mode 2: pair -> single, straddle, saturated. Rt taps are
                            // fixed sub-lanes 0/1 (Rt.h[0], Rt.h[1]) read from the
                            // I32-broadcast src2.
                            let acc_v = if *acc {
                                ext(Self::get_lane(&lo, i, obits), obits, true)
                            } else {
                                0
                            };
                            let s = acc_v
                                .wrapping_add(m(&v0, n1).wrapping_mul(rt(0)))
                                .wrapping_add(m(&v1, n0).wrapping_mul(rt(1)));
                            let (sv, c) = satn(s);
                            ovf |= c;
                            Self::set_lane(&mut lo, i, obits, sv as u64);
                        }
                    }
                }
                Self::write_vec(ctx, *dst_lo, lo);
                if *mode != 2 {
                    Self::write_vec(ctx, *dst_hi, hi);
                }
                if *set_ovf && ovf {
                    Self::set_hex_ovf(ctx);
                }
            }

            OpKind::VRotReduceMulPair {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                src2,
                src_elem,
                rt_elem,
                out_elem,
                imm,
                mode,
                signed1,
                signed2,
                acc,
                abs_diff,
            } => {
                let v0 = Self::read_vec(ctx, *src_lo);
                let v1 = Self::read_vec(ctx, *src_hi);
                let r = Self::read_vec(ctx, *src2);
                let nbits = src_elem.bytes() * 8; // multiplicand width
                let rbits = rt_elem.bytes() * 8; // Rt sub-lane width
                let obits = out_elem.bytes() * 8; // output width (I32)
                let olanes = (1024 / obits) as u8;
                let ext = |v: u64, bits: u32, signed: bool| -> i64 {
                    if signed {
                        let sh = 64 - bits;
                        ((v << sh) as i64) >> sh
                    } else {
                        v as i64
                    }
                };
                // narrow multiplicand lane reader
                let m = |vec: &VecValue, lane: u8| {
                    ext(Self::get_lane(vec, lane, nbits), nbits, *signed1)
                };
                // Rt sub-lane reader (from the I32-broadcast `src2`)
                let rt = |lane: u8| ext(Self::get_lane(&r, lane, rbits), rbits, *signed2);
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
                // per-tap kernel: mul (a*b) or sum-of-abs-diff (|a-b|).
                let kern = |a: i64, b: i64| -> i64 {
                    if *abs_diff {
                        (a - b).abs()
                    } else {
                        a.wrapping_mul(b)
                    }
                };
                let im = (*imm as usize) & 1;
                for i in 0..olanes {
                    match *mode {
                        0 => {
                            // byte window, #u1 source-select + Rt byte rotate by -imm.
                            let base = (i as u8) * 4;
                            // sel = imm ? src_hi : src_lo (taps 0 and 2 of dst_lo/hi)
                            let sel: &VecValue = if im != 0 { &v1 } else { &v0 };
                            // rb(n) = Rt.byte[(n - imm) & 3]
                            let rb = |n: usize| rt(((n.wrapping_sub(im)) & 3) as u8);
                            let alo = if *acc {
                                ext(Self::get_lane(&lo, i, obits), obits, true)
                            } else {
                                0
                            };
                            let s0 = alo
                                .wrapping_add(kern(m(sel, base), rb(0)))
                                .wrapping_add(kern(m(&v0, base + 1), rb(1)))
                                .wrapping_add(kern(m(&v0, base + 2), rb(2)))
                                .wrapping_add(kern(m(&v0, base + 3), rb(3)));
                            Self::set_lane(&mut lo, i, obits, s0 as u64);
                            let ahi = if *acc {
                                ext(Self::get_lane(&hi, i, obits), obits, true)
                            } else {
                                0
                            };
                            let s1 = ahi
                                .wrapping_add(kern(m(&v1, base), rb(2)))
                                .wrapping_add(kern(m(&v1, base + 1), rb(3)))
                                .wrapping_add(kern(m(sel, base + 2), rb(0)))
                                .wrapping_add(kern(m(&v0, base + 3), rb(1)));
                            Self::set_lane(&mut hi, i, obits, s1 as u64);
                        }
                        _ => {
                            // mode 1: vdsaduh halfword window (imm ignored).
                            // r0 = Rt.uh[0] = t.h[0]; r1 = Rt.uh[1] = t.h[1].
                            let r0 = rt(0);
                            let r1 = rt(1);
                            let n0 = (i as u8) * 2; // halfword lane 2i
                            let n1 = (i as u8) * 2 + 1; // halfword lane 2i+1
                            let alo = if *acc {
                                ext(Self::get_lane(&lo, i, obits), obits, true)
                            } else {
                                0
                            };
                            let s0 = alo
                                .wrapping_add(kern(m(&v0, n0), r0))
                                .wrapping_add(kern(m(&v0, n1), r1));
                            Self::set_lane(&mut lo, i, obits, s0 as u64);
                            let ahi = if *acc {
                                ext(Self::get_lane(&hi, i, obits), obits, true)
                            } else {
                                0
                            };
                            let s1 = ahi
                                .wrapping_add(kern(m(&v0, n1), r0))
                                .wrapping_add(kern(m(&v1, n0), r1));
                            Self::set_lane(&mut hi, i, obits, s1 as u64);
                        }
                    }
                }
                Self::write_vec(ctx, *dst_lo, lo);
                Self::write_vec(ctx, *dst_hi, hi);
            }

            OpKind::VMulSubLane {
                dst,
                src1,
                src2,
                out_elem,
                sub_elem,
                odd,
                signed1,
                signed2,
                acc,
            } => {
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                let obits = out_elem.bytes() * 8;
                let sbits = sub_elem.bytes() * 8;
                let olanes = (1024 / obits) as u8;
                let ratio = (obits / sbits) as u8;
                let mut out = if *acc {
                    Self::read_vec(ctx, *dst)
                } else {
                    [0u64; 16]
                };
                let exts = |v: u64, bits: u32, signed: bool| -> i64 {
                    if signed {
                        let sh = 64 - bits;
                        ((v << sh) as i64) >> sh
                    } else {
                        v as i64
                    }
                };
                for i in 0..olanes {
                    let s1 = exts(Self::get_lane(&a, i, obits), obits, *signed1);
                    let sub_idx = i * ratio + if *odd { 1 } else { 0 };
                    let s2 = exts(Self::get_lane(&b, sub_idx, sbits), sbits, *signed2);
                    let accv = if *acc {
                        Self::get_lane(&out, i, obits) as i64
                    } else {
                        0
                    };
                    Self::set_lane(
                        &mut out,
                        i,
                        obits,
                        accv.wrapping_add(s1.wrapping_mul(s2)) as u64,
                    );
                }
                Self::write_vec(ctx, *dst, out);
            }

            OpKind::VMulSubLaneFrac {
                dst,
                src1,
                src2,
                out_elem,
                sub_elem,
                odd,
                signed1,
                signed2,
                shl1,
                rnd,
                shift,
                sat,
                acc,
                rnd2,
            } => {
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                let d = if *acc {
                    Self::read_vec(ctx, *dst)
                } else {
                    [0u64; 16]
                };
                let obits = out_elem.bytes() * 8;
                let sbits = sub_elem.bytes() * 8;
                let olanes = (1024 / obits) as u8;
                let ratio = (obits / sbits) as u8;
                let exf = |v: u64, bits: u32, signed: bool| -> i64 {
                    if signed {
                        let sh = 64 - bits;
                        ((v << sh) as i64) >> sh
                    } else {
                        v as i64
                    }
                };
                let mut out = [0u64; 16];
                for i in 0..olanes {
                    let s1 = exf(Self::get_lane(&a, i, obits), obits, *signed1);
                    let sub_idx = i * ratio + if *odd { 1 } else { 0 };
                    let s2 = exf(Self::get_lane(&b, sub_idx, sbits), sbits, *signed2);
                    let mut p = s1.wrapping_mul(s2);
                    if *shl1 {
                        p <<= 1;
                    }
                    if *acc {
                        // sacc: add the existing full-precision dst lane before shifting.
                        p += exf(Self::get_lane(&d, i, obits), obits, true);
                    }
                    if *rnd2 {
                        p = ((p >> (*shift - 1)) + 1) >> 1;
                    } else {
                        if *rnd && *shift > 0 {
                            p += 1i64 << (*shift - 1);
                        }
                        p >>= *shift;
                    }
                    if *sat && obits < 64 {
                        let lo = -(1i64 << (obits - 1));
                        let hi = (1i64 << (obits - 1)) - 1;
                        p = p.clamp(lo, hi);
                    }
                    Self::set_lane(&mut out, i, obits, p as u64);
                }
                Self::write_vec(ctx, *dst, out);
            }

            OpKind::VMulSubLaneSh {
                dst,
                src1,
                src2,
                out_elem,
                sub_elem,
                odd1,
                odd2,
                signed1,
                signed2,
                shl,
            } => {
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                let obits = out_elem.bytes() * 8;
                let sbits = sub_elem.bytes() * 8;
                let olanes = (1024 / obits) as u8;
                let ratio = (obits / sbits) as u8;
                let exts = |v: u64, bits: u32, signed: bool| -> i64 {
                    if signed {
                        let sh = 64 - bits;
                        ((v << sh) as i64) >> sh
                    } else {
                        v as i64
                    }
                };
                let mut out = [0u64; 16];
                for i in 0..olanes {
                    let i1 = i * ratio + if *odd1 { 1 } else { 0 };
                    let i2 = i * ratio + if *odd2 { 1 } else { 0 };
                    let s1 = exts(Self::get_lane(&a, i1, sbits), sbits, *signed1);
                    let s2 = exts(Self::get_lane(&b, i2, sbits), sbits, *signed2);
                    let p = s1.wrapping_mul(s2).wrapping_shl(*shl as u32);
                    Self::set_lane(&mut out, i, obits, p as u64);
                }
                Self::write_vec(ctx, *dst, out);
            }

            OpKind::VMulWord64Pair {
                dst_lo,
                dst_hi,
                src1,
                src2,
                mode,
            } => {
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                // word i: 32-bit lane; src2 sub-halfwords at 2i (even/uh0) and 2i+1 (odd/h1).
                let mut lo = [0u64; 16];
                let mut hi = [0u64; 16];
                let old_lo = if *mode == 1 {
                    Self::read_vec(ctx, *dst_lo)
                } else {
                    [0u64; 16]
                };
                let old_hi = if *mode == 1 {
                    Self::read_vec(ctx, *dst_hi)
                } else {
                    [0u64; 16]
                };
                for i in 0..32u8 {
                    let uw = Self::get_lane(&a, i, 32) as u32 as i32 as i64;
                    if *mode == 0 {
                        // vmpyewuh_64: src2.uh[2i] (low, unsigned).
                        let uh0 = (Self::get_lane(&b, i, 32) as u32 & 0xffff) as i64;
                        let prod = uw * uh0;
                        Self::set_lane(&mut hi, i, 32, (prod >> 16) as u32 as u64);
                        Self::set_lane(&mut lo, i, 32, (prod << 16) as u32 as u64);
                    } else {
                        // vmpyowh_64_acc: src2.h[2i+1] (high, signed), accumulate dst_hi.
                        let h1 = ((Self::get_lane(&b, i, 32) as u32) >> 16) as u16 as i16 as i64;
                        let acc_hi = Self::get_lane(&old_hi, i, 32) as u32 as i32 as i64;
                        let prod = uw * h1 + acc_hi;
                        Self::set_lane(&mut hi, i, 32, (prod >> 16) as u32 as u64);
                        let lo_h0 = ((Self::get_lane(&old_lo, i, 32) as u32) >> 16) & 0xffff;
                        let lo_h1 = (prod as u32) & 0xffff;
                        Self::set_lane(&mut lo, i, 32, ((lo_h1 << 16) | lo_h0) as u64);
                    }
                }
                Self::write_vec(ctx, *dst_lo, lo);
                Self::write_vec(ctx, *dst_hi, hi);
            }

            OpKind::VMulEvenWiden {
                dst,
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
                let olanes = (1024 / wbits) as u8;
                let mut out = if *acc {
                    Self::read_vec(ctx, *dst)
                } else {
                    [0u64; 16]
                };
                let ext = |v: u64, signed: bool| -> i64 {
                    if signed {
                        let sh = 64 - nbits;
                        ((v << sh) as i64) >> sh
                    } else {
                        v as i64
                    }
                };
                for i in 0..olanes {
                    let p = ext(Self::get_lane(&a, i * 2, nbits), *signed1)
                        .wrapping_mul(ext(Self::get_lane(&b, i * 2, nbits), *signed2));
                    let acc_v = if *acc {
                        Self::get_lane(&out, i, wbits) as i64
                    } else {
                        0
                    };
                    Self::set_lane(&mut out, i, wbits, acc_v.wrapping_add(p) as u64);
                }
                Self::write_vec(ctx, *dst, out);
            }

            OpKind::VReduceMul {
                dst,
                src1,
                src2,
                src1_elem,
                src2_elem,
                out_elem,
                taps,
                signed1,
                signed2,
                sat,
                set_ovf,
                acc,
            } => {
                let a = Self::read_vec(ctx, *src1);
                let b = Self::read_vec(ctx, *src2);
                let n1 = src1_elem.bytes() * 8;
                let n2 = src2_elem.bytes() * 8;
                let obits = out_elem.bytes() * 8;
                let olanes = (1024 / obits) as u8;
                let mut out = if *acc {
                    Self::read_vec(ctx, *dst)
                } else {
                    [0u64; 16]
                };
                let ext = |v: u64, bits: u32, signed: bool| -> i64 {
                    if signed {
                        let shift = 64 - bits;
                        ((v << shift) as i64) >> shift
                    } else {
                        v as i64
                    }
                };
                let mut ovf = false;
                for i in 0..olanes {
                    let mut s: i64 = if *acc {
                        // accumulator low `obits` bits, sign-extended for saturating sum.
                        ext(Self::get_lane(&out, i, obits), obits, true)
                    } else {
                        0
                    };
                    for k in 0..*taps {
                        let idx = i * *taps + k;
                        s = s.wrapping_add(
                            ext(Self::get_lane(&a, idx, n1), n1, *signed1).wrapping_mul(ext(
                                Self::get_lane(&b, idx, n2),
                                n2,
                                *signed2,
                            )),
                        );
                    }
                    if *sat && obits < 64 {
                        let lo = -(1i64 << (obits - 1));
                        let hi = (1i64 << (obits - 1)) - 1;
                        if s < lo || s > hi {
                            ovf = true;
                        }
                        s = s.clamp(lo, hi);
                    }
                    Self::set_lane(&mut out, i, obits, s as u64);
                }
                Self::write_vec(ctx, *dst, out);
                if *set_ovf && ovf {
                    Self::set_hex_ovf(ctx);
                }
            }

            OpKind::VMov { dst, src, width } => {
                let val = Self::read_vec(ctx, *src);
                if matches!(op.x86_hint, Some(X86OpHint::SseMov { .. })) {
                    let mut result = Self::read_vec(ctx, *dst);
                    let words = width.bytes() as usize / 8;
                    result[..words].copy_from_slice(&val[..words]);
                    Self::write_vec(ctx, *dst, result);
                } else if matches!(
                    op.x86_hint,
                    Some(X86OpHint::VexOp { .. } | X86OpHint::EvexOp { .. })
                ) && matches!(dst, VReg::Arch(ArchReg::X86(_)))
                {
                    let mut result = [0; 16];
                    let words = width.bytes() as usize / 8;
                    result[..words].copy_from_slice(&val[..words]);
                    Self::write_vec(ctx, *dst, result);
                } else {
                    Self::write_vec(ctx, *dst, val);
                }
            }

            OpKind::VShift {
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
                let mask = if elem_bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << elem_bits) - 1
                };
                let src_val = Self::read_vec(ctx, *src);
                let mut result = [0u64; 16];
                for lane in 0..*lanes {
                    let val = Self::get_lane(&src_val, lane, elem_bits);
                    let shifted = match shift {
                        ShiftOp::Lsl => (val << (amt % elem_bits)) & mask,
                        ShiftOp::Lsr => (val >> (amt % elem_bits)) & mask,
                        ShiftOp::Asr => {
                            // Sign-extend the element to i64 before the arithmetic
                            // shift (get_lane zero-extends), so high lanes are
                            // replicated with the element's sign bit, not 0.
                            let sv = if elem_bits >= 64 {
                                val as i64
                            } else {
                                let sh = 64 - elem_bits;
                                ((val << sh) as i64) >> sh
                            };
                            ((sv >> (amt % elem_bits)) as u64) & mask
                        }
                        _ => val,
                    };
                    Self::set_lane(&mut result, lane, elem_bits, shifted);
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VBroadcast {
                dst,
                scalar,
                elem,
                lanes,
            } => {
                // Splat the low `elem` bits of the scalar register into every lane.
                let elem_bits = elem.bytes() * 8;
                let val = ctx.read_vreg(*scalar);
                let mut result = [0u64; 16];
                for lane in 0..*lanes {
                    Self::set_lane(&mut result, lane, elem_bits, val);
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VInsertLane {
                dst,
                vec,
                scalar,
                lane,
                elem,
            } => {
                let mut value = Self::read_vec(ctx, *vec);
                Self::set_lane(&mut value, *lane, elem.bytes() * 8, ctx.read_vreg(*scalar));
                Self::write_vec(ctx, *dst, value);
            }

            OpKind::VExtractLane {
                dst,
                vec,
                lane,
                elem,
                sign,
            } => {
                let bits = elem.bytes() * 8;
                let raw = Self::get_lane(&Self::read_vec(ctx, *vec), *lane, bits);
                let value = if *sign == SignExtend::Sign && bits < 64 {
                    (((raw << (64 - bits)) as i64) >> (64 - bits)) as u64
                } else {
                    raw
                };
                ctx.write_vreg(*dst, value);
            }

            OpKind::VCmp {
                dst,
                src1,
                src2,
                cond,
                elem,
                lanes,
            } => {
                self.execute_vec_compare(ctx, *dst, *src1, *src2, *cond, *elem, *lanes, x86_hint);
            }

            OpKind::VShuffle {
                dst,
                src1,
                src2,
                indices,
                elem,
                lanes,
            } => {
                let first = Self::read_vec(ctx, *src1);
                let second = src2.map(|reg| Self::read_vec(ctx, reg));
                let selectors = Self::read_vec(ctx, *indices);
                let bits = elem.bytes() * 8;
                let mut result = [0u64; 16];
                for lane in 0..*lanes {
                    let index = Self::get_lane(&selectors, lane, bits);
                    let selected = if index < u64::from(*lanes) {
                        Self::get_lane(&first, index as u8, bits)
                    } else if let Some(second) = &second {
                        let second_index = index - u64::from(*lanes);
                        if second_index < u64::from(*lanes) {
                            Self::get_lane(second, second_index as u8, bits)
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    Self::set_lane(&mut result, lane, bits, selected);
                }
                Self::write_vec(ctx, *dst, result);
            }

            OpKind::VInterleave {
                dst,
                src1,
                src2,
                elem,
                lanes,
                block_lanes,
                high,
            } => {
                debug_assert!(*block_lanes != 0 && *block_lanes % 2 == 0);
                debug_assert!(*lanes % *block_lanes == 0);
                let old = Self::legacy_xmm_snapshot(ctx, *dst, x86_hint);
                let first = Self::read_vec(ctx, *src1);
                let second = Self::read_vec(ctx, *src2);
                let bits = elem.bytes() * 8;
                let half = *block_lanes / 2;
                let mut result = [0u64; 16];
                for lane in 0..*lanes {
                    let within_block = lane % *block_lanes;
                    let block_base = lane - within_block;
                    let source_lane = block_base + if *high { half } else { 0 } + within_block / 2;
                    let source = if within_block & 1 == 0 {
                        &first
                    } else {
                        &second
                    };
                    let selected = Self::get_lane(source, source_lane, bits);
                    Self::set_lane(&mut result, lane, bits, selected);
                }
                Self::write_vec(ctx, *dst, result);
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
            }

            OpKind::VByteShuffle {
                dst,
                src,
                control,
                lanes,
                block_lanes,
            } => {
                debug_assert!(block_lanes.is_power_of_two());
                debug_assert!(*block_lanes != 0 && *lanes % *block_lanes == 0);
                let old = Self::legacy_xmm_snapshot(ctx, *dst, x86_hint);
                let source = Self::read_vec(ctx, *src);
                let selectors = Self::read_vec(ctx, *control);
                let mut result = [0u64; 16];
                for lane in 0..*lanes {
                    let selector = Self::get_lane(&selectors, lane, 8) as u8;
                    let selected = if selector & 0x80 != 0 {
                        0
                    } else {
                        let block_base = (lane / *block_lanes) * *block_lanes;
                        let source_lane = block_base + (selector & (*block_lanes - 1));
                        Self::get_lane(&source, source_lane, 8)
                    };
                    Self::set_lane(&mut result, lane, 8, selected);
                }
                Self::write_vec(ctx, *dst, result);
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
            }

            OpKind::VHorizontalBin {
                dst,
                src1,
                src2,
                elem,
                lanes,
                block_lanes,
                subtract,
                saturating,
            } => {
                debug_assert!(*block_lanes != 0 && *block_lanes % 2 == 0);
                debug_assert!(*lanes % *block_lanes == 0);
                debug_assert!(matches!(elem, VecElementType::I16 | VecElementType::I32));
                debug_assert!(!*saturating || *elem == VecElementType::I16);
                let old = Self::legacy_xmm_snapshot(ctx, *dst, x86_hint);
                let first = Self::read_vec(ctx, *src1);
                let second = Self::read_vec(ctx, *src2);
                let bits = elem.bytes() * 8;
                let mask = (1u64 << bits) - 1;
                let calculate = |a: u64, b: u64| -> u64 {
                    if *saturating {
                        let shift = 64 - bits;
                        let lhs = ((a << shift) as i64) >> shift;
                        let rhs = ((b << shift) as i64) >> shift;
                        let value = if *subtract { lhs - rhs } else { lhs + rhs };
                        let low = -(1i64 << (bits - 1));
                        let high = (1i64 << (bits - 1)) - 1;
                        value.clamp(low, high) as u64 & mask
                    } else if *subtract {
                        a.wrapping_sub(b) & mask
                    } else {
                        a.wrapping_add(b) & mask
                    }
                };
                let mut result = [0u64; 16];
                let half = *block_lanes / 2;
                for block_base in (0..*lanes).step_by(*block_lanes as usize) {
                    for pair in 0..half {
                        let lhs_lane = block_base + pair * 2;
                        let rhs_lane = lhs_lane + 1;
                        Self::set_lane(
                            &mut result,
                            block_base + pair,
                            bits,
                            calculate(
                                Self::get_lane(&first, lhs_lane, bits),
                                Self::get_lane(&first, rhs_lane, bits),
                            ),
                        );
                        Self::set_lane(
                            &mut result,
                            block_base + half + pair,
                            bits,
                            calculate(
                                Self::get_lane(&second, lhs_lane, bits),
                                Self::get_lane(&second, rhs_lane, bits),
                            ),
                        );
                    }
                }
                Self::write_vec(ctx, *dst, result);
                Self::restore_legacy_xmm_upper(ctx, *dst, old);
            }

            OpKind::VLoad { dst, addr, width } => {
                let effective_addr = self.compute_address(ctx, addr);
                let mut buf = [0u8; 64];
                let size = width.bytes() as usize;
                memory.read(effective_addr, &mut buf[..size])?;

                let mut vec = if matches!(op.x86_hint, Some(X86OpHint::SseMov { .. })) {
                    Self::read_vec(ctx, *dst)
                } else {
                    [0u64; 16]
                };
                let words = (size + 7) / 8;
                for i in 0..words {
                    let start = i * 8;
                    let end = start + 8;
                    vec[i] = u64::from_le_bytes(buf[start..end].try_into().unwrap());
                }

                Self::write_vec(ctx, *dst, vec);
            }

            OpKind::PredVLoad {
                dst,
                cond,
                addr,
                width,
            } => {
                if ctx.read_vreg(*cond) & 1 != 0 {
                    let effective_addr = self.compute_address(ctx, addr);
                    let mut buf = [0u8; 64];
                    let size = width.bytes() as usize;
                    memory.read(effective_addr, &mut buf[..size])?;

                    let mut vec = [0u64; 16];
                    for (word, chunk) in buf[..size].chunks_exact(8).enumerate() {
                        vec[word] = u64::from_le_bytes(chunk.try_into().unwrap());
                    }
                    Self::write_vec(ctx, *dst, vec);
                }
            }

            OpKind::HvxArithmetic(op) => Self::hvx_arithmetic(ctx, *op),
            OpKind::HvxConvert(op) => Self::hvx_convert(ctx, *op),
            OpKind::HvxIndexed(op) => Self::hvx_indexed(ctx, memory, op)?,
            OpKind::HvxMemory(op) => Self::hvx_memory(ctx, memory, op)?,

            OpKind::VStore { src, addr, width } => {
                let effective_addr = self.compute_address(ctx, addr);
                let val = Self::read_vec(ctx, *src);

                let size = width.bytes() as usize;
                let mut buf = [0u8; 64];
                let words = (size + 7) / 8;
                for i in 0..words {
                    let start = i * 8;
                    let end = start + 8;
                    buf[start..end].copy_from_slice(&val[i].to_le_bytes());
                }

                memory.write(effective_addr, &buf[..size])?;
            }

            _ => return self.execute_op_sse4a(ctx, memory, op),
        }

        Ok(())
    }
}
