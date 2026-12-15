//! HVX predicate transfers, reductions, permutations, and histograms.

use super::super::PendingHist;
use super::{OpcodeEmitter, Registers};
use crate::isa::hexagon::opcode::Opcode;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{SrcOperand, VLaneOp, VecElementType, VecWidth};

impl OpcodeEmitter<'_> {
    pub(super) fn hvx_products(&mut self) -> bool {
        let op = self.dop.opcode;
        let Registers {
            rs, rd_n, rx_n, rd, ..
        } = self.regs;
        match op {
            // HVX Q<->V and Q<->R bridge ops (vand* family)
            // vandvqv:  Vd.b[i] = Qv.bit[i]        ? Vu.b[i] : 0
            // vandvnqv: Vd.b[i] = (!Qv.bit[i])     ? Vu.b[i] : 0
            // Fields (from opcode_generated.rs): d=Vd, u=Vu, v=Qv (matches the sem
            // in hvx_cmp.rs which reads qread_new(self.field(d, b'v')) / vread(self.field(d, b'u'))).
            Opcode::V6_vandvqv | Opcode::V6_vandvnqv => {
                let negate = matches!(op, Opcode::V6_vandvnqv);
                self.emit(OpKind::VMaskZero {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    mask_q: self.lifter.hex_q(self.field(b'v')),
                    src: self.lifter.hex_v(self.field(b'u')),
                    negate,
                    oracc: false,
                });
            }

            // vandqrt:  Vd.ub[i] = Qu.bit[i]    ? Rt.byte[i%4] : 0
            // vandnqrt: Vd.ub[i] = (!Qu.bit[i]) ? Rt.byte[i%4] : 0
            // Fields: d=Vd, t=Rt, u=Qu. Compose a per-byte Rt-replicated vector
            // (VBroadcast of Rt as 32x I32 lanes => byte[i]=Rt.byte[i%4]), then
            // gate it by the Q mask. Mirrors the sem (qread_new(self.field(d, b'u')),
            // r(self.field(d, b't'))).
            Opcode::V6_vandqrt | Opcode::V6_vandnqrt => {
                let negate = matches!(op, Opcode::V6_vandnqrt);
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::VBroadcast {
                    dst: t,
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I32,
                    lanes: 32,
                });
                self.emit(OpKind::VMaskZero {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    mask_q: self.lifter.hex_q(self.field(b'u')),
                    src: t,
                    negate,
                    oracc: false,
                });
            }

            // vandvrt:  Qd.bit[i] = (Vu.ub[i] & Rt.byte[i%4]) != 0
            // Fields: d=Qd, t=Rt, u=Vu. VBroadcast Rt to per-byte, then build the
            // Q predicate via the per-byte AND test. Mirrors the sem (vread(self.field(d,
            // b'u')), r(self.field(d, b't')), set_q(self.field(d, b'd'))).
            Opcode::V6_vandvrt => {
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::VBroadcast {
                    dst: t,
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I32,
                    lanes: 32,
                });
                self.emit(OpKind::VQFromVAndR {
                    dst: self.lifter.hex_q(self.field(b'd')),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: t,
                    oracc: false,
                });
            }

            // HVX Q<->V / V<->Q OR-accumulating bridges (vand*_acc)
            // vandqrt_acc / vandnqrt_acc: Vx.ub[i] |= (Qu.bit[i] ^ neg) ? Rt.b[i%4] : 0.
            // Fields: x=Vx (RMW dest), t=Rt, u=Qu (sem/hvx_misc.rs).
            Opcode::V6_vandqrt_acc | Opcode::V6_vandnqrt_acc => {
                let negate = matches!(op, Opcode::V6_vandnqrt_acc);
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::VBroadcast {
                    dst: t,
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I32,
                    lanes: 32,
                });
                self.emit(OpKind::VMaskZero {
                    dst: self.lifter.hex_v(self.field(b'x')),
                    mask_q: self.lifter.hex_q(self.field(b'u')),
                    src: t,
                    negate,
                    oracc: true,
                });
            }
            // vandvrt_acc: Qx.bit[i] |= (Vu.ub[i] & Rt.b[i%4]) != 0.
            // Fields: x=Qx (RMW dest), t=Rt, u=Vu (sem/hvx_misc.rs).
            Opcode::V6_vandvrt_acc => {
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::VBroadcast {
                    dst: t,
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I32,
                    lanes: 32,
                });
                self.emit(OpKind::VQFromVAndR {
                    dst: self.lifter.hex_q(self.field(b'x')),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: t,
                    oracc: true,
                });
            }

            // HVX Q-predicated conditional add/sub (vadd*q / vadd*nq)
            // `if (Qv[!]) Vx {+,-}= Vu`: read-modify-write of Vx, per-byte masked
            // by Qv covering each elem-wide lane. Fields x=Vx, u=Vu, v=Qv (the
            // OLD architectural Q; no in-packet forwarding) (sem/hvx_predop.rs).
            Opcode::V6_vaddbq
            | Opcode::V6_vaddbnq
            | Opcode::V6_vaddhq
            | Opcode::V6_vaddhnq
            | Opcode::V6_vaddwq
            | Opcode::V6_vaddwnq
            | Opcode::V6_vsubbq
            | Opcode::V6_vsubbnq
            | Opcode::V6_vsubhq
            | Opcode::V6_vsubhnq
            | Opcode::V6_vsubwq
            | Opcode::V6_vsubwnq => {
                let (elem, lanes, sub, negate) = match op {
                    Opcode::V6_vaddbq => (VecElementType::I8, 128, false, false),
                    Opcode::V6_vaddbnq => (VecElementType::I8, 128, false, true),
                    Opcode::V6_vaddhq => (VecElementType::I16, 64, false, false),
                    Opcode::V6_vaddhnq => (VecElementType::I16, 64, false, true),
                    Opcode::V6_vaddwq => (VecElementType::I32, 32, false, false),
                    Opcode::V6_vaddwnq => (VecElementType::I32, 32, false, true),
                    Opcode::V6_vsubbq => (VecElementType::I8, 128, true, false),
                    Opcode::V6_vsubbnq => (VecElementType::I8, 128, true, true),
                    Opcode::V6_vsubhq => (VecElementType::I16, 64, true, false),
                    Opcode::V6_vsubhnq => (VecElementType::I16, 64, true, true),
                    Opcode::V6_vsubwq => (VecElementType::I32, 32, true, false),
                    // V6_vsubwnq
                    _ => (VecElementType::I32, 32, true, true),
                };
                self.emit(OpKind::VLaneCond {
                    dst: self.lifter.hex_v(self.field(b'x')),
                    src: self.lifter.hex_v(self.field(b'u')),
                    mask_q: self.lifter.hex_q(self.field(b'v')),
                    elem,
                    lanes,
                    sub,
                    negate,
                });
            }

            // HVX carry add/sub (vadd/vsub(Vu.w,Vv.w,Qx):carry + variants)
            // carry: Qx carries in AND out (field x). carryo: cin=0 (subcarryo
            // cin=1), carry-out to a separate Qe (field e). carrysat: cin from Qs
            // (field s), no carry-out, signed sat_32 (sem/hvx_carry.rs).
            Opcode::V6_vaddcarry | Opcode::V6_vsubcarry => {
                let sub = matches!(op, Opcode::V6_vsubcarry);
                self.emit(OpKind::VCarry {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    q_inout: self.lifter.hex_q(self.field(b'x')),
                    sub,
                    has_cin: true,
                    cin0: false,
                    has_cout: true,
                    sat: false,
                });
            }
            Opcode::V6_vaddcarryo | Opcode::V6_vsubcarryo => {
                let sub = matches!(op, Opcode::V6_vsubcarryo);
                self.emit(OpKind::VCarry {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    q_inout: self.lifter.hex_q(self.field(b'e')),
                    sub,
                    has_cin: false,
                    cin0: sub, // subcarryo uses cin=1 (Vu + ~Vv + 1)
                    has_cout: true,
                    sat: false,
                });
            }
            Opcode::V6_vaddcarrysat => {
                self.emit(OpKind::VCarry {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    q_inout: self.lifter.hex_q(self.field(b's')),
                    sub: false,
                    has_cin: true,
                    cin0: false,
                    has_cout: false,
                    sat: true,
                });
            }

            // HVX vswap: Vdd = vswap(Qt, Vu, Vv) (pair Q-blend)
            // v[0].b[i]=Qt[i]?Vu:Vv; v[1].b[i]=Qt[i]?Vv:Vu. Fields d=Vdd, t=Qt,
            // u=Vu, v=Vv (sem/hvx_permx.rs). The encoded pair base is even.
            Opcode::V6_vswap => {
                let dd = self.field(b'd');
                self.emit(OpKind::VSwap {
                    dst_lo: self.lifter.hex_v(dd),
                    dst_hi: self.lifter.hex_v(dd + 1),
                    mask_q: self.lifter.hex_q(self.field(b't')),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                });
            }

            // HVX scalar-predicated move / combine (vcmov / vccombine)
            // vcmov:   if (Ps.lsb)  Vd = Vu                 (vncmov: if !Ps)
            // vccombine: if (Ps)   Vdd.v[0]=Vv, Vdd.v[1]=Vu (vnccombine: if !Ps)
            // CANCEL (no write) when false. Fields s=Ps, u=Vu, v=Vv, d=Vd/Vdd
            // (sem/hvx_predop.rs).
            Opcode::V6_vcmov | Opcode::V6_vncmov => {
                let negate = matches!(op, Opcode::V6_vncmov);
                self.emit(OpKind::VCondMove {
                    dst_lo: self.lifter.hex_v(self.field(b'd')),
                    dst_hi: None,
                    src_lo: self.lifter.hex_v(self.field(b'u')),
                    src_hi: self.lifter.hex_v(self.field(b'u')),
                    pred: self.lifter.hex_pred(self.field(b's')),
                    negate,
                });
            }
            Opcode::V6_vccombine | Opcode::V6_vnccombine => {
                let negate = matches!(op, Opcode::V6_vnccombine);
                let dd = self.field(b'd');
                self.emit(OpKind::VCondMove {
                    dst_lo: self.lifter.hex_v(dd),           // Vdd.v[0] = Vv (low)
                    dst_hi: Some(self.lifter.hex_v(dd + 1)), // Vdd.v[1] = Vu (high)
                    src_lo: self.lifter.hex_v(self.field(b'v')),
                    src_hi: self.lifter.hex_v(self.field(b'u')),
                    pred: self.lifter.hex_pred(self.field(b's')),
                    negate,
                });
            }

            // HVX Q prefix-sum (vprefixqb/qh/qw)
            // Vd.<e>[i] = running popcount of Q bits over all bytes at byte index
            // < (i+1)*ebytes. Fields d=Vd, v=Qv (sem/hvx_misc.rs).
            Opcode::V6_vprefixqb => self.emit(OpKind::VPrefixSumQ {
                dst: self.lifter.hex_v(self.field(b'd')),
                mask_q: self.lifter.hex_q(self.field(b'v')),
                elem: VecElementType::I8,
                lanes: 128,
            }),
            Opcode::V6_vprefixqh => self.emit(OpKind::VPrefixSumQ {
                dst: self.lifter.hex_v(self.field(b'd')),
                mask_q: self.lifter.hex_q(self.field(b'v')),
                elem: VecElementType::I16,
                lanes: 64,
            }),
            Opcode::V6_vprefixqw => self.emit(OpKind::VPrefixSumQ {
                dst: self.lifter.hex_v(self.field(b'd')),
                mask_q: self.lifter.hex_q(self.field(b'v')),
                elem: VecElementType::I32,
                lanes: 32,
            }),

            // more HVX integer multiply variants.
            //
            // vmpyuhe: even unsigned-halfword * scalar unsigned-halfword
            // sem (hvx_mpyv.rs): Vd.uw[i] = Vu.uw[i].uh[0] * Rt.uh[0]  (the LOW,
            // even halfword of each word lane times Rt's low halfword), and the
            // `_acc` form wraps `Vx.uw[i] += ...`. VMulEvenWiden multiplies the
            // EVEN narrow sub-lane (index 2i) of each double-wide output lane:
            // with src_elem=I16 it reads a.half[2i]=Vu.uw[i].uh[0]. Broadcasting
            // Rt as I32 word lanes makes b.half[2i]=Rt.half[0]=Rt.uh[0], so the
            // even-lane product matches exactly. Both operands unsigned. The acc
            // path reads `get_lane(out,i,32)` (zero-extended) and `wrapping_add`s,
            // identical to the sem's wrapping unsigned-word accumulate. dst base
            // = self.field('d') (plain) / self.field('x') (_acc).
            Opcode::V6_vmpyuhe | Opcode::V6_vmpyuhe_acc => {
                let acc = matches!(op, Opcode::V6_vmpyuhe_acc);
                let dst = if acc {
                    self.lifter.hex_v(rx_n)
                } else {
                    self.lifter.hex_v(self.field(b'd'))
                };
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::VBroadcast {
                    dst: t,
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I32,
                    lanes: 32,
                });
                self.emit(OpKind::VMulEvenWiden {
                    dst,
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: t,
                    src_elem: VecElementType::I16,
                    signed1: false,
                    signed2: false,
                    acc,
                });
            }

            // ---- vmpyiwb / vmpyiwub / vmpyiwh: word * scalar sub-element, low 32
            // sem (hvx_mpy.rs / hvx_mpys.rs): per word lane i,
            //   vmpyiwb   Vd.w[i] = Vu.w[i] * Rt.b[i%4]   (signed byte)
            //   vmpyiwub  Vd.w[i] = Vu.w[i] * Rt.ub[i%4]  (unsigned byte)
            //   vmpyiwh   Vd.w[i] = Vu.w[i] * Rt.h[i%2]   (signed half)
            // keeping the LOW 32 bits, and the `_acc` form adds the (sign-extended)
            // existing word lane. Broadcasting Rt as I32 word lanes makes the temp
            // word i equal Rt, so for a 1-tap VReduceMul (out_elem=I32, olanes=32)
            // the per-lane src2 sub-element read at idx=i is:
            //   src2_elem=I8  -> byte  i of the temp = Rt.byte[i%4]
            //   src2_elem=I16 -> half  i of the temp = Rt.half[i%2]
            // exactly the sem's `rt_*(rt, i%4)` / `rt_*(rt, i%2)` reuse. src1_elem
            // =I32 reads Vu.w[i]. The product's low 32 bits are signedness-
            // independent, and VReduceMul masks the i64 sum to 32 bits (== sem's
            // `as u32`); the acc path sign-extends the 32-bit lane (== sem's
            // `get_w_signed`). dst base = self.field('d') (plain) / self.field('x') (_acc).
            Opcode::V6_vmpyiwb
            | Opcode::V6_vmpyiwb_acc
            | Opcode::V6_vmpyiwub
            | Opcode::V6_vmpyiwub_acc
            | Opcode::V6_vmpyiwh
            | Opcode::V6_vmpyiwh_acc => {
                let acc = matches!(
                    op,
                    Opcode::V6_vmpyiwb_acc | Opcode::V6_vmpyiwub_acc | Opcode::V6_vmpyiwh_acc
                );
                let (src2_elem, signed2) = match op {
                    Opcode::V6_vmpyiwb | Opcode::V6_vmpyiwb_acc => (VecElementType::I8, true),
                    Opcode::V6_vmpyiwub | Opcode::V6_vmpyiwub_acc => (VecElementType::I8, false),
                    // vmpyiwh (signed half)
                    _ => (VecElementType::I16, true),
                };
                let base = if acc { rx_n } else { rd_n };
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::VBroadcast {
                    dst: t,
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I32,
                    lanes: 32,
                });
                self.emit(OpKind::VReduceMul {
                    dst: self.lifter.hex_v(base),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: t,
                    src1_elem: VecElementType::I32,
                    src2_elem,
                    out_elem: VecElementType::I32,
                    taps: 1,
                    signed1: true,
                    signed2,
                    sat: false,
                    set_ovf: false,
                    acc,
                });
            }

            // vmpyihb: integer halfword * scalar signed byte, low 16
            // sem (hvx_mpy.rs / hvx_mpys.rs): per halfword lane i,
            //   Vd.h[i] = Vu.h[i] * Rt.b[i%4]   (low 16 bits), `_acc` adds the
            //   (sign-extended) existing halfword lane.
            // A 1-tap VReduceMul with out_elem=I16 (olanes=64) reads, for lane i,
            // src1 half i (Vu.h[i]) and src2 byte i. Broadcasting Rt as I32 word
            // lanes makes byte i of the temp = Rt.byte[i%4], exactly matching the
            // sem's `rt_sb(rt, i%4)` where i is the halfword index (the output lane
            // index == the byte index passed to get_lane). Low 16 bits are
            // signedness-independent; VReduceMul masks to 16 bits and the acc path
            // sign-extends the 16-bit lane (== sem's `get_h_signed`).
            Opcode::V6_vmpyihb | Opcode::V6_vmpyihb_acc => {
                let acc = matches!(op, Opcode::V6_vmpyihb_acc);
                let base = if acc { rx_n } else { rd_n };
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::VBroadcast {
                    dst: t,
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I32,
                    lanes: 32,
                });
                self.emit(OpKind::VReduceMul {
                    dst: self.lifter.hex_v(base),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: t,
                    src1_elem: VecElementType::I16,
                    src2_elem: VecElementType::I8,
                    out_elem: VecElementType::I16,
                    taps: 1,
                    signed1: true,
                    signed2: true,
                    sat: false,
                    set_ovf: false,
                    acc,
                });
            }

            // vmpyie/vmpyio: word * (even/odd) sub-halfword of Vv, low 32
            // sem (hvx_mpys.rs): per word lane i (out_elem=I32),
            //   V6_vmpyiewuh:      Vd.w[i] = sw(Vu,i) * uh(Vv, 2i)     (even, UNsigned hw)
            //   V6_vmpyiewuh_acc:  Vx.w[i] += sw(Vu,i) * uh(Vv, 2i)
            //   V6_vmpyiowh:       Vd.w[i] = sw(Vu,i) * sh(Vv, 2i+1)   (odd, signed hw)
            //   V6_vmpyiewh_acc:   Vx.w[i] += sw(Vu,i) * sh(Vv, 2i)    (even, signed hw)
            // VMulSubLane with out_elem=I32 (olanes=32), sub_elem=I16 (ratio=2)
            // reads src1 word lane i (== sw(Vu,i)) and src2 sub-half index
            // i*2 + (odd?1:0) — exactly the even (2i) / odd (2i+1) halfword of
            // word lane i of Vv. signed1=true (sw); signed2 selects uh vs sh.
            // The product's low 32 bits match the sem's `as u32`; the acc path
            // sign-extends the 32-bit lane (== sem's `get_w_signed`). dst base =
            // self.field('d') (plain) / self.field('x') (_acc). There is no non-acc vmpyiewh.
            Opcode::V6_vmpyiewuh
            | Opcode::V6_vmpyiewuh_acc
            | Opcode::V6_vmpyiowh
            | Opcode::V6_vmpyiewh_acc => {
                let acc = matches!(op, Opcode::V6_vmpyiewuh_acc | Opcode::V6_vmpyiewh_acc);
                let (odd, signed2) = match op {
                    // even, unsigned halfword
                    Opcode::V6_vmpyiewuh | Opcode::V6_vmpyiewuh_acc => (false, false),
                    // odd, signed halfword
                    Opcode::V6_vmpyiowh => (true, true),
                    // even, signed halfword (vmpyiewh_acc)
                    _ => (false, true),
                };
                let base = if acc { rx_n } else { rd_n };
                self.emit(OpKind::VMulSubLane {
                    dst: self.lifter.hex_v(base),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    out_elem: VecElementType::I32,
                    sub_elem: VecElementType::I16,
                    odd,
                    signed1: true,
                    signed2,
                    acc,
                });
            }

            // vmpa scalar-pair byte/half multiply-add (vmpabus/abuu/
            // ahb/auhb + _acc). Source is a register PAIR Vuu = (V[u], V[u+1]);
            // the scalar Rt's 4 sub-elements are reused per output lane. The sem
            // (hvx_mpys.rs) computes, per output lane i:
            //   dst_lo[i] = Vuu0.narrow[2i]   * Rt.sub[0] + Vuu1.narrow[2i]   * Rt.sub[1]
            //   dst_hi[i] = Vuu0.narrow[2i+1] * Rt.sub[2] + Vuu1.narrow[2i+1] * Rt.sub[3]
            // which is EXACTLY OpKind::VPairReduceMul with src_lo=Vuu0=V[u],
            // src_hi=Vuu1=V[u+1], src2 = an I32-broadcast of Rt (so src2.byte[k] =
            // Rt.byte[k%4], hence sub[0..3] = Rt.byte[0..3], matching rt_sb/rt_ub
            // index 0..3). pair_elem = the narrow source width, rt_elem = the Rt
            // sub width, out_elem = the (doubled) result width. The acc forms read
            // the existing dst lane and wrapping-add the low out_elem bits — the
            // sem's get_h_signed/get_w_signed read + `as u16`/`as u32` store keep
            // the same low bits (signed-read vs unsigned-read only differ above the
            // stored width, which is masked off). dst pair base = self.field('d') plain /
            // self.field('x') for _acc.
            //   vmpabus(_acc): Vuu.ub * Rt.b  -> .h  (s1=u, s2=s, i8/i8/i16)
            //   vmpabuu(_acc): Vuu.ub * Rt.ub -> .uh (s1=u, s2=u, i8/i8/i16)
            //   vmpahb(_acc):  Vuu.h  * Rt.b  -> .w  (s1=s, s2=s, i16/i8/i32)
            //   vmpauhb(_acc): Vuu.uh * Rt.b  -> .w  (s1=u, s2=s, i16/i8/i32)
            Opcode::V6_vmpabus
            | Opcode::V6_vmpabus_acc
            | Opcode::V6_vmpabuu
            | Opcode::V6_vmpabuu_acc
            | Opcode::V6_vmpahb
            | Opcode::V6_vmpahb_acc
            | Opcode::V6_vmpauhb
            | Opcode::V6_vmpauhb_acc => {
                let acc = matches!(
                    op,
                    Opcode::V6_vmpabus_acc
                        | Opcode::V6_vmpabuu_acc
                        | Opcode::V6_vmpahb_acc
                        | Opcode::V6_vmpauhb_acc
                );
                let (pair_elem, rt_elem, out_elem, signed1, signed2) = match op {
                    Opcode::V6_vmpabus | Opcode::V6_vmpabus_acc => (
                        VecElementType::I8,
                        VecElementType::I8,
                        VecElementType::I16,
                        false,
                        true,
                    ),
                    Opcode::V6_vmpabuu | Opcode::V6_vmpabuu_acc => (
                        VecElementType::I8,
                        VecElementType::I8,
                        VecElementType::I16,
                        false,
                        false,
                    ),
                    Opcode::V6_vmpahb | Opcode::V6_vmpahb_acc => (
                        VecElementType::I16,
                        VecElementType::I8,
                        VecElementType::I32,
                        true,
                        true,
                    ),
                    // V6_vmpauhb(_acc)
                    _ => (
                        VecElementType::I16,
                        VecElementType::I8,
                        VecElementType::I32,
                        false,
                        true,
                    ),
                };
                let base = if acc { rx_n } else { rd_n };
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::VBroadcast {
                    dst: t,
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I32,
                    lanes: 32,
                });
                self.emit(OpKind::VPairReduceMul {
                    dst_lo: self.lifter.hex_v(base),
                    dst_hi: self.lifter.hex_v(base + 1),
                    src_lo: self.lifter.hex_v(self.field(b'u')),
                    src_hi: self.lifter.hex_v(self.field(b'u') + 1),
                    src2: t,
                    pair_elem,
                    rt_elem,
                    out_elem,
                    signed1,
                    signed2,
                    acc,
                });
            }

            // vmpa cross-PAIR byte multiply-add (vmpabusv/vmpabuuv).
            // BOTH source operands are register PAIRS Vuu=(V[u],V[u+1]) and
            // Vvv=(V[v],V[v+1]). The sem (hvx_mpys.rs) computes, per output
            // halfword lane i (0..64), with narrow byte lanes 2i / 2i+1:
            //   dst_lo[i] = Vuu0.b[2i]   * Vvv0.b[2i]   + Vuu1.b[2i]   * Vvv1.b[2i]
            //   dst_hi[i] = Vuu0.b[2i+1] * Vvv0.b[2i+1] + Vuu1.b[2i+1] * Vvv1.b[2i+1]
            // which is EXACTLY OpKind::VPairPairReduceMul with src=(Vuu0,Vuu1),
            // src2=(Vvv0,Vvv1), narrow_elem=I8, out_elem=I16. No accumulate.
            //   vmpabusv: Vuu.ub * Vvv.b  -> .h  (signed1=false, signed2=true)
            //   vmpabuuv: Vuu.ub * Vvv.ub -> .h  (signed1=false, signed2=false)
            Opcode::V6_vmpabusv | Opcode::V6_vmpabuuv => {
                let signed2 = matches!(op, Opcode::V6_vmpabusv);
                self.emit(OpKind::VPairPairReduceMul {
                    dst_lo: self.lifter.hex_v(rd_n),
                    dst_hi: self.lifter.hex_v(rd_n + 1),
                    src_lo: self.lifter.hex_v(self.field(b'u')),
                    src_hi: self.lifter.hex_v(self.field(b'u') + 1),
                    src2_lo: self.lifter.hex_v(self.field(b'v')),
                    src2_hi: self.lifter.hex_v(self.field(b'v') + 1),
                    narrow_elem: VecElementType::I8,
                    out_elem: VecElementType::I16,
                    signed1: false,
                    signed2,
                });
            }

            // cross-register SLIDING-WINDOW reduces (sem/hvx_rmpy.rs),
            // modeled by OpKind::VSlideReduceMul. The source is a register PAIR
            // Vuu=(V[u],V[u+1]); the window straddles the pair boundary so that
            // V[u+1] supplies the elements that slide into the high output reg.
            // Rt is I32-broadcast into an SSA temp `t` so that t.byte[n]=Rt.byte
            // [n%4] / t.h[n]=Rt.h[n%2], matching the sem's lane-indexed Rt reuse.
            //
            // --- _dv 2-tap sliding (mode 0, pair -> pair) ---------------------
            //   vdmpyhb_dv : Vuu.h(s)  * Rt.b(s) -> .w  (src I16, out I32)
            //   vdmpybus_dv: Vuu.ub(u) * Rt.b(s) -> .h  (src I8,  out I16)
            // Per word/half lane i:
            //   o0[i] = v0.n[2i]*Rt[(2i)%4]   + v0.n[2i+1]*Rt[(2i+1)%4]
            //   o1[i] = v0.n[2i+1]*Rt[(2i)%4] + v1.n[2i]*Rt[(2i+1)%4]
            // reading t.byte[2i]/[2i+1] picks Rt.byte[(2i)%4]/[(2i+1)%4]. dst pair
            // base = self.field('d') plain / self.field('x') for _acc; acc wraps-adds the lane.
            Opcode::V6_vdmpyhb_dv
            | Opcode::V6_vdmpyhb_dv_acc
            | Opcode::V6_vdmpybus_dv
            | Opcode::V6_vdmpybus_dv_acc => {
                let acc = matches!(op, Opcode::V6_vdmpyhb_dv_acc | Opcode::V6_vdmpybus_dv_acc);
                let (src_elem, out_elem, signed1) = match op {
                    Opcode::V6_vdmpyhb_dv | Opcode::V6_vdmpyhb_dv_acc => {
                        (VecElementType::I16, VecElementType::I32, true)
                    }
                    // V6_vdmpybus_dv(_acc): Vuu.ub
                    _ => (VecElementType::I8, VecElementType::I16, false),
                };
                let base = if acc { rx_n } else { rd_n };
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::VBroadcast {
                    dst: t,
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I32,
                    lanes: 32,
                });
                self.emit(OpKind::VSlideReduceMul {
                    dst_lo: self.lifter.hex_v(base),
                    dst_hi: self.lifter.hex_v(base + 1),
                    src_lo: self.lifter.hex_v(self.field(b'u')),
                    src_hi: self.lifter.hex_v(self.field(b'u') + 1),
                    src2: t,
                    src_elem,
                    rt_elem: VecElementType::I8,
                    out_elem,
                    mode: 0,
                    signed1,
                    signed2: true, // Rt.b is signed (rt_sb)
                    sat: false,
                    set_ovf: false,
                    acc,
                });
            }

            // --- vtmpy 3-tap sliding with FREE addend (mode 1, pair -> pair) ---
            //   vtmpyb  : Vuu.b(s)  * Rt.b(s) -> .h  (src I8,  out I16)
            //   vtmpybus: Vuu.ub(u) * Rt.b(s) -> .h  (src I8,  out I16)
            //   vtmpyhb : Vuu.h(s)  * Rt.b(s) -> .w  (src I16, out I32)
            // Per lane i, the third (un-multiplied) addend is v1.n[2i] (lo) /
            // v1.n[2i+1] (hi); the sem reads it with the SAME signedness as the
            // multiplicand, which VSlideReduceMul's `signed1` reader matches.
            Opcode::V6_vtmpyb
            | Opcode::V6_vtmpyb_acc
            | Opcode::V6_vtmpybus
            | Opcode::V6_vtmpybus_acc
            | Opcode::V6_vtmpyhb
            | Opcode::V6_vtmpyhb_acc => {
                let acc = matches!(
                    op,
                    Opcode::V6_vtmpyb_acc | Opcode::V6_vtmpybus_acc | Opcode::V6_vtmpyhb_acc
                );
                let (src_elem, out_elem, signed1) = match op {
                    Opcode::V6_vtmpyb | Opcode::V6_vtmpyb_acc => {
                        (VecElementType::I8, VecElementType::I16, true)
                    }
                    Opcode::V6_vtmpybus | Opcode::V6_vtmpybus_acc => {
                        (VecElementType::I8, VecElementType::I16, false)
                    }
                    // V6_vtmpyhb(_acc): Vuu.h
                    _ => (VecElementType::I16, VecElementType::I32, true),
                };
                let base = if acc { rx_n } else { rd_n };
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::VBroadcast {
                    dst: t,
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I32,
                    lanes: 32,
                });
                self.emit(OpKind::VSlideReduceMul {
                    dst_lo: self.lifter.hex_v(base),
                    dst_hi: self.lifter.hex_v(base + 1),
                    src_lo: self.lifter.hex_v(self.field(b'u')),
                    src_hi: self.lifter.hex_v(self.field(b'u') + 1),
                    src2: t,
                    src_elem,
                    rt_elem: VecElementType::I8,
                    out_elem,
                    mode: 1,
                    signed1,
                    signed2: true, // Rt.b is signed (rt_sb)
                    sat: false,
                    set_ovf: false,
                    acc,
                });
            }

            // --- pair -> SINGLE straddle, saturated (mode 2) ------------------
            //   vdmpyhisat   : Vuu.h(s) * Rt.h(s)  -> .w :sat  (Rt.h signed)
            //   vdmpyhsuisat : Vuu.h(s) * Rt.uh(u) -> .w :sat  (Rt.uh unsigned)
            // Per word lane i: o[i] = v0.h[2i+1]*Rt.h[0] + v1.h[2i]*Rt.h[1], sat32.
            // Rt.h[0]/Rt.h[1] = t.h[0]/t.h[1] from the I32 broadcast (rt_elem I16).
            Opcode::V6_vdmpyhisat
            | Opcode::V6_vdmpyhisat_acc
            | Opcode::V6_vdmpyhsuisat
            | Opcode::V6_vdmpyhsuisat_acc => {
                let acc = matches!(op, Opcode::V6_vdmpyhisat_acc | Opcode::V6_vdmpyhsuisat_acc);
                // vdmpyhsuisat: Rt.uh is unsigned; vdmpyhisat: Rt.h signed.
                let signed2 = matches!(op, Opcode::V6_vdmpyhisat | Opcode::V6_vdmpyhisat_acc);
                let base = if acc { rx_n } else { rd_n };
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::VBroadcast {
                    dst: t,
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I32,
                    lanes: 32,
                });
                let dst = self.lifter.hex_v(base);
                self.emit(OpKind::VSlideReduceMul {
                    dst_lo: dst,
                    dst_hi: dst, // pair -> single: only dst_lo is written
                    src_lo: self.lifter.hex_v(self.field(b'u')),
                    src_hi: self.lifter.hex_v(self.field(b'u') + 1),
                    src2: t,
                    src_elem: VecElementType::I16,
                    rt_elem: VecElementType::I16,
                    out_elem: VecElementType::I32,
                    mode: 2,
                    signed1: true, // Vuu.h signed (get_h)
                    signed2,
                    sat: true,
                    // vdmpyhisat(_acc)/vdmpyhsuisat(_acc) sem uses ctx.sat_n -> OVF.
                    set_ovf: true,
                    acc,
                });
            }

            // #u1-byte-rotate pair reduce + sum-of-abs-diff (sem/hvx_rmpy.rs),
            // modeled by OpKind::VRotReduceMulPair. The source is a register
            // PAIR Vuu=(V[u],V[u+1]) and the dest a register PAIR. Rt is
            // I32-broadcast into an SSA temp `t` so t.byte[k]=Rt.byte[k%4]
            // (mode 0) / t.h[k]=Rt.h[k%2] (mode 1, vdsaduh), matching the sem's
            // lane-indexed Rt reuse (rt_ub/rt_sb/rt_uh).
            //
            // --- vrmpyubi / vrmpybusi (+_acc): 4-tap byte word reduce (mode 0)
            // with a #u1 source-select (sel = imm ? v1 : v0) and Rt byte rotate
            // by -imm. ubi: Rt.ub unsigned (signed2=false); busi: Rt.b signed
            // (signed2=true). Vuu bytes are always unsigned (rt_ub/ub in the
            // sem => signed1=false). abs_diff=false (product). dst pair base =
            // self.field('d') plain / self.field('x') for _acc.
            //
            // --- vrsadubi (+_acc): SAME byte window/imm-rotate, but each tap is
            // |Vuu.ub - Rt.ub| (sum of absolute differences). Rt unsigned
            // (signed2=false), abs_diff=true. (out_elem I32 word.)
            //
            // --- vdsaduh (+_acc): dual SAD over halfwords (mode 1, imm ignored):
            //   o0[i] = |v0.uh[2i]-Rt.uh[0]| + |v0.uh[2i+1]-Rt.uh[1]|
            //   o1[i] = |v0.uh[2i+1]-Rt.uh[0]| + |v1.uh[2i]-Rt.uh[1]|
            // Vuu/Rt unsigned halfwords (signed1=signed2=false), abs_diff=true.
            Opcode::V6_vrmpyubi
            | Opcode::V6_vrmpyubi_acc
            | Opcode::V6_vrmpybusi
            | Opcode::V6_vrmpybusi_acc
            | Opcode::V6_vrsadubi
            | Opcode::V6_vrsadubi_acc
            | Opcode::V6_vdsaduh
            | Opcode::V6_vdsaduh_acc => {
                let acc = matches!(
                    op,
                    Opcode::V6_vrmpyubi_acc
                        | Opcode::V6_vrmpybusi_acc
                        | Opcode::V6_vrsadubi_acc
                        | Opcode::V6_vdsaduh_acc
                );
                // (src_elem, rt_elem, mode, signed1, signed2, abs_diff)
                let (src_elem, rt_elem, mode, signed1, signed2, abs_diff) = match op {
                    // ubi: Vuu.ub * Rt.ub (both unsigned), product, byte window.
                    Opcode::V6_vrmpyubi | Opcode::V6_vrmpyubi_acc => (
                        VecElementType::I8,
                        VecElementType::I8,
                        0u8,
                        false,
                        false,
                        false,
                    ),
                    // busi: Vuu.ub * Rt.b (Rt signed byte), product, byte window.
                    Opcode::V6_vrmpybusi | Opcode::V6_vrmpybusi_acc => (
                        VecElementType::I8,
                        VecElementType::I8,
                        0u8,
                        false,
                        true,
                        false,
                    ),
                    // vrsadubi: |Vuu.ub - Rt.ub|, byte window, sum-of-abs-diff.
                    Opcode::V6_vrsadubi | Opcode::V6_vrsadubi_acc => (
                        VecElementType::I8,
                        VecElementType::I8,
                        0u8,
                        false,
                        false,
                        true,
                    ),
                    // vdsaduh: |Vuu.uh - Rt.uh|, halfword window (mode 1).
                    _ => (
                        VecElementType::I16,
                        VecElementType::I16,
                        1u8,
                        false,
                        false,
                        true,
                    ),
                };
                // #u1 immediate (mode 0 only; vdsaduh has no imm field => 0).
                let imm = (self.unsigned_imm(b'i') & 1) as u8;
                let base = if acc { rx_n } else { rd_n };
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::VBroadcast {
                    dst: t,
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I32,
                    lanes: 32,
                });
                self.emit(OpKind::VRotReduceMulPair {
                    dst_lo: self.lifter.hex_v(base),
                    dst_hi: self.lifter.hex_v(base + 1),
                    src_lo: self.lifter.hex_v(self.field(b'u')),
                    src_hi: self.lifter.hex_v(self.field(b'u') + 1),
                    src2: t,
                    src_elem,
                    rt_elem,
                    out_elem: VecElementType::I32,
                    imm,
                    mode,
                    signed1,
                    signed2,
                    acc,
                    abs_diff,
                });
            }

            // vdealb4w (Vd.b = vdeale(Vu.b,Vv.b)): deal bytes 0,2 of each word.
            Opcode::V6_vdealb4w => self.emit(OpKind::VDealB4W {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
            }),

            // vshuffvdd: Rt-controlled byte swap network (Vdd = vshuff(Vu,Vv,Rt)).
            // lo := Vv, hi := Vu.
            Opcode::V6_vshuffvdd => self.emit(OpKind::VShuffVdd {
                dst_lo: self.lifter.hex_v(rd_n),
                dst_hi: self.lifter.hex_v(rd_n + 1),
                src_lo: self.lifter.hex_v(self.field(b'v')),
                src_hi: self.lifter.hex_v(self.field(b'u')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
            }),

            // vdelta/vrdelta: Vv-controlled byte butterfly permute of Vu.
            Opcode::V6_vdelta | Opcode::V6_vrdelta => self.emit(OpKind::VDelta {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                control: self.lifter.hex_v(self.field(b'v')),
                ascending: matches!(op, Opcode::V6_vrdelta),
            }),

            // HVX final misc permute / extract / table / saturating ops

            // vshufoeb/vshufoeh: Vdd = vshuffoe(Vu, Vv); even shuffle -> v[0],
            // odd shuffle -> v[1]. src1=Vu, src2=Vv. NARROW elem b/h.
            Opcode::V6_vshufoeb | Opcode::V6_vshufoeh => {
                let elem = if matches!(op, Opcode::V6_vshufoeh) {
                    VecElementType::I16
                } else {
                    VecElementType::I8
                };
                self.emit(OpKind::VShuffleEOPair {
                    dst_lo: self.lifter.hex_v(rd_n),
                    dst_hi: self.lifter.hex_v(rd_n + 1),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    elem,
                });
            }

            // vshuff(Vy,Vx,Rt) / vdeal(Vy,Vx,Rt): in-place dual-register byte
            // shuffle/deal. Both Vy and Vx are read AND written.
            Opcode::V6_vshuff | Opcode::V6_vdeal => self.emit(OpKind::VShuffleDeal {
                dst_y: self.lifter.hex_v(self.field(b'y')),
                dst_x: self.lifter.hex_v(self.field(b'x')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
                deal: matches!(op, Opcode::V6_vdeal),
            }),

            // vdealvdd: Vdd = vdeal(Vu,Vv,Rt). lo := Vv, hi := Vu (deal direction).
            Opcode::V6_vdealvdd => self.emit(OpKind::VDealVdd {
                dst_lo: self.lifter.hex_v(rd_n),
                dst_hi: self.lifter.hex_v(rd_n + 1),
                src_lo: self.lifter.hex_v(self.field(b'v')),
                src_hi: self.lifter.hex_v(self.field(b'u')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
            }),

            // vunpackob/vunpackoh: Vxx.<2w> |= vunpacko(Vu.<w>) — OR-accumulate the
            // odd-extended narrow lanes into the existing dst pair. Base reg is Vx.
            Opcode::V6_vunpackob | Opcode::V6_vunpackoh => {
                let src_elem = if matches!(op, Opcode::V6_vunpackoh) {
                    VecElementType::I16
                } else {
                    VecElementType::I8
                };
                self.emit(OpKind::VUnpackOAcc {
                    dst_lo: self.lifter.hex_v(rx_n),
                    dst_hi: self.lifter.hex_v(rx_n + 1),
                    src: self.lifter.hex_v(self.field(b'u')),
                    src_elem,
                });
            }

            // vinsertwr: Vx.w[0] = Rt (other words preserved).
            Opcode::V6_vinsertwr => self.emit(OpKind::VInsertWordR {
                dst: self.lifter.hex_v(rx_n),
                scalar: self.lifter.hex_reg(self.field(b't')),
            }),

            // extractw: Rd = vextract(Vu, Rs) — V word lane (Rs&127)>>2 -> GPR.
            Opcode::V6_extractw => self.emit(OpKind::VExtractWord {
                dst: rd,
                src: self.lifter.hex_v(self.field(b'u')),
                sel: rs,
            }),

            // vlut4: Vd.h[i] = Rtt.h[(Vu.uh[i] >> 14) & 3]. Read Rtt as a W64 temp.
            Opcode::V6_vlut4 => {
                let table = self.read_pair(self.field(b't'));
                self.emit(OpKind::VLut4 {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    src: self.lifter.hex_v(self.field(b'u')),
                    table,
                });
            }

            // vrotr: Vd.uw[i] = rotate_right(Vu.uw[i], Vv.uw[i] & 0x1f).
            Opcode::V6_vrotr => self.emit(OpKind::VRotr {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: self.lifter.hex_v(self.field(b'v')),
            }),

            // vaddububb_sat/vsubububb_sat: Vd.ub = sat_u8(Vu.ub +/- Vv.b).
            Opcode::V6_vaddububb_sat | Opcode::V6_vsubububb_sat => {
                self.emit(OpKind::VAddSubMixedSat {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    sub: matches!(op, Opcode::V6_vsubububb_sat),
                });
            }

            // vsubuwsat: Vd.uw = sat_u32(Vu.uw - Vv.uw) — plain per-lane SubSat.
            // sem (hvx_carry.rs) uses `ctx.satu_n(s, 32)`, so it DOES set USR:OVF
            // (set_ovf=true), unlike its bare-`clamp` VLane siblings.
            Opcode::V6_vsubuwsat => {
                self.vlane(VLaneOp::SubSat, VecElementType::I32, 32, false, true);
            }

            // vsetq / vsetq2: build a Q vector predicate from a scalar length.
            Opcode::V6_pred_scalar2 | Opcode::V6_pred_scalar2v2 => {
                self.emit(OpKind::VSetPredQ {
                    dst: self.lifter.hex_q(self.field(b'd')),
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    v2: matches!(op, Opcode::V6_pred_scalar2v2),
                });
            }

            // shuffeqh/shuffeqw: Q-predicate shrink/shuffle. stride 1 = h, 2 = w.
            Opcode::V6_shuffeqh | Opcode::V6_shuffeqw => {
                self.emit(OpKind::VShuffEqQ {
                    dst: self.lifter.hex_q(self.field(b'd')),
                    src1: self.lifter.hex_q(self.field(b's')),
                    src2: self.lifter.hex_q(self.field(b't')),
                    stride: if matches!(op, Opcode::V6_shuffeqw) {
                        2
                    } else {
                        1
                    },
                });
            }

            // vmpahhsat / vmpauhuhsat / vmpsuhuhsat: saturating halfword mpa/mps
            // pair-scalar. Vx read-modify-written; Rtt read as a W64 temp.
            Opcode::V6_vmpahhsat | Opcode::V6_vmpauhuhsat | Opcode::V6_vmpsuhuhsat => {
                let table = self.read_pair(self.field(b't'));
                let (signed_u, signed_t, shl, sub) = match op {
                    // vmpahhsat: Vu.h signed, Rtt.h signed, product <<1 (then <<15 add).
                    Opcode::V6_vmpahhsat => (true, true, 1u8, false),
                    // vmpauhuhsat: Vu.uh unsigned, Rtt.uh unsigned, no extra shift.
                    Opcode::V6_vmpauhuhsat => (false, false, 0u8, false),
                    // vmpsuhuhsat: same but SUBTRACT the scalar term.
                    _ => (false, false, 0u8, true),
                };
                self.emit(OpKind::VMpaHhSat {
                    dst: self.lifter.hex_v(rx_n),
                    src: self.lifter.hex_v(self.field(b'u')),
                    table,
                    signed_u,
                    signed_t,
                    shl,
                    sub,
                });
            }

            // vmpyhsat_acc: Vxx.w += vmpy(Vu.h, Rt.h):sat (saturating word accumulate).
            Opcode::V6_vmpyhsat_acc => self.emit(OpKind::VMpyHsatAcc {
                dst_lo: self.lifter.hex_v(rx_n),
                dst_hi: self.lifter.hex_v(rx_n + 1),
                src: self.lifter.hex_v(self.field(b'u')),
                scalar: self.lifter.hex_reg(self.field(b't')),
            }),

            // vasr_into: shift Vu.w into the running accumulator pair Vxx.
            Opcode::V6_vasr_into => self.emit(OpKind::VAsrInto {
                dst_lo: self.lifter.hex_v(rx_n),
                dst_hi: self.lifter.hex_v(rx_n + 1),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: self.lifter.hex_v(self.field(b'v')),
            }),

            // v6mpy: V69 byte-matrix multiply, #u2 phase + :h/:v term table.
            Opcode::V6_v6mpyhubs10
            | Opcode::V6_v6mpyhubs10_vxx
            | Opcode::V6_v6mpyvubs10
            | Opcode::V6_v6mpyvubs10_vxx => {
                let horizontal = matches!(op, Opcode::V6_v6mpyhubs10 | Opcode::V6_v6mpyhubs10_vxx);
                let acc = matches!(op, Opcode::V6_v6mpyhubs10_vxx | Opcode::V6_v6mpyvubs10_vxx);
                let base = if acc { rx_n } else { rd_n };
                let ubase = self.field(b'u');
                let vbase = self.field(b'v');
                self.emit(OpKind::V6Mpy {
                    dst_lo: self.lifter.hex_v(base),
                    dst_hi: self.lifter.hex_v(base + 1),
                    src_lo: self.lifter.hex_v(ubase),
                    src_hi: self.lifter.hex_v(ubase + 1),
                    src2_lo: self.lifter.hex_v(vbase),
                    src2_hi: self.lifter.hex_v(vbase + 1),
                    horizontal,
                    phase: (self.unsigned_imm(b'i') & 3) as u8,
                    acc,
                });
            }

            // HVX histogram family (vhist / vhistq / vwhist128* / vwhist256*).
            // These tally values from the same-packet `.tmp`-loaded input vector
            // into bins spread across the WHOLE V0..V31 file. The histogram opcode
            // carries no register operand for its input and is decoded BEFORE its
            // producing `.tmp` load, so we record it in `self.lifter.pending_hist` and
            // emit the actual `VHist` op when the `.tmp` load arrives (splicing in
            // that load's effective address). The histogram word itself emits no
            // ops here; if no `.tmp` load follows in the packet (a bare `{ vhist }`,
            // which faults on real hardware) the pending entry is simply dropped.
            Opcode::V6_vhist
            | Opcode::V6_vhistq
            | Opcode::V6_vwhist128
            | Opcode::V6_vwhist128m
            | Opcode::V6_vwhist128q
            | Opcode::V6_vwhist128qm
            | Opcode::V6_vwhist256
            | Opcode::V6_vwhist256q
            | Opcode::V6_vwhist256_sat
            | Opcode::V6_vwhist256q_sat => {
                let kind = match op {
                    Opcode::V6_vhist | Opcode::V6_vhistq => 0u8,
                    Opcode::V6_vwhist128
                    | Opcode::V6_vwhist128m
                    | Opcode::V6_vwhist128q
                    | Opcode::V6_vwhist128qm => 1u8,
                    _ => 2u8, // vwhist256 family
                };
                let use_q = matches!(
                    op,
                    Opcode::V6_vhistq
                        | Opcode::V6_vwhist128q
                        | Opcode::V6_vwhist128qm
                        | Opcode::V6_vwhist256q
                        | Opcode::V6_vwhist256q_sat
                );
                let imm_match = matches!(op, Opcode::V6_vwhist128m | Opcode::V6_vwhist128qm)
                    .then(|| (self.unsigned_imm(b'i') & 1) as u8);
                let sat = matches!(op, Opcode::V6_vwhist256_sat | Opcode::V6_vwhist256q_sat);
                let mask_q = self.lifter.hex_q(if use_q { self.field(b'v') } else { 0 });
                self.lifter.pending_hist = Some(PendingHist {
                    mask_q,
                    use_q,
                    imm_match,
                    sat,
                    kind,
                });
            }

            // .tmp register moves: for a single-instruction lift these behave
            // exactly like vassign / vcombine (no in-packet .tmp consumer here).
            Opcode::V6_vassign_tmp => self.emit(OpKind::VMov {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                width: VecWidth::V512,
            }),
            Opcode::V6_vcombine_tmp => {
                self.emit(OpKind::VMov {
                    dst: self.lifter.hex_v(rd_n),
                    src: self.lifter.hex_v(self.field(b'v')),
                    width: VecWidth::V512,
                });
                self.emit(OpKind::VMov {
                    dst: self.lifter.hex_v(rd_n + 1),
                    src: self.lifter.hex_v(self.field(b'u')),
                    width: VecWidth::V512,
                });
            }

            // vlut32 byte lookup-table: vlutvvb(i)/_nm/_oracc(i).
            Opcode::V6_vlutvvb
            | Opcode::V6_vlutvvb_nm
            | Opcode::V6_vlutvvbi
            | Opcode::V6_vlutvvb_oracc
            | Opcode::V6_vlutvvb_oracci => {
                let nomatch = matches!(op, Opcode::V6_vlutvvb_nm);
                let oracc = matches!(op, Opcode::V6_vlutvvb_oracc | Opcode::V6_vlutvvb_oracci);
                let imm = matches!(op, Opcode::V6_vlutvvbi | Opcode::V6_vlutvvb_oracci);
                let sel = if imm {
                    SrcOperand::Imm(self.unsigned_imm(b'i') as i64)
                } else {
                    SrcOperand::Reg(self.lifter.hex_reg(self.field(b't')))
                };
                let dst = if oracc {
                    self.lifter.hex_v(rx_n)
                } else {
                    self.lifter.hex_v(self.field(b'd'))
                };
                self.emit(OpKind::VLut {
                    dst,
                    src_idx: self.lifter.hex_v(self.field(b'u')),
                    table: self.lifter.hex_v(self.field(b'v')),
                    sel,
                    nomatch,
                    oracc,
                });
            }

            // vlut16 halfword lookup-table -> pair: vlutvwh(i)/_nm/_oracc(i).
            Opcode::V6_vlutvwh
            | Opcode::V6_vlutvwh_nm
            | Opcode::V6_vlutvwhi
            | Opcode::V6_vlutvwh_oracc
            | Opcode::V6_vlutvwh_oracci => {
                let nomatch = matches!(op, Opcode::V6_vlutvwh_nm);
                let oracc = matches!(op, Opcode::V6_vlutvwh_oracc | Opcode::V6_vlutvwh_oracci);
                let imm = matches!(op, Opcode::V6_vlutvwhi | Opcode::V6_vlutvwh_oracci);
                let sel = if imm {
                    SrcOperand::Imm(self.unsigned_imm(b'i') as i64)
                } else {
                    SrcOperand::Reg(self.lifter.hex_reg(self.field(b't')))
                };
                let base = if oracc { rx_n } else { rd_n };
                self.emit(OpKind::VLut16 {
                    dst_lo: self.lifter.hex_v(base),
                    dst_hi: self.lifter.hex_v(base + 1),
                    src_idx: self.lifter.hex_v(self.field(b'u')),
                    table: self.lifter.hex_v(self.field(b'v')),
                    sel,
                    nomatch,
                    oracc,
                });
            }

            // vmpyewuh: Vd.w = (Vu.w * Vv.uh[even]) >> 16.
            Opcode::V6_vmpyewuh => self.emit(OpKind::VMulSubLaneFrac {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                out_elem: VecElementType::I32,
                sub_elem: VecElementType::I16,
                odd: false,
                signed1: true,
                signed2: false,
                shl1: false,
                rnd: false,
                shift: 16,
                sat: false,
                acc: false,
                rnd2: false,
            }),
            // vmpyowh:<<1[:rnd]:sat[:sacc]: Vd.w = sat32((Vu.w * Vv.h[odd])>>15) with
            // optional alt-round (rnd2) and optional pre-shift accumulate of Vx (sacc).
            // vmpyowh:<<1[:rnd]:sat[:shift]: the plain and shift-accumulate (sacc)
            // forms. sacc (`Vx += ...:shift`) adds the existing Vx before the >>15.
            Opcode::V6_vmpyowh
            | Opcode::V6_vmpyowh_rnd
            | Opcode::V6_vmpyowh_sacc
            | Opcode::V6_vmpyowh_rnd_sacc => {
                let acc = matches!(op, Opcode::V6_vmpyowh_sacc | Opcode::V6_vmpyowh_rnd_sacc);
                let rnd2 = matches!(op, Opcode::V6_vmpyowh_rnd | Opcode::V6_vmpyowh_rnd_sacc);
                let dst = if acc {
                    self.lifter.hex_v(rx_n)
                } else {
                    self.lifter.hex_v(self.field(b'd'))
                };
                self.emit(OpKind::VMulSubLaneFrac {
                    dst,
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    out_elem: VecElementType::I32,
                    sub_elem: VecElementType::I16,
                    odd: true,
                    signed1: true,
                    signed2: true,
                    shl1: false,
                    rnd: false,
                    shift: 15,
                    sat: true,
                    acc,
                    rnd2,
                });
            }

            // vmpyieoh: Vd.w[i] = (Vu.h[even=2i] * Vv.h[odd=2i+1]) << 16.
            // sem (hvx_mpys.rs): signed half * signed half, both sub-laned within
            // word lane i, left-shifted 16, stored as the low 32 bits. Modeled by
            // VMulSubLaneSh: out_elem=I32 (32 word lanes), sub_elem=I16 (ratio=2),
            // odd1=false (even half of Vu), odd2=true (odd half of Vv), both signed,
            // shl=16. set_lane masks the i64 product<<16 to 32 bits == sem's `as u32`.
            Opcode::V6_vmpyieoh => self.emit(OpKind::VMulSubLaneSh {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                out_elem: VecElementType::I32,
                sub_elem: VecElementType::I16,
                odd1: false,
                odd2: true,
                signed1: true,
                signed2: true,
                shl: 16,
            }),

            // vmpyewuh_64 / vmpyowh_64_acc: even/odd word*half multiply repacked
            // into a 64-bit (vector-pair) result. Modeled by VMulWord64Pair (mode
            // selects the exact repack — see ir/ops.rs). Both write a register pair
            // Vdd = (V[base], V[base+1]); the _acc form reads that pair first.
            //   vmpyewuh_64 (mode 0): prod = Vu.w[i]*Vv.uh0; hi=prod>>16, lo=prod<<16.
            //   vmpyowh_64_acc (mode 1): prod = Vu.w[i]*Vv.h1 + Vxx.hi.w[i];
            //     hi = prod>>16; lo repacks (prod low half << 16) | (old lo high half).
            Opcode::V6_vmpyewuh_64 => self.emit(OpKind::VMulWord64Pair {
                dst_lo: self.lifter.hex_v(self.field(b'd')),
                dst_hi: self.lifter.hex_v(self.field(b'd') + 1),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                mode: 0,
            }),
            Opcode::V6_vmpyowh_64_acc => self.emit(OpKind::VMulWord64Pair {
                dst_lo: self.lifter.hex_v(rx_n),
                dst_hi: self.lifter.hex_v(rx_n + 1),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                mode: 1,
            }),

            _ => return false,
        }
        true
    }
}
