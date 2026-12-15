//! HVX widening operations, pair permutations, and saturation.

use super::{OpcodeEmitter, Registers};
use crate::isa::hexagon::opcode::Opcode;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{ShiftOp, SrcOperand, VLaneOp, VecCmpCond, VecElementType, VecWidth};

impl OpcodeEmitter<'_> {
    pub(super) fn hvx_widen(&mut self) -> bool {
        let op = self.dop.opcode;
        let Registers { rd_n, rx_n, .. } = self.regs;
        match op {
            // widen-extend pairs, vcombine, vector arithmetic
            // right-shift by scalar, and vector-by-scalar widening multiplies.
            //
            // widen-extend a single vector into a register PAIR
            // `OpKind::VWidenExt` zero/sign-extends each narrow lane to double
            // width into the pair (dst_lo = V[base], dst_hi = V[base+1]). The
            // INTERLEAVED forms (vzxt/vsxt: vzb/vsb/vzh/vsh) route even narrow
            // lanes -> dst_lo and odd -> dst_hi, exactly matching the sem's
            // `set_h(lo, i, byte 2i)` / `set_h(hi, i, byte 2i+1)` interleave.
            // The SEQUENTIAL forms (vunpack) route the low half of the narrow
            // lanes -> dst_lo and the high half -> dst_hi, matching the sem's
            // `i<64 -> lo[i]` / `i>=64 -> hi[i-64]` split. src = V[self.field('u')].
            // signed = sign-extend (vsxt/vunpackb/vunpackh) vs zero (vzxt/...ub).
            Opcode::V6_vzb => self.emit(OpKind::VWidenExt {
                dst_lo: self.lifter.hex_v(rd_n),
                dst_hi: self.lifter.hex_v(rd_n + 1),
                src: self.lifter.hex_v(self.field(b'u')),
                src_elem: VecElementType::I8,
                signed: false,
                interleave: true,
            }),
            Opcode::V6_vsb => self.emit(OpKind::VWidenExt {
                dst_lo: self.lifter.hex_v(rd_n),
                dst_hi: self.lifter.hex_v(rd_n + 1),
                src: self.lifter.hex_v(self.field(b'u')),
                src_elem: VecElementType::I8,
                signed: true,
                interleave: true,
            }),
            Opcode::V6_vzh => self.emit(OpKind::VWidenExt {
                dst_lo: self.lifter.hex_v(rd_n),
                dst_hi: self.lifter.hex_v(rd_n + 1),
                src: self.lifter.hex_v(self.field(b'u')),
                src_elem: VecElementType::I16,
                signed: false,
                interleave: true,
            }),
            Opcode::V6_vsh => self.emit(OpKind::VWidenExt {
                dst_lo: self.lifter.hex_v(rd_n),
                dst_hi: self.lifter.hex_v(rd_n + 1),
                src: self.lifter.hex_v(self.field(b'u')),
                src_elem: VecElementType::I16,
                signed: true,
                interleave: true,
            }),
            Opcode::V6_vunpackub => self.emit(OpKind::VWidenExt {
                dst_lo: self.lifter.hex_v(rd_n),
                dst_hi: self.lifter.hex_v(rd_n + 1),
                src: self.lifter.hex_v(self.field(b'u')),
                src_elem: VecElementType::I8,
                signed: false,
                interleave: false,
            }),
            Opcode::V6_vunpackb => self.emit(OpKind::VWidenExt {
                dst_lo: self.lifter.hex_v(rd_n),
                dst_hi: self.lifter.hex_v(rd_n + 1),
                src: self.lifter.hex_v(self.field(b'u')),
                src_elem: VecElementType::I8,
                signed: true,
                interleave: false,
            }),
            Opcode::V6_vunpackuh => self.emit(OpKind::VWidenExt {
                dst_lo: self.lifter.hex_v(rd_n),
                dst_hi: self.lifter.hex_v(rd_n + 1),
                src: self.lifter.hex_v(self.field(b'u')),
                src_elem: VecElementType::I16,
                signed: false,
                interleave: false,
            }),
            Opcode::V6_vunpackh => self.emit(OpKind::VWidenExt {
                dst_lo: self.lifter.hex_v(rd_n),
                dst_hi: self.lifter.hex_v(rd_n + 1),
                src: self.lifter.hex_v(self.field(b'u')),
                src_elem: VecElementType::I16,
                signed: true,
                interleave: false,
            }),

            // vcombine: Vdd = vcombine(Vu, Vv)
            // sem (hvx_perm.rs): set_v(rd, Vv) [low := Vv], set_v(rd+1, Vu)
            // [high := Vu]. Emit two full-vector copies in that exact mapping.
            Opcode::V6_vcombine => {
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

            // vector arithmetic right shift by scalar Rt
            // sem (hvx_shift.rs): vasrh = map_h(|x| ((x as i16) >> (rt & 15)));
            // vasrw = map_w(|x| ((x as i32) >> (rt & 31))). `VShift` Asr now
            // sign-extends each lane to i64 before the arithmetic shift and
            // computes `amt % elem_bits` (== rt & (elem_bits-1)), so it is
            // bit-exact with the sem per-lane signed right shift.
            Opcode::V6_vasrh => self.emit(OpKind::VShift {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
                shift: ShiftOp::Asr,
                elem: VecElementType::I16,
                lanes: 64,
            }),
            Opcode::V6_vasrw => self.emit(OpKind::VShift {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
                shift: ShiftOp::Asr,
                elem: VecElementType::I32,
                lanes: 32,
            }),

            // shift-accumulate: Vx.<w> += (Vu.<w> {<<,>>} (Rt & (W-1)))
            // (OpKind::VShiftAcc). sem hvx_round.rs: vasl uses wrapping_shl
            // (== logical Lsl low bits), vasr uses arithmetic `>>` (Asr). The
            // dst pair base is the read-modify-write `self.field(b'x')`. The interp
            // masks the Rt amount to `amt % elem_bits` == sem's `rt & (W-1)`.
            Opcode::V6_vaslh_acc => self.emit(OpKind::VShiftAcc {
                dst: self.lifter.hex_v(self.field(b'x')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
                shift: ShiftOp::Lsl,
                elem: VecElementType::I16,
                lanes: 64,
            }),
            Opcode::V6_vaslw_acc => self.emit(OpKind::VShiftAcc {
                dst: self.lifter.hex_v(self.field(b'x')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
                shift: ShiftOp::Lsl,
                elem: VecElementType::I32,
                lanes: 32,
            }),
            Opcode::V6_vasrh_acc => self.emit(OpKind::VShiftAcc {
                dst: self.lifter.hex_v(self.field(b'x')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
                shift: ShiftOp::Asr,
                elem: VecElementType::I16,
                lanes: 64,
            }),
            Opcode::V6_vasrw_acc => self.emit(OpKind::VShiftAcc {
                dst: self.lifter.hex_v(self.field(b'x')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
                shift: ShiftOp::Asr,
                elem: VecElementType::I32,
                lanes: 32,
            }),

            // vector-by-SCALAR widening multiplies -> register PAIR
            // sem (hvx_mpyv.rs): per output lane i, even uses Rt sub-element
            // [(2i)%4 byte | half 0], odd uses Rt sub-element [(2i+1)%4 byte |
            // half 1]. COMPOSE: broadcast Rt as I32 word lanes into a temp t
            // (so t.byte[n]=Rt.byte[n%4], t.half[n]=Rt.half[n%2]) then run a
            // VWidenMul of Vu against t. VWidenMul reads t at even=2i / odd=2i+1
            // lane indices, i.e. t.byte[2i]=Rt.byte[(2i)%4], t.byte[2i+1]=
            // Rt.byte[(2i+1)%4] (byte forms) and t.half[2i]=Rt.half[0],
            // t.half[2i+1]=Rt.half[1] (half forms) — the exact sem sub-element
            // reuse. dst base = self.field('d') (plain) / self.field('x') (_acc); the _acc
            // form reads+rewrites the pair (VWidenMul `acc:true`). Output lanes
            // wrap via `as u16`/`as u32`, matching VWidenMul's masked store.
            //   vmpybus  ub*Rt.b  -> h pair   signed1=false signed2=true
            //   vmpyub   ub*Rt.ub -> uh pair  signed1=false signed2=false
            //   vmpyh    h *Rt.h  -> w pair   signed1=true  signed2=true
            //   vmpyuh   uh*Rt.uh -> uw pair  signed1=false signed2=false
            Opcode::V6_vmpybus
            | Opcode::V6_vmpybus_acc
            | Opcode::V6_vmpyub
            | Opcode::V6_vmpyub_acc
            | Opcode::V6_vmpyh
            | Opcode::V6_vmpyh_acc
            | Opcode::V6_vmpyuh
            | Opcode::V6_vmpyuh_acc => {
                let acc = matches!(
                    op,
                    Opcode::V6_vmpybus_acc
                        | Opcode::V6_vmpyub_acc
                        | Opcode::V6_vmpyh_acc
                        | Opcode::V6_vmpyuh_acc
                );
                let (src_elem, signed1, signed2) = match op {
                    Opcode::V6_vmpybus | Opcode::V6_vmpybus_acc => {
                        (VecElementType::I8, false, true)
                    }
                    Opcode::V6_vmpyub | Opcode::V6_vmpyub_acc => (VecElementType::I8, false, false),
                    Opcode::V6_vmpyh | Opcode::V6_vmpyh_acc => (VecElementType::I16, true, true),
                    // vmpyuh
                    _ => (VecElementType::I16, false, false),
                };
                let base = if acc { rx_n } else { rd_n };
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::VBroadcast {
                    dst: t,
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I32,
                    lanes: 32,
                });
                self.emit(OpKind::VWidenMul {
                    dst_lo: self.lifter.hex_v(base),
                    dst_hi: self.lifter.hex_v(base + 1),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: t,
                    src_elem,
                    signed1,
                    signed2,
                    acc,
                });
            }

            // HVX pack even/odd (Vd = narrow sub-element of two wide srcs)
            // sem (sem/hvx_perm.rs): out[i] (low half)  = sub-elem of Vv;
            //                        out[i+half] (high) = sub-elem of Vu.
            // VPack encodes src2->low, src1->high, so src1=Vu, src2=Vv.
            Opcode::V6_vpackeb | Opcode::V6_vpackob | Opcode::V6_vpackeh | Opcode::V6_vpackoh => {
                let (elem, odd) = match op {
                    Opcode::V6_vpackeb => (VecElementType::I8, false),
                    Opcode::V6_vpackob => (VecElementType::I8, true),
                    Opcode::V6_vpackeh => (VecElementType::I16, false),
                    // V6_vpackoh
                    _ => (VecElementType::I16, true),
                };
                self.emit(OpKind::VPack {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    elem,
                    odd,
                });
            }

            // HVX saturating narrowing pack (signed wide src -> half-width).
            // sem: out low half = sat(Vv lane), high half = sat(Vu lane);
            // VPackSat encodes src2->low, src1->high, so src1=Vu, src2=Vv.
            Opcode::V6_vpackhub_sat
            | Opcode::V6_vpackhb_sat
            | Opcode::V6_vpackwuh_sat
            | Opcode::V6_vpackwh_sat => {
                let (src_elem, to_unsigned) = match op {
                    Opcode::V6_vpackhub_sat => (VecElementType::I16, true),
                    Opcode::V6_vpackhb_sat => (VecElementType::I16, false),
                    Opcode::V6_vpackwuh_sat => (VecElementType::I32, true),
                    // V6_vpackwh_sat
                    _ => (VecElementType::I32, false),
                };
                self.emit(OpKind::VPackSat {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    src_elem,
                    to_unsigned,
                    src_lanes: (128 / src_elem.bytes()) as u8,
                    block_lanes: (128 / src_elem.bytes()) as u8,
                });
            }

            // HVX narrowing shift-round-saturate (Rt-scalar amount).
            //
            // `Vd.<n> = vasr(Vu.<2n>, Vv.<2n>, Rt)[:rnd][:sat]`. sem
            // (hvx_shift.rs narrow_wh/narrow_hb): output narrow sub-lane 2i
            // (even/low) <- narrow(Vv.<2n>[i]), 2i+1 (odd/high) <- narrow(Vu).
            // So src_lo=Vv (fld v), src_hi=Vu (fld u). The wide source is
            // sign-extended for the signed-source forms (`arith`), zero-extended
            // for the vasru* unsigned-source forms. `round` adds +1<<(s-1);
            // `sat` selects truncate(0)/signed(1)/unsigned(2). The interp masks
            // Rt to narrow_bits-1 (== sem `rt & 0xF` / `rt & 0x7`).
            Opcode::V6_vasrwh
            | Opcode::V6_vasrwhsat
            | Opcode::V6_vasrwhrndsat
            | Opcode::V6_vasrwuhsat
            | Opcode::V6_vasrwuhrndsat
            | Opcode::V6_vasruwuhsat
            | Opcode::V6_vasruwuhrndsat
            | Opcode::V6_vasrhubsat
            | Opcode::V6_vasrhubrndsat
            | Opcode::V6_vasrhbsat
            | Opcode::V6_vasrhbrndsat
            | Opcode::V6_vasruhubsat
            | Opcode::V6_vasruhubrndsat => {
                // (src_elem, arith, round, sat) per the sem exec arms.
                let (src_elem, arith, round, sat) = match op {
                    Opcode::V6_vasrwh => (VecElementType::I32, true, false, 0u8),
                    Opcode::V6_vasrwhsat => (VecElementType::I32, true, false, 1),
                    Opcode::V6_vasrwhrndsat => (VecElementType::I32, true, true, 1),
                    Opcode::V6_vasrwuhsat => (VecElementType::I32, true, false, 2),
                    Opcode::V6_vasrwuhrndsat => (VecElementType::I32, true, true, 2),
                    Opcode::V6_vasruwuhsat => (VecElementType::I32, false, false, 2),
                    Opcode::V6_vasruwuhrndsat => (VecElementType::I32, false, true, 2),
                    Opcode::V6_vasrhubsat => (VecElementType::I16, true, false, 2),
                    Opcode::V6_vasrhubrndsat => (VecElementType::I16, true, true, 2),
                    Opcode::V6_vasrhbsat => (VecElementType::I16, true, false, 1),
                    Opcode::V6_vasrhbrndsat => (VecElementType::I16, true, true, 1),
                    Opcode::V6_vasruhubsat => (VecElementType::I16, false, false, 2),
                    // V6_vasruhubrndsat
                    _ => (VecElementType::I16, false, true, 2),
                };
                self.emit(OpKind::VNarrowShiftSat {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    src_lo: self.lifter.hex_v(self.field(b'v')),
                    src_hi: self.lifter.hex_v(self.field(b'u')),
                    src_elem,
                    amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
                    arith,
                    round,
                    sat,
                    // vasr*sat narrows use a bare `clamp` (hvx_shift.rs) -> no OVF.
                    set_ovf: false,
                });
            }

            // HVX narrowing round-saturate (fixed shift, no Rt).
            //
            // `Vd.<n> = vround(Vu.<2n>, Vv.<2n>):sat`. sem (hvx_round.rs):
            // round bias 1<<(n-1) (0x80 for ->byte, 0x8000 for ->half), shift
            // by n, saturate, interleave even<-Vv / odd<-Vu. Modelled as
            // VNarrowShiftSat with amount = narrow_bits (immediate, unmasked)
            // and round=true. arith selects the source signedness, sat the
            // narrow target signedness.
            Opcode::V6_vroundhb
            | Opcode::V6_vroundhub
            | Opcode::V6_vrounduhub
            | Opcode::V6_vroundwh
            | Opcode::V6_vroundwuh
            | Opcode::V6_vrounduwuh => {
                // (src_elem, arith=source signed, sat=narrow signed/unsigned).
                let (src_elem, arith, sat) = match op {
                    Opcode::V6_vroundhb => (VecElementType::I16, true, 1u8),
                    Opcode::V6_vroundhub => (VecElementType::I16, true, 2),
                    Opcode::V6_vrounduhub => (VecElementType::I16, false, 2),
                    Opcode::V6_vroundwh => (VecElementType::I32, true, 1),
                    Opcode::V6_vroundwuh => (VecElementType::I32, true, 2),
                    // V6_vrounduwuh
                    _ => (VecElementType::I32, false, 2),
                };
                let narrow_bits = (src_elem.bytes() * 8 / 2) as i64;
                self.emit(OpKind::VNarrowShiftSat {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    src_lo: self.lifter.hex_v(self.field(b'v')),
                    src_hi: self.lifter.hex_v(self.field(b'u')),
                    src_elem,
                    amount: SrcOperand::Imm(narrow_bits),
                    arith,
                    round: true,
                    sat,
                    // vround* sem (hvx_round.rs) saturates via ctx.sat_n/satu_n.
                    set_ovf: true,
                });
            }

            // HVX narrowing saturate (no shift).
            //
            // `Vd.<n> = vsat(Vu.<2n>, Vv.<2n>)`. sem (hvx_round.rs): no shift,
            // saturate, interleave even<-Vv / odd<-Vu. Modelled as
            // VNarrowShiftSat with amount = 0, round = false.
            //   vsathub: half (signed src) -> unsigned byte
            //   vsatwh:  word (signed src) -> signed   half
            //   vsatuwuh: word (unsigned src) -> unsigned half
            Opcode::V6_vsathub | Opcode::V6_vsatwh | Opcode::V6_vsatuwuh => {
                let (src_elem, arith, sat) = match op {
                    Opcode::V6_vsathub => (VecElementType::I16, true, 2u8),
                    Opcode::V6_vsatwh => (VecElementType::I32, true, 1),
                    // V6_vsatuwuh
                    _ => (VecElementType::I32, false, 2),
                };
                self.emit(OpKind::VNarrowShiftSat {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    src_lo: self.lifter.hex_v(self.field(b'v')),
                    src_hi: self.lifter.hex_v(self.field(b'u')),
                    src_elem,
                    amount: SrcOperand::Imm(0),
                    arith,
                    round: false,
                    sat,
                    // vsat* sem (hvx_round.rs) saturates via ctx.sat_n/satu_n.
                    set_ovf: true,
                });
            }

            // HVX 64-bit pair saturate to signed word (`vsatdw`).
            // sem: per word lane i, val = (Vu.w[i]<<32)|Vv.uw[i], clamp to i32.
            // src_lo=Vv (low), src_hi=Vu (sign).
            Opcode::V6_vsatdw => self.emit(OpKind::VSatDW {
                dst: self.lifter.hex_v(self.field(b'd')),
                src_lo: self.lifter.hex_v(self.field(b'v')),
                src_hi: self.lifter.hex_v(self.field(b'u')),
            }),

            // HVX per-element variable-shift narrowing saturate (V69+ vasrv*).
            // sem (hvx_round.rs): source is the PAIR Vuu (v[0]=src_lo even,
            // v[1]=src_hi odd); per-sub-lane shift from Vv; saturate to the
            // unsigned narrow range; round adds +1<<(s-1).
            //   vasrvwuhsat:   word  -> unsigned half (arith src), shamt from Vv.uh
            //   vasrvuhubsat:  uhalf -> unsigned byte (zext src),  shamt from Vv.ub
            Opcode::V6_vasrvwuhsat
            | Opcode::V6_vasrvwuhrndsat
            | Opcode::V6_vasrvuhubsat
            | Opcode::V6_vasrvuhubrndsat => {
                let (src_elem, arith, round) = match op {
                    Opcode::V6_vasrvwuhsat => (VecElementType::I32, true, false),
                    Opcode::V6_vasrvwuhrndsat => (VecElementType::I32, true, true),
                    Opcode::V6_vasrvuhubsat => (VecElementType::I16, false, false),
                    // V6_vasrvuhubrndsat
                    _ => (VecElementType::I16, false, true),
                };
                let ubase = self.field(b'u');
                self.emit(OpKind::VNarrowShiftV {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    src_lo: self.lifter.hex_v(ubase),
                    src_hi: self.lifter.hex_v(ubase + 1),
                    amount: self.lifter.hex_v(self.field(b'v')),
                    src_elem,
                    arith,
                    round,
                });
            }

            // HVX single-vector shuffle / deal
            //
            // `OpKind::VShuffle2` reorders narrow lanes of one vector.
            //   shuffle (deal=false): out[2i]=src[i], out[2i+1]=src[i+half]
            //   deal    (deal=true):  out[i]=src[2i], out[i+half]=src[2i+1]
            // half = (1024/elem_bits)/2. Confirmed against sem/hvx_perm.rs:
            //   vshuffb (I8):  out[2i]=Vu[i], out[2i+1]=Vu[i+64]   (half=64)
            //   vshuffh (I16): out_h[2i]=Vu_h[i], out_h[2i+1]=Vu_h[i+32]
            //   vdealb  (I8):  out[i]=Vu[2i], out[i+64]=Vu[2i+1]
            //   vdealh  (I16): out_h[i]=Vu_h[2i], out_h[i+32]=Vu_h[2i+1]
            // Single source is Vu (fld 'u'); dest is Vd (fld 'd').
            Opcode::V6_vshuffb => self.emit(OpKind::VShuffle2 {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                elem: VecElementType::I8,
                deal: false,
            }),
            Opcode::V6_vshuffh => self.emit(OpKind::VShuffle2 {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                elem: VecElementType::I16,
                deal: false,
            }),
            Opcode::V6_vdealb => self.emit(OpKind::VShuffle2 {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                elem: VecElementType::I8,
                deal: true,
            }),
            Opcode::V6_vdealh => self.emit(OpKind::VShuffle2 {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                elem: VecElementType::I16,
                deal: true,
            }),

            // HVX two-vector even/odd shuffle
            //
            // `OpKind::VShuffleEO` interleaves the even (odd=false) or odd
            // (odd=true) narrow sub-elements of two vectors:
            //   out[2i] = src2[2i+odd], out[2i+1] = src1[2i+odd]
            // Confirmed against sem/hvx_perm.rs (src1=Vu, src2=Vv):
            //   vshuffeb (I8,  even): out[2i]=Vv[2i],   out[2i+1]=Vu[2i]
            //   vshuffob (I8,  odd):  out[2i]=Vv[2i+1], out[2i+1]=Vu[2i+1]
            //   vshufeh  (I16, even): out_h[2i]=Vv_h[2i],   out_h[2i+1]=Vu_h[2i]
            //   vshufoh  (I16, odd):  out_h[2i]=Vv_h[2i+1], out_h[2i+1]=Vu_h[2i+1]
            Opcode::V6_vshuffeb => self.emit(OpKind::VShuffleEO {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I8,
                odd: false,
            }),
            Opcode::V6_vshuffob => self.emit(OpKind::VShuffleEO {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I8,
                odd: true,
            }),
            Opcode::V6_vshufeh => self.emit(OpKind::VShuffleEO {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I16,
                odd: false,
            }),
            Opcode::V6_vshufoh => self.emit(OpKind::VShuffleEO {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I16,
                odd: true,
            }),

            // HVX byte-align / rotate
            //
            // `OpKind::VAlign` byte-aligns the 256-byte concat `src1:src2`:
            // with byte shift `s` (right/left=false: s = amount&127; left=true:
            // s = 128 - (amount&127)) the result byte i = src2[i+s] when i+s<128,
            // else src1[i+s-128]. Confirmed against sem/hvx_perm.rs
            // `align(vu, vv, shift)` with src1 = Vu (fld 'u'), src2 = Vv (fld 'v').
            //
            //   vror      : align(Vu, Vu, Rt&127)        -> src1=src2=Vu, right
            //   valignb   : align(Vu, Vv, Rt&127)        -> right
            //   vlalignb  : align(Vu, Vv, 128-(Rt&127))  -> left
            //   valignbi  : align(Vu, Vv, #u3)           -> right, imm
            //   vlalignbi : align(Vu, Vv, 128-#u3)       -> left, imm
            // The interp masks `amount & 127` and applies `left` internally, so we
            // pass the raw Rt register / #u3 immediate unchanged.
            Opcode::V6_vror => self.emit(OpKind::VAlign {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'u')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
                left: false,
            }),
            Opcode::V6_valignb => self.emit(OpKind::VAlign {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
                left: false,
            }),
            Opcode::V6_vlalignb => self.emit(OpKind::VAlign {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
                left: true,
            }),
            Opcode::V6_valignbi => self.emit(OpKind::VAlign {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                amount: SrcOperand::Imm((self.unsigned_imm(b'i') & 0x7) as i64),
                left: false,
            }),
            Opcode::V6_vlalignbi => self.emit(OpKind::VAlign {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                amount: SrcOperand::Imm((self.unsigned_imm(b'i') & 0x7) as i64),
                left: true,
            }),

            // HVX shift-round-saturate narrowing multiply
            //
            // `OpKind::VMulShiftSat` models per-lane
            //   p = ext(src1)·ext(src2) (i64);  p <<= shift_left;
            //   if round   p += 1<<(out_shift-1);
            //   if sat_bits!=0  clamp p to signed sat_bits range;
            //   out lane = (p >> out_shift) masked to src_elem (output elem = src_elem).
            //
            // --- vector-by-vector forms (direct VMulShiftSat) ---
            // Confirmed against sem/hvx_mpyv.rs:
            //   V6_vmpyhvsrs  Vd.h=vmpy(Vu.h,Vv.h):<<1:rnd:sat
            //     per half lane: prod=(Vu.h·Vv.h)<<1; rnd=prod+0x8000;
            //     sat_n(rnd,32); out.h=(s32>>16)&0xffff. => signed×signed,
            //     shift_left=1, round=true, sat_bits=32, out_shift=16.
            //   V6_vmpyuhvs   Vd.uh=vmpy(Vu.uh,Vv.uh):>>16
            //     per half lane: p=Vu.uh·Vv.uh (u64); out.h=(p>>16)&0xffff.
            //     => unsigned×unsigned, shift_left=0, round=false, sat_bits=0,
            //     out_shift=16.
            Opcode::V6_vmpyhvsrs => self.emit(OpKind::VMulShiftSat {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                src_elem: VecElementType::I16,
                lanes: 64,
                signed1: true,
                signed2: true,
                shift_left: 1,
                round: true,
                sat_bits: 32,
                out_shift: 16,
            }),
            Opcode::V6_vmpyuhvs => self.emit(OpKind::VMulShiftSat {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                src_elem: VecElementType::I16,
                lanes: 64,
                signed1: false,
                signed2: false,
                shift_left: 0,
                round: false,
                sat_bits: 0,
                out_shift: 16,
            }),

            // --- vector-by-scalar forms (VBroadcast(Rt) then VMulShiftSat) ---
            // The sem multiplies each even halfword lane by Rt.half[0] and each
            // odd halfword lane by Rt.half[1]. Broadcasting Rt with elem=I32,
            // lanes=32 yields t.word[i]=Rt, i.e. t.half[2i]=Rt.half[0] and
            // t.half[2i+1]=Rt.half[1] — exactly the sem's rt_half(rt,0)/(rt,1)
            // per even/odd halfword. A direct I16 VMulShiftSat of Vu against t
            // then matches the per-half-lane product/shift/sat/round/high-extract.
            // Confirmed against sem/hvx_mpyv.rs:
            //   V6_vmpyhss  Vd.h=vmpy(Vu.h,Rt.h):<<1:sat
            //     p=(Vu.h·Rt.h)<<1; sat_n(p,32); out.h=(s32>>16)&0xffff.
            //     => signed×signed, shift_left=1, round=false, sat_bits=32, out_shift=16.
            //   V6_vmpyhsrs same with +0x8000 round => round=true.
            Opcode::V6_vmpyhss | Opcode::V6_vmpyhsrs => {
                let round = matches!(op, Opcode::V6_vmpyhsrs);
                let t = self.ctx.alloc_vreg();
                self.emit(OpKind::VBroadcast {
                    dst: t,
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I32,
                    lanes: 32,
                });
                self.emit(OpKind::VMulShiftSat {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: t,
                    src_elem: VecElementType::I16,
                    lanes: 64,
                    signed1: true,
                    signed2: true,
                    shift_left: 1,
                    round,
                    sat_bits: 32,
                    out_shift: 16,
                });
            }

            // --- HVX vector compares -> Q vector-predicate ---
            // `Qd = vcmp.<cond>(Vu.<t>, Vv.<t>)`: for each elem-wide lane the
            // comparison sets all that lane's per-byte Q bits. Field letters
            // src1=u, src2=v, dst=d (confirmed against sem/hvx_cmp.rs). `eq` is
            // signedness-agnostic; `gt` is signed (Gt) vs unsigned (Gtu).
            Opcode::V6_veqb
            | Opcode::V6_vgtb
            | Opcode::V6_vgtub
            | Opcode::V6_veqh
            | Opcode::V6_vgth
            | Opcode::V6_vgtuh
            | Opcode::V6_veqw
            | Opcode::V6_vgtw
            | Opcode::V6_vgtuw => {
                let (cond, elem, lanes) = match op {
                    Opcode::V6_veqb => (VecCmpCond::Eq, VecElementType::I8, 128),
                    Opcode::V6_vgtb => (VecCmpCond::Gt, VecElementType::I8, 128),
                    Opcode::V6_vgtub => (VecCmpCond::Gtu, VecElementType::I8, 128),
                    Opcode::V6_veqh => (VecCmpCond::Eq, VecElementType::I16, 64),
                    Opcode::V6_vgth => (VecCmpCond::Gt, VecElementType::I16, 64),
                    Opcode::V6_vgtuh => (VecCmpCond::Gtu, VecElementType::I16, 64),
                    Opcode::V6_veqw => (VecCmpCond::Eq, VecElementType::I32, 32),
                    Opcode::V6_vgtw => (VecCmpCond::Gt, VecElementType::I32, 32),
                    // V6_vgtuw
                    _ => (VecCmpCond::Gtu, VecElementType::I32, 32),
                };
                self.emit(OpKind::VCmpToQ {
                    dst: self.lifter.hex_q(self.field(b'd')),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    cond,
                    elem,
                    lanes,
                    accumulate: None,
                });
            }

            // --- HVX vmux: per-byte select by a Q vector-predicate ---
            // `Vd.b[i] = Qt.bit[i] ? Vu.b[i] : Vv.b[i]`. The Q is read from
            // field `t` (sem uses qread_new(self.field(d, b't'))), true src = Vu,
            // false src = Vv.
            Opcode::V6_vmux => self.emit(OpKind::VBlend {
                dst: self.lifter.hex_v(self.field(b'd')),
                mask_q: self.lifter.hex_q(self.field(b't')),
                src_true: self.lifter.hex_v(self.field(b'u')),
                src_false: self.lifter.hex_v(self.field(b'v')),
            }),

            // --- HVX Q-predicate logic: Qd = OP(Qs, Qt) per-bit ---
            // Modeled as a VLane bitwise op over the 128-bit Q regs (two I64
            // lanes). Field letters src1=s, src2=t, dst=d (sem/hvx_cmp.rs reads
            // qread_new(self.field(d,b's'))/(b't')).
            Opcode::V6_pred_and
            | Opcode::V6_pred_or
            | Opcode::V6_pred_xor
            | Opcode::V6_pred_and_n => {
                let lane_op = match op {
                    Opcode::V6_pred_and => VLaneOp::And,
                    Opcode::V6_pred_or => VLaneOp::Or,
                    Opcode::V6_pred_xor => VLaneOp::Xor,
                    // V6_pred_and_n
                    _ => VLaneOp::AndNot,
                };
                self.emit(OpKind::VLane {
                    dst: self.lifter.hex_q(self.field(b'd')),
                    src1: self.lifter.hex_q(self.field(b's')),
                    src2: self.lifter.hex_q(self.field(b't')),
                    elem: VecElementType::I64,
                    lanes: 2,
                    op: lane_op,
                    signed: false,
                    set_ovf: false,
                });
            }

            // --- HVX Q-predicate unary / or-not logic ---
            // `Qd = not(Qs)` is the unary VLaneOp::Not (src2 unused, point it at
            // src1 so the op is well-formed). `Qd = or(Qs,!Qt)` is VLaneOp::OrNot
            // (`src1 | !src2`), matching the sem `qs[k] | !qt[k]`. Both run over
            // the 128-bit Q regs as two I64 lanes (sem/hvx_cmp.rs: src1=s, t=t).
            Opcode::V6_pred_not => {
                let s = self.lifter.hex_q(self.field(b's'));
                self.emit(OpKind::VLane {
                    dst: self.lifter.hex_q(self.field(b'd')),
                    src1: s,
                    src2: s,
                    elem: VecElementType::I64,
                    lanes: 2,
                    op: VLaneOp::Not,
                    signed: false,
                    set_ovf: false,
                });
            }
            Opcode::V6_pred_or_n => {
                self.emit(OpKind::VLane {
                    dst: self.lifter.hex_q(self.field(b'd')),
                    src1: self.lifter.hex_q(self.field(b's')),
                    src2: self.lifter.hex_q(self.field(b't')),
                    elem: VecElementType::I64,
                    lanes: 2,
                    op: VLaneOp::OrNot,
                    signed: false,
                    set_ovf: false,
                });
            }

            // --- HVX scalar 2-tap vdmpy halfword reduces -> word ---
            // `Vd.w = vdmpy(Vu.h, Rt.<t>)`: each word lane i = Σ_{k<2}
            // Vu.h[2i+k] * Rt.<t>[(2i+k)%lanes]. Broadcast Rt as I32 word lanes
            // into a temp so temp.b[n] = Rt.b[n%4] (and temp.h[n] = Rt.h[n%2]),
            // matching the sem's per-lane Rt reuse, then run a 2-tap VReduceMul of
            // Vu against the temp. dst base = self.field('x') for _acc else self.field('d').
            //   vdmpyhb     Vu.h(s) * Rt.b(s)  -> w,  no sat   (src2 I8)
            //   vdmpyhsat   Vu.h(s) * Rt.h(s)  -> w,  sat32    (src2 I16)
            //   vdmpyhsusat Vu.h(s) * Rt.uh(u) -> w,  sat32    (src2 I16, unsigned)
            // HVX vector saturation does not set USR (verified by prior sat ops).
            Opcode::V6_vdmpyhb
            | Opcode::V6_vdmpyhb_acc
            | Opcode::V6_vdmpyhsat
            | Opcode::V6_vdmpyhsat_acc
            | Opcode::V6_vdmpyhsusat
            | Opcode::V6_vdmpyhsusat_acc => {
                let acc = matches!(
                    op,
                    Opcode::V6_vdmpyhb_acc | Opcode::V6_vdmpyhsat_acc | Opcode::V6_vdmpyhsusat_acc
                );
                let (src2_elem, signed2, sat) = match op {
                    Opcode::V6_vdmpyhb | Opcode::V6_vdmpyhb_acc => {
                        (VecElementType::I8, true, false)
                    }
                    Opcode::V6_vdmpyhsat | Opcode::V6_vdmpyhsat_acc => {
                        (VecElementType::I16, true, true)
                    }
                    // V6_vdmpyhsusat(_acc): Rt.uh is unsigned
                    _ => (VecElementType::I16, false, true),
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
                    src1_elem: VecElementType::I16, // Vu.h (signed)
                    src2_elem,
                    out_elem: VecElementType::I32,
                    taps: 2,
                    signed1: true,
                    signed2,
                    sat,
                    // vdmpyhsat(_acc)/vdmpyhsusat(_acc) sem uses ctx.sat_n -> OVF;
                    // vdmpyhb(_acc) does not saturate (sat=false, no OVF).
                    set_ovf: sat,
                    acc,
                });
            }

            // --- HVX accumulating vector compares -> Q vector-predicate ---
            // `Qx {&=,|=,^=} vcmp.<cond>(Vu.<t>, Vv.<t>)`: recompute a per-element
            // compare into a per-byte Q mask, then combine it bit-wise into the
            // EXISTING architectural Qx via And/Or/Xor (read-modify-write). The Q is
            // both source and destination -> field letter `x` (confirmed against
            // sem/hvx_cmpacc.rs: qx = self.field(d, b'x'), old = ctx.qread(qx)). src1=u,
            // src2=v. `eq` is signedness-agnostic (the assembler maps the unsigned
            // ub/uh/uw `eq` forms onto these signed b/h/w encodings); `gt` is signed
            // (Gt) vs unsigned (Gtu).
            Opcode::V6_veqb_and
            | Opcode::V6_veqb_or
            | Opcode::V6_veqb_xor
            | Opcode::V6_veqh_and
            | Opcode::V6_veqh_or
            | Opcode::V6_veqh_xor
            | Opcode::V6_veqw_and
            | Opcode::V6_veqw_or
            | Opcode::V6_veqw_xor
            | Opcode::V6_vgtb_and
            | Opcode::V6_vgtb_or
            | Opcode::V6_vgtb_xor
            | Opcode::V6_vgth_and
            | Opcode::V6_vgth_or
            | Opcode::V6_vgth_xor
            | Opcode::V6_vgtw_and
            | Opcode::V6_vgtw_or
            | Opcode::V6_vgtw_xor
            | Opcode::V6_vgtub_and
            | Opcode::V6_vgtub_or
            | Opcode::V6_vgtub_xor
            | Opcode::V6_vgtuh_and
            | Opcode::V6_vgtuh_or
            | Opcode::V6_vgtuh_xor
            | Opcode::V6_vgtuw_and
            | Opcode::V6_vgtuw_or
            | Opcode::V6_vgtuw_xor => {
                let (cond, elem, lanes) = match op {
                    Opcode::V6_veqb_and | Opcode::V6_veqb_or | Opcode::V6_veqb_xor => {
                        (VecCmpCond::Eq, VecElementType::I8, 128)
                    }
                    Opcode::V6_veqh_and | Opcode::V6_veqh_or | Opcode::V6_veqh_xor => {
                        (VecCmpCond::Eq, VecElementType::I16, 64)
                    }
                    Opcode::V6_veqw_and | Opcode::V6_veqw_or | Opcode::V6_veqw_xor => {
                        (VecCmpCond::Eq, VecElementType::I32, 32)
                    }
                    Opcode::V6_vgtb_and | Opcode::V6_vgtb_or | Opcode::V6_vgtb_xor => {
                        (VecCmpCond::Gt, VecElementType::I8, 128)
                    }
                    Opcode::V6_vgth_and | Opcode::V6_vgth_or | Opcode::V6_vgth_xor => {
                        (VecCmpCond::Gt, VecElementType::I16, 64)
                    }
                    Opcode::V6_vgtw_and | Opcode::V6_vgtw_or | Opcode::V6_vgtw_xor => {
                        (VecCmpCond::Gt, VecElementType::I32, 32)
                    }
                    Opcode::V6_vgtub_and | Opcode::V6_vgtub_or | Opcode::V6_vgtub_xor => {
                        (VecCmpCond::Gtu, VecElementType::I8, 128)
                    }
                    Opcode::V6_vgtuh_and | Opcode::V6_vgtuh_or | Opcode::V6_vgtuh_xor => {
                        (VecCmpCond::Gtu, VecElementType::I16, 64)
                    }
                    // vgtuw_{and,or,xor}
                    _ => (VecCmpCond::Gtu, VecElementType::I32, 32),
                };
                let acc = match op {
                    Opcode::V6_veqb_and
                    | Opcode::V6_veqh_and
                    | Opcode::V6_veqw_and
                    | Opcode::V6_vgtb_and
                    | Opcode::V6_vgth_and
                    | Opcode::V6_vgtw_and
                    | Opcode::V6_vgtub_and
                    | Opcode::V6_vgtuh_and
                    | Opcode::V6_vgtuw_and => VLaneOp::And,
                    Opcode::V6_veqb_or
                    | Opcode::V6_veqh_or
                    | Opcode::V6_veqw_or
                    | Opcode::V6_vgtb_or
                    | Opcode::V6_vgth_or
                    | Opcode::V6_vgtw_or
                    | Opcode::V6_vgtub_or
                    | Opcode::V6_vgtuh_or
                    | Opcode::V6_vgtuw_or => VLaneOp::Or,
                    // _xor variants
                    _ => VLaneOp::Xor,
                };
                self.emit(OpKind::VCmpToQ {
                    dst: self.lifter.hex_q(self.field(b'x')),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    cond,
                    elem,
                    lanes,
                    accumulate: Some(acc),
                });
            }

            _ => return false,
        }
        true
    }
}
