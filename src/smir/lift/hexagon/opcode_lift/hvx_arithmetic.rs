//! HVX elementwise arithmetic, shifts, and reductions.

use super::{OpcodeEmitter, Registers};
use crate::isa::hexagon::opcode::Opcode;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{ShiftOp, SrcOperand, VLaneOp, VShiftVKind, VecElementType, VecWidth};

impl OpcodeEmitter<'_> {
    pub(super) fn hvx_arithmetic(&mut self) -> bool {
        let op = self.dop.opcode;
        let Registers { rd_n, rx_n, .. } = self.regs;
        match op {
            // HVX (V6_*) elementwise integer vector ops
            //
            // HVX vectors are 1024-bit (V0..V31). The SMIR vector ops execute
            // over the full 1024-bit VecValue via read_vec/write_vec, which map
            // VReg::Arch(Hexagon::V(n)) to the interpreter's V state. We use
            // elem=I8/lanes=128 (byte), I16/lanes=64 (half), I32/lanes=32 (word).
            //
            // Field layout mirrors the sem layer (sem/hvx*.rs): the dest vreg is
            // `self.field(b'd')`, the two vector sources are `self.field(b'u')` and `self.field(b'v')`,
            // the scalar shift-amount register (vasl/vlsr-by-Rt) is `self.field(b't')`.

            // non-saturating vector add (Vd = vadd(Vu,Vv))
            // VAdd uses wrapping_add per lane: matches V6_vaddb/h/w exactly.
            Opcode::V6_vaddb => self.emit(OpKind::VAdd {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I8,
                lanes: 128,
            }),
            Opcode::V6_vaddh => self.emit(OpKind::VAdd {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I16,
                lanes: 64,
            }),
            Opcode::V6_vaddw => self.emit(OpKind::VAdd {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I32,
                lanes: 32,
            }),

            // non-saturating vector sub (Vd = vsub(Vu,Vv))
            // VSub uses wrapping_sub per lane: matches V6_vsubb/h/w exactly.
            // sem computes a.wrapping_sub(b) with a=Vu, b=Vv (map_*(&vu,&vv,..)).
            Opcode::V6_vsubb => self.emit(OpKind::VSub {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I8,
                lanes: 128,
            }),
            Opcode::V6_vsubh => self.emit(OpKind::VSub {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I16,
                lanes: 64,
            }),
            Opcode::V6_vsubw => self.emit(OpKind::VSub {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I32,
                lanes: 32,
            }),

            // unsigned vector min/max
            // The SMIR VMax operates on the zero-extended lane value (get_lane
            // masks to elem_bits), so a.max(b) is an UNSIGNED compare. That
            // matches V6_vmaxub/vmaxuh (unsigned max) only. The signed forms
            // (vmaxb/h/w) and VMin (interp stub) are reported in needs_opkind.
            Opcode::V6_vmaxub => self.emit(OpKind::VMax {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I8,
                lanes: 128,
            }),
            Opcode::V6_vmaxuh => self.emit(OpKind::VMax {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I16,
                lanes: 64,
            }),

            // non-widening vector integer multiply (low half)
            // V6_vmpyih: Vd.h = vmpyi(Vu.h, Vv.h) — per-halfword 16x16 product
            // keeping the LOW 16 bits. VMul routes through vec_binary_op with
            // wrapping_mul on zero-extended lanes, then set_lane masks to 16
            // bits. The low 16 bits of an integer product are identical for
            // signed and unsigned operands, so this is bit-exact with the sem
            // layer's `(get_h(a,i) as i32 * get_h(b,i) as i32) as u16`.
            // (The scalar-by-vector forms vmpyihb/vmpyiwb/vmpyiwh select a
            // byte/half of Rt per lane (i%4 / i%2); VMul is vector-by-vector
            // only and cannot express them — reported in needs_opkind.)
            Opcode::V6_vmpyih => self.emit(OpKind::VMul {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I16,
                lanes: 64,
            }),
            // V6_vmpyih_acc: Vx.h += vmpyi(Vu.h, Vv.h). Compose the low-half
            // product (VMul -> temp) then a wrapping per-halfword add into Vx
            // (VLane::Add). The low 16 bits of the product are signedness-
            // independent, matching the sem `get_h_signed + sh*sh` truncation.
            Opcode::V6_vmpyih_acc => {
                let tmp = self.ctx.alloc_vreg();
                self.emit(OpKind::VMul {
                    dst: tmp,
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    elem: VecElementType::I16,
                    lanes: 64,
                });
                let vx = self.lifter.hex_v(self.field(b'x'));
                self.emit(OpKind::VLane {
                    dst: vx,
                    src1: vx,
                    src2: tmp,
                    elem: VecElementType::I16,
                    lanes: 64,
                    op: VLaneOp::Add,
                    signed: false,
                    set_ovf: false,
                });
            }

            // vector shifts by scalar Rt
            // VShift reads a single scalar amount and shifts every lane by it,
            // masking the result to elem_bits. The interp computes amt % elem_bits
            // which equals the sem layer's `rt & (elem_bits-1)`.
            //   Lsl (vasl*) and Lsr (vlsr*) match bit-exactly.
            //   Asr (vasr*) does NOT match: VShift's Asr treats the zero-extended
            //   lane as i64 (no per-lane sign extension), so negative lanes shift
            //   in zeros instead of the sign bit. Reported in needs_opkind.
            Opcode::V6_vaslh => self.emit(OpKind::VShift {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
                shift: ShiftOp::Lsl,
                elem: VecElementType::I16,
                lanes: 64,
            }),
            Opcode::V6_vaslw => self.emit(OpKind::VShift {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
                shift: ShiftOp::Lsl,
                elem: VecElementType::I32,
                lanes: 32,
            }),
            Opcode::V6_vlsrb => self.emit(OpKind::VShift {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
                shift: ShiftOp::Lsr,
                elem: VecElementType::I8,
                lanes: 128,
            }),
            Opcode::V6_vlsrh => self.emit(OpKind::VShift {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
                shift: ShiftOp::Lsr,
                elem: VecElementType::I16,
                lanes: 64,
            }),
            Opcode::V6_vlsrw => self.emit(OpKind::VShift {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: SrcOperand::Reg(self.lifter.hex_reg(self.field(b't'))),
                shift: ShiftOp::Lsr,
                elem: VecElementType::I32,
                lanes: 32,
            }),

            // per-lane bidirectional vector-amount shifts
            // `Vd = vasl/vasr/vlsr(Vu, Vv)`: each lane of the value Vu (fld 'u')
            // is shifted by the signed per-lane amount in Vv (fld 'v'), where the
            // sem takes `sxtn(low log2(elem_bits)+1 bits of the amount lane)`
            // (n=5 for .h, n=6 for .w). OpKind::VShiftV reproduces this exactly,
            // bidirectional (a negative amount shifts the opposite way).
            //   VShiftVKind::AshiftL = vaslhv/vaslwv (arithmetic left)
            //   VShiftVKind::AshiftR = vasrhv/vasrwv (arithmetic right)
            //   VShiftVKind::LshiftR = vlsrhv/vlsrwv (logical right)
            Opcode::V6_vaslhv => self.emit(OpKind::VShiftV {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I16,
                lanes: 64,
                kind: VShiftVKind::AshiftL,
            }),
            Opcode::V6_vaslwv => self.emit(OpKind::VShiftV {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I32,
                lanes: 32,
                kind: VShiftVKind::AshiftL,
            }),
            Opcode::V6_vasrhv => self.emit(OpKind::VShiftV {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I16,
                lanes: 64,
                kind: VShiftVKind::AshiftR,
            }),
            Opcode::V6_vasrwv => self.emit(OpKind::VShiftV {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I32,
                lanes: 32,
                kind: VShiftVKind::AshiftR,
            }),
            Opcode::V6_vlsrhv => self.emit(OpKind::VShiftV {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I16,
                lanes: 64,
                kind: VShiftVKind::LshiftR,
            }),
            Opcode::V6_vlsrwv => self.emit(OpKind::VShiftV {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                amount: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I32,
                lanes: 32,
                kind: VShiftVKind::LshiftR,
            }),

            // vassign: Vd = Vu (full-vector copy)
            // VMov uses read_vec/write_vec over the full 1024-bit VecValue.
            Opcode::V6_vassign => self.emit(OpKind::VMov {
                dst: self.lifter.hex_v(self.field(b'd')),
                src: self.lifter.hex_v(self.field(b'u')),
                width: VecWidth::V512,
            }),

            // HVX elementwise VLane ops
            //
            // `OpKind::VLane` runs `op` over `lanes` elements of `elem` bits
            // across the full 1024-bit HVX vector, signed iff `signed`. Field
            // layout is the VV form `Vd = op(Vu, Vv)`: dest `self.field(b'd')`, sources
            // `self.field(b'u')`/`self.field(b'v')`, matching the existing VAdd/VSub arms.
            //
            // `vlane`     — single-vector  Vd = op(Vu, Vv).
            // `vlane_dv`  — dual-vector    Vdd = op(Vuu, Vvv): two independent
            //                elementwise ops over the even/odd register of each
            //                pair (sem dispatches via `dv_*`; raw decoded fields
            //                are normalized to even pair bases before `+1`).
            // ---- bitwise logical (elem/lanes irrelevant; span 1024 bits as
            // 32 x I32). sem: map_w(a&b / a|b / a^b). ----
            Opcode::V6_vand => self.vlane(VLaneOp::And, VecElementType::I32, 32, false, false),
            Opcode::V6_vor => self.vlane(VLaneOp::Or, VecElementType::I32, 32, false, false),
            Opcode::V6_vxor => self.vlane(VLaneOp::Xor, VecElementType::I32, 32, false, false),

            // signed min/max (sem hvx_minmax: (a as iN).min/max)
            Opcode::V6_vmaxb => self.vlane(VLaneOp::Max, VecElementType::I8, 128, true, false),
            Opcode::V6_vmaxh => self.vlane(VLaneOp::Max, VecElementType::I16, 64, true, false),
            Opcode::V6_vmaxw => self.vlane(VLaneOp::Max, VecElementType::I32, 32, true, false),
            Opcode::V6_vminb => self.vlane(VLaneOp::Min, VecElementType::I8, 128, true, false),
            Opcode::V6_vminh => self.vlane(VLaneOp::Min, VecElementType::I16, 64, true, false),
            Opcode::V6_vminw => self.vlane(VLaneOp::Min, VecElementType::I32, 32, true, false),
            // ---- unsigned min/max (sem: a.min/max on the raw lane). vmaxub/uh
            // use the VMax operation above.
            Opcode::V6_vminub => self.vlane(VLaneOp::Min, VecElementType::I8, 128, false, false),
            Opcode::V6_vminuh => self.vlane(VLaneOp::Min, VecElementType::I16, 64, false, false),

            // ---- signed saturating add/sub (single vector). sem clamps the
            // widened signed sum/difference to the lane's signed range. ----
            Opcode::V6_vaddbsat => {
                self.vlane(VLaneOp::AddSat, VecElementType::I8, 128, true, false)
            }
            Opcode::V6_vaddhsat => {
                self.vlane(VLaneOp::AddSat, VecElementType::I16, 64, true, false)
            }
            Opcode::V6_vaddwsat => {
                self.vlane(VLaneOp::AddSat, VecElementType::I32, 32, true, false)
            }
            Opcode::V6_vsubbsat => {
                self.vlane(VLaneOp::SubSat, VecElementType::I8, 128, true, false)
            }
            Opcode::V6_vsubhsat => {
                self.vlane(VLaneOp::SubSat, VecElementType::I16, 64, true, false)
            }
            Opcode::V6_vsubwsat => {
                self.vlane(VLaneOp::SubSat, VecElementType::I32, 32, true, false)
            }
            // ---- unsigned saturating add/sub (single vector). sem clamps to the
            // lane's unsigned range (checked_add / saturating_sub). ----
            Opcode::V6_vaddubsat => {
                self.vlane(VLaneOp::AddSat, VecElementType::I8, 128, false, false)
            }
            Opcode::V6_vadduhsat => {
                self.vlane(VLaneOp::AddSat, VecElementType::I16, 64, false, false)
            }
            Opcode::V6_vadduwsat => {
                self.vlane(VLaneOp::AddSat, VecElementType::I32, 32, false, false)
            }
            Opcode::V6_vsububsat => {
                self.vlane(VLaneOp::SubSat, VecElementType::I8, 128, false, false)
            }
            Opcode::V6_vsubuhsat => {
                self.vlane(VLaneOp::SubSat, VecElementType::I16, 64, false, false)
            }

            // plain (wrapping) add/sub, dual-vector (Vdd = op(Vuu, Vvv))
            // sem dv_b/dv_h/dv_w apply wrapping add/sub to each vector of the pair.
            Opcode::V6_vaddb_dv => self.vlane_dv(VLaneOp::Add, VecElementType::I8, 128, false),
            Opcode::V6_vaddh_dv => self.vlane_dv(VLaneOp::Add, VecElementType::I16, 64, false),
            Opcode::V6_vaddw_dv => self.vlane_dv(VLaneOp::Add, VecElementType::I32, 32, false),
            Opcode::V6_vsubb_dv => self.vlane_dv(VLaneOp::Sub, VecElementType::I8, 128, false),
            Opcode::V6_vsubh_dv => self.vlane_dv(VLaneOp::Sub, VecElementType::I16, 64, false),
            Opcode::V6_vsubw_dv => self.vlane_dv(VLaneOp::Sub, VecElementType::I32, 32, false),

            // saturating add/sub, dual-vector (Vdd = op(Vuu, Vvv))
            // signed
            Opcode::V6_vaddbsat_dv => self.vlane_dv(VLaneOp::AddSat, VecElementType::I8, 128, true),
            Opcode::V6_vaddhsat_dv => self.vlane_dv(VLaneOp::AddSat, VecElementType::I16, 64, true),
            Opcode::V6_vaddwsat_dv => self.vlane_dv(VLaneOp::AddSat, VecElementType::I32, 32, true),
            Opcode::V6_vsubbsat_dv => self.vlane_dv(VLaneOp::SubSat, VecElementType::I8, 128, true),
            Opcode::V6_vsubhsat_dv => self.vlane_dv(VLaneOp::SubSat, VecElementType::I16, 64, true),
            Opcode::V6_vsubwsat_dv => self.vlane_dv(VLaneOp::SubSat, VecElementType::I32, 32, true),
            // unsigned
            Opcode::V6_vaddubsat_dv => {
                self.vlane_dv(VLaneOp::AddSat, VecElementType::I8, 128, false)
            }
            Opcode::V6_vadduhsat_dv => {
                self.vlane_dv(VLaneOp::AddSat, VecElementType::I16, 64, false)
            }
            Opcode::V6_vadduwsat_dv => {
                self.vlane_dv(VLaneOp::AddSat, VecElementType::I32, 32, false)
            }
            Opcode::V6_vsububsat_dv => {
                self.vlane_dv(VLaneOp::SubSat, VecElementType::I8, 128, false)
            }
            Opcode::V6_vsubuhsat_dv => {
                self.vlane_dv(VLaneOp::SubSat, VecElementType::I16, 64, false)
            }
            Opcode::V6_vsubuwsat_dv => {
                self.vlane_dv(VLaneOp::SubSat, VecElementType::I32, 32, false)
            }

            // truncating average (a+b)>>1 (sem hvx_minmax: avg(...,0))
            // unsigned
            Opcode::V6_vavgub => self.vlane(VLaneOp::Avg, VecElementType::I8, 128, false, false),
            Opcode::V6_vavguh => self.vlane(VLaneOp::Avg, VecElementType::I16, 64, false, false),
            Opcode::V6_vavguw => self.vlane(VLaneOp::Avg, VecElementType::I32, 32, false, false),
            // signed
            Opcode::V6_vavgb => self.vlane(VLaneOp::Avg, VecElementType::I8, 128, true, false),
            Opcode::V6_vavgh => self.vlane(VLaneOp::Avg, VecElementType::I16, 64, true, false),
            Opcode::V6_vavgw => self.vlane(VLaneOp::Avg, VecElementType::I32, 32, true, false),
            // rounding average (a+b+1)>>1 (sem: avg(...,1))
            // unsigned
            Opcode::V6_vavgubrnd => {
                self.vlane(VLaneOp::AvgRnd, VecElementType::I8, 128, false, false)
            }
            Opcode::V6_vavguhrnd => {
                self.vlane(VLaneOp::AvgRnd, VecElementType::I16, 64, false, false)
            }
            Opcode::V6_vavguwrnd => {
                self.vlane(VLaneOp::AvgRnd, VecElementType::I32, 32, false, false)
            }
            // signed
            Opcode::V6_vavgbrnd => {
                self.vlane(VLaneOp::AvgRnd, VecElementType::I8, 128, true, false)
            }
            Opcode::V6_vavghrnd => {
                self.vlane(VLaneOp::AvgRnd, VecElementType::I16, 64, true, false)
            }
            Opcode::V6_vavgwrnd => {
                self.vlane(VLaneOp::AvgRnd, VecElementType::I32, 32, true, false)
            }

            // absolute difference |a-b| (non-saturating)
            // unsigned (sem: if a>b {a-b} else {b-a} on the raw lane)
            Opcode::V6_vabsdiffub => {
                self.vlane(VLaneOp::AbsDiff, VecElementType::I8, 128, false, false)
            }
            Opcode::V6_vabsdiffuh => {
                self.vlane(VLaneOp::AbsDiff, VecElementType::I16, 64, false, false)
            }
            // signed (sem: (a as iN - b as iN).unsigned_abs())
            Opcode::V6_vabsdiffh => {
                self.vlane(VLaneOp::AbsDiff, VecElementType::I16, 64, true, false)
            }
            Opcode::V6_vabsdiffw => {
                self.vlane(VLaneOp::AbsDiff, VecElementType::I32, 32, true, false)
            }

            // ---- per-lane UNARY ops (OpKind::VLaneUnary). u8 discriminants:
            //   0=Not 1=Abs 2=AbsSat 3=Clz 4=Popcount 5=NormAmt 6=Neg ----
            // vnot: bitwise NOT of the whole vector (sem hvx_misc: !byte). Span
            // as 32 x I32; signedness irrelevant.
            Opcode::V6_vnot => self.vunary(0u8, VecElementType::I32, 32, false),
            // vabs*: per-lane wrapping absolute value (sem hvx_minmax). MIN
            // wraps to MIN (no sat). Signed source lane.
            Opcode::V6_vabsb => self.vunary(1u8, VecElementType::I8, 128, true),
            Opcode::V6_vabsh => self.vunary(1u8, VecElementType::I16, 64, true),
            Opcode::V6_vabsw => self.vunary(1u8, VecElementType::I32, 32, true),
            // vabs*_sat: |a| clamped to the signed max (MIN -> MAX).
            Opcode::V6_vabsb_sat => self.vunary(2u8, VecElementType::I8, 128, true),
            Opcode::V6_vabsh_sat => self.vunary(2u8, VecElementType::I16, 64, true),
            Opcode::V6_vabsw_sat => self.vunary(2u8, VecElementType::I32, 32, true),
            // vcl0*: count leading zeros within the lane (sem hvx_shift).
            Opcode::V6_vcl0h => self.vunary(3u8, VecElementType::I16, 64, false),
            Opcode::V6_vcl0w => self.vunary(3u8, VecElementType::I32, 32, false),
            // vpopcounth: per-halfword population count (sem hvx_shift).
            Opcode::V6_vpopcounth => self.vunary(4u8, VecElementType::I16, 64, false),
            // vnormamt*: max(clz, clo) - 1 within the lane (sem hvx_shift).
            Opcode::V6_vnormamth => self.vunary(5u8, VecElementType::I16, 64, false),
            Opcode::V6_vnormamtw => self.vunary(5u8, VecElementType::I32, 32, false),

            // ---- vnavg: (ext(a) - ext(b)) >> 1 (arithmetic) (sem hvx_minmax).
            // signed source for b/h/w, unsigned source (i64-extended) for ub. ----
            Opcode::V6_vnavgb => self.emit(OpKind::VNavg {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I8,
                lanes: 128,
                signed: true,
            }),
            Opcode::V6_vnavgh => self.emit(OpKind::VNavg {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I16,
                lanes: 64,
                signed: true,
            }),
            Opcode::V6_vnavgw => self.emit(OpKind::VNavg {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I32,
                lanes: 32,
                signed: true,
            }),
            Opcode::V6_vnavgub => self.emit(OpKind::VNavg {
                dst: self.lifter.hex_v(self.field(b'd')),
                src1: self.lifter.hex_v(self.field(b'u')),
                src2: self.lifter.hex_v(self.field(b'v')),
                elem: VecElementType::I8,
                lanes: 128,
                signed: false,
            }),

            // ---- vaddclb{h,w}: Vd = vadd(vclb(Vu), Vv) per lane (sem
            // hvx_addsub.rs). Count-leading-sign-bits of Vu (VLaneUnary Clb,
            // u8 op 7) into a temp, then a wrapping per-lane add of Vv. clb =
            // max(clz, clo) capped at the element width. ----
            Opcode::V6_vaddclbh | Opcode::V6_vaddclbw => {
                let (elem, lanes) = if matches!(op, Opcode::V6_vaddclbh) {
                    (VecElementType::I16, 64u8)
                } else {
                    (VecElementType::I32, 32u8)
                };
                let tmp = self.ctx.alloc_vreg();
                self.emit(OpKind::VLaneUnary {
                    dst: tmp,
                    src: self.lifter.hex_v(self.field(b'u')),
                    elem,
                    lanes,
                    op: 7u8,
                    signed: false,
                });
                self.emit(OpKind::VLane {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    src1: tmp,
                    src2: self.lifter.hex_v(self.field(b'v')),
                    elem,
                    lanes,
                    op: VLaneOp::Add,
                    signed: false,
                    set_ovf: false,
                });
            }

            // HVX vector-by-vector WIDENING multiplies -> register PAIR.
            //
            // `Vdd.<2w> = vmpy(Vu.<w>, Vv.<w>)` (and the `Vxx += ...` acc form):
            // each pair of adjacent NARROW lanes is multiplied into a
            // double-width product; the EVEN narrow lanes' products go to the
            // low vector (V[base]) and the ODD lanes' to the high (V[base+1]).
            // OpKind::VWidenMul models exactly this layout (see interpret.rs):
            // even/odd split, per-operand signedness, and `acc` read-modify-
            // write of the dst pair. `src_elem` is the NARROW lane type — I8
            // for byte multiplies (-> halfword pair), I16 for half (-> word
            // pair). The dst pair base is `self.field(b'd')` for the plain form and
            // `self.field(b'x')` for the `_acc` form (which reads+writes that pair).
            //
            // Mapping (confirmed against sem/hvx_mpyv.rs):
            //   vmpybv   Vu.b  x Vv.b  -> .h pair  signed×signed
            //   vmpybusv Vu.ub x Vv.b  -> .h pair  unsigned×signed
            //   vmpyubv  Vu.ub x Vv.ub -> .uh pair unsigned×unsigned
            //   vmpyhv   Vu.h  x Vv.h  -> .w pair  signed×signed
            //   vmpyhus  Vu.h  x Vv.uh -> .w pair  signed×unsigned
            //   vmpyuhv  Vu.uh x Vv.uh -> .uw pair unsigned×unsigned
            // The sem layer wraps the (acc + product) into the lane width via
            // `as u16`/`as u32`, identical to VWidenMul's wrapping_add + masked
            // set_lane, so signed/unsigned accumulate forms are bit-identical.
            Opcode::V6_vmpybv | Opcode::V6_vmpybv_acc => {
                let base = if matches!(op, Opcode::V6_vmpybv_acc) {
                    rx_n
                } else {
                    rd_n
                };
                self.emit(OpKind::VWidenMul {
                    dst_lo: self.lifter.hex_v(base),
                    dst_hi: self.lifter.hex_v(base + 1),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    src_elem: VecElementType::I8,
                    signed1: true,
                    signed2: true,
                    acc: matches!(op, Opcode::V6_vmpybv_acc),
                });
            }
            Opcode::V6_vmpybusv | Opcode::V6_vmpybusv_acc => {
                let base = if matches!(op, Opcode::V6_vmpybusv_acc) {
                    rx_n
                } else {
                    rd_n
                };
                self.emit(OpKind::VWidenMul {
                    dst_lo: self.lifter.hex_v(base),
                    dst_hi: self.lifter.hex_v(base + 1),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    src_elem: VecElementType::I8,
                    signed1: false,
                    signed2: true,
                    acc: matches!(op, Opcode::V6_vmpybusv_acc),
                });
            }
            Opcode::V6_vmpyubv | Opcode::V6_vmpyubv_acc => {
                let base = if matches!(op, Opcode::V6_vmpyubv_acc) {
                    rx_n
                } else {
                    rd_n
                };
                self.emit(OpKind::VWidenMul {
                    dst_lo: self.lifter.hex_v(base),
                    dst_hi: self.lifter.hex_v(base + 1),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    src_elem: VecElementType::I8,
                    signed1: false,
                    signed2: false,
                    acc: matches!(op, Opcode::V6_vmpyubv_acc),
                });
            }
            Opcode::V6_vmpyhv | Opcode::V6_vmpyhv_acc => {
                let base = if matches!(op, Opcode::V6_vmpyhv_acc) {
                    rx_n
                } else {
                    rd_n
                };
                self.emit(OpKind::VWidenMul {
                    dst_lo: self.lifter.hex_v(base),
                    dst_hi: self.lifter.hex_v(base + 1),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    src_elem: VecElementType::I16,
                    signed1: true,
                    signed2: true,
                    acc: matches!(op, Opcode::V6_vmpyhv_acc),
                });
            }
            Opcode::V6_vmpyhus | Opcode::V6_vmpyhus_acc => {
                let base = if matches!(op, Opcode::V6_vmpyhus_acc) {
                    rx_n
                } else {
                    rd_n
                };
                self.emit(OpKind::VWidenMul {
                    dst_lo: self.lifter.hex_v(base),
                    dst_hi: self.lifter.hex_v(base + 1),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    src_elem: VecElementType::I16,
                    signed1: true,
                    signed2: false,
                    acc: matches!(op, Opcode::V6_vmpyhus_acc),
                });
            }
            Opcode::V6_vmpyuhv | Opcode::V6_vmpyuhv_acc => {
                let base = if matches!(op, Opcode::V6_vmpyuhv_acc) {
                    rx_n
                } else {
                    rd_n
                };
                self.emit(OpKind::VWidenMul {
                    dst_lo: self.lifter.hex_v(base),
                    dst_hi: self.lifter.hex_v(base + 1),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    src_elem: VecElementType::I16,
                    signed1: false,
                    signed2: false,
                    acc: matches!(op, Opcode::V6_vmpyuhv_acc),
                });
            }

            // HVX vector-by-vector WIDENING add/sub -> register PAIR
            // (OpKind::VWidenAddSub). Same even/odd interleave layout as the
            // widening multiplies: even narrow lanes' results -> low vector
            // (V[base]), odd lanes' -> high (V[base+1]). The dest base is
            // `self.field(b'd')` for the plain form and `self.field(b'x')` for the `_acc`
            // form (which reads+writes that pair, sign-extending the existing
            // wide lane). Mapping confirmed against sem/hvx_addsub.rs
            // (widen_ubh / widen_hw):
            //   vaddubh/vsububh  ub op ub -> .h pair  (zero-ext both, sub allows -)
            //   vaddhw /vsubhw   h  op h  -> .w pair  (sign-ext both)
            //   vadduhw/vsubuhw  uh op uh -> .w pair  (zero-ext both)
            Opcode::V6_vaddubh
            | Opcode::V6_vaddubh_acc
            | Opcode::V6_vsububh
            | Opcode::V6_vaddhw
            | Opcode::V6_vaddhw_acc
            | Opcode::V6_vsubhw
            | Opcode::V6_vadduhw
            | Opcode::V6_vadduhw_acc
            | Opcode::V6_vsubuhw => {
                let acc = matches!(
                    op,
                    Opcode::V6_vaddubh_acc | Opcode::V6_vaddhw_acc | Opcode::V6_vadduhw_acc
                );
                let base = if acc { rx_n } else { rd_n };
                let (src_elem, signed, sub) = match op {
                    Opcode::V6_vaddubh | Opcode::V6_vaddubh_acc => {
                        (VecElementType::I8, false, false)
                    }
                    Opcode::V6_vsububh => (VecElementType::I8, false, true),
                    Opcode::V6_vaddhw | Opcode::V6_vaddhw_acc => (VecElementType::I16, true, false),
                    Opcode::V6_vsubhw => (VecElementType::I16, true, true),
                    Opcode::V6_vadduhw | Opcode::V6_vadduhw_acc => {
                        (VecElementType::I16, false, false)
                    }
                    // V6_vsubuhw
                    _ => (VecElementType::I16, false, true),
                };
                self.emit(OpKind::VWidenAddSub {
                    dst_lo: self.lifter.hex_v(base),
                    dst_hi: self.lifter.hex_v(base + 1),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    src_elem,
                    signed1: signed,
                    signed2: signed,
                    sub,
                    acc,
                });
            }

            // HVX horizontal reduce multiplies (OpKind::VReduceMul)
            // and scalar splats (OpKind::VBroadcast).
            //
            // `OpKind::VReduceMul` models the vrmpy/vdmpy reduce family:
            //   dst.lane[i] = (acc?dst[i]:0)
            //               + Σ_{k<taps} ext(src1[taps*i+k]) · ext(src2[taps*i+k])
            // where the OUTPUT lane is `src_elem_bits*taps` wide. `signed1`/
            // `signed2` select per-operand signedness of the sub-lane products.
            // This is bit-identical to the sem `set_w`/`set_h` wrapping stores
            // (interp wraps `s as u64` into the masked output lane), so the
            // non-saturating forms map exactly.
            //
            // VECTOR-VECTOR 4-tap byte dot product -> word (sem/hvx_rmpy.rs):
            //   vrmpyubv   ub*ub -> uw   unsigned×unsigned
            //   vrmpybv    b*b   -> w    signed×signed
            //   vrmpybusv  ub*b  -> w    unsigned×signed
            // dst base = self.field('d') (plain) / self.field('x') (_acc); the _acc form reads
            // and re-writes that vector (matched by VReduceMul `acc:true`).
            Opcode::V6_vrmpyubv | Opcode::V6_vrmpyubv_acc => {
                let acc = matches!(op, Opcode::V6_vrmpyubv_acc);
                let base = if acc { rx_n } else { rd_n };
                self.emit(OpKind::VReduceMul {
                    dst: self.lifter.hex_v(base),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    src1_elem: VecElementType::I8,
                    src2_elem: VecElementType::I8,
                    out_elem: VecElementType::I32,
                    taps: 4,
                    signed1: false,
                    signed2: false,
                    sat: false,
                    set_ovf: false,
                    acc,
                });
            }
            Opcode::V6_vrmpybv | Opcode::V6_vrmpybv_acc => {
                let acc = matches!(op, Opcode::V6_vrmpybv_acc);
                let base = if acc { rx_n } else { rd_n };
                self.emit(OpKind::VReduceMul {
                    dst: self.lifter.hex_v(base),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    src1_elem: VecElementType::I8,
                    src2_elem: VecElementType::I8,
                    out_elem: VecElementType::I32,
                    taps: 4,
                    signed1: true,
                    signed2: true,
                    sat: false,
                    set_ovf: false,
                    acc,
                });
            }
            Opcode::V6_vrmpybusv | Opcode::V6_vrmpybusv_acc => {
                let acc = matches!(op, Opcode::V6_vrmpybusv_acc);
                let base = if acc { rx_n } else { rd_n };
                self.emit(OpKind::VReduceMul {
                    dst: self.lifter.hex_v(base),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    src1_elem: VecElementType::I8,
                    src2_elem: VecElementType::I8,
                    out_elem: VecElementType::I32,
                    taps: 4,
                    signed1: false, // Vu.ub
                    signed2: true,  // Vv.b
                    sat: false,
                    set_ovf: false,
                    acc,
                });
            }
            // V6_vdmpyhvsat(_acc): vector-vector 2-tap halfword dot product ->
            // word, saturated to signed 32-bit. sem hvx_rmpy.rs sums two signed
            // h*h products (idx 2i, 2i+1) into word lane i, adds the signed dst
            // word for the acc form, then sat_n(.,32). Matches VReduceMul with
            // taps=2, signed×signed, sat, acc (which reads the dst sign-extended).
            Opcode::V6_vdmpyhvsat | Opcode::V6_vdmpyhvsat_acc => {
                let acc = matches!(op, Opcode::V6_vdmpyhvsat_acc);
                let base = if acc { rx_n } else { rd_n };
                self.emit(OpKind::VReduceMul {
                    dst: self.lifter.hex_v(base),
                    src1: self.lifter.hex_v(self.field(b'u')),
                    src2: self.lifter.hex_v(self.field(b'v')),
                    src1_elem: VecElementType::I16,
                    src2_elem: VecElementType::I16,
                    out_elem: VecElementType::I32,
                    taps: 2,
                    signed1: true,
                    signed2: true,
                    sat: true,
                    // vdmpyhvsat(_acc) sem (hvx_rmpy.rs) uses ctx.sat_n -> sets OVF.
                    set_ovf: true,
                    acc,
                });
            }

            // SCALAR splats: replicate the low `elem` bits of a GPR into every
            // lane (sem/hvx_perm.rs). lvsplatw -> word lanes, lvsplath -> half
            // lanes, lvsplatb -> byte lanes; dst = self.field('d'), scalar = self.field('t').
            Opcode::V6_lvsplatw => {
                self.emit(OpKind::VBroadcast {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I32,
                    lanes: 32,
                });
            }
            Opcode::V6_lvsplath => {
                self.emit(OpKind::VBroadcast {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I16,
                    lanes: 64,
                });
            }
            Opcode::V6_lvsplatb => {
                self.emit(OpKind::VBroadcast {
                    dst: self.lifter.hex_v(self.field(b'd')),
                    scalar: self.lifter.hex_reg(self.field(b't')),
                    elem: VecElementType::I8,
                    lanes: 128,
                });
            }

            // SCALAR 4-tap vrmpy (Vu.byte * Rt.byte, Rt's 4 bytes reused per
            // word lane): broadcast Rt across all 32 word lanes into an SSA temp
            // (so temp.byte[4i+k] = Rt.byte[k], the exact scalar reuse), then run
            // a 4-tap byte VReduceMul of Vu against that temp. dst base =
            // self.field('d') (plain) / self.field('x') (_acc).
            //   vrmpyub   ub*Rt.ub -> uw   unsigned×unsigned
            //   vrmpybus  ub*Rt.b  -> w    unsigned×signed
            Opcode::V6_vrmpyub
            | Opcode::V6_vrmpyub_acc
            | Opcode::V6_vrmpybus
            | Opcode::V6_vrmpybus_acc => {
                let acc = matches!(op, Opcode::V6_vrmpyub_acc | Opcode::V6_vrmpybus_acc);
                let signed2 = matches!(op, Opcode::V6_vrmpybus | Opcode::V6_vrmpybus_acc);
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
                    src1_elem: VecElementType::I8,
                    src2_elem: VecElementType::I8,
                    out_elem: VecElementType::I32,
                    taps: 4,
                    signed1: false, // Vu.ub
                    signed2,
                    sat: false,
                    set_ovf: false,
                    acc,
                });
            }

            // SCALAR 2-tap vdmpybus (Vu.ub * Rt.b -> halfword). The sem reuses
            // Rt bytes by lane: halfword lane i uses Rt.byte[(2i)%4] and
            // Rt.byte[(2i+1)%4]. Broadcasting Rt as I32 word lanes makes the
            // temp's byte n equal Rt.byte[n%4], so a 2-tap byte VReduceMul of Vu
            // against the temp sums temp.byte[2i] = Rt.byte[(2i)%4] and
            // temp.byte[2i+1] = Rt.byte[(2i+1)%4] — exactly the sem reuse. Output
            // halfword lane wraps via `s as u16`, identical to VReduceMul's
            // masked 16-bit store. dst base = self.field('d') / self.field('x').
            Opcode::V6_vdmpybus | Opcode::V6_vdmpybus_acc => {
                let acc = matches!(op, Opcode::V6_vdmpybus_acc);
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
                    src1_elem: VecElementType::I8,
                    src2_elem: VecElementType::I8,
                    out_elem: VecElementType::I16,
                    taps: 2,
                    signed1: false, // Vu.ub
                    signed2: true,  // Rt.b
                    acc,
                    sat: false,
                    set_ovf: false,
                });
            }

            _ => return false,
        }
        true
    }
}
