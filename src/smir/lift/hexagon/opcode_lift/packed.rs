//! Packed integer lane expansion and rounding.

use super::OpcodeEmitter;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{Condition, OpWidth, SrcOperand, VReg};

#[derive(Clone, Copy)]
pub(super) enum LaneOp {
    Add,
    Sub,
    Average,
    RoundAverage,
    ConvergentAverage,
    NegativeAverage,
    RoundNegativeAverage,
    ConvergentNegativeAverage,
    Min,
    Max,
    AbsDiff,
}
impl OpcodeEmitter<'_> {
    // ---- SIMD-within-register (SWAR) lane helpers ----------------------
    // Extract element lane `lane` (`bits`-wide) of a W64 pair/word temp
    // `src`, sign- or zero-extended to a full W64 value temp (mirrors
    // fGET{,U}{BYTE,HALF,WORD} from vecalu.rs). `lane`/`bits` MUST be
    // compile-time constants (Bfx lsb/width are u8 fields).
    pub(super) fn swar_get(&mut self, src: VReg, bits: u8, lane: u8, signed: bool) -> VReg {
        let v = self.ctx.alloc_vreg();
        self.emit(OpKind::Bfx {
            dst: v,
            src: src,
            lsb: lane * bits,
            width_bits: bits,
            sign_extend: signed,
            op_width: OpWidth::W64,
        });
        v
    }

    // Insert the low `bits` of W64 temp `val` into lane `lane` of the W64
    // accumulator temp `acc` (mirrors fSET{BYTE,HALF,WORD}), returning a
    // fresh temp. `lane`/`bits` are compile-time constants.
    pub(super) fn swar_set(&mut self, acc: VReg, val: VReg, bits: u8, lane: u8) -> VReg {
        let r = self.ctx.alloc_vreg();
        self.emit(OpKind::Bfi {
            dst: r,
            dst_in: acc,
            src: val,
            lsb: lane * bits,
            width_bits: bits,
            op_width: OpWidth::W64,
        });
        r
    }

    // A fresh W64 zero temp (SWAR accumulator seed).
    pub(super) fn w64_zero(&mut self) -> VReg {
        let z = self.ctx.alloc_vreg();
        self.emit(OpKind::Mov {
            dst: z,
            src: SrcOperand::Imm(0),
            width: OpWidth::W64,
        });
        z
    }

    // SatN of a W64 temp to `bits` (signed/unsigned), sticky OVF -> fresh
    // W64 temp. Mirrors ctx.sat_n / ctx.satu_n exactly (full pre-clamp src).
    pub(super) fn satn_w64(&mut self, v: VReg, bits: u8, signed: bool) -> VReg {
        let r = self.ctx.alloc_vreg();
        self.emit(OpKind::SatN {
            dst: r,
            src: SrcOperand::Reg(v),
            sat_bits: bits,
            signed: signed,
            set_ovf: true,
            width: OpWidth::W64,
        });
        r
    }

    // min/max of two W64 temps (signed comparison; the lane values are
    // already sign/zero-extended to the correct signedness) -> fresh temp.
    pub(super) fn minmax_w64(&mut self, a: VReg, b: VReg, is_max: bool) -> VReg {
        let c = self.ctx.alloc_vreg();
        self.emit(OpKind::Cmp {
            src1: a,
            src2: SrcOperand::Reg(b),
            width: OpWidth::W64,
        });
        self.emit(OpKind::SetCC {
            dst: c,
            cond: if is_max {
                Condition::Sgt
            } else {
                Condition::Slt
            },
            width: OpWidth::W64,
        });
        let r = self.ctx.alloc_vreg();
        self.emit(OpKind::Select {
            dst: r,
            cond: c,
            src_true: a,
            src_false: b,
            width: OpWidth::W64,
        });
        r
    }

    // abs of a signed W64 temp -> fresh temp: (x<0)? -x : x.
    pub(super) fn abs_w64(&mut self, v: VReg) -> VReg {
        let neg = self.ctx.alloc_vreg();
        self.emit(OpKind::Neg {
            dst: neg,
            src: v,
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        let lt0 = self.ctx.alloc_vreg();
        self.emit(OpKind::Cmp {
            src1: v,
            src2: SrcOperand::Imm(0),
            width: OpWidth::W64,
        });
        self.emit(OpKind::SetCC {
            dst: lt0,
            cond: Condition::Slt,
            width: OpWidth::W64,
        });
        let r = self.ctx.alloc_vreg();
        self.emit(OpKind::Select {
            dst: r,
            cond: lt0,
            src_true: neg,
            src_false: v,
            width: OpWidth::W64,
        });
        r
    }

    // Convergent rounding fCRND: if (a & 3)==3 { a+1 } else { a }, on a W64.
    pub(super) fn crnd_w64(&mut self, v: VReg) -> VReg {
        let low = self.ctx.alloc_vreg();
        self.emit(OpKind::And {
            dst: low,
            src1: v,
            src2: SrcOperand::Imm(3),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        let is3 = self.ctx.alloc_vreg();
        self.emit(OpKind::Cmp {
            src1: low,
            src2: SrcOperand::Imm(3),
            width: OpWidth::W64,
        });
        self.emit(OpKind::SetCC {
            dst: is3,
            cond: Condition::Eq,
            width: OpWidth::W64,
        });
        let plus1 = self.ctx.alloc_vreg();
        self.emit(OpKind::Add {
            dst: plus1,
            src1: v,
            src2: SrcOperand::Imm(1),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        let r = self.ctx.alloc_vreg();
        self.emit(OpKind::Select {
            dst: r,
            cond: is3,
            src_true: plus1,
            src_false: v,
            width: OpWidth::W64,
        });
        r
    }

    pub(super) fn word_zext(&mut self, field: u8) -> VReg {
        let dst = self.ctx.alloc_vreg();
        self.emit(OpKind::ZeroExtend {
            dst,
            src: self.lifter.hex_reg(self.field(field)),
            from_width: OpWidth::W32,
            to_width: OpWidth::W64,
        });
        dst
    }

    /// The subtraction and negative-average forms use Rtt - Rss.
    fn lane_binary(&mut self, x: VReg, y: VReg, operation: LaneOp) -> VReg {
        let base = match operation {
            LaneOp::Add => return self.add_w64(x, y),
            LaneOp::Sub => return self.sub_w64(y, x),
            LaneOp::Max => return self.minmax_w64(y, x, true),
            LaneOp::Min => return self.minmax_w64(y, x, false),
            LaneOp::AbsDiff => {
                let difference = self.sub_w64(y, x);
                return self.abs_w64(difference);
            }
            LaneOp::Average | LaneOp::RoundAverage | LaneOp::ConvergentAverage => {
                self.add_w64(x, y)
            }
            LaneOp::NegativeAverage
            | LaneOp::RoundNegativeAverage
            | LaneOp::ConvergentNegativeAverage => self.sub_w64(y, x),
        };
        let rounded = match operation {
            LaneOp::RoundAverage | LaneOp::RoundNegativeAverage => {
                let dst = self.ctx.alloc_vreg();
                self.emit(OpKind::Add {
                    dst,
                    src1: base,
                    src2: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                dst
            }
            LaneOp::ConvergentAverage | LaneOp::ConvergentNegativeAverage => self.crnd_w64(base),
            _ => base,
        };
        let dst = self.ctx.alloc_vreg();
        self.emit(OpKind::Sar {
            dst,
            src: rounded,
            amount: SrcOperand::Imm(1),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        dst
    }

    /// Expand lanes at lift time. A present saturation mode specifies the
    /// signedness of the output independently of the source lanes.
    pub(super) fn packed_binary(
        &mut self,
        a: VReg,
        b: VReg,
        lanes: u8,
        bits: u8,
        signed: bool,
        operation: LaneOp,
        saturation: Option<bool>,
    ) -> VReg {
        let acc = self.w64_zero();
        for index in 0..lanes {
            let x = self.swar_get(a, bits, index, signed);
            let y = self.swar_get(b, bits, index, signed);
            let raw = self.lane_binary(x, y, operation);
            let value = match saturation {
                Some(output_signed) => self.satn_w64(raw, bits, output_signed),
                None => raw,
            };
            let next = self.swar_set(acc, value, bits, index);
            self.emit(OpKind::Mov {
                dst: acc,
                src: SrcOperand::Reg(next),
                width: OpWidth::W64,
            });
        }
        acc
    }
}
