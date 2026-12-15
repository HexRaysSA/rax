//! HVX comparisons and extrema as integer vector operations. No host FP mode,
//! scalar exception state or temporary architectural Q register is involved.
use super::super::packet_vectors::vector_copy;
use super::OpcodeEmitter;
use crate::isa::hexagon::opcode::hvx_float::{Action, Combine, FloatLane};
use crate::smir::ir::ops::{HvxArithmeticOp, HvxConvertOp, OpKind};
use crate::smir::ir::types::{
    OpWidth, ShiftOp, SrcOperand, VLaneOp, VReg, VecCmpCond, VecElementType,
};

impl OpcodeEmitter<'_> {
    pub(super) fn hvx_float(&mut self) -> bool {
        if let Some(op) = HvxArithmeticOp::decode(self.dop, |reg| self.lifter.hex_v(reg)) {
            self.emit(OpKind::HvxArithmetic(op));
            return true;
        }
        if let Some(op) = HvxConvertOp::decode(self.dop, |reg| self.lifter.hex_v(reg)) {
            self.emit(OpKind::HvxConvert(op));
            return true;
        }
        let Some(op) = FloatLane::from_opcode(self.dop.opcode) else {
            return false;
        };
        let (elem, lanes) = if op.bits == 16 {
            (VecElementType::I16, 64)
        } else {
            (VecElementType::I32, 32)
        };
        let a = self.lifter.hex_v(self.field(b'u'));
        let dst = self.lifter.hex_v(self.field(b'd'));
        if op.action == Action::Copy {
            self.emit(vector_copy(dst, a));
            return true;
        }

        let splat = |this: &mut Self, value: u32| {
            let scalar = this.ctx.alloc_vreg();
            let dst = this.ctx.alloc_vreg();
            this.emit(OpKind::Mov {
                dst: scalar,
                src: SrcOperand::Imm(i64::from(value)),
                width: OpWidth::W32,
            });
            this.emit(OpKind::VBroadcast {
                dst,
                scalar,
                elem,
                lanes,
            });
            dst
        };
        let binary = |dst, op, src1, src2| OpKind::VLane {
            dst,
            src1,
            src2,
            elem,
            lanes,
            op,
            signed: false,
            set_ovf: false,
        };
        if op.action == Action::Negate {
            let sign = splat(self, op.sign());
            self.emit(binary(dst, VLaneOp::Xor, a, sign));
            return true;
        }
        let magnitude = splat(self, op.sign() - 1);
        if op.action == Action::Absolute {
            self.emit(binary(dst, VLaneOp::And, a, magnitude));
            return true;
        }

        // Treat each resulting integer as signed. Flip all bits below the
        // sign on negative encodings, preserving -0 < +0 for min and max.
        let key = |this: &mut Self, src: VReg| {
            let sign = this.ctx.alloc_vreg();
            let flip = this.ctx.alloc_vreg();
            let result = this.ctx.alloc_vreg();
            this.emit(OpKind::VShift {
                dst: sign,
                src,
                amount: SrcOperand::Imm(i64::from(op.bits - 1)),
                shift: ShiftOp::Asr,
                elem,
                lanes,
            });
            this.emit(binary(flip, VLaneOp::And, sign, magnitude));
            this.emit(binary(result, VLaneOp::Xor, src, flip));
            result
        };
        let b = self.lifter.hex_v(self.field(b'v'));
        let ka = key(self, a);
        let kb = key(self, b);
        let ma = self.ctx.alloc_vreg();
        let mb = self.ctx.alloc_vreg();
        let max_mag = self.ctx.alloc_vreg();
        self.emit(binary(ma, VLaneOp::And, a, magnitude));
        self.emit(binary(mb, VLaneOp::And, b, magnitude));
        self.emit(binary(max_mag, VLaneOp::Max, ma, mb));
        let compare = |dst, cond, src1, src2, accumulate| OpKind::VCmpToQ {
            dst,
            src1,
            src2,
            cond,
            elem,
            lanes,
            accumulate,
        };
        let infinity = splat(self, op.infinity);
        let unordered = self.ctx.alloc_vreg();
        self.emit(compare(unordered, VecCmpCond::Gt, max_mag, infinity, None));
        if let Action::Greater(combine) = op.action {
            // Equalize unordered keys and inputs that both compare as zero.
            // Apply the predicate accumulator once, after masking those lanes.
            let threshold = splat(self, op.first_nonzero_for_compare());
            self.emit(compare(
                unordered,
                VecCmpCond::Gt,
                threshold,
                max_mag,
                Some(VLaneOp::Or),
            ));
            let ordered = self.ctx.alloc_vreg();
            self.emit(OpKind::VBlend {
                dst: ordered,
                mask_q: unordered,
                src_true: kb,
                src_false: ka,
            });
            let accumulate = match combine {
                Combine::Set => None,
                Combine::And => Some(VLaneOp::And),
                Combine::Or => Some(VLaneOp::Or),
                Combine::Xor => Some(VLaneOp::Xor),
            };
            let field = if accumulate.is_some() { b'x' } else { b'd' };
            let q = self.lifter.hex_q(self.field(field));
            self.emit(compare(q, VecCmpCond::Gt, ordered, kb, accumulate));
        } else {
            let greater = self.ctx.alloc_vreg();
            let selected = self.ctx.alloc_vreg();
            self.emit(compare(greater, VecCmpCond::Gt, ka, kb, None));
            let (src_true, src_false) = if op.action == Action::Minimum {
                (b, a)
            } else {
                (a, b)
            };
            self.emit(OpKind::VBlend {
                dst: selected,
                mask_q: greater,
                src_true,
                src_false,
            });
            self.emit(OpKind::VBlend {
                dst,
                mask_q: unordered,
                src_true: magnitude,
                src_false: selected,
            });
        }
        true
    }
}
