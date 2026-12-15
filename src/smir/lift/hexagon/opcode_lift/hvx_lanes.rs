//! HVX single-vector and paired lane emitters.

use super::super::packet_vectors::vector_copy;
use super::OpcodeEmitter;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{VLaneOp, VecElementType};

impl OpcodeEmitter<'_> {
    // Emit a single-vector HVX elementwise op `Vd = op(Vu, Vv)` over the
    // full 1024-bit vector (`lanes` elements of `elem` bits, `signed`).
    // Field layout mirrors the VV-form sem (dest `d`, sources `u`/`v`).
    pub(super) fn vlane(&mut self, op: VLaneOp, elem: VecElementType, lanes: u8, signed: bool) {
        self.emit(OpKind::VLane {
            dst: self.lifter.hex_v(self.field(b'd')),
            src1: self.lifter.hex_v(self.field(b'u')),
            src2: self.lifter.hex_v(self.field(b'v')),
            elem,
            lanes,
            op,
            signed,
            set_ovf: false,
        });
    }

    // Emit a single-vector HVX per-lane UNARY op `Vd = op(Vu)` over the
    // full 1024-bit vector. `op` is the VLaneUnary u8 discriminant.
    pub(super) fn vunary(&mut self, op: u8, elem: VecElementType, lanes: u8, signed: bool) {
        self.emit(OpKind::VLaneUnary {
            dst: self.lifter.hex_v(self.field(b'd')),
            src: self.lifter.hex_v(self.field(b'u')),
            elem,
            lanes,
            op,
            signed,
        });
    }

    // A combine can swap two registers. The low result must not overwrite
    // the still-unread source for the high result.
    pub(super) fn combine(&mut self) {
        let d = self.field(b'd');
        let u = self.lifter.hex_v(self.field(b'u'));
        let v = self.lifter.hex_v(self.field(b'v'));
        let low = self.lifter.hex_v(d);
        let target = if u == low { self.ctx.alloc_vreg() } else { low };
        self.emit(vector_copy(target, v));
        self.emit(vector_copy(self.lifter.hex_v(d ^ 1), u));
        if target != low {
            self.emit(vector_copy(low, target));
        }
    }

    /// V69 pairs can overlap in opposite orders. Keep the low result
    /// temporary exactly when a high source still needs that register.
    pub(super) fn vlane_dv(&mut self, op: VLaneOp, elem: VecElementType, lanes: u8, signed: bool) {
        let (dd, uu, vv) = (self.field(b'd'), self.field(b'u'), self.field(b'v'));
        let low = self.lifter.hex_v(dd);
        let target = if dd == (uu ^ 1) || dd == (vv ^ 1) {
            self.ctx.alloc_vreg()
        } else {
            low
        };
        for (half, dst) in [(0, target), (1, self.lifter.hex_v(dd ^ 1))] {
            self.emit(OpKind::VLane {
                dst,
                src1: self.lifter.hex_v(uu ^ half),
                src2: self.lifter.hex_v(vv ^ half),
                elem,
                lanes,
                op,
                signed,
                // Saturating double-vector add/sub do not set USR:OVF.
                set_ovf: false,
            });
        }
        if target != low {
            self.emit(vector_copy(low, target));
        }
    }
}
