//! HVX single-vector and paired lane emitters.

use super::super::HexagonLifter;
use super::OpcodeEmitter;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{VLaneOp, VecElementType};

impl OpcodeEmitter<'_> {
    // Emit a single-vector HVX elementwise op `Vd = op(Vu, Vv)` over the
    // full 1024-bit vector (`lanes` elements of `elem` bits, `signed`).
    // Field layout mirrors the VV-form sem (dest `d`, sources `u`/`v`).
    pub(super) fn vlane(
        &mut self,
        op: VLaneOp,
        elem: VecElementType,
        lanes: u8,
        signed: bool,
        set_ovf: bool,
    ) {
        self.emit(OpKind::VLane {
            dst: self.lifter.hex_v(self.field(b'd')),
            src1: self.lifter.hex_v(self.field(b'u')),
            src2: self.lifter.hex_v(self.field(b'v')),
            elem: elem,
            lanes: lanes,
            op: op,
            signed: signed,
            set_ovf: set_ovf,
        });
    }

    // Emit a single-vector HVX per-lane UNARY op `Vd = op(Vu)` over the
    // full 1024-bit vector. `op` is the VLaneUnary u8 discriminant.
    pub(super) fn vunary(&mut self, op: u8, elem: VecElementType, lanes: u8, signed: bool) {
        self.emit(OpKind::VLaneUnary {
            dst: self.lifter.hex_v(self.field(b'd')),
            src: self.lifter.hex_v(self.field(b'u')),
            elem: elem,
            lanes: lanes,
            op: op,
            signed: signed,
        });
    }

    // Emit a dual-vector HVX elementwise op `Vdd = op(Vuu, Vvv)` as two
    // independent elementwise ops over the even and odd registers of each
    // pair, matching the sem's `dv_*` dispatch. Decode exposes raw full-width
    // fields, so normalize each pair base before emitting base and base+1.
    pub(super) fn vlane_dv(&mut self, op: VLaneOp, elem: VecElementType, lanes: u8, signed: bool) {
        let (dd, uu, vv) = (
            HexagonLifter::hex_v_pair_base(self.field(b'd')),
            HexagonLifter::hex_v_pair_base(self.field(b'u')),
            HexagonLifter::hex_v_pair_base(self.field(b'v')),
        );
        // The `_dv` saturating add/sub use a bare `clamp` in their sem and
        // set NO USR:OVF, so set_ovf stays false here.
        self.emit(OpKind::VLane {
            dst: self.lifter.hex_v(dd),
            src1: self.lifter.hex_v(uu),
            src2: self.lifter.hex_v(vv),
            elem: elem,
            lanes: lanes,
            op: op,
            signed: signed,
            set_ovf: false,
        });
        self.emit(OpKind::VLane {
            dst: self.lifter.hex_v(dd + 1),
            src1: self.lifter.hex_v(uu + 1),
            src2: self.lifter.hex_v(vv + 1),
            elem: elem,
            lanes: lanes,
            op: op,
            signed: signed,
            set_ovf: false,
        });
    }
}
