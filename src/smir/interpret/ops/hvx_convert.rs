//! Capture both operands before a widening destination can alias a source.
use crate::smir::interpret::SmirInterpreter;
use crate::smir::ir::context::SmirContext;
use crate::smir::ir::ops::HvxConvertOp;
use crate::smir::ir::types::VReg;

impl SmirInterpreter {
    pub(super) fn hvx_convert(ctx: &mut SmirContext, op: HvxConvertOp<VReg>) {
        let (first, second) = op.inputs();
        let a = Self::read_vec(ctx, first);
        let b = second.map_or([0; 16], |v| Self::read_vec(ctx, v));
        let (mut low, mut high) = ([0; 16], [0; 16]);
        for i in 0..32 {
            let [lo, hi] = op.word(
                Self::get_lane(&a, i, 32) as u32,
                Self::get_lane(&b, i, 32) as u32,
            );
            Self::set_lane(&mut low, i, 32, lo.into());
            Self::set_lane(&mut high, i, 32, hi.into());
        }
        let (dst, partner) = op.outputs();
        Self::write_vec(ctx, dst, low);
        if let Some(dst) = partner {
            Self::write_vec(ctx, dst, high);
        }
    }
}
