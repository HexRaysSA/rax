//! IEEE vector arithmetic observes both inputs and the full accumulator
//! before publishing either member of a widening destination.
use crate::smir::interpret::SmirInterpreter;
use crate::smir::ir::context::SmirContext;
use crate::smir::ir::ops::HvxArithmeticOp;
use crate::smir::ir::types::VReg;

impl SmirInterpreter {
    pub(super) fn hvx_arithmetic(ctx: &mut SmirContext, op: HvxArithmeticOp<VReg>) {
        let [a, b] = op.inputs().map(|reg| Self::read_vec(ctx, reg));
        let (dst, partner) = op.outputs();
        let (c, d) = if op.accumulates() {
            (
                Self::read_vec(ctx, dst),
                partner.map_or([0; 16], |v| Self::read_vec(ctx, v)),
            )
        } else {
            ([0; 16], [0; 16])
        };
        let (mut low, mut high) = ([0; 16], [0; 16]);
        for i in 0..32 {
            let at = |v| Self::get_lane(v, i, 32) as u32;
            let [lo, hi] = op.word(at(&a), at(&b), [at(&c), at(&d)]);
            Self::set_lane(&mut low, i, 32, lo.into());
            Self::set_lane(&mut high, i, 32, hi.into());
        }
        Self::write_vec(ctx, dst, low);
        if let Some(dst) = partner {
            Self::write_vec(ctx, dst, high);
        }
    }
}
