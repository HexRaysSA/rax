//! V68+ HVX binary16 and binary32 arithmetic, conversion and comparison.
//! These instructions leave scalar USR flags and FP enables untouched.

use super::{SemCtx, fld};
use crate::isa::hexagon::fp::{HvxArithmeticOp, HvxConvertOp};
use crate::isa::hexagon::opcode::hvx_float::{Action, Combine, FloatLane};
use crate::isa::hexagon::opcode::{DecodedOp, Opcode};

fn lane_value(op: FloatLane, a: u32, b: u32) -> u32 {
    let sign = op.sign();
    let magnitude = sign - 1;
    match op.action {
        Action::Copy => return a,
        Action::Absolute => return a & magnitude,
        Action::Negate => return a ^ sign,
        _ => {}
    }
    let max_magnitude = (a & magnitude).max(b & magnitude);
    let unordered = max_magnitude > op.infinity;
    // Negative encodings decrease in numeric order as the magnitude grows.
    // Order -0 just below +0 for extrema, but compare the two zeros equal.
    let greater = match (a & sign != 0, b & sign != 0) {
        (true, true) => a < b,
        (false, false) => a > b,
        (_, negative_b) => negative_b,
    };
    if matches!(op.action, Action::Greater(_)) {
        return u32::from(!unordered && max_magnitude >= op.first_nonzero_for_compare() && greater);
    }
    if unordered {
        // HVX canonical NaNs are positive with every payload bit set.
        magnitude
    } else if greater == (op.action == Action::Maximum) {
        a
    } else {
        b
    }
}

pub(super) fn exec(opcode: Opcode, d: &DecodedOp, ctx: &mut SemCtx) -> bool {
    if let Some(op) = HvxArithmeticOp::decode(d, |reg| reg) {
        let [a, b] = op.inputs().map(|src| ctx.vread(src));
        let (dst, partner) = op.outputs();
        let (c, d) = if op.accumulates() {
            (ctx.vread(dst), partner.map_or([0; 32], |p| ctx.vread(p)))
        } else {
            ([0; 32], [0; 32])
        };
        let (mut lo, mut hi) = ([0; 32], [0; 32]);
        for i in 0..32 {
            [lo[i], hi[i]] = op.word(a[i], b[i], [c[i], d[i]]);
        }
        if partner.is_some() {
            ctx.set_v_pair(dst, lo, hi);
        } else {
            ctx.set_v(dst, lo);
        }
        return true;
    }
    if let Some(convert) = HvxConvertOp::decode(d, |reg| reg) {
        let (src, second) = convert.inputs();
        let a = ctx.vread(src);
        let b = second.map_or([0; 32], |v| ctx.vread(v));
        let (mut lo, mut hi) = ([0; 32], [0; 32]);
        for i in 0..32 {
            [lo[i], hi[i]] = convert.word(a[i], b[i]);
        }
        let (dst, partner) = convert.outputs();
        if partner.is_some() {
            ctx.set_v_pair(dst, lo, hi);
        } else {
            ctx.set_v(dst, lo);
        }
        return true;
    }
    let Some(op) = FloatLane::from_opcode(opcode) else {
        return false;
    };
    let a = ctx.vread(fld(d, b'u'));
    let b = match op.action {
        Action::Greater(_) | Action::Minimum | Action::Maximum => ctx.vread(fld(d, b'v')),
        _ => [0; 32],
    };
    let mut result = [0; 32];
    let mut predicate = [0; 4];
    let mask = u32::MAX >> (32 - op.bits);
    for word in 0..32 {
        for lane in 0..32 / op.bits {
            let shift = op.bits * lane;
            let value = lane_value(op, (a[word] >> shift) & mask, (b[word] >> shift) & mask);
            if matches!(op.action, Action::Greater(_)) {
                let bytes = op.bits / 8;
                let start = (word as u32 % 8) * 4 + lane * bytes;
                predicate[word / 8] |= (value * ((1 << bytes) - 1)) << start;
            } else {
                result[word] |= value << shift;
            }
        }
    }
    if let Action::Greater(combine) = op.action {
        let q = fld(d, if combine == Combine::Set { b'd' } else { b'x' });
        if combine != Combine::Set {
            for (dst, old) in predicate.iter_mut().zip(ctx.qread(q)) {
                match combine {
                    Combine::And => *dst &= old,
                    Combine::Or => *dst |= old,
                    Combine::Xor => *dst ^= old,
                    Combine::Set => {}
                }
            }
        }
        ctx.set_q(q, predicate);
    } else {
        ctx.set_v(fld(d, b'd'), result);
    }
    true
}
