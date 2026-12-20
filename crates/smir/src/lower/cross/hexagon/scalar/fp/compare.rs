//! V69 pp. 486–487, 501–502. Comparisons fold signed zeros, extrema
//! preserve their tie order, and classification never signals.
use super::*;

fn classify(e: &Expr, x: Float, mask: Value) -> Outcome {
    let normal = e.cmp(Uge, x.abs, 1u64 << x.format.fraction);
    let finite = e.select(e.cmp(Eq, x.abs, 0), 0, e.select(normal, 1, 2));
    let special = e.select(x.nan(e), 4, 3);
    let index = e.select(e.cmp(Uge, x.abs, x.format.inf), special, finite);
    let member = e.bin(And, mask, e.bin(Shl, 1, index));
    Outcome {
        bits: e.select(member, 0xff, 0),
        flags: 0.into(),
    }
}

// Negative encodings decrease with magnitude. Complementing them and
// flipping the sign bit on positives makes the unsigned order monotone,
// with -0 immediately before +0. All keys use only the format width.
fn key(e: &Expr, x: Float) -> Value {
    e.bin(
        Xor,
        x.raw,
        e.select(x.negative, x.format.nan(), x.format.sign),
    )
}

pub(super) fn lower(e: &Expr, f: Format, op: HexFpOp, a: Value, b: Value) -> Option<Outcome> {
    let x = Float::new(e, f, a);
    if matches!(op, SfClass | DfClass) {
        return Some(classify(e, x, b));
    }
    let y = Float::new(e, f, b);
    let nan_x = x.nan(e);
    let nan_y = y.nan(e);
    let invalid = e.bin(Or, x.signaling(e), y.signaling(e));
    let flags = flag(e, invalid, USR_FPINVF);
    let kx = key(e, x);
    let ky = key(e, y);
    let bits = match op {
        SfMin | DfMin | SfMax | DfMax => {
            let test = if matches!(op, SfMin | DfMin) {
                Ult
            } else {
                Ugt
            };
            let ordered = e.select(e.cmp(test, kx, ky), x.raw, y.raw);
            e.select(
                nan_x,
                e.select(nan_y, f.nan(), y.raw),
                e.select(nan_y, x.raw, ordered),
            )
        }
        SfCmpUo | DfCmpUo => e.select(e.bin(Or, nan_x, nan_y), 0xff, 0),
        _ => {
            let both_zero = e.cmp(Eq, e.bin(Or, x.abs, y.abs), 0);
            let equal = e.bin(Or, both_zero, e.cmp(Eq, x.raw, y.raw));
            let compare = match op {
                SfCmpEq | DfCmpEq => equal,
                SfCmpGe | DfCmpGe => e.bin(Or, both_zero, e.cmp(Uge, kx, ky)),
                SfCmpGt | DfCmpGt => e.select(both_zero, 0, e.cmp(Ugt, kx, ky)),
                _ => return None,
            };
            let ordered = e.cmp(Eq, e.bin(Or, nan_x, nan_y), 0);
            e.select(e.bin(And, ordered, compare), 0xff, 0)
        }
    };
    Some(Outcome { bits, flags })
}
