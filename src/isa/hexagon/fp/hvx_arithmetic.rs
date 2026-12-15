//! V68 HVX IEEE and QFloat arithmetic. All inputs to one 32-bit slice are captured
//! together. Binary16 products have at most 22 significant bits, and fit
//! exactly in binary32 even at the binary16 subnormal and overflow limits.
use super::qfloat::{self, HvxQFloat, HvxQInputs, QF16, QF32};
use super::round::Finite;
use super::{FpStatus, HALF, SINGLE};
use crate::isa::hexagon::opcode::{DecodedOp, Opcode};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HvxBinary {
    Add,
    Subtract,
    Multiply,
}

/// HVX register shapes. Accumulating forms read every old destination
/// before publishing any result. Widening puts even lanes in the encoded
/// register and odd lanes in its XOR partner, including reversed V69 pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HvxArithmeticOp<R> {
    QFloat {
        dst: R,
        src: [R; 2],
        op: HvxQFloat,
    },
    QFloatWiden {
        dst: [R; 2],
        src: [R; 2],
        inputs: HvxQInputs,
    },
    Half {
        dst: R,
        src: [R; 2],
        kind: HvxBinary,
    },
    Single {
        dst: R,
        src: [R; 2],
        kind: HvxBinary,
    },
    Widen {
        dst: [R; 2],
        src: [R; 2],
        kind: HvxBinary,
    },
    HalfAcc {
        dst: R,
        src: [R; 2],
    },
    WidenAcc {
        dst: [R; 2],
        src: [R; 2],
    },
    Dot {
        dst: R,
        src: [R; 2],
        accumulate: bool,
    },
}

impl<R: Copy> HvxArithmeticOp<R> {
    pub(crate) fn decode(d: &DecodedOp, reg: impl Fn(u8) -> R) -> Option<Self> {
        use HvxBinary::*;
        use Opcode::*;
        let kind = match d.opcode {
            V6_vadd_hf_hf | V6_vadd_sf_sf | V6_vadd_sf_hf => Add,
            V6_vsub_hf_hf | V6_vsub_sf_sf | V6_vsub_sf_hf => Subtract,
            V6_vmpy_hf_hf | V6_vmpy_sf_sf | V6_vmpy_sf_hf | V6_vmpy_hf_hf_acc
            | V6_vmpy_sf_hf_acc | V6_vdmpy_sf_hf | V6_vdmpy_sf_hf_acc => Multiply,
            _ => return qfloat::decode(d, reg),
        };
        let field = |key| d.field(key).map(|f| f.value as u8);
        let src = [reg(field(b'u')?), reg(field(b'v')?)];
        let index = field(b'd').or_else(|| field(b'x'))?;
        let dst = reg(index);
        let pair = || [dst, reg(index ^ 1)];
        Some(match d.opcode {
            V6_vadd_hf_hf | V6_vsub_hf_hf | V6_vmpy_hf_hf => Self::Half { dst, src, kind },
            V6_vadd_sf_sf | V6_vsub_sf_sf | V6_vmpy_sf_sf => Self::Single { dst, src, kind },
            V6_vadd_sf_hf | V6_vsub_sf_hf | V6_vmpy_sf_hf => Self::Widen {
                dst: pair(),
                src,
                kind,
            },
            V6_vmpy_hf_hf_acc => Self::HalfAcc { dst, src },
            V6_vmpy_sf_hf_acc => Self::WidenAcc { dst: pair(), src },
            V6_vdmpy_sf_hf | V6_vdmpy_sf_hf_acc => Self::Dot {
                dst,
                src,
                accumulate: d.opcode == V6_vdmpy_sf_hf_acc,
            },
            _ => return None,
        })
    }

    pub fn inputs(self) -> [R; 2] {
        match self {
            Self::QFloat { src, .. }
            | Self::QFloatWiden { src, .. }
            | Self::Half { src, .. }
            | Self::Single { src, .. }
            | Self::Widen { src, .. }
            | Self::HalfAcc { src, .. }
            | Self::WidenAcc { src, .. }
            | Self::Dot { src, .. } => src,
        }
    }

    pub fn outputs(self) -> (R, Option<R>) {
        match self {
            Self::QFloatWiden { dst, .. }
            | Self::Widen { dst, .. }
            | Self::WidenAcc { dst, .. } => (dst[0], Some(dst[1])),
            Self::QFloat { dst, .. }
            | Self::Half { dst, .. }
            | Self::Single { dst, .. }
            | Self::HalfAcc { dst, .. }
            | Self::Dot { dst, .. } => (dst, None),
        }
    }

    pub fn accumulates(self) -> bool {
        matches!(
            self,
            Self::WidenAcc { .. }
                | Self::HalfAcc { .. }
                | Self::Dot {
                    accumulate: true,
                    ..
                }
        )
    }

    pub(crate) fn word(self, a: u32, b: u32, acc: [u32; 2]) -> [u32; 2] {
        let halves = |x: u32| [x & 0xffff, x >> 16];
        let [x, y] = [a, b].map(halves);
        let wide = |i: usize| (widen(x[i]), widen(y[i]));
        match self {
            Self::QFloat { op, .. } => [op.word(a, b), 0],
            Self::QFloatWiden { inputs, .. } => std::array::from_fn(|i| {
                qfloat::binary(HvxBinary::Multiply, inputs, QF16, QF32, x[i], y[i])
            }),
            Self::Single { kind, .. } => [single(a, b, kind), 0],
            Self::Widen { kind, .. } => std::array::from_fn(|i| {
                let (u, v) = wide(i);
                single(u, v, kind)
            }),
            Self::WidenAcc { .. } => std::array::from_fn(|i| {
                let (u, v) = wide(i);
                canonical(FpStatus::new(0).fused(u, v, acc[i], false, false))
            }),
            Self::Dot { accumulate, .. } => {
                let [p, q] = std::array::from_fn(|i| {
                    let (u, v) = wide(i);
                    single(u, v, HvxBinary::Multiply)
                });
                [
                    if accumulate {
                        sum3(p, q, acc[0])
                    } else {
                        single(p, q, HvxBinary::Add)
                    },
                    0,
                ]
            }
            Self::Half { .. } | Self::HalfAcc { .. } => {
                let lane = |i: usize| {
                    if let Self::Half { kind, .. } = self {
                        let (u, v) = wide(i);
                        narrow(single(u, v, kind))
                    } else {
                        half_acc(x[i], y[i], halves(acc[0])[i])
                    }
                };
                [lane(0) | (lane(1) << 16), 0]
            }
        }
    }
}

fn widen(raw: u32) -> u32 {
    HALF.convert(raw.into(), SINGLE, &mut FpStatus::new(0)) as u32
}

fn narrow(raw: u32) -> u32 {
    if SINGLE.magnitude(raw.into()) > SINGLE.inf {
        return 0x7fff;
    }
    SINGLE.convert(raw.into(), HALF, &mut FpStatus::new(0)) as u32
}

fn canonical(raw: u32) -> u32 {
    if SINGLE.magnitude(raw.into()) > SINGLE.inf {
        0x7fff_ffff
    } else {
        raw
    }
}

fn single(a: u32, b: u32, kind: HvxBinary) -> u32 {
    let mut status = FpStatus::new(0);
    canonical(match kind {
        HvxBinary::Multiply => status.multiply(a, b),
        HvxBinary::Add | HvxBinary::Subtract => {
            SINGLE.add(a.into(), b.into(), kind == HvxBinary::Subtract, &mut status) as u32
        }
    })
}

fn half_acc(a: u32, b: u32, c: u32) -> u32 {
    let mut status = FpStatus::new(0);
    if [a, b, c]
        .into_iter()
        .any(|x| HALF.magnitude(x.into()) >= HALF.inf)
    {
        return narrow(status.fused(widen(a), widen(b), widen(c), false, false));
    }
    // A binary32 rounding before narrowing here would erase small addends
    // on either side of a binary16 midpoint. Round the exact product + c.
    let [x, y, z] = [a, b, c].map(|v| HALF.finite(v.into()));
    let product = Finite {
        negative: x.negative ^ y.negative,
        significand: x.significand * y.significand,
        exponent: x.exponent + y.exponent,
    };
    let (sum, sticky) = product.add(z);
    if sum.significand == 0 && !sticky {
        return HALF.zero_sum(product.negative, z.negative, &status) as u32;
    }
    HALF.round(sum, sticky, &mut status) as u32
}

fn sum3(p: u32, q: u32, acc: u32) -> u32 {
    let mut words = [p, q, acc];
    words.sort_unstable_by_key(|x| std::cmp::Reverse(x & 0x7fff_ffff));
    let [first, _, last] = words;
    if SINGLE.magnitude(first.into()) >= SINGLE.inf || SINGLE.magnitude(last.into()) == 0 {
        // At most two nonzero finite terms, or IEEE special values. The
        // sum of the two half products cannot overflow binary32.
        return single(single(p, q, HvxBinary::Add), acc, HvxBinary::Add);
    }
    let [x, y, z] = words.map(|w| SINGLE.finite(w.into()));
    if x.exponent - y.exponent >= 27 {
        // Even at a power of two, both smaller terms together fall strictly
        // below half the gap to the nearest representable neighbour.
        return first;
    }
    let (mut leading, _) = x.add(y);
    if leading.significand == 0 {
        return last;
    }
    // At most 24 + 26 + 1 = 51 significant bits. Remove exact padding
    // before realigning with the third term, which can be as small as 2^-149.
    let padding = leading.significand.trailing_zeros();
    leading.significand >>= padding;
    leading.exponent += padding as i32;
    let (sum, sticky) = leading.add(z);
    if sum.significand == 0 && !sticky {
        return 0;
    }
    SINGLE.round(sum, sticky, &mut FpStatus::new(0)) as u32
}
