//! V68 HVX IEEE and QFloat conversion. Each 32-bit slice is independent. The two
//! results of widening occupy the same slice of separate V registers.
use super::qfloat::{QF16, QF32};
use super::{FpStatus, HALF, SINGLE};
use crate::isa::hexagon::opcode::{DecodedOp, Opcode};

/// Register shape is part of the operation. Paired outputs are in encoded
/// order (low, partner), including the V69 reversed forms. Narrowing reads
/// two independent sources. Conversion uses nearest-even without scalar USR
/// side effects and saturates integer results to the destination range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HvxConvertOp<R> {
    BytesToHalf { dst: [R; 2], src: R, signed: bool },
    IntegersToHalf { dst: R, src: R, signed: bool },
    SingleToHalf { dst: R, src: [R; 2] },
    HalfToBytes { dst: R, src: [R; 2], signed: bool },
    HalfToIntegers { dst: R, src: R, signed: bool },
    HalfToSingle { dst: [R; 2], src: R },
    Qf16ToHalf { dst: R, src: R },
    Qf32ToSingle { dst: R, src: R },
    Qf32ToHalf { dst: R, src: [R; 2] },
}

impl<R: Copy> HvxConvertOp<R> {
    pub(crate) fn decode(d: &DecodedOp, reg: impl Fn(u8) -> R) -> Option<Self> {
        use Opcode::*;
        let field = |key| d.field(key).map(|f| f.value as u8);
        let pair = |key| {
            let lo = field(key)?;
            Some([reg(lo), reg(lo ^ 1)])
        };
        let src = || field(b'u').map(&reg);
        let dst = || field(b'd').map(&reg);
        let inputs = || Some([src()?, reg(field(b'v')?)]);
        Some(match d.opcode {
            V6_vconv_hf_qf16 => Self::Qf16ToHalf {
                dst: dst()?,
                src: src()?,
            },
            V6_vconv_sf_qf32 => Self::Qf32ToSingle {
                dst: dst()?,
                src: src()?,
            },
            V6_vconv_hf_qf32 => Self::Qf32ToHalf {
                dst: dst()?,
                src: pair(b'u')?,
            },
            V6_vcvt_hf_b | V6_vcvt_hf_ub => Self::BytesToHalf {
                dst: pair(b'd')?,
                src: src()?,
                signed: d.opcode == V6_vcvt_hf_b,
            },
            V6_vcvt_hf_h | V6_vcvt_hf_uh => Self::IntegersToHalf {
                dst: dst()?,
                src: src()?,
                signed: d.opcode == V6_vcvt_hf_h,
            },
            V6_vcvt_hf_sf => Self::SingleToHalf {
                dst: dst()?,
                src: inputs()?,
            },
            V6_vcvt_b_hf | V6_vcvt_ub_hf => Self::HalfToBytes {
                dst: dst()?,
                src: inputs()?,
                signed: d.opcode == V6_vcvt_b_hf,
            },
            V6_vcvt_h_hf | V6_vcvt_uh_hf => Self::HalfToIntegers {
                dst: dst()?,
                src: src()?,
                signed: d.opcode == V6_vcvt_h_hf,
            },
            V6_vcvt_sf_hf => Self::HalfToSingle {
                dst: pair(b'd')?,
                src: src()?,
            },
            _ => return None,
        })
    }

    pub(crate) fn inputs(self) -> (R, Option<R>) {
        match self {
            Self::Qf32ToHalf { src, .. }
            | Self::HalfToBytes { src, .. }
            | Self::SingleToHalf { src, .. } => (src[0], Some(src[1])),
            Self::Qf16ToHalf { src, .. }
            | Self::Qf32ToSingle { src, .. }
            | Self::BytesToHalf { src, .. }
            | Self::IntegersToHalf { src, .. }
            | Self::HalfToIntegers { src, .. }
            | Self::HalfToSingle { src, .. } => (src, None),
        }
    }

    pub(crate) fn outputs(self) -> (R, Option<R>) {
        match self {
            Self::BytesToHalf { dst, .. } | Self::HalfToSingle { dst, .. } => {
                (dst[0], Some(dst[1]))
            }
            Self::Qf16ToHalf { dst, .. }
            | Self::Qf32ToSingle { dst, .. }
            | Self::Qf32ToHalf { dst, .. }
            | Self::IntegersToHalf { dst, .. }
            | Self::SingleToHalf { dst, .. }
            | Self::HalfToBytes { dst, .. }
            | Self::HalfToIntegers { dst, .. } => (dst, None),
        }
    }

    pub(crate) fn word(self, a: u32, b: u32) -> [u32; 2] {
        let half = |n: u32| (a >> (16 * n)) & 0xffff;
        match self {
            Self::Qf16ToHalf { .. } => [
                QF16.to_ieee(half(0), HALF) | (QF16.to_ieee(half(1), HALF) << 16),
                0,
            ],
            Self::Qf32ToSingle { .. } => [QF32.to_ieee(a, SINGLE), 0],
            Self::Qf32ToHalf { .. } => [QF32.to_ieee(a, HALF) | (QF32.to_ieee(b, HALF) << 16), 0],
            Self::BytesToHalf { signed, .. } => std::array::from_fn(|i| {
                let x = half(i as u32);
                from_integer(x & 0xff, 8, signed) | (from_integer(x >> 8, 8, signed) << 16)
            }),
            Self::IntegersToHalf { signed, .. } => [
                from_integer(half(0), 16, signed) | (from_integer(half(1), 16, signed) << 16),
                0,
            ],
            Self::HalfToIntegers { signed, .. } => [
                to_integer(half(0), 16, signed) | (to_integer(half(1), 16, signed) << 16),
                0,
            ],
            Self::HalfToBytes { signed, .. } => {
                let bytes = |x: u32| {
                    to_integer(x & 0xffff, 8, signed) | (to_integer(x >> 16, 8, signed) << 8)
                };
                [bytes(a) | (bytes(b) << 16), 0]
            }
            Self::HalfToSingle { .. } => [half(0), half(1)].map(|x| {
                if HALF.magnitude(x.into()) > HALF.inf {
                    0x7fff_ffff
                } else {
                    HALF.convert(x.into(), SINGLE, &mut FpStatus::new(0)) as u32
                }
            }),
            Self::SingleToHalf { .. } => {
                let narrow = |x: u32| {
                    if SINGLE.magnitude(x.into()) > SINGLE.inf {
                        0x7fff
                    } else {
                        SINGLE.convert(x.into(), HALF, &mut FpStatus::new(0)) as u32
                    }
                };
                [narrow(a) | (narrow(b) << 16), 0]
            }
        }
    }
}

fn from_integer(x: u32, bits: u32, signed: bool) -> u32 {
    let n = if signed {
        i128::from(((x << (32 - bits)) as i32) >> (32 - bits))
    } else {
        i128::from(x)
    };
    HALF.from_integer(n, &mut FpStatus::new(0)) as u32
}

fn to_integer(x: u32, bits: u32, signed: bool) -> u32 {
    if HALF.magnitude(x.into()) > HALF.inf {
        // Both signs of NaN convert to the maximum positive integer.
        return (1 << (bits - u32::from(signed))) - 1;
    }
    HALF.to_integer(x.into(), bits, signed, false, &mut FpStatus::new(0)) as u32
}
