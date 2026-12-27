//! Opcodes of the instructions that [`super::execute`] knows.

use rax_model_x86_64::simd::ordinary::Arithmetic;

use super::Encoding;

/// Mandatory prefixes, encoded as in VEX.pp.
const NONE: u8 = 0;
const P66: u8 = 1;
const F3: u8 = 2;
const F2: u8 = 3;

/// Integer operand of a conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Integers {
    pub(super) signed: bool,
    /// Bytes of an integer: 2, 4 or 8.
    pub(super) bytes: usize,
    /// Whether the integer is in a general register, or in memory.
    pub(super) general: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Arithmetic(Arithmetic),
    /// Add or subtract adjacent elements.
    Horizontal {
        subtract: bool,
    },
    /// Subtract the even elements and add the odd ones.
    AddSubtract,
    /// `first * second + addend` for operands in the order of Intel's digits.
    MultiplyAdd {
        order: Order,
        negate_product: bool,
        /// Signs of the addend in the even and in the odd elements.
        negate_addend: [bool; 2],
    },
    /// Compare into elements or into an opmask.
    Compare,
    /// Compare into the status flags.
    CompareFlags,
    Round,
    DotProduct,
    /// Product of two complex numbers in binary16. An element is a pair of a
    /// real and an imaginary part.
    ComplexProduct {
        /// Whether the second factor is replaced with its conjugate.
        conjugate: bool,
        /// Whether the destination is added.
        accumulate: bool,
    },
    /// Conversion to another floating-point format.
    Convert {
        to: Precision,
    },
    FromIntegers(Integers),
    ToIntegers {
        integers: Integers,
        truncate: bool,
    },
}

/// Operands of a fused multiply-add: multiplicand, multiplier and addend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Order {
    Order132,
    Order213,
    Order231,
}

/// Format of floating-point elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Precision {
    Half,
    Single,
    Double,
}

impl Precision {
    fn of(double: bool) -> Self {
        if double { Self::Double } else { Self::Single }
    }

    pub(super) fn bytes(self) -> usize {
        match self {
            Self::Half => 2,
            Self::Single => 4,
            Self::Double => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Operation {
    pub(super) kind: Kind,
    /// Format of the floating-point elements. For a conversion between two
    /// formats this is the source.
    pub(super) precision: Precision,
    /// Whether the instruction operates on the first element only.
    pub(super) scalar: bool,
}

impl Operation {
    /// Bytes of an element of the last source operand.
    pub(super) fn source_bytes(self) -> usize {
        match self.kind {
            Kind::FromIntegers(integers) => integers.bytes,
            Kind::ComplexProduct { .. } => 2 * self.precision.bytes(),
            _ => self.precision.bytes(),
        }
    }

    /// Bytes of an element of the result.
    pub(super) fn destination_bytes(self) -> usize {
        match self.kind {
            Kind::ToIntegers { integers, .. } => integers.bytes,
            Kind::Convert { to } => to.bytes(),
            Kind::ComplexProduct { .. } => 2 * self.precision.bytes(),
            _ => self.precision.bytes(),
        }
    }

    /// Whether the result can depend on MXCSR.RC. ROUNDPS and its relatives
    /// evaluate their immediate operand first.
    pub(super) fn rounds_by_mxcsr(self) -> bool {
        match self.kind {
            Kind::Convert { to } => to.bytes() < self.precision.bytes(),
            Kind::Compare
            | Kind::CompareFlags
            | Kind::Round
            | Kind::Arithmetic(Arithmetic::Minimum | Arithmetic::Maximum)
            | Kind::ToIntegers { truncate: true, .. } => false,
            _ => true,
        }
    }

    pub(super) fn has_immediate(self) -> bool {
        matches!(self.kind, Kind::Compare | Kind::Round | Kind::DotProduct)
    }

    /// Whether ModRM.rm names a general register.
    pub(super) fn has_general_source(self) -> bool {
        matches!(
            self.kind,
            Kind::FromIntegers(Integers { general: true, .. })
        )
    }
}

/// The operation of an opcode. `wide` is the W bit of the prefix.
pub(super) fn decode(
    encoding: Encoding,
    map: u8,
    prefix: u8,
    opcode: u8,
    wide: bool,
) -> Option<Operation> {
    match map {
        1 => decode_0f(encoding, prefix, opcode, wide),
        // VCVTPH2PS.
        2 if encoding != Encoding::Legacy && prefix == P66 && opcode == 0x13 && !wide => {
            Some(Operation {
                kind: Kind::Convert {
                    to: Precision::Single,
                },
                precision: Precision::Half,
                scalar: false,
            })
        }
        2 if encoding != Encoding::Legacy && prefix == P66 => Some(Operation {
            kind: multiply_add(opcode)?,
            precision: Precision::of(wide),
            scalar: is_scalar_multiply_add(opcode),
        }),
        3 if prefix == P66 => {
            let (kind, scalar) = match opcode {
                0x08 | 0x09 => (Kind::Round, false),
                0x0A | 0x0B => (Kind::Round, true),
                0x40 | 0x41 if encoding != Encoding::Evex => (Kind::DotProduct, false),
                _ => return None,
            };
            Some(Operation {
                kind,
                precision: Precision::of(opcode & 1 != 0),
                scalar,
            })
        }
        3 | 5 | 6 if encoding == Encoding::Evex => {
            decode_half_conversion(map, prefix, opcode, wide)
                .or_else(|| decode_half(map, prefix, opcode).filter(|_| !wide))
        }
        _ => None,
    }
}

/// Conversions of AVX512-FP16.
fn decode_half_conversion(map: u8, prefix: u8, opcode: u8, wide: bool) -> Option<Operation> {
    use Precision::{Double, Half, Single};

    let elements = |signed, bytes| Integers {
        signed,
        bytes,
        general: false,
    };
    let general = |signed| Integers {
        signed,
        bytes: if wide { 8 } else { 4 },
        general: true,
    };
    let to_integers = |integers, truncate| {
        let kind = Kind::ToIntegers { integers, truncate };
        (kind, Half, integers.general)
    };
    let from_integers = |integers: Integers| {
        let kind = Kind::FromIntegers(integers);
        (kind, Half, integers.general)
    };
    let convert = |from, to, scalar| (Kind::Convert { to }, from, scalar);

    let (kind, precision, scalar) = match (map, prefix, opcode, wide) {
        (5, NONE, 0x1D, false) => convert(Single, Half, true),
        (5, P66, 0x1D, false) => convert(Single, Half, false),
        (6, NONE, 0x13, false) => convert(Half, Single, true),
        (6, P66, 0x13, false) => convert(Half, Single, false),
        (5, NONE, 0x5A, false) => convert(Half, Double, false),
        (5, P66, 0x5A, true) => convert(Double, Half, false),
        (5, F3, 0x5A, false) => convert(Half, Double, true),
        (5, F2, 0x5A, true) => convert(Double, Half, true),

        (5, F3, 0x2A | 0x7B, _) => from_integers(general(opcode == 0x2A)),
        (5, F3, 0x2C | 0x2D, _) => to_integers(general(true), opcode == 0x2C),
        (5, F3, 0x78 | 0x79, _) => to_integers(general(false), opcode == 0x78),

        (5, NONE, 0x5B, false) => from_integers(elements(true, 4)),
        (5, NONE, 0x5B, true) => from_integers(elements(true, 8)),
        (5, F2, 0x7A, false) => from_integers(elements(false, 4)),
        (5, F2, 0x7A, true) => from_integers(elements(false, 8)),
        (5, F3 | F2, 0x7D, false) => from_integers(elements(prefix == F3, 2)),

        (5, P66 | F3, 0x5B, false) => to_integers(elements(true, 4), prefix == F3),
        (5, NONE, 0x78 | 0x79, false) => to_integers(elements(false, 4), opcode == 0x78),
        (5, P66, 0x78 | 0x79, false) => to_integers(elements(false, 8), opcode == 0x78),
        (5, P66, 0x7A | 0x7B, false) => to_integers(elements(true, 8), opcode == 0x7A),
        (5, NONE | P66, 0x7C | 0x7D, false) => {
            to_integers(elements(prefix == P66, 2), opcode == 0x7C)
        }
        _ => return None,
    };
    Some(Operation {
        kind,
        precision,
        scalar,
    })
}

/// Instructions of AVX512-FP16 that operate on numbers of one format. All of
/// them have W0.
fn decode_half(map: u8, prefix: u8, opcode: u8) -> Option<Operation> {
    let (kind, scalar) = match (map, prefix, opcode) {
        (6, F3 | F2, 0x56 | 0x57 | 0xD6 | 0xD7) => (
            Kind::ComplexProduct {
                conjugate: prefix == F2,
                accumulate: opcode < 0xD6,
            },
            opcode & 1 != 0,
        ),
        (3, NONE, 0x08) => (Kind::Round, false),
        (3, NONE, 0x0A) => (Kind::Round, true),
        (3, NONE | F3, 0xC2) => (Kind::Compare, prefix == F3),
        (5, NONE, 0x2E | 0x2F) => (Kind::CompareFlags, true),
        (5, NONE | F3, _) => (Kind::Arithmetic(arithmetic(opcode)?), prefix == F3),
        (6, P66, _) => (multiply_add(opcode)?, is_scalar_multiply_add(opcode)),
        _ => return None,
    };
    Some(Operation {
        kind,
        precision: Precision::Half,
        scalar,
    })
}

/// Arithmetic with one opcode for all formats.
fn arithmetic(opcode: u8) -> Option<Arithmetic> {
    match opcode {
        0x51 => Some(Arithmetic::SquareRoot),
        0x58 => Some(Arithmetic::Add),
        0x59 => Some(Arithmetic::Multiply),
        0x5C => Some(Arithmetic::Subtract),
        0x5D => Some(Arithmetic::Minimum),
        0x5E => Some(Arithmetic::Divide),
        0x5F => Some(Arithmetic::Maximum),
        _ => None,
    }
}

fn decode_0f(encoding: Encoding, prefix: u8, opcode: u8, wide: bool) -> Option<Operation> {
    // Only EVEX has packed conversions of 64-bit integers.
    let wide_elements = wide && encoding == Encoding::Evex;
    let scalar = matches!(prefix, F3 | F2);
    // The format of an instruction with a form for every prefix.
    let double = matches!(prefix, P66 | F2);
    let precision = Precision::of(double);
    let by_prefix = |kind| {
        Some(Operation {
            kind,
            precision,
            scalar,
        })
    };
    let packed = |kind, double| {
        Some(Operation {
            kind,
            precision: Precision::of(double),
            scalar: false,
        })
    };
    let bytes = |wide| if wide { 8 } else { 4 };
    let general = |signed| Integers {
        signed,
        bytes: bytes(wide),
        general: true,
    };
    let elements = |signed, wide| Integers {
        signed,
        bytes: bytes(wide),
        general: false,
    };
    let to_elements =
        |integers, truncate, double| packed(Kind::ToIntegers { integers, truncate }, double);

    match opcode {
        0x51 | 0x58 | 0x59 | 0x5C..=0x5F => by_prefix(Kind::Arithmetic(arithmetic(opcode)?)),
        0xC2 => by_prefix(Kind::Compare),
        0x2E | 0x2F if !scalar => Some(Operation {
            kind: Kind::CompareFlags,
            precision,
            scalar: true,
        }),
        0x5A => by_prefix(Kind::Convert {
            to: Precision::of(!double),
        }),
        0x5B => match prefix {
            NONE => packed(Kind::FromIntegers(elements(true, wide_elements)), false),
            P66 => to_elements(elements(true, false), false, false),
            F3 => to_elements(elements(true, false), true, false),
            _ => None,
        },
        0xE6 => match prefix {
            P66 => to_elements(elements(true, false), true, true),
            F3 => packed(Kind::FromIntegers(elements(true, wide_elements)), true),
            F2 => to_elements(elements(true, false), false, true),
            _ => None,
        },
        0x2A if scalar => by_prefix(Kind::FromIntegers(general(true))),
        0x2C | 0x2D if scalar => by_prefix(Kind::ToIntegers {
            integers: general(true),
            truncate: opcode == 0x2C,
        }),
        0x7C | 0x7D | 0xD0 if encoding != Encoding::Evex => {
            let kind = match opcode {
                0xD0 => Kind::AddSubtract,
                _ => Kind::Horizontal {
                    subtract: opcode == 0x7D,
                },
            };
            match prefix {
                P66 => packed(kind, true),
                F2 => packed(kind, false),
                _ => None,
            }
        }
        0x78..=0x7B if encoding == Encoding::Evex => match (opcode, prefix) {
            (0x78 | 0x79, NONE) => to_elements(elements(false, false), opcode == 0x78, wide),
            (0x78 | 0x79, P66) => to_elements(elements(false, true), opcode == 0x78, wide),
            (0x78 | 0x79, _) => by_prefix(Kind::ToIntegers {
                integers: general(false),
                truncate: opcode == 0x78,
            }),
            (_, P66) => to_elements(elements(true, true), opcode == 0x7A, wide),
            (0x7A, F3 | F2) => packed(Kind::FromIntegers(elements(false, wide)), prefix == F3),
            (0x7B, F3 | F2) => by_prefix(Kind::FromIntegers(general(false))),
            _ => None,
        },
        _ => None,
    }
}

/// Whether an opcode that [`multiply_add`] knows is scalar.
fn is_scalar_multiply_add(opcode: u8) -> bool {
    opcode & 0xF >= 9 && opcode & 1 != 0
}

fn multiply_add(opcode: u8) -> Option<Kind> {
    let order = match opcode >> 4 {
        0x9 => Order::Order132,
        0xA => Order::Order213,
        0xB => Order::Order231,
        _ => return None,
    };
    let (negate_product, negate_addend) = match opcode & 0xF {
        // The addend alternates in VFMADDSUB and VFMSUBADD.
        0x6 => (false, [true, false]),
        0x7 => (false, [false, true]),
        0x8 | 0x9 => (false, [false; 2]),
        0xA | 0xB => (false, [true; 2]),
        0xC | 0xD => (true, [false; 2]),
        0xE | 0xF => (true, [true; 2]),
        _ => return None,
    };
    Some(Kind::MultiplyAdd {
        order,
        negate_product,
        negate_addend,
    })
}
