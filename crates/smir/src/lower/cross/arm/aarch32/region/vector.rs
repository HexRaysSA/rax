//! Advanced SIMD data processing of an AArch32 region.
//!
//! The operations carry the names of the AArch64 instructions that have the
//! same effect on each element, and the value of each name is the operation
//! field of that instruction's encoding. The [Arm A64 instruction set][isa]
//! describes them.
//!
//! [isa]: https://developer.arm.com/documentation/ddi0602/latest/

/// One instruction.
///
/// A register operand is the number of a D register. A quadword operand is
/// the pair that starts there, whose number is even. `size` is the logarithm
/// of the element size in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vector {
    /// Bitwise operations on `n` and `m`, some of which also read `d`.
    Logic {
        op: Logic,
        quad: bool,
        d: u8,
        n: u8,
        m: u8,
    },
    /// Integer operations on equal elements. With `lane`, one element of the
    /// D register `m` is the second operand of every element of `n`.
    Integer {
        op: Integer,
        size: u8,
        quad: bool,
        d: u8,
        n: u8,
        m: u8,
        lane: Option<u8>,
    },
    /// Floating-point operations on elements of `size` 1 or 2.
    Float {
        op: Float,
        size: u8,
        quad: bool,
        d: u8,
        n: u8,
        m: u8,
        lane: Option<u8>,
    },
    /// Adds the rounded products of `n` and `m` to `d`, or subtracts them
    /// (floating-point VMLA and VMLS).
    MultiplyAccumulate {
        subtract: bool,
        size: u8,
        quad: bool,
        d: u8,
        n: u8,
        m: u8,
        lane: Option<u8>,
    },
    /// Refinement steps for reciprocals: 2 - `n` * `m` or, for the square
    /// root, (3 - `n` * `m`) / 2, with a rounded product. The product of a
    /// zero and an infinity counts as zero (VRECPS and VRSQRTS).
    Step {
        square_root: bool,
        size: u8,
        quad: bool,
        d: u8,
        n: u8,
        m: u8,
    },
    /// Adds the products of half-precision elements to single-precision
    /// ones, or subtracts them (VFMAL and VFMSL). `n` and `m` are the words
    /// that hold the operands: one for a doubleword and two for a quadword.
    MultiplyAccumulateLong {
        subtract: bool,
        quad: bool,
        d: u8,
        n: u8,
        m: u8,
        lane: Option<u8>,
    },
    /// Integer operations on one operand.
    Unary {
        op: Unary,
        size: u8,
        quad: bool,
        d: u8,
        m: u8,
    },
    /// Floating-point operations and conversions with one operand. `size` is
    /// that of the wider element.
    FloatUnary {
        op: FloatUnary,
        size: u8,
        quad: bool,
        d: u8,
        m: u8,
    },
    /// Operations whose operands and results differ in width. `size` is that
    /// of the narrow elements.
    Long {
        op: Long,
        size: u8,
        d: u8,
        n: u8,
        m: u8,
        lane: Option<u8>,
    },
    /// Shifts by a constant and fixed-point conversions. `immediate` is the
    /// element size in bits plus the distance to the left, or twice the
    /// element size minus the distance to the right. A narrowing shift reads
    /// a quadword and a lengthening one writes it.
    Shift {
        op: Shift,
        immediate: u8,
        quad: bool,
        d: u8,
        m: u8,
    },
    /// Consecutive bytes of `n` followed by `m`, from `byte` on (VEXT).
    Extract {
        byte: u8,
        quad: bool,
        d: u8,
        n: u8,
        m: u8,
    },
    /// Selects bytes of one to four registers from `n` on (VTBL), and leaves
    /// a byte whose index is out of range unchanged if `keeps` (VTBX).
    Table {
        registers: u8,
        keeps: bool,
        d: u8,
        n: u8,
        m: u8,
    },
    /// Copies one element of the D register `m` to every element (VDUP).
    Duplicate {
        size: u8,
        lane: u8,
        quad: bool,
        d: u8,
        m: u8,
    },
    /// Combines each doubleword of `d` with a constant.
    Constant {
        op: Constant,
        value: u64,
        quad: bool,
        d: u8,
    },
    /// Rearranges the elements of `d` and `m`.
    Permute {
        op: Permute,
        size: u8,
        quad: bool,
        d: u8,
        m: u8,
    },
    /// AES, SHA-1 and SHA-256 operations and the 64-bit polynomial multiply.
    Crypto { op: Crypto, d: u8, n: u8, m: u8 },
    /// Adds the doubled products of `n` and `m` to elements of `d` that are
    /// the upper halves of the sums, or subtracts them. The result is the
    /// rounded and saturated upper half (VQRDMLAH and VQRDMLSH).
    RoundingAccumulate {
        subtract: bool,
        size: u8,
        quad: bool,
        d: u8,
        n: u8,
        m: u8,
        lane: Option<u8>,
    },
    /// Operations on complex numbers, whose real part is the even element.
    /// With `lane`, one complex number of the D register `m` is the second
    /// operand of every number of `n`.
    Complex {
        op: Complex,
        size: u8,
        quad: bool,
        d: u8,
        n: u8,
        m: u8,
        lane: Option<u8>,
    },
    /// Adds sums of products of narrow elements to the words of `d`. With
    /// `lane`, one word of the D register `m`, or one halfword for the
    /// operations with a single product, takes the place of every other.
    Product {
        op: Product,
        quad: bool,
        d: u8,
        n: u8,
        m: u8,
        lane: Option<u8>,
    },
}

impl Vector {
    /// Whether the floating-point control bits affect the result.
    pub fn is_floating(&self) -> bool {
        match self {
            Vector::Float { .. }
            | Vector::MultiplyAccumulate { .. }
            | Vector::Step { .. }
            | Vector::MultiplyAccumulateLong { .. }
            | Vector::Complex { .. } => true,
            Vector::Product { op, .. } => op.is_fused(),
            Vector::FloatUnary { op, .. } => !matches!(
                op,
                FloatUnary::Fabs | FloatUnary::Fneg | FloatUnary::Urecpe | FloatUnary::Ursqrte
            ),
            Vector::Shift { op, .. } => op.is_conversion(),
            _ => false,
        }
    }
}

/// Bitwise operations: U and size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Logic {
    And = 0b000,
    Bic = 0b001,
    Orr = 0b010,
    Orn = 0b011,
    Eor = 0b100,
    /// Selects by `d`: `n` where it is set, `m` where it is clear.
    Bsl = 0b101,
    /// Inserts `n` where `m` is set.
    Bit = 0b110,
    /// Inserts `n` where `m` is clear.
    Bif = 0b111,
}

/// Integer operations: U and opcode of the vector three-same class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Integer {
    Shadd = 0b0_00000,
    Uhadd = 0b1_00000,
    Sqadd = 0b0_00001,
    Uqadd = 0b1_00001,
    Srhadd = 0b0_00010,
    Urhadd = 0b1_00010,
    Shsub = 0b0_00100,
    Uhsub = 0b1_00100,
    Sqsub = 0b0_00101,
    Uqsub = 0b1_00101,
    Cmgt = 0b0_00110,
    Cmhi = 0b1_00110,
    Cmge = 0b0_00111,
    Cmhs = 0b1_00111,
    /// Shifts `n` by the signed low byte of each element of `m`.
    Sshl = 0b0_01000,
    Ushl = 0b1_01000,
    Sqshl = 0b0_01001,
    Uqshl = 0b1_01001,
    Srshl = 0b0_01010,
    Urshl = 0b1_01010,
    Sqrshl = 0b0_01011,
    Uqrshl = 0b1_01011,
    Smax = 0b0_01100,
    Umax = 0b1_01100,
    Smin = 0b0_01101,
    Umin = 0b1_01101,
    Sabd = 0b0_01110,
    Uabd = 0b1_01110,
    Saba = 0b0_01111,
    Uaba = 0b1_01111,
    Add = 0b0_10000,
    Sub = 0b1_10000,
    Cmtst = 0b0_10001,
    Cmeq = 0b1_10001,
    Mla = 0b0_10010,
    Mls = 0b1_10010,
    Mul = 0b0_10011,
    Pmul = 0b1_10011,
    Smaxp = 0b0_10100,
    Umaxp = 0b1_10100,
    Sminp = 0b0_10101,
    Uminp = 0b1_10101,
    Sqdmulh = 0b0_10110,
    Sqrdmulh = 0b1_10110,
    Addp = 0b0_10111,
}

impl Integer {
    /// Whether the operation also reads its destination.
    pub fn accumulates(self) -> bool {
        matches!(
            self,
            Integer::Saba | Integer::Uaba | Integer::Mla | Integer::Mls
        )
    }
}

/// Floating-point operations: U, bit 23 and opcode of the vector three-same
/// class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Float {
    Fadd = 0b00_11010,
    Fsub = 0b01_11010,
    Faddp = 0b10_11010,
    Fabd = 0b11_11010,
    Fmul = 0b10_11011,
    Fmla = 0b00_11001,
    Fmls = 0b01_11001,
    Fcmeq = 0b00_11100,
    Fcmge = 0b10_11100,
    Fcmgt = 0b11_11100,
    Facge = 0b10_11101,
    Facgt = 0b11_11101,
    Fmax = 0b00_11110,
    Fmin = 0b01_11110,
    Fmaxp = 0b10_11110,
    Fminp = 0b11_11110,
    Fmaxnm = 0b00_11000,
    Fminnm = 0b01_11000,
}

impl Float {
    /// Whether the operation also reads its destination.
    pub fn accumulates(self) -> bool {
        matches!(self, Float::Fmla | Float::Fmls)
    }
}

/// Integer operations with one operand: U and opcode of the vector
/// two-register miscellaneous class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Unary {
    Rev64 = 0b0_00000,
    Rev32 = 0b1_00000,
    Rev16 = 0b0_00001,
    Saddlp = 0b0_00010,
    Uaddlp = 0b1_00010,
    Sadalp = 0b0_00110,
    Uadalp = 0b1_00110,
    Cls = 0b0_00100,
    Clz = 0b1_00100,
    Cnt = 0b0_00101,
    Not = 0b1_00101,
    Sqabs = 0b0_00111,
    Sqneg = 0b1_00111,
    CmgtZero = 0b0_01000,
    CmgeZero = 0b1_01000,
    CmeqZero = 0b0_01001,
    CmleZero = 0b1_01001,
    CmltZero = 0b0_01010,
    Abs = 0b0_01011,
    Neg = 0b1_01011,
    /// Narrows a quadword. `size` is that of the result.
    Xtn = 0b0_10010,
    Sqxtun = 0b1_10010,
    Sqxtn = 0b0_10100,
    Uqxtn = 0b1_10100,
    /// Lengthens and shifts left by the element size.
    Shll = 0b1_10011,
}

impl Unary {
    /// Whether the operand is a quadword and the result a doubleword.
    pub fn narrows(self) -> bool {
        matches!(
            self,
            Unary::Xtn | Unary::Sqxtun | Unary::Sqxtn | Unary::Uqxtn
        )
    }

    /// Whether the operation also reads its destination.
    pub fn accumulates(self) -> bool {
        matches!(self, Unary::Sadalp | Unary::Uadalp)
    }
}

/// Floating-point operations with one operand: U, bit 23 and opcode of the
/// vector two-register miscellaneous class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FloatUnary {
    FcmgtZero = 0b01_01100,
    FcmgeZero = 0b11_01100,
    FcmeqZero = 0b01_01101,
    FcmleZero = 0b11_01101,
    FcmltZero = 0b01_01110,
    Fabs = 0b01_01111,
    Fneg = 0b11_01111,
    /// Half precision to single, from the doubleword `m`.
    Fcvtl = 0b00_10111,
    /// Single precision to half, to the doubleword `d`.
    Fcvtn = 0b00_10110,
    /// Single precision to BF16, to the doubleword `d`.
    Bfcvtn = 0b01_10110,
    Frintn = 0b00_11000,
    Frinta = 0b10_11000,
    Frintp = 0b01_11000,
    Frintm = 0b00_11001,
    Frintx = 0b10_11001,
    Frintz = 0b01_11001,
    Fcvtns = 0b00_11010,
    Fcvtnu = 0b10_11010,
    Fcvtps = 0b01_11010,
    Fcvtpu = 0b11_11010,
    Fcvtms = 0b00_11011,
    Fcvtmu = 0b10_11011,
    Fcvtas = 0b00_11100,
    Fcvtau = 0b10_11100,
    Fcvtzs = 0b01_11011,
    Fcvtzu = 0b11_11011,
    Scvtf = 0b00_11101,
    Ucvtf = 0b10_11101,
    /// Reciprocal estimates of fixed-point fractions.
    Urecpe = 0b01_11100,
    Ursqrte = 0b11_11100,
    Frecpe = 0b01_11101,
    Frsqrte = 0b11_11101,
}

/// Operations that change the element width: U and opcode of the vector
/// three-different class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Long {
    Saddl = 0b0_0000,
    Uaddl = 0b1_0000,
    /// `n` is a quadword.
    Saddw = 0b0_0001,
    Uaddw = 0b1_0001,
    Ssubl = 0b0_0010,
    Usubl = 0b1_0010,
    Ssubw = 0b0_0011,
    Usubw = 0b1_0011,
    /// `n` and `m` are quadwords and `d` a doubleword.
    Addhn = 0b0_0100,
    Raddhn = 0b1_0100,
    Subhn = 0b0_0110,
    Rsubhn = 0b1_0110,
    Sabal = 0b0_0101,
    Uabal = 0b1_0101,
    Sabdl = 0b0_0111,
    Uabdl = 0b1_0111,
    Smlal = 0b0_1000,
    Umlal = 0b1_1000,
    Smlsl = 0b0_1010,
    Umlsl = 0b1_1010,
    Sqdmlal = 0b0_1001,
    Sqdmlsl = 0b0_1011,
    Smull = 0b0_1100,
    Umull = 0b1_1100,
    Sqdmull = 0b0_1101,
    Pmull = 0b0_1110,
}

impl Long {
    /// Whether the operands are quadwords and the result a doubleword.
    pub fn narrows(self) -> bool {
        matches!(
            self,
            Long::Addhn | Long::Raddhn | Long::Subhn | Long::Rsubhn
        )
    }

    /// Whether the first operand has wide elements.
    pub fn is_wide(self) -> bool {
        matches!(self, Long::Saddw | Long::Uaddw | Long::Ssubw | Long::Usubw)
    }

    /// Whether the operation also reads its destination.
    pub fn accumulates(self) -> bool {
        matches!(
            self,
            Long::Sabal
                | Long::Uabal
                | Long::Smlal
                | Long::Umlal
                | Long::Smlsl
                | Long::Umlsl
                | Long::Sqdmlal
                | Long::Sqdmlsl
        )
    }
}

/// Shifts by a constant: U and opcode of the vector shift by immediate class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Shift {
    Sshr = 0b0_00000,
    Ushr = 0b1_00000,
    Ssra = 0b0_00010,
    Usra = 0b1_00010,
    Srshr = 0b0_00100,
    Urshr = 0b1_00100,
    Srsra = 0b0_00110,
    Ursra = 0b1_00110,
    Sri = 0b1_01000,
    Shl = 0b0_01010,
    Sli = 0b1_01010,
    Sqshlu = 0b1_01100,
    Sqshl = 0b0_01110,
    Uqshl = 0b1_01110,
    Shrn = 0b0_10000,
    Rshrn = 0b0_10001,
    Sqshrun = 0b1_10000,
    Sqrshrun = 0b1_10001,
    Sqshrn = 0b0_10010,
    Uqshrn = 0b1_10010,
    Sqrshrn = 0b0_10011,
    Uqrshrn = 0b1_10011,
    Sshll = 0b0_10100,
    Ushll = 0b1_10100,
    Scvtf = 0b0_11100,
    Ucvtf = 0b1_11100,
    Fcvtzs = 0b0_11111,
    Fcvtzu = 0b1_11111,
}

impl Shift {
    /// Whether the operand is a quadword and the result a doubleword.
    pub fn narrows(self) -> bool {
        matches!(
            self,
            Shift::Shrn
                | Shift::Rshrn
                | Shift::Sqshrun
                | Shift::Sqrshrun
                | Shift::Sqshrn
                | Shift::Uqshrn
                | Shift::Sqrshrn
                | Shift::Uqrshrn
        )
    }

    /// Whether the operand is a doubleword and the result a quadword.
    pub fn lengthens(self) -> bool {
        matches!(self, Shift::Sshll | Shift::Ushll)
    }

    /// Whether the operation also reads its destination.
    pub fn accumulates(self) -> bool {
        matches!(
            self,
            Shift::Ssra | Shift::Usra | Shift::Srsra | Shift::Ursra | Shift::Sri | Shift::Sli
        )
    }

    /// Whether the operation converts between fixed point and floating
    /// point.
    pub fn is_conversion(self) -> bool {
        matches!(
            self,
            Shift::Scvtf | Shift::Ucvtf | Shift::Fcvtzs | Shift::Fcvtzu
        )
    }
}

/// How a constant combines with the destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Constant {
    Move,
    Or,
    /// Keeps the bits that are set in the constant. The immediate form of
    /// VBIC names the inverse.
    And,
}

/// Rearrangements that write both registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Permute {
    /// Exchanges the registers.
    Swap,
    /// Transposes 2x2 matrices of elements.
    Transpose,
    /// Separates the even and the odd elements.
    Unzip,
    /// Interleaves the elements.
    Zip,
}

/// Cryptographic operations. All operands are quadwords except those of
/// [`Crypto::Pmull64`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Crypto {
    Aese,
    Aesd,
    Aesmc,
    Aesimc,
    Sha1c,
    Sha1p,
    Sha1m,
    Sha1h,
    Sha1su0,
    Sha1su1,
    Sha256h,
    Sha256h2,
    Sha256su0,
    Sha256su1,
    /// The product of two doublewords.
    Pmull64,
}

/// Operations on complex numbers: U and opcode of the vector three-same
/// extra class.
///
/// Fcmla adds the products of the real parts of `n` and the numbers of `m`.
/// The products with the imaginary parts use `m` times the imaginary unit.
/// The angle multiplies `m` by another power of that unit first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Complex {
    /// The real parts of `n`.
    Fcmla0 = 0b1_1000,
    /// The imaginary parts of `n`.
    Fcmla90 = 0b1_1001,
    /// The real parts of `n`, negated.
    Fcmla180 = 0b1_1010,
    /// The imaginary parts of `n`, negated.
    Fcmla270 = 0b1_1011,
    /// Adds `m` times the imaginary unit to `n`.
    Fcadd90 = 0b1_1100,
    /// Subtracts it.
    Fcadd270 = 0b1_1110,
}

impl Complex {
    /// Whether the operation also reads its destination.
    pub fn accumulates(self) -> bool {
        !matches!(self, Complex::Fcadd90 | Complex::Fcadd270)
    }

    /// The angle by which the operation turns `m`, in quarters of a circle.
    pub fn quarters(self) -> u8 {
        match self {
            Complex::Fcmla0 => 0,
            Complex::Fcmla90 | Complex::Fcadd90 => 1,
            Complex::Fcmla180 => 2,
            Complex::Fcmla270 | Complex::Fcadd270 => 3,
        }
    }
}

/// Accumulated products of narrow elements: U, size and opcode of the vector
/// three-same extra class, and above them Q where it selects the operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum Product {
    /// Four products of signed bytes for each word.
    Sdot = 0b0_10_0010,
    Udot = 0b1_10_0010,
    /// The bytes of `n` are unsigned and those of `m` signed.
    Usdot = 0b0_10_0011,
    /// `Usdot` with its operands exchanged.
    Sudot = 0b1_0_0_10_0011,
    /// The products of a matrix of two rows with eight signed bytes and the
    /// transpose of another one. Each doubleword holds a row.
    Smmla = 0b0_10_0100,
    Ummla = 0b1_10_0100,
    /// The bytes of `n` are unsigned and those of `m` signed.
    Usmmla = 0b0_10_0101,
    /// Two products of BF16 numbers for each word. The products and sums
    /// round to odd, without exceptions.
    Bfdot = 0b1_01_1111,
    /// The products of a matrix of two rows with four BF16 numbers and the
    /// transpose of another one.
    Bfmmla = 0b1_01_1101,
    /// One fused product of the even BF16 numbers for each word.
    Bfmlalb = 0b1_11_1111,
    /// One fused product of the odd BF16 numbers for each word.
    Bfmlalt = 0b1_1_11_1111,
}

impl Product {
    /// Whether each word gets one product, which follows the rules of
    /// single-precision arithmetic.
    pub fn is_fused(self) -> bool {
        matches!(self, Product::Bfmlalb | Product::Bfmlalt)
    }
}
