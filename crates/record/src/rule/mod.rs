//! Rules that compute a recorded value from values that are already known.
//!
//! A rule does not describe an instruction set. The encoder finds one that
//! reproduces the observed values, checks it against every execution, and
//! stores the executions that it misses. A reader therefore needs no decoder
//! and no emulator to restore registers and memory accesses.
//!
//! Operands index one array: the register cells before the instruction,
//! followed by the values that the same instruction has already produced.

mod eval;
mod flags;
mod scan;
mod wire;

pub use eval::evaluate;
pub use flags::{FlagLayout, condition};
pub use scan::{Executions, scan};
pub use wire::{RuleStreams, RuleWriter};

/// How a rule computes its value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Op {
    /// Every value is stored.
    #[default]
    Stored = 0,
    /// The bytes that the chunk last saw at the accessed address.
    Memory = 1,
    Const = 2,
    Add = 3,
    Sub = 4,
    /// `y - x`.
    SubReverse = 5,
    And = 6,
    Or = 7,
    Xor = 8,
    /// `x & !y`.
    AndNot = 9,
    Mul = 10,
    /// High half of the unsigned product. The factors have 32 bits when the
    /// result has, and 64 bits otherwise.
    MulHigh = 11,
    /// High half of the signed product of the same factors.
    MulHighSigned = 12,
    /// `z + x * y`.
    MulAdd = 13,
    /// `z - x * y`.
    MulSub = 14,
    ShiftLeft = 15,
    ShiftRight = 16,
    ShiftRightSigned = 17,
    RotateLeft = 18,
    /// Moves a field, clearing the other bits.
    Field = 19,
    /// Moves a field and copies its sign.
    FieldSigned = 20,
    /// Moves a field into the previous value of the target.
    FieldInsert = 21,
    /// Takes one width out of the pair `x:y`.
    Extract = 22,
    /// The condition selects `x` or `y`.
    Select = 23,
    /// The condition selects `x` or `y + 1`.
    SelectIncrement = 24,
    /// The condition as zero or one.
    Condition = 25,
    AddCarry = 26,
    SubBorrow = 27,
    SwapBytes = 28,
    TrailingZeros = 29,
    LeadingZeros = 30,
    /// Signed `x < y` as zero or one.
    Less = 31,
    /// Unsigned `x < y` as zero or one.
    Below = 32,
    /// Two 32-bit halves, each taken from one operand.
    Halves = 33,
    /// Lane-wise 32-bit addition.
    AddHalves = 34,
    AddDouble = 35,
    SubDouble = 36,
    MulDouble = 37,
    DivDouble = 38,
    /// Fused `±x * y ± z`.
    FusedDouble = 39,
    AddSingles = 40,
    SubSingles = 41,
    MulSingles = 42,
    /// Status flags of an operation, merged into the previous flags.
    FlagsAdd = 43,
    FlagsSub = 44,
    FlagsAnd = 45,
    /// Addition of one that keeps the carry.
    FlagsIncrement = 46,
    FlagsDecrement = 47,
    FlagsAddCarry = 48,
    FlagsSubBorrow = 49,
    FlagsShiftLeft = 50,
    FlagsShiftRight = 51,
    FlagsShiftRightSigned = 52,
    FlagsRotateLeft = 53,
    FlagsRotateRight = 54,
    FlagsMul = 55,
    /// A comparison under a condition, or given flags.
    FlagsConditional = 56,
    RotateRight = 57,
    /// `x / y`, where bit 0 of the constant adds `z` as the upper half of the
    /// dividend. A division by zero gives zero.
    Divide = 58,
    DivideSigned = 59,
    /// The remainder of the same divisions.
    Remainder = 60,
    RemainderSigned = 61,
}

/// Number of operations.
pub const OPS: u8 = 62;

/// What an operation reads, besides the operands that it always has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub x: bool,
    pub y: bool,
    pub z: bool,
    pub constant: bool,
    /// The operation treats its operands as floating-point numbers.
    pub float: bool,
}

impl Op {
    pub fn from_code(code: u8) -> Option<Self> {
        ALL_OPS.get(usize::from(code)).copied()
    }

    /// Operands that the encoding of a rule has to carry.
    pub fn shape(self) -> Shape {
        use Op::*;
        let none = Shape {
            x: false,
            y: false,
            z: false,
            constant: false,
            float: false,
        };
        let x = Shape { x: true, ..none };
        let xy = Shape { y: true, ..x };
        match self {
            Stored | Memory => none,
            Const | Condition => Shape {
                constant: true,
                ..none
            },
            Field | FieldSigned | FieldInsert => Shape {
                constant: true,
                ..x
            },
            SwapBytes | TrailingZeros | LeadingZeros | FlagsIncrement | FlagsDecrement => x,
            MulAdd | MulSub => Shape { z: true, ..xy },
            Divide | DivideSigned | Remainder | RemainderSigned => Shape {
                z: true,
                constant: true,
                ..xy
            },
            Extract | Select | SelectIncrement | Halves | FlagsConditional => Shape {
                constant: true,
                ..xy
            },
            AddDouble | SubDouble | MulDouble | DivDouble | AddSingles | SubSingles
            | MulSingles => Shape { float: true, ..xy },
            FusedDouble => Shape {
                z: true,
                constant: true,
                float: true,
                ..xy
            },
            _ => xy,
        }
    }
}

const ALL_OPS: [Op; OPS as usize] = {
    use Op::*;
    [
        Stored,
        Memory,
        Const,
        Add,
        Sub,
        SubReverse,
        And,
        Or,
        Xor,
        AndNot,
        Mul,
        MulHigh,
        MulHighSigned,
        MulAdd,
        MulSub,
        ShiftLeft,
        ShiftRight,
        ShiftRightSigned,
        RotateLeft,
        Field,
        FieldSigned,
        FieldInsert,
        Extract,
        Select,
        SelectIncrement,
        Condition,
        AddCarry,
        SubBorrow,
        SwapBytes,
        TrailingZeros,
        LeadingZeros,
        Less,
        Below,
        Halves,
        AddHalves,
        AddDouble,
        SubDouble,
        MulDouble,
        DivDouble,
        FusedDouble,
        AddSingles,
        SubSingles,
        MulSingles,
        FlagsAdd,
        FlagsSub,
        FlagsAnd,
        FlagsIncrement,
        FlagsDecrement,
        FlagsAddCarry,
        FlagsSubBorrow,
        FlagsShiftLeft,
        FlagsShiftRight,
        FlagsShiftRightSigned,
        FlagsRotateLeft,
        FlagsRotateRight,
        FlagsMul,
        FlagsConditional,
        RotateRight,
        Divide,
        DivideSigned,
        Remainder,
        RemainderSigned,
    ]
};

/// Width of a result and how it reaches a 64-bit cell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Width {
    #[default]
    W64 = 0,
    /// The upper half becomes zero.
    W32 = 1,
    /// The other bits keep their previous value.
    W16 = 2,
    W8 = 3,
    /// Bits 8 to 15.
    W8High = 4,
    /// A 32-bit result whose sign fills the upper half.
    W32Signed = 5,
}

impl Width {
    pub const ALL: [Self; 6] = [
        Self::W64,
        Self::W32,
        Self::W16,
        Self::W8,
        Self::W8High,
        Self::W32Signed,
    ];

    pub fn bits(self) -> u32 {
        [64, 32, 16, 8, 8, 32][self as usize]
    }
}

/// Which bits of an operand are used and how they are extended to 64 bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Extend {
    #[default]
    None = 0,
    Zero32 = 1,
    Sign32 = 2,
    Zero16 = 3,
    Sign16 = 4,
    Zero8 = 5,
    Sign8 = 6,
    /// Bits 8 to 15.
    High8 = 7,
}

impl Extend {
    pub const ALL: [Self; 8] = [
        Self::None,
        Self::Zero32,
        Self::Sign32,
        Self::Zero16,
        Self::Sign16,
        Self::Zero8,
        Self::Sign8,
        Self::High8,
    ];
}

/// Shift of the second operand.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Shift {
    /// 0 left, 1 right, 2 right signed, 3 rotate right.
    pub kind: u8,
    /// At most 63.
    pub amount: u8,
}

/// Index of an operand that stands for the constant of the rule.
pub const IMMEDIATE: u16 = u16::MAX;

/// A rule for one value of a form.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rule {
    pub op: Op,
    pub width: Width,
    pub x: u16,
    pub extend_x: Extend,
    /// [`IMMEDIATE`] selects `constant`. Otherwise additions and subtractions
    /// also add `constant` to their result.
    pub y: u16,
    pub extend_y: Extend,
    pub shift_y: Shift,
    pub z: u16,
    pub constant: u64,
}

impl Rule {
    /// A rule that copies `x` and adds `constant`.
    pub fn copy(x: u16, constant: u64) -> Self {
        Self {
            op: Op::Add,
            x,
            y: IMMEDIATE,
            constant,
            ..Self::default()
        }
    }

    pub fn constant(value: u64) -> Self {
        Self {
            op: Op::Const,
            constant: value,
            ..Self::default()
        }
    }

    /// Whether every operand lies below `limit`.
    pub fn reads_below(&self, limit: usize) -> bool {
        let shape = self.op.shape();
        let valid = |index: u16| usize::from(index) < limit;
        (!shape.x || valid(self.x))
            && (!shape.y || self.y == IMMEDIATE || valid(self.y))
            && (!shape.z || valid(self.z))
    }

    /// The operands that the rule reads, which do not include constants.
    pub fn operands(&self) -> impl Iterator<Item = u16> {
        let shape = self.op.shape();
        let x = shape.x.then_some(self.x);
        let y = (shape.y && self.y != IMMEDIATE).then_some(self.y);
        x.into_iter().chain(y).chain(shape.z.then_some(self.z))
    }

    /// The same rule for operands at other places.
    pub fn moved(&self, place: impl Fn(u16) -> u16) -> Self {
        let shape = self.op.shape();
        let mut rule = *self;
        if shape.x {
            rule.x = place(self.x);
        }
        if shape.y && self.y != IMMEDIATE {
            rule.y = place(self.y);
        }
        if shape.z {
            rule.z = place(self.z);
        }
        rule
    }

    /// Whether the result can depend on the previous value of the target.
    pub fn reads_old(&self) -> bool {
        let sets_all = matches!(self.width, Width::W64 | Width::W32 | Width::W32Signed);
        let sets_flags = (Op::FlagsAdd..=Op::FlagsConditional).contains(&self.op);
        !sets_all || sets_flags || self.op == Op::FieldInsert
    }

    /// Whether the result can depend on the flags before the instruction, apart
    /// from those in the previous value of the target.
    pub fn reads_flags(&self) -> bool {
        use Op::*;
        matches!(
            self.op,
            Select | SelectIncrement | Condition | AddCarry | SubBorrow | FlagsConditional
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operation_codes_match_their_positions() {
        for code in 0..=u8::MAX {
            match Op::from_code(code) {
                Some(op) => assert_eq!(op as u8, code),
                None => assert!(code >= OPS),
            }
        }
    }

    #[test]
    fn operands_outside_the_state_are_noticed() {
        let rule = Rule {
            op: Op::MulAdd,
            x: 1,
            y: 2,
            z: 3,
            ..Rule::default()
        };
        assert!(rule.reads_below(4));
        assert!(!rule.reads_below(3));
        assert!(Rule::copy(0, 5).reads_below(1));
        assert!(Rule::constant(5).reads_below(0));
    }
}
