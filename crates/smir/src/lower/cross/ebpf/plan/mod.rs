//! Host-independent form of a lifted eBPF program.
//!
//! Selection turns each SMIR block into operations that map to one short host
//! sequence: comparisons join the branch that reads them, byte swaps join the
//! memory access they belong to, and the guarded division sequences become one
//! total division. Everything that can leave native code names a site, which
//! records the guest address and the instruction charge to undo.

mod division;
mod join;
mod recent;
mod reciprocal;
mod select;
mod share;

use rax_model_ebpf::decode::{AtomicKind, EbpfMemWidth};
use rax_model_ebpf::platform::EbpfHelperKey;
use rax_model_ebpf::{CallForm, EbpfConfig};

use super::EbpfFrameWindow;
use crate::ir::SmirFunction;
use crate::ir::types::Endian;
use crate::lower::LowerError;
use crate::lower::positions::{self, Position};

pub(super) use reciprocal::{ConstantDivision, Reciprocal};
pub(super) use select::plan_program;

/// Operation width of the integer instructions. A 32-bit result clears the
/// upper half of its destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Width {
    W32,
    W64,
}

impl Width {
    /// Bits of an operand.
    pub const fn bits(self) -> u32 {
        match self {
            Self::W32 => 32,
            Self::W64 => 64,
        }
    }

    /// The value as the operation reads it.
    pub const fn truncate(self, value: u64) -> u64 {
        match self {
            Self::W32 => value as u32 as u64,
            Self::W64 => value,
        }
    }
}

/// An operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Value {
    /// Guest register `r0` to `r10`.
    Register(u8),
    /// Spill slot of a SMIR temporary.
    Temporary(u8),
    /// Immediate, already truncated to the operation's width.
    Constant(u64),
}

/// A destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Place {
    /// Guest register `r0` to `r10`.
    Register(u8),
    /// Spill slot of a SMIR temporary.
    Temporary(u8),
}

impl Place {
    /// Whether `value` reads this place.
    pub fn is(self, value: Value) -> bool {
        self.value() == value
    }

    /// The place as an operand.
    pub const fn value(self) -> Value {
        match self {
            Self::Register(index) => Value::Register(index),
            Self::Temporary(index) => Value::Temporary(index),
        }
    }
}

/// Two-operand integer operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Binary {
    Add,
    Subtract,
    Multiply,
    And,
    Or,
    Xor,
}

impl Binary {
    /// Whether the operands may be exchanged.
    pub const fn commutes(self) -> bool {
        !matches!(self, Self::Subtract)
    }
}

/// Shifts; the amount is taken modulo the operation width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Shift {
    Left,
    RightLogical,
    RightArithmetic,
}

/// Outcome of a comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Relation {
    Equal,
    NotEqual,
    Below,
    BelowEqual,
    Above,
    AboveEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
}

impl Relation {
    /// The relation that holds exactly when this one does not.
    pub const fn negate(self) -> Self {
        match self {
            Self::Equal => Self::NotEqual,
            Self::NotEqual => Self::Equal,
            Self::Below => Self::AboveEqual,
            Self::BelowEqual => Self::Above,
            Self::Above => Self::BelowEqual,
            Self::AboveEqual => Self::Below,
            Self::Less => Self::GreaterEqual,
            Self::LessEqual => Self::Greater,
            Self::Greater => Self::LessEqual,
            Self::GreaterEqual => Self::Less,
        }
    }

    /// Evaluate the relation on constants of `width`.
    pub fn holds(self, left: u64, right: u64, width: Width) -> bool {
        let signed = |value: u64| match width {
            Width::W32 => i64::from(value as i32),
            Width::W64 => value as i64,
        };
        let (left, right) = (width.truncate(left), width.truncate(right));
        match self {
            Self::Equal => left == right,
            Self::NotEqual => left != right,
            Self::Below => left < right,
            Self::BelowEqual => left <= right,
            Self::Above => left > right,
            Self::AboveEqual => left >= right,
            Self::Less => signed(left) < signed(right),
            Self::LessEqual => signed(left) <= signed(right),
            Self::Greater => signed(left) > signed(right),
            Self::GreaterEqual => signed(left) >= signed(right),
        }
    }
}

/// A comparison: `left` against `right`, or with `mask` the conjunction of
/// both against zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Compare {
    pub left: Value,
    pub right: Value,
    pub width: Width,
    pub mask: bool,
    pub relation: Relation,
}

/// Base plus displacement of a memory operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Address {
    pub base: Value,
    pub offset: i64,
    /// Where an earlier [`Operation::Locate`] found the access.
    pub located: Option<Located>,
    /// Row of recent regions that the check of the access belongs to.
    pub recent: Option<u8>,
}

impl Address {
    /// `base + offset`, with a check of its own.
    pub const fn new(base: Value, offset: i64) -> Self {
        Self {
            base,
            offset,
            located: None,
            recent: None,
        }
    }

    /// Displacement from the host address of the current frame, when the
    /// frame window covers an access of `bytes` bytes.
    pub fn window_offset(self, window: Option<EbpfFrameWindow>, bytes: u32) -> Option<i32> {
        let window = window?;
        let low = -i64::from(window.bytes);
        let high = -i64::from(bytes);
        (self.base == Value::Register(10) && (low..=high).contains(&self.offset))
            .then(|| (self.offset - low) as i32)
    }
}

/// Place of an access in an object whose host address a slot holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Located {
    pub slot: u8,
    /// Distance from the start of the object.
    pub offset: i32,
}

/// What a translation out of line has to find within one region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Extent {
    /// An access of 1, 2, 4 or 8 bytes.
    Access(u32),
    /// An object whose length the code passes along.
    Object,
}

impl Extent {
    pub const ALL: [Self; 5] = [
        Self::Access(1),
        Self::Access(2),
        Self::Access(4),
        Self::Access(8),
        Self::Object,
    ];

    /// Position in [`Self::ALL`].
    pub const fn index(self) -> usize {
        match self {
            Self::Access(bytes) => bytes.trailing_zeros() as usize,
            Self::Object => Self::ALL.len() - 1,
        }
    }
}

/// What a translation out of line does. Each combination that a program uses
/// has a thunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Translation {
    /// Whether the region has to be writable.
    pub store: bool,
    pub extent: Extent,
    /// Whether the region that it finds replaces a recent row.
    pub keeps_row: bool,
}

impl Translation {
    pub const COUNT: usize = 4 * Extent::ALL.len();

    pub fn all() -> impl Iterator<Item = Self> {
        [false, true].into_iter().flat_map(|keeps_row| {
            [false, true].into_iter().flat_map(move |store| {
                Extent::ALL.into_iter().map(move |extent| Self {
                    store,
                    extent,
                    keeps_row,
                })
            })
        })
    }

    /// Position in [`Self::all`].
    pub const fn index(self) -> usize {
        let kind = 2 * self.keeps_row as usize + self.store as usize;
        kind * Extent::ALL.len() + self.extent.index()
    }
}

/// Size and conversion of one load or store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Access {
    /// Bytes transferred: 1, 2, 4 or 8.
    pub bytes: u32,
    /// Whether memory holds the value in big-endian order.
    pub swap: bool,
    /// Whether a load extends the sign to 64 bits.
    pub signed: bool,
}

/// Read-modify-write operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Atomic {
    Add,
    Or,
    And,
    Xor,
    Exchange,
}

/// One host-independent operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Operation {
    /// `dst = src`, truncated to `width`.
    Move {
        dst: Place,
        src: Value,
        width: Width,
    },
    /// `dst = a op b`.
    Binary {
        op: Binary,
        dst: Place,
        a: Value,
        b: Value,
        width: Width,
    },
    /// `dst = a shifted by amount`.
    Shift {
        op: Shift,
        dst: Place,
        a: Value,
        amount: Value,
        width: Width,
    },
    /// Upper 64 bits of the 128-bit product.
    MultiplyHigh {
        signed: bool,
        dst: Place,
        a: Value,
        b: Value,
    },
    /// Quotient or remainder. With a trap site a zero divisor and the signed
    /// overflow leave native code; without one the RFC 9669 results apply:
    /// `x / 0 = 0`, `x % 0 = x`, `MIN / -1 = MIN` and `MIN % -1 = 0`.
    Divide {
        signed: bool,
        remainder: bool,
        dst: Place,
        a: Value,
        b: Value,
        width: Width,
        trap: Option<u32>,
    },
    /// `dst` = the low `from` bits of `src` extended to `width`.
    Extend {
        dst: Place,
        src: Value,
        from: u32,
        signed: bool,
        width: Width,
    },
    /// Reverse the low `bits / 8` bytes and clear the rest, which is clear in
    /// the source already when that `is_extended`.
    ByteSwap {
        dst: Place,
        src: Value,
        bits: u32,
        is_extended: bool,
    },
    /// `dst = compare as u64`.
    SetIf { dst: Place, compare: Compare },
    /// `dst = if cond != 0 { if_true } else { if_false }`.
    Select {
        dst: Place,
        cond: Value,
        if_true: Value,
        if_false: Value,
        width: Width,
    },
    /// Put the host address of the `bytes` bytes at `address` into `slot`, or
    /// zero when loads, or also stores, do not reach all of them directly.
    Locate {
        slot: u8,
        address: Address,
        bytes: u32,
        store: bool,
    },
    /// Load from guest memory.
    Load {
        dst: Place,
        address: Address,
        access: Access,
        site: u32,
    },
    /// Store to guest memory.
    Store {
        src: Value,
        address: Address,
        access: Access,
        site: u32,
    },
    /// Sequentially consistent read-modify-write; `dst` receives the previous
    /// value zero-extended.
    AtomicUpdate {
        op: Atomic,
        dst: Option<Place>,
        src: Value,
        address: Address,
        access: Access,
        site: u32,
    },
    /// Sequentially consistent compare-and-exchange; `dst` receives the
    /// previous value zero-extended and `success` whether the store happened.
    CompareExchange {
        dst: Place,
        success: Option<Place>,
        expected: Value,
        new: Value,
        address: Address,
        access: Access,
        site: u32,
    },
    /// Call the host helper of the site with all registers in the state.
    Helper { site: u32 },
}

impl Operation {
    /// The destination of an operation without side effects.
    fn pure_destination(&self) -> Option<Place> {
        match *self {
            Self::Move { dst, .. }
            | Self::Binary { dst, .. }
            | Self::Shift { dst, .. }
            | Self::MultiplyHigh { dst, .. }
            | Self::Divide {
                dst, trap: None, ..
            }
            | Self::Extend { dst, .. }
            | Self::ByteSwap { dst, .. }
            | Self::SetIf { dst, .. }
            | Self::Select { dst, .. } => Some(dst),
            _ => None,
        }
    }

    /// The places that the operation writes, apart from the registers that a
    /// helper changes.
    fn destinations(&self) -> [Option<Place>; 2] {
        match *self {
            Self::Divide { dst, .. } | Self::Load { dst, .. } => [Some(dst), None],
            Self::AtomicUpdate { dst, .. } => [dst, None],
            Self::CompareExchange { dst, success, .. } => [Some(dst), success],
            _ => [self.pure_destination(), None],
        }
    }

    /// Whether the operation leaves `place` with a clear upper half.
    fn clears_upper_half(&self, place: Place) -> bool {
        match *self {
            Self::Move { dst, width, .. }
            | Self::Binary { dst, width, .. }
            | Self::Shift { dst, width, .. }
            | Self::Divide { dst, width, .. }
            | Self::Select { dst, width, .. } => dst == place && width == Width::W32,
            Self::Extend {
                dst,
                from,
                signed,
                width,
                ..
            } => dst == place && (width == Width::W32 || (!signed && from <= 32)),
            Self::ByteSwap { dst, bits, .. } => dst == place && bits <= 32,
            Self::SetIf { dst, .. } => dst == place,
            Self::Load { dst, access, .. } => dst == place && !access.signed && access.bytes <= 4,
            _ => false,
        }
    }
}

/// Destination of a control transfer inside a function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Edge {
    /// Index of a block in the same function.
    Block(usize),
    /// The target lies outside the text; the interpreter raises the trap at
    /// the branch.
    Invalid,
}

/// Target of a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Callee {
    /// Index of a function in the program.
    Function(usize),
    /// Address of a function that was lifted separately.
    External(u64),
    /// Guest register holding the target address.
    Register(u8),
    /// The runtime raises the trap.
    Invalid,
}

/// How a block ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum End {
    /// Continue at an edge.
    Jump { target: Edge, site: u32 },
    /// Continue at one of two edges.
    Branch {
        compare: Compare,
        taken: Edge,
        otherwise: Edge,
        site: u32,
    },
    /// Push a frame and enter a function; its `EXIT` returns to `next`.
    Call {
        callee: Callee,
        next: usize,
        site: u32,
    },
    /// Pop a frame, or leave when native code did not push one.
    Return { site: u32 },
    /// Leave; the interpreter executes the instruction.
    Step { site: u32 },
}

/// A basic block, charged as a whole on entry.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Block {
    /// Guest address of the first instruction.
    pub pc: u64,
    /// Instructions the entry charges.
    pub instructions: u32,
    /// Site of an exhausted budget.
    pub site: u32,
    pub operations: Vec<Operation>,
    /// Index of the first operation and guest address of every instruction. An
    /// instruction that joined an earlier one has no operations of its own.
    pub starts: Vec<(usize, u64)>,
    pub end: End,
}

/// Note that the code of the instructions which start at or before the
/// operation `index` begins at `offset`, and drop them from `starts`.
pub(super) fn note_starts(starts: &mut &[(usize, u64)], index: usize, offset: u32) {
    while let [(operation, pc), rest @ ..] = *starts
        && *operation <= index
    {
        positions::note(offset as usize, Position::Instruction(*pc));
        *starts = rest;
    }
}

/// One function of a program.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Function {
    /// Guest address of the entry.
    pub pc: u64,
    /// Index of the entry block.
    pub entry: usize,
    /// Blocks in ascending guest order.
    pub blocks: Vec<Block>,
}

/// A program ready for a host emitter.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Plan {
    pub functions: Vec<Function>,
    pub sites: Vec<EbpfSite>,
}

/// What an exit or callback at a site needs to know about its instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbpfSiteAction {
    /// Entry of a block.
    Block,
    /// Load of the given width.
    Load {
        /// Bytes transferred.
        width: EbpfMemWidth,
        /// Whether the value is sign-extended to 64 bits.
        sign_extend: bool,
        /// Byte order of the value in memory.
        endian: Endian,
    },
    /// Store of the given width.
    Store {
        /// Bytes transferred.
        width: EbpfMemWidth,
        /// Byte order of the value in memory.
        endian: Endian,
    },
    /// Atomic operation of the given width.
    Atomic(EbpfMemWidth, AtomicKind),
    /// Trapping division.
    Divide,
    /// Host helper call.
    Helper(EbpfHelperKey),
    /// Call of a guest function.
    Call(EbpfCallSite),
    /// `EXIT`.
    Return,
    /// Instruction left to the interpreter.
    Step,
}

/// A guest call as [`EbpfConfig::enter_call`] takes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EbpfCallSite {
    /// How the instruction names its target.
    pub form: CallForm,
    /// Where the target address comes from.
    pub target: EbpfCallTargetSource,
}

/// Source of a call target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbpfCallTargetSource {
    /// Address known when the program was lifted.
    Direct(u64),
    /// Guest register.
    Register(u8),
}

/// An instruction at which native code can leave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EbpfSite {
    /// Guest address of the instruction.
    pub pc: u64,
    /// Guest address of the following instruction.
    pub next_pc: u64,
    /// Instructions the block charged from this one on, including it.
    pub charged: u32,
    /// The instruction.
    pub action: EbpfSiteAction,
}

/// Whether `config` lets control reach `pc`.
fn is_reachable(config: &EbpfConfig, pc: u64) -> bool {
    config.validate_target_pc(pc, pc).is_ok()
}

/// Error for SMIR that the eBPF lifter does not produce.
fn unsupported(what: impl Into<String>) -> LowerError {
    LowerError::UnsupportedOp {
        op: format!("eBPF {}", what.into()),
    }
}

/// Guest byte ranges `[start, end)` of the instructions in `functions`, in
/// ascending order and merged where they touch.
pub(super) fn instruction_ranges(functions: &[SmirFunction]) -> Vec<(u64, u64)> {
    use crate::ir::ops::OpKind;

    let mut ranges: Vec<(u64, u64)> = functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.ops)
        .filter_map(|op| match op.kind {
            OpKind::EbpfInstruction { size, .. } => {
                Some((op.guest_pc, op.guest_pc.saturating_add(u64::from(size))))
            }
            _ => None,
        })
        .collect();
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (start, end) in ranges {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    merged
}
