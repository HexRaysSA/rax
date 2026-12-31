//! x87 data instructions in native code.
//!
//! The x87 state stays in the extension state. An instruction reads its memory
//! operand and calls a routine behind the region that does the rest; a store
//! calls one routine that computes the value and, after the write, a second one
//! that changes the stack. Each region has one copy of every routine that its
//! instructions use.
//!
//! The routines calculate with integers. They handle normal numbers and zeros,
//! rounding to nearest with a precision of 64 or 53 bits, and the masked
//! precision exception, which sets PE and C1. For every other operand or mode,
//! and if a register is unexpectedly empty or full, a routine fails before it
//! changes any state, and the instruction runs in the instruction helper.
//!
//! | Register | Contents |
//! |---|---|
//! | X29 | extension state |
//! | X19, X20 | significand and sign with exponent of operand A, then the result |
//! | X21, X22 | the same of operand B; X21 later has the new status flags |
//! | X16, X17, X30 | scratch; a routine returns zero in X17 if it succeeds |
//! | V16 | address of the memory operand, or the condition of `FCMOVcc` |
//! | V17..V24 | NZCV, return addresses and intermediate values |

mod code;
mod function;
mod number;

use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::ops::{
    X86X87ArithmeticDestination, X86X87ArithmeticSource, X86X87CompareSource, X86X87DataKind,
    X86X87FloatWidth, X86X87IntWidth,
};
use crate::ir::types::OpWidth;
use crate::lower::LowerError;

use super::super::Aarch64Lowerer;
use super::graph::{Id, X_ADD, X_AND, X_EOR, X_ORR, X_SUB};
use super::helper::Thunk;
use super::memory::{Data, Miss, Place};
use super::{AF_HOME, PF_HOME, TMP};
use code::{Code, INVERT, LSLV, LSRV, RET, SHIFT_RIGHT, XZR};
use number::NumberRoutine;

const T0: u8 = 16;
const T1: u8 = 17;
const T2: u8 = 30;
const EXT_STATE: u8 = 29;
const A_SIG: u8 = 19;
const A_EXP: u8 = 20;
const B_SIG: u8 = 21;
const B_EXP: u8 = 22;
/// New status flags of a result.
const STATUS: u8 = B_SIG;

const V_OPERAND: u8 = 16;
const V_NZCV: u8 = 17;
const V_LINK: u8 = 18;
const V_CORE_LINK: u8 = 19;
/// Tags of the registers that operands A and B come from.
const V_A_TAG: u8 = 20;
const V_B_TAG: u8 = 21;

/// Status word bit C1, which reports the direction of rounding.
const FSW_C1: u64 = 1 << 9;
/// C0, C1, C2 and C3.
const FSW_CONDITIONS: u64 = 0x4700;
const SIGN: u64 = 1 << 15;

/// An x87 data instruction that has routines.
#[derive(Clone, Copy, Debug)]
pub(super) struct X87Insn {
    pub(super) kind: X86X87DataKind,
    /// The other stack register of a register form.
    pub(super) st: u8,
    pub(super) fop: u16,
    pub(super) pc: u64,
    /// Address of the memory operand. For `FCMOVcc` it is zero if the condition
    /// does not hold.
    pub(super) operand: Option<Id>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Routine {
    /// The complete instruction or, if it stores to memory, the part before the
    /// write.
    Execute { kind: X86X87DataKind, st: u8 },
    /// The part of a store after the write.
    FinishStore { pop: bool },
    /// A calculation that other routines call.
    Number(NumberRoutine),
}

/// Where a register gets its tag from.
#[derive(Clone, Copy)]
enum Tag {
    /// The value is a normal number or zero.
    OfNumber,
    Register(u8),
}

/// Whether the instructions of this kind have routines.
pub(super) fn has_routine(kind: X86X87DataKind) -> bool {
    !matches!(kind, X86X87DataKind::Transcendental(_))
}

/// Format of a memory operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Single,
    Double,
    Extended,
    Int16,
    Int32,
    Int64,
    /// 18 packed decimal digits and a sign.
    Decimal,
}

impl Format {
    fn bytes(self) -> u32 {
        match self {
            Self::Int16 => 2,
            Self::Single | Self::Int32 => 4,
            Self::Double | Self::Int64 => 8,
            Self::Extended | Self::Decimal => 10,
        }
    }

    /// Whether the operand needs a second access for its last two bytes.
    fn has_two_parts(self) -> bool {
        self.bytes() == 10
    }
}

/// The memory operand that the instruction reads.
fn source_format(kind: X86X87DataKind) -> Option<Format> {
    use X86X87DataKind as Kind;
    Some(match kind {
        Kind::LoadSingle => Format::Single,
        Kind::LoadDouble => Format::Double,
        Kind::LoadExtended => Format::Extended,
        Kind::LoadInt16 => Format::Int16,
        Kind::LoadInt32 => Format::Int32,
        Kind::LoadInt64 => Format::Int64,
        Kind::LoadBcd => Format::Decimal,
        Kind::Multiply { source, .. }
        | Kind::AddSubtract { source, .. }
        | Kind::Divide { source, .. } => match source {
            X86X87ArithmeticSource::Register => return None,
            X86X87ArithmeticSource::Single => Format::Single,
            X86X87ArithmeticSource::Double => Format::Double,
            X86X87ArithmeticSource::Int16 => Format::Int16,
            X86X87ArithmeticSource::Int32 => Format::Int32,
        },
        Kind::Compare { source, .. } => match source {
            X86X87CompareSource::Register => return None,
            X86X87CompareSource::Single => Format::Single,
            X86X87CompareSource::Double => Format::Double,
            X86X87CompareSource::Int16 => Format::Int16,
            X86X87CompareSource::Int32 => Format::Int32,
        },
        _ => return None,
    })
}

/// The memory operand that the instruction writes, and whether it pops.
fn target_format(kind: X86X87DataKind) -> Option<(Format, bool)> {
    Some(match kind {
        X86X87DataKind::StorePopExtended => (Format::Extended, true),
        X86X87DataKind::StoreBcd => (Format::Decimal, true),
        X86X87DataKind::StoreFloat { width, pop } => match width {
            X86X87FloatWidth::F32 => (Format::Single, pop),
            X86X87FloatWidth::F64 => (Format::Double, pop),
        },
        X86X87DataKind::StoreInteger { width, pop, .. } => match width {
            X86X87IntWidth::I16 => (Format::Int16, pop),
            X86X87IntWidth::I32 => (Format::Int32, pop),
            X86X87IntWidth::I64 => (Format::Int64, pop),
        },
        _ => return None,
    })
}

impl Aarch64Lowerer {
    /// Emit an x87 instruction. `operand` is the register with the value of
    /// [`X87Insn::operand`]. All scratch registers are free otherwise.
    pub(super) fn emit_x87_insn(
        &mut self,
        insn: &X87Insn,
        operand: Option<u8>,
    ) -> Result<(), LowerError> {
        if let Some(register) = operand {
            Code::new(self).to_v(V_OPERAND, register);
        }
        let source = source_format(insn.kind);
        let target = target_format(insn.kind);
        if let (Some(format), Some(address)) = (source, operand) {
            self.load_x87_operand(address, format)?;
        }
        self.emit_thunk_call(Thunk::X87(Routine::Execute {
            kind: insn.kind,
            st: insn.st,
        }));
        self.use_helper_if_nonzero(TMP);
        if let Some((format, pop)) = target {
            self.store_x87_result(format)?;
            self.emit_thunk_call(Thunk::X87(Routine::FinishStore { pop }));
        }

        let mut code = Code::new(self);
        code.mov_imm(T0, insn.pc)?;
        code.store(T0, EXT_STATE, X86A64ExtState::FIP_OFFSET, 8);
        code.mov_imm(T0, u64::from(insn.fop & 0x7ff))?;
        code.store_field(T0, X86A64ExtState::FOP_OFFSET);
        if source.is_some() || target.is_some() {
            code.from_v(T0, V_OPERAND);
            code.store(T0, EXT_STATE, X86A64ExtState::FDP_OFFSET, 8);
        }
        Ok(())
    }

    /// Read the memory operand into X21 and, with 80 bits, X22.
    fn load_x87_operand(&mut self, address: u8, format: Format) -> Result<(), LowerError> {
        if format.has_two_parts() {
            return self.x86_guest_access_extended(address, [B_SIG, B_EXP], true);
        }
        let (place, data) = (Place::Register(address), Data::Scalar(B_SIG));
        self.x86_guest_load(place, data, format.bytes(), Miss::Bytes)
    }

    /// Write X19 and, with 80 bits, X20 to the memory operand.
    fn store_x87_result(&mut self, format: Format) -> Result<(), LowerError> {
        Code::new(self).from_v(B_EXP, V_OPERAND);
        if format.has_two_parts() {
            return self.x86_guest_access_extended(B_EXP, [A_SIG, A_EXP], false);
        }
        let (place, data) = (Place::Register(B_EXP), Data::Scalar(A_SIG));
        self.x86_guest_store(place, data, format.bytes(), Miss::Bytes)
    }

    /// Emit a routine at the current position.
    pub(super) fn emit_x87_routine(&mut self, routine: Routine) -> Result<(), LowerError> {
        match routine {
            Routine::Execute { kind, st } => self.emit_x87_execute(kind, st),
            Routine::FinishStore { pop } => {
                let mut code = Code::new(self);
                code.to_v(V_LINK, T2);
                code.finish_status(Some(STATUS), FSW_C1, u8::from(pop))?;
                code.from_v(T2, V_LINK);
                code.lowerer.emit(RET);
                Ok(())
            }
            Routine::Number(number) => self.emit_x87_number_routine(number),
        }
    }

    fn emit_x87_execute(&mut self, kind: X86X87DataKind, st: u8) -> Result<(), LowerError> {
        use X86X87DataKind as Kind;
        let changes_flags = matches!(
            kind,
            Kind::Multiply { .. }
                | Kind::AddSubtract { .. }
                | Kind::Divide { .. }
                | Kind::Compare { .. }
                | Kind::TestZero
                | Kind::StoreFloat { .. }
                | Kind::StoreInteger { .. }
                | Kind::StoreBcd
                | Kind::RoundInteger
                | Kind::Scale
                | Kind::SquareRoot
                | Kind::Remainder { .. }
        );
        let mut code = Code::new(self);
        code.enter(changes_flags)?;
        if let Some(format) = source_format(kind) {
            code.widen(format)?;
        }
        match kind {
            Kind::LoadSingle
            | Kind::LoadDouble
            | Kind::LoadExtended
            | Kind::LoadInt16
            | Kind::LoadInt32
            | Kind::LoadInt64
            | Kind::LoadBcd => code.push(Tag::OfNumber)?,
            Kind::LoadConstant(constant) => code.load_constant(constant)?,
            Kind::LoadRegister => {
                code.fetch(st, B_SIG, B_EXP, V_B_TAG)?;
                code.push(Tag::Register(V_B_TAG))?;
            }
            Kind::StoreRegister | Kind::StorePopRegister => {
                code.fetch(0, A_SIG, A_EXP, V_A_TAG)?;
                code.put(st, A_SIG, A_EXP, Tag::Register(V_A_TAG))?;
                let pops = u8::from(kind == Kind::StorePopRegister);
                code.finish_status(None, FSW_C1, pops)?;
            }
            Kind::Exchange => {
                code.fetch(0, A_SIG, A_EXP, V_A_TAG)?;
                code.fetch(st, B_SIG, B_EXP, V_B_TAG)?;
                code.put(st, A_SIG, A_EXP, Tag::Register(V_A_TAG))?;
                code.put(0, B_SIG, B_EXP, Tag::Register(V_B_TAG))?;
                code.finish_status(None, FSW_C1, 0)?;
            }
            Kind::ConditionalMove(_) => {
                code.from_v(T0, V_OPERAND);
                let skip = code.branch_if_zero(T0);
                code.fetch(st, A_SIG, A_EXP, V_A_TAG)?;
                code.put(0, A_SIG, A_EXP, Tag::Register(V_A_TAG))?;
                code.land(skip)?;
            }
            Kind::ChangeSign | Kind::Absolute => {
                let base = code.fetch(0, A_SIG, A_EXP, V_A_TAG)?;
                if kind == Kind::ChangeSign {
                    code.eor_imm(A_EXP, A_EXP, SIGN)?;
                } else {
                    code.and_imm(A_EXP, A_EXP, SIGN - 1)?;
                }
                code.store(A_EXP, base, X86A64ExtState::X87_OFFSET + 8, 8);
                code.finish_status(None, FSW_C1, 0)?;
            }
            Kind::Free | Kind::FreePop => {
                code.physical_index(T0, st)?;
                code.mark_empty(T0, T1)?;
                if kind == Kind::FreePop {
                    code.finish_status(None, 0, 1)?;
                }
            }
            Kind::DecrementTop | Kind::IncrementTop => {
                let distance = if kind == Kind::IncrementTop { 1 } else { 7 };
                code.physical_index(T1, distance)?;
                code.load_field(T0, X86A64ExtState::FSW_OFFSET);
                code.insert(T0, T1, 11, 3)?;
                code.and_imm(T0, T0, !FSW_C1)?;
                code.store_field(T0, X86A64ExtState::FSW_OFFSET);
            }
            Kind::Multiply {
                source,
                destination,
                pop,
            } => {
                code.fetch_operands(source, destination, st, false)?;
                code.call(NumberRoutine::Multiply);
                code.put_result(destination, st, pop)?;
            }
            Kind::AddSubtract {
                source,
                destination,
                pop,
                subtract,
                reverse,
            } => {
                code.fetch_operands(source, destination, st, false)?;
                if subtract {
                    let subtrahend = if reverse { A_EXP } else { B_EXP };
                    code.eor_imm(subtrahend, subtrahend, SIGN)?;
                }
                code.call(NumberRoutine::Add);
                code.put_result(destination, st, pop)?;
            }
            Kind::Divide {
                source,
                destination,
                pop,
                reverse,
            } => {
                code.fetch_operands(source, destination, st, reverse)?;
                code.call(NumberRoutine::Divide);
                code.put_result(destination, st, pop)?;
            }
            Kind::Compare {
                source,
                pop,
                eflags,
                ..
            } => {
                if source == X86X87CompareSource::Register {
                    code.fetch(st, B_SIG, B_EXP, V_B_TAG)?;
                }
                code.fetch(0, A_SIG, A_EXP, V_A_TAG)?;
                code.call(NumberRoutine::Compare);
                if eflags {
                    code.set_guest_flags()?;
                    code.finish_status(None, FSW_C1, pop)?;
                } else {
                    code.finish_status(Some(STATUS), FSW_CONDITIONS, pop)?;
                }
            }
            Kind::TestZero => {
                code.mov_imm(B_SIG, 0)?;
                code.mov_imm(B_EXP, 0)?;
                code.fetch(0, A_SIG, A_EXP, V_A_TAG)?;
                code.call(NumberRoutine::Compare);
                code.finish_status(Some(STATUS), FSW_CONDITIONS, 0)?;
            }
            Kind::StorePopExtended => {
                code.fetch(0, A_SIG, A_EXP, V_A_TAG)?;
                code.mov_imm(STATUS, 0)?;
            }
            Kind::StoreFloat { width, .. } => {
                code.fetch(0, A_SIG, A_EXP, V_A_TAG)?;
                code.call(NumberRoutine::Narrow(width));
            }
            Kind::StoreInteger {
                width, truncate, ..
            } => {
                code.fetch(0, A_SIG, A_EXP, V_A_TAG)?;
                code.call(NumberRoutine::ToInteger { width, truncate });
            }
            Kind::StoreBcd => {
                code.fetch(0, A_SIG, A_EXP, V_A_TAG)?;
                code.number_to_decimal()?;
            }
            Kind::Examine => code.examine()?,
            Kind::Extract => {
                code.fetch(0, A_SIG, A_EXP, V_A_TAG)?;
                code.extract()?;
            }
            Kind::RoundInteger => {
                code.fetch(0, A_SIG, A_EXP, V_A_TAG)?;
                code.round_to_integral()?;
                code.put_result(X86X87ArithmeticDestination::St0, 0, false)?;
            }
            Kind::SquareRoot => {
                code.fetch(0, A_SIG, A_EXP, V_A_TAG)?;
                code.square_root()?;
                code.put_result(X86X87ArithmeticDestination::St0, 0, false)?;
            }
            Kind::Scale => {
                code.fetch(1, B_SIG, B_EXP, V_B_TAG)?;
                code.fetch(0, A_SIG, A_EXP, V_A_TAG)?;
                code.scale()?;
            }
            Kind::Remainder { nearest } => {
                code.fetch(1, B_SIG, B_EXP, V_B_TAG)?;
                code.fetch(0, A_SIG, A_EXP, V_A_TAG)?;
                code.remainder(nearest)?;
            }
            Kind::Transcendental(_) => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("x87 routine for {kind:?}"),
                });
            }
        }
        code.leave(changes_flags)
    }
}

/// Transfers between the operands and the register stack.
impl Code<'_> {
    fn call(&mut self, routine: NumberRoutine) {
        let routine = Routine::Number(routine);
        self.lowerer.emit_thunk_call(Thunk::X87(routine));
        self.x3_shifted(X_ORR | SHIFT_RIGHT, T1, XZR, STATUS, 16);
        self.fail_if_nonzero(T1);
    }

    /// Convert the memory operand in X21 and X22 to an extended value there.
    fn widen(&mut self, format: Format) -> Result<(), LowerError> {
        let (exponent_bits, fraction_bits) = match format {
            Format::Extended => return self.require_number(B_SIG, B_EXP),
            Format::Decimal => return self.decimal_to_number(),
            Format::Int16 | Format::Int32 => {
                self.sign_extend(B_SIG, B_SIG, 8 * format.bytes())?;
                return self.integer_to_number();
            }
            Format::Int64 => return self.integer_to_number(),
            Format::Single => (8, 23),
            Format::Double => (11, 52),
        };
        let bias_difference = 0x3fff - ((1 << (exponent_bits - 1)) - 1);
        let width = exponent_bits + fraction_bits + 1;
        self.bits(T0, B_SIG, fraction_bits, exponent_bits)?;
        self.bits(B_EXP, B_SIG, width - 1, 1)?;
        let is_zero = self.branch_if_zero(T0);
        self.add_imm(T1, T0, 1)?;
        self.shift_right(T1, T1, exponent_bits)?;
        self.fail_if_nonzero(T1);
        self.shift_left(B_SIG, B_SIG, 63 - fraction_bits)?;
        self.orr_imm(B_SIG, B_SIG, 1 << 63)?;
        self.mov_imm(T1, bias_difference)?;
        self.x3(X_ADD, T0, T0, T1);
        let done = self.branch();
        self.land(is_zero)?;
        self.shift_left(B_SIG, B_SIG, 65 - width)?;
        self.fail_if_nonzero(B_SIG);
        self.land(done)?;
        self.x3_shifted(X_ORR, B_EXP, T0, B_EXP, 15);
        Ok(())
    }

    /// Read `ST(logical)` and its tag. Fails if the register is empty. Returns
    /// the register with the element address, which later code can clobber.
    fn fetch(
        &mut self,
        logical: u8,
        significand: u8,
        exponent: u8,
        tag: u8,
    ) -> Result<u8, LowerError> {
        self.physical_index(T1, logical)?;
        self.load_field(exponent, X86A64ExtState::FTW_OFFSET);
        self.shift_left(T0, T1, 1)?;
        self.x3(LSRV, exponent, exponent, T0);
        self.to_v(tag, exponent);
        // The tag of an empty register is three.
        self.x3_shifted(X_AND | SHIFT_RIGHT, exponent, exponent, exponent, 1);
        self.and_imm(exponent, exponent, 1)?;
        self.fail_if_nonzero(exponent);
        self.element_base(T1, T1);
        self.load(significand, T1, X86A64ExtState::X87_OFFSET, 8);
        self.load(exponent, T1, X86A64ExtState::X87_OFFSET + 8, 8);
        Ok(T1)
    }

    /// Read the operands of an arithmetic instruction. A is the destination and
    /// B the source, or the other way round with `reverse`. The source is
    /// already in B if it comes from memory.
    fn fetch_operands(
        &mut self,
        source: X86X87ArithmeticSource,
        destination: X86X87ArithmeticDestination,
        st: u8,
        reverse: bool,
    ) -> Result<(), LowerError> {
        let (target, other) = match destination {
            X86X87ArithmeticDestination::St0 => (0, st),
            X86X87ArithmeticDestination::StI => (st, 0),
        };
        let is_register = source == X86X87ArithmeticSource::Register;
        if !reverse {
            if is_register {
                self.fetch(other, B_SIG, B_EXP, V_B_TAG)?;
            }
            self.fetch(target, A_SIG, A_EXP, V_A_TAG)?;
            return Ok(());
        }
        if is_register {
            self.fetch(other, A_SIG, A_EXP, V_A_TAG)?;
        } else {
            self.mov(A_SIG, B_SIG);
            self.mov(A_EXP, B_EXP);
        }
        self.fetch(target, B_SIG, B_EXP, V_B_TAG)?;
        Ok(())
    }

    /// Write `ST(logical)` and its tag. Clobbers `significand`.
    fn put(
        &mut self,
        logical: u8,
        significand: u8,
        exponent: u8,
        tag: Tag,
    ) -> Result<(), LowerError> {
        self.physical_index(T0, logical)?;
        self.element_base(T1, T0);
        self.store(significand, T1, X86A64ExtState::X87_OFFSET, 8);
        self.store(exponent, T1, X86A64ExtState::X87_OFFSET + 8, 8);
        self.tag_value(significand, significand, tag)?;
        self.shift_left(T0, T0, 1)?;
        self.mov_imm(T2, 3)?;
        self.x3(LSLV, T2, T2, T0);
        self.load_field(T1, X86A64ExtState::FTW_OFFSET);
        self.x3(X_AND | INVERT, T1, T1, T2);
        self.x3(LSLV, significand, significand, T0);
        self.x3(X_ORR, T1, T1, significand);
        self.store_field(T1, X86A64ExtState::FTW_OFFSET);
        Ok(())
    }

    fn tag_value(&mut self, d: u8, significand: u8, tag: Tag) -> Result<(), LowerError> {
        match tag {
            // The integer bit is set unless the value is zero, whose tag is one.
            Tag::OfNumber => {
                self.shift_right(d, significand, 63)?;
                self.eor_imm(d, d, 1)
            }
            Tag::Register(register) => {
                self.from_v(d, register);
                self.and_imm(d, d, 3)
            }
        }
    }

    /// Store the result of an arithmetic instruction.
    fn put_result(
        &mut self,
        destination: X86X87ArithmeticDestination,
        st: u8,
        pop: bool,
    ) -> Result<(), LowerError> {
        let logical = match destination {
            X86X87ArithmeticDestination::St0 => 0,
            X86X87ArithmeticDestination::StI => st,
        };
        self.put(logical, A_SIG, A_EXP, Tag::OfNumber)?;
        self.finish_status(Some(STATUS), FSW_C1, u8::from(pop))
    }

    /// Push operand B. Fails if the register is not empty.
    fn push(&mut self, tag: Tag) -> Result<(), LowerError> {
        // The new top is seven registers further.
        self.physical_index(T2, 7)?;
        self.shift_left(A_EXP, T2, 1)?;
        self.load_field(T1, X86A64ExtState::FTW_OFFSET);
        self.x3(LSRV, A_SIG, T1, A_EXP);
        self.not(A_SIG, A_SIG);
        self.and_imm(A_SIG, A_SIG, 3)?;
        self.fail_if_nonzero(A_SIG);

        self.element_base(A_SIG, T2);
        self.store(B_SIG, A_SIG, X86A64ExtState::X87_OFFSET, 8);
        self.store(B_EXP, A_SIG, X86A64ExtState::X87_OFFSET + 8, 8);
        // The old tag is three, so an exclusive OR replaces it.
        self.tag_value(A_SIG, B_SIG, tag)?;
        self.eor_imm(A_SIG, A_SIG, 3)?;
        self.x3(LSLV, A_SIG, A_SIG, A_EXP);
        self.x3(X_EOR, T1, T1, A_SIG);
        self.store_field(T1, X86A64ExtState::FTW_OFFSET);
        self.load_field(T0, X86A64ExtState::FSW_OFFSET);
        self.insert(T0, T2, 11, 3)?;
        self.and_imm(T0, T0, !FSW_C1)?;
        self.store_field(T0, X86A64ExtState::FSW_OFFSET);
        Ok(())
    }

    /// Set the tag of the physical register `index` to empty. Clobbers `index`,
    /// `scratch` and X30.
    fn mark_empty(&mut self, index: u8, scratch: u8) -> Result<(), LowerError> {
        self.shift_left(index, index, 1)?;
        self.mov_imm(T2, 3)?;
        self.x3(LSLV, T2, T2, index);
        self.load_field(scratch, X86A64ExtState::FTW_OFFSET);
        self.x3(X_ORR, scratch, scratch, T2);
        self.store_field(scratch, X86A64ExtState::FTW_OFFSET);
        Ok(())
    }

    /// Clear the bits `clear` of the status word, set those of `status` and pop
    /// `pops` registers. Clobbers X20 as well as X16, X17 and X30.
    fn finish_status(
        &mut self,
        status: Option<u8>,
        clear: u64,
        pops: u8,
    ) -> Result<(), LowerError> {
        for _ in 0..pops {
            self.physical_index(A_EXP, 0)?;
            self.mov(T0, A_EXP);
            self.mark_empty(T0, T1)?;
            self.add_imm(A_EXP, A_EXP, 1)?;
            self.load_field(T0, X86A64ExtState::FSW_OFFSET);
            self.insert(T0, A_EXP, 11, 3)?;
            self.store_field(T0, X86A64ExtState::FSW_OFFSET);
        }
        if status.is_none() && clear == 0 {
            return Ok(());
        }
        self.load_field(T0, X86A64ExtState::FSW_OFFSET);
        if clear != 0 {
            self.keep_bits(T0, !clear & 0xffff, T1)?;
        }
        if let Some(status) = status {
            self.x3(X_ORR, T0, T0, status);
        }
        self.store_field(T0, X86A64ExtState::FSW_OFFSET);
        Ok(())
    }

    /// Set the guest flags to the result of a comparison: ZF and CF from C3 and
    /// C0, the others to zero. NZCV gets its value at the end of the routine.
    fn set_guest_flags(&mut self) -> Result<(), LowerError> {
        // C0 is bit 8 and CF bit 29, C3 is bit 14 and ZF bit 30.
        self.shift_left(T0, STATUS, 21)?;
        self.and_imm(T0, T0, 1 << 29)?;
        self.shift_left(T1, STATUS, 16)?;
        self.and_imm(T1, T1, 1 << 30)?;
        self.x3(X_ORR, T0, T0, T1);
        self.to_v(V_NZCV, T0);
        // One has odd parity, so PF is clear.
        self.lowerer.emit_mov_imm(PF_HOME, 1, OpWidth::W64)?;
        self.lowerer.emit_mov_imm(AF_HOME, 0, OpWidth::W64)
    }
}
