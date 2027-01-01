//! The condition flags of the guest.
//!
//! They are bytes of the state block, written with SETcc. An instruction that sets them
//! also leaves them in EFLAGS, where a condition directly behind it finds them.
//!
//! A flag that is missing in the state block has an [origin](Origin). The code computes it
//! again from there: out of line for the runtime and for the code behind the region, and in
//! front of a condition if EFLAGS have changed since.

use super::super::flag_sources::{Origin, single_flags};
use super::super::op::{Value, flags};
use super::alu::Source;
use super::asm::{Arith, Cond, RAX, RDX, Rm};
use super::{Emitter, state};
use crate::abi::aarch32::region::A32NativeState;
use rax_model_arm::decoder::Condition;

pub(super) const N: Rm = state(A32NativeState::FLAGS_OFFSET);
pub(super) const Z: Rm = state(A32NativeState::FLAGS_OFFSET + 1);
pub(super) const C: Rm = state(A32NativeState::FLAGS_OFFSET + 2);
pub(super) const V: Rm = state(A32NativeState::FLAGS_OFFSET + 3);

/// What EFLAGS hold after an instruction that set the guest flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HostFlags {
    /// An addition: CF is C.
    Add,
    /// A subtraction: CF is the inverse of C.
    Sub,
    /// Only SF and ZF are those of the guest.
    Logical,
}

impl HostFlags {
    /// The guest flags that EFLAGS hold.
    fn held(self) -> u8 {
        match self {
            HostFlags::Add | HostFlags::Sub => flags::ALL,
            HostFlags::Logical => flags::N | flags::Z,
        }
    }

    /// The host condition that holds if one of these flags is set.
    fn condition_of(self, flag: u8) -> Cond {
        match flag {
            flags::N => Cond::Sign,
            flags::Z => Cond::Equal,
            flags::V => Cond::Overflow,
            _ if self == HostFlags::Add => Cond::Below,
            _ => Cond::AboveEqual,
        }
    }
}

/// The place of a flag in memory.
fn place(flag: u8) -> Rm {
    match flag {
        flags::N => N,
        flags::Z => Z,
        flags::C => C,
        _ => V,
    }
}

/// The host condition for a guest condition while EFLAGS hold the guest
/// flags.
fn fused_condition(kind: HostFlags, condition: Condition) -> Option<Cond> {
    let host = match condition {
        Condition::EQ => Cond::Equal,
        Condition::NE => Cond::NotEqual,
        Condition::MI => Cond::Sign,
        Condition::PL => Cond::NoSign,
        _ if kind == HostFlags::Logical => return None,
        Condition::VS => Cond::Overflow,
        Condition::VC => Cond::NoOverflow,
        Condition::GE => Cond::GreaterEqual,
        Condition::LT => Cond::Less,
        Condition::GT => Cond::Greater,
        Condition::LE => Cond::LessEqual,
        Condition::CS if kind == HostFlags::Add => Cond::Below,
        Condition::CC if kind == HostFlags::Add => Cond::AboveEqual,
        Condition::CS => Cond::AboveEqual,
        Condition::CC => Cond::Below,
        Condition::HI if kind == HostFlags::Sub => Cond::Above,
        Condition::LS if kind == HostFlags::Sub => Cond::BelowEqual,
        _ => return None,
    };
    Some(host)
}

impl Emitter {
    /// Compares the stored flags so that the returned condition holds if
    /// `condition` does. `None` stands for always. Uses EAX.
    pub(super) fn test_condition(&mut self, condition: Condition) -> Option<Cond> {
        let (flag, set) = match condition {
            Condition::EQ => (Z, true),
            Condition::NE => (Z, false),
            Condition::CS => (C, true),
            Condition::CC => (C, false),
            Condition::MI => (N, true),
            Condition::PL => (N, false),
            Condition::VS => (V, true),
            Condition::VC => (V, false),
            Condition::HI | Condition::LS => {
                // C and not Z is C above Z for values of 0 and 1.
                self.asm.zero_extend_8(RAX, C);
                self.asm.arith_8(Arith::Cmp, RAX, Z);
                return Some(if condition == Condition::HI {
                    Cond::Above
                } else {
                    Cond::BelowEqual
                });
            }
            Condition::GE | Condition::LT => {
                self.asm.zero_extend_8(RAX, N);
                self.asm.arith_8(Arith::Cmp, RAX, V);
                return Some(if condition == Condition::GE {
                    Cond::Equal
                } else {
                    Cond::NotEqual
                });
            }
            Condition::GT | Condition::LE => {
                self.asm.zero_extend_8(RAX, N);
                self.asm.arith_8(Arith::Xor, RAX, V);
                self.asm.arith_8(Arith::Or, RAX, Z);
                return Some(if condition == Condition::GT {
                    Cond::Equal
                } else {
                    Cond::NotEqual
                });
            }
            Condition::AL | Condition::NV => return None,
        };
        self.asm.arith_imm_8(Arith::Cmp, flag, 0);
        Some(if set { Cond::NotEqual } else { Cond::Equal })
    }

    /// Records that EFLAGS hold guest flags at this position, and stores some of them.
    pub(super) fn finish_flags(&mut self, kind: HostFlags, stored: u8) {
        for flag in single_flags(stored & kind.held()) {
            self.asm.setcc(kind.condition_of(flag), place(flag));
        }
        self.host_flags = Some((kind, self.asm.position()));
    }

    /// The guest flags that EFLAGS hold at this position.
    fn current_host_flags(&self) -> Option<HostFlags> {
        let at = self.asm.position();
        self.host_flags
            .filter(|&(_, position)| position == at)
            .map(|(kind, _)| kind)
    }

    /// Emits code that leaves EFLAGS alone, after which they hold what they did
    /// before.
    pub(super) fn keep_flags_over(&mut self, emit: impl FnOnce(&mut Self)) {
        let kind = self.current_host_flags();
        emit(self);
        if let Some(kind) = kind {
            self.host_flags = Some((kind, self.asm.position()));
        }
    }

    /// The host condition for a guest condition, from EFLAGS if they hold its
    /// flags, or from their origin or the state otherwise. Uses EAX and EDX. There is none
    /// for conditions that always hold.
    pub(super) fn host_condition(&mut self, condition: Condition) -> Option<Cond> {
        let fused = self
            .current_host_flags()
            .and_then(|kind| fused_condition(kind, condition));
        if fused.is_some() {
            return fused;
        }
        let tested = flags::read_by(condition);
        if let Some(origin) = self.flags.comparison(tested)
            && let Some(kind) = self.compare_again(&origin)
        {
            // The other flags can be those of another instruction.
            if self.flags.comparison(kind.held()) == Some(origin) {
                self.finish_flags(kind, 0);
            }
            return fused_condition(kind, condition);
        }
        self.store_missing_flags(tested);
        self.test_condition(condition)
    }

    /// Has EFLAGS hold the flags of an origin again, if it is that of a comparison. Changes
    /// no register but EDX.
    fn compare_again(&mut self, origin: &Origin) -> Option<HostFlags> {
        match *origin {
            Origin::Difference { first, second } => {
                match self.compared_operands(first, second) {
                    // Neither borrows or overflows.
                    (Rm::Reg(host), Source::Const(0)) => self.asm.test(Rm::Reg(host), host),
                    (place, source) => {
                        self.change(Arith::Cmp, place, source);
                    }
                }
                Some(HostFlags::Sub)
            }
            Origin::Test { first, second } => {
                let (place, source) = self.compared_operands(first, second);
                self.test(Source::Operand(place), source);
                Some(HostFlags::Logical)
            }
            Origin::Constant(_) | Origin::Subtracted { .. } | Origin::Bit { .. } => None,
        }
    }

    /// The operands of a comparison. One instruction cannot read both in memory, so the
    /// first is in EDX then.
    fn compared_operands(&mut self, first: u8, second: Value) -> (Rm, Source) {
        let place = self.guest(first);
        let source = self.places.source(second);
        if let (Rm::Mem { .. }, Source::Operand(Rm::Mem { .. })) = (place, source) {
            self.asm.mov(RDX, place);
            return (Rm::Reg(RDX), source);
        }
        (place, source)
    }

    /// Stores those of `flags` that are missing in memory. Changes no register but EDX, and
    /// keeps EFLAGS if they hold these flags.
    pub(super) fn store_missing_flags(&mut self, flags: u8) {
        let mut missing = flags & self.flags.missing();
        if let Some(kind) = self.current_host_flags() {
            self.finish_flags(kind, missing);
            missing &= !kind.held();
        }
        for (flags, origin) in self.flags.groups(missing) {
            if let Some(kind) = self.compare_again(&origin) {
                for flag in single_flags(flags) {
                    self.asm.setcc(kind.condition_of(flag), place(flag));
                }
                continue;
            }
            for flag in single_flags(flags) {
                self.store_flag_of(&origin, flag);
            }
        }
    }

    /// Stores a flag whose origin is not a comparison.
    fn store_flag_of(&mut self, origin: &Origin, flag: u8) {
        match *origin {
            Origin::Constant(value) => {
                self.keep_flags_over(|emitter| {
                    emitter.asm.mov_imm_8(place(flag), value.into());
                });
            }
            Origin::Subtracted { result, amount } if flag == flags::C => {
                // Nothing was borrowed if the sum with the amount fits in 32 bits.
                let complement = amount.wrapping_neg();
                self.asm
                    .arith_imm(Arith::Cmp, self.guest(result), complement);
                self.asm.setcc(Cond::Below, C);
            }
            Origin::Subtracted { result, amount } => {
                // The results that no difference in 32 bits has.
                let amount = amount as i32;
                let (limit, is_beyond) = if amount > 0 {
                    (i32::MAX - amount, Cond::Greater)
                } else {
                    (i32::MIN - amount, Cond::Less)
                };
                self.asm
                    .arith_imm(Arith::Cmp, self.guest(result), limit as u32);
                self.asm.setcc(is_beyond, V);
            }
            Origin::Bit { register, bit } => {
                self.asm.bit_test(self.guest(register), bit);
                self.asm.setcc(Cond::Below, C);
            }
            Origin::Difference { .. } | Origin::Test { .. } => {}
        }
    }

    /// Has CF be the carry of the guest, or its inverse. Uses EDX.
    pub(super) fn load_carry(&mut self, is_inverse: bool) {
        let host = match self.current_host_flags() {
            Some(HostFlags::Add) => Some(false),
            Some(HostFlags::Sub) => Some(true),
            Some(HostFlags::Logical) | None => self.carry_from_origin(),
        };
        if let Some(has_inverse) = host {
            if has_inverse != is_inverse {
                self.asm.complement_carry();
            }
            return;
        }
        self.store_missing_flags(flags::C);
        if is_inverse {
            self.asm.arith_imm_8(Arith::Cmp, C, 1);
        } else {
            // Negating 1 sets CF, negating 0 clears it.
            self.asm.zero_extend_8(RDX, C);
            self.asm.neg(Rm::Reg(RDX));
        }
    }

    /// Has CF be the carry of the guest if that has an origin which gives it directly. Tells
    /// whether it is the inverse.
    fn carry_from_origin(&mut self) -> Option<bool> {
        match self.flags.get(flags::C)? {
            Origin::Bit { register, bit } => {
                self.asm.bit_test(self.guest(register), bit);
                Some(false)
            }
            origin => self.compare_again(&origin).map(|_| true),
        }
    }
}
