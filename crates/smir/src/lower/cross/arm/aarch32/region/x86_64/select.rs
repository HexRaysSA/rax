//! Conditional data-processing instructions without a branch.
//!
//! CMOV needs the condition in EFLAGS, which most instructions change. So only moves
//! and sums that LEA computes have this form, and only if the destination has a
//! host register.

use super::super::op::{AluKind, Dest, Insn, Op, Operand2, Value};
use super::alu::Sum;
use super::asm::{RCX, Rm};
use super::{Emitter, Places};
use rax_model_arm::decoder::Condition;

/// What the destination gets if the condition holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Replacement {
    Copy(Rm),
    Constant(u32),
    Sum(Sum),
}

impl Replacement {
    fn of(places: &Places, kind: AluKind, rn: Value, operand2: Operand2) -> Option<Self> {
        match (kind, operand2) {
            (AluKind::Mov, Operand2::Reg(rm)) => Some(Replacement::Copy(places.of(rm))),
            (AluKind::Mov, Operand2::Const { value, .. }) => Some(Replacement::Constant(value)),
            (AluKind::Mvn, Operand2::Const { value, .. }) => Some(Replacement::Constant(!value)),
            _ => Sum::of(places, kind, rn, operand2).map(Replacement::Sum),
        }
    }
}

impl Emitter {
    /// See [`HostEmitter::cost_of_select`](super::HostEmitter::cost_of_select). The
    /// test of the condition does not count, since a branch needs it as well.
    pub(super) fn instructions_of_select(&self, op: &Op) -> Option<u32> {
        let Op::Alu {
            kind,
            dest: Dest::Reg(rd),
            rn,
            operand2,
            flags: false,
        } = *op
        else {
            return None;
        };
        if !matches!(self.guest(rd), Rm::Reg(_)) {
            return None;
        }
        Some(match Replacement::of(&self.places, kind, rn, operand2)? {
            Replacement::Copy(_) => 1,
            Replacement::Constant(_) | Replacement::Sum(_) => 2,
        })
    }

    /// See [`HostEmitter::select`](super::HostEmitter::select). Uses EAX and ECX.
    pub(super) fn select_result(&mut self, insn: &Insn, condition: Condition) {
        let Op::Alu {
            kind,
            dest: Dest::Reg(rd),
            rn,
            operand2,
            ..
        } = insn.op
        else {
            unreachable!("only data processing with a result has a cost");
        };
        let replacement = Replacement::of(&self.places, kind, rn, operand2);
        let (Rm::Reg(host), Some(replacement)) = (self.guest(rd), replacement) else {
            unreachable!("only moves and sums in host registers have a cost");
        };
        const COMPUTED: Rm = Rm::Reg(RCX);
        let source = match replacement {
            Replacement::Copy(source) => source,
            Replacement::Constant(value) => {
                self.keep_flags_over(|emitter| emitter.asm.mov_imm(COMPUTED, value));
                COMPUTED
            }
            Replacement::Sum(sum) => {
                self.keep_flags_over(|emitter| emitter.sum(RCX, sum));
                COMPUTED
            }
        };
        let condition = self.host_condition(condition);
        self.keep_flags_over(|emitter| match condition {
            Some(condition) => emitter.asm.cmov(condition, host, source),
            None => emitter.asm.mov(host, source),
        });
    }
}
