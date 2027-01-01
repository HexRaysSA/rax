//! Conditional data-processing instructions without a branch.
//!
//! The host selects between two registers with one instruction, which can also add
//! 1 to the second one, negate it or invert it.

use super::asm::{Reg, Select, ZR, add_immediate, logical_immediate};
use super::{Emitter, T1};
use crate::lower::cross::arm::aarch32::region::op::{
    AluKind, Dest, Insn, Op, Operand2, ShiftKind, Value,
};
use rax_model_arm::decoder::Condition;

impl Emitter {
    /// See [`HostEmitter::cost_of_select`](super::HostEmitter::cost_of_select).
    pub(super) fn instructions_of_select(op: &Op) -> Option<u32> {
        let Op::Alu {
            kind,
            dest: Dest::Reg(_),
            rn,
            operand2,
            flags: false,
        } = *op
        else {
            return None;
        };
        let has_register = kind.is_unary() || matches!(rn, Value::Reg(_));
        if direct_source(kind, rn, operand2).is_some() {
            Some(1)
        } else if has_register && takes_one_instruction(kind, operand2) {
            Some(2)
        } else {
            None
        }
    }

    /// See [`HostEmitter::select`](super::HostEmitter::select).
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
        if let Some((op, source)) = direct_source(kind, rn, operand2) {
            self.asm.select(op, rd, rd, source, condition.invert());
            return;
        }
        // Operands use the other temporary registers.
        self.data_processing(kind, Dest::Reg(T1), rn, operand2, 0);
        self.asm.select(Select::Csel, rd, T1, rd, condition);
    }
}

/// The select whose second operand is the result of an operation, with the
/// register for it.
fn direct_source(kind: AluKind, rn: Value, operand2: Operand2) -> Option<(Select, Reg)> {
    let constant = |value| match value {
        0 => Some((Select::Csel, ZR)),
        1 => Some((Select::Csinc, ZR)),
        u32::MAX => Some((Select::Csinv, ZR)),
        _ => None,
    };
    match (kind, rn, operand2) {
        (AluKind::Mov, _, Operand2::Reg(rm)) => Some((Select::Csel, rm)),
        (AluKind::Mvn, _, Operand2::Reg(rm)) => Some((Select::Csinv, rm)),
        (AluKind::Mov, _, Operand2::Const { value, .. }) => constant(value),
        (AluKind::Mvn, _, Operand2::Const { value, .. }) => constant(!value),
        (AluKind::Add, Value::Reg(rn), Operand2::Const { value: 1, .. }) => {
            Some((Select::Csinc, rn))
        }
        (AluKind::Rsb, Value::Reg(rn), Operand2::Const { value: 0, .. }) => {
            Some((Select::Csneg, rn))
        }
        _ => None,
    }
}

/// Whether an operation with a register as its first operand takes one host
/// instruction.
fn takes_one_instruction(kind: AluKind, operand2: Operand2) -> bool {
    let is_sum = matches!(kind, AluKind::Add | AluKind::Sub);
    match operand2 {
        Operand2::Reg(_) => true,
        Operand2::Shift {
            kind: ShiftKind::Ror,
            ..
        } => kind.is_logical(),
        Operand2::Shift { amount, .. } => (is_sum || kind.is_logical()) && amount < 32,
        Operand2::Const { value, .. } if is_sum => {
            add_immediate(value).is_some() || add_immediate(value.wrapping_neg()).is_some()
        }
        Operand2::Const { value, .. } => {
            let is_field = |value| logical_immediate(value).is_some();
            match kind {
                AluKind::And | AluKind::Orr | AluKind::Eor => is_field(value),
                AluKind::Bic | AluKind::Orn => is_field(!value),
                AluKind::Mov | AluKind::Mvn => value >> 16 == 0,
                _ => value == 0,
            }
        }
        Operand2::Rrx { .. } | Operand2::ShiftReg { .. } => false,
    }
}
