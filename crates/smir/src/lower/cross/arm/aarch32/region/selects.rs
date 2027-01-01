//! Conditional instructions without a branch.
//!
//! Conditional instructions in a row share one branch around them. If the condition
//! is hard to predict, that branch costs more than some more instructions, so a
//! short row of data-processing operations has none: each of them selects
//! between its result and the old value of its destination.

use super::op::{Dest, Insn, Op, Operand2, Value};

/// How the code of an instruction follows its condition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Form {
    /// If there is a condition, a branch goes around the instruction.
    Branch,
    /// The code selects between the result and the old value.
    Select,
    /// The code runs under any condition. If the condition does not hold, the next
    /// instruction runs and overwrites the result.
    Always,
}

/// The form of the instruction at `position`. `cost` is the number of host
/// instructions for a select with the operation, or `None` if there is no short
/// one.
pub(super) fn form(insns: &[Insn], position: usize, cost: impl Fn(&Op) -> Option<u32>) -> Form {
    if insns[position].condition.is_none() {
        return Form::Branch;
    }
    if is_overwritten(insns, position) {
        return Form::Always;
    }
    let first = (1..=position)
        .rev()
        .find(|&second| !shares_branch(insns, second))
        .unwrap_or(0);
    let mut end = position + 1;
    while end < insns.len() && shares_branch(insns, end) {
        end += 1;
    }
    let mut row = (first..end).filter(|&member| !is_overwritten(insns, member));
    let mut instructions = 0;
    let mut selects = 0;
    let has_costs = row.all(|member| {
        let cost = cost(&insns[member].op);
        instructions += 1;
        selects += cost.unwrap_or(0);
        cost.is_some()
    });
    // The other form has a branch and each instruction.
    if has_costs && selects <= instructions + 1 {
        Form::Select
    } else {
        Form::Branch
    }
}

/// Whether one branch can go around the instruction at `second` and the one
/// before it.
fn shares_branch(insns: &[Insn], second: usize) -> bool {
    let previous = &insns[second - 1];
    previous.condition == insns[second].condition && previous.op.flags_written() == 0
}

/// Whether the instruction at `position` has no effect but a result that the next
/// one replaces in every case in which the condition does not hold.
fn is_overwritten(insns: &[Insn], position: usize) -> bool {
    let (Some(first), Some(second)) = (insns.get(position), insns.get(position + 1)) else {
        return false;
    };
    let (Some(condition), Some(other)) = (first.condition, second.condition) else {
        return false;
    };
    let (Some(result), Some(replacement)) = (only_result(&first.op), only_result(&second.op))
    else {
        return false;
    };
    other == condition.invert() && result == replacement && !reads(&second.op, result)
}

/// The register to which a data-processing operation writes its result, if it
/// changes nothing else.
fn only_result(op: &Op) -> Option<u8> {
    match *op {
        Op::Alu {
            dest: Dest::Reg(rd),
            flags: false,
            ..
        } => Some(rd),
        _ => None,
    }
}

/// Whether a data-processing operation depends on a register.
fn reads(op: &Op, register: u8) -> bool {
    let Op::Alu {
        kind, rn, operand2, ..
    } = *op
    else {
        return true;
    };
    let is_operand = match operand2 {
        Operand2::Const { .. } => false,
        Operand2::Reg(rm) | Operand2::Shift { rm, .. } | Operand2::Rrx { rm } => rm == register,
        Operand2::ShiftReg { rm, rs, .. } => rm == register || rs == register,
    };
    is_operand || !kind.is_unary() && rn == Value::Reg(register)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::cross::arm::aarch32::region::Block;
    use crate::lower::cross::arm::aarch32::region::tests::{a32_block, config};
    use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

    fn block(words: &[u32]) -> Block {
        a32_block(
            &config(Aarch32CoreProfile::cortex_a32_v8a32()),
            0x8000,
            words,
        )
    }

    /// Moves have a cost of 1 and other operations one of 2.
    fn forms(words: &[u32]) -> Vec<Form> {
        let block = block(words);
        let cost = |op: &Op| match op {
            Op::Alu { kind, .. } => Some(if kind.is_unary() { 1 } else { 2 }),
            _ => None,
        };
        (0..block.insns.len())
            .map(|position| form(&block.insns, position, cost))
            .collect()
    }

    #[test]
    fn short_rows_of_operations_select_their_results() {
        use Form::{Branch, Select};
        // movgt r0, #1; mvnlt r0, #0
        assert_eq!(forms(&[0xc3a0_0001, 0xb3e0_0000]), [Select, Select]);
        // addne r0, r1, r2; movne r3, r4
        assert_eq!(forms(&[0x1081_0002, 0x11a0_3004]), [Select, Select]);
        // addne r0, r1, r2; addne r3, r4, r5
        assert_eq!(forms(&[0x1081_0002, 0x1084_3005]), [Branch, Branch]);
        // ldrne r0, [r1]; movne r3, r4
        assert_eq!(forms(&[0x1591_0000, 0x11a0_3004]), [Branch, Branch]);
        // movne r3, r4; ldrne r0, [r1]
        assert_eq!(forms(&[0x11a0_3004, 0x1591_0000]), [Branch, Branch]);
        // mov r3, r4
        assert_eq!(forms(&[0xe1a0_3004]), [Branch]);
    }

    /// An instruction that sets flags ends a row, because the condition can be
    /// another one after it.
    #[test]
    fn flags_end_a_row() {
        use Form::{Branch, Select};
        // cmpne r0, #0; movne r3, r4
        let words = [0x1350_0000, 0x11a0_3004];
        let block = block(&words);
        let cost = |op: &Op| (op.flags_written() == 0).then_some(1);
        assert_eq!(form(&block.insns, 0, cost), Branch);
        assert_eq!(form(&block.insns, 1, cost), Select);
    }

    #[test]
    fn the_first_of_two_alternatives_always_runs() {
        use Form::{Always, Branch, Select};
        // moveq r0, #1; movne r0, #2
        assert_eq!(forms(&[0x03a0_0001, 0x13a0_0002]), [Always, Select]);
        // moveq r0, #1; movne r1, #2
        assert_eq!(forms(&[0x03a0_0001, 0x13a0_1002]), [Select, Select]);
        // moveq r0, #1; addne r0, r0, #2
        assert_eq!(forms(&[0x03a0_0001, 0x1280_0002]), [Select, Select]);
        // moveq r0, #1; addne r0, r1, r0, lsl #2
        assert_eq!(forms(&[0x03a0_0001, 0x1081_0100]), [Select, Select]);
        // moveq r0, #1; movgt r0, #2
        assert_eq!(forms(&[0x03a0_0001, 0xc3a0_0002]), [Select, Select]);
        // moveq r0, #1; ldrne r0, [r1], whose access can fail
        assert_eq!(forms(&[0x03a0_0001, 0x1591_0000]), [Select, Branch]);
        // ldreq r1, [r2]; moveq r0, #1; movne r0, #2
        assert_eq!(
            forms(&[0x0592_1000, 0x03a0_0001, 0x13a0_0002]),
            [Branch, Always, Select]
        );
    }
}
