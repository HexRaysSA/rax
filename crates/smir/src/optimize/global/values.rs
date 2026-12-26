//! Global value numbering of general-purpose registers and status flags.
//!
//! The pass walks the blocks in reverse post-order. Before each block it knows
//! a number for the value of every architectural register and of the flags:
//! the number that all predecessors agree on, or a new one. A register that a
//! loop writes gets a new number at the head of the loop, so that a number
//! always stands for one value of the current iteration. The flags of a guest
//! without status flags get one in every block. A conditional branch adds facts
//! to the code that only one of its edges reaches.
//!
//! With these numbers the pass
//!
//! - removes an operation that writes the value its register already holds,
//! - removes a comparison that sets the flags to what they already are, if the
//!   guest has status flags,
//! - replaces an operation with a known result by a move of a constant,
//! - makes a conditional branch with a known condition unconditional.
//!
//! No rewrite changes a register or flag at any point where the interpreter
//! can take over. The numbers describe architectural registers only; a virtual
//! register is followed within its block.

use crate::hash::FastHashMap;
use crate::ir::flags::{FlagSet, FlagUpdate};
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{
    Address, Condition, ExtendOp, OpWidth, ShiftOp, SignExtend, SrcOperand, VReg,
};
use crate::ir::{SmirFunction, Terminator};
use crate::optimize::analysis::effects::OpEffects;
use crate::optimize::analysis::graph::{EntryKind, Graph, Structure};
use crate::optimize::analysis::registers::{holds_plain_value, holds_status_flags, members};
use crate::optimize::liveness::Liveness;
use crate::optimize::local::guest::{Guest, has_plain_operands};
use crate::optimize::local::is_cheap_constant;
use crate::optimize::local::transfer::scalar_result;
use crate::optimize::{OptStats, RegionContract};

use super::numbering::{Numbering, Operation, Value};

/// Facts that a lookup walks over. A deeper chain of conditional branches only
/// hides older facts.
const MAX_FACTS: usize = 32;

/// Position of a register whose value the pass does not follow.
const UNTRACKED: u32 = u32::MAX;

/// `value` equals `constant` in every block that the edge of the fact
/// dominates.
struct Fact {
    value: Value,
    constant: u64,
    parent: Option<u32>,
}

/// Values of the registers and flags at one point.
#[derive(Clone, Default)]
struct State {
    /// By position in [`Pass::tracked`].
    registers: Vec<Value>,
    flags: Value,
    /// Latest fact that holds.
    fact: Option<u32>,
}

/// Whether `kind` can change registers or flags that its metadata does not
/// list.
fn is_barrier(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::ArmPauth(..)
            | OpKind::Syscall { .. }
            | OpKind::Swi { .. }
            | OpKind::WriteSysReg { .. }
            | OpKind::Undefined { .. }
            | OpKind::Breakpoint
    )
}

struct Pass<'a> {
    numbers: Numbering,
    guest: Guest,
    liveness: &'a Liveness,
    /// Position of each architectural register with a plain value, by its
    /// number in the register table; [`UNTRACKED`] for the other registers.
    tracked: Vec<u32>,
    tracked_count: usize,
    facts: Vec<Fact>,
    /// Values that some fact mentions.
    has_facts: FastHashMap<Value, ()>,
    virtuals: FastHashMap<VReg, Value>,
}

/// Registers and flags that the blocks of a loop write.
struct LoopWrites {
    registers: Vec<bool>,
    flags: bool,
}

impl Pass<'_> {
    fn position(&self, register: VReg) -> Option<usize> {
        let number = self.liveness.table().number(register)?;
        let position = self.tracked[number as usize];
        (position != UNTRACKED).then_some(position as usize)
    }

    /// A state about which nothing is known.
    fn unknown_state(&mut self) -> State {
        State {
            registers: (0..self.tracked_count)
                .map(|_| self.numbers.unknown(64))
                .collect(),
            flags: self.numbers.unknown(64),
            fact: None,
        }
    }

    /// The constant that `value` equals at a point where `fact` holds.
    fn constant_at(&self, value: Value, fact: Option<u32>) -> Option<u64> {
        if let Some(constant) = self.numbers.constant_of(value) {
            return Some(constant);
        }
        if !self.has_facts.contains_key(&value) {
            return None;
        }
        let mut next = fact;
        for _ in 0..MAX_FACTS {
            let fact = &self.facts[next? as usize];
            if fact.value == value {
                return Some(fact.constant);
            }
            next = fact.parent;
        }
        None
    }

    /// `value`, or the constant that it equals where `state` holds.
    fn resolve(&mut self, value: Value, state: &State) -> Value {
        match self.constant_at(value, state.fact) {
            Some(constant) => self.numbers.constant(constant),
            None => value,
        }
    }

    fn read(&mut self, register: VReg, state: &State) -> Value {
        let value = match register {
            VReg::Imm(constant) => return self.numbers.constant(constant as u64),
            VReg::Virtual(_) => match self.virtuals.get(&register) {
                Some(&value) => value,
                None => {
                    let value = self.numbers.unknown(64);
                    self.virtuals.insert(register, value);
                    value
                }
            },
            VReg::Arch(_) => match self.position(register) {
                Some(position) => state.registers[position],
                None => return self.numbers.unknown(64),
            },
        };
        self.resolve(value, state)
    }

    fn write(&mut self, register: VReg, value: Value, state: &mut State) {
        if matches!(register, VReg::Virtual(_)) {
            self.virtuals.insert(register, value);
        } else if let Some(position) = self.position(register) {
            state.registers[position] = value;
        }
    }

    /// Account for a write to `register` in the registers that share its
    /// storage.
    fn forget_other_names(&mut self, register: VReg, state: &mut State) {
        let table = self.liveness.table();
        let Some(number) = table.number(register) else {
            return;
        };
        for name in table.other_names(number) {
            let position = self.tracked[name as usize];
            if position != UNTRACKED {
                state.registers[position as usize] = self.numbers.unknown(64);
            }
            if holds_status_flags(table.register(name)) {
                state.flags = self.numbers.unknown(64);
            }
        }
    }

    /// Value of `operand` as an operation of `width` reads it.
    fn operand(&mut self, operand: &SrcOperand, width: OpWidth, state: &State) -> Option<Value> {
        let value = match operand {
            SrcOperand::Reg(register) => self.read(*register, state),
            SrcOperand::Imm(constant) | SrcOperand::Imm64(constant) => {
                self.numbers.constant(*constant as u64)
            }
            SrcOperand::Shifted { reg, shift, amount } => {
                let bits = width.bits();
                if !matches!(width, OpWidth::W32 | OpWidth::W64) || u32::from(*amount) >= bits {
                    return None;
                }
                let operation = match shift {
                    ShiftOp::Lsl => Operation::Shl,
                    ShiftOp::Lsr => Operation::Shr,
                    ShiftOp::Asr => Operation::Sar,
                    ShiftOp::Ror => Operation::Ror,
                    ShiftOp::Rrx => return None,
                };
                let value = self.read(*reg, state);
                let amount = self.numbers.constant(u64::from(*amount));
                self.numbers.apply(operation, width, value, amount)
            }
            SrcOperand::Extended { reg, extend, shift } => {
                let value = self.read(*reg, state);
                let extended = match extend {
                    ExtendOp::Uxtb => self.numbers.zero_extend(value, 8),
                    ExtendOp::Uxth => self.numbers.zero_extend(value, 16),
                    ExtendOp::Uxtw => self.numbers.zero_extend(value, 32),
                    ExtendOp::Sxtb => self.numbers.sign_extend(value, 8),
                    ExtendOp::Sxth => self.numbers.sign_extend(value, 16),
                    ExtendOp::Sxtw => self.numbers.sign_extend(value, 32),
                    ExtendOp::Uxtx | ExtendOp::Sxtx => value,
                };
                let amount = self.numbers.constant(u64::from(*shift));
                self.numbers
                    .apply(Operation::Shl, OpWidth::W64, extended, amount)
            }
        };
        Some(value)
    }

    fn address(&mut self, address: &Address, state: &State) -> Option<Value> {
        let sum = |pass: &mut Self, base: Value, offset: i64| {
            let offset = pass.numbers.constant(offset as u64);
            pass.numbers
                .apply(Operation::Add, OpWidth::W64, base, offset)
        };
        match address {
            Address::Direct(base) => Some(self.read(*base, state)),
            Address::BaseOffset { base, offset, .. } => {
                let base = self.read(*base, state);
                Some(sum(self, base, *offset))
            }
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => {
                let index = self.read(*index, state);
                let scale = self.numbers.constant(u64::from(*scale));
                let mut value = self
                    .numbers
                    .apply(Operation::Mul, OpWidth::W64, index, scale);
                if let Some(base) = base {
                    let base = self.read(*base, state);
                    value = self
                        .numbers
                        .apply(Operation::Add, OpWidth::W64, value, base);
                }
                Some(sum(self, value, i64::from(*disp)))
            }
            Address::PcRel {
                offset,
                base: Some(base),
                ..
            } => Some(self.numbers.constant(base.wrapping_add(*offset as u64))),
            Address::Absolute(address) => Some(self.numbers.constant(*address)),
            _ => None,
        }
    }

    fn shift(
        &mut self,
        operation: Operation,
        src: VReg,
        amount: &SrcOperand,
        width: OpWidth,
        state: &State,
    ) -> Option<Value> {
        let value = self.read(src, state);
        let amount = self.operand(amount, OpWidth::W64, state)?;
        let amount = self.numbers.constant_of(amount)?;
        let count = self.guest.shift_count(amount, width)?;
        let count = self.numbers.constant(u64::from(count));
        Some(self.numbers.apply(operation, width, value, count))
    }

    /// The low result bits of `kind`, when a rule describes them.
    fn result(&mut self, kind: &OpKind, state: &State) -> Option<Value> {
        let binary = match kind {
            OpKind::Add {
                src1, src2, width, ..
            } => Some((Operation::Add, src1, src2, width)),
            OpKind::Sub {
                src1, src2, width, ..
            } => Some((Operation::Sub, src1, src2, width)),
            OpKind::And {
                src1, src2, width, ..
            } => Some((Operation::And, src1, src2, width)),
            OpKind::Or {
                src1, src2, width, ..
            } => Some((Operation::Or, src1, src2, width)),
            OpKind::Xor {
                src1, src2, width, ..
            } => Some((Operation::Xor, src1, src2, width)),
            // Both products have the same low half.
            OpKind::MulU {
                src1, src2, width, ..
            }
            | OpKind::MulS {
                src1, src2, width, ..
            } => Some((Operation::Mul, src1, src2, width)),
            _ => None,
        };
        if let Some((operation, src1, src2, width)) = binary {
            let left = self.read(*src1, state);
            let right = self.operand(src2, *width, state)?;
            return Some(self.numbers.apply(operation, *width, left, right));
        }
        let value = match kind {
            OpKind::Mov { src, width, .. } => self.operand(src, *width, state)?,
            OpKind::AndNot {
                src1, src2, width, ..
            } => {
                let left = self.read(*src1, state);
                let right = self.operand(src2, *width, state)?;
                let mask = self.numbers.constant(width.mask());
                let right = self.numbers.apply(Operation::Xor, *width, right, mask);
                self.numbers.apply(Operation::And, *width, left, right)
            }
            OpKind::Not { src, width, .. } => {
                let value = self.read(*src, state);
                let mask = self.numbers.constant(width.mask());
                self.numbers.apply(Operation::Xor, *width, value, mask)
            }
            OpKind::Neg { src, width, .. } => {
                let value = self.read(*src, state);
                let zero = self.numbers.constant(0);
                self.numbers.apply(Operation::Sub, *width, zero, value)
            }
            OpKind::Inc { src, width, .. } | OpKind::Dec { src, width, .. } => {
                let step = if matches!(kind, OpKind::Inc { .. }) {
                    1
                } else {
                    u64::MAX
                };
                let value = self.read(*src, state);
                let step = self.numbers.constant(step);
                self.numbers.apply(Operation::Add, *width, value, step)
            }
            OpKind::Shl {
                src, amount, width, ..
            } => self.shift(Operation::Shl, *src, amount, *width, state)?,
            OpKind::Shr {
                src, amount, width, ..
            } => self.shift(Operation::Shr, *src, amount, *width, state)?,
            OpKind::Sar {
                src, amount, width, ..
            } => self.shift(Operation::Sar, *src, amount, *width, state)?,
            OpKind::ZeroExtend {
                src, from_width, ..
            } => {
                let value = self.read(*src, state);
                self.numbers.zero_extend(value, from_width.bits())
            }
            OpKind::SignExtend {
                src, from_width, ..
            } => {
                let value = self.read(*src, state);
                self.numbers.sign_extend(value, from_width.bits())
            }
            OpKind::Truncate { src, to_width, .. } => {
                let value = self.read(*src, state);
                self.numbers.zero_extend(value, to_width.bits())
            }
            OpKind::Bfx {
                src,
                lsb,
                width_bits,
                sign_extend,
                ..
            } => {
                let bits = u32::from(*width_bits);
                if bits == 0 || bits + u32::from(*lsb) > 64 {
                    return None;
                }
                let value = self.read(*src, state);
                let lsb = self.numbers.constant(u64::from(*lsb));
                let field = self.numbers.apply(Operation::Shr, OpWidth::W64, value, lsb);
                if *sign_extend {
                    self.numbers.sign_extend(field, bits)
                } else {
                    self.numbers.zero_extend(field, bits)
                }
            }
            OpKind::Lea { addr, .. } | OpKind::X86Lea { addr, .. } => self.address(addr, state)?,
            OpKind::TestCondition { cond, .. } | OpKind::SetCC { cond, .. } => {
                self.condition(*cond, state)
            }
            OpKind::Select {
                cond,
                src_true,
                src_false,
                width,
                ..
            } => {
                let selected = self.read(*cond, state);
                let when_true = self.read(*src_true, state);
                let when_false = self.read(*src_false, state);
                let when_true = self.numbers.zero_extend(when_true, width.bits());
                let when_false = self.numbers.zero_extend(when_false, width.bits());
                match self.numbers.constant_of(selected) {
                    Some(0) => when_false,
                    Some(_) => when_true,
                    None if when_true == when_false => when_true,
                    None => return None,
                }
            }
            _ => return None,
        };
        Some(value)
    }

    fn condition(&mut self, condition: Condition, state: &State) -> Value {
        let value = self.numbers.condition(state.flags, condition);
        self.resolve(value, state)
    }

    /// Number of the flags after `kind`, or `None` when no rule describes them.
    fn flags_after(&mut self, kind: &OpKind, state: &mut State) -> Option<Value> {
        // A comparison that led here has its number from before its outcome was
        // known. The same one again has to receive that number, too.
        let fact = state.fact.take();
        let general = self.compared_flags(kind, state);
        state.fact = fact;
        if fact.is_none() || general == Some(state.flags) {
            return general;
        }
        self.compared_flags(kind, state)
    }

    fn compared_flags(&mut self, kind: &OpKind, state: &State) -> Option<Value> {
        match kind {
            OpKind::Cmp { src1, src2, width }
            | OpKind::Sub {
                src1,
                src2,
                width,
                flags: FlagUpdate::All,
                ..
            } => {
                let left = self.read(*src1, state);
                let right = self.operand(src2, *width, state)?;
                Some(self.numbers.compare(*width, left, right))
            }
            OpKind::Test { src1, src2, width }
            | OpKind::And {
                src1,
                src2,
                width,
                flags: FlagUpdate::All,
                ..
            } => {
                let left = self.read(*src1, state);
                let right = self.operand(src2, *width, state)?;
                let result = self.numbers.apply(Operation::And, *width, left, right);
                Some(self.numbers.test(*width, result))
            }
            _ => None,
        }
    }

    /// Advance `state` over `op`, and rewrite `op` when its effect is known.
    /// Returns whether `op` changed.
    fn operation(
        &mut self,
        op: &mut SmirOp,
        effect: &OpEffects,
        state: &mut State,
        stats: &mut OptStats,
    ) -> bool {
        if is_barrier(&op.kind) {
            let fact = state.fact;
            *state = self.unknown_state();
            state.fact = fact;
            self.virtuals.clear();
            return false;
        }
        let plain = has_plain_operands(op);
        let flags = if effect.flags_written.is_empty() {
            None
        } else {
            let known = plain.then(|| self.flags_after(&op.kind, state)).flatten();
            Some(known.unwrap_or_else(|| self.numbers.unknown(64)))
        };
        // A guest without status flags compares in front of every reader. Its
        // lowerers fuse the two, and have to keep the operands of a comparison
        // in memory when a reader further down uses it as well.
        if flags == Some(state.flags)
            && self.guest.has_status_flags()
            && matches!(op.kind, OpKind::Cmp { .. } | OpKind::Test { .. })
            && !reads_virtual_register(&op.kind)
        {
            op.kind = OpKind::Nop;
            op.x86_hint = None;
            stats.redundant_ops_eliminated += 1;
            return true;
        }

        let scalar = scalar_result(&op.kind).filter(|(dst, _)| holds_plain_value(*dst));
        let Some((dst, width)) = scalar else {
            for dst in op.kind.dests() {
                self.forget_other_names(dst, state);
                let value = self.loaded_value(&op.kind);
                self.write(dst, value, state);
                if holds_status_flags(dst) {
                    state.flags = self.numbers.unknown(64);
                }
            }
            if let Some(flags) = flags {
                state.flags = flags;
            }
            return false;
        };

        let result = if plain && matches!(width, OpWidth::W32 | OpWidth::W64) {
            self.result(&op.kind, state)
                .map(|value| self.numbers.zero_extend(value, width.bits()))
        } else {
            None
        };
        let changed = match result {
            Some(value) if effect.flags_written.is_empty() => {
                self.rewrite(op, dst, width, value, state, stats)
            }
            _ => false,
        };
        let value = result.unwrap_or_else(|| {
            let bits = if width == OpWidth::W32 { 32 } else { 64 };
            self.numbers.unknown(bits)
        });
        self.write(dst, value, state);
        if let Some(flags) = flags {
            state.flags = flags;
        }
        changed
    }

    /// A new value for a destination of `kind`, whose result has no rule.
    fn loaded_value(&mut self, kind: &OpKind) -> Value {
        let bits = match kind {
            OpKind::Load {
                width,
                sign: SignExtend::Zero,
                ..
            } if self.guest != Guest::X86 || width.bytes() >= 4 => width.bytes() * 8,
            _ => 64,
        };
        self.numbers.unknown(bits)
    }

    /// Replace `op`, which writes `value` to `dst`, by something simpler.
    fn rewrite(
        &mut self,
        op: &mut SmirOp,
        dst: VReg,
        width: OpWidth,
        value: Value,
        state: &State,
        stats: &mut OptStats,
    ) -> bool {
        if !self.guest.admits(&op.kind) {
            return false;
        }
        if let Some(position) = self.position(dst) {
            let current = self.resolve(state.registers[position], state);
            if current == value {
                op.kind = OpKind::Nop;
                op.x86_hint = None;
                stats.redundant_ops_eliminated += 1;
                return true;
            }
        }
        let Some(constant) = self.numbers.constant_of(value) else {
            return false;
        };
        if matches!(
            op.kind,
            OpKind::Mov {
                src: SrcOperand::Imm(_) | SrcOperand::Imm64(_),
                ..
            }
        ) || !is_cheap_constant(self.guest, constant, width)
        {
            return false;
        }
        let kind = OpKind::Mov {
            dst,
            src: SrcOperand::Imm(constant as i64),
            width,
        };
        if !self.guest.accepts_result(&kind) {
            return false;
        }
        op.kind = kind;
        op.x86_hint = None;
        stats.constants_propagated += 1;
        true
    }

    /// Add what the edge that is taken when `condition` equals `outcome` tells
    /// about the values.
    fn learn(&mut self, condition: Value, outcome: bool, parent: Option<u32>) -> Option<u32> {
        let mut fact = parent;
        let mut add = |pass: &mut Self, value: Value, constant: u64| {
            if pass.numbers.constant_of(value).is_none() {
                pass.facts.push(Fact {
                    value,
                    constant,
                    parent: fact,
                });
                pass.has_facts.insert(value, ());
                fact = Some(pass.facts.len() as u32 - 1);
            }
        };
        let (mut value, mut outcome) = (condition, outcome);
        loop {
            let expression = self.numbers.expression_of(value);
            let is_truth_value = expression.is_some_and(|expression| {
                matches!(
                    expression.operation,
                    Operation::Equal | Operation::Below | Operation::Less | Operation::Holds(_)
                )
            });
            if is_truth_value || !outcome {
                add(self, value, u64::from(outcome));
            }
            let Some(expression) = expression else {
                break;
            };
            let right = self.numbers.constant_of(expression.right);
            match expression.operation {
                // The opposite of a truth value.
                Operation::Xor if right == Some(1) && self.is_truth(expression.left) => {
                    if outcome {
                        add(self, value, 1);
                    }
                    value = expression.left;
                    outcome = !outcome;
                }
                Operation::Equal if outcome => {
                    if let Some(constant) = right {
                        add(self, expression.left, constant);
                    }
                    break;
                }
                _ => break,
            }
        }
        fact
    }

    fn is_truth(&self, value: Value) -> bool {
        self.numbers.expression_of(value).is_some_and(|expression| {
            matches!(
                expression.operation,
                Operation::Equal | Operation::Below | Operation::Less | Operation::Holds(_)
            )
        })
    }
}

fn reads_virtual_register(kind: &OpKind) -> bool {
    kind.source_vregs()
        .iter()
        .any(|source| matches!(source, VReg::Virtual(_)))
}

/// Blocks and edges of a function, as the walk sees them.
struct Region<'a> {
    graph: &'a Graph,
    structure: Structure,
    entry: usize,
    /// Every block may be entered from outside.
    open: bool,
    /// Blocks after which nothing is known: control leaves the function and
    /// comes back, or something else than the operations runs in their place.
    opaque: Vec<bool>,
}

/// What the walk found at the end of a block.
#[derive(Clone, Default)]
struct Exit {
    state: Option<State>,
    /// Condition of a conditional branch that is not decided.
    condition: Option<Value>,
    /// Latest fact that holds at the start of the block.
    entry_fact: Option<u32>,
}

/// Number the values of `function` and simplify it. Returns the positions of
/// the blocks that changed.
///
/// `graph` and `liveness` describe `function`. The walk costs O(B * R + N),
/// where R is the number of architectural registers in use, plus the size of
/// every loop.
pub(in crate::optimize) fn simplify_values(
    function: &mut SmirFunction,
    graph: &Graph,
    liveness: &Liveness,
    contract: &RegionContract<'_>,
    stats: &mut OptStats,
) -> Vec<usize> {
    let guest = Guest::of(function);
    // In a Hexagon packet, a read does not see the writes before it.
    if matches!(guest, Guest::Hexagon | Guest::Unknown) {
        return Vec::new();
    }
    let Some(entry) = graph.position(function.entry) else {
        return Vec::new();
    };
    let table = liveness.table();
    let mut tracked = vec![UNTRACKED; table.len()];
    let mut tracked_count = 0;
    for number in members(liveness.architectural()) {
        if holds_plain_value(table.register(number)) {
            tracked[number as usize] = tracked_count;
            tracked_count += 1;
        }
    }
    let mut pass = Pass {
        numbers: Numbering::default(),
        guest,
        liveness,
        tracked,
        tracked_count: tracked_count as usize,
        facts: Vec::new(),
        has_facts: FastHashMap::default(),
        virtuals: FastHashMap::default(),
    };

    let region = Region {
        graph,
        structure: Structure::new(graph, entry),
        entry,
        // An eBPF host call returns to the block after it.
        open: !contract.single_entry || guest == Guest::Ebpf,
        opaque: function
            .blocks
            .iter()
            .map(|block| {
                contract.is_callout(block.id)
                    || !matches!(
                        block.terminator,
                        Terminator::Branch { .. }
                            | Terminator::CondBranch { .. }
                            | Terminator::Switch { .. }
                    )
            })
            .collect(),
    };
    // The retirement check of the x86 region compiler compares the branches
    // with the original instructions.
    let folds_branches = function.x86_instruction_bytes.is_empty();
    let mut exits = vec![Exit::default(); graph.len()];
    let mut changed = Vec::new();
    for &block in &region.structure.order[..region.structure.reachable] {
        let index = block as usize;
        let mut state = pass.entry_state(function, &region, index, &exits);
        exits[index].entry_fact = state.fact;
        if contract.is_callout(function.blocks[index].id) {
            exits[index].state = Some(pass.unknown_state());
            continue;
        }
        pass.virtuals.clear();
        let body = &mut function.blocks[index];
        let effects = liveness.effects(index);
        let mut block_changed = false;
        for (op, effect) in body.ops.iter_mut().zip(effects.ops()) {
            block_changed |= pass.operation(op, effect, &mut state, stats);
        }
        if let Terminator::CondBranch {
            cond,
            true_target,
            false_target,
        } = body.terminator
        {
            let condition = pass.read(cond, &state);
            match pass.numbers.constant_of(condition) {
                Some(constant) if folds_branches => {
                    let target = if constant != 0 {
                        true_target
                    } else {
                        false_target
                    };
                    body.set_terminator(Terminator::Branch { target });
                    stats.branches_folded += 1;
                    block_changed = true;
                }
                Some(_) => {}
                None => exits[index].condition = Some(condition),
            }
        }
        if region.opaque[index] {
            state = pass.unknown_state();
        }
        if block_changed {
            changed.push(index);
        }
        exits[index].state = Some(state);
    }
    changed
}

impl Pass<'_> {
    /// State before the block at `index`.
    fn entry_state(
        &mut self,
        function: &SmirFunction,
        region: &Region<'_>,
        index: usize,
        exits: &[Exit],
    ) -> State {
        let Region {
            graph, structure, ..
        } = region;
        let kind = structure.entry_kind(index);
        if region.open || index == region.entry || kind == EntryKind::Irreducible {
            return self.unknown_state();
        }
        let mut earlier = graph
            .predecessors(index)
            .iter()
            .map(|&block| block as usize)
            .filter(|&block| structure.is_reachable(block) && structure.precedes(block, index));
        let Some(first) = earlier.next() else {
            return self.unknown_state();
        };
        let Some(mut state) = exits[first].state.clone() else {
            return self.unknown_state();
        };
        for other in earlier {
            let Some(out) = &exits[other].state else {
                return self.unknown_state();
            };
            for (value, &found) in state.registers.iter_mut().zip(&out.registers) {
                if *value != found {
                    *value = self.numbers.unknown(64);
                }
            }
            if state.flags != out.flags {
                state.flags = self.numbers.unknown(64);
            }
        }
        if kind == EntryKind::LoopHead {
            let writes = self.loop_writes(function, region, index);
            for (value, &written) in state.registers.iter_mut().zip(&writes.registers) {
                if written {
                    *value = self.numbers.unknown(64);
                }
            }
            if writes.flags {
                state.flags = self.numbers.unknown(64);
            }
        }
        if !self.guest.has_status_flags() {
            // The lowerers of such a guest keep a comparison for its readers in
            // the same block only.
            state.flags = self.numbers.unknown(64);
        }
        state.fact = if graph.predecessors(index).len() == 1 {
            let parent = exits[first].entry_fact;
            match (exits[first].condition, &function.blocks[first].terminator) {
                (Some(condition), Terminator::CondBranch { true_target, .. }) => {
                    let taken = *true_target == function.blocks[index].id;
                    self.learn(condition, taken, parent)
                }
                _ => parent,
            }
        } else {
            exits[structure.immediate_dominator(index)].entry_fact
        };
        state
    }

    /// Registers and flags that the loop with head `head` writes.
    fn loop_writes(&self, function: &SmirFunction, region: &Region<'_>, head: usize) -> LoopWrites {
        let everything = || LoopWrites {
            registers: vec![true; self.tracked_count],
            flags: true,
        };
        let table = self.liveness.table();
        let mut writes = LoopWrites {
            registers: vec![false; self.tracked_count],
            flags: false,
        };
        for block in region.structure.loop_body(region.graph, head) {
            let block = block as usize;
            if region.opaque[block] {
                return everything();
            }
            let effects = self.liveness.effects(block);
            for (op, effect) in function.blocks[block].ops.iter().zip(effects.ops()) {
                if is_barrier(&op.kind) {
                    return everything();
                }
                for &destination in effects.destinations(effect) {
                    for number in table.other_names(destination).chain([destination]) {
                        let position = self.tracked[number as usize];
                        if position != UNTRACKED {
                            writes.registers[position as usize] = true;
                        }
                        writes.flags |= holds_status_flags(table.register(number));
                    }
                }
                writes.flags |= !effect.flags_written.is_empty();
            }
        }
        writes
    }
}
