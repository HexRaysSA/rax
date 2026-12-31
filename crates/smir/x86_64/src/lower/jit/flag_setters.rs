//! Instructions whose status flags can be computed again.
//!
//! A probe changes the flags of the host. To save those of the guest with LAHF
//! and SETO costs more than most guest instructions. As long as the operands or
//! the result of the instruction that has set the flags are in their registers,
//! there are two better ways:
//!
//! - The code repeats the instruction where it needs the flags in the host.
//! - The slot of the flags has a recipe: the kind of the instruction, and its
//!   operands in two other words of the frame. Code that wants to read the slot
//!   calls the routine of the entry trampoline that replaces the recipe with the
//!   flags (see `abi/x86_64/chain_link.rs` in `rax-smir`). Most recipes are never
//!   read, because the next region replaces the flags.

use super::super::{X86_64Lowerer, X86Cond, X86Emitter};
use super::compact::resident;
use super::flag_places::{FlagUse, probed_flags};
use crate::X86_STATE_PTR_AT_RBP;
use crate::regalloc::PhysReg;
use rax_smir::abi::x86_64::{
    X86_LINK_FLAGS_AT_RBP, X86_LINK_FLAGS_KIND, X86_LINK_OPERANDS_AT_RBP, X86_LINK_SETTLE_AT_RBP,
    X86FlagRecipe,
};
use rax_smir::hash::FastHashMap;
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{OpKind, SmirOp, X86AluEncoding, X86OpHint};
use rax_smir::ir::types::{ArchReg, BlockId, DispSize, OpWidth, SrcOperand, VReg};
use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};

const RSP: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Operation {
    /// Difference of the register and the second operand.
    Compare,
    /// Their logical product.
    Test,
    /// The register has the result of a logical operation.
    Logic,
    /// The register has the sum of its old value and the second operand.
    Add,
    /// The same for the difference.
    Subtract,
    /// The register has the result of a shift by at least one bit.
    Shift,
    /// The register has the result of INC or DEC, which keep CF.
    Increment,
    Decrement,
}

/// Operand of an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Operand {
    None,
    /// Number of a guest register.
    Register(u8),
    /// Sign-extended from the width of the instruction.
    Immediate(i32),
    /// The value that the instruction has loaded. The word of the frame for this
    /// operand of a recipe has it.
    Element,
}

/// An instruction that has replaced the status flags, with the registers that
/// still have its operands or its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct FlagSetter {
    operation: Operation,
    /// The first operand, or the result: a register or the element.
    first: Operand,
    /// What later instructions have added to the register.
    moved: i32,
    second: Operand,
    width: OpWidth,
}

/// For each block, the instruction that has set the flags in front of it and
/// behind it.
#[derive(Default)]
pub(in super::super) struct FlagSetters {
    before: FastHashMap<BlockId, FlagSetter>,
    behind: FastHashMap<BlockId, FlagSetter>,
}

/// Place of the value of an operand in the code.
#[derive(Clone, Copy)]
enum Source {
    Host(PhysReg),
    /// Displacement from a register.
    Memory(PhysReg, i32),
    Immediate(i32),
}

/// Registers that a region has lent to its probes, for an instruction that sets
/// the flags again.
#[derive(Clone, Copy)]
struct Lent {
    /// It has no value in front of a probe, behind it and in the code of a miss.
    scratch: PhysReg,
    /// The state pointer.
    state: Option<PhysReg>,
}

/// State of the flags in front of a block during the analysis.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reached {
    Not,
    With(Option<FlagSetter>),
}

fn gpr_index(register: VReg) -> Option<u8> {
    match register {
        VReg::Arch(ArchReg::X86(register)) => register.gpr_index(),
        _ => None,
    }
}

/// The value with the sign of its lowest `width` bits, if 32 bits have it.
fn signed_immediate(value: i64, width: OpWidth) -> Option<i32> {
    let above = 64 - width.bits();
    i32::try_from(value << above >> above).ok()
}

impl Operand {
    /// `element` is the register for a value from memory that the frame keeps.
    fn of_register(register: VReg, element: Option<VReg>) -> Option<Self> {
        if element == Some(register) {
            return Some(Self::Element);
        }
        gpr_index(register).map(Self::Register)
    }

    fn of(operand: &SrcOperand, width: OpWidth, element: Option<VReg>) -> Option<Self> {
        match operand {
            SrcOperand::Reg(register) => Self::of_register(*register, element),
            _ => signed_immediate(operand.as_imm()?, width).map(Self::Immediate),
        }
    }
}

impl FlagSetter {
    /// The operation, if it replaces the flags and leaves what they depend on.
    /// `element` is as in [`Operand::of_register`].
    fn of(op: &SmirOp, element: Option<VReg>) -> Option<Self> {
        if !matches!(op.x86_hint, None | Some(X86OpHint::AluEncoding(_))) {
            return None;
        }
        let setter = |operation, register: VReg, second, width| {
            Some(Self {
                operation,
                first: Operand::of_register(register, element)?,
                moved: 0,
                second,
                width,
            })
        };
        match &op.kind {
            OpKind::Cmp { src1, src2, width } => {
                let second = Operand::of(src2, *width, element)?;
                setter(Operation::Compare, *src1, second, *width)
            }
            OpKind::Test { src1, src2, width } if *src2 == SrcOperand::Reg(*src1) => {
                setter(Operation::Logic, *src1, Operand::None, *width)
            }
            OpKind::Test { src1, src2, width } => {
                let second = Operand::of(src2, *width, element)?;
                setter(Operation::Test, *src1, second, *width)
            }
            OpKind::And {
                dst,
                width,
                flags: FlagUpdate::All,
                ..
            }
            | OpKind::Or {
                dst,
                width,
                flags: FlagUpdate::All,
                ..
            }
            | OpKind::Xor {
                dst,
                width,
                flags: FlagUpdate::All,
                ..
            } => setter(Operation::Logic, *dst, Operand::None, *width),
            // A difference of a register and itself has the flags of 0.
            OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags: FlagUpdate::All,
            } if *src2 == SrcOperand::Reg(*src1) => {
                setter(Operation::Logic, *dst, Operand::None, *width)
            }
            OpKind::Add {
                dst,
                src1,
                src2,
                width,
                flags: FlagUpdate::All,
            }
            | OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags: FlagUpdate::All,
            } => {
                let is_sum = matches!(op.kind, OpKind::Add { .. });
                let second = if is_sum && Some(*src1) == element {
                    Operand::Element
                } else {
                    Operand::of(src2, *width, element)?
                };
                if second == Operand::Register(gpr_index(*dst)?) {
                    return None;
                }
                let operation = if is_sum {
                    Operation::Add
                } else {
                    Operation::Subtract
                };
                setter(operation, *dst, second, *width)
            }
            OpKind::Shl {
                dst,
                amount,
                width,
                flags: FlagUpdate::All,
                ..
            }
            | OpKind::Shr {
                dst,
                amount,
                width,
                flags: FlagUpdate::All,
                ..
            }
            | OpKind::Sar {
                dst,
                amount,
                width,
                flags: FlagUpdate::All,
                ..
            } => {
                let mask = if *width == OpWidth::W64 { 63 } else { 31 };
                (amount.as_imm()? & mask != 0)
                    .then(|| setter(Operation::Shift, *dst, Operand::None, *width))
                    .flatten()
            }
            OpKind::Inc {
                dst, width, flags, ..
            } if *flags != FlagUpdate::None => {
                setter(Operation::Increment, *dst, Operand::Immediate(1), *width)
            }
            OpKind::Dec {
                dst, width, flags, ..
            } if *flags != FlagUpdate::None => {
                setter(Operation::Decrement, *dst, Operand::Immediate(1), *width)
            }
            _ => None,
        }
    }

    /// What the operation leaves of the instruction that has set the flags in
    /// front of it.
    fn behind(before: Option<Self>, op: &SmirOp, element: Option<VReg>) -> Option<Self> {
        if let Some(setter) = Self::of(op, element) {
            return Some(setter);
        }
        let mut setter = before?;
        let reads_flags = matches!(
            op.kind,
            OpKind::TestCondition { .. } | OpKind::SetCC { .. } | OpKind::CMove { .. }
        );
        let ignores_flags = matches!(
            FlagUse::of_operation(&op.kind),
            FlagUse::None | FlagUse::Access
        );
        if !reads_flags && !ignores_flags {
            return None;
        }
        for register in op.kind.dests().into_iter().filter_map(gpr_index) {
            if setter.second == Operand::Register(register) {
                return None;
            }
            if setter.first == Operand::Register(register) {
                let change = register_change(&op.kind)?;
                setter.moved = setter.moved.checked_add(change)?;
                // A displacement has to take it back.
                setter.moved.checked_neg()?;
            }
        }
        Some(setter)
    }

    /// Whether the instruction keeps CF.
    pub(in super::super) fn keeps_carry(&self) -> bool {
        matches!(self.operation, Operation::Increment | Operation::Decrement)
    }

    /// Whether the host can set all of the flags again with the registers of
    /// `lent`, if CF has kept its value where the instruction keeps it.
    fn is_repeatable(&self, lent: Lent) -> bool {
        let needs_state = match self.second {
            Operand::Register(register) => resident(register).is_none(),
            _ => false,
        };
        self.operation != Operation::Shift && (!needs_state || lent.state.is_some())
    }

    /// The same without another register. Those of the instruction have the same
    /// values behind that.
    fn is_repeatable_in_place(&self) -> bool {
        let is_resident = |operand| match operand {
            Operand::Register(register) => resident(register).is_some(),
            Operand::Immediate(_) | Operand::None => true,
            Operand::Element => false,
        };
        let has_operands = is_resident(self.first) && is_resident(self.second);
        let can_repeat = match self.operation {
            Operation::Compare | Operation::Test | Operation::Logic => true,
            // A narrow operation keeps the upper bits, but LEA does not.
            Operation::Add | Operation::Subtract | Operation::Increment | Operation::Decrement => {
                matches!(self.width, OpWidth::W32 | OpWidth::W64)
            }
            Operation::Shift => false,
        };
        has_operands && can_repeat && self.moved == 0
    }

    /// Kind of the recipe, and its immediate operand.
    fn recipe(&self) -> (u8, i16) {
        let kind = match self.operation {
            Operation::Compare => X86FlagRecipe::SUBTRACTS,
            Operation::Test => X86FlagRecipe::AND,
            Operation::Logic => X86FlagRecipe::SINGLE,
            Operation::Add => X86FlagRecipe::RESULT,
            Operation::Subtract => X86FlagRecipe::RESULT | X86FlagRecipe::SUBTRACTS,
            Operation::Shift => {
                X86FlagRecipe::SINGLE | X86FlagRecipe::CARRY | X86FlagRecipe::OVERFLOW
            }
            Operation::Increment => X86FlagRecipe::RESULT | X86FlagRecipe::CARRY,
            Operation::Decrement => {
                X86FlagRecipe::RESULT | X86FlagRecipe::SUBTRACTS | X86FlagRecipe::CARRY
            }
        };
        match self.second {
            Operand::Immediate(value) if i16::try_from(value).is_ok() => {
                (kind | X86FlagRecipe::IMMEDIATE, value as i16)
            }
            _ => (kind, 0),
        }
    }
}

/// The constant that the operation adds to its only result.
fn register_change(kind: &OpKind) -> Option<i32> {
    match kind {
        OpKind::Add {
            dst,
            src1,
            src2,
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        } if dst == src1 => i32::try_from(src2.as_imm()?).ok(),
        OpKind::Sub {
            dst,
            src1,
            src2,
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        } if dst == src1 => i32::try_from(src2.as_imm()?).ok()?.checked_neg(),
        _ => None,
    }
}

impl FlagSetters {
    pub(in super::super) fn before(&self, block: BlockId) -> Option<FlagSetter> {
        self.before.get(&block).copied()
    }

    pub(in super::super) fn behind(&self, block: BlockId) -> Option<FlagSetter> {
        self.behind.get(&block).copied()
    }

    /// Word of the frame for the value that the only instruction of the block has
    /// loaded, if the flags behind it depend on that.
    fn element_word(&self, block: BlockId) -> Option<i32> {
        let setter = self.behind.get(&block)?;
        let operands = [setter.first, setter.second];
        let index = operands.iter().position(|&o| o == Operand::Element)?;
        Some(X86_LINK_OPERANDS_AT_RBP[index])
    }

    /// Follow the flags through the function. No block that `is_opaque` leaves a
    /// known instruction, and the flags in front of an `entry` are not known.
    /// `element` is the register for a value from memory that the code of a block
    /// can keep in the frame.
    fn of(
        func: &SmirFunction,
        is_opaque: impl Fn(&SmirBlock) -> bool,
        is_entry: impl Fn(BlockId) -> bool,
        element: impl Fn(&SmirBlock) -> Option<VReg>,
    ) -> Self {
        let opaque: Vec<bool> = func.blocks.iter().map(is_opaque).collect();
        let indices: FastHashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(index, block)| (block.id, index))
            .collect();
        let mut before: Vec<Reached> = func
            .blocks
            .iter()
            .map(|block| {
                if is_entry(block.id) {
                    Reached::With(None)
                } else {
                    Reached::Not
                }
            })
            .collect();
        let mut behind = vec![None; func.blocks.len()];
        let is_reached = |&index: &usize| before[index] != Reached::Not;
        let mut pending: Vec<usize> = (0..func.blocks.len()).filter(is_reached).collect();
        // Each block is pending at most twice more, because its state changes
        // only to an instruction and from there to none.
        while let Some(index) = pending.pop() {
            let block = &func.blocks[index];
            let Reached::With(state) = before[index] else {
                continue;
            };
            let state = if opaque[index] {
                None
            } else {
                let element = element(block);
                let ops = block.ops.iter();
                ops.fold(state, |state, op| FlagSetter::behind(state, op, element))
            };
            behind[index] = state;
            for target in block.terminator.successors() {
                let Some(&target) = indices.get(&target) else {
                    continue;
                };
                let next = match before[target] {
                    Reached::Not => Reached::With(state),
                    Reached::With(known) if known == state => continue,
                    Reached::With(None) => continue,
                    Reached::With(_) => Reached::With(None),
                };
                before[target] = next;
                pending.push(target);
            }
        }
        let mut setters = Self::default();
        for ((block, before), behind) in func.blocks.iter().zip(before).zip(behind) {
            if let Reached::With(Some(setter)) = before {
                setters.before.insert(block.id, setter);
            }
            if let Some(setter) = behind {
                setters.behind.insert(block.id, setter);
            }
        }
        setters
    }
}

/// Whether the flags and the operands of `setter` are the same at each memory
/// access of the block as in front of it.
fn reaches_accesses(setter: FlagSetter, block: &SmirBlock) -> bool {
    let mut state = Some(setter);
    for op in &block.ops {
        let use_of_op = FlagUse::of_operation(&op.kind);
        // One that is not known here can access memory.
        if matches!(use_of_op, FlagUse::Access | FlagUse::Reads) && state != Some(setter) {
            return false;
        }
        state = FlagSetter::behind(state, op, None);
    }
    true
}

impl X86_64Lowerer {
    /// Find the instructions that set the flags. They have a use in a region with
    /// linked transfers, loops or registers for its probes. `blocks` are those of
    /// the layout with their `uses` of the flags.
    pub(in super::super) fn find_flag_setters(
        &mut self,
        func: &SmirFunction,
        blocks: &[&SmirBlock],
        uses: &[FlagUse],
    ) {
        if !self.has_links() && !self.has_loop_limits() && self.lent_registers().is_empty() {
            self.flag_setters = FlagSetters::default();
            return;
        }
        // Values from memory are kept for the probes behind their instructions.
        let keeps_elements = self.has_links() && self.lends_state_pointer();
        let kept: FastHashMap<BlockId, VReg> = if keeps_elements {
            let probed = probed_flags(blocks, uses);
            let probed = blocks.iter().zip(probed).filter(|(_, probed)| *probed);
            probed
                .filter_map(|(block, _)| Some((block.id, self.keepable_element(block)?)))
                .collect()
        } else {
            FastHashMap::default()
        };
        let mut entries = vec![func.entry];
        entries.extend(func.blocks.iter().filter_map(|block| {
            // The callee can have set them.
            match block.terminator {
                Terminator::Call { continuation, .. } => Some(continuation),
                _ => None,
            }
        }));
        let is_opaque = |block: &SmirBlock| {
            !self.lowers_operations(block.id)
                || self.page_role(block.id).is_some()
                || !block.phis.is_empty()
        };
        let is_entry = |block| entries.contains(&block);
        let element = |block: &SmirBlock| kept.get(&block.id).copied();
        self.flag_setters = FlagSetters::of(func, is_opaque, is_entry, element);
        for block in kept.into_keys() {
            if let Some(word) = self.flag_setters.element_word(block) {
                self.keep_element(block, word);
            }
        }
    }

    /// Whether each place of the block that needs the flags can repeat the
    /// instruction that has set them, and whether the code behind the block can.
    pub(in super::super) fn repeats_flags(
        &self,
        block: &SmirBlock,
        flag_use: FlagUse,
    ) -> (bool, bool) {
        if self.lent_for_flags().is_none() {
            return (false, false);
        }
        let setter = match flag_use {
            FlagUse::Reads => self.flag_setters.before(block.id),
            _ => self.setter_at_accesses(block),
        };
        let can_repeat = |setter: FlagSetter| self.can_repeat(&setter);
        let behind = self.flag_setters.behind(block.id);
        (
            setter.is_some_and(can_repeat),
            behind.is_some_and(can_repeat),
        )
    }

    /// The instruction that has set the flags in front of the block, if this
    /// holds for each place where its code can save them.
    pub(in super::super) fn setter_at_accesses(&self, block: &SmirBlock) -> Option<FlagSetter> {
        let setter = self.flag_setters.before(block.id)?;
        // An exit and a transfer do not execute the operations one by one.
        let is_whole = self.native_exits.contains_key(&block.id) || self.leaves_through_link(block);
        (is_whole || reaches_accesses(setter, block)).then_some(setter)
    }

    /// Registers of the region for an instruction that sets the flags again.
    fn lent_for_flags(&self) -> Option<Lent> {
        let [_, scratch, _, rest @ ..] = self.lent_registers() else {
            return None;
        };
        Some(Lent {
            scratch: *scratch,
            state: rest.first().copied(),
        })
    }

    /// Whether [`Self::emit_flags_again`] can set all of the flags again.
    pub(in super::super) fn can_repeat(&self, setter: &FlagSetter) -> bool {
        !setter.keeps_carry() && self.can_repeat_with_carry(setter)
    }

    /// The same where CF has kept its value.
    pub(in super::super) fn can_repeat_with_carry(&self, setter: &FlagSetter) -> bool {
        match self.lent_for_flags() {
            Some(lent) => setter.is_repeatable(lent),
            None => setter.is_repeatable_in_place(),
        }
    }

    /// Set the flags of the host as `setter` has done it. It has to be
    /// repeatable. No register of the guest has another value behind this, and
    /// the second one that the region has lent has none.
    pub(in super::super) fn emit_flags_again(&mut self, setter: &FlagSetter) {
        debug_assert!(self.can_repeat_with_carry(setter));
        let &FlagSetter {
            operation,
            moved,
            width,
            ..
        } = setter;
        let lent = self.lent_for_flags();
        let [first_word, second_word] = X86_LINK_OPERANDS_AT_RBP;
        let second = self.operand_source(setter.second, second_word, lent);
        let first = self.operand_source(setter.first, first_word, lent);
        let first = first.expect("an instruction has a first operand");
        // What a displacement adds to the result for the first operand.
        let undo = match (operation, second) {
            (Operation::Add, Some(Source::Immediate(value))) => value.checked_neg(),
            (Operation::Subtract, Some(Source::Immediate(value))) => Some(value),
            (Operation::Increment, _) => Some(-1),
            (Operation::Decrement, _) => Some(1),
            (Operation::Add | Operation::Subtract, _) => None,
            (Operation::Compare | Operation::Test | Operation::Logic | Operation::Shift, _) => {
                Some(0)
            }
        };

        let near = DispSize::Auto;
        let mut emitter = X86Emitter::new(&mut self.code);
        let register = match (first, lent) {
            (Source::Host(register), _) if undo == Some(0) && moved == 0 => register,
            (Source::Host(register), None) => {
                if let Some(undo) = undo {
                    emitter.emit_lea_disp_width(register, register, undo, near, width);
                }
                register
            }
            (first, lent) => {
                let scratch = lent.map_or(PhysReg::Rax, |lent| lent.scratch);
                let mut value = match first {
                    Source::Host(register) => register,
                    Source::Memory(base, displacement) => {
                        emitter.emit_mov_rm(scratch, base, displacement, OpWidth::W64);
                        scratch
                    }
                    Source::Immediate(_) => unreachable!("the first operand has a place"),
                };
                for change in [moved.wrapping_neg(), undo.unwrap_or(0)] {
                    if change != 0 {
                        emitter.emit_lea(scratch, value, change);
                        value = scratch;
                    }
                }
                if value != scratch && undo != Some(0) {
                    emitter.emit_mov_rr(scratch, value, OpWidth::W64);
                    value = scratch;
                }
                value
            }
        };
        const ADD: u8 = 0;
        const SUB: u8 = 5;
        const CMP: u8 = 7;
        if let (None, Some(second)) = (undo, second) {
            let inverse = if operation == Operation::Add {
                SUB
            } else {
                ADD
            };
            self.emit_group1_source(inverse, register, second, width);
        }
        let mut emitter = X86Emitter::new(&mut self.code);
        match (operation, second) {
            (Operation::Increment, _) => emitter.emit_inc(register, width),
            (Operation::Decrement, _) => emitter.emit_dec(register, width),
            (Operation::Test, Some(Source::Host(second))) => {
                emitter.emit_test_rr(register, second, width);
            }
            (Operation::Test, Some(Source::Memory(base, displacement))) => {
                emitter.emit_test_mr_disp(base, displacement, near, register, width);
            }
            (Operation::Test, Some(Source::Immediate(value))) => {
                emitter.emit_test_ri(register, value.into(), width);
            }
            (Operation::Compare, Some(second)) => {
                self.emit_group1_source(CMP, register, second, width);
            }
            (Operation::Add, Some(second)) => {
                self.emit_group1_source(ADD, register, second, width);
            }
            (Operation::Subtract, Some(second)) => {
                self.emit_group1_source(SUB, register, second, width);
            }
            _ => emitter.emit_test_rr(register, register, width),
        }
    }

    /// Instruction of group 1 with this number.
    fn emit_group1_source(&mut self, digit: u8, register: PhysReg, second: Source, width: OpWidth) {
        let mut emitter = X86Emitter::new(&mut self.code);
        match second {
            Source::Host(second) => emitter.emit_alu_rr(digit << 3, register, second, width),
            Source::Memory(base, displacement) => emitter.emit_alu_mem_disp(
                digit << 3,
                register,
                base,
                displacement,
                DispSize::Auto,
                width,
                X86AluEncoding::RegRm,
            ),
            Source::Immediate(value) => emitter.emit_alu_ri(digit, register, value.into(), width),
        }
    }

    /// Where the code finds the operand. Without a register for the state pointer,
    /// this loads it to the scratch register of `lent`, which only the first
    /// operand can use.
    fn operand_source(
        &mut self,
        operand: Operand,
        word: i32,
        lent: Option<Lent>,
    ) -> Option<Source> {
        const RBP: PhysReg = PhysReg::Rbp;
        let register = match operand {
            Operand::None => return None,
            Operand::Immediate(value) => return Some(Source::Immediate(value)),
            Operand::Element => return Some(Source::Memory(RBP, word)),
            Operand::Register(register) => register,
        };
        let home = self.stack_home().filter(|_| register == RSP);
        if let Some(register) = resident(register).or(home) {
            return Some(Source::Host(register));
        }
        let lent = lent.expect("an instruction in place has registers of the host");
        let state = lent.state.unwrap_or_else(|| {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(lent.scratch, RBP, X86_STATE_PTR_AT_RBP, OpWidth::W64);
            lent.scratch
        });
        Some(Source::Memory(state, i32::from(register) * 8))
    }

    /// Store the recipe of `setter` in front of a probe whose registers have no
    /// guest value. `scratch` is one of these, and `state` the one with the state
    /// pointer. The flags are in the host, and none changes.
    pub(super) fn emit_probe_recipe(
        &mut self,
        setter: &FlagSetter,
        scratch: PhysReg,
        state: Option<PhysReg>,
    ) {
        let home = self.stack_home();
        self.emit_recipe_kind(setter);
        self.emit_recipe_operands(setter, scratch, state, home);
    }

    /// Store the recipe of `setter` where RAX is saved and no other register of
    /// the guest has changed. The flags are in the host, and none changes.
    pub(super) fn emit_link_recipe(&mut self, setter: &FlagSetter) {
        self.emit_recipe_kind(setter);
        self.emit_recipe_operands(setter, PhysReg::Rax, None, None);
    }

    /// Store the word of a recipe, with the flags that its operands do not have.
    fn emit_recipe_kind(&mut self, setter: &FlagSetter) {
        const RBP: PhysReg = PhysReg::Rbp;
        let (kind, immediate) = setter.recipe();
        let word = X86FlagRecipe::word(kind, setter.width.bits(), immediate);
        let mut emitter = X86Emitter::new(&mut self.code);
        let (slot, near) = (X86_LINK_FLAGS_AT_RBP, DispSize::Auto);
        emitter.emit_mov_mi_disp(RBP, slot, near, i64::from(word as i32), OpWidth::W32);
        for (flag, condition, at) in [
            (X86FlagRecipe::CARRY, X86Cond::B, X86FlagRecipe::CARRY_AT),
            (
                X86FlagRecipe::OVERFLOW,
                X86Cond::O,
                X86FlagRecipe::OVERFLOW_AT,
            ),
        ] {
            if kind & flag != 0 {
                // setcc [rbp + disp8]
                let displacement = (slot + at) as u8;
                self.code
                    .emit_bytes(&[0x0F, 0x90 | condition as u8, 0x45, displacement]);
            }
        }
    }

    /// Store the operands. The ones in registers go first, because `scratch` can
    /// be one of these.
    fn emit_recipe_operands(
        &mut self,
        setter: &FlagSetter,
        scratch: PhysReg,
        state: Option<PhysReg>,
        home: Option<PhysReg>,
    ) {
        const RBP: PhysReg = PhysReg::Rbp;
        let near = DispSize::Auto;
        let host = |register| {
            let home = home.filter(|_| register == RSP);
            resident(register).or(home)
        };
        // The frame has the element already.
        let [first, second] = X86_LINK_OPERANDS_AT_RBP;
        let mut operands = Vec::with_capacity(2);
        if let Operand::Register(register) = setter.first {
            operands.push((first, register, setter.moved));
        }
        match setter.second {
            Operand::Register(register) => operands.push((second, register, 0)),
            Operand::Immediate(value) if i16::try_from(value).is_err() => {
                X86Emitter::new(&mut self.code).emit_mov_mi_disp(
                    RBP,
                    second,
                    near,
                    value.into(),
                    OpWidth::W64,
                );
            }
            Operand::Immediate(_) | Operand::None | Operand::Element => {}
        }
        let needs_scratch =
            |&(_, register, moved): &(i32, u8, i32)| moved != 0 || host(register).is_none();
        operands.sort_by_key(needs_scratch);
        for (word, register, moved) in operands {
            let mut emitter = X86Emitter::new(&mut self.code);
            let value = host(register).unwrap_or_else(|| {
                let state = state.unwrap_or_else(|| {
                    emitter.emit_mov_rm(scratch, RBP, X86_STATE_PTR_AT_RBP, OpWidth::W64);
                    scratch
                });
                emitter.emit_mov_rm(scratch, state, i32::from(register) * 8, OpWidth::W64);
                scratch
            });
            let value = if moved == 0 {
                value
            } else {
                emitter.emit_lea(scratch, value, moved.wrapping_neg());
                scratch
            };
            emitter.emit_mov_mr(RBP, word, value, OpWidth::W64);
        }
    }

    /// Replace the recipe in the slot with the flags, if it has one. The flags of
    /// the host have no meaning in front of this and behind it.
    pub(super) fn emit_settle_flags(&mut self) {
        let (byte, settled) = X86_LINK_FLAGS_KIND;
        let kind = (X86_LINK_FLAGS_AT_RBP + byte) as u8;
        self.code.emit_bytes(&[0xF6, 0x45, kind, settled]); // test byte [rbp + kind], settled
        let done = self.emit_short_jump(0x75); // jnz
        self.code
            .emit_bytes(&[0xFF, 0x55, X86_LINK_SETTLE_AT_RBP as u8]); // call [rbp + settle]
        self.patch_short_jump(done);
    }
}

/// The displacements of the code above have 8 bits.
const _: () = {
    assert!(X86_LINK_FLAGS_AT_RBP + X86FlagRecipe::OVERFLOW_AT < 128);
    assert!(X86_LINK_SETTLE_AT_RBP < 128);
};

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::ir::types::{Address, Condition, FunctionId, MemWidth, OpId, SignExtend, X86Reg};

    const RAX: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    const RCX: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    const RSP: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    const W64: OpWidth = OpWidth::W64;

    fn compare(left: VReg, right: SrcOperand) -> OpKind {
        OpKind::Cmp {
            src1: left,
            src2: right,
            width: W64,
        }
    }

    fn add(register: VReg, amount: i64, flags: FlagUpdate) -> OpKind {
        OpKind::Add {
            dst: register,
            src1: register,
            src2: SrcOperand::Imm(amount),
            width: W64,
            flags,
        }
    }

    fn pop(register: VReg) -> [OpKind; 2] {
        let load = OpKind::Load {
            dst: register,
            addr: Address::Direct(RSP),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        };
        [load, add(RSP, 8, FlagUpdate::None)]
    }

    fn block(
        id: u32,
        kinds: impl IntoIterator<Item = OpKind>,
        terminator: Terminator,
    ) -> SmirBlock {
        let mut block = SmirBlock::new(BlockId(id), u64::from(id));
        let kinds = kinds.into_iter();
        block.ops = kinds
            .map(|kind| SmirOp::new(OpId(0), block.guest_pc, kind))
            .collect();
        block.terminator = terminator;
        block
    }

    fn go(target: u32) -> Terminator {
        Terminator::Branch {
            target: BlockId(target),
        }
    }

    fn either(first: u32, second: u32) -> Terminator {
        Terminator::CondBranch {
            cond: RCX,
            true_target: BlockId(first),
            false_target: BlockId(second),
        }
    }

    fn setters(blocks: Vec<SmirBlock>) -> FlagSetters {
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0);
        function.blocks = blocks;
        // The frame keeps every value from memory.
        let element = |block: &SmirBlock| match block.ops.first()?.kind {
            OpKind::Load {
                dst: dst @ VReg::Virtual(_),
                ..
            } => Some(dst),
            _ => None,
        };
        FlagSetters::of(&function, |_| false, |block| block == BlockId(0), element)
    }

    /// Registers of a region.
    fn lent(state: Option<PhysReg>) -> Lent {
        Lent {
            scratch: PhysReg::R9,
            state,
        }
    }

    /// The setter behind the operations of one block.
    fn behind(kinds: impl IntoIterator<Item = OpKind>) -> Option<FlagSetter> {
        setters(vec![block(0, kinds, Terminator::Unreachable)]).behind(BlockId(0))
    }

    #[test]
    fn a_setter_lasts_until_its_operands_change() {
        let compared = compare(RAX, SrcOperand::Reg(RCX));
        let setter = behind([compared.clone()]).expect("a comparison");
        assert!(setter.is_repeatable_in_place() && setter.is_repeatable(lent(None)));
        for register in [RAX, RCX] {
            let [load, _] = pop(register);
            assert_eq!(behind([compared.clone(), load]), None);
        }
        // A conditional branch reads the flags.
        let test = OpKind::TestCondition {
            dst: VReg::virt(3),
            cond: Condition::Ult,
        };
        assert_eq!(behind([compared.clone(), test]), Some(setter));
        // Another instruction that sets them, and one that changes only CF.
        let sum = behind([compared.clone(), add(RCX, 5, FlagUpdate::All)]);
        assert_eq!(sum.map(|setter| setter.operation), Some(Operation::Add));
        assert_eq!(behind([compared, OpKind::SetCF { value: true }]), None);
    }

    #[test]
    fn a_setter_follows_the_stack_pointer() {
        let release = add(RSP, 24, FlagUpdate::All);
        let kinds = [vec![release], pop(RAX).into(), pop(RCX).into()].concat();
        let setter = behind(kinds).expect("a sum");
        assert_eq!((setter.first, setter.moved), (Operand::Register(4), 16));
        assert!(!setter.is_repeatable_in_place() && setter.is_repeatable(lent(None)));
        // The second operand has to come from the state.
        let setter = behind([compare(RAX, SrcOperand::Reg(RSP))]).expect("a comparison");
        assert!(!setter.is_repeatable(lent(None)));
        assert!(setter.is_repeatable(lent(Some(PhysReg::R11))));
        // No displacement takes back a move by -2^31.
        let far = add(RSP, i32::MIN.into(), FlagUpdate::None);
        assert_eq!(behind([add(RSP, 24, FlagUpdate::All), far]), None);
    }

    #[test]
    fn a_setter_can_depend_on_a_value_from_memory() {
        let element = VReg::virt(7);
        let load = || OpKind::Load {
            dst: element,
            addr: Address::Direct(RSP),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        };
        let [first, second] = X86_LINK_OPERANDS_AT_RBP;
        let sum = OpKind::Add {
            dst: RAX,
            src1: element,
            src2: SrcOperand::Reg(RAX),
            width: W64,
            flags: FlagUpdate::All,
        };
        let cases = [
            (compare(RAX, SrcOperand::Reg(element)), second),
            (compare(element, SrcOperand::Imm(0)), first),
            (compare(element, SrcOperand::Reg(RCX)), first),
            (sum, second),
        ];
        for (kind, word) in cases {
            let blocks = vec![block(0, [load(), kind.clone()], Terminator::Unreachable)];
            let result = setters(blocks);
            assert_eq!(result.element_word(BlockId(0)), Some(word), "{kind:?}");
            let setter = result.behind(BlockId(0)).expect("a setter");
            assert!(!setter.is_repeatable_in_place() && setter.is_repeatable(lent(None)));
        }
        // A logical operation leaves its flags in the result.
        let product = OpKind::And {
            dst: RAX,
            src1: RAX,
            src2: SrcOperand::Reg(element),
            width: W64,
            flags: FlagUpdate::All,
        };
        let result = setters(vec![block(0, [load(), product], Terminator::Unreachable)]);
        assert_eq!(result.element_word(BlockId(0)), None);
        assert!(result.behind(BlockId(0)).is_some());
    }

    #[test]
    fn a_join_keeps_a_setter_of_all_ways() {
        let compared = || compare(RAX, SrcOperand::Imm(3));
        let ways = |second: Option<OpKind>| {
            setters(vec![
                block(0, [compared()], either(1, 2)),
                block(1, [], go(3)),
                block(2, second, go(3)),
                block(3, [], Terminator::Unreachable),
            ])
        };
        let result = ways(None);
        assert!(result.before(BlockId(3)).is_some());
        assert_eq!(result.before(BlockId(3)), result.behind(BlockId(0)));
        let [load, _] = pop(RAX);
        let result = ways(Some(load));
        assert_eq!(result.before(BlockId(3)), None);
        assert!(result.behind(BlockId(1)).is_some());
    }

    #[test]
    fn a_loop_forgets_a_register_that_it_moves() {
        let result = setters(vec![
            block(0, [compare(RAX, SrcOperand::Imm(3))], go(1)),
            block(1, [add(RAX, 1, FlagUpdate::None)], either(1, 2)),
            block(2, [], Terminator::Unreachable),
        ]);
        assert_eq!(result.before(BlockId(1)), None);
        assert_eq!(result.before(BlockId(2)), None);
        let result = setters(vec![
            block(0, [compare(RAX, SrcOperand::Imm(3))], go(1)),
            block(1, [add(RCX, 1, FlagUpdate::None)], either(1, 2)),
            block(2, [], Terminator::Unreachable),
        ]);
        assert_eq!(result.before(BlockId(2)), result.behind(BlockId(0)));
        assert!(result.before(BlockId(2)).is_some());
    }

    #[test]
    fn immediates_have_the_sign_of_their_width() {
        assert_eq!(signed_immediate(0xFFFF_FFFF, OpWidth::W32), Some(-1));
        assert_eq!(signed_immediate(0x80, OpWidth::W8), Some(-128));
        assert_eq!(signed_immediate(0xFFFF_FFFF, W64), None);
        assert_eq!(signed_immediate(-5, W64), Some(-5));
    }
}
