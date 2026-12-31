//! x86-64 emitter.
//!
//! [`GUEST`] names the registers of `r0` to `r9`. `rax` and `rcx` are scratch,
//! `r11` holds the budget, `rbp` addresses the state, and `r13` holds `r10`, or
//! the host address of the current frame when the program has a frame window;
//! `r10` then stays in the state. Guest calls push the host return address
//! alone, so callbacks align the stack themselves.

mod assembler;
mod integer;
mod memory;

use assembler::{Alu, Assembler, Operand, STATE_BIAS};
use memory::{ColdAccess, ColdLocation, UnalignedAtomic};

use super::label::Label;
use super::plan::{
    Block, Callee, Compare, Edge, End, Extent, Plan, Translation, Width, note_starts,
};
use super::{EbpfLowerOptions, EbpfMemoryModel, EbpfNativeCode};
use crate::abi::ebpf::{
    CALL_FRAME_BYTES, CALL_FRAME_POINTER, CALL_FRAME_REGISTERS, CALL_FRAME_RETURN,
    CALL_TABLE_ENTRIES, EbpfCallTarget, EbpfExitReason, EbpfNativeState as State,
};
use crate::ir::types::OpWidth;
use crate::lower::LowerError;
use crate::lower::positions::{self, Position};
use crate::lower::regalloc::PhysReg::{self, *};
use crate::lower::x86_64::X86Cond;
use crate::lower::x86_64::helper_abi::emit_host_c_call;

/// Host registers of `r0` to `r9`.
const GUEST: [PhysReg; 10] = [Rdx, Rdi, Rsi, R8, R9, R10, Rbx, R12, R14, R15];

/// First scratch register: addresses, results and exit reasons.
const ACCUMULATOR: PhysReg = Rax;
/// Second scratch register: shift counts, values and site numbers.
const COUNTER: PhysReg = Rcx;
/// Upper half of products and dividends; also `r0`.
const UPPER: PhysReg = Rdx;
const BUDGET: PhysReg = R11;
/// `r10` or the frame window.
const FRAME: PhysReg = R13;
const STATE: PhysReg = Rbp;

/// Registers the entry function saves for its caller, in push order.
const SAVED: [PhysReg; 6] = [Rbp, Rbx, R12, R13, R14, R15];

/// An exit placed after the code that branches to it.
struct ColdExit {
    entry: Label,
    reason: EbpfExitReason,
    site: u32,
    /// Block charge to undo.
    refund: u32,
}

struct Lowerer<'a> {
    asm: Assembler,
    options: &'a EbpfLowerOptions<'a>,
    /// Saves the state and returns to the runtime.
    leave: Label,
    /// [`Self::leave`] for registers that are already in the state.
    leave_saved: Label,
    memory_thunk: Label,
    helper_thunk: Label,
    /// Thunks in use, by [`Translation::index`].
    translations: [Option<Label>; Translation::COUNT],
    /// Entries of the program's functions.
    functions: Vec<Label>,
    /// Entries of the current function's blocks.
    blocks: Vec<Label>,
    cold_exits: Vec<ColdExit>,
    cold_accesses: Vec<ColdAccess>,
    cold_locations: Vec<ColdLocation>,
    unaligned_atomics: Vec<UnalignedAtomic>,
    /// Location slot whose value the accumulator holds.
    held_location: Option<u8>,
}

/// Emit `plan`.
pub(super) fn lower(
    mut plan: Plan,
    options: &EbpfLowerOptions<'_>,
) -> Result<EbpfNativeCode, LowerError> {
    match options.memory {
        EbpfMemoryModel::Segmented { .. } => {
            plan.share_checks(options.window, 2);
            plan.keep_rows(options.window);
        }
        EbpfMemoryModel::Flat { .. } => plan.share_checks(options.window, 3),
        EbpfMemoryModel::Opaque => {}
    }
    let mut asm = Assembler::default();
    let leave = asm.new_label();
    let leave_saved = asm.new_label();
    let memory_thunk = asm.new_label();
    let helper_thunk = asm.new_label();
    let functions: Vec<Label> = plan.functions.iter().map(|_| asm.new_label()).collect();
    let mut lowerer = Lowerer {
        asm,
        options,
        leave,
        leave_saved,
        memory_thunk,
        helper_thunk,
        translations: [None; Translation::COUNT],
        functions,
        blocks: Vec::new(),
        cold_exits: Vec::new(),
        cold_accesses: Vec::new(),
        cold_locations: Vec::new(),
        unaligned_atomics: Vec::new(),
        held_location: None,
    };
    let entry = lowerer.asm.offset();
    lowerer.note(Position::Cold);
    lowerer.enter();
    lowerer.emit_leave();
    lowerer.emit_thunks();

    let mut block_labels = Vec::new();
    for (index, function) in plan.functions.iter().enumerate() {
        lowerer.function(index, function, &plan)?;
        let pcs = function.blocks.iter().map(|block| block.pc);
        block_labels.extend(pcs.zip(lowerer.blocks.iter().copied()));
    }
    lowerer.emit_translations();
    let function_labels = lowerer.functions.clone();
    let (code, offsets) = lowerer.asm.finish()?;
    let offset_of = |label: Label| {
        offsets[label.0 as usize].ok_or_else(|| LowerError::UndefinedLabel {
            label: format!("eBPF label {}", label.0),
        })
    };
    let blocks = block_labels
        .into_iter()
        .map(|(pc, label)| Ok((pc, offset_of(label)?)))
        .collect::<Result<Vec<_>, LowerError>>()?;
    let functions = plan
        .functions
        .iter()
        .zip(function_labels)
        .map(|(function, label)| Ok((function.pc, offset_of(label)?)))
        .collect::<Result<Vec<_>, LowerError>>()?;
    Ok(EbpfNativeCode {
        code,
        entry,
        blocks,
        functions,
        sites: plan.sites,
        instruction_ranges: Vec::new(),
    })
}

impl Lowerer<'_> {
    // ------------------------------------------------------------------
    // Entry, exit and callbacks
    // ------------------------------------------------------------------

    /// [`crate::abi::ebpf::EbpfNativeEntry`], with the state in `rdi` and the
    /// target in `rsi`: save the host's registers, load the guest's and
    /// continue at the target.
    fn enter(&mut self) {
        for register in SAVED {
            self.asm.emit().emit_push(register);
        }
        self.asm.lea(STATE, Rdi, STATE_BIAS);
        self.asm.store_field(State::HOST_STACK, Rsp);
        self.asm.mov(ACCUMULATOR, Rsi, Width::W64);
        if self.options.window.is_some() {
            self.asm.load_field(FRAME, State::WINDOW);
        }
        self.load_guest_registers();
        self.asm.emit().emit_jmp_reg(ACCUMULATOR);
    }

    /// Load the guest registers and the budget.
    fn load_guest_registers(&mut self) {
        for (index, register) in (0..).zip(GUEST) {
            self.asm.load_field(register, State::register(index));
        }
        if self.options.window.is_none() {
            self.asm.load_field(FRAME, State::register(10));
        }
        self.asm.load_field(BUDGET, State::BUDGET);
    }

    /// Store the guest registers and the budget.
    fn store_guest_registers(&mut self) {
        for (index, register) in (0..).zip(GUEST) {
            self.asm.store_field(State::register(index), register);
        }
        if self.options.window.is_none() {
            self.asm.store_field(State::register(10), FRAME);
        }
        self.asm.store_field(State::BUDGET, BUDGET);
    }

    /// Leave with the reason in `ACCUMULATOR` and the site in `COUNTER`.
    fn emit_leave(&mut self) {
        self.asm.bind(self.leave);
        self.asm.store_field_word(State::EXIT_REASON, ACCUMULATOR);
        self.asm.store_field_word(State::EXIT_SITE, COUNTER);
        self.store_guest_registers();
        self.asm.bind(self.leave_saved);
        // Guest calls still on the host stack are abandoned.
        self.asm.load_field(Rsp, State::HOST_STACK);
        for register in SAVED.into_iter().rev() {
            self.asm.emit().emit_pop(register);
        }
        self.asm.emit().emit_ret();
    }

    fn emit_thunks(&mut self) {
        // Memory: address in the accumulator, site in the counter, operand and
        // comparand in the state.
        self.asm.bind(self.memory_thunk);
        self.store_guest_registers();
        self.asm.mov(Rsi, COUNTER, Width::W32);
        self.asm.mov(Rdx, ACCUMULATOR, Width::W64);
        self.asm.load_field(Rcx, State::SCRATCH);
        self.finish_thunk(State::MEMORY_CALLBACK);
        self.asm.load_field(ACCUMULATOR, State::RESULT);
        self.asm.emit().emit_ret();

        self.asm.bind(self.helper_thunk);
        self.store_guest_registers();
        self.asm.mov(Rsi, COUNTER, Width::W32);
        self.finish_thunk(State::HELPER_CALLBACK);
        self.asm.emit().emit_ret();
    }

    /// Call the callback at `field` with the state and leave when it asks to.
    fn finish_thunk(&mut self, field: i32) {
        const STACK_ALIGNMENT: i32 = 16;
        self.asm.lea(Rdi, STATE, -STATE_BIAS);
        self.asm.mov(ACCUMULATOR, Rsp, Width::W64);
        self.asm.alu(
            Alu::And,
            Rsp,
            Operand::Immediate(-STACK_ALIGNMENT),
            Width::W64,
        );
        // Two copies keep the stack aligned.
        self.asm.emit().emit_push(ACCUMULATOR);
        self.asm.emit().emit_push(ACCUMULATOR);
        self.asm.load_field(ACCUMULATOR, field);
        emit_host_c_call(self.asm.code(), ACCUMULATOR, false);
        self.asm.emit().emit_pop(Rsp);
        self.asm
            .emit()
            .emit_test_rr(ACCUMULATOR, ACCUMULATOR, OpWidth::W64);
        self.asm.jump_if(X86Cond::Ne, self.leave_saved);
        self.load_guest_registers();
    }

    // ------------------------------------------------------------------
    // Functions and blocks
    // ------------------------------------------------------------------

    fn function(
        &mut self,
        index: usize,
        function: &super::plan::Function,
        plan: &Plan,
    ) -> Result<(), LowerError> {
        self.blocks = function
            .blocks
            .iter()
            .map(|_| self.asm.new_label())
            .collect();
        self.asm.bind(self.functions[index]);
        self.note(Position::Instruction(function.pc));
        if function.entry != 0 {
            self.asm.jump(self.blocks[function.entry]);
        }
        for (position, block) in function.blocks.iter().enumerate() {
            self.block(position, block, plan)?;
        }
        self.flush_cold_code();
        Ok(())
    }

    /// Say for `RAX_JIT_DUMP` what the code from here on does.
    fn note(&self, position: Position) {
        positions::note(self.asm.offset() as usize, position);
    }

    fn flush_cold_code(&mut self) {
        self.note(Position::Cold);
        for access in std::mem::take(&mut self.cold_accesses) {
            self.cold_access(access);
        }
        for location in std::mem::take(&mut self.cold_locations) {
            self.cold_location(location);
        }
        for atomic in std::mem::take(&mut self.unaligned_atomics) {
            self.unaligned_atomic(atomic);
        }
        for exit in std::mem::take(&mut self.cold_exits) {
            self.asm.bind(exit.entry);
            if exit.refund != 0 {
                self.add_constant(BUDGET, u64::from(exit.refund));
            }
            self.exit(exit.reason, exit.site);
        }
    }

    fn block(&mut self, position: usize, block: &Block, plan: &Plan) -> Result<(), LowerError> {
        self.asm.bind(self.blocks[position]);
        self.note(Position::Instruction(block.pc));
        self.held_location = None;
        if block.instructions != 0 {
            let charge = self.immediate(u64::from(block.instructions), Width::W64, COUNTER);
            self.asm.alu(Alu::Subtract, BUDGET, charge, Width::W64);
            let exit = self.cold_exit(EbpfExitReason::Budget, block.site, block.instructions);
            self.asm.jump_if(X86Cond::B, exit);
        }
        let mut starts = block.starts.as_slice();
        for (index, operation) in block.operations.iter().enumerate() {
            note_starts(&mut starts, index, self.asm.offset());
            self.operation(operation)?;
        }
        note_starts(&mut starts, usize::MAX, self.asm.offset());
        self.end(position, &block.end, plan)
    }

    // ------------------------------------------------------------------
    // Exits
    // ------------------------------------------------------------------

    /// Leave native code here.
    fn exit(&mut self, reason: EbpfExitReason, site: u32) {
        self.asm.mov_constant(ACCUMULATOR, reason as u64);
        self.load_site(site);
        self.asm.jump(self.leave);
    }

    /// Put the number of plan site `site` into the counter.
    fn load_site(&mut self, site: u32) {
        let number = u64::from(self.options.first_site) + u64::from(site);
        self.asm.mov_constant(COUNTER, number);
    }

    /// Label of an out-of-line exit.
    fn cold_exit(&mut self, reason: EbpfExitReason, site: u32, refund: u32) -> Label {
        let entry = self.asm.new_label();
        self.cold_exits.push(ColdExit {
            entry,
            reason,
            site,
            refund,
        });
        entry
    }

    // ------------------------------------------------------------------
    // Control flow
    // ------------------------------------------------------------------

    fn end(&mut self, position: usize, end: &End, plan: &Plan) -> Result<(), LowerError> {
        match *end {
            End::Jump { target, site } => self.jump(position, target, site),
            End::Branch {
                compare,
                taken,
                otherwise,
                site,
            } => self.branch(position, compare, taken, otherwise, site),
            End::Call { callee, next, site } => {
                self.call(position, callee, next, site, plan);
            }
            End::Return { site } => self.guest_return(site),
            End::Step { site } => self.exit(EbpfExitReason::Step, site),
        }
        Ok(())
    }

    fn jump(&mut self, position: usize, target: Edge, site: u32) {
        match target {
            Edge::Block(index) if index == position + 1 => {}
            Edge::Block(index) => self.asm.jump(self.blocks[index]),
            Edge::Invalid => self.exit(EbpfExitReason::Step, site),
        }
    }

    fn branch(
        &mut self,
        position: usize,
        compare: Compare,
        taken: Edge,
        otherwise: Edge,
        site: u32,
    ) {
        let mut condition = self.compare(compare);
        let (mut taken, mut otherwise) = (taken, otherwise);
        // Fall through to the next block where one of the edges allows it.
        if taken == Edge::Block(position + 1) {
            condition = condition.invert();
            (taken, otherwise) = (otherwise, taken);
        }
        let target = match taken {
            Edge::Block(index) => self.blocks[index],
            Edge::Invalid => self.cold_exit(EbpfExitReason::Step, site, 0),
        };
        self.asm.jump_if(condition, target);
        self.jump(position, otherwise, site);
    }

    /// Push a frame, move `r10`, and enter the callee.
    fn call(&mut self, position: usize, callee: Callee, next: usize, site: u32, plan: &Plan) {
        if callee == Callee::Invalid {
            self.exit(EbpfExitReason::Call, site);
            return;
        }
        let exit = self.cold_exit(EbpfExitReason::Call, site, 0);
        self.asm.load_field(ACCUMULATOR, State::FRAME_TOP);
        self.asm.alu(
            Alu::Compare,
            ACCUMULATOR,
            Operand::Field(State::FRAME_LIMIT),
            Width::W64,
        );
        self.asm.jump_if(X86Cond::Ae, exit);
        match callee {
            Callee::Register(register) => self.find_register_target(register, exit),
            Callee::External(target) => self.find_known_target(target, exit),
            Callee::Function(_) | Callee::Invalid => {}
        }
        if !matches!(callee, Callee::Function(_)) {
            self.asm.load_field(ACCUMULATOR, State::FRAME_TOP);
        }
        self.push_frame(plan.sites[site as usize].next_pc);

        let step = self.options.config.frame_pointer_step();
        if let Some(window) = self.options.window {
            self.add_field_constant(State::register(10), step);
            self.add_constant(FRAME, window.host_step as u64);
            let (field, outside) = if window.host_step < 0 {
                (State::WINDOW_LOW, X86Cond::B)
            } else {
                (State::WINDOW_HIGH, X86Cond::A)
            };
            self.asm
                .alu(Alu::Compare, FRAME, Operand::Field(field), Width::W64);
            let exit = self.cold_exit(EbpfExitReason::Window, site, 0);
            self.asm.jump_if(outside, exit);
        } else {
            self.add_constant(FRAME, step);
        }
        match callee {
            Callee::Function(index) => self.asm.call(self.functions[index]),
            _ => self.asm.call_field(State::SCRATCH),
        }
        self.jump(position, Edge::Block(next), site);
    }

    /// Fill the shadow frame at the accumulator.
    fn push_frame(&mut self, return_pc: u64) {
        for (index, register) in GUEST[6..].iter().enumerate() {
            let slot = CALL_FRAME_REGISTERS + index as i32 * 8;
            self.asm.store(ACCUMULATOR, slot, *register, 8);
        }
        let frame_pointer = if self.options.window.is_some() {
            self.asm.load_field(COUNTER, State::register(10));
            COUNTER
        } else {
            FRAME
        };
        self.asm
            .store(ACCUMULATOR, CALL_FRAME_POINTER, frame_pointer, 8);
        if let Ok(return_pc) = i32::try_from(return_pc) {
            self.asm
                .store_immediate(ACCUMULATOR, CALL_FRAME_RETURN, return_pc, 8);
        } else {
            self.asm.mov_constant(COUNTER, return_pc);
            self.asm.store(ACCUMULATOR, CALL_FRAME_RETURN, COUNTER, 8);
        }
        self.add_constant(ACCUMULATOR, CALL_FRAME_BYTES as u64);
        self.asm.store_field(State::FRAME_TOP, ACCUMULATOR);
    }

    /// Look up the native entry of the function at `target`.
    fn find_known_target(&mut self, target: u64, unknown: Label) {
        let offset = EbpfCallTarget::index(target) * size_of::<EbpfCallTarget>();
        self.asm.load_field(COUNTER, State::CALL_TABLE);
        self.add_constant(COUNTER, offset as u64);
        self.asm.mov_constant(ACCUMULATOR, target);
        self.load_target(unknown);
    }

    /// Look up the native entry of the function in `register`.
    fn find_register_target(&mut self, register: u8, unknown: Label) {
        const INSTRUCTION_BYTES: usize = 8;
        let target = self.guest_operand(register);
        self.asm.mov_operand(ACCUMULATOR, target, Width::W64);
        if self.options.config.dialect.is_solana() {
            // CALLX drops the low three bits of the address.
            self.asm
                .alu(Alu::And, ACCUMULATOR, Operand::Immediate(-8), Width::W64);
        }
        // The table index is the slot number, which the address holds times
        // the instruction size; an entry is twice as large.
        const { assert!(size_of::<EbpfCallTarget>() == 2 * INSTRUCTION_BYTES) };
        let index_bits = ((CALL_TABLE_ENTRIES - 1) * INSTRUCTION_BYTES) as i32;
        self.asm.mov(COUNTER, ACCUMULATOR, Width::W32);
        self.asm.alu(
            Alu::And,
            COUNTER,
            Operand::Immediate(index_bits),
            Width::W32,
        );
        self.asm
            .alu(Alu::Add, COUNTER, Operand::Register(COUNTER), Width::W64);
        self.asm.alu(
            Alu::Add,
            COUNTER,
            Operand::Field(State::CALL_TABLE),
            Width::W64,
        );
        self.load_target(unknown);
    }

    /// Put the native entry of the table entry at the counter into
    /// [`State::SCRATCH`] when it belongs to the address in the accumulator.
    fn load_target(&mut self, unknown: Label) {
        const GUEST_PC: i32 = core::mem::offset_of!(EbpfCallTarget, guest_pc) as i32;
        const NATIVE: i32 = core::mem::offset_of!(EbpfCallTarget, native) as i32;
        self.asm.compare_memory(COUNTER, GUEST_PC, ACCUMULATOR);
        self.asm.jump_if(X86Cond::Ne, unknown);
        self.asm.load(COUNTER, COUNTER, NATIVE, 8, false);
        self.asm.store_field(State::SCRATCH, COUNTER);
    }

    /// Pop the frame that the matching native call pushed.
    fn guest_return(&mut self, site: u32) {
        self.asm.load_field(ACCUMULATOR, State::FRAME_TOP);
        self.asm.alu(
            Alu::Compare,
            ACCUMULATOR,
            Operand::Field(State::FRAME_BASE),
            Width::W64,
        );
        let exit = self.cold_exit(EbpfExitReason::Return, site, 0);
        self.asm.jump_if(X86Cond::E, exit);
        self.asm.alu(
            Alu::Subtract,
            ACCUMULATOR,
            Operand::Immediate(CALL_FRAME_BYTES),
            Width::W64,
        );
        self.asm.store_field(State::FRAME_TOP, ACCUMULATOR);
        for (index, register) in GUEST[6..].iter().enumerate() {
            let slot = CALL_FRAME_REGISTERS + index as i32 * 8;
            self.asm.load(*register, ACCUMULATOR, slot, 8, false);
        }
        if let Some(window) = self.options.window {
            self.asm
                .load(ACCUMULATOR, ACCUMULATOR, CALL_FRAME_POINTER, 8, false);
            self.asm.store_field(State::register(10), ACCUMULATOR);
            self.add_constant(FRAME, (window.host_step as u64).wrapping_neg());
        } else {
            self.asm
                .load(FRAME, ACCUMULATOR, CALL_FRAME_POINTER, 8, false);
        }
        self.asm.emit().emit_ret();
    }

    /// Call the helper of `site`.
    fn helper(&mut self, site: u32) {
        self.load_site(site);
        self.asm.call(self.helper_thunk);
    }

    /// Exit of a trapping operation in the block.
    fn trap(&mut self, reason: EbpfExitReason, site: u32) -> Label {
        self.cold_exit(reason, site, 0)
    }
}
