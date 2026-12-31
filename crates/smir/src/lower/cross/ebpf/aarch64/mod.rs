//! AArch64 emitter.
//!
//! `x0` to `x10` hold `r0` to `r10`, `x11` to `x17` are scratch, `x18` stays
//! with the platform, and `x19` to `x28` hold the state named below. Every
//! guest register is caller-saved in the host ABI, so callbacks see them in
//! [`EbpfNativeState::registers`] and may change them there.

mod encoding;
mod integer;
mod memory;

use encoding::{Assembler, Condition, STACK, ZERO, is_add_immediate};
use memory::{ColdAccess, ColdLocation, UnalignedAtomic};

use super::label::Label;
use super::plan::{
    Block, Callee, Compare, Edge, End, Extent, Operation, Plan, Translation, Width, note_starts,
};
use super::{EbpfLowerOptions, EbpfMemoryModel, EbpfNativeCode};
use crate::abi::ebpf::{
    CALL_FRAME_BYTES, CALL_FRAME_POINTER, CALL_FRAME_REGISTERS, CALL_TABLE_ENTRIES, EbpfCallTarget,
    EbpfExitReason, EbpfNativeState as State, LOCATION_SLOTS,
};
use crate::lower::LowerError;
use crate::lower::positions::{self, Position};

/// Scratch registers without a fixed role.
const TEMP0: u8 = 11;
const TEMP1: u8 = 12;
const TEMP2: u8 = 13;
/// Comparand of a callback; scratch elsewhere.
const EXPECTED: u8 = 14;
/// Operand of a callback; scratch elsewhere.
const OPERAND: u8 = 15;
/// Guest address of a callback and its result.
const ADDRESS: u8 = 16;
/// Site of an exit or callback; scratch elsewhere.
const SITE: u8 = 17;

const STATE: u8 = 19;
const BUDGET: u8 = 20;
const FRAME_TOP: u8 = 21;
const FRAME_BASE: u8 = 22;
/// Guest address of the flat view, or the segment table.
const LOAD_BASE: u8 = 23;
const LOAD_LIMIT: u8 = 24;
const HOST_BIAS: u8 = 25;
const STORE_BASE: u8 = 26;
const STORE_LIMIT: u8 = 27;
const WINDOW: u8 = 28;
const FRAME: u8 = 29;
const LINK: u8 = 30;

/// Host addresses of located objects. Only the segmented model has them; its
/// checks leave these registers free.
const LOCATIONS: [u8; LOCATION_SLOTS] = [LOAD_LIMIT, HOST_BIAS, STORE_BASE, STORE_LIMIT];

/// Bytes of the entry function's register save area.
const SAVE_AREA: i32 = 96;

/// Upper bound of the code one plan operation expands to, in bytes, counting
/// its out-of-line part.
const OPERATION_BYTES: usize = 224;

/// Reach of conditional branches (19-bit word offsets), with a margin for the
/// block that crosses the limit.
const CONDITIONAL_REACH: usize = 1 << 19;

/// Reach of bit-test branches (14-bit word offsets), with the same margin.
const BIT_TEST_REACH: usize = 1 << 14;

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
    /// Whether the current function returns through the link register.
    leaf: bool,
    /// Whether the function may exceed the reach of conditional branches.
    far: bool,
    /// Whether bit-test branches reach every block of the function.
    near: bool,
    cold_exits: Vec<ColdExit>,
    cold_accesses: Vec<ColdAccess>,
    cold_locations: Vec<ColdLocation>,
    unaligned_atomics: Vec<UnalignedAtomic>,
    /// Offset of the oldest branch to pending cold code.
    cold_since: Option<u32>,
}

/// Emit `plan`.
pub(super) fn lower(
    mut plan: Plan,
    options: &EbpfLowerOptions<'_>,
) -> Result<EbpfNativeCode, LowerError> {
    if let EbpfMemoryModel::Segmented { .. } = options.memory {
        plan.share_checks(options.window, 2);
        plan.keep_rows(options.window);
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
        leaf: false,
        far: false,
        near: false,
        cold_exits: Vec::new(),
        cold_accesses: Vec::new(),
        cold_locations: Vec::new(),
        unaligned_atomics: Vec::new(),
        cold_since: None,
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

    /// `extern "C" fn(state, target)`: save the host's registers, load the
    /// guest's and continue at `target`.
    fn enter(&mut self) {
        let asm = &mut self.asm;
        asm.store_pair_pre(FRAME, LINK, STACK, -SAVE_AREA);
        for (index, first) in (19..28).step_by(2).enumerate() {
            asm.store_pair(first, first + 1, STACK, 16 + 16 * index as i32);
        }
        asm.mov_from_stack(FRAME);
        asm.store_field(FRAME, 0, State::HOST_STACK);
        asm.mov(STATE, 0, Width::W64);
        asm.mov(ADDRESS, 1, Width::W64);
        asm.load_field(BUDGET, STATE, State::BUDGET);
        asm.load_pair(FRAME_TOP, FRAME_BASE, STATE, State::FRAME_TOP);
        match self.options.memory {
            EbpfMemoryModel::Flat { .. } => {
                asm.load_pair(LOAD_BASE, LOAD_LIMIT, STATE, State::LOAD_BASE);
                asm.load_pair(HOST_BIAS, STORE_BASE, STATE, State::HOST_BIAS);
                asm.load_field(STORE_LIMIT, STATE, State::STORE_LIMIT);
            }
            EbpfMemoryModel::Segmented { .. } => {
                asm.add_immediate(LOAD_BASE, STATE, State::SEGMENTS as u32, Width::W64);
            }
            EbpfMemoryModel::Opaque => {}
        }
        asm.load_field(WINDOW, STATE, State::WINDOW);
        self.load_guest_registers();
        self.asm.br(ADDRESS);
    }

    fn load_guest_registers(&mut self) {
        for first in (0..10).step_by(2) {
            self.asm
                .load_pair(first, first + 1, STATE, State::register(first));
        }
        self.asm.load_field(10, STATE, State::register(10));
    }

    fn store_guest_registers(&mut self) {
        for first in (0..10).step_by(2) {
            self.asm
                .store_pair(first, first + 1, STATE, State::register(first));
        }
        self.asm.store_field(10, STATE, State::register(10));
    }

    /// Leave with the reason in `ADDRESS` and the site in `SITE`.
    fn emit_leave(&mut self) {
        self.asm.bind(self.leave);
        // Both 32-bit fields are written with one store.
        self.asm.insert(ADDRESS, SITE, 32, 32, Width::W64);
        self.asm.store_field(ADDRESS, STATE, State::EXIT_REASON);
        self.store_guest_registers();
        self.asm.bind(self.leave_saved);
        let asm = &mut self.asm;
        asm.store_field(BUDGET, STATE, State::BUDGET);
        asm.store_field(FRAME_TOP, STATE, State::FRAME_TOP);
        // Guest calls still on the host stack are abandoned.
        asm.load_field(ADDRESS, STATE, State::HOST_STACK);
        asm.mov_to_stack(ADDRESS);
        for (index, first) in (19..28).step_by(2).enumerate() {
            asm.load_pair(first, first + 1, STACK, 16 + 16 * index as i32);
        }
        asm.load_pair_post(FRAME, LINK, STACK, SAVE_AREA);
        asm.ret();
    }

    fn emit_thunks(&mut self) {
        // Memory: address, operand, comparand and site in their registers.
        self.asm.bind(self.memory_thunk);
        self.asm.store_field(EXPECTED, STATE, State::EXPECTED);
        self.store_guest_registers();
        self.asm.store_pair_pre(LINK, ZERO, STACK, -16);
        self.asm.mov(1, SITE, Width::W32);
        self.asm.mov(2, ADDRESS, Width::W64);
        self.asm.mov(3, OPERAND, Width::W64);
        self.finish_thunk(State::MEMORY_CALLBACK);
        self.asm.load_field(ADDRESS, STATE, State::RESULT);
        self.asm.ret();

        self.asm.bind(self.helper_thunk);
        self.store_guest_registers();
        self.asm.store_pair_pre(LINK, ZERO, STACK, -16);
        self.asm.mov(1, SITE, Width::W32);
        self.finish_thunk(State::HELPER_CALLBACK);
        self.asm.ret();
    }

    /// Call the callback at `field` with the state and leave when it asks to.
    fn finish_thunk(&mut self, field: i32) {
        self.asm.mov(0, STATE, Width::W64);
        self.asm.load_field(ADDRESS, STATE, field);
        self.asm.blr(ADDRESS);
        self.asm.load_pair_post(LINK, ZERO, STACK, 16);
        self.asm.cbnz(0, self.leave_saved, Width::W64);
        self.load_guest_registers();
    }

    /// Call a thunk from guest code; a leaf function keeps its return address
    /// in the link register.
    fn call_thunk(&mut self, thunk: Label) {
        if self.leaf {
            self.asm.store_pair_pre(LINK, ZERO, STACK, -16);
        }
        self.asm.bl(thunk);
        if self.leaf {
            self.asm.load_pair_post(LINK, ZERO, STACK, 16);
        }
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
        let operations: usize = function
            .blocks
            .iter()
            .map(|block| block.operations.len() + 2)
            .sum();
        self.far = operations * OPERATION_BYTES > CONDITIONAL_REACH;
        self.near = operations * OPERATION_BYTES < BIT_TEST_REACH;
        self.leaf = !function.blocks.iter().any(|block| {
            matches!(block.end, End::Call { .. })
                || block
                    .operations
                    .iter()
                    .any(|operation| matches!(operation, Operation::Helper { .. }))
        });
        self.blocks = function
            .blocks
            .iter()
            .map(|_| self.asm.new_label())
            .collect();

        self.asm.bind(self.functions[index]);
        self.note(Position::Instruction(function.pc));
        if !self.leaf {
            self.asm.store_pair_pre(LINK, ZERO, STACK, -16);
        }
        if function.entry != 0 {
            self.asm.b(self.blocks[function.entry]);
        }
        for (position, block) in function.blocks.iter().enumerate() {
            self.block(position, block, plan)?;
            self.limit_cold_distance();
        }
        self.flush_cold_code();
        Ok(())
    }

    /// Place pending out-of-line code here, and jump over it, before a branch to
    /// it could exceed the reach of its encoding. The pending code can be much
    /// longer than the inline code that branches to it, so both count.
    fn limit_cold_distance(&mut self) {
        let Some(since) = self.cold_since else {
            return;
        };
        let inline = (self.asm.offset() - since) as usize;
        let pending = self.cold_accesses.len()
            + self.cold_locations.len()
            + self.unaligned_atomics.len()
            + self.cold_exits.len();
        if inline + pending * OPERATION_BYTES > CONDITIONAL_REACH {
            let resume = self.asm.new_label();
            self.asm.b(resume);
            self.flush_cold_code();
            self.asm.bind(resume);
        }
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
                self.adjust_budget(exit.refund, false);
            }
            self.exit(exit.reason, exit.site);
        }
        self.cold_since = None;
    }

    fn block(&mut self, position: usize, block: &Block, plan: &Plan) -> Result<(), LowerError> {
        self.asm.bind(self.blocks[position]);
        self.note(Position::Instruction(block.pc));
        if block.instructions != 0 {
            self.adjust_budget(block.instructions, true);
            let exit = self.cold_exit(EbpfExitReason::Budget, block.site, block.instructions);
            self.asm.b_cond(Condition::Lower, exit);
        }
        let mut starts = block.starts.as_slice();
        for (index, operation) in block.operations.iter().enumerate() {
            note_starts(&mut starts, index, self.asm.offset());
            self.operation(operation)?;
            self.limit_cold_distance();
        }
        note_starts(&mut starts, usize::MAX, self.asm.offset());
        self.end(position, &block.end, plan)
    }

    /// Charge or refund `instructions`, setting the flags when charging.
    fn adjust_budget(&mut self, instructions: u32, charge: bool) {
        let encodable = is_add_immediate(u64::from(instructions));
        match (encodable, charge) {
            (true, true) => {
                self.asm
                    .subs_immediate(BUDGET, BUDGET, instructions, Width::W64);
            }
            (true, false) => {
                self.asm
                    .add_immediate(BUDGET, BUDGET, instructions, Width::W64);
            }
            (false, _) => {
                self.asm.mov_constant(SITE, u64::from(instructions));
                if charge {
                    self.asm.subs(BUDGET, BUDGET, SITE, Width::W64);
                } else {
                    self.asm.add(BUDGET, BUDGET, SITE, Width::W64);
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Exits
    // ------------------------------------------------------------------

    /// Leave native code here.
    fn exit(&mut self, reason: EbpfExitReason, site: u32) {
        self.asm.mov_constant(ADDRESS, reason as u64);
        self.load_site(site);
        self.asm.b(self.leave);
    }

    /// Put the number of plan site `site` into `SITE`.
    fn load_site(&mut self, site: u32) {
        let number = u64::from(self.options.first_site) + u64::from(site);
        self.asm.mov_constant(SITE, number);
    }

    fn mark_cold(&mut self) {
        let offset = self.asm.offset();
        self.cold_since.get_or_insert(offset);
    }

    /// Label of an out-of-line exit.
    fn cold_exit(&mut self, reason: EbpfExitReason, site: u32, refund: u32) -> Label {
        self.mark_cold();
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
            End::Call { callee, next, site } => self.call(position, callee, next, site, plan),
            End::Return { site } => self.guest_return(site),
            End::Step { site } => self.exit(EbpfExitReason::Step, site),
        }
        Ok(())
    }

    fn jump(&mut self, position: usize, target: Edge, site: u32) {
        match target {
            Edge::Block(index) if index == position + 1 => {}
            Edge::Block(index) => self.asm.b(self.blocks[index]),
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
        // Fall through to the next block where one of the edges allows it.
        if taken == Edge::Block(position + 1) && otherwise != taken {
            let relation = compare.relation.negate();
            let inverted = Compare {
                relation,
                ..compare
            };
            self.branch(position, inverted, otherwise, taken, site);
            return;
        }
        match taken {
            Edge::Block(index) if self.far => {
                let skip = self.asm.new_label();
                let inverted = Compare {
                    relation: compare.relation.negate(),
                    ..compare
                };
                self.branch_if(inverted, skip);
                self.asm.b(self.blocks[index]);
                self.asm.bind(skip);
            }
            Edge::Block(index) => self.branch_if(compare, self.blocks[index]),
            Edge::Invalid => {
                let exit = self.cold_exit(EbpfExitReason::Step, site, 0);
                self.branch_if(compare, exit);
            }
        }
        self.jump(position, otherwise, site);
    }

    /// Push a frame, move `r10`, and enter the callee.
    fn call(&mut self, position: usize, callee: Callee, next: usize, site: u32, plan: &Plan) {
        let exit = match callee {
            Callee::Invalid => {
                self.exit(EbpfExitReason::Call, site);
                return;
            }
            _ => self.cold_exit(EbpfExitReason::Call, site, 0),
        };
        self.asm.load_field(TEMP0, STATE, State::FRAME_LIMIT);
        self.asm.cmp(FRAME_TOP, TEMP0, Width::W64);
        self.asm.b_cond(Condition::HigherOrSame, exit);
        match callee {
            Callee::Register(register) => self.find_register_target(register, exit),
            Callee::External(target) => self.find_known_target(target, exit),
            Callee::Function(_) | Callee::Invalid => {}
        }

        let asm = &mut self.asm;
        debug_assert_eq!((CALL_FRAME_REGISTERS, CALL_FRAME_POINTER), (0, 32));
        asm.store_pair_post(6, 7, FRAME_TOP, 16);
        asm.store_pair_post(8, 9, FRAME_TOP, 16);
        asm.mov_constant(TEMP0, plan.sites[site as usize].next_pc);
        asm.store_pair_post(10, TEMP0, FRAME_TOP, 16);

        let step = self.options.config.frame_pointer_step();
        self.add_constant(10, 10, step);
        if let Some(window) = self.options.window {
            self.add_constant(WINDOW, WINDOW, window.host_step as u64);
            let (field, outside) = if window.host_step < 0 {
                (State::WINDOW_LOW, Condition::Lower)
            } else {
                (State::WINDOW_HIGH, Condition::Higher)
            };
            self.asm.load_field(TEMP0, STATE, field);
            self.asm.cmp(WINDOW, TEMP0, Width::W64);
            let exit = self.cold_exit(EbpfExitReason::Window, site, 0);
            self.asm.b_cond(outside, exit);
        }
        match callee {
            Callee::Function(index) => self.asm.bl(self.functions[index]),
            _ => self.asm.blr(OPERAND),
        }
        self.jump(position, Edge::Block(next), site);
    }

    /// Look up the native entry of the function at `target` into `OPERAND`.
    fn find_known_target(&mut self, target: u64, unknown: Label) {
        let offset = EbpfCallTarget::index(target) * size_of::<EbpfCallTarget>();
        self.asm.load_field(OPERAND, STATE, State::CALL_TABLE);
        self.add_constant(OPERAND, OPERAND, offset as u64);
        self.asm.load_pair(EXPECTED, OPERAND, OPERAND, 0);
        self.asm.mov_constant(SITE, target);
        self.asm.cmp(EXPECTED, SITE, Width::W64);
        self.asm.b_cond(Condition::NotEqual, unknown);
    }

    /// Look up the native entry of the function in `register` into `OPERAND`.
    fn find_register_target(&mut self, register: u8, unknown: Label) {
        let asm = &mut self.asm;
        let mut target = register;
        if self.options.config.dialect.is_solana() {
            // CALLX drops the low three bits of the address.
            asm.shift_right(ADDRESS, register, 3, Width::W64);
            asm.shift_left(ADDRESS, ADDRESS, 3, Width::W64);
            target = ADDRESS;
        }
        let index_bits = CALL_TABLE_ENTRIES.trailing_zeros();
        asm.extract(SITE, target, 3, index_bits, Width::W64);
        asm.load_field(OPERAND, STATE, State::CALL_TABLE);
        asm.add_shifted(OPERAND, OPERAND, SITE, 4);
        asm.load_pair(EXPECTED, OPERAND, OPERAND, 0);
        asm.cmp(EXPECTED, target, Width::W64);
        asm.b_cond(Condition::NotEqual, unknown);
    }

    /// Pop the frame that the matching native call pushed.
    fn guest_return(&mut self, site: u32) {
        let exit = self.cold_exit(EbpfExitReason::Return, site, 0);
        self.asm.cmp(FRAME_TOP, FRAME_BASE, Width::W64);
        self.asm.b_cond(Condition::Equal, exit);
        let asm = &mut self.asm;
        asm.load_pair_pre(6, 7, FRAME_TOP, -CALL_FRAME_BYTES);
        asm.load_pair(8, 9, FRAME_TOP, 16);
        asm.load_field(10, FRAME_TOP, CALL_FRAME_POINTER);
        if let Some(window) = self.options.window {
            self.add_constant(WINDOW, WINDOW, (window.host_step as u64).wrapping_neg());
        }
        if !self.leaf {
            self.asm.load_pair_post(LINK, ZERO, STACK, 16);
        }
        self.asm.ret();
    }

    /// Call the helper of `site`.
    fn helper(&mut self, site: u32) {
        self.load_site(site);
        self.call_thunk(self.helper_thunk);
    }

    /// Exit of a trapping operation in the block.
    fn trap(&mut self, reason: EbpfExitReason, site: u32) -> Label {
        self.cold_exit(reason, site, 0)
    }
}
