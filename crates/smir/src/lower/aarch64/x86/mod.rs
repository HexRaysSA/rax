//! x86-64 and i386 guest regions on an AArch64 host.
//!
//! [`lower_x86_region`] translates a region whose SMIR blocks hold one guest
//! instruction each (`FunctionAttrs::x86_instruction_retirement`). It never
//! refuses a region because of one instruction: whatever has no native form
//! runs through the interpreter call in `Aarch64GuestRegs::insn_fallback_fn`,
//! and the region continues behind it.
//!
//! # Host registers
//!
//! | Register | Contents |
//! |---|---|
//! | X0..X15 | RAX..R15 |
//! | X16, X17, X30 | scratch within one operation |
//! | X19..X22, X29 | virtual registers of the current instruction |
//! | X23 | AF in bit 4 |
//! | X24 | a byte whose even parity is PF |
//! | X25, X26 | fast TLB for reads and for writes |
//! | X27 | retired guest instructions |
//! | X28 | [`Aarch64GuestRegs`] |
//! | V0..V15 | XMM0..XMM15 in a region with vector instructions |
//! | V16..V31 | scratch, and values that vector instructions keep for later ones |
//! | NZCV | SF, ZF, CF and OF, where C equals CF |
//!
//! The entry trampoline loads and stores the general-purpose registers and
//! NZCV. Vector regions load and store V0 to V15 themselves. Every region saves
//! X30 in its own frame, whose size is the same for all of them.
//!
//! # Precise state
//!
//! An operation that can leave an instruction does so before any guest register
//! or flag of the instruction has changed. Guest register writes that precede
//! the last such operation go to a temporary until it has completed, and flag
//! writes move behind it. The interpreter can therefore repeat an instruction
//! from its beginning at every exit.

mod alu;
mod asm;
mod atomic;
mod bits;
mod control;
mod entry;
mod exchange;
mod legacy;
mod liveness;
mod memory;
mod muldiv;
mod peel;
mod privileged;
mod shift;
mod state;
mod string;
mod system;
mod thunks;
mod vector;
mod windows;

use std::collections::{HashMap, HashSet};

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::x86_guest::X86A64HelperOp;
use crate::ir::ops::SmirOp;
use crate::ir::types::{BlockId, Condition, OpWidth, VReg, VirtualId};
use crate::ir::{SmirBlock, SmirFunction, Terminator};
use crate::lower::LowerError;

use super::{Aarch64Lowerer, ResolvedTsoStrategy};
use asm::{Asm, AsmMark, Label, SP};
use state::{ALL, ExtendedRegister, StaticState};

/// Scratch registers of a single operation. `S2` is the link register, which
/// the region saves in its frame.
const S0: u8 = 16;
const S1: u8 = 17;
const S2: u8 = 30;
/// Registers for the virtual registers of one instruction. The C calling
/// convention preserves them across helper calls.
const TEMPS: [u8; 5] = [19, 20, 21, 22, 29];
const AF_HOME: u8 = 23;
const PF_HOME: u8 = 24;
const READ_TLB: u8 = 25;
const WRITE_TLB: u8 = 26;
const RETIRED: u8 = 27;
const STATE: u8 = super::A64_STATE_REG;

/// Frame offsets. Every region uses the same frame, so that one region can
/// continue in another without returning to the trampoline.
mod frame {
    /// Bytes for virtual registers that do not live in host registers.
    pub const VIRTUALS_SIZE: usize = 1024;
    /// Return address of the entry trampoline.
    pub const LINK: usize = VIRTUALS_SIZE;
    /// Return address of the active thunk.
    pub const THUNK_LINK: usize = LINK + 8;
    /// Arguments of thunks that do not fit into scratch registers.
    pub const ARG0: usize = LINK + 16;
    pub const ARG1: usize = LINK + 24;
    pub const ARG2: usize = LINK + 32;
    /// NZCV across a helper call.
    pub const NZCV: usize = LINK + 40;
    pub const SIZE: usize = LINK + 48;
}

const _: () = assert!(frame::SIZE % 16 == 0);

/// Largest region, limited by the immediate of the budget check.
pub const MAX_REGION_INSTRUCTIONS: usize = 4095;

/// How a guest instruction executes on this host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum X86A64InstructionClass {
    /// Host instructions, with helpers only for rare inputs.
    Native,
    /// A runtime helper performs the operation.
    Helper,
    /// The interpreter runs the instruction and the region continues.
    Callout,
    /// The region ends in front of the instruction.
    Exit,
}

/// Properties of a region that its SMIR graph does not contain.
#[derive(Clone, Debug, Default)]
pub struct X86A64RegionOptions {
    /// Blocks in front of which the region ends, with their guest PCs.
    pub exits: HashMap<BlockId, u64>,
    /// Blocks that the interpreter runs whatever their operations are, for
    /// example because the lifter does not know their instruction.
    pub callouts: HashSet<BlockId>,
    /// Run every instruction that accesses memory through the interpreter.
    pub no_memory: bool,
    /// Run every call, return and indirect branch through the interpreter.
    pub no_control_transfer: bool,
    /// The guest runs outside 64-bit mode.
    pub mode32: bool,
    /// Intel APX is enabled.
    pub apx: bool,
    /// AMD TBM is enabled and the mode of the CPU permits it.
    pub tbm: bool,
    /// Ordering of plain guest accesses if other vCPUs run concurrently.
    pub tso: ResolvedTsoStrategy,
    /// Continue in other regions through the tables at
    /// `X86A64ExtState::jump_tables` instead of returning to the dispatcher.
    pub jump_cache: bool,
    /// MXCSR has an unmasked exception, which only a helper can detect before
    /// it writes a result.
    pub exact_fp: bool,
}

/// Machine code of one region.
#[derive(Debug)]
pub struct X86A64RegionCode {
    pub code: Vec<u8>,
    /// Entry for the trampoline, which allocates the region frame.
    pub entry_offset: usize,
    /// Entry for another region of the same kind, with the frame already
    /// allocated. The kinds are regions with and without `uses_vectors`.
    pub chain_offset: usize,
    /// Like `chain_offset`, for a region of the other kind.
    pub crossing_offset: usize,
    /// Class of each block, in emission order.
    pub instructions: Vec<(BlockId, X86A64InstructionClass)>,
    /// Why the emitter left an instruction to the interpreter.
    pub refusals: Vec<(BlockId, LowerError)>,
    /// Upper bound of the instructions between two budget checks.
    pub max_slice_instructions: u32,
    /// The region keeps XMM registers in V0..V15.
    pub uses_vectors: bool,
    /// Descriptors that the code points to. They must live as long as the code.
    pub helper_ops: Vec<Box<X86A64HelperOp>>,
}

/// The instruction can continue at the PC in the fourth argument, too.
pub const X86_CALLOUT_HAS_ALTERNATIVE: u64 = 1 << 0;
/// The operand at the address in the sixth argument, which the instruction
/// writes or reads and writes, missed the fast TLB. This is its only memory
/// operand.
pub const X86_CALLOUT_WRITE_MISS: u64 = 1 << 1;
/// Leave the region behind the instruction, wherever execution continues.
pub const X86_CALLOUT_NO_SUCCESSOR: u64 = 1 << 2;
/// The instruction has no native form, so that the interpreter always runs it.
pub const X86_CALLOUT_PLANNED: u64 = 1 << 3;
/// The region keeps vector registers in host registers and needs them in the
/// register file to continue.
pub const X86_CALLOUT_VECTORS: u64 = 1 << 4;
/// The instruction is `0F 05`, SYSCALL, of 64-bit code.
pub const X86_CALLOUT_SYSCALL: u64 = 1 << 5;
/// The instruction is `48 0F 07`, SYSRET to 64-bit code.
pub const X86_CALLOUT_SYSRET: u64 = 1 << 6;
/// The instruction is `48 CF`, IRETQ.
pub const X86_CALLOUT_IRET: u64 = 1 << 7;
/// The instruction is REP MOVS with 64-bit addresses and without a segment base.
/// [`X86_CALLOUT_SIZE_SHIFT`] is the position of its element size.
pub const X86_CALLOUT_MOVS: u64 = 1 << 8;
/// The instruction is REP STOS with 64-bit addresses. Its element size is that
/// of [`X86_CALLOUT_MOVS`].
pub const X86_CALLOUT_STOS: u64 = 1 << 9;
/// Position of log2 of the number of bytes in an element, which has two bits.
pub const X86_CALLOUT_SIZE_SHIFT: u32 = 10;
/// Like [`X86_CALLOUT_WRITE_MISS`] for an operand that the instruction only
/// reads.
pub const X86_CALLOUT_READ_MISS: u64 = 1 << 12;

/// Runs the instruction at `guest_pc` through the interpreter, or the one that
/// `info` names through a function of the runtime.
///
/// `x[0..16]`, `nzcv`, `x[23]` (AF in bit 4), `x[24]` (PF as the even parity of
/// the low byte), `x[27]` (retired instructions) and `x86_flags_shadow` hold the
/// guest state. The function updates them, with 1 or 3 in the low byte of
/// `x[24]`, and may replace `read_tlb_ptr` and `write_tlb_ptr`. Native code
/// accounts for the instruction itself in `x[27]` if the region continues.
/// `vectors_active` tells whether the vector state is there, too. It must be if
/// a region with [`X86_CALLOUT_VECTORS`] continues.
///
/// Returns 1 if execution continues at `next_pc` and 2 if it continues at
/// `alternative_pc`. With 0 the region ends: the function has then set `pc`,
/// `exit_reason` and the final `x[27]`, cleared `vectors_active` if it has taken
/// the vector state, and set `continuation` of `X86A64ExtState` to the region
/// that comes next or to 0.
pub type X86A64Callout = unsafe extern "C" fn(
    state: *mut Aarch64GuestRegs,
    guest_pc: u64,
    next_pc: u64,
    alternative_pc: u64,
    info: u64,
    address: u64,
) -> u64;

fn unsupported(op: impl Into<String>) -> LowerError {
    LowerError::UnsupportedOp { op: op.into() }
}

/// Width of a general-purpose operation in bits.
fn scalar_bits(width: OpWidth) -> Result<u32, LowerError> {
    match width {
        OpWidth::W128 => Err(unsupported("128-bit scalar operation")),
        width => Ok(width.bits()),
    }
}

/// Emission state of the current instruction.
#[derive(Default)]
struct Instruction {
    /// Index into [`RegionEmitter::records`].
    record: usize,
    block: Option<BlockId>,
    op_index: usize,
    /// Last operation that can leave the instruction early.
    last_exit: Option<usize>,
    /// Index of the last operation that names each register.
    last_use: HashMap<VReg, usize>,
    virtuals: HashMap<VirtualId, u8>,
    /// Guest registers whose new value waits in a temporary.
    renames: Vec<(u8, u8)>,
    /// APX registers that the instruction has loaded or written.
    extended: Vec<ExtendedRegister>,
    /// Bit set of allocated [`TEMPS`].
    temps: u32,
    /// Flags that are read after the current operation.
    live_after: u8,
    parity_defined: bool,
    auxiliary_defined: bool,
    /// Operand that the instruction reads and writes back.
    read_modify_write: Option<memory::ReadModifyWrite>,
    /// Register with the host address of that operand after its load.
    host_operand: Option<u8>,
    is_last_op: bool,
    /// Condition that the last operation evaluates for the terminator, and the
    /// register that names its result.
    branch_condition: Option<(Condition, VReg)>,
    uses_helper: bool,
}

/// What cold code needs to know about an instruction.
struct InstructionRecord {
    guest_pc: u64,
    /// PC after the instruction if it has a single successor.
    next_pc: Option<u64>,
    /// Head of the code that follows the operations of the instruction.
    end: Label,
    end_state: StaticState,
    parity_defined: bool,
    auxiliary_defined: bool,
    /// Cold code of this instruction resumes at `end`.
    resumed: bool,
    /// `X86_CALLOUT_PLANNED` if the instruction has no native form, and the bits
    /// that name an instruction for the runtime.
    callout_info: u64,
}

/// Operand that missed the fast TLB before the instruction had any effect. The
/// interpreter runs the instruction, and the runtime fills the entry.
#[derive(Clone, Copy)]
struct MissedAccess {
    address: memory::EffectiveAddress,
    write: bool,
}

/// Code behind the region body, entered in a known static state.
struct ColdStub {
    label: Label,
    state: StaticState,
    kind: ColdKind,
}

enum ColdKind {
    /// Reach the canonical state and continue at a block.
    Edge(BlockId),
    /// Leave the region.
    Exit {
        guest_pc: u64,
        reason: u64,
    },
    /// Run the instruction through the interpreter and resume behind it.
    Callout {
        record: usize,
        access: Option<MissedAccess>,
    },
    Load {
        record: usize,
        access: memory::ColdLoad,
    },
    Store {
        record: usize,
        access: memory::ColdStore,
    },
    /// Accesses without natural alignment under software TSO.
    UnalignedLoad(memory::ColdLoad),
    UnalignedStore(memory::ColdStore),
    /// An access that needs a lookup of its own with the complete test, because
    /// its window cannot be used or its operand has no natural alignment. The
    /// register is the one of a window that begins here.
    SeparateLoad {
        record: usize,
        access: memory::ColdLoad,
        opened: Option<u8>,
    },
    SeparateStore {
        record: usize,
        access: memory::ColdStore,
        opened: Option<u8>,
    },
    /// The same for [`RegionEmitter::emit_writable_address`].
    SeparateAddress {
        record: usize,
        access: memory::ColdAddress,
        opened: Option<u8>,
    },
}

struct RegionEmitter<'f> {
    asm: Asm,
    function: &'f SmirFunction,
    options: &'f X86A64RegionOptions,
    /// Blocks that the interpreter is known to run.
    known_callouts: HashSet<BlockId>,
    /// Flags that each block or its successors read before defining them.
    live_in: HashMap<BlockId, u8>,
    runs: windows::Runs,
    /// Heads of the blocks that branches reach.
    heads: HashMap<BlockId, Label>,
    state: StaticState,
    insn: Instruction,
    records: Vec<InstructionRecord>,
    cold: Vec<ColdStub>,
    thunks: thunks::Thunks,
    classes: Vec<(BlockId, X86A64InstructionClass)>,
    refusals: Vec<(BlockId, LowerError)>,
    /// Upper bound of the instructions between two budget checks.
    slice: u32,
    uses_vectors: bool,
    vectors: vector::VectorState,
}

/// Lower one x86 region. If it has x87 instructions, the code must run only
/// while CR0.EM and CR0.TS are clear.
///
/// Fails only if `function` is not a region of single-instruction blocks or if
/// the code exceeds the reach of host branches.
pub fn lower_x86_region(
    function: &SmirFunction,
    options: &X86A64RegionOptions,
) -> Result<X86A64RegionCode, LowerError> {
    if !function.attrs.x86_instruction_retirement {
        return Err(unsupported("x86 region without instruction blocks"));
    }
    crate::ir::validate_x86_retirement(function, &options.exits).map_err(unsupported)?;

    // Whether an instruction needs the interpreter shows only when it is
    // emitted. The interpreter can observe flags that liveness then regarded as
    // dead, so repeat the emission if that changes the liveness.
    let mut callouts = options.callouts.clone();
    let (code, loops) = loop {
        let mut emitter =
            RegionEmitter::new(function, options, &callouts, vector::LoopPlan::default());
        let code = emitter.emit_region()?;
        let known = callouts.len();
        callouts.extend(emitter.callouts());
        if callouts.len() == known
            || liveness::live_in(function, options, &callouts) == emitter.live_in
        {
            break (code, emitter.vector_loop_plan());
        }
    };
    if loops.is_empty() {
        return Ok(code);
    }

    // The code shows which vector values the loops use and what is zero in each
    // iteration. Emit the region again with this knowledge.
    let peeled = peel::peel_loops(function, &options.exits, &callouts, loops.clearing_loops());
    let function = peeled.as_ref().unwrap_or(function);
    let mut emitter = RegionEmitter::new(function, options, &callouts, loops);
    let result = emitter.emit_region();
    let is_complete =
        emitter.callouts().all(|id| callouts.contains(&id)) && emitter.vectors.has_all_loop_edges();
    Ok(match result {
        Ok(optimized) if is_complete => X86A64RegionCode {
            // Without the copies of instructions.
            instructions: code.instructions,
            ..optimized
        },
        _ => code,
    })
}

impl<'f> RegionEmitter<'f> {
    /// `callouts` has the blocks that the interpreter is known to run.
    fn new(
        function: &'f SmirFunction,
        options: &'f X86A64RegionOptions,
        callouts: &HashSet<BlockId>,
        loops: vector::LoopPlan,
    ) -> Self {
        let mut lowerer = Aarch64Lowerer::new();
        lowerer.set_tso_strategy(options.tso);
        lowerer.set_x86_vector_mode32(options.mode32);
        lowerer.set_x86_exact_fp(options.exact_fp);
        lowerer.set_x86_x87_enabled(true);
        let mut asm = Asm::new(lowerer);
        let thunks = thunks::Thunks::new(&mut asm);
        Self {
            asm,
            function,
            options,
            known_callouts: callouts.clone(),
            live_in: liveness::live_in(function, options, callouts),
            runs: windows::Runs::default(),
            heads: HashMap::new(),
            state: StaticState::CANONICAL,
            insn: Instruction::default(),
            records: Vec::new(),
            cold: Vec::new(),
            thunks,
            classes: Vec::new(),
            refusals: Vec::new(),
            slice: 0,
            uses_vectors: false,
            vectors: vector::VectorState::new(loops),
        }
    }

    /// Emitted blocks that the interpreter runs.
    fn callouts(&self) -> impl Iterator<Item = BlockId> {
        let classes = self.classes.iter();
        classes.filter_map(|(id, class)| (*class == X86A64InstructionClass::Callout).then_some(*id))
    }

    fn emit_region(&mut self) -> Result<X86A64RegionCode, LowerError> {
        let order = self.block_order();
        let predecessors = self.predecessor_counts(&order);
        if order.len() > MAX_REGION_INSTRUCTIONS {
            return Err(unsupported("x86 region with too many instructions"));
        }
        self.slice = self.longest_slice(&order);
        self.runs = windows::Runs::new(
            self.function,
            &order,
            &predecessors,
            self.options,
            &self.known_callouts,
        );

        // Whether the region has vector code shows only at its end, where the
        // entries follow.
        let body = self.asm.label();
        self.asm.bind(body);
        let chain_offset = self.asm.position();
        self.emit_safepoint(self.block_pc(self.function.entry)?);

        let mut falls_through = true;
        for (index, id) in order.iter().copied().enumerate() {
            let sole_predecessor = index != 0 && falls_through && predecessors[&id] == 1;
            if !sole_predecessor {
                if falls_through {
                    self.settle(self.live_in[&id]);
                }
                let head = self.head(id);
                self.asm.bind(head);
                self.state = StaticState::CANONICAL;
                self.enter_vector_block(id, predecessors[&id]);
            }
            let next = order.get(index + 1).copied();
            falls_through = self.emit_block(id, next)?;
            if let Some(block) = self.function.get_block(id) {
                let successors = control::region_successors(&block.terminator);
                self.vectors.leave_block(&successors);
            }
        }
        if falls_through {
            return Err(LowerError::Internal(
                "x86 region body runs into its cold code".into(),
            ));
        }

        while !self.cold.is_empty() {
            for stub in std::mem::take(&mut self.cold) {
                self.emit_cold_stub(stub)?;
            }
        }
        self.emit_vector_tail()?;
        self.emit_thunks();
        let entries = self.emit_entries(body);
        self.asm.resolve()?;
        Ok(X86A64RegionCode {
            code: self.asm.lowerer.code.as_slice().to_vec(),
            entry_offset: entries.trampoline,
            chain_offset,
            crossing_offset: entries.crossing,
            max_slice_instructions: self.slice,
            instructions: self.classes.clone(),
            refusals: std::mem::take(&mut self.refusals),
            uses_vectors: self.uses_vectors,
            helper_ops: self.take_helper_ops(),
        })
    }

    fn block(&self, id: BlockId) -> Result<&'f SmirBlock, LowerError> {
        self.function
            .get_block(id)
            .ok_or_else(|| LowerError::Internal(format!("x86 region without block {id:?}")))
    }

    /// Guest PC of a block. A frontier has its PC in the exit table.
    fn block_pc(&self, id: BlockId) -> Result<u64, LowerError> {
        if let Some(pc) = self.options.exits.get(&id) {
            return Ok(*pc);
        }
        self.block(id).map(|block| block.guest_pc)
    }

    fn head(&mut self, id: BlockId) -> Label {
        if let Some(label) = self.heads.get(&id) {
            return *label;
        }
        let label = self.asm.label();
        self.heads.insert(id, label);
        label
    }

    /// Order the reachable blocks so that the likely successor of each block
    /// follows it: the target of a jump and the fall-through path of a branch.
    fn block_order(&self) -> Vec<BlockId> {
        let mut order = Vec::with_capacity(self.function.blocks.len());
        let mut placed = HashSet::new();
        let mut pending = vec![self.function.entry];
        while let Some(start) = pending.pop() {
            let mut current = Some(start);
            while let Some(id) = current.take() {
                // A frontier has no code of its own, except as the entry.
                let frontier = self.options.exits.contains_key(&id);
                if (frontier && id != self.function.entry) || !placed.insert(id) {
                    break;
                }
                order.push(id);
                if frontier {
                    break;
                }
                let Some(block) = self.function.get_block(id) else {
                    break;
                };
                match &block.terminator {
                    Terminator::Branch { target } => current = Some(*target),
                    Terminator::CondBranch {
                        true_target,
                        false_target,
                        ..
                    } => {
                        // The first iteration of a loop can have its own code.
                        let begins_loop = self.is_planned_vector_loop(*true_target);
                        let (next, later) = if begins_loop {
                            (true_target, false_target)
                        } else {
                            (false_target, true_target)
                        };
                        pending.push(*later);
                        current = Some(*next);
                    }
                    // A callee returns through the dispatcher or the jump
                    // cache, not through an edge of this region.
                    _ => {}
                }
            }
        }
        order
    }

    /// Instructions on the longest path between two budget checks. Every edge
    /// that does not increase the guest PC has a check, so the other edges form
    /// no cycle and a pass in descending address order sees successors first.
    fn longest_slice(&self, order: &[BlockId]) -> u32 {
        let mut blocks: Vec<&SmirBlock> = order
            .iter()
            .filter(|id| !self.options.exits.contains_key(id))
            .filter_map(|id| self.function.get_block(*id))
            .collect();
        blocks.sort_by_key(|block| std::cmp::Reverse(block.guest_pc));
        let mut lengths: HashMap<BlockId, u32> = HashMap::with_capacity(blocks.len());
        for block in blocks {
            let rest = control::region_successors(&block.terminator)
                .iter()
                .filter(|target| !self.is_backward(block, **target))
                .filter_map(|target| lengths.get(target))
                .max();
            lengths.insert(block.id, 1 + rest.copied().unwrap_or(0));
        }
        lengths.into_values().max().unwrap_or(0)
    }

    fn predecessor_counts(&self, order: &[BlockId]) -> HashMap<BlockId, usize> {
        let mut counts: HashMap<BlockId, usize> = order.iter().map(|id| (*id, 0)).collect();
        for block in order.iter().filter_map(|id| self.function.get_block(*id)) {
            for target in control::region_successors(&block.terminator) {
                if let Some(count) = counts.get_mut(&target) {
                    *count += 1;
                }
            }
        }
        counts
    }

    /// Emit one guest instruction. Returns whether control reaches the code
    /// that is emitted next, which is the head of `next`.
    fn emit_block(&mut self, id: BlockId, next: Option<BlockId>) -> Result<bool, LowerError> {
        if let Some(guest_pc) = self.options.exits.get(&id).copied() {
            self.classes.push((id, X86A64InstructionClass::Exit));
            self.emit_exit(guest_pc, Aarch64GuestRegs::EXIT_REASON_FRONTIER);
            return Ok(false);
        }
        let block = self.block(id)?;
        if self.options.callouts.contains(&id) {
            self.classes.push((id, X86A64InstructionClass::Callout));
            return self.emit_planned_callout(block, next);
        }

        let mark = self.asm.mark();
        let state = self.state;
        let cold = self.cold.len();
        let records = self.records.len();
        let uses_vectors = self.uses_vectors;
        match self.emit_instruction(block, next) {
            Ok(falls_through) => {
                let class = if self.insn.uses_helper {
                    X86A64InstructionClass::Helper
                } else {
                    X86A64InstructionClass::Native
                };
                self.classes.push((id, class));
                Ok(falls_through)
            }
            Err(LowerError::Internal(message)) => Err(LowerError::Internal(message)),
            Err(refusal) => {
                self.refusals.push((id, refusal));
                self.rollback(&mark);
                self.state = state;
                self.cold.truncate(cold);
                self.records.truncate(records);
                self.uses_vectors = uses_vectors;
                self.classes.push((id, X86A64InstructionClass::Callout));
                self.emit_planned_callout(block, next)
            }
        }
    }

    /// Retract an abandoned instruction together with the labels it created.
    fn rollback(&mut self, mark: &AsmMark) {
        self.asm.rollback(mark);
        self.heads.retain(|_, label| mark.has_label(*label));
        self.thunks.forget_labels_after(mark);
    }

    fn begin_instruction(&mut self, block: &SmirBlock) -> Result<(), LowerError> {
        let next_pc = match &block.terminator {
            Terminator::Branch { target } => Some(self.block_pc(*target)?),
            _ => None,
        };
        let end = self.asm.label();
        self.insn = Instruction {
            record: self.records.len(),
            block: Some(block.id),
            ..Instruction::default()
        };
        self.records.push(InstructionRecord {
            guest_pc: block.guest_pc,
            next_pc,
            end,
            end_state: StaticState::CANONICAL,
            parity_defined: false,
            auxiliary_defined: false,
            resumed: false,
            callout_info: 0,
        });
        Ok(())
    }

    /// Emit an instruction from its operations. After an error other than
    /// `Internal` the caller has to retract what was emitted.
    fn emit_instruction(
        &mut self,
        block: &SmirBlock,
        next: Option<BlockId>,
    ) -> Result<bool, LowerError> {
        if !block.phis.is_empty() {
            return Err(unsupported("x86 instruction with a phi"));
        }
        self.begin_instruction(block)?;
        if let Some(instruction) = self.legacy_instruction(block) {
            self.insn.live_after =
                liveness::live_out(block, self.function, &self.live_in, self.options);
            self.emit_legacy_instruction(instruction)?;
            return self.emit_terminator(block, next);
        }
        if vector::is_vector_instruction(&block.ops) {
            let live_out = liveness::live_out(block, self.function, &self.live_in, self.options);
            self.emit_vector_instruction(block, live_out)?;
            self.insn.live_after = live_out;
            return self.emit_terminator(block, next);
        }
        let plan = liveness::plan(block);
        if !plan.is_restartable() {
            return Err(unsupported("x86 instruction with effects before a check"));
        }
        let ops = &plan.ops;
        self.insn.last_exit = plan.last_exit;
        self.insn.read_modify_write = plan.read_modify_write;
        self.insn.last_use = plan.last_uses(block);

        let live_out = liveness::live_out(block, self.function, &self.live_in, self.options);
        let live = plan.live_around_ops(live_out);
        let start = self.asm.position();
        self.load_extended(ops.iter().flat_map(|op| op.kind.source_vregs()))?;
        let mut index = 0;
        while index < ops.len() {
            let fused = self.fused_ops(&ops[index..]);
            self.insn.op_index = index + fused - 1;
            self.insn.is_last_op = index + fused == ops.len();
            self.insn.live_after = live[index + fused];
            self.drop_dead_flags(live[index]);
            self.emit_op(&ops[index..index + fused])?;
            index += fused;
            self.finish_ops_before(index);
        }
        self.commit_extended();
        self.vectors
            .check_scalar_code(&self.asm.lowerer.code.as_slice()[start..]);
        self.insn.live_after = live_out;
        self.emit_terminator(block, next)
    }

    /// Release what only the operations before `index` need.
    fn finish_ops_before(&mut self, index: usize) {
        if self.insn.last_exit.is_none_or(|last| last < index) {
            self.commit_renames();
        }
        let insn = &mut self.insn;
        let last_use = &insn.last_use;
        let is_used = |reg: &VReg| last_use.get(reg).is_some_and(|last| *last >= index);
        let temps = &mut insn.temps;
        insn.virtuals.retain(|id, temp| {
            let needed = is_used(&VReg::Virtual(*id));
            if !needed {
                *temps &= !(1 << *temp);
            }
            needed
        });
        // Memory still holds the APX registers that the instruction only reads.
        insn.extended.retain(|register| {
            let needed = register.is_written() || is_used(&register.vreg());
            if !needed {
                *temps &= !(1 << register.temp());
            }
            needed
        });
    }

    /// Bind the point where cold code of this instruction resumes.
    fn end_instruction(&mut self) {
        let index = self.insn.record;
        if self.records[index].resumed {
            self.make_flags_rebuildable();
        }
        let record = &mut self.records[index];
        record.end_state = self.state;
        record.parity_defined = self.insn.parity_defined;
        record.auxiliary_defined = self.insn.auxiliary_defined;
        self.asm.bind(record.end);
    }

    /// Run the instruction through the interpreter as part of the hot path.
    fn emit_planned_callout(
        &mut self,
        block: &SmirBlock,
        next: Option<BlockId>,
    ) -> Result<bool, LowerError> {
        self.begin_instruction(block)?;
        self.settle(ALL);
        self.vectors.forget_registers();
        let record = self.insn.record;
        self.records[record].callout_info = X86_CALLOUT_PLANNED | self.transfer_name(block);
        let end = self.records[record].end;
        self.asm.bind(end);
        match &block.terminator {
            Terminator::Branch { target } => {
                self.emit_callout_call(record, None, None);
                self.state.retired = 1;
                self.emit_edge(block, *target, next)
            }
            Terminator::CondBranch {
                true_target,
                false_target,
                ..
            } => {
                self.records[record].next_pc = Some(self.block_pc(*false_target)?);
                let taken_pc = self.block_pc(*true_target)?;
                self.emit_callout_call(record, Some(taken_pc), None);
                self.state.retired = 1;
                // The call returns 1 for the first and 2 for the second PC.
                let encoded = self.asm.try_addsub_imm(true, true, false, S0, S0, 1);
                debug_assert!(encoded);
                let taken = self.cold_stub(ColdKind::Edge(*true_target));
                self.asm.cbnz(true, S0, taken);
                self.emit_edge(block, *false_target, next)
            }
            // The thunk leaves the region for the PC the interpreter reached.
            _ => {
                self.emit_callout_call(record, None, None);
                Ok(false)
            }
        }
    }

    /// Bit that names the instruction of `block` for [`X86A64Callout`] if it is a
    /// frequent transfer between privilege levels, and 0 otherwise.
    fn transfer_name(&self, block: &SmirBlock) -> u64 {
        let key = (block.id, block.guest_pc);
        let Some(source) = self.function.x86_instruction_bytes.get(&key) else {
            return 0;
        };
        if self.options.mode32 {
            return 0;
        }
        // An instruction that the lifter refuses comes with the bytes behind it.
        match source.as_slice() {
            [0x0F, 0x05, ..] => X86_CALLOUT_SYSCALL,
            [0x48, 0x0F, 0x07, ..] => X86_CALLOUT_SYSRET,
            [0x48, 0xCF, ..] => X86_CALLOUT_IRET,
            _ => 0,
        }
    }

    /// Queue cold code that starts in the current static state.
    fn cold_stub(&mut self, kind: ColdKind) -> Label {
        let label = self.asm.label();
        self.cold.push(ColdStub {
            label,
            state: self.state,
            kind,
        });
        label
    }

    /// Queue a stub that runs the current instruction through the interpreter.
    fn cold_callout(&mut self, access: Option<MissedAccess>) -> Label {
        self.cold_callout_of(self.insn.record, access)
    }

    fn cold_callout_of(&mut self, record: usize, access: Option<MissedAccess>) -> Label {
        self.records[record].resumed = true;
        self.cold_stub(ColdKind::Callout { record, access })
    }

    fn emit_cold_stub(&mut self, stub: ColdStub) -> Result<(), LowerError> {
        self.asm.bind(stub.label);
        self.state = stub.state;
        match stub.kind {
            ColdKind::Edge(target) => self.emit_edge_transfer(target),
            ColdKind::Exit { guest_pc, reason } => {
                self.emit_exit(guest_pc, reason);
                Ok(())
            }
            ColdKind::Callout { record, access } => {
                self.emit_cold_callout(record, access);
                Ok(())
            }
            ColdKind::Load { record, access } => self.emit_cold_load(record, access),
            ColdKind::Store { record, access } => self.emit_cold_store(record, access),
            ColdKind::UnalignedLoad(access) => self.emit_unaligned_load(access),
            ColdKind::UnalignedStore(access) => self.emit_unaligned_store(access),
            ColdKind::SeparateLoad {
                record,
                access,
                opened,
            } => {
                self.close_window(opened);
                self.emit_separate_load(record, access);
                self.asm.b(access.resume);
                Ok(())
            }
            ColdKind::SeparateStore {
                record,
                access,
                opened,
            } => {
                self.close_window(opened);
                self.emit_separate_store(record, access);
                self.asm.b(access.resume);
                Ok(())
            }
            ColdKind::SeparateAddress {
                record,
                access,
                opened,
            } => {
                self.close_window(opened);
                self.emit_separate_address(record, access);
                self.asm.b(access.resume);
                Ok(())
            }
        }
    }

    /// Run the instruction of `record` through the interpreter, starting in
    /// the static state of the branch that led here.
    fn emit_cold_callout(&mut self, record: usize, access: Option<MissedAccess>) {
        // Settling writes only the flag homes and the count, not the registers
        // of the access address.
        let retired = i64::from(self.state.retired);
        self.settle(ALL);
        self.emit_callout_call(record, None, access);
        self.load_kept_vectors(record);
        let record = &self.records[record];
        if record.next_pc.is_none() {
            // The thunk does not return.
            return;
        }
        let (target, end) = (record.end_state, record.end);
        let (parity, auxiliary) = (record.parity_defined, record.auxiliary_defined);
        // At `end` the static count is one higher than it was here, which
        // accounts for the instruction the interpreter has completed.
        self.asm.add_imm(true, RETIRED, RETIRED, -retired, S2);
        self.rebuild_flags(&target, parity, auxiliary);
        // The interpreter may have invalidated translations.
        for window in target.windows.iter() {
            self.close_window(Some(window.distance));
        }
        self.asm.b(end);
    }

    /// Call the interpreter thunk in the canonical state. It returns 1 or 2 in
    /// `S0` as [`X86A64Callout`] does, and leaves the region instead of
    /// returning if execution does not continue at a known successor.
    fn emit_callout_call(
        &mut self,
        record: usize,
        alternative: Option<u64>,
        access: Option<MissedAccess>,
    ) {
        let record = &self.records[record];
        let (guest_pc, next_pc) = (record.guest_pc, record.next_pc);
        let mut info = record.callout_info;
        if let Some(MissedAccess { address, write }) = access {
            let reg = self.emit_address(&address, S0);
            self.asm.str(3, reg, SP, frame::ARG0);
            info |= if write {
                X86_CALLOUT_WRITE_MISS
            } else {
                X86_CALLOUT_READ_MISS
            };
        }
        if let Some(alternative) = alternative {
            self.asm.movi(S0, alternative);
            self.asm.str(3, S0, SP, frame::ARG1);
            info |= X86_CALLOUT_HAS_ALTERNATIVE;
        }
        if next_pc.is_none() {
            info |= X86_CALLOUT_NO_SUCCESSOR;
        }
        self.asm.movi(S0, info);
        self.asm.str(3, S0, SP, frame::ARG2);
        self.asm.movi(S0, guest_pc);
        self.asm.movi(S1, next_pc.unwrap_or(0));
        let thunk = self.thunks.callout(&mut self.asm);
        self.asm.bl(thunk);
        self.state = StaticState::CANONICAL;
    }

    /// Leave the region in front of `guest_pc`.
    fn emit_exit(&mut self, guest_pc: u64, reason: u64) {
        self.settle(ALL);
        self.asm.movi(S0, guest_pc);
        if reason == Aarch64GuestRegs::EXIT_REASON_FRONTIER {
            self.emit_transfer(reason);
        } else {
            self.asm.movi(S1, reason);
            let exit = self.thunks.exit();
            self.asm.b(exit);
        }
    }

    /// Number of operations at the start of `ops` that lower as one.
    fn fused_ops(&self, ops: &[SmirOp]) -> usize {
        match ops {
            [first, second, ..]
                if alu::is_cmov32(first, second)
                    || memory::is_extending_load(first, second)
                    || atomic::is_checked_compare_add(first, second) =>
            {
                2
            }
            _ => 1,
        }
    }

    /// Emit one operation, or a pair that [`Self::fused_ops`] accepted.
    fn emit_op(&mut self, ops: &[SmirOp]) -> Result<(), LowerError> {
        if self.emit_alu(ops)?
            || self.emit_shift(&ops[0])?
            || self.emit_bits(&ops[0])?
            || self.emit_muldiv(&ops[0])?
            || self.emit_exchange(&ops[0])?
            || self.emit_memory(ops)?
            || self.emit_atomic(ops)?
            || self.emit_string(&ops[0])?
            || self.emit_system(&ops[0])?
            || self.emit_privileged(&ops[0])?
        {
            return Ok(());
        }
        Err(unsupported(format!("{:?}", ops[0].kind)))
    }
}
