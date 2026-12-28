//! Modules, functions and builders for lifted guest code.

use super::ops::SmirOp;
use super::types::*;
use super::{SmirBlock, Terminator, X86InstructionBytes};
use std::collections::HashMap;

/// Top-level IR module containing all lifted code
#[derive(Clone, Debug)]
pub struct SmirModule {
    /// Unique module identifier
    pub id: ModuleId,
    /// Source architecture
    pub source_arch: SourceArch,
    /// Functions in this module
    pub functions: Vec<SmirFunction>,
    /// Global symbol table (name -> address)
    pub symbols: HashMap<String, GuestAddr>,
    /// External references (imports)
    pub externals: Vec<ExternalRef>,
    /// Module-level metadata
    pub metadata: ModuleMetadata,
}

impl SmirModule {
    /// Create a new empty module
    pub fn new(id: ModuleId, source_arch: SourceArch) -> Self {
        SmirModule {
            id,
            source_arch,
            functions: Vec::new(),
            symbols: HashMap::new(),
            externals: Vec::new(),
            metadata: ModuleMetadata::default(),
        }
    }

    /// Add a function to the module
    pub fn add_function(&mut self, func: SmirFunction) {
        self.functions.push(func);
    }

    /// Find the first function whose half-open guest byte interval contains addr
    pub fn find_function(&self, addr: GuestAddr) -> Option<&SmirFunction> {
        self.functions
            .iter()
            .find(|f| f.guest_range.0 <= addr && addr < f.guest_range.1)
    }

    /// Find a function by its ID
    pub fn get_function(&self, id: FunctionId) -> Option<&SmirFunction> {
        self.functions.iter().find(|f| f.id == id)
    }
}

/// External reference (import)
#[derive(Clone, Debug)]
pub struct ExternalRef {
    /// Symbol name
    pub name: String,
    /// Expected address (if known)
    pub addr: Option<GuestAddr>,
}

/// Module metadata
#[derive(Clone, Debug, Default)]
pub struct ModuleMetadata {
    /// Guest entry point address
    pub entry_point: Option<GuestAddr>,
    /// Guest stack base (if known)
    pub stack_base: Option<GuestAddr>,
    /// Text section range
    pub text_range: Option<(GuestAddr, GuestAddr)>,
}

// ============================================================================
// Function
// ============================================================================

/// A lifted function
#[derive(Clone, Debug)]
pub struct SmirFunction {
    /// Function identifier
    pub id: FunctionId,
    /// Entry block ID
    pub entry: BlockId,
    /// All basic blocks
    pub blocks: Vec<SmirBlock>,
    /// Local variable slots (spills, temporaries)
    pub locals: Vec<LocalSlot>,
    /// Half-open bounding interval of represented guest bytes. Use entry_block for the entry PC.
    pub guest_range: (GuestAddr, GuestAddr),
    /// Calling convention
    pub calling_convention: CallingConv,
    /// Function attributes
    pub attrs: FunctionAttrs,
    /// Exact source bytes for x86 instructions retained in this function,
    /// keyed by `(block, guest PC)`. These bytes are provenance metadata: the
    /// interpreter and architecture-independent optimizers use the semantic
    /// SMIR operations, while the same-architecture x86 lowerer may replay a
    /// narrowly validated register-only instruction to avoid materializing
    /// otherwise unrepresentable vector temporaries.
    pub x86_instruction_bytes: HashMap<(BlockId, GuestAddr), X86InstructionBytes>,
}

impl SmirFunction {
    /// Create a new function
    pub fn new(id: FunctionId, entry: BlockId, guest_start: GuestAddr) -> Self {
        SmirFunction {
            id,
            entry,
            blocks: Vec::new(),
            locals: Vec::new(),
            guest_range: (guest_start, guest_start),
            calling_convention: CallingConv::GuestPreserveAll,
            attrs: FunctionAttrs::default(),
            x86_instruction_bytes: HashMap::new(),
        }
    }

    /// Add a block to the function
    pub fn add_block(&mut self, block: SmirBlock) {
        self.try_add_block(block)
            .expect("invalid guest byte extent");
    }

    /// Reject a block whose exclusive guest end cannot be represented.
    pub fn try_add_block(&mut self, block: SmirBlock) -> Result<(), &'static str> {
        let extent = block.guest_extent()?;
        if extent.start < extent.end {
            if self.guest_range.0 == self.guest_range.1 {
                self.guest_range = (extent.start, extent.end);
            } else {
                self.guest_range.0 = self.guest_range.0.min(extent.start);
                self.guest_range.1 = self.guest_range.1.max(extent.end);
            }
        }
        self.blocks.push(block);
        Ok(())
    }

    /// Recompute after constructing or replacing a block list directly.
    pub fn refresh_guest_range(&mut self) -> Result<(), &'static str> {
        let entry = self.entry_block().ok_or("missing entry")?.guest_pc;
        let mut bounds = super::GuestExtent::empty(entry);
        for block in &self.blocks {
            bounds.append(block.guest_extent()?);
        }
        self.guest_range = (bounds.start, bounds.end);
        Ok(())
    }

    /// Get a block by ID
    pub fn get_block(&self, id: BlockId) -> Option<&SmirBlock> {
        self.blocks.iter().find(|b| b.id == id)
    }

    /// Get a mutable block by ID
    pub fn get_block_mut(&mut self, id: BlockId) -> Option<&mut SmirBlock> {
        self.blocks.iter_mut().find(|b| b.id == id)
    }

    /// Get the entry block
    pub fn entry_block(&self) -> Option<&SmirBlock> {
        self.get_block(self.entry)
    }

    /// Total number of operations across all blocks
    pub fn op_count(&self) -> usize {
        self.blocks.iter().map(|b| b.ops.len()).sum()
    }
}

/// Calling convention
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CallingConv {
    /// Preserve all guest state
    #[default]
    GuestPreserveAll,
    /// x86_64 System V ABI
    X86SysV,
    /// x86_64 Windows ABI
    X86Win64,
    /// AArch64 AAPCS
    Aarch64Aapcs,
    /// Hexagon standard
    HexagonStd,
    /// RISC-V standard
    RiscVStd,
}

/// Local variable slot
#[derive(Clone, Debug)]
pub struct LocalSlot {
    pub id: LocalId,
    pub size: u32,
    pub align: u32,
}

/// Function attributes
#[derive(Clone, Copy, Debug, Default)]
pub struct FunctionAttrs {
    /// May not return (infinite loop, abort)
    pub no_return: bool,
    /// Has no side effects beyond return value
    pub pure_fn: bool,
    /// Entry point of the guest program
    pub is_entry: bool,
    /// Exception handler
    pub is_exception_handler: bool,
    /// Preserve zero-operation `Return` blocks used as explicit interpreter
    /// handoff frontiers. Merging such a block into its predecessor would move
    /// the frontier to the predecessor and make the native runtime reject or
    /// re-execute otherwise valid work.
    pub preserve_interpreter_frontiers: bool,
    /// A memory access that faults or is refused leaves native code at its own
    /// guest PC, and the interpreter continues there. The exit observes every
    /// architectural register and flag, so a definition before the access is
    /// live even when a later one in the same function overwrites it.
    pub precise_memory_exits: bool,
    /// Each executable block represents exactly one original x86 instruction.
    /// Native execution charges it after successful completion. Block merging
    /// must preserve these observable retirement boundaries, including NOPs.
    pub x86_instruction_retirement: bool,
    /// Function was lifted in 32-bit compatibility / protected mode
    /// (`X86LiftMode::Mode32`, `CS.L == 0, CS.D == 1`).
    pub x86_mode32: bool,
    /// Function was lifted in 16-bit real or 16-bit protected mode
    /// (`X86LiftMode::Mode16`, `CS.L == 0, (!CR0.PE || !CS.D)`).
    pub x86_mode16: bool,
    /// Function uses a 16-bit stack address size (`!CS.L && !SS.DB`).
    pub x86_stack16: bool,
    /// Function uses explicit segment bases (`CS`/`DS`/`ES`/`SS`/`FS`/`GS`)
    /// rather than flat zero-based data/stack/code segments.
    pub x86_segmented: bool,
    /// Internal backward CFG edges may exit natively to the interpreter/VMM
    /// (for example when a bounded loop budget expires). Liveness must treat
    /// every backward edge as observing the full architectural register and
    /// status-flag image so O2 cannot eliminate writes or flag updates visible
    /// at that exit boundary.
    pub yield_backward_edges: bool,
}

/// Builder for constructing SMIR functions
pub struct FunctionBuilder {
    func: SmirFunction,
    current_block: BlockId,
    next_op_id: u16,
    block_alloc: BlockIdAllocator,
    vreg_alloc: VRegAllocator,
}

impl FunctionBuilder {
    /// Create a new function builder
    pub fn new(func_id: FunctionId, entry_pc: GuestAddr) -> Self {
        let mut block_alloc = BlockIdAllocator::new();
        let entry = block_alloc.alloc();

        let mut func = SmirFunction::new(func_id, entry, entry_pc);
        func.blocks.push(SmirBlock::new(entry, entry_pc));

        FunctionBuilder {
            func,
            current_block: entry,
            next_op_id: 0,
            block_alloc,
            vreg_alloc: VRegAllocator::new(),
        }
    }

    /// Allocate a new virtual register
    pub fn alloc_vreg(&mut self) -> VReg {
        self.vreg_alloc.alloc()
    }

    /// Create a new block and return its ID
    pub fn create_block(&mut self, guest_pc: GuestAddr) -> BlockId {
        let id = self.block_alloc.alloc();
        self.func.blocks.push(SmirBlock::new(id, guest_pc));
        id
    }

    /// Switch to a different block for appending ops
    pub fn switch_to_block(&mut self, block: BlockId) {
        self.current_block = block;
        self.next_op_id = 0;
    }

    /// Get the current block ID
    pub fn current_block(&self) -> BlockId {
        self.current_block
    }

    /// Push an operation to the current block
    pub fn push_op(&mut self, guest_pc: GuestAddr, kind: crate::ir::ops::OpKind) {
        let op = SmirOp::new(OpId(self.next_op_id), guest_pc, kind);
        self.next_op_id += 1;

        if let Some(block) = self.func.get_block_mut(self.current_block) {
            block.push_op(op);
        }
    }

    /// Set the terminator for the current block
    pub fn set_terminator(&mut self, term: Terminator) {
        if let Some(block) = self.func.get_block_mut(self.current_block) {
            block.set_terminator(term);
        }
    }

    /// Record every decoded instruction in the current block, including
    /// instructions that emit no operations.
    pub fn record_instruction(&mut self, pc: GuestAddr, bytes: u64) -> Result<(), &'static str> {
        let block = self
            .func
            .get_block_mut(self.current_block)
            .ok_or("missing block")?;
        if bytes == 0 {
            return Err("empty instruction");
        }
        let mut extent = block
            .extent
            .unwrap_or_else(|| super::GuestExtent::empty(pc));
        extent.record(pc, bytes)?;
        block.extent = Some(extent);
        Ok(())
    }

    pub fn try_finish(mut self) -> Result<SmirFunction, &'static str> {
        self.func.refresh_guest_range()?;
        Ok(self.func)
    }

    /// Finish building and return the function
    pub fn finish(self) -> SmirFunction {
        self.try_finish().expect("invalid guest byte extent")
    }
}
