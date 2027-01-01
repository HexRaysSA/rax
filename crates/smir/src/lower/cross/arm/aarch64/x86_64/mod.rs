//! AArch64 guest code on an x86-64 host.
//!
//! [`Aarch64X86_64Lowerer`] compiles a function of AArch64-lifted SMIR to a host
//! function that takes a pointer to [`Aarch64GuestRegs`]. The pointer stays in
//! `RDI`. The busiest guest registers live in host registers between the entry
//! and the exits, and NZCV stays in RFLAGS where the next instruction uses it.
//!
//! Every operation has inline code where x86-64 can compute the same result. An
//! operation or input it cannot compute calls a runtime callback from
//! [`Aarch64GuestRegs`]. Rarely used code is placed behind the function: slow
//! paths, exits and the code around callbacks.

use std::collections::HashMap;

use crate::abi::aarch64::Aarch64GuestRegs;
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "jit"))]
pub use crate::abi::aarch64::slice::Aarch64NativeSlice;
use crate::hash::{FastHashMap, FastHashSet};
use crate::ir::SmirFunction;
use crate::ir::types::{ArchReg, ArmReg, BlockId, Condition, OpWidth, SrcOperand, VReg, VirtualId};
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Emitter;
use crate::lower::{CodeBuffer, LowerError, LowerResult, SmirLowerer};

mod access;
mod address;
mod armed_monitor;
mod asm;
mod atomic;
mod bits;
mod block_cipher;
mod block_registers;
mod branch;
#[cfg(all(test, feature = "jit"))]
mod census;
mod cold;
mod conditional_compare;
mod encoded_access;
mod encoded_arithmetic;
mod encoded_conversion;
mod encoded_crypto;
mod encoded_estimate;
mod encoded_float;
mod encoded_half;
mod encoded_instruction;
mod encoded_narrow;
mod encoded_products;
mod encoded_vector;
mod exclusive;
mod fallback;
mod flag_plan;
mod flag_sources;
mod flags;
mod float;
mod float_convert;
mod float_environment;
mod function;
mod hash_rounds;
mod homes;
mod host_features;
mod integer;
mod linked;
mod multiply;
mod nzcv_slot;
mod open_granule;
mod operands;
mod page_crossings;
mod page_loops;
mod pair_access;
mod pauth;
mod region;
mod retirement;
mod retirement_limit;
mod runtime_call;
mod sequence;
mod slices;
mod sse2;
mod stubs;
mod system;
mod tagged_pages;
#[cfg(test)]
mod tests;
mod tlb;
mod translation;
mod vector;
mod vector_access;
mod vector_float;
mod vector_integer;
mod vector_permute;
mod vector_shift;
mod vector_wide;

pub use encoded_access::lowers_encoded_access;
pub use encoded_instruction::lowers_encoded_instruction;
pub use host_features::HostFeatures;
pub use sequence::lowers_sequence;

use asm::ConstantPool;
use cold::ColdPath;
use conditional_compare::WaitingCompare;
use flags::HostNzcv;
use float_environment::FloatControls;
use homes::Homes;
use linked::LinkedState;
use page_loops::LoopCopies;
use region::{BlockPlan, RegionPlan};
use sequence::Renaming;
use stubs::{PointerSlots, Stub};
use tlb::RecentMiss;
use translation::ActiveRun;

/// Host register with the pointer to [`Aarch64GuestRegs`].
const STATE: PhysReg = PhysReg::Rdi;
// Scratch registers of one operation, in the order of the System V argument
// registers where that matters: ADDR, HI, RHS and B0 are arguments 2 to 5.
const ACC: PhysReg = PhysReg::Rax;
const HI: PhysReg = PhysReg::Rdx;
const RHS: PhysReg = PhysReg::Rcx;
const B0: PhysReg = PhysReg::R8;
const ADDR: PhysReg = PhysReg::Rsi;
const SCRATCH: [PhysReg; 5] = [ACC, HI, RHS, B0, ADDR];

const NZCV_N: i64 = 1_i64 << 31;
const NZCV_Z: i64 = 1_i64 << 30;
const NZCV_C: i64 = 1_i64 << 29;
const NZCV_V: i64 = 1_i64 << 28;

const A64_X0_OFFSET: i32 = Aarch64GuestRegs::X0_OFFSET;
const A64_SP_OFFSET: i32 = Aarch64GuestRegs::SP_OFFSET;
const A64_PC_OFFSET: i32 = Aarch64GuestRegs::PC_OFFSET;
const A64_NZCV_OFFSET: i32 = Aarch64GuestRegs::NZCV_OFFSET;
const A64_FPCR_OFFSET: i32 = Aarch64GuestRegs::FPCR_OFFSET;
const A64_FPSR_OFFSET: i32 = Aarch64GuestRegs::FPSR_OFFSET;
const A64_V_OFFSET: i32 = Aarch64GuestRegs::V_OFFSET;
const A64_CTX_OFFSET: i32 = Aarch64GuestRegs::CTX_OFFSET;

/// Compiles AArch64 SMIR to x86-64 code.
pub struct Aarch64X86_64Lowerer {
    code: CodeBuffer,
    constants: ConstantPool,
    block_offsets: HashMap<BlockId, usize>,
    /// Displacements of jumps to blocks.
    pending_jumps: Vec<(usize, BlockId)>,
    /// Displacements of jumps to and calls of shared code.
    stub_uses: Vec<(Stub, usize)>,
    cold_paths: Vec<ColdPath>,

    /// Bytes of the frame below `RBP`.
    frame_size: usize,
    /// Positions of the frame size in the entries.
    frame_size_patches: Vec<usize>,
    omit_frame: bool,
    virtual_slots: HashMap<VirtualId, i32>,
    pointers: PointerSlots,
    /// Frame slot through which MXCSR is read, and in its upper half the MXCSR
    /// from before an operation, see [`float_environment`].
    mxcsr_slot: i32,
    /// Frame slot of a 64-byte block for arguments and results of callbacks.
    call_block: Option<i32>,
    /// The frame block of the code that replaces newer instructions.
    sse2_block: Option<i32>,
    /// Frame slot of the exclusive monitor.
    monitor: Option<i32>,
    /// The load-exclusives that need an open granule, see [`armed_monitor`].
    open_loads: FastHashSet<armed_monitor::Position>,
    /// Blocks at whose start a monitor that compares values may be armed.
    armed_blocks: FastHashSet<BlockId>,
    /// Whether one may be armed at the current position.
    monitor_may_be_armed: bool,

    region: RegionPlan,
    homes: Homes,
    /// Runs of accesses whose host address is known at the current position.
    active_runs: Vec<ActiveRun>,
    /// Frame slots for host addresses that no run uses.
    free_address_slots: Vec<i32>,
    /// Lookups of recent pages by the displacement of their jump for a miss.
    recent_misses: FastHashMap<usize, RecentMiss>,
    /// Whether the function computes with host floating-point instructions, so
    /// that MXCSR belongs to it.
    uses_host_fp: bool,
    controls: FloatControls,
    /// `controls` at the entry of a function that changes FPCR.
    entry_controls: FloatControls,
    /// The block whose code is being emitted.
    block: BlockId,
    /// Guest PC of that block.
    block_pc: u64,
    /// Index of the current operation in the block. The terminator counts as
    /// the operation after the last one.
    operation: usize,
    /// Registers that stand for temporaries in the step being lowered.
    renaming: Option<Renaming>,
    host_nzcv: Option<HostNzcv>,
    /// The first condition that is tested after a comparison.
    next_condition: Option<Condition>,
    /// The conditional comparison that the branch at the end of the block emits.
    waiting_compare: Option<WaitingCompare>,
    /// Whether the code being emitted is an out-of-line slow path.
    emitting_cold_path: bool,
    /// Callback calls outside slow paths in the last lowered function.
    hot_helper_calls: usize,

    native_exits: HashMap<BlockId, u64>,
    native_exit_edges: HashMap<(BlockId, BlockId), u64>,
    fallback_blocks: HashMap<BlockId, crate::abi::aarch64::A64FallbackBlock>,
    block_insn_counts: HashMap<BlockId, u64>,
    /// Instructions that no block before these has counted, see [`retirement`].
    carried_counts: FastHashMap<BlockId, u64>,
    budgeted_native_exit_edges: bool,
    retirement_budget_checks: bool,
    fast_tlb_enabled: bool,
    recent_pages: bool,
    /// Guest PCs of accesses that use the whole table at once.
    scattered_accesses: FastHashSet<u64>,
    /// Guest PCs of the accesses that compare no tags, if the memory has some.
    tagged_memory: Option<FastHashSet<u64>>,
    hot_gpr_cache_enabled: bool,
    pauth_helpers: bool,
    atomic_helpers: bool,
    atomic_pair_helpers: bool,
    shared_memory: bool,
    single_pairs: bool,
    linked: Option<LinkedState>,
    /// Loops with a second copy in the function that is being lowered.
    copies: Option<LoopCopies>,
    host: HostFeatures,
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "jit"))]
    slice_words: Option<(HashMap<BlockId, u32>, bool)>,
}

impl Aarch64X86_64Lowerer {
    pub fn new() -> Self {
        Self {
            code: CodeBuffer::with_capacity(4096),
            constants: ConstantPool::default(),
            block_offsets: HashMap::new(),
            pending_jumps: Vec::new(),
            stub_uses: Vec::new(),
            cold_paths: Vec::new(),
            frame_size: 0,
            frame_size_patches: Vec::new(),
            omit_frame: false,
            virtual_slots: HashMap::new(),
            pointers: PointerSlots::default(),
            mxcsr_slot: 0,
            call_block: None,
            sse2_block: None,
            monitor: None,
            open_loads: FastHashSet::default(),
            armed_blocks: FastHashSet::default(),
            monitor_may_be_armed: false,
            region: RegionPlan::default(),
            homes: Homes::default(),
            active_runs: Vec::new(),
            free_address_slots: Vec::new(),
            recent_misses: FastHashMap::default(),
            uses_host_fp: false,
            controls: FloatControls::default(),
            entry_controls: FloatControls::default(),
            block: BlockId(0),
            block_pc: 0,
            operation: 0,
            renaming: None,
            host_nzcv: None,
            next_condition: None,
            waiting_compare: None,
            emitting_cold_path: false,
            hot_helper_calls: 0,
            native_exits: HashMap::new(),
            native_exit_edges: HashMap::new(),
            fallback_blocks: HashMap::new(),
            block_insn_counts: HashMap::new(),
            carried_counts: FastHashMap::default(),
            budgeted_native_exit_edges: false,
            retirement_budget_checks: false,
            fast_tlb_enabled: false,
            recent_pages: false,
            scattered_accesses: FastHashSet::default(),
            tagged_memory: None,
            hot_gpr_cache_enabled: true,
            pauth_helpers: false,
            atomic_helpers: false,
            atomic_pair_helpers: false,
            shared_memory: false,
            single_pairs: false,
            linked: None,
            copies: None,
            host: HostFeatures::detect(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "jit"))]
            slice_words: None,
        }
    }

    /// Replace the detected host extensions. Code that uses an extension the
    /// processor lacks cannot run on it.
    pub fn set_host_features(&mut self, host: HostFeatures) {
        self.host = host;
    }

    /// Callback calls on the ordinary path of the last lowered function. Calls
    /// in slow paths do not count.
    pub fn hot_helper_calls(&self) -> usize {
        self.hot_helper_calls
    }

    /// Replace the bodies of blocks by exits that resume at the given guest PC.
    pub fn set_native_exits(&mut self, exits: HashMap<BlockId, u64>) {
        self.native_exits = exits;
    }

    /// Replace edges `(from_block, target_block)` by exits that resume at the
    /// given guest PC.
    pub fn set_native_exit_edges(&mut self, edges: HashMap<(BlockId, BlockId), u64>) {
        self.native_exit_edges = edges;
    }

    /// Enable `AtomicRmw`, `Cas` and `CasPair`, whose slow paths use the
    /// `atomic_rmw_fn`, `cas_fn` and `cas_pair_fn` callbacks.
    pub fn set_atomic_helpers(&mut self, enabled: bool) {
        self.atomic_helpers = enabled;
    }

    /// Enable `pair_load_fn`, `pair_store_fn`, `vec_pair_load_fn` and
    /// `vec_pair_store_fn`, which access both registers of a pair or neither.
    /// Pairs of V registers are rejected without this setting.
    pub fn set_atomic_pair_helpers(&mut self, enable: bool) {
        self.atomic_pair_helpers = enable;
    }

    /// Enable inline accesses through `read_tlb_ptr` and `write_tlb_ptr`. A null
    /// pointer at run time makes every access use its callback.
    pub fn set_fast_tlb(&mut self, enable: bool) {
        self.fast_tlb_enabled = enable;
    }

    /// The TLB pointers lead to [`A64FastTlbTable`]s, which the code changes.
    ///
    /// [`A64FastTlbTable`]: crate::abi::aarch64::recent_pages::A64FastTlbTable
    pub fn set_recent_pages(&mut self, enable: bool) {
        self.recent_pages = enable;
    }

    /// The accesses at these guest PCs change their page most of the time, so a
    /// comparison with the last one does not pay.
    pub fn set_scattered_accesses(&mut self, accesses: FastHashSet<u64>) {
        self.scattered_accesses = accesses;
    }

    /// Other CPUs run on the same memory. The monitor in the frame compares only
    /// values, and a store of an equal value has to clear a monitor too. If this CPU
    /// accesses memory between a load-exclusive and its store-exclusive, they use the
    /// version of an open granule in the TLB of [`Self::set_recent_pages`], or the
    /// runtime gets the monitor before that access.
    pub fn set_shared_memory(&mut self, shared: bool) {
        self.shared_memory = shared;
    }

    /// Enable only with `Aarch64PauthRuntime::run` or an equivalent scoped ABI.
    pub fn set_pauth_helpers(&mut self, enabled: bool) {
        self.pauth_helpers = enabled;
    }

    /// Lower the given one-instruction blocks to calls of `insn_fallback_fn`.
    pub fn set_fallback_blocks(
        &mut self,
        blocks: HashMap<BlockId, crate::abi::aarch64::A64FallbackBlock>,
    ) {
        self.fallback_blocks = blocks;
    }

    /// Continue inside the function on edges in `native_exit_edges` while
    /// `loop_budget` lasts.
    pub fn set_budgeted_native_exit_edges(&mut self, enable: bool) {
        self.budgeted_native_exit_edges = enable;
    }

    /// Supply the guest instruction count of each block, which is added to
    /// `retired_count` before the block's terminator.
    pub fn set_block_insn_counts(&mut self, counts: HashMap<BlockId, u64>) {
        self.block_insn_counts = counts;
    }

    /// Leave on a budgeted edge once `retired_count` reaches
    /// `retirement_budget`.
    pub fn set_retirement_budget_checks(&mut self, enable: bool) {
        self.retirement_budget_checks = enable;
    }

    /// The analysis of the current block.
    fn block_plan(&self) -> Option<&BlockPlan> {
        self.region.blocks.get(&self.block)
    }
}

impl Default for Aarch64X86_64Lowerer {
    fn default() -> Self {
        Self::new()
    }
}

impl SmirLowerer for Aarch64X86_64Lowerer {
    fn target_arch(&self) -> &'static str {
        "x86_64"
    }

    fn lower_function(&mut self, func: &SmirFunction) -> Result<LowerResult, LowerError> {
        self.compile(func)
    }

    fn code_buffer(&self) -> &CodeBuffer {
        &self.code
    }

    fn finalize(&mut self) -> Result<Vec<u8>, LowerError> {
        Ok(self.code.data().to_vec())
    }
}
