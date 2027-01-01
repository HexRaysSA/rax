//! Native AArch64 code generator for SMIR.
//!
//! Supported architectural AArch64 X and V registers map to the corresponding
//! native registers, subject to the runtime's trampoline clobber checks. Private
//! virtual temporaries may be eliminated by exact instruction fusions. Unsupported
//! operations and operand forms return a lowering error for interpreter fallback.

use std::collections::HashMap;

use crate::ir::flags::{FlagSet, FlagUpdate};
use crate::ir::ops::{
    ArmDpRegShiftKind, OpKind, SmirOp, X86AdxKind, X86BlsKind, X86CountKind, X86TbmKind,
};
use crate::ir::types::{
    Address, ArchReg, ArmReg, AtomicOp, Avx10FP16Op, BlockId, Condition, ExtendOp, FpPrecision,
    FpRoundMode, MemWidth, MemoryOrder, OpWidth, ShiftOp, SignExtend, SrcOperand, VLaneOp, VReg,
    VecElementType, VecPermuteKind, VecWidth,
};
use crate::ir::{CallTarget, SmirBlock, SmirFunction, Terminator};

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::hash::{FastHashMap, FastHashSet};

use super::{CodeBuffer, LowerError, LowerResult, Relocation, SmirLowerer};

mod advanced_simd;
mod arithmetic_simd;
mod atomic;
mod atomic_helpers;
mod bextr;
mod bit;
mod blocks;
mod branch;
mod calls;
mod carry_rotate;
mod comparisons;
mod constant;
mod distances;
mod encoding;
mod exclusive;
mod exclusive_loops;
mod fast_atomic;
mod fast_tlb;
mod fence;
mod flags;
mod fp;
mod fusion;
mod host;
mod insn_fallback;
mod integer;
mod jit;
mod kept_values;
mod lanes;
mod linked;
mod logic;
mod loop_edges;
mod memory;
mod mov;
mod older_hosts;
mod operand_table;
mod ops;
mod page_crossings;
pub(in crate::lower) mod page_loops;
mod pauth;
mod permute;
mod recent_pages;
mod require_apx;
mod require_tbm;
mod resize;
mod runtime;
mod saturating;
mod scalar_simd;
mod sequence;
mod shared_probes;
mod shift;
mod simd;
mod split_vectors;
mod state_regs;
mod sysreg;
mod tagged_pages;
pub mod tso;
mod vector_memory;
mod x86;
mod x86_bridge;
mod x86_simd;

#[cfg(test)]
mod address_tests;

pub use calls::{A64Call, A64Return};
pub use comparisons::aarch64_cmn_shape_valid;
#[cfg(all(feature = "jit", feature = "guest-arm"))]
pub(crate) use comparisons::aarch64_hybrid_cmn_shape_valid;
#[cfg(any(test, feature = "test-instrumentation"))]
pub use exclusive_loops::{hides_lse, without_lse_for_test};
pub use fusion::{
    ExactFusion, aarch64_fusion, aarch64_fusions_are_private,
    aarch64_instruction_fusions_are_private,
};
pub use insn_fallback::A64FallbackBlock;
pub use lanes::{aarch64_neon_lane_shape_valid, aarch64_vcmp_shape_valid};
pub use linked::A64LinkedRegion;
pub(in crate::lower) use older_hosts::Replacements;
pub use older_hosts::{executes_on_host, executes_sequence_on_host};
pub use resize::aarch64_resize_shape_valid;
pub use saturating::aarch64_saturating_shape_valid;
pub use scalar_simd::integer_scalar_provenance_valid;
pub use tso::ResolvedTsoStrategy;
pub use x86::{
    X86_CALLOUT_ADDRESS_SHIFT, X86_CALLOUT_DECODED, X86_CALLOUT_HAS_ALTERNATIVE, X86_CALLOUT_IRET,
    X86_CALLOUT_MOVS, X86_CALLOUT_NO_SUCCESSOR, X86_CALLOUT_PLANNED, X86_CALLOUT_RDTSC,
    X86_CALLOUT_RDTSCP, X86_CALLOUT_READ_MISS, X86_CALLOUT_SEGMENT_FS, X86_CALLOUT_SEGMENT_GS,
    X86_CALLOUT_SEGMENT_SHIFT, X86_CALLOUT_SIZE_SHIFT, X86_CALLOUT_STOS, X86_CALLOUT_SYSCALL,
    X86_CALLOUT_SYSRET, X86_CALLOUT_WRITE_MISS, X86A64Callout, X86A64Decode,
    X86A64InstructionClass, X86A64RegionCode, X86A64RegionOptions, lower_x86_region,
};
#[cfg(any(test, feature = "test-instrumentation"))]
pub use x86_simd::without_afp_for_test;
pub use x86_simd::{X86SimdStats, host_has_afp, is_x86_vector_op};

const NZCV_N: i64 = 1_i64 << 31;
const NZCV_Z: i64 = 1_i64 << 30;
const NZCV_C: i64 = 1_i64 << 29;
const NZCV_V: i64 = 1_i64 << 28;
const NZCV_MASK: i64 = NZCV_N | NZCV_Z | NZCV_C | NZCV_V;
const FPCR_SYSREG_MASK: i64 = 0x07c8_0007;
const FPSR_SYSREG_MASK: i64 = 0xf800_009f;
const SYSREG_NZCV: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (2 << 3);
const SYSREG_FPCR: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (4 << 3);
const SYSREG_FPSR: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (4 << 3) | 1;

/// Host register reserved by the identity-map entry trampoline
/// (`rax_a64_enter_native`, smir::lower::runtime) to hold the persistent
/// `*mut Aarch64GuestRegs` state pointer. Native-exit and memory-helper stubs
/// dereference it. Hybrid regions access guest X28 through its state slot.
const A64_STATE_REG: u8 = 28;

// The memory and native-exit stubs address these ABI slots through X28.
const A64_GUEST_SP_OFFSET: u32 = Aarch64GuestRegs::SP_OFFSET as u32;
const A64_GUEST_PC_OFFSET: u32 = Aarch64GuestRegs::PC_OFFSET as u32;
const A64_GUEST_NZCV_OFFSET: u32 = Aarch64GuestRegs::NZCV_OFFSET as u32;
const A64_GUEST_V_OFFSET: u32 = Aarch64GuestRegs::V_OFFSET as u32;
const A64_GUEST_CTX_OFFSET: u32 = Aarch64GuestRegs::CTX_OFFSET as u32;
const A64_GUEST_LOAD_FN_OFFSET: u32 = Aarch64GuestRegs::LOAD_FN_OFFSET as u32;
const A64_GUEST_STORE_FN_OFFSET: u32 = Aarch64GuestRegs::STORE_FN_OFFSET as u32;
const A64_GUEST_VEC_LOAD_FN_OFFSET: u32 = Aarch64GuestRegs::VEC_LOAD_FN_OFFSET as u32;
const A64_GUEST_VEC_STORE_FN_OFFSET: u32 = Aarch64GuestRegs::VEC_STORE_FN_OFFSET as u32;
const A64_GUEST_EXIT_FLAGS_OFFSET: u32 = Aarch64GuestRegs::EXIT_FLAGS_OFFSET as u32;
const A64_GUEST_X86_APX_ENABLED_OFFSET: u32 = Aarch64GuestRegs::X86_APX_ENABLED_OFFSET as u32;
const A64_GUEST_X86_TBM_ENABLED_OFFSET: u32 = Aarch64GuestRegs::X86_TBM_ENABLED_OFFSET as u32;
const A64_GUEST_X86_TBM_MODE_VALID_OFFSET: u32 = Aarch64GuestRegs::X86_TBM_MODE_VALID_OFFSET as u32;

const A64_EXIT_VALID: i64 = 1 << 0;
const A64_EXIT_AARCH32_T: i64 = 1 << 1;
const A64_EXIT_AARCH32_T_VALID: i64 = 1 << 2;

/// Native AArch64 lowerer for identity-mapped AArch64 scalar SMIR.
pub struct Aarch64Lowerer {
    code: CodeBuffer,
    block_offsets: HashMap<BlockId, usize>,
    /// Block that is emitted behind the current one.
    next_block: Option<BlockId>,
    branch_fixups: Vec<BranchFixup>,
    relocations: Vec<Relocation>,
    /// Frontier blocks (block id → resume guest PC) that must EXIT the native
    /// region rather than execute. Their body is replaced by a stub that
    /// records the resume PC into `Aarch64GuestRegs.pc` (via the state pointer
    /// in `A64_STATE_REG`) and returns to the entry trampoline; the interpreter
    /// then re-executes from that PC. Set via [`Self::set_native_exits`] before
    /// `lower_function`. Empty ⇒ self-contained region: terminators lower to
    /// their native guest control transfer (e.g. RET → `ret`), as used by the
    /// standalone byte/exec tests.
    native_exits: HashMap<BlockId, u64>,
    x86_instruction_retirement: bool,
    /// In-region source/target edges that cross the compiled frontier. Unlike
    /// `native_exits`, these do not replace a target block globally: only the
    /// selected edge records its resume PC and returns to the trampoline.
    native_exit_edges: HashMap<(BlockId, BlockId), u64>,
    /// When true, a direct argument-free guest call lowers as a native-region
    /// exit to its guest target after the block's link-register operation has
    /// executed. This mode requires the runtime state pointer in X28 and must
    /// be enabled only after the AArch32 structural gate validates the call.
    guest_call_exits: bool,
    /// When true, validated AArch32 BLX calls lower to dispatcher exits that
    /// additionally export the callee execution state. Register targets are
    /// consumed as W32 interworking pointers; direct targets carry an explicit
    /// Thumb-state tag in SMIR.
    guest_interworking_call_exits: bool,
    /// When true, a register indirect branch is converted to an AArch32
    /// interworking dispatcher exit: the zero-extended `(target & !1)` is
    /// recorded as PC and target bit 0 is exported as CPSR.T. This must only be
    /// enabled after the AArch32 structural gate validates the terminator.
    guest_indirect_exits: bool,
    /// When true, x86-specific dynamic guards may read the appended bridge
    /// fields in `Aarch64GuestRegs`. This mode must be paired with the strict
    /// x86-on-AArch64 native gate; ordinary AArch64/AArch32 callers leave it
    /// disabled and fail closed on x86 architectural state.
    x86_guest_state_guards: bool,
    /// When true, memory ops lower to runtime-helper call-outs (MMU-translated)
    /// instead of inline native LDR/STR against the raw guest address. Set via
    /// [`Self::set_mem_helpers`].
    mem_helpers: bool,
    /// Spill and reload guest V0-V31, FPCR and FPSR across memory helpers
    /// and inline interpreter calls in regions using the FP/SIMD trampoline.
    mem_helper_fp_state: bool,
    /// Whether the function that was lowered last needs the FP/SIMD trampoline.
    uses_fp_state: bool,
    /// Scoped full-state PAuth helper ABI; disabled for legacy trampolines.
    pauth_helpers: bool,
    pauth_fp_helpers: bool,
    /// Width used for helper effective-address arithmetic. AArch64 guests use
    /// the default W64 semantics; AArch32-on-AArch64 callers select W32 so
    /// additions wrap modulo 2^32 before the helper observes the address.
    mem_helper_addr_width: OpWidth,
    /// Host support for FEAT_FLAGM (`CFINV`).
    flagm_available: bool,
    /// Host support for FEAT_FLAGM2 (`AXFLAG`/`XAFLAG`).
    flagm2_available: bool,
    /// Host support for FEAT_FP16 (half-precision Advanced SIMD / scalar FP).
    fp16_available: bool,
    /// Host support for FEAT_CRC32 (CRC32C scalar instructions).
    crc_available: bool,
    /// Host support for FEAT_LSE (`CAS*`, `LDADD*`, `SWP*`, `CASP*`).
    lse_available: bool,
    /// Host support for FEAT_DotProd (`SDOT`/`UDOT`).
    dotprod_available: bool,
    /// Host support for FEAT_I8MM (`USDOT`). Kept separate from `dotprod` so
    /// ARMv8.2–8.5 CPUs without I8MM fail closed rather than SIGILL.
    i8mm_available: bool,
    /// Host support for FEAT_BF16 (`BFDOT`/`BFCVTN[2]`).
    bf16_available: bool,
    /// Host support for FEAT_PMULL (`PMULL` 64x64->128 polynomial multiply).
    pmull_available: bool,
    /// Enable hybrid state-backed materialization for reserved guest GPRs
    /// (`SP`, `X18`, `X28`, `X30`) and stack-frame slots for `VReg::Virtual`.
    hybrid_state_regs: bool,
    /// Stack-frame offsets (`[sp + offset]`) for allocated `VReg::Virtual` IDs.
    virtual_slots: FastHashMap<crate::ir::types::VirtualId, u32>,
    /// Total 16-byte-aligned stack frame reserved by the prologue.
    virtual_frame_size: u32,
    /// How many operations and terminators read each temporary value.
    value_readers: FastHashMap<crate::ir::types::VirtualId, usize>,
    /// Enable inline 1024-entry direct-mapped fast-TLB probes on scalar and vector
    /// loads/stores and on register pairs.
    fast_tlb_enabled: bool,
    /// Compare addresses with the last page of their base register first.
    recent_pages: bool,
    /// Guest PCs of the accesses that do not.
    scattered_accesses: FastHashSet<u64>,
    /// Guest PCs of the accesses that compare no tags, if the memory has some.
    tagged_memory: Option<FastHashSet<u64>>,
    /// Those of them that expect their host address.
    expecting: distances::ExpectingLoads,
    /// Use the exclusive monitor of the host for guest exclusives.
    host_monitor: bool,
    /// Cold helper slow paths emitted at the tail of `lower_function`.
    deferred_mem_slow_paths: Vec<fast_tlb::DeferredA64MemSlowPath>,
    /// Constants to emit behind the code.
    vector_constants: Vec<sequence::VectorConstant>,
    /// Per-instruction direct-interpreter fallback blocks.
    fallback_blocks: HashMap<BlockId, A64FallbackBlock>,
    /// Lower edges in `native_exit_edges` as `loop_budget`-guarded native loops.
    budgeted_native_exit_edges: bool,
    /// Optional per-block guest instruction counts for exact `retired_count` updates.
    block_insn_counts: HashMap<BlockId, u64>,
    /// Guest PC of the block that is being lowered.
    block_pc: u64,
    /// Calls of the shared state transfer routines, if the function has them.
    state_transfer: Option<runtime::StateTransferCalls>,
    /// Registers and exits of a linked region.
    linked: Option<linked::LinkedState>,
    /// When true, decrement `retirement_budget` per block and exit cleanly at 0.
    enforce_retirement_budget: bool,
    /// Lower AArch64 `Call`/`TailCall`/`IndirectBranch` as native dispatcher exits.
    aarch64_control_exits: bool,
    /// Use fault-atomic `pair_load_fn`/`pair_store_fn` for `LoadPair`/`StorePair`,
    /// and `vec_pair_load_fn`/`vec_pair_store_fn` for V registers, which have no
    /// other lowering.
    atomic_pair_helpers: bool,
    /// Require 4-byte alignment on `LoadPair`/`StorePair` (`LDRD`/`STRD`),
    /// exiting cleanly at `guest_pc` before touching memory if `addr & 3 != 0`.
    require_word_aligned_pairs: bool,
    /// Normalize x86 `Sub`/`Cmp`/`Neg` carry flag (`CF = borrow`) in PSTATE.C.
    x86_canonical_cf: bool,
    /// Cross-ISA TSO enforcement strategy for x86-64 guests on AArch64 hosts.
    tso_strategy: ResolvedTsoStrategy,
    /// Vector, floating-point, MMX and x87 lowering for x86-64 guests.
    x86_simd: x86_simd::X86SimdState,
}

#[derive(Clone, Copy)]
struct BranchFixup {
    offset: usize,
    target: BlockId,
    kind: BranchFixupKind,
}

#[derive(Clone, Copy)]
enum BranchFixupKind {
    Uncond,
    Call,
    Cond { cond: u32 },
    CompareAndBranch { rt: u8, nonzero: bool },
}

#[derive(Clone, Copy)]
enum BitTestAction {
    Test,
    Set,
    Reset,
    Toggle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CondSelectFalseOp {
    Identity,
    Increment,
    Invert,
    Negate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CondCompareSource {
    Encoded { rm_imm5: u8, immediate: bool },
    Immediate(i64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimdLogicOp {
    And,
    AndNot,
    Or,
    OrNot,
    Xor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimdArithmeticOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min { signed: bool },
}

#[derive(Clone, Copy)]
struct SysRegInfo {
    op1: u32,
    crn: u32,
    crm: u32,
    op2: u32,
    mask: i64,
    read_width: OpWidth,
    write_width: OpWidth,
}

fn is_aarch64_fp_trampoline_vreg(vreg: &VReg) -> bool {
    matches!(
        vreg,
        VReg::Arch(ArchReg::Arm(ArmReg::V(_) | ArmReg::Fpcr | ArmReg::Fpsr))
    )
}

fn is_aarch64_fp_sysreg(reg: u32) -> bool {
    matches!(reg, SYSREG_FPCR | SYSREG_FPSR)
}

/// Return true when a native AArch64 region needs the FP/SIMD trampoline.
///
/// Besides V-register ops, direct FPCR/FPSR sysreg access must use this path so
/// guest FP state is loaded from/stored to `Aarch64GuestRegs` and host FPCR/FPSR
/// are restored before returning to Rust.
pub fn uses_aarch64_fp_trampoline(func: &SmirFunction) -> bool {
    func.blocks.iter().flat_map(|b| &b.ops).any(|op| {
        if matches!(
            op.kind,
            OpKind::ArmInstructionBegin { .. }
                | OpKind::ArmInstructionCommit { .. }
                | OpKind::ArmPauth(..)
        ) {
            // Implicit observability metadata is stored in the scoped runtime;
            // it does not make vectors live in physical host registers.
            return false;
        }
        let touches_raw_fp_sysreg = match &op.kind {
            OpKind::ReadSysReg { reg, .. } | OpKind::WriteSysReg { reg, .. } => {
                is_aarch64_fp_sysreg(*reg)
            }
            _ => false,
        };

        touches_raw_fp_sysreg
            || op.kind.dests().iter().any(is_aarch64_fp_trampoline_vreg)
            || op
                .kind
                .source_vregs()
                .iter()
                .any(is_aarch64_fp_trampoline_vreg)
    })
}

impl Default for Aarch64Lowerer {
    fn default() -> Self {
        Self::new()
    }
}

impl SmirLowerer for Aarch64Lowerer {
    fn target_arch(&self) -> &'static str {
        "aarch64"
    }

    fn lower_function(&mut self, func: &SmirFunction) -> Result<LowerResult, LowerError> {
        if !func.locals.is_empty() {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 identity lowerer does not allocate function locals".to_string(),
            });
        }
        if func
            .blocks
            .iter()
            .any(|block| !self.native_exits.contains_key(&block.id) && !block.phis.is_empty())
        {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 identity lowerer does not lower SSA phi nodes".to_string(),
            });
        }
        crate::ir::validate_x86_retirement(func, &self.native_exits)
            .map_err(|error| LowerError::UnsupportedOp { op: error.into() })?;
        self.x86_instruction_retirement = func.attrs.x86_instruction_retirement;
        if !aarch64_fusions_are_private(func) {
            return Err(LowerError::UnsupportedOp {
                op: "escaping AArch64 fusion temporary".to_string(),
            });
        }
        // Inline fallback also uses the helper spill/reload path. Its guest
        // instruction can read or write SIMD state even with memory JIT off.
        let has_fallbacks = !self.fallback_blocks.is_empty();
        let uses_fp = has_fallbacks || uses_aarch64_fp_trampoline(func);
        self.uses_fp_state = uses_fp;
        self.mem_helper_fp_state = has_fallbacks || (self.mem_helpers && uses_fp);
        self.pauth_fp_helpers = self.pauth_helpers && uses_fp;
        let operands = operand_table::OperandTable::of(func);
        loop {
            let result = self.lower_checked(func, &operands);
            match &result {
                Err(error) if self.try_distant_leaves(error) || self.try_named_registers() => {}
                _ => return result,
            }
        }
    }

    fn code_buffer(&self) -> &CodeBuffer {
        &self.code
    }

    fn finalize(&mut self) -> Result<Vec<u8>, LowerError> {
        Ok(self.code.as_slice().to_vec())
    }
}

impl Aarch64Lowerer {
    /// Lower `func`, which the lowerer accepts.
    fn lower_checked(
        &mut self,
        func: &SmirFunction,
        operands: &operand_table::OperandTable,
    ) -> Result<LowerResult, LowerError> {
        self.count_value_readers(func, operands);
        let pages = self.assign_linked_registers(func, operands);
        self.allocate_virtual_frame(func, operands);
        let result = self.lower_blocks(pages.as_ref().map_or(func, |pages| &pages.func));
        self.end_page_loops();
        result
    }

    /// Emit the code of `func`, whose registers and temporary values have places.
    fn lower_blocks(&mut self, func: &SmirFunction) -> Result<LowerResult, LowerError> {
        self.code.clear();
        self.block_offsets.clear();
        self.branch_fixups.clear();
        self.relocations.clear();
        self.deferred_mem_slow_paths.clear();
        self.vector_constants.clear();
        self.find_expecting_loads(func);

        let mut entry_offset = self.code.position();
        let has_prologue = self.virtual_frame_size != 0 || self.linked.is_some();
        if self.linked.is_some() {
            entry_offset = self.emit_linked_entry()?;
        } else if has_prologue {
            self.emit_virtual_frame_prologue()?;
        }

        // Emit `func.entry` first when a prologue is present so control falls
        // directly from the prologue into the entry block, while internal
        // backedges targeting `func.entry` jump to `block_offsets[func.entry]`
        // AFTER the prologue without re-allocating stack space.
        let blocks = func.blocks.iter();
        let mut blocks: Vec<&SmirBlock> = blocks
            .filter(|block| !self.is_counted_edge(block.id))
            .collect();
        if has_prologue {
            blocks.sort_by_key(|block| block.id != func.entry);
        }
        for (index, block) in blocks.iter().enumerate() {
            if self.pauth_helpers {
                crate::ir::validate_aarch64_instructions(block).map_err(|operation| {
                    LowerError::UnsupportedOp {
                        op: operation.into(),
                    }
                })?;
            }
            self.next_block = blocks.get(index + 1).map(|next| next.id);
            if !self.lower_page_block(block)? {
                self.lower_block(block)?;
            }
            self.drop_branch_to_next_block();
        }
        super::positions::note(self.code.position(), super::positions::Position::Cold);
        self.emit_deferred_mem_slow_paths()?;
        // The accesses of a shared lookup have one of their own out of line.
        self.emit_other_distances()?;
        self.emit_state_transfer_routines()?;
        self.emit_exit_routines()?;
        self.emit_return_tables()?;
        self.emit_vector_constants()?;
        self.fixup_branches()?;

        let resolved_entry = if has_prologue {
            entry_offset
        } else {
            *self.block_offsets.get(&func.entry).unwrap_or(&0)
        };

        Ok(LowerResult {
            code_size: self.code.len(),
            entry_offset: resolved_entry,
            block_offsets: self.block_offsets.clone(),
            relocations: self.relocations.clone(),
            stack_size: self.virtual_frame_size as usize,
        })
    }
}
