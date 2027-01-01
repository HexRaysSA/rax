//! Stable-prefix AArch64 native register-state ABI.

pub mod exclusive_monitor;
pub mod jump_table;
pub mod level_tables;
pub mod open_pages;
pub mod pauth_results;
pub mod recent_pages;
// The guard callback has a System V signature, which only x86-64 targets accept.
#[cfg(target_arch = "x86_64")]
pub mod slice;
pub mod tagged_pages;
pub mod x86_64;
pub mod x86_guest;

/// Descriptor for one single-instruction block lowered through
/// `Aarch64GuestRegs::insn_fallback_fn(state, guest_pc, next_pc, alt_pc, has_alt)`.
///
/// Shared by both `Aarch64Lowerer` (AArch64 host) and `Aarch64X86_64Lowerer`
/// (x86-64 host) so the runtime fallback helper `rax_a64_exec_fallback_insn`
/// has one unified ABI across all hosts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct A64FallbackBlock {
    /// Guest PC of the instruction to execute via the direct interpreter.
    pub guest_pc: u64,
    /// Primary post-instruction PC (return `1` -> branch to `next_target`).
    pub next_pc: u64,
    /// Native successor block corresponding to `next_pc`.
    pub next_target: crate::ir::types::BlockId,
    /// Optional secondary `(pc, target_block)` for conditional branch fallbacks
    /// (return `2` -> branch to `alt_target`).
    pub alt_target: Option<(u64, crate::ir::types::BlockId)>,
}

/// Number of index bits in the AArch64 direct-mapped JIT fast TLB (`1 << 10 = 1024`).
pub const A64_FAST_TLB_BITS: u32 = 10;
/// Number of entries in the AArch64 direct-mapped JIT fast TLB.
pub const A64_FAST_TLB_SIZE: usize = 1 << A64_FAST_TLB_BITS;
/// Index bitmask for `(va >> 12) & A64_FAST_TLB_MASK`.
pub const A64_FAST_TLB_MASK: u64 = (A64_FAST_TLB_SIZE as u64) - 1;

/// One 16-byte direct-mapped entry in the AArch64 JIT inline fast TLB.
///
/// A valid entry maps one 4 KiB guest virtual page (`vpage_tag = va & !0xFFF`)
/// to a contiguous 4 KiB host RAM page via `host_addend = host_page_ptr.wrapping_sub(vpage_tag)`.
/// On a hit (`(va & !0xFFF) == entry.vpage_tag`), the host address is simply
/// `va.wrapping_add(entry.host_addend)`.
///
/// An invalid entry stores `vpage_tag = u64::MAX` (`!0`), which can never match
/// `(va & !0xFFF)` because a page-aligned tag always has its low 12 bits clear.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct A64FastTlbEntry {
    pub vpage_tag: u64,
    pub host_addend: u64,
}

impl Default for A64FastTlbEntry {
    fn default() -> Self {
        Self::INVALID
    }
}

impl A64FastTlbEntry {
    pub const INVALID: Self = Self {
        vpage_tag: u64::MAX,
        host_addend: 0,
    };

    /// An entry for slot `index` whose tag is a page that belongs to another
    /// slot, and not to the next one. Code that removes the page offset after it
    /// has compared an address with the tag needs this: [`Self::INVALID`] would
    /// match addresses in the last page.
    pub const fn empty(index: usize) -> Self {
        Self {
            vpage_tag: ((index ^ (A64_FAST_TLB_SIZE / 2)) as u64) << 12,
            host_addend: 0,
        }
    }

    /// Byte size of one entry (`16`, so `index << 4` addresses the slot).
    pub const SIZE: usize = 16;
    pub const VPAGE_TAG_OFFSET: i32 = 0;
    pub const HOST_ADDEND_OFFSET: i32 = 8;
}

/// Two-register return ABI for AArch64 scalar load and atomic RMW/CAS helpers:
/// `value` in x0/RAX, `ok` (non-zero on success) in x1/RDX.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct A64LoadRet {
    pub value: u64,
    pub ok: u64,
}

/// Stack-passed parameter/result block for AArch64 `CasPair` helpers on
/// cross-ISA hosts (`cas_pair_fn(ctx, addr, args_ptr, order) -> ok`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct A64CasPairArgs {
    pub expected_lo: u64,
    pub expected_hi: u64,
    pub new_lo: u64,
    pub new_hi: u64,
    pub old_lo: u64,
    pub old_hi: u64,
    pub size: u64,
    pub success: u64,
}

/// 64-byte stack-passed 128-bit operand/result block for cross-ISA AArch64
/// SIMD helpers (`simd_op_fn(state, args_ptr, op_code, arg0, arg1) -> ok`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct A64SimdOpArgs {
    pub dst: [u64; 2],
    pub src1: [u64; 2],
    pub src2: [u64; 2],
    pub src3: [u64; 2],
}

/// AArch64-host identity-map register file.
///
/// The native entry trampoline maps the architectural X/V register images into
/// matching host registers. The same host ABI is also used by the constrained
/// x86-on-AArch64 bridge, whose additional dynamic feature state is appended
/// after the architecture-neutral exit metadata. NZCV is stored in
/// architectural PSTATE position (bits 31:28); the remaining bits are
/// preserved as zero for now.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aarch64GuestRegs {
    /// X0-X30.
    pub x: [u64; 31],
    /// Stack pointer.
    pub sp: u64,
    /// Program counter.
    pub pc: u64,
    /// PSTATE.NZCV in bits 31:28.
    pub nzcv: u64,
    /// Floating-point control register.
    pub fpcr: u64,
    /// Floating-point status register.
    pub fpsr: u64,
    /// V0-V31 as low/high u64 pairs.
    pub v: [u64; 64],
    /// Opaque context pointer passed as arg0 to AArch64 memory helpers.
    pub ctx: u64,
    /// Address of the load helper
    /// `extern "C" fn(ctx, addr, size, signed) -> (value, ok)`. The 16-byte
    /// return is an AAPCS64 two-eightbyte value: `value` in x0, `ok` (non-zero
    /// on success) in x1. The identity-map AArch64 lowerer's `Load` call-out
    /// fault-bails (records the faulting PC and exits to the interpreter) when
    /// `ok == 0` — so a `#[repr(C)] { value: u64, ok: u64 }` return is required
    /// for precise fault restart (analogous to the x86 helper's RAX:RDX).
    pub load_fn: u64,
    /// Address of `extern "C" fn(ctx, addr, value, size) -> ok` (non-zero on
    /// success; `ok == 0` fault-bails like the load helper).
    pub store_fn: u64,
    /// Address armed by the last load-exclusive.
    pub exclusive_addr: u64,
    /// Byte size armed by the last load-exclusive.
    pub exclusive_size: u64,
    /// Non-zero when the exclusive monitor is armed.
    pub exclusive_valid: u64,
    /// Address of the vector-load helper
    /// `extern "C" fn(state: *mut Aarch64GuestRegs, addr, dst_idx, size) -> ok`.
    /// It reads `size` bytes from guest memory (via `state.ctx`), zero-pads to 16
    /// bytes, and writes them into `state.v[2*dst_idx..]`; the lowered code then
    /// reloads the destination V register from that slot. Reusing `v[]` as the
    /// transfer scratch avoids a separate buffer.
    pub vec_load_fn: u64,
    /// Address of the vector-store helper
    /// `extern "C" fn(state, addr, src_idx, size) -> ok`: reads `state.v[2*src_idx..]`
    /// (which the lowered code has just written from the source V register) and
    /// stores `size` bytes to guest memory.
    pub vec_store_fn: u64,
    /// Native-region exit metadata. Bit 0 records that an exit occurred; the
    /// remaining bits carry architecture-specific state changes that cannot be
    /// represented by `pc` alone (currently AArch32 CPSR.T interworking).
    pub exit_flags: u64,
    /// Dynamic Intel APX enable state for admitted x86-on-AArch64 regions.
    /// Ordinary AArch64 and AArch32 guests leave this zero and cannot admit
    /// x86-specific feature guards through their native gates.
    pub x86_apx_enabled: u64,
    /// Dynamic AMD TBM enable state for admitted x86-on-AArch64 regions.
    pub x86_tbm_enabled: u64,
    /// Non-zero when the bridged x86 guest is in protected, non-virtual-8086
    /// 64-bit mode. Architectural compatibility-mode TBM deoptimizes because
    /// the strict x86-64 lifter models long-mode XOP.W and address defaults.
    pub x86_tbm_mode_valid: u64,
    /// Opaque scoped context for state-backed PAuth/instruction helpers.
    pub pauth_context: u64,
    /// `extern "C" fn(state, phase, raw, pc, features) -> ok`. Zero declines
    /// before execution; the callback records exact errors in its context.
    pub pauth_fn: u64,
    /// Absolute wrapping x86 guest retirement count for the native bridge.
    pub x86_retired_count: u64,
    /// Host FPCR saved by `rax_a64_enter_native_fp` so memory and PAuth helpers
    /// restore the exact host floating-point control state before calling Rust.
    pub host_fpcr: u64,
    /// LSE AtomicRmw helper for cross-ISA AArch64 lowering:
    /// `extern "C" fn(ctx, addr, src, op, size, order) -> A64LoadRet`.
    pub atomic_rmw_fn: u64,
    /// LSE CAS helper for cross-ISA AArch64 lowering:
    /// `extern "C" fn(ctx, addr, expected, new_val, size, order) -> A64LoadRet`.
    pub cas_fn: u64,
    /// LSE CASP helper for cross-ISA AArch64 lowering:
    /// `extern "C" fn(ctx, addr, args_ptr, order) -> ok`.
    pub cas_pair_fn: u64,
    /// Scalar FP helper (exact FPCR/FPSR/NaN/AHP/rounding) for cross-ISA lowering:
    /// `extern "C" fn(state, desc, a, b, c) -> result`.
    pub fp_op_fn: u64,
    /// Vector FP / saturating / resize / table helper for cross-ISA lowering:
    /// `extern "C" fn(state, opcode, arg0, arg1, arg2) -> ok`.
    pub simd_op_fn: u64,
    /// Remaining backward-edge / slice loop budget; decremented on budgeted
    /// native backedges and exits cleanly when it reaches 1.
    pub loop_budget: u64,
    /// Absolute wrapping count of retired guest instructions (updated per block).
    pub retired_count: u64,
    /// Optional exact remaining instruction budget (`u64::MAX` when unbounded,
    /// or `N` during `run_retirement_budget(N)` / bounded user slices).
    pub retirement_budget: u64,
    /// Pointer to `[A64FastTlbEntry; A64_FAST_TLB_SIZE]` for inline plain-RAM
    /// read hits, or `0` when the inline fast TLB is disabled.
    pub read_tlb_ptr: u64,
    /// Pointer to `[A64FastTlbEntry; A64_FAST_TLB_SIZE]` for inline plain-RAM
    /// write hits (never holds read-only or compiled code pages), or `0`.
    pub write_tlb_ptr: u64,
    /// Per-instruction direct-interpreter fallback callback:
    /// `extern "C" fn(state, guest_pc, next_pc, alt_pc, has_alt) -> u64`.
    pub insn_fallback_fn: u64,
    /// Fault-atomic GPR `LoadPair` helper:
    /// `extern "C" fn(ctx, addr, size, out1: *mut u64, out2: *mut u64) -> ok`.
    pub pair_load_fn: u64,
    /// Fault-atomic GPR `StorePair` helper (pre-validates both halves before writing):
    /// `extern "C" fn(ctx, addr, v1, v2, size) -> ok`.
    pub pair_store_fn: u64,
    /// Load-exclusive (`LDXR`/`LDAXR`) helper:
    /// `extern "C" fn(ctx, addr, size) -> A64LoadRet`.
    pub load_excl_fn: u64,
    /// Store-exclusive (`STXR`/`STLXR`) helper:
    /// `extern "C" fn(ctx, addr, value, size) -> A64LoadRet` (`value` = status 0/1, `ok` = access ok).
    /// `size` may have [`exclusive_monitor::A64FrameMonitor::OPEN_GRANULE`] if
    /// `pass_on_monitor_fn` is set.
    pub store_excl_fn: u64,
    /// Clear-exclusive (`CLREX`) helper:
    /// `extern "C" fn(ctx)`.
    pub clear_excl_fn: u64,
    /// Shadow bits for x86-on-ARM64 bridge (PF/AF/DF and non-NZCV state).
    pub x86_flags_shadow: u64,
    /// FS segment base for x86-on-ARM64 memory helpers.
    pub x86_fs_base: u64,
    /// GS segment base for x86-on-ARM64 memory helpers.
    pub x86_gs_base: u64,
    /// Lift-through-calls callback for x86-on-ARM64 regions.
    pub x86_call_fn: u64,
    /// Structured native exit classification (`EXIT_REASON_*`).
    pub exit_reason: u64,
    /// Pointer to this vCPU's `VcpuKick` atomic bits (`*const AtomicU32`, or `0`
    /// in standalone frames). Checked on budgeted backedges for instant async
    /// preemption. Append-only.
    pub exit_request_ptr: u64,
    /// Fault-atomic V-register `LoadPair` helper:
    /// `extern "C" fn(state, addr, idx1, idx2, size) -> ok`, where `size` is the
    /// 4, 8, or 16 bytes of one register. Both halves are read before either
    /// `v[2*idx..]` slot is written, and each slot is zero-extended to 128 bits.
    pub vec_pair_load_fn: u64,
    /// Fault-atomic V-register `StorePair` helper:
    /// `extern "C" fn(state, addr, idx1, idx2, size) -> ok`. It checks both
    /// halves before it stores the low `size` bytes of either `v[2*idx..]` slot.
    pub vec_pair_store_fn: u64,
    /// Pointer to the [`x86_guest::X86A64ExtState`] of an x86-64 guest, or `0`
    /// for other guests.
    pub x86_ext_ptr: u64,
    /// Interprets one load or store in the middle of a block:
    /// `extern "C" fn(state, guest_pc, completed, addr, bytes, access) -> continue`.
    /// `completed` counts the instructions of the block before this one, and
    /// `access` has the `ACCESS_*` bits. The callback returns 0 if native code
    /// has to leave at `state.pc`, with these instructions already added to
    /// `retired_count`.
    pub access_callout_fn: u64,
    /// Executes the instruction `word` in the middle of a block:
    /// `extern "C" fn(state, guest_pc, completed, word) -> continue`, with the
    /// contract of `access_callout_fn`. A branch leaves its target in
    /// `state.pc`, and native code continues there.
    pub instruction_helper_fn: u64,
    /// The TLBs of the guest's unprivileged loads and stores, `LDTR` and `STTR`,
    /// in the format of `read_tlb_ptr` and `write_tlb_ptr`.
    pub user_read_tlb_ptr: u64,
    pub user_write_tlb_ptr: u64,
    /// `A64JumpTables::address`, the regions that a linked region may branch to.
    /// Such a region requires a table, as it requires `exit_request_ptr` and the
    /// TLBs.
    pub jump_table_ptr: u64,
    /// The last branch between two linked regions that set PSTATE.BTYPE:
    /// `retired_count` after it times four, plus the BTYPE. The BTYPE still
    /// applies if native code returns with this `retired_count`, because the
    /// region at the target has not executed an instruction.
    pub typed_link: u64,
    /// `A64PauthResults::address`, or 0 without results of pointer
    /// authentication.
    pub pauth_results_ptr: u64,
    /// A number for the keys, controls and features that pointer authentication
    /// depends on now, in the bits above the low byte. Native code only uses
    /// results that were recorded with the same number.
    pub pauth_environment: u64,
    /// Not 0 while the host registers hold V0-V31, FPCR and FPSR of the guest,
    /// because the trampoline for them entered native code. The callbacks of a
    /// linked region without such operations on an AArch64 host then have to
    /// transfer them as well.
    pub vectors_live: u64,
    /// Address of an [`exclusive_monitor::A64ExclusiveMonitor`], or 0 if native
    /// code has to let the CPU execute every exclusive access.
    pub exclusive_monitor_ptr: u64,
    /// Exclusive access to a pair of doublewords, `LDXP` and `STXP`:
    /// `extern "C" fn(ctx, addr, pair: *mut [u64; 2], store) -> A64LoadRet`. A
    /// load writes `pair`. A store reads it and returns its status as `value`.
    pub exclusive_pair_fn: u64,
    /// Counts down the accesses of native code to another page than the last one
    /// through the same base register, see [`recent_pages`] and, for an x86-64 guest,
    /// [`crate::abi::recent_pages`].
    pub page_changes_left: u64,
    /// Guest PC of the access that has counted down to 0. The runtime clears it.
    pub page_change_pc: u64,
    /// Memory for a loop that uses translations from in front of it: the
    /// iterations left while a callback runs, or for an x86-64 guest the count of
    /// instructions at which they end, and the host addresses. Only native code
    /// uses it.
    pub page_loop: [u64; 6],
    /// A linked region starts a pass if `retired_count` and the pass stay within
    /// this limit. Otherwise it looks for a request in `exit_request_ptr` and
    /// raises the limit within `retirement_budget`, see
    /// [`Self::allow_retirement`]. The regions of an x86-64 guest count in `x[27]`,
    /// see [`Self::allow_x86_retirement`].
    pub retirement_limit: u64,
    /// The last distances between guest and host addresses that loads of an x86-64
    /// or AArch64 guest have found, by the number of the base register modulo
    /// [`Self::DISTANCES`]. Native code expects them again, and compares them with
    /// the entry of the fast TLB before a load takes effect. Only native code uses
    /// them.
    pub distances: [u64; Self::DISTANCES],
    /// Reserve the location of a load-exclusive in native code for an x86-64 host:
    /// `extern "C" fn(ctx, monitor: *const A64FrameMonitor) -> armed`. The result is 0
    /// if the memory has changed since the load, see
    /// [`exclusive_monitor::A64FrameMonitor`]. Without it, native code loads again with
    /// `load_excl_fn`.
    pub pass_on_monitor_fn: u64,
}

impl Default for Aarch64GuestRegs {
    fn default() -> Self {
        Self {
            jump_table_ptr: 0,
            typed_link: 0,
            pauth_results_ptr: 0,
            pauth_environment: 0,
            vectors_live: 0,
            exclusive_monitor_ptr: 0,
            exclusive_pair_fn: 0,
            page_changes_left: 0,
            page_change_pc: 0,
            page_loop: [0; 6],
            retirement_limit: 0,
            distances: [0; Self::DISTANCES],
            pass_on_monitor_fn: 0,
            x86_ext_ptr: 0,
            access_callout_fn: 0,
            instruction_helper_fn: 0,
            user_read_tlb_ptr: 0,
            user_write_tlb_ptr: 0,
            x: [0; 31],
            sp: 0,
            pc: 0,
            nzcv: 0,
            fpcr: 0,
            fpsr: 0,
            v: [0; 64],
            ctx: 0,
            load_fn: 0,
            store_fn: 0,
            exclusive_addr: 0,
            exclusive_size: 0,
            exclusive_valid: 0,
            vec_load_fn: 0,
            vec_store_fn: 0,
            exit_flags: 0,
            x86_apx_enabled: 0,
            x86_tbm_enabled: 0,
            x86_tbm_mode_valid: 0,
            pauth_context: 0,
            pauth_fn: 0,
            x86_retired_count: 0,
            host_fpcr: 0,
            atomic_rmw_fn: 0,
            cas_fn: 0,
            cas_pair_fn: 0,
            fp_op_fn: 0,
            simd_op_fn: 0,
            loop_budget: 0,
            retired_count: 0,
            retirement_budget: u64::MAX,
            read_tlb_ptr: 0,
            write_tlb_ptr: 0,
            insn_fallback_fn: 0,
            pair_load_fn: 0,
            pair_store_fn: 0,
            load_excl_fn: 0,
            store_excl_fn: 0,
            clear_excl_fn: 0,
            x86_flags_shadow: 0,
            x86_fs_base: 0,
            x86_gs_base: 0,
            x86_call_fn: 0,
            exit_reason: 0,
            exit_request_ptr: 0,
            vec_pair_load_fn: 0,
            vec_pair_store_fn: 0,
        }
    }
}

impl Aarch64GuestRegs {
    pub const X0_OFFSET: i32 = 0;
    pub const SP_OFFSET: i32 = 31 * 8;
    pub const PC_OFFSET: i32 = 32 * 8;
    pub const NZCV_OFFSET: i32 = 33 * 8;
    pub const FPCR_OFFSET: i32 = 34 * 8;
    pub const FPSR_OFFSET: i32 = 35 * 8;
    pub const V_OFFSET: i32 = 36 * 8;
    pub const CTX_OFFSET: i32 = Self::V_OFFSET + 64 * 8;
    pub const LOAD_FN_OFFSET: i32 = Self::CTX_OFFSET + 8;
    pub const STORE_FN_OFFSET: i32 = Self::LOAD_FN_OFFSET + 8;
    pub const EXCLUSIVE_ADDR_OFFSET: i32 = Self::STORE_FN_OFFSET + 8;
    pub const EXCLUSIVE_SIZE_OFFSET: i32 = Self::EXCLUSIVE_ADDR_OFFSET + 8;
    pub const EXCLUSIVE_VALID_OFFSET: i32 = Self::EXCLUSIVE_SIZE_OFFSET + 8;
    pub const VEC_LOAD_FN_OFFSET: i32 = Self::EXCLUSIVE_VALID_OFFSET + 8;
    pub const VEC_STORE_FN_OFFSET: i32 = Self::VEC_LOAD_FN_OFFSET + 8;
    pub const EXIT_FLAGS_OFFSET: i32 = Self::VEC_STORE_FN_OFFSET + 8;
    pub const X86_APX_ENABLED_OFFSET: i32 = Self::EXIT_FLAGS_OFFSET + 8;
    pub const X86_TBM_ENABLED_OFFSET: i32 = Self::X86_APX_ENABLED_OFFSET + 8;
    pub const X86_TBM_MODE_VALID_OFFSET: i32 = Self::X86_TBM_ENABLED_OFFSET + 8;

    pub const PAUTH_CONTEXT_OFFSET: i32 = Self::X86_TBM_MODE_VALID_OFFSET + 8;
    pub const PAUTH_FN_OFFSET: i32 = Self::PAUTH_CONTEXT_OFFSET + 8;
    pub const X86_RETIRED_COUNT_OFFSET: i32 = Self::PAUTH_FN_OFFSET + 8;
    pub const HOST_FPCR_OFFSET: i32 = Self::X86_RETIRED_COUNT_OFFSET + 8;
    pub const ATOMIC_RMW_FN_OFFSET: i32 = Self::HOST_FPCR_OFFSET + 8;
    pub const CAS_FN_OFFSET: i32 = Self::ATOMIC_RMW_FN_OFFSET + 8;
    pub const CAS_PAIR_FN_OFFSET: i32 = Self::CAS_FN_OFFSET + 8;
    pub const FP_OP_FN_OFFSET: i32 = Self::CAS_PAIR_FN_OFFSET + 8;
    pub const SIMD_OP_FN_OFFSET: i32 = Self::FP_OP_FN_OFFSET + 8;
    pub const LOOP_BUDGET_OFFSET: i32 = Self::SIMD_OP_FN_OFFSET + 8;
    pub const RETIRED_COUNT_OFFSET: i32 = Self::LOOP_BUDGET_OFFSET + 8;
    pub const RETIREMENT_BUDGET_OFFSET: i32 = Self::RETIRED_COUNT_OFFSET + 8;
    pub const READ_TLB_PTR_OFFSET: i32 = Self::RETIREMENT_BUDGET_OFFSET + 8;
    pub const WRITE_TLB_PTR_OFFSET: i32 = Self::READ_TLB_PTR_OFFSET + 8;
    pub const INSN_FALLBACK_FN_OFFSET: i32 = Self::WRITE_TLB_PTR_OFFSET + 8;
    pub const PAIR_LOAD_FN_OFFSET: i32 = Self::INSN_FALLBACK_FN_OFFSET + 8;
    pub const PAIR_STORE_FN_OFFSET: i32 = Self::PAIR_LOAD_FN_OFFSET + 8;
    pub const LOAD_EXCL_FN_OFFSET: i32 = Self::PAIR_STORE_FN_OFFSET + 8;
    pub const STORE_EXCL_FN_OFFSET: i32 = Self::LOAD_EXCL_FN_OFFSET + 8;
    pub const CLEAR_EXCL_FN_OFFSET: i32 = Self::STORE_EXCL_FN_OFFSET + 8;
    pub const X86_FLAGS_SHADOW_OFFSET: i32 = Self::CLEAR_EXCL_FN_OFFSET + 8;
    pub const X86_FS_BASE_OFFSET: i32 = Self::X86_FLAGS_SHADOW_OFFSET + 8;
    pub const X86_GS_BASE_OFFSET: i32 = Self::X86_FS_BASE_OFFSET + 8;
    pub const X86_CALL_FN_OFFSET: i32 = Self::X86_GS_BASE_OFFSET + 8;
    pub const EXIT_REASON_OFFSET: i32 = Self::X86_CALL_FN_OFFSET + 8;
    pub const EXIT_REQUEST_PTR_OFFSET: i32 = Self::EXIT_REASON_OFFSET + 8;
    pub const VEC_PAIR_LOAD_FN_OFFSET: i32 = Self::EXIT_REQUEST_PTR_OFFSET + 8;
    pub const VEC_PAIR_STORE_FN_OFFSET: i32 = Self::VEC_PAIR_LOAD_FN_OFFSET + 8;
    pub const X86_EXT_PTR_OFFSET: i32 = Self::VEC_PAIR_STORE_FN_OFFSET + 8;
    pub const ACCESS_CALLOUT_FN_OFFSET: i32 = Self::X86_EXT_PTR_OFFSET + 8;
    pub const INSTRUCTION_HELPER_FN_OFFSET: i32 = Self::ACCESS_CALLOUT_FN_OFFSET + 8;
    pub const USER_READ_TLB_PTR_OFFSET: i32 = Self::INSTRUCTION_HELPER_FN_OFFSET + 8;
    pub const USER_WRITE_TLB_PTR_OFFSET: i32 = Self::USER_READ_TLB_PTR_OFFSET + 8;
    pub const JUMP_TABLE_PTR_OFFSET: i32 = Self::USER_WRITE_TLB_PTR_OFFSET + 8;
    pub const TYPED_LINK_OFFSET: i32 = Self::JUMP_TABLE_PTR_OFFSET + 8;
    pub const PAUTH_RESULTS_PTR_OFFSET: i32 = Self::TYPED_LINK_OFFSET + 8;
    pub const PAUTH_ENVIRONMENT_OFFSET: i32 = Self::PAUTH_RESULTS_PTR_OFFSET + 8;
    pub const VECTORS_LIVE_OFFSET: i32 = Self::PAUTH_ENVIRONMENT_OFFSET + 8;
    pub const EXCLUSIVE_MONITOR_PTR_OFFSET: i32 = Self::VECTORS_LIVE_OFFSET + 8;
    pub const EXCLUSIVE_PAIR_FN_OFFSET: i32 = Self::EXCLUSIVE_MONITOR_PTR_OFFSET + 8;
    pub const PAGE_CHANGES_LEFT_OFFSET: i32 = Self::EXCLUSIVE_PAIR_FN_OFFSET + 8;
    pub const PAGE_CHANGE_PC_OFFSET: i32 = Self::PAGE_CHANGES_LEFT_OFFSET + 8;
    pub const PAGE_LOOP_OFFSET: i32 = Self::PAGE_CHANGE_PC_OFFSET + 8;
    pub const RETIREMENT_LIMIT_OFFSET: i32 = Self::PAGE_LOOP_OFFSET + 6 * 8;
    pub const DISTANCES_OFFSET: i32 = Self::RETIREMENT_LIMIT_OFFSET + 8;
    pub const PASS_ON_MONITOR_FN_OFFSET: i32 = Self::DISTANCES_OFFSET + Self::DISTANCES as i32 * 8;

    /// Distances in [`Self::distances`]. The base registers of an x86-64 guest have
    /// one each.
    pub const DISTANCES: usize = 16;

    /// Instructions that linked regions retire between two looks at
    /// `exit_request_ptr`, unless a loop with translations from in front of it
    /// goes on for longer. No less than the longest pass of a region.
    pub const RETIREMENT_SLICE: u64 = 4096;

    /// [`Self::RETIREMENT_SLICE`] for an x86-64 guest. The end of a slice is also the
    /// end of a loop with translations from in front of it, which costs more.
    pub const X86_SLICE: u64 = 4 * Self::RETIREMENT_SLICE;

    /// The access of an `access_callout_fn` writes memory.
    pub const ACCESS_WRITES: u64 = 1 << 0;
    /// The access of an `access_callout_fn` has the permissions of EL0.
    pub const ACCESS_UNPRIVILEGED: u64 = 1 << 1;
    /// Native code can repeat the instruction of an `access_callout_fn`, a
    /// load-exclusive that uses the monitor of the host.
    pub const ACCESS_REPEATABLE: u64 = 1 << 2;
    /// Native code can repeat the instruction of an `access_callout_fn`. It has left the
    /// instruction because the TLB does not have the page, or for a reason that a
    /// translation does not change, so the runtime asks for the repetition only if
    /// the page is new in the TLB. An exclusive access uses the monitor of native code.
    pub const ACCESS_RETRIES: u64 = 1 << 3;
    /// Result of an `access_callout_fn` that has done nothing but provide the
    /// translation. Native code repeats the instruction.
    pub const ACCESS_REPEATS: u64 = 2;

    /// A native exit, rather than an ordinary `Return`, recorded `pc`.
    pub const EXIT_VALID: u64 = 1 << 0;
    /// The AArch32 exit selected Thumb state.
    pub const EXIT_AARCH32_T: u64 = 1 << 1;
    /// [`Self::EXIT_AARCH32_T`] contains a CPSR.T update.
    pub const EXIT_AARCH32_T_VALID: u64 = 1 << 2;
    /// Another CPU has changed the location of a load-exclusive of native code, so the
    /// PE has an event.
    pub const EXIT_MONITOR_LOST: u64 = 1 << 3;

    /// Normal frontier or fallthrough exit.
    pub const EXIT_REASON_FRONTIER: u64 = 0;
    /// Loop or retirement budget exhausted cleanly at a block boundary.
    pub const EXIT_REASON_BUDGET: u64 = 1;
    /// Memory, atomic, or helper fault bailout at the faulting instruction PC.
    pub const EXIT_REASON_FAULT: u64 = 2;
    /// Per-instruction fallback helper bailed (exception, mode change, SMC, etc.).
    pub const EXIT_REASON_FALLBACK_BAIL: u64 = 3;
    /// Direct or indirect guest call exit (`BL` / `BLR`); target PC is in `pc`.
    pub const EXIT_REASON_CALL: u64 = 4;
    /// Indirect branch or return exit (`BR` / `RET`); target PC is in `pc`.
    pub const EXIT_REASON_INDIRECT: u64 = 5;

    /// Let linked regions retire up to `budget` instructions, less than 2^63. The
    /// first region has passes of up to `pass` instructions. It ends after one if
    /// the runtime `is_requested` to return, so that a request which stays does
    /// not keep native code from running.
    pub fn allow_retirement(&mut self, budget: u64, pass: u64, is_requested: bool) {
        self.retired_count = 0;
        self.retirement_budget = budget;
        let slice = if is_requested {
            pass
        } else {
            Self::RETIREMENT_SLICE
        };
        self.retirement_limit = budget.min(slice);
    }

    /// Let regions of an x86-64 guest retire up to `budget` instructions, less than
    /// 2^63, from the count in `x[27]` on.
    pub fn allow_x86_retirement(&mut self, budget: u64) {
        let count = self.x[27];
        self.retirement_budget = count.wrapping_add(budget);
        self.retirement_limit = count.wrapping_add(budget.min(Self::X86_SLICE));
    }

    /// Take an instruction from the budget that a region of an x86-64 guest has not
    /// retired.
    pub fn charge_x86_retirement(&mut self) {
        self.retirement_budget = self.retirement_budget.wrapping_sub(1);
        self.retirement_limit = self.retirement_limit.wrapping_sub(1);
    }

    /// Let the region of an x86-64 guest, whose count is in `x[27]`, look for a
    /// request before its next pass.
    pub fn end_x86_slice(&mut self) {
        self.retirement_limit = self.x[27].wrapping_sub(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{offset_of, size_of};

    #[test]
    fn fast_tlb_entry_layout() {
        assert_eq!(size_of::<A64FastTlbEntry>(), A64FastTlbEntry::SIZE);
        assert_eq!(
            offset_of!(A64FastTlbEntry, vpage_tag) as i32,
            A64FastTlbEntry::VPAGE_TAG_OFFSET
        );
        assert_eq!(
            offset_of!(A64FastTlbEntry, host_addend) as i32,
            A64FastTlbEntry::HOST_ADDEND_OFFSET
        );
    }

    #[test]
    fn empty_fast_tlb_entries_match_no_page_of_their_slot() {
        for index in 0..A64_FAST_TLB_SIZE {
            let tag = A64FastTlbEntry::empty(index).vpage_tag;
            assert_eq!(tag & 0xfff, 0);
            // An operand can end in the page of the next slot.
            let slot = (tag >> 12) as usize % A64_FAST_TLB_SIZE;
            assert_ne!(slot, index);
            assert_ne!(slot, (index + 1) % A64_FAST_TLB_SIZE);
        }
    }

    #[test]
    fn aarch64_guest_regs_offsets_match_abi() {
        assert_eq!(
            offset_of!(Aarch64GuestRegs, x) as i32,
            Aarch64GuestRegs::X0_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, sp) as i32,
            Aarch64GuestRegs::SP_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, pc) as i32,
            Aarch64GuestRegs::PC_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, nzcv) as i32,
            Aarch64GuestRegs::NZCV_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, fpcr) as i32,
            Aarch64GuestRegs::FPCR_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, fpsr) as i32,
            Aarch64GuestRegs::FPSR_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, v) as i32,
            Aarch64GuestRegs::V_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, ctx) as i32,
            Aarch64GuestRegs::CTX_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, load_fn) as i32,
            Aarch64GuestRegs::LOAD_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, store_fn) as i32,
            Aarch64GuestRegs::STORE_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, vec_load_fn) as i32,
            Aarch64GuestRegs::VEC_LOAD_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, vec_store_fn) as i32,
            Aarch64GuestRegs::VEC_STORE_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, exit_flags) as i32,
            Aarch64GuestRegs::EXIT_FLAGS_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, host_fpcr) as i32,
            Aarch64GuestRegs::HOST_FPCR_OFFSET
        );
        assert_eq!(offset_of!(Aarch64GuestRegs, host_fpcr), 920);
        assert_eq!(
            offset_of!(Aarch64GuestRegs, atomic_rmw_fn) as i32,
            Aarch64GuestRegs::ATOMIC_RMW_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, cas_fn) as i32,
            Aarch64GuestRegs::CAS_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, cas_pair_fn) as i32,
            Aarch64GuestRegs::CAS_PAIR_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, fp_op_fn) as i32,
            Aarch64GuestRegs::FP_OP_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, simd_op_fn) as i32,
            Aarch64GuestRegs::SIMD_OP_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, loop_budget) as i32,
            Aarch64GuestRegs::LOOP_BUDGET_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, retired_count) as i32,
            Aarch64GuestRegs::RETIRED_COUNT_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, retirement_budget) as i32,
            Aarch64GuestRegs::RETIREMENT_BUDGET_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, read_tlb_ptr) as i32,
            Aarch64GuestRegs::READ_TLB_PTR_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, write_tlb_ptr) as i32,
            Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, insn_fallback_fn) as i32,
            Aarch64GuestRegs::INSN_FALLBACK_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, pair_load_fn) as i32,
            Aarch64GuestRegs::PAIR_LOAD_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, pair_store_fn) as i32,
            Aarch64GuestRegs::PAIR_STORE_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, load_excl_fn) as i32,
            Aarch64GuestRegs::LOAD_EXCL_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, store_excl_fn) as i32,
            Aarch64GuestRegs::STORE_EXCL_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, clear_excl_fn) as i32,
            Aarch64GuestRegs::CLEAR_EXCL_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, x86_flags_shadow) as i32,
            Aarch64GuestRegs::X86_FLAGS_SHADOW_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, x86_fs_base) as i32,
            Aarch64GuestRegs::X86_FS_BASE_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, x86_gs_base) as i32,
            Aarch64GuestRegs::X86_GS_BASE_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, x86_call_fn) as i32,
            Aarch64GuestRegs::X86_CALL_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, exit_reason) as i32,
            Aarch64GuestRegs::EXIT_REASON_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, exit_request_ptr) as i32,
            Aarch64GuestRegs::EXIT_REQUEST_PTR_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, vec_pair_load_fn) as i32,
            Aarch64GuestRegs::VEC_PAIR_LOAD_FN_OFFSET
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, vec_pair_store_fn) as i32,
            Aarch64GuestRegs::VEC_PAIR_STORE_FN_OFFSET
        );
    }

    #[test]
    fn aarch64_guest_state_layout_matches_native_exit_offsets() {
        assert_eq!(
            offset_of!(Aarch64GuestRegs, pc),
            Aarch64GuestRegs::PC_OFFSET as usize
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, vec_store_fn),
            Aarch64GuestRegs::VEC_STORE_FN_OFFSET as usize
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, exit_flags),
            Aarch64GuestRegs::EXIT_FLAGS_OFFSET as usize
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, x86_apx_enabled),
            Aarch64GuestRegs::X86_APX_ENABLED_OFFSET as usize
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, x86_tbm_enabled),
            Aarch64GuestRegs::X86_TBM_ENABLED_OFFSET as usize
        );
        assert_eq!(
            offset_of!(Aarch64GuestRegs, x86_tbm_mode_valid),
            Aarch64GuestRegs::X86_TBM_MODE_VALID_OFFSET as usize
        );
        assert_eq!(Aarch64GuestRegs::EXIT_FLAGS_OFFSET, 864);
        assert_eq!(Aarch64GuestRegs::X86_APX_ENABLED_OFFSET, 872);
        assert_eq!(Aarch64GuestRegs::X86_TBM_ENABLED_OFFSET, 880);
        assert_eq!(Aarch64GuestRegs::X86_TBM_MODE_VALID_OFFSET, 888);
        assert_eq!(offset_of!(Aarch64GuestRegs, pauth_context), 896);
        assert_eq!(offset_of!(Aarch64GuestRegs, pauth_fn), 904);
        assert_eq!(Aarch64GuestRegs::PAUTH_CONTEXT_OFFSET, 896);
        assert_eq!(Aarch64GuestRegs::PAUTH_FN_OFFSET, 904);
        assert_eq!(offset_of!(Aarch64GuestRegs, x86_retired_count), 912);
        assert_eq!(Aarch64GuestRegs::X86_RETIRED_COUNT_OFFSET, 912);
        assert_eq!(offset_of!(Aarch64GuestRegs, host_fpcr), 920);
        assert_eq!(offset_of!(Aarch64GuestRegs, atomic_rmw_fn), 928);
        assert_eq!(offset_of!(Aarch64GuestRegs, cas_fn), 936);
        assert_eq!(offset_of!(Aarch64GuestRegs, cas_pair_fn), 944);
        assert_eq!(offset_of!(Aarch64GuestRegs, fp_op_fn), 952);
        assert_eq!(offset_of!(Aarch64GuestRegs, simd_op_fn), 960);
        assert_eq!(Aarch64GuestRegs::HOST_FPCR_OFFSET, 920);
        assert_eq!(Aarch64GuestRegs::ATOMIC_RMW_FN_OFFSET, 928);
        assert_eq!(Aarch64GuestRegs::CAS_FN_OFFSET, 936);
        assert_eq!(Aarch64GuestRegs::CAS_PAIR_FN_OFFSET, 944);
        assert_eq!(Aarch64GuestRegs::FP_OP_FN_OFFSET, 952);
        assert_eq!(Aarch64GuestRegs::SIMD_OP_FN_OFFSET, 960);
        // The multi-block ABI appends 17 u64 fields after the SIMD helper.
        assert_eq!(Aarch64GuestRegs::LOOP_BUDGET_OFFSET, 968);
        assert_eq!(Aarch64GuestRegs::RETIRED_COUNT_OFFSET, 976);
        assert_eq!(Aarch64GuestRegs::INSN_FALLBACK_FN_OFFSET, 1008);
        assert_eq!(Aarch64GuestRegs::EXIT_REASON_OFFSET, 1088);
        assert_eq!(offset_of!(Aarch64GuestRegs, exit_reason), 1088);
        assert_eq!(Aarch64GuestRegs::EXIT_REQUEST_PTR_OFFSET, 1096);
        assert_eq!(offset_of!(Aarch64GuestRegs, exit_request_ptr), 1096);
        assert_eq!(Aarch64GuestRegs::VEC_PAIR_LOAD_FN_OFFSET, 1104);
        assert_eq!(Aarch64GuestRegs::VEC_PAIR_STORE_FN_OFFSET, 1112);
        assert_eq!(Aarch64GuestRegs::X86_EXT_PTR_OFFSET, 1120);
        assert_eq!(offset_of!(Aarch64GuestRegs, x86_ext_ptr), 1120);
        assert_eq!(Aarch64GuestRegs::ACCESS_CALLOUT_FN_OFFSET, 1128);
        assert_eq!(offset_of!(Aarch64GuestRegs, access_callout_fn), 1128);
        assert_eq!(Aarch64GuestRegs::INSTRUCTION_HELPER_FN_OFFSET, 1136);
        assert_eq!(offset_of!(Aarch64GuestRegs, instruction_helper_fn), 1136);
        assert_eq!(Aarch64GuestRegs::USER_READ_TLB_PTR_OFFSET, 1144);
        assert_eq!(offset_of!(Aarch64GuestRegs, user_read_tlb_ptr), 1144);
        assert_eq!(Aarch64GuestRegs::USER_WRITE_TLB_PTR_OFFSET, 1152);
        assert_eq!(offset_of!(Aarch64GuestRegs, user_write_tlb_ptr), 1152);
        assert_eq!(Aarch64GuestRegs::JUMP_TABLE_PTR_OFFSET, 1160);
        assert_eq!(offset_of!(Aarch64GuestRegs, jump_table_ptr), 1160);
        assert_eq!(Aarch64GuestRegs::TYPED_LINK_OFFSET, 1168);
        assert_eq!(offset_of!(Aarch64GuestRegs, typed_link), 1168);
        assert_eq!(Aarch64GuestRegs::PAUTH_RESULTS_PTR_OFFSET, 1176);
        assert_eq!(offset_of!(Aarch64GuestRegs, pauth_results_ptr), 1176);
        assert_eq!(Aarch64GuestRegs::PAUTH_ENVIRONMENT_OFFSET, 1184);
        assert_eq!(offset_of!(Aarch64GuestRegs, pauth_environment), 1184);
        assert_eq!(Aarch64GuestRegs::VECTORS_LIVE_OFFSET, 1192);
        assert_eq!(offset_of!(Aarch64GuestRegs, vectors_live), 1192);
        assert_eq!(Aarch64GuestRegs::EXCLUSIVE_MONITOR_PTR_OFFSET, 1200);
        assert_eq!(offset_of!(Aarch64GuestRegs, exclusive_monitor_ptr), 1200);
        assert_eq!(Aarch64GuestRegs::EXCLUSIVE_PAIR_FN_OFFSET, 1208);
        assert_eq!(offset_of!(Aarch64GuestRegs, exclusive_pair_fn), 1208);
        assert_eq!(Aarch64GuestRegs::PAGE_CHANGES_LEFT_OFFSET, 1216);
        assert_eq!(offset_of!(Aarch64GuestRegs, page_changes_left), 1216);
        assert_eq!(Aarch64GuestRegs::PAGE_CHANGE_PC_OFFSET, 1224);
        assert_eq!(offset_of!(Aarch64GuestRegs, page_change_pc), 1224);
        assert_eq!(Aarch64GuestRegs::PAGE_LOOP_OFFSET, 1232);
        assert_eq!(offset_of!(Aarch64GuestRegs, page_loop), 1232);
        assert_eq!(Aarch64GuestRegs::RETIREMENT_LIMIT_OFFSET, 1280);
        assert_eq!(offset_of!(Aarch64GuestRegs, retirement_limit), 1280);
        assert_eq!(Aarch64GuestRegs::DISTANCES_OFFSET, 1288);
        assert_eq!(offset_of!(Aarch64GuestRegs, distances), 1288);
        assert_eq!(Aarch64GuestRegs::PASS_ON_MONITOR_FN_OFFSET, 1416);
        assert_eq!(offset_of!(Aarch64GuestRegs, pass_on_monitor_fn), 1416);
        assert_eq!(size_of::<Aarch64GuestRegs>(), 1424);
        assert_eq!(Aarch64GuestRegs::EXIT_VALID, 1);
        assert_eq!(Aarch64GuestRegs::EXIT_AARCH32_T, 2);
        assert_eq!(Aarch64GuestRegs::EXIT_AARCH32_T_VALID, 4);
        assert_eq!(Aarch64GuestRegs::EXIT_MONITOR_LOST, 8);
    }

    #[test]
    fn the_first_limit_is_within_the_budget() {
        const SLICE: u64 = Aarch64GuestRegs::RETIREMENT_SLICE;
        let mut registers = Aarch64GuestRegs {
            retired_count: 7,
            ..Default::default()
        };
        for (budget, is_requested, limit) in [
            (i64::MAX as u64, false, SLICE),
            (SLICE - 1, false, SLICE - 1),
            (i64::MAX as u64, true, 30),
            (29, true, 29),
        ] {
            registers.allow_retirement(budget, 30, is_requested);
            assert_eq!(registers.retired_count, 0);
            assert_eq!(registers.retirement_budget, budget);
            assert_eq!(registers.retirement_limit, limit);
        }
    }

    #[test]
    fn the_limit_of_an_x86_guest_stays_within_its_budget() {
        const SLICE: u64 = Aarch64GuestRegs::X86_SLICE;
        for count in [0, 1000, u64::MAX - 100] {
            for budget in [1, SLICE - 1, SLICE, SLICE + 1, 1 << 62] {
                let mut registers = Aarch64GuestRegs::default();
                registers.x[27] = count;
                registers.allow_x86_retirement(budget);
                let limit = registers.retirement_limit.wrapping_sub(count);
                assert_eq!(limit, budget.min(SLICE));
                assert_eq!(registers.retirement_budget, count.wrapping_add(budget));

                registers.charge_x86_retirement();
                let [left, limit] = [registers.retirement_budget, registers.retirement_limit]
                    .map(|end| end.wrapping_sub(count));
                assert_eq!((left, limit), (budget - 1, budget.min(SLICE) - 1));

                registers.end_x86_slice();
                assert_eq!(registers.retirement_limit, count.wrapping_sub(1));
            }
        }
    }
}
