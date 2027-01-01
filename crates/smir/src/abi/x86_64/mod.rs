//! x86-64 guest register offsets and helper arguments for native code.

use std::mem::offset_of;

pub mod atomic;
pub mod chain_link;
pub mod level_change;
pub mod registers;

pub use atomic::{
    X86AtomicCasFn, X86AtomicCasRet, X86AtomicRmwFn, X86AtomicRmwOp, X86AtomicRmwRet,
};
pub use chain_link::{
    X86_LINK_END_AT_RBP, X86_LINK_ENTRY_AT_RBP, X86_LINK_FLAGS_AT_RBP, X86_LINK_FLAGS_KIND,
    X86_LINK_OPERANDS_AT_RBP, X86_LINK_PC_AT_RBP, X86_LINK_RETURN_AT_RBP, X86_LINK_SAVED_AT_RBP,
    X86_LINK_SETTLE_AT_RBP, X86_LINK_TARGET_AT_RBP, X86FlagRecipe, X86LinkedEntry,
};
pub use level_change::{X86LevelChange, X86LevelChangeFn};
pub use registers::{
    GuestRegs, X86_CHAIN_ENTRIES, X86_CHAIN_SLOT_FACTOR, X86_CHAIN_SLOT_SHIFT, X86_LOOP_SLICE,
    X86_VECTOR_SPILL_SLOTS, X86_VECTOR_STATE_INACTIVE, X86_VECTOR_STATE_K16, X86_VECTOR_STATE_K64,
    X86_VECTOR_STATE_XMM16, X86_VECTOR_STATE_YMM16, X86ChainEntry, X86VectorSpill, x86_chain_slot,
    x86_disabled_tlb,
};

/// Architectural bit-offset term folded into a JIT memory-helper address.
///
/// `BT`/`BTS`/`BTR`/`BTC` with a register bit offset address a bit *string*:
/// the accessed element is
/// `base + ((sign_extend(index) >> shift_right) << shift_left)`, which no
/// [`crate::ir::types::Address`] can express.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86JitBitOffsetTerm {
    /// Architectural GPR encoding holding the bit offset.
    pub index: u8,
    /// Operand width the offset is sign-extended from.
    pub from_width: crate::ir::types::OpWidth,
    /// `log2(bits per element)`: 4, 5 or 6.
    pub shift_right: u8,
    /// `log2(bytes per element)`: 1, 2 or 3.
    pub shift_left: u8,
}

/// Number of x86-64 guest GPR slots in the native JIT register file. APX adds
/// R16-R31, which are state-backed because the host has no physical EGPRs.
pub const X86_GUEST_GPR_COUNT: usize = 32;
/// Byte offset of `GuestRegs.rflags`.
pub const X86_GUEST_RFLAGS_OFFSET: i32 = offset_of!(GuestRegs, rflags) as i32;
/// Byte offset of `GuestRegs.exit_pc`.
pub const X86_GUEST_EXIT_PC_OFFSET: i32 = offset_of!(GuestRegs, exit_pc) as i32;
/// Byte offset of `GuestRegs.ctx`.
pub const X86_GUEST_CTX_OFFSET: i32 = offset_of!(GuestRegs, ctx) as i32;
/// Byte offset of `GuestRegs.load_fn`.
pub const X86_GUEST_LOAD_FN_OFFSET: i32 = offset_of!(GuestRegs, load_fn) as i32;
/// Byte offset of `GuestRegs.store_fn`.
pub const X86_GUEST_STORE_FN_OFFSET: i32 = offset_of!(GuestRegs, store_fn) as i32;
/// Byte offset of `GuestRegs.fs_base`.
pub const X86_GUEST_FS_BASE_OFFSET: i32 = offset_of!(GuestRegs, fs_base) as i32;
/// Byte offset of `GuestRegs.gs_base`.
pub const X86_GUEST_GS_BASE_OFFSET: i32 = offset_of!(GuestRegs, gs_base) as i32;
/// Byte offset of `GuestRegs.call_fn`.
pub const X86_GUEST_CALL_FN_OFFSET: i32 = offset_of!(GuestRegs, call_fn) as i32;
/// Byte offset of `GuestRegs.zmm` (32 architectural 512-bit vector registers).
pub const X86_GUEST_ZMM_OFFSET: i32 = offset_of!(GuestRegs, zmm) as i32;
/// Byte offset of `GuestRegs.k` (eight 64-bit AVX-512 opmask registers).
pub const X86_GUEST_K_OFFSET: i32 = offset_of!(GuestRegs, k) as i32;
/// Byte offset of `GuestRegs.vector_active`.
pub const X86_GUEST_VECTOR_ACTIVE_OFFSET: i32 = offset_of!(GuestRegs, vector_active) as i32;
/// Byte offset of the guest architectural MXCSR value.
pub const X86_GUEST_MXCSR_OFFSET: i32 = offset_of!(GuestRegs, mxcsr) as i32;
/// Byte offset of the host MXCSR value saved by the native trampoline.
pub const X86_HOST_MXCSR_OFFSET: i32 = offset_of!(GuestRegs, host_mxcsr) as i32;
/// Byte offset of the guest IA32_TSC_AUX value consumed by RDPID.
pub const X86_GUEST_TSC_AUX_OFFSET: i32 = offset_of!(GuestRegs, tsc_aux) as i32;
/// Byte offset of the guest PKRU value consumed by RDPKRU/WRPKRU.
pub const X86_GUEST_PKRU_OFFSET: i32 = offset_of!(GuestRegs, pkru) as i32;
/// Byte offset of the guest XCR0 value consumed by XGETBV.
/// `tsc_aux` and `pkru` are adjacent 32-bit fields, preserving u64 alignment.
pub const X86_GUEST_XCR0_OFFSET: i32 = offset_of!(GuestRegs, xcr0) as i32;
/// Byte offset of the guest XGETBV(ECX=1) XINUSE bitmap.
pub const X86_GUEST_XGETBV1_OFFSET: i32 = offset_of!(GuestRegs, xgetbv1) as i32;
/// Byte offset of guest CR4, whose OSXSAVE bit gates XGETBV.
pub const X86_GUEST_CR4_OFFSET: i32 = offset_of!(GuestRegs, cr4) as i32;
/// Byte offset of guest CR0, whose PE bit participates in XSETBV privilege checks.
pub const X86_GUEST_CR0_OFFSET: i32 = offset_of!(GuestRegs, cr0) as i32;
/// Byte offset of the effective current privilege level used by guarded system
/// instructions. Virtual-8086 mode is represented as CPL3.
pub const X86_GUEST_CPL_OFFSET: i32 = offset_of!(GuestRegs, cpl) as i32;
/// Byte offset of the emulator's APX enable policy used to validate XCR0.APX_F.
pub const X86_GUEST_APX_ENABLED_OFFSET: i32 = offset_of!(GuestRegs, apx_enabled) as i32;
/// Byte offset of the helper-backed vector-load function pointer.
pub const X86_GUEST_VEC_LOAD_FN_OFFSET: i32 = offset_of!(GuestRegs, vec_load_fn) as i32;
/// Byte offset of the helper-backed vector-store function pointer.
pub const X86_GUEST_VEC_STORE_FN_OFFSET: i32 = offset_of!(GuestRegs, vec_store_fn) as i32;
/// Byte offset of the helper-backed APX POP2 function pointer.
pub const X86_GUEST_PAIR_LOAD_FN_OFFSET: i32 = offset_of!(GuestRegs, pair_load_fn) as i32;
/// Byte offset of the helper-backed APX PUSH2 function pointer.
pub const X86_GUEST_PAIR_STORE_FN_OFFSET: i32 = offset_of!(GuestRegs, pair_store_fn) as i32;
/// Byte offset of the eight architectural MMX registers.
///
/// This state is appended after the established helper ABI so the hard-coded
/// GPR/ZMM/K/MXCSR trampoline offsets remain stable.
pub const X86_GUEST_MM_OFFSET: i32 = offset_of!(GuestRegs, mm) as i32;
/// Byte offset of the native-MMX marshalling discriminator.
pub const X86_GUEST_MMX_ACTIVE_OFFSET: i32 = offset_of!(GuestRegs, mmx_active) as i32;
/// Value of [`GuestRegs::mmx_active`] for a region that expects the MMX registers
/// in the state at its entry and leaves them there.
pub const X86_MMX_IN_STATE: u64 = 2;
/// Value of [`GuestRegs::xmm_state_active`] for a chain of regions that has all
/// vector registers and the opmasks in the state.
pub const X86_VECTORS_IN_STATE: u64 = 2;
/// Byte offset of the guest architectural x87 tag word.
///
/// MMX instructions set this to zero at their precise SMIR `EnterMmx` point;
/// the host `EMMS` executed by the trampoline is host-state cleanup only.
pub const X86_GUEST_X87_TAG_WORD_OFFSET: i32 = offset_of!(GuestRegs, x87_tag_word) as i32;
/// Byte offset of the deterministic guest-CPUID evaluator function pointer.
pub const X86_GUEST_CPUID_FN_OFFSET: i32 = offset_of!(GuestRegs, cpuid_fn) as i32;
/// Byte offset of the guest Xeon Phi AVX-512 enumeration policy.
pub const X86_GUEST_CPUID_XEON_PHI_AVX512_OFFSET: i32 =
    offset_of!(GuestRegs, cpuid_xeon_phi_avx512) as i32;
/// Byte offset of the guest AVX512_VP2INTERSECT enumeration policy.
pub const X86_GUEST_CPUID_VP2INTERSECT_OFFSET: i32 =
    offset_of!(GuestRegs, cpuid_vp2intersect) as i32;
/// Byte offset of the guest SSE4A enumeration policy.
pub const X86_GUEST_CPUID_SSE4A_OFFSET: i32 = offset_of!(GuestRegs, cpuid_sse4a) as i32;
/// Byte offset of the guest IA32_KERNEL_GS_BASE value used by SWAPGS.
pub const X86_GUEST_KERNEL_GS_BASE_OFFSET: i32 = offset_of!(GuestRegs, kernel_gs_base) as i32;
/// Byte offset of the emulated guest timestamp-counter helper pointer.
pub const X86_GUEST_TSC_FN_OFFSET: i32 = offset_of!(GuestRegs, tsc_fn) as i32;
/// Byte offset of the guest RFLAGS.AC shadow. Native execution must keep host
/// AC clear, so this field is authoritative for the guest bit.
pub const X86_GUEST_AC_FLAG_OFFSET: i32 = offset_of!(GuestRegs, ac_flag) as i32;
/// Byte offset of guest CR2. Newly modeled control-register state is appended
/// so every established helper/trampoline field retains its existing offset.
pub const X86_GUEST_CR2_OFFSET: i32 = offset_of!(GuestRegs, cr2) as i32;
/// Byte offset of guest CR3.
pub const X86_GUEST_CR3_OFFSET: i32 = offset_of!(GuestRegs, cr3) as i32;
/// Byte offset of guest CR8.
pub const X86_GUEST_CR8_OFFSET: i32 = offset_of!(GuestRegs, cr8) as i32;
/// Byte offset of guest DR0. Debug-register state is appended so every
/// established helper/trampoline field retains its existing offset.
pub const X86_GUEST_DR0_OFFSET: i32 = offset_of!(GuestRegs, dr0) as i32;
/// Byte offset of guest DR1.
pub const X86_GUEST_DR1_OFFSET: i32 = offset_of!(GuestRegs, dr1) as i32;
/// Byte offset of guest DR2.
pub const X86_GUEST_DR2_OFFSET: i32 = offset_of!(GuestRegs, dr2) as i32;
/// Byte offset of guest DR3.
pub const X86_GUEST_DR3_OFFSET: i32 = offset_of!(GuestRegs, dr3) as i32;
/// Byte offset of guest DR6.
pub const X86_GUEST_DR6_OFFSET: i32 = offset_of!(GuestRegs, dr6) as i32;
/// Byte offset of guest DR7.
pub const X86_GUEST_DR7_OFFSET: i32 = offset_of!(GuestRegs, dr7) as i32;
/// Byte offset of guest IA32_EFER. Appended to preserve every established
/// native helper and trampoline offset.
pub const X86_GUEST_EFER_OFFSET: i32 = offset_of!(GuestRegs, efer) as i32;
/// Byte offset of the current code-segment L-bit snapshot.
pub const X86_GUEST_CS_L_OFFSET: i32 = offset_of!(GuestRegs, cs_l) as i32;
/// Byte offset of the current task-register descriptor type.
pub const X86_GUEST_TR_TYPE_OFFSET: i32 = offset_of!(GuestRegs, tr_type) as i32;
/// Byte offset of the helper-backed MOV-to-control-register function pointer.
pub const X86_GUEST_CONTROL_WRITE_FN_OFFSET: i32 = offset_of!(GuestRegs, control_write_fn) as i32;
/// Byte offset of the helper-backed RDMSR/WRMSR function pointer.
pub const X86_GUEST_MSR_FN_OFFSET: i32 = offset_of!(GuestRegs, msr_fn) as i32;
/// Byte offset of IA32_TSC_ADJUST.
pub const X86_GUEST_TSC_ADJUST_OFFSET: i32 = offset_of!(GuestRegs, tsc_adjust) as i32;
/// Byte offsets of system-call and SYSENTER MSR state.
pub const X86_GUEST_STAR_OFFSET: i32 = offset_of!(GuestRegs, star) as i32;
pub const X86_GUEST_LSTAR_OFFSET: i32 = offset_of!(GuestRegs, lstar) as i32;
pub const X86_GUEST_CSTAR_OFFSET: i32 = offset_of!(GuestRegs, cstar) as i32;
pub const X86_GUEST_FMASK_OFFSET: i32 = offset_of!(GuestRegs, fmask) as i32;
pub const X86_GUEST_SYSENTER_CS_OFFSET: i32 = offset_of!(GuestRegs, sysenter_cs) as i32;
pub const X86_GUEST_SYSENTER_ESP_OFFSET: i32 = offset_of!(GuestRegs, sysenter_esp) as i32;
pub const X86_GUEST_SYSENTER_EIP_OFFSET: i32 = offset_of!(GuestRegs, sysenter_eip) as i32;
/// Byte offset of the helper-backed deterministic RDPMC evaluator. Appended so
/// every pre-existing native helper/state field retains its established ABI.
pub const X86_GUEST_PMC_FN_OFFSET: i32 = offset_of!(GuestRegs, pmc_fn) as i32;
/// Byte offset of the helper-backed SGDT/SIDT store function. Appended so all
/// pre-existing native helper/state fields retain their established ABI.
pub const X86_GUEST_DESCRIPTOR_STORE_FN_OFFSET: i32 =
    offset_of!(GuestRegs, descriptor_store_fn) as i32;
/// Byte offset of the helper-backed LGDT/LIDT load function. Appended so all
/// pre-existing native helper/state fields retain their established ABI.
pub const X86_GUEST_DESCRIPTOR_LOAD_FN_OFFSET: i32 =
    offset_of!(GuestRegs, descriptor_load_fn) as i32;
/// Byte offset of the helper-backed system/segment-selector reader. Appended so
/// all pre-existing native helper/state fields retain their established ABI.
pub const X86_GUEST_SYSTEM_SELECTOR_FN_OFFSET: i32 =
    offset_of!(GuestRegs, system_selector_fn) as i32;
/// Byte offset of the helper-backed LLDT/LTR, MOV-Sreg, and POP-FS/GS selector
/// loader. Appended so all pre-existing native helper/state fields retain their
/// established ABI.
pub const X86_GUEST_SYSTEM_SELECTOR_LOAD_FN_OFFSET: i32 =
    offset_of!(GuestRegs, system_selector_load_fn) as i32;
/// Offset of `GuestRegs::far_jump_fn`. Appended to keep all prior
/// helper ABI offsets stable.
pub const X86_GUEST_FAR_JUMP_FN_OFFSET: i32 = offset_of!(GuestRegs, far_jump_fn) as i32;
/// Offset of `GuestRegs::far_call_fn`. Appended to preserve every
/// pre-existing helper ABI offset.
pub const X86_GUEST_FAR_CALL_FN_OFFSET: i32 = offset_of!(GuestRegs, far_call_fn) as i32;
/// Offset of `GuestRegs::far_return_fn`. Appended to preserve every
/// pre-existing helper ABI offset.
pub const X86_GUEST_FAR_RETURN_FN_OFFSET: i32 = offset_of!(GuestRegs, far_return_fn) as i32;
/// Offset of `GuestRegs::interrupt_flags`. The shadow carries guest
/// IF/IOPL/VM/VIF/VIP outside host RFLAGS and is appended to preserve every
/// pre-existing helper ABI offset.
pub const X86_GUEST_INTERRUPT_FLAGS_OFFSET: i32 = offset_of!(GuestRegs, interrupt_flags) as i32;
/// Offset of the helper-backed CLI evaluator function pointer.
pub const X86_GUEST_CLI_FN_OFFSET: i32 = offset_of!(GuestRegs, cli_fn) as i32;
/// Offset of `GuestRegs::interrupt_inhibit`. The value is zero or
/// one and carries the emulator-private STI/MOV-SS maskable-interrupt shadow
/// across a native handoff.
pub const X86_GUEST_INTERRUPT_INHIBIT_OFFSET: i32 = offset_of!(GuestRegs, interrupt_inhibit) as i32;
/// Offset of the helper-backed STI evaluator function pointer.
pub const X86_GUEST_STI_FN_OFFSET: i32 = offset_of!(GuestRegs, sti_fn) as i32;
/// Offset of the append-only INVLPG helper pointer.
pub const X86_GUEST_INVLPG_FN_OFFSET: i32 = offset_of!(GuestRegs, invlpg_fn) as i32;
/// Offset of the append-only SYSENTER/SYSEXIT transition helper pointer.
pub const X86_GUEST_FAST_SYSTEM_TRANSFER_FN_OFFSET: i32 =
    offset_of!(GuestRegs, fast_system_transfer_fn) as i32;
/// Offset of the append-only INVPCID helper pointer.
pub const X86_GUEST_INVPCID_FN_OFFSET: i32 = offset_of!(GuestRegs, invpcid_fn) as i32;
/// Offset of the append-only nonarchitectural vector-memory transfer scratch.
///
/// `misc_enable`, `pat`, `umwait_control`, `xmm_state_active`, and
/// `mxcsr_state_active` occupy the five intervening 8-byte fields.
pub const X86_GUEST_VECTOR_SCRATCH_OFFSET: i32 = offset_of!(GuestRegs, vector_scratch) as i32;
/// Offset of the append-only guest TBM enumeration policy.
pub const X86_GUEST_CPUID_TBM_OFFSET: i32 = offset_of!(GuestRegs, cpuid_tbm) as i32;
/// Offset of the append-only guest XOP enumeration policy.
pub const X86_GUEST_CPUID_XOP_OFFSET: i32 = offset_of!(GuestRegs, cpuid_xop) as i32;
/// Offset of the append-only original-VEX CMPccXADD transaction helper.
pub const X86_GUEST_CMPCCXADD_FN_OFFSET: i32 = offset_of!(GuestRegs, cmpccxadd_fn) as i32;
/// Offset of the append-only helper-backed port-I/O evaluator.
pub const X86_GUEST_IO_FN_OFFSET: i32 = offset_of!(GuestRegs, io_fn) as i32;
/// Offset of the append-only packed port-I/O request/result channel.
pub const X86_GUEST_IO_REQUEST_OFFSET: i32 = offset_of!(GuestRegs, io_request) as i32;
/// Offset of the append-only helper-backed x86 ENTER transaction.
pub const X86_GUEST_ENTER_FN_OFFSET: i32 = offset_of!(GuestRegs, enter_fn) as i32;
/// Offset of the append-only helper-backed PUSHF/POPF transaction.
pub const X86_GUEST_STACK_FLAGS_FN_OFFSET: i32 = offset_of!(GuestRegs, stack_flags_fn) as i32;
/// Offset of the complete post-POPF architectural RFLAGS image.
pub const X86_GUEST_STACK_FLAGS_RFLAGS_OFFSET: i32 =
    offset_of!(GuestRegs, stack_flags_rflags) as i32;
/// Offset of the post-POPF complete-RFLAGS override-valid marker.
pub const X86_GUEST_STACK_FLAGS_RFLAGS_VALID_OFFSET: i32 =
    offset_of!(GuestRegs, stack_flags_rflags_valid) as i32;
/// Offset of the append-only x87 control word state.
pub const X86_GUEST_X87_CONTROL_WORD_OFFSET: i32 = offset_of!(GuestRegs, x87_control_word) as i32;
/// Offset of the append-only x87 status word state.
pub const X86_GUEST_X87_STATUS_WORD_OFFSET: i32 = offset_of!(GuestRegs, x87_status_word) as i32;
/// Offset of the append-only last x87 data-operand pointer.
pub const X86_GUEST_X87_DATA_PTR_OFFSET: i32 = offset_of!(GuestRegs, x87_data_ptr) as i32;
/// Offset of the append-only last x87 instruction pointer.
pub const X86_GUEST_X87_INSTR_PTR_OFFSET: i32 = offset_of!(GuestRegs, x87_instr_ptr) as i32;
/// Offset of the append-only last x87 opcode.
pub const X86_GUEST_X87_LAST_OPCODE_OFFSET: i32 = offset_of!(GuestRegs, x87_last_opcode) as i32;
/// Offset of the append-only x87 call-through synchronization marker.
pub const X86_GUEST_X87_STATE_ACTIVE_OFFSET: i32 = offset_of!(GuestRegs, x87_state_active) as i32;
/// Offset of the append-only direct-engine x87 physical payload image.
pub const X86_GUEST_X87_PAYLOAD_OFFSET: i32 = offset_of!(GuestRegs, x87_payload) as i32;
/// Offset of the append-only x87 payload call-through synchronization marker.
pub const X86_GUEST_X87_PAYLOAD_ACTIVE_OFFSET: i32 =
    offset_of!(GuestRegs, x87_payload_active) as i32;
/// Offset of the append-only native VSIB partial-completion frontier marker.
pub const X86_GUEST_VSIB_FRONTIER_LANE_PLUS_ONE_OFFSET: i32 =
    offset_of!(GuestRegs, x86_vsib_frontier_lane_plus_one) as i32;
/// Offset of the append-only native VSIB dynamic instruction ordinal.
pub const X86_GUEST_VSIB_INSTRUCTION_ORDINAL_OFFSET: i32 =
    offset_of!(GuestRegs, x86_vsib_instruction_ordinal) as i32;
/// Offset of the append-only scalar atomic-transaction callback.
pub const X86_GUEST_ATOMIC_RMW_FN_OFFSET: i32 = offset_of!(GuestRegs, atomic_rmw_fn) as i32;
/// Offset of the append-only sign-and-exponent words of the x87 payload.
pub const X86_GUEST_X87_PAYLOAD_HIGH_OFFSET: i32 = offset_of!(GuestRegs, x87_payload_high) as i32;
/// Offset of the append-only absolute guest retirement count.
pub const X86_GUEST_RETIRED_COUNT_OFFSET: i32 = offset_of!(GuestRegs, retired_count) as i32;
/// Append-only live priority callback, after two u64 retirement fields. Keep
/// this layout expression available to lowerers even without the JIT runtime.
pub const X86_GUEST_CONTROL_READ_FN_OFFSET: i32 = offset_of!(GuestRegs, control_read_fn) as i32;
/// Append-only helper-backed x87 operation callback.
pub const X86_GUEST_X87_OP_FN_OFFSET: i32 = offset_of!(GuestRegs, x87_op_fn) as i32;
/// Append-only `CMPXCHG8B`/`CMPXCHG16B` transaction callback.
pub const X86_GUEST_CMPXCHG8B16B_FN_OFFSET: i32 = offset_of!(GuestRegs, cmpxchg8b16b_fn) as i32;
/// Append-only `FXSAVE`/`FXRSTOR`/`XSAVE*`/`XRSTOR*` callback.
pub const X86_GUEST_XSAVE_FN_OFFSET: i32 = offset_of!(GuestRegs, xsave_fn) as i32;
/// Append-only `CLFLUSH`/`CLFLUSHOPT`/`CLWB` validation callback.
pub const X86_GUEST_CACHE_CONTROL_FN_OFFSET: i32 = offset_of!(GuestRegs, cache_control_fn) as i32;
/// Append-only single-instruction direct-interpreter fallback callback for
/// host-missing ISA extensions and unlowered operations.
pub const X86_GUEST_INSN_FALLBACK_FN_OFFSET: i32 = offset_of!(GuestRegs, insn_fallback_fn) as i32;
/// Append-only fault-precise `X86String` (`MOVS`/`STOS`/`LODS`/`SCAS`/`CMPS`)
/// helper callback.
pub const X86_GUEST_STRING_OP_FN_OFFSET: i32 = offset_of!(GuestRegs, string_op_fn) as i32;
/// Append-only retirement count below which a guarded backward edge continues.
pub const X86_GUEST_LOOP_LIMIT_OFFSET: i32 = offset_of!(GuestRegs, loop_limit) as i32;
/// Append-only highest value of the limit above.
pub const X86_GUEST_LOOP_END_OFFSET: i32 = offset_of!(GuestRegs, loop_end) as i32;
/// Append-only guest CS segment base for segmented non-64-bit lowering.
pub const X86_GUEST_CS_BASE_OFFSET: i32 = offset_of!(GuestRegs, cs_base) as i32;
/// Append-only guest DS segment base for segmented non-64-bit lowering.
pub const X86_GUEST_DS_BASE_OFFSET: i32 = offset_of!(GuestRegs, ds_base) as i32;
/// Append-only guest ES segment base for segmented non-64-bit lowering.
pub const X86_GUEST_ES_BASE_OFFSET: i32 = offset_of!(GuestRegs, es_base) as i32;
/// Append-only guest SS segment base for segmented non-64-bit lowering.
pub const X86_GUEST_SS_BASE_OFFSET: i32 = offset_of!(GuestRegs, ss_base) as i32;
/// Append-only pointer to `Mmu::jit_read_tlb` (`[JitFastTlbEntry; 1024]`), or
/// [`x86_disabled_tlb`].
pub const X86_GUEST_READ_TLB_OFFSET: i32 = offset_of!(GuestRegs, jit_read_tlb) as i32;
/// Append-only pointer to `Mmu::jit_write_tlb` (`[JitFastTlbEntry; 1024]`), or
/// [`x86_disabled_tlb`].
pub const X86_GUEST_WRITE_TLB_OFFSET: i32 = offset_of!(GuestRegs, jit_write_tlb) as i32;
/// Append-only atomic compare-and-swap helper (`X86AtomicCasFn`) for `OpKind::Cas`.
pub const X86_GUEST_CAS_FN_OFFSET: i32 = offset_of!(GuestRegs, cas_fn) as i32;
/// Append-only pointer to `VcpuKick` atomic bits (`*const AtomicU32`) for async safepoints.
pub const X86_GUEST_EXIT_REQUEST_PTR_OFFSET: i32 = offset_of!(GuestRegs, exit_request_ptr) as i32;
/// Append-only pointer to 16 bits that ask native code to stop behind a
/// serializing instruction.
pub const X86_GUEST_SOURCE_CHECKS_OFFSET: i32 = offset_of!(GuestRegs, source_checks) as i32;
/// Append-only count of completed instructions behind the last native STI.
pub const X86_GUEST_INTERRUPT_SHADOW_OFFSET: i32 = offset_of!(GuestRegs, interrupt_shadow) as i32;
/// Append-only RFLAGS bits that native code does not change.
pub const X86_GUEST_FIXED_RFLAGS_OFFSET: i32 = offset_of!(GuestRegs, fixed_rflags) as i32;
/// Append-only addresses of the inline TLBs for each value of RFLAGS.AC.
pub const X86_GUEST_TLBS_BY_AC_OFFSET: i32 = offset_of!(GuestRegs, tlbs_by_ac) as i32;
/// Append-only highest target of a near transfer outside of 64-bit code.
pub const X86_GUEST_NEAR_TARGET_LIMIT_OFFSET: i32 = offset_of!(GuestRegs, near_target_limit) as i32;
/// Append-only CPL of code that can set RFLAGS.IF without a helper.
pub const X86_GUEST_INTERRUPT_ENABLE_CPL_OFFSET: i32 =
    offset_of!(GuestRegs, interrupt_enable_cpl) as i32;
/// Append-only word that is zero if a repeated comparison can read blocks.
pub const X86_GUEST_READS_IN_ORDER_OFFSET: i32 = offset_of!(GuestRegs, reads_in_order) as i32;
/// Append-only spill slots of the vector sequences for a host without AVX2.
pub const X86_GUEST_VECTOR_SPILL_OFFSET: i32 = offset_of!(GuestRegs, vector_spill) as i32;
/// Internal `vec_load_fn` destination namespace for
/// `GuestRegs::vector_scratch`. Architectural ZMM indices remain
/// exactly 0..=31. For `vec_store_fn`, this tag names an unmasked scratch
/// store and the following seven tags select K1..K7 for sparse 2-byte-lane
/// scratch stores. `vec_load_fn` continues to reject every value above 32.
pub const X86_JIT_VECTOR_SCRATCH_INDEX: u32 = 32;
/// First `vec_store_fn` tag in the masked-word scratch namespace. Adding a
/// nonzero architectural mask index selects K1..K7 without extending the
/// append-only helper ABI.
pub const X86_JIT_VECTOR_MASKED_WORD_SCRATCH_BASE: u32 = X86_JIT_VECTOR_SCRATCH_INDEX;
/// Last valid `vec_store_fn` tag in the masked-word scratch namespace.
pub const X86_JIT_VECTOR_MASKED_WORD_SCRATCH_LAST: u32 =
    X86_JIT_VECTOR_MASKED_WORD_SCRATCH_BASE + 7;
/// Base of the `vec_store_fn` tags for sparse scratch stores with lanes of
/// `1 << n` bytes. The tag is this base plus `8 * n + k` for opmask register
/// `k` from 1 to 7.
pub const X86_JIT_VECTOR_MASKED_SCRATCH_BASE: u32 = 64;
/// Base of the `vec_store_fn` tags for scratch stores of the lowest lanes, as
/// many as opmask register `k` selects. The tag has the format of
/// [`X86_JIT_VECTOR_MASKED_SCRATCH_BASE`].
pub const X86_JIT_VECTOR_COMPRESSED_SCRATCH_BASE: u32 = 96;
/// Base of the `vec_store_fn` tags for sparse scratch stores that need write
/// access to the complete operand, also where no lane is selected. The tag has
/// the format of [`X86_JIT_VECTOR_MASKED_SCRATCH_BASE`].
pub const X86_JIT_VECTOR_CHECKED_SCRATCH_BASE: u32 = 128;
/// `vec_load_fn` flag: clear the destination slot above the loaded bytes.
pub const X86_JIT_VECTOR_LOAD_CLEAR: u32 = 1;
/// `vec_load_fn` flag: fail without an access unless all bytes are RAM.
pub const X86_JIT_VECTOR_LOAD_PLAIN_RAM: u32 = 2;
/// Offset of the `*mut GuestRegs` state pointer in the native block frame.
pub const X86_STATE_PTR_AT_RBP: i32 = 24;

/// Internal selector-loader helper namespace reserved for VERR/VERW. The tag
/// combines selector ID 3 with far-pointer width code 3, both invalid for every
/// selector-load operation, while staying below the loader's established
/// unknown-bit boundary at bit 15.
pub const X86_SELECTOR_VERIFY_HELPER_TAG: u32 = 0x600C;
pub const X86_SELECTOR_VERIFY_HELPER_MEMORY: u32 = 1;
pub const X86_SELECTOR_VERIFY_HELPER_APX: u32 = 1 << 1;
pub const X86_SELECTOR_VERIFY_HELPER_WRITE: u32 = 1 << 5;
pub const X86_SELECTOR_VERIFY_HELPER_OPTION_MASK: u32 = X86_SELECTOR_VERIFY_HELPER_MEMORY
    | X86_SELECTOR_VERIFY_HELPER_APX
    | X86_SELECTOR_VERIFY_HELPER_WRITE;

/// Internal selector-loader helper namespace for LAR/LSL. Bit 16 lies beyond
/// every legacy selector-load encoding and the existing bit-15 malformed-shape
/// boundary. Options encode source class, APX, query kind, destination GPR,
/// and destination width; every other bit remains fail-closed.
pub const X86_SELECTOR_QUERY_HELPER_TAG: u32 = 1 << 16;
pub const X86_SELECTOR_QUERY_HELPER_MEMORY: u32 = 1;
pub const X86_SELECTOR_QUERY_HELPER_APX: u32 = 1 << 1;
pub const X86_SELECTOR_QUERY_HELPER_LIMIT: u32 = 1 << 2;
pub const X86_SELECTOR_QUERY_HELPER_DST_SHIFT: u32 = 3;
pub const X86_SELECTOR_QUERY_HELPER_DST_MASK: u32 = 0x1F << X86_SELECTOR_QUERY_HELPER_DST_SHIFT;
pub const X86_SELECTOR_QUERY_HELPER_WIDTH_SHIFT: u32 = 8;
pub const X86_SELECTOR_QUERY_HELPER_WIDTH_MASK: u32 = 0x3 << X86_SELECTOR_QUERY_HELPER_WIDTH_SHIFT;
pub const X86_SELECTOR_QUERY_HELPER_OPTION_MASK: u32 = X86_SELECTOR_QUERY_HELPER_MEMORY
    | X86_SELECTOR_QUERY_HELPER_APX
    | X86_SELECTOR_QUERY_HELPER_LIMIT
    | X86_SELECTOR_QUERY_HELPER_DST_MASK
    | X86_SELECTOR_QUERY_HELPER_WIDTH_MASK;

#[cfg(test)]
mod tests;
