//! Native execution runtime for SMIR-lowered blocks (the JIT back end's
//! "executor"). This is the bridge that takes the x86-64 machine code produced
//! by [`crate::smir::lower::x86_64::X86_64Lowerer`] and actually runs it on the
//! host CPU, marshalling guest register state in and out.
//!
//! Gated behind the `smir-jit` feature. Two host backends are provided:
//!  * x86-64: entry trampoline `rax_smir_enter_native` (hand-written x86-64
//!    assembly) marshalling the x86 [`GuestRegs`] file in/out.
//!  * aarch64: entry trampoline `rax_a64_enter_native` (AArch64 assembly)
//!    marshalling the [`Aarch64GuestRegs`] file in/out.
//!  * RISC-V on x86-64/AArch64: a state-backed native entry point that reads
//!    and writes [`RiscVGuestRegs`] directly.
//! The first two paths rely on the lowerer's 1:1 identity register map (guest
//! GPR `N` ⇒ the same-named host GPR), so their only marshalling is once on
//! entry and once on exit.
//!
//! The x86-64 path is validated bit-exact against KVM by the differential
//! harness in `tests/suites/differential/x86_64/fuzz.rs` (`smir_native_*` tests). The AArch64 path is
//! validated against the AArch64 interpreter.

#![cfg(feature = "smir-jit")]

use super::{
    X86_GUEST_AC_FLAG_OFFSET, X86_GUEST_APX_ENABLED_OFFSET, X86_GUEST_CALL_FN_OFFSET,
    X86_GUEST_CONTROL_WRITE_FN_OFFSET, X86_GUEST_CPL_OFFSET, X86_GUEST_CPUID_FN_OFFSET,
    X86_GUEST_CPUID_SSE4A_OFFSET, X86_GUEST_CPUID_TBM_OFFSET, X86_GUEST_CPUID_VP2INTERSECT_OFFSET,
    X86_GUEST_CPUID_XEON_PHI_AVX512_OFFSET, X86_GUEST_CPUID_XOP_OFFSET, X86_GUEST_CR0_OFFSET,
    X86_GUEST_CR2_OFFSET, X86_GUEST_CR3_OFFSET, X86_GUEST_CR4_OFFSET, X86_GUEST_CR8_OFFSET,
    X86_GUEST_CS_L_OFFSET, X86_GUEST_CTX_OFFSET, X86_GUEST_DR0_OFFSET, X86_GUEST_DR1_OFFSET,
    X86_GUEST_DR2_OFFSET, X86_GUEST_DR3_OFFSET, X86_GUEST_DR6_OFFSET, X86_GUEST_DR7_OFFSET,
    X86_GUEST_EFER_OFFSET, X86_GUEST_EXIT_PC_OFFSET, X86_GUEST_FS_BASE_OFFSET, X86_GUEST_GPR_COUNT,
    X86_GUEST_GS_BASE_OFFSET, X86_GUEST_K_OFFSET, X86_GUEST_KERNEL_GS_BASE_OFFSET,
    X86_GUEST_LOAD_FN_OFFSET, X86_GUEST_MM_OFFSET, X86_GUEST_MMX_ACTIVE_OFFSET,
    X86_GUEST_MSR_FN_OFFSET, X86_GUEST_MXCSR_OFFSET, X86_GUEST_PAIR_LOAD_FN_OFFSET,
    X86_GUEST_PAIR_STORE_FN_OFFSET, X86_GUEST_PKRU_OFFSET, X86_GUEST_RFLAGS_OFFSET,
    X86_GUEST_STORE_FN_OFFSET, X86_GUEST_TR_TYPE_OFFSET, X86_GUEST_TSC_ADJUST_OFFSET,
    X86_GUEST_TSC_AUX_OFFSET, X86_GUEST_TSC_FN_OFFSET, X86_GUEST_VEC_LOAD_FN_OFFSET,
    X86_GUEST_VEC_STORE_FN_OFFSET, X86_GUEST_VECTOR_ACTIVE_OFFSET, X86_GUEST_X87_TAG_WORD_OFFSET,
    X86_GUEST_XCR0_OFFSET, X86_GUEST_XGETBV1_OFFSET, X86_GUEST_ZMM_OFFSET, X86_HOST_MXCSR_OFFSET,
    X86_STATE_PTR_AT_RBP,
};

mod admission;
pub use rax_smir::runtime::cache as code_cache;
#[cfg(test)]
mod jit_gate_tests;
mod trampolines;
pub use super::{
    A64_FAST_TLB_BITS, A64_FAST_TLB_MASK, A64_FAST_TLB_SIZE, A64CasPairArgs, A64FastTlbEntry,
    A64LoadRet, A64SimdOpArgs, Aarch64GuestRegs,
};
pub use admission::*;
pub use code_cache::{L1CodeCache, PageEpoch, SharedCodeCache};
pub use rax_smir::abi::x86_64::{
    GuestRegs, X86_VECTOR_STATE_INACTIVE, X86_VECTOR_STATE_K16, X86_VECTOR_STATE_K64,
    X86_VECTOR_STATE_XMM16, X86_VECTOR_STATE_YMM16, X86AtomicCasFn, X86AtomicCasRet,
    X86AtomicRmwFn, X86AtomicRmwOp, X86AtomicRmwRet,
};
pub use rax_smir::runtime::executable_memory::ExecMemError;
use rax_smir::runtime::executable_memory::ExecutableMemory;
#[cfg(all(target_arch = "x86_64", target_os = "macos"))]
use rax_smir::runtime::executable_memory::running_under_rosetta;
pub use rax_smir_interpreter::runtime::{
    Aarch64PauthRuntime, aarch64_x86_fp_helper, aarch64_x86_simd_helper,
};
pub use trampolines::*;

/// Rosetta does not preserve unmasked MXCSR mask bits across native execution;
/// keep the unmasked-vector fast path on physical x86-64 hosts only.
#[cfg(target_arch = "x86_64")]
pub(crate) fn x86_native_unmasked_mxcsr_supported() -> bool {
    #[cfg(target_os = "macos")]
    {
        !running_under_rosetta()
    }
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

/// AArch32 scalar register file used by the A32-on-AArch64 identity JIT.
///
/// A32 r0-r15 map to host W0-W15 for admitted register-only regions.  CPSR is
/// retained in its complete architectural representation; only NZCV (bits
/// 31:28) is imported into host PSTATE and merged back after execution.  The
/// remaining CPSR fields (Q, GE, endianness, interrupt masks, T, and mode) are
/// stable across a scalar native region except that a validated interworking
/// exit can explicitly replace T from the branch target's low bit.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Aarch32GuestRegs {
    /// A32 r0-r15, with r15 holding the dispatcher PC snapshot.
    pub r: [u32; 16],
    /// Complete AArch32 CPSR.
    pub cpsr: u32,
}

/// Control-flow result from an A32-on-AArch64 native region.
///
/// `exited` distinguishes a valid exit to guest address zero from an ordinary
/// SMIR `Return`; `pc` is the zero-extended 32-bit dispatcher target when an
/// exit occurred.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Aarch32NativeExit {
    pub exited: bool,
    pub pc: u64,
}

/// Runtime-helper configuration for an AArch32 region lowered through the
/// AArch64 identity trampoline.
///
/// The callbacks use the same AAPCS64 contract as [`Aarch64GuestRegs`]. The
/// load helper returns a `#[repr(C)] { value: u64, ok: u64 }`; the store helper
/// returns non-zero on success. A zero `ok` value exits the region at the
/// faulting SMIR operation without committing its destination or writeback.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Aarch32MemHelpers {
    /// Opaque helper context pointer.
    pub ctx: u64,
    /// Address of `extern "C" fn(ctx, addr, size, signed) -> (value, ok)`.
    pub load_fn: u64,
    /// Address of `extern "C" fn(ctx, addr, value, size) -> ok`.
    pub store_fn: u64,
}

pub use super::cross::riscv_x86_64_abi::{
    RISCV_FP_RESULT_INVALID, RiscVAtomicCasStatus, RiscVAtomicOpCode, RiscVFpOpCode,
    RiscVIntCryptoOpCode, RiscVMemoryOrderCode,
};

pub use rax_smir::abi::riscv::registers::{
    RiscVAtomicCasResult, RiscVAtomicResult, RiscVFpResult, RiscVGuestRegs, RiscVLoadResult,
};

/// Byte offset of `GuestRegs.exit_pc` (after `gpr[32]` + `rflags`). An exit stub
/// writes the resume guest PC here via the state pointer.
pub const EXIT_PC_OFFSET: i32 = X86_GUEST_EXIT_PC_OFFSET;

/// Offset of the `*mut GuestRegs` state pointer relative to a lowered block's
/// frame pointer (RBP), under the `rax_smir_enter_native` trampoline's stack
/// layout: the trampoline does `sub rsp,24; [rsp+8]=state` before `call`, and
/// the block's prologue `push rbp; mov rbp,rsp` lands RBP 24 bytes below that
/// slot — so `[rbp+24]` holds the state pointer throughout the block. An exit
/// stub loads it from here to record `exit_pc` (no reserved guest register).
pub const STATE_PTR_AT_RBP: i32 = X86_STATE_PTR_AT_RBP;

/// Byte offset of `GuestRegs.ctx` (the memory-helper context pointer).
pub const CTX_OFFSET: i32 = X86_GUEST_CTX_OFFSET;
/// Byte offset of `GuestRegs.load_fn` (the memory-load helper address).
pub const LOAD_FN_OFFSET: i32 = X86_GUEST_LOAD_FN_OFFSET;
/// Byte offset of `GuestRegs.store_fn` (the memory-store helper address).
pub const STORE_FN_OFFSET: i32 = X86_GUEST_STORE_FN_OFFSET;
/// Byte offset of `GuestRegs.fs_base` (the FS segment base for `fs:` operands).
pub const FS_BASE_OFFSET: i32 = X86_GUEST_FS_BASE_OFFSET;
/// Byte offset of `GuestRegs.gs_base` (the GS segment base for `gs:` operands).
pub const GS_BASE_OFFSET: i32 = X86_GUEST_GS_BASE_OFFSET;
/// Byte offset of `GuestRegs.call_fn` (the lift-through-calls helper address).
pub const CALL_FN_OFFSET: i32 = X86_GUEST_CALL_FN_OFFSET;

/// Executable mapping with guest-specific entry points.
pub struct ExecMem(ExecutableMemory);

impl ExecMem {
    /// Copy the finalized machine code into an executable mapping.
    pub fn new(code: &[u8]) -> Result<Self, ExecMemError> {
        ExecutableMemory::new(code).map(Self)
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) fn mapping_bounds(&self) -> (*const u8, usize) {
        self.0.mapping_bounds()
    }

    /// Enter a native block with a raw pointer so callbacks can observe live state.
    ///
    /// # Safety
    /// The entry must use the x86-64 trampoline ABI. The caller must provide
    /// exclusive access to a valid register file, keep its callbacks live and
    /// check that the host supports the block and its vector mode.
    #[cfg(target_arch = "x86_64")]
    pub unsafe fn run_ptr(&self, entry_offset: usize, regs: *mut GuestRegs) {
        // SAFETY: The caller guarantees the native entry contract above.
        unsafe { self.0.run_x86_64(entry_offset, regs) }
    }

    #[cfg(target_arch = "x86_64")]
    pub fn run(&self, entry_offset: usize, regs: &mut GuestRegs) {
        // SAFETY: `regs` is exclusively borrowed for the duration of this call.
        unsafe { self.run_ptr(entry_offset, regs as *mut GuestRegs) }
    }

    /// Execute a state-backed AArch64-on-x86 lowered block.
    ///
    /// # Safety
    /// The mapped code must use the System V register-file ABI on x86-64
    /// and preserve the host ABI. The AArch64 state-backed lowerer emits leaf
    /// functions using only caller-saved registers plus an RBP frame.
    pub fn run_aarch64(&self, entry_offset: usize, regs: &mut Aarch64GuestRegs) {
        // Forward the existing entry offset and register file under the caller's ABI contract.
        unsafe { self.0.run_aarch64(entry_offset, regs) };
    }

    /// Run a bounded slice emitted by the AArch32-to-x86-64 lowerer.
    ///
    /// # Safety
    /// The entry must use the private slice ABI and its callbacks must remain
    /// valid for this synchronous invocation.
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
    pub(crate) unsafe fn run_aarch32_slice(
        &self,
        offset: usize,
        state: &mut super::cross::aarch32_guest_to_x86_64_host::slice::Aarch32NativeSlice,
    ) {
        type Entry = unsafe extern "sysv64" fn(
            *mut super::cross::aarch32_guest_to_x86_64_host::slice::Aarch32NativeSlice,
        );
        // SAFETY: The caller guarantees that the code and state use this ABI.
        let entry: Entry = unsafe { core::mem::transmute(self.0.as_ptr().add(offset)) };
        unsafe { entry(state) };
    }

    /// Execute a RISC-V block emitted for the native host ABI.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    pub fn run_riscv(&self, entry_offset: usize, regs: &mut RiscVGuestRegs) {
        // The caller supplies the entry offset and state for this lowered block.
        unsafe { self.0.run_riscv(entry_offset, regs) };
    }

    /// Execute an identity-register-mapped AArch64 block on an AArch64 host.
    ///
    /// The block was lowered by `Aarch64Lowerer` under the 1:1 identity map
    /// (guest `Xn` ⇒ host `Xn`). `rax_a64_enter_native` marshals guest GPRs +
    /// NZCV from `regs` into the identical host registers, runs the block on the
    /// host stack, then writes the results back. Guest X18/X28/X30/SP are not
    /// mapped (reserved: platform / state-pointer / link / host-stack), so the
    /// block must not use them — enforced by the clobber gate.
    ///
    /// # Safety
    /// `entry_offset` must point at a block produced by a trusted AArch64
    /// identity lowerer that obeys the reserved-register contract above.
    #[cfg(target_arch = "aarch64")]
    pub fn run_aarch64_identity(&self, entry_offset: usize, regs: &mut Aarch64GuestRegs) {
        // Forward the existing entry offset and register file under the caller's ABI contract.
        unsafe { self.0.run_aarch64_identity(entry_offset, regs) };
    }

    /// Execute an admitted register-only AArch32 region on an AArch64 host.
    ///
    /// The native block uses the same identity mapping as the AArch64 scalar
    /// trampoline, but every architectural value is narrowed to 32 bits at the
    /// ABI boundary.  [`is_aarch32_aarch64_native_clobber_safe_excluding`]
    /// guarantees that the block cannot observe AArch64-only registers, host
    /// SP, or the guest PC pipeline value.
    #[cfg(target_arch = "aarch64")]
    pub fn run_aarch32_identity(&self, entry_offset: usize, regs: &mut Aarch32GuestRegs) {
        let _ = self.run_aarch32_identity_until_exit(entry_offset, regs);
    }

    /// Execute an admitted register-only AArch32 control-flow region.
    ///
    /// This is the control-flow-aware form of [`Self::run_aarch32_identity`].
    /// It returns the guest PC recorded by a native exit. This compatibility
    /// form cannot distinguish an exit to guest address zero from an ordinary
    /// empty `Return`; use [`Self::run_aarch32_identity_exit`] when that
    /// distinction matters. The function must be lowered with matching exit
    /// metadata and modes.
    #[cfg(target_arch = "aarch64")]
    pub fn run_aarch32_identity_until_exit(
        &self,
        entry_offset: usize,
        regs: &mut Aarch32GuestRegs,
    ) -> u64 {
        self.run_aarch32_identity_exit(entry_offset, regs).pc
    }

    /// Execute an admitted AArch32 control-flow region and return an
    /// unambiguous exit record. Unlike [`Self::run_aarch32_identity_until_exit`],
    /// this distinguishes an exit to address zero from an ordinary return.
    #[cfg(target_arch = "aarch64")]
    pub fn run_aarch32_identity_exit(
        &self,
        entry_offset: usize,
        regs: &mut Aarch32GuestRegs,
    ) -> Aarch32NativeExit {
        self.run_aarch32_identity_configured(entry_offset, regs, None)
    }

    /// Execute an admitted AArch32 region with MMU memory-helper call-outs.
    ///
    /// Returns the guest PC recorded by a helper fault or native frontier exit;
    /// zero means that a self-contained region returned without recording an
    /// exit. The caller must lower the region with memory helpers enabled and
    /// 32-bit helper-address arithmetic.
    #[cfg(target_arch = "aarch64")]
    pub fn run_aarch32_identity_with_mem(
        &self,
        entry_offset: usize,
        regs: &mut Aarch32GuestRegs,
        helpers: Aarch32MemHelpers,
    ) -> u64 {
        self.run_aarch32_identity_configured(entry_offset, regs, Some(helpers))
            .pc
    }

    #[cfg(target_arch = "aarch64")]
    fn run_aarch32_identity_configured(
        &self,
        entry_offset: usize,
        regs: &mut Aarch32GuestRegs,
        helpers: Option<Aarch32MemHelpers>,
    ) -> Aarch32NativeExit {
        const NZCV: u32 = 0xf000_0000;
        const CPSR_T: u32 = 1 << 5;

        let mut state = Aarch64GuestRegs::default();
        for (dst, src) in state.x[..16].iter_mut().zip(regs.r) {
            *dst = u64::from(src);
        }
        state.nzcv = u64::from(regs.cpsr & NZCV);
        if let Some(helpers) = helpers {
            state.ctx = helpers.ctx;
            state.load_fn = helpers.load_fn;
            state.store_fn = helpers.store_fn;
        }
        self.run_aarch64_identity(entry_offset, &mut state);
        for (dst, src) in regs.r.iter_mut().zip(state.x[..16].iter()) {
            *dst = *src as u32;
        }
        regs.cpsr = (regs.cpsr & !NZCV) | (state.nzcv as u32 & NZCV);
        if state.exit_flags & Aarch64GuestRegs::EXIT_AARCH32_T_VALID != 0 {
            regs.cpsr &= !CPSR_T;
            if state.exit_flags & Aarch64GuestRegs::EXIT_AARCH32_T != 0 {
                regs.cpsr |= CPSR_T;
            }
        }
        Aarch32NativeExit {
            exited: state.exit_flags & Aarch64GuestRegs::EXIT_VALID != 0,
            pc: state.pc,
        }
    }

    /// Execute an admitted register-only AArch32 / Thumb region on an x86-64 host.
    ///
    /// Reuses [`Aarch64GuestRegs`] and [`Self::run_aarch64`] through the
    /// state-backed `extern "sysv64" fn(*mut Aarch64GuestRegs)` ABI, narrowing
    /// architectural `r0..r14` to 32 bits and merging `CPSR.NZCV` (and
    /// interworking `CPSR.T` when signaled).
    #[cfg(target_arch = "x86_64")]
    pub fn run_aarch32(&self, entry_offset: usize, regs: &mut Aarch32GuestRegs) {
        let _ = self.run_aarch32_exit(entry_offset, regs);
    }

    /// Control-flow-aware form of [`Self::run_aarch32`]; returns the guest PC
    /// recorded by a native exit (or zero if the region returned ordinarily).
    #[cfg(target_arch = "x86_64")]
    pub fn run_aarch32_until_exit(&self, entry_offset: usize, regs: &mut Aarch32GuestRegs) -> u64 {
        self.run_aarch32_exit(entry_offset, regs).pc
    }

    /// Execute an admitted AArch32 / Thumb control-flow region on an x86-64
    /// host and return an unambiguous [`Aarch32NativeExit`].
    #[cfg(target_arch = "x86_64")]
    pub fn run_aarch32_exit(
        &self,
        entry_offset: usize,
        regs: &mut Aarch32GuestRegs,
    ) -> Aarch32NativeExit {
        self.run_aarch32_configured(entry_offset, regs, None)
    }

    /// Execute an admitted AArch32 / Thumb region with MMU memory-helper
    /// call-outs on an x86-64 host, returning the recorded exit PC.
    #[cfg(target_arch = "x86_64")]
    pub fn run_aarch32_with_mem(
        &self,
        entry_offset: usize,
        regs: &mut Aarch32GuestRegs,
        helpers: Aarch32MemHelpers,
    ) -> u64 {
        self.run_aarch32_with_mem_exit(entry_offset, regs, helpers)
            .pc
    }

    /// Execute an admitted AArch32 / Thumb region with MMU memory-helper
    /// call-outs on an x86-64 host and return an unambiguous [`Aarch32NativeExit`].
    #[cfg(target_arch = "x86_64")]
    pub fn run_aarch32_with_mem_exit(
        &self,
        entry_offset: usize,
        regs: &mut Aarch32GuestRegs,
        helpers: Aarch32MemHelpers,
    ) -> Aarch32NativeExit {
        self.run_aarch32_configured(entry_offset, regs, Some(helpers))
    }

    #[cfg(target_arch = "x86_64")]
    fn run_aarch32_configured(
        &self,
        entry_offset: usize,
        regs: &mut Aarch32GuestRegs,
        helpers: Option<Aarch32MemHelpers>,
    ) -> Aarch32NativeExit {
        const NZCV: u32 = 0xf000_0000;
        const CPSR_T: u32 = 1 << 5;

        let mut state = Aarch64GuestRegs::default();
        for (dst, src) in state.x[..16].iter_mut().zip(regs.r) {
            *dst = u64::from(src);
        }
        state.nzcv = u64::from(regs.cpsr & NZCV);
        if let Some(helpers) = helpers {
            state.ctx = helpers.ctx;
            state.load_fn = helpers.load_fn;
            state.store_fn = helpers.store_fn;
        }
        self.run_aarch64(entry_offset, &mut state);
        for (dst, src) in regs.r.iter_mut().zip(state.x[..16].iter()) {
            *dst = *src as u32;
        }
        regs.cpsr = (regs.cpsr & !NZCV) | (state.nzcv as u32 & NZCV);
        if state.exit_flags & Aarch64GuestRegs::EXIT_AARCH32_T_VALID != 0 {
            regs.cpsr &= !CPSR_T;
            if state.exit_flags & Aarch64GuestRegs::EXIT_AARCH32_T != 0 {
                regs.cpsr |= CPSR_T;
            }
        }
        Aarch32NativeExit {
            exited: state.exit_flags & Aarch64GuestRegs::EXIT_VALID != 0,
            pc: state.pc,
        }
    }

    /// As [`Self::run_aarch64_identity`] but for a region that uses scalar FP /
    /// SIMD: additionally marshals V0-V31 + FPCR/FPSR through the FP trampoline.
    /// Used only for regions whose ops touch V registers (the integer path keeps
    /// the cheaper GPR-only trampoline).
    ///
    /// # Safety
    /// As [`Self::run_aarch64_identity`].
    #[cfg(target_arch = "aarch64")]
    pub fn run_aarch64_identity_fp(&self, entry_offset: usize, regs: &mut Aarch64GuestRegs) {
        // Forward the existing entry offset and register file under the caller's ABI contract.
        unsafe { self.0.run_aarch64_identity_fp(entry_offset, regs) };
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    // Hand-assembled `mov eax, 0x2a ; ret` — proves ExecMem (W^X map) and the
    // enter_native trampoline marshal a result back out, independent of the
    // lowerer. The lowerer-driven end-to-end paths live in
    // tests/suites/differential/x86_64/fuzz.rs.
    #[test]
    fn exec_mem_runs_raw_block() {
        let code = [0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3];
        let mem = ExecMem::new(&code).expect("ExecMem map");
        let mut regs = GuestRegs::default();
        regs.rflags = 0x2;
        mem.run(0, &mut regs);
        assert_eq!(regs.gpr[0], 0x2a, "RAX should be 0x2a");
    }

    // RAX = RBX + RCX, exercising guest-GPR marshal IN as well as OUT.
    //   lea eax,[rbx+rcx] won't preserve 64-bit; use: mov rax,rbx; add rax,rcx; ret
    #[test]
    fn exec_mem_marshals_inputs() {
        // 48 89 D8        mov rax, rbx
        // 48 01 C8        add rax, rcx
        // C3              ret
        let code = [0x48, 0x89, 0xD8, 0x48, 0x01, 0xC8, 0xC3];
        let mem = ExecMem::new(&code).expect("ExecMem map");
        let mut regs = GuestRegs::default();
        regs.gpr[3] = 40; // RBX
        regs.gpr[1] = 2; // RCX
        regs.rflags = 0x2;
        mem.run(0, &mut regs);
        assert_eq!(regs.gpr[0], 42, "RAX should be RBX+RCX");
    }

    #[test]
    fn x86_entry_trampoline_merges_only_status_flags_into_guest_rflags() {
        // mov eax,0x7fffffff; add eax,1; ret. The ADD deterministically leaves
        // PF=AF=SF=OF=1 and CF=ZF=0. Host IF is always set in userspace and
        // cannot be cleared by POPFQ at CPL3, so exporting raw host RFLAGS
        // would incorrectly inject IF into the guest image.
        let code = [
            0xB8, 0xFF, 0xFF, 0xFF, 0x7F, // mov eax,0x7fffffff
            0x83, 0xC0, 0x01, // add eax,1
            0xC3, // ret
        ];
        let mem = ExecMem::new(&code).expect("ExecMem map");
        const STATUS: u64 = (1 << 0) | (1 << 2) | (1 << 4) | (1 << 6) | (1 << 7) | (1 << 11);
        const RESULT_STATUS: u64 = (1 << 2) | (1 << 4) | (1 << 7) | (1 << 11);
        const AC: u64 = 1 << 18;
        let initial = 0x2 | (1 << 0) | (1 << 6) | AC | (1 << 21);
        let mut regs = GuestRegs {
            rflags: initial,
            ..GuestRegs::default()
        };

        mem.run(0, &mut regs);

        assert_eq!(regs.rflags, (initial & !(STATUS | AC)) | RESULT_STATUS);
    }

    #[test]
    fn x86_entry_trampoline_never_imports_guest_tf_nt_or_ac() {
        // Capture the actual host RFLAGS visible at native-block entry into the
        // otherwise-unused tsc_fn slot. The block uses the standard lowerer
        // prologue so [rbp+24] resolves the trampoline's GuestRegs pointer.
        let mut code = vec![
            0x55, // push rbp
            0x48,
            0x89,
            0xE5, // mov rbp,rsp
            0x50, // push rax
            0x9C, // pushfq
            0x59, // pop rcx
            0x48,
            0x8B,
            0x45,
            X86_STATE_PTR_AT_RBP as u8, // mov rax,[rbp+24]
            0x48,
            0x89,
            0x88, // mov [rax+disp32],rcx
        ];
        code.extend_from_slice(&(X86_GUEST_TSC_FN_OFFSET as u32).to_le_bytes());
        code.extend_from_slice(&[
            0x58, // pop rax
            0x48, 0x89, 0xEC, // mov rsp,rbp
            0x5D, // pop rbp
            0xC3, // ret
        ]);

        let mem = ExecMem::new(&code).expect("ExecMem map");
        let mut regs = GuestRegs::default();
        const TF: u64 = 1 << 8;
        const DF: u64 = 1 << 10;
        const NT: u64 = 1 << 14;
        const AC: u64 = 1 << 18;
        regs.rflags = 0x2 | TF | DF | NT | AC;
        regs.ac_flag = 1;
        mem.run(0, &mut regs);

        assert_eq!(regs.tsc_fn & (TF | NT | AC), 0);
        assert_ne!(
            regs.tsc_fn & DF,
            0,
            "guest DF remains a native semantic input"
        );
        assert_eq!(regs.ac_flag, 1, "guest AC shadow must survive host masking");
    }

    // General-exit stub: a block (with the lowerer's `push rbp; mov rbp,rsp`
    // prologue) records its resume PC into exit_pc by loading the state pointer
    // from the trampoline frame into a push/pop-saved
    // scratch — no reserved guest register, runs under the existing trampoline.
    #[test]
    fn exec_mem_exit_pc_via_stub() {
        let mut code = vec![
            0x55, // push rbp
            0x48,
            0x89,
            0xE5, // mov rbp, rsp
            0x50, // push rax (scratch)
            0x48,
            0x8B,
            0x45,
            X86_STATE_PTR_AT_RBP as u8, // mov rax, [rbp+state_ptr]
            0xC7,
            0x80,
        ];
        code.extend_from_slice(&(X86_GUEST_EXIT_PC_OFFSET as u32).to_le_bytes());
        code.extend_from_slice(&0x1234_abcdu32.to_le_bytes());
        code.extend_from_slice(&[0xC7, 0x80]);
        code.extend_from_slice(&((X86_GUEST_EXIT_PC_OFFSET + 4) as u32).to_le_bytes());
        code.extend_from_slice(&0u32.to_le_bytes());
        code.extend_from_slice(&[
            0x58, // pop rax
            0x48, 0x89, 0xEC, // mov rsp, rbp
            0x5D, // pop rbp
            0xC3, // ret
        ]);
        let mem = ExecMem::new(&code).expect("ExecMem map");
        let mut regs = GuestRegs::default();
        regs.gpr[0] = 0xCAFE; // guest RAX must pass through (scratch restored)
        regs.rflags = 0x2;
        mem.run(0, &mut regs);
        assert_eq!(
            regs.exit_pc, 0x1234_abcd,
            "exit_pc recorded via frame state ptr"
        );
        assert_eq!(regs.gpr[0], 0xCAFE, "guest RAX restored after scratch use");
    }

    use crate::smir::ir::flags::FlagUpdate;
    use crate::smir::ir::ops::OpKind;
    use crate::smir::ir::types::{
        ArchReg, Condition, FunctionId, OpWidth, SrcOperand, VReg, X86Reg,
    };
    use crate::smir::ir::{FunctionBuilder, Terminator, TrapKind};

    fn rax() -> VReg {
        VReg::Arch(ArchReg::X86(X86Reg::Rax))
    }
    fn rcx() -> VReg {
        VReg::Arch(ArchReg::X86(X86Reg::Rcx))
    }

    #[test]
    fn clobber_gate_passes_pure_arch_block() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
        b.push_op(
            0x1000,
            OpKind::Add {
                dst: rax(),
                src1: rax(),
                src2: SrcOperand::Reg(rcx()),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });
        assert!(is_native_clobber_safe(&b.finish()));
    }

    #[test]
    fn clobber_gate_rejects_virtual_temp() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
        let tmp = b.alloc_vreg(); // VReg::Virtual
        b.push_op(
            0x1000,
            OpKind::Add {
                dst: tmp, // writes a virtual temporary -> would clobber a guest GPR
                src1: rax(),
                src2: SrcOperand::Reg(rcx()),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });
        assert!(!is_native_clobber_safe(&b.finish()));
    }

    #[test]
    fn clobber_gate_excludes_exit_blocks() {
        // entry: add rax,rcx (arch) → Branch to exit_blk
        // exit_blk: writes a VIRTUAL temp, then Trap (a frontier the JIT skips).
        let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
        let exit_blk = b.create_block(0x2000);
        b.push_op(
            0x1000,
            OpKind::Add {
                dst: rax(),
                src1: rax(),
                src2: SrcOperand::Reg(rcx()),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        b.set_terminator(Terminator::Branch { target: exit_blk });
        b.switch_to_block(exit_blk);
        let tmp = b.alloc_vreg();
        b.push_op(
            0x2000,
            OpKind::Add {
                dst: tmp, // virtual temp — only safe because this block is skipped
                src1: rax(),
                src2: SrcOperand::Reg(rcx()),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        b.set_terminator(Terminator::Trap {
            kind: TrapKind::Halt,
        });
        let func = b.finish();

        assert!(
            !is_native_clobber_safe(&func),
            "exit block's virtual write trips the strict gate"
        );
        let mut exits = std::collections::HashMap::new();
        exits.insert(exit_blk, 0x2000u64);
        assert!(
            is_native_clobber_safe_excluding(&func, &exits, false),
            "excluding the (skipped) exit block, the executed region is safe"
        );
    }

    #[test]
    fn clobber_gate_exempts_folded_testcondition() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
        let t_blk = b.create_block(0x2000);
        let f_blk = b.create_block(0x3000);
        let cond = b.alloc_vreg();
        b.push_op(
            0x1000,
            OpKind::Sub {
                dst: rcx(),
                src1: rcx(),
                src2: SrcOperand::imm(1),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        // Trailing TestCondition feeding the CondBranch: lowerer folds it, never
        // materializing `cond`, so the gate must treat the block as safe.
        b.push_op(
            0x1003,
            OpKind::TestCondition {
                dst: cond,
                cond: Condition::Ne,
            },
        );
        b.set_terminator(Terminator::CondBranch {
            cond,
            true_target: t_blk,
            false_target: f_blk,
        });
        b.switch_to_block(t_blk);
        b.set_terminator(Terminator::Return { values: vec![] });
        b.switch_to_block(f_blk);
        b.set_terminator(Terminator::Return { values: vec![] });
        assert!(is_native_clobber_safe(&b.finish()));
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests_aarch64 {
    use super::*;

    // movz x0, #42 ; ret  → proves the MAP_JIT W^X mapping executes and the
    // identity trampoline marshals a result register back out, independent of
    // the lowerer. This is the AArch64 analogue of `exec_mem_runs_raw_block`.
    #[test]
    fn exec_mem_runs_raw_block_aarch64() {
        // d2800540 movz x0, #42 ; d65f03c0 ret
        let code: [u8; 8] = [0x40, 0x05, 0x80, 0xd2, 0xc0, 0x03, 0x5f, 0xd6];
        let mem = ExecMem::new(&code).expect("ExecMem map");
        let mut regs = Aarch64GuestRegs::default();
        mem.run_aarch64_identity(0, &mut regs);
        assert_eq!(regs.x[0], 42, "X0 should be 42");
    }

    #[test]
    fn aarch32_exit_result_distinguishes_ordinary_return() {
        let code = 0xd65f_03c0u32.to_le_bytes(); // ret
        let mem = ExecMem::new(&code).expect("ExecMem map");
        let mut regs = Aarch32GuestRegs::default();
        let result = mem.run_aarch32_identity_exit(0, &mut regs);
        assert_eq!(
            result,
            Aarch32NativeExit {
                exited: false,
                pc: 0
            }
        );
    }

    // add x0, x1, x2 ; ret  → guest GPR marshal IN as well as OUT.
    #[test]
    fn exec_mem_marshals_inputs_aarch64() {
        // 8b020020 add x0, x1, x2 ; d65f03c0 ret
        let code: [u8; 8] = [0x20, 0x00, 0x02, 0x8b, 0xc0, 0x03, 0x5f, 0xd6];
        let mem = ExecMem::new(&code).expect("ExecMem map");
        let mut regs = Aarch64GuestRegs::default();
        regs.x[1] = 40;
        regs.x[2] = 2;
        mem.run_aarch64_identity(0, &mut regs);
        assert_eq!(regs.x[0], 42, "X0 should be X1+X2");
    }

    // Exercise the high callee-saved guest registers (x19..x29) round-trip,
    // since the trampoline loads/stores those via single ldr/str (not the ldp
    // pairs used for x0..x17).
    #[test]
    fn exec_mem_high_regs_roundtrip_aarch64() {
        // 8b150293 add x19, x20, x21 ; aa1303e0 mov x0, x19 ; d65f03c0 ret
        let code: [u8; 12] = [
            0x93, 0x02, 0x15, 0x8b, 0xe0, 0x03, 0x13, 0xaa, 0xc0, 0x03, 0x5f, 0xd6,
        ];
        let mem = ExecMem::new(&code).expect("ExecMem map");
        let mut regs = Aarch64GuestRegs::default();
        regs.x[20] = 100;
        regs.x[21] = 23;
        mem.run_aarch64_identity(0, &mut regs);
        assert_eq!(regs.x[19], 123, "X19 = X20 + X21");
        assert_eq!(regs.x[0], 123, "X0 = X19");
    }

    // subs x0, x1, x1 ; ret  → NZCV marshals out (5-5=0 sets Z and C).
    #[test]
    fn exec_mem_nzcv_roundtrip_aarch64() {
        // eb010020 subs x0, x1, x1 ; d65f03c0 ret
        let code: [u8; 8] = [0x20, 0x00, 0x01, 0xeb, 0xc0, 0x03, 0x5f, 0xd6];
        let mem = ExecMem::new(&code).expect("ExecMem map");
        let mut regs = Aarch64GuestRegs::default();
        regs.x[1] = 5;
        mem.run_aarch64_identity(0, &mut regs);
        assert_eq!(regs.x[0], 0, "5 - 5 = 0");
        assert_ne!(regs.nzcv & (1 << 30), 0, "Z (bit 30) set on zero result");
        assert_ne!(regs.nzcv & (1 << 29), 0, "C (bit 29) set: no borrow");
        assert_eq!(regs.nzcv & (1 << 31), 0, "N (bit 31) clear");
    }

    // FP trampoline: V-register + FPCR/FPSR marshaling. fadd d0,d1,d2 reads the
    // low 64 bits (f64) of V1,V2 and writes V0; this proves run_aarch64_identity_fp
    // marshals the SIMD/FP register file in and out.
    #[test]
    fn exec_mem_fp_marshals_v_regs_aarch64() {
        // 1e622820 fadd d0, d1, d2 ; d65f03c0 ret
        let code: [u8; 8] = [0x20, 0x28, 0x62, 0x1e, 0xc0, 0x03, 0x5f, 0xd6];
        let mem = ExecMem::new(&code).expect("ExecMem map");
        let mut regs = Aarch64GuestRegs::default();
        regs.v[2] = (2.0_f64).to_bits(); // V1 low (d1)
        regs.v[4] = (3.0_f64).to_bits(); // V2 low (d2)
        mem.run_aarch64_identity_fp(0, &mut regs);
        assert_eq!(f64::from_bits(regs.v[0]), 5.0, "V0 = V1 + V2 (f64)");
    }

    fn read_host_fpcr() -> u64 {
        let value: u64;
        unsafe {
            core::arch::asm!(
                "mrs {value}, fpcr",
                value = out(reg) value,
                options(nomem, nostack, preserves_flags)
            );
        }
        value
    }

    #[test]
    fn exec_mem_fp_trampoline_roundtrips_fpcr_aarch64() {
        // d51b4400 msr fpcr, x0 ; d65f03c0 ret
        let code: [u8; 8] = [0x00, 0x44, 0x1b, 0xd5, 0xc0, 0x03, 0x5f, 0xd6];
        let mem = ExecMem::new(&code).expect("ExecMem map");
        let mut regs = Aarch64GuestRegs::default();
        regs.x[0] = 0x00c0_0000;
        let host_fpcr = read_host_fpcr();

        mem.run_aarch64_identity_fp(0, &mut regs);

        assert_eq!(regs.fpcr & 0xffff_ffff, 0x00c0_0000);
        assert_eq!(read_host_fpcr(), host_fpcr, "host FPCR must be restored");
    }

    // The FP trampoline must still marshal GPRs/NZCV exactly like the scalar one.
    #[test]
    fn exec_mem_fp_trampoline_preserves_gprs_aarch64() {
        // 8b020020 add x0, x1, x2 ; d65f03c0 ret
        let code: [u8; 8] = [0x20, 0x00, 0x02, 0x8b, 0xc0, 0x03, 0x5f, 0xd6];
        let mem = ExecMem::new(&code).expect("ExecMem map");
        let mut regs = Aarch64GuestRegs::default();
        regs.x[1] = 40;
        regs.x[2] = 2;
        regs.x[25] = 0x1234_5678; // callee-saved guest reg must round-trip
        mem.run_aarch64_identity_fp(0, &mut regs);
        assert_eq!(regs.x[0], 42);
        assert_eq!(regs.x[25], 0x1234_5678);
    }

    // NZCV marshals IN: cset x0 reads the Z flag we seed in the struct.
    // cseteq x0  ==  csinc x0, xzr, xzr, ne  →  x0 = (Z==1) ? 1 : 0.
    #[test]
    fn exec_mem_nzcv_marshals_in_aarch64() {
        // 9a9f17e0 cset x0, eq ; d65f03c0 ret
        let code: [u8; 8] = [0xe0, 0x17, 0x9f, 0x9a, 0xc0, 0x03, 0x5f, 0xd6];
        let mem = ExecMem::new(&code).expect("ExecMem map");
        let mut regs = Aarch64GuestRegs::default();
        regs.nzcv = 1 << 30; // Z set
        mem.run_aarch64_identity(0, &mut regs);
        assert_eq!(regs.x[0], 1, "cset eq reads the seeded Z flag");
    }
}
