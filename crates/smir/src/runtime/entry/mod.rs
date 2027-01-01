//! Typed entry points for finalized native blocks.

use super::executable_memory::{ExecMemError, ExecutableMemory};
#[cfg(all(feature = "guest-arm", target_os = "linux", target_arch = "x86_64"))]
use crate::abi::aarch32::Aarch32NativeSlice;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use crate::abi::aarch32::{Aarch32GuestRegs, Aarch32MemHelpers, Aarch32NativeExit};
use crate::abi::aarch64::Aarch64GuestRegs;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use crate::abi::riscv::registers::RiscVGuestRegs;
#[cfg(target_arch = "x86_64")]
use crate::abi::x86_64::{GuestRegs, X86ChainEntry, X86LinkedEntry};

/// Executable mapping with guest-specific entry points.
pub struct ExecMem(ExecutableMemory);

// Preserve the original public Drop bound for downstream generic code.
impl Drop for ExecMem {
    fn drop(&mut self) {
        // Rust drops the inner mapping immediately after this hook. It owns
        // the slab slot or dedicated allocation and releases it exactly once.
    }
}

impl ExecMem {
    /// Copy the finalized machine code into an executable mapping.
    pub fn new(code: &[u8]) -> Result<Self, ExecMemError> {
        ExecutableMemory::new(code).map(Self)
    }

    /// Return the executable address range for host PC lookup and cache accounting.
    pub fn mapping_bounds(&self) -> (*const u8, usize) {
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

    /// Enter the code that `GuestRegs::chain_table` has for `exit_pc`. Changes
    /// nothing without an entry, or if `chain_limit` or `chain_stop` permits no
    /// native code.
    ///
    /// # Safety
    /// The contract of [`Self::run_ptr`] applies to all code in the table. The
    /// table and that code must stay valid until the call returns.
    #[cfg(target_arch = "x86_64")]
    pub unsafe fn run_chain(regs: *mut GuestRegs) {
        // SAFETY: The caller guarantees the native entry contract above.
        unsafe { super::x86_64::enter_x86_chain(regs) }
    }

    /// Entry of `GuestRegs::chain_table` for native code that continues here
    /// when it ends at `guest_pc`. `linked` has the entries for native code that
    /// keeps its frame, if this code has any (see `abi::x86_64::chain_link`).
    /// `vector_state` is the value of `GuestRegs::vector_active` that this code
    /// requires. Returns `None` if only the trampoline can load the registers.
    ///
    /// The host needs LAHF and SAHF while `GuestRegs::chain_limit` is not zero.
    #[cfg(target_arch = "x86_64")]
    pub fn chain_entry(
        &self,
        guest_pc: u64,
        entry_offset: usize,
        linked: Option<X86LinkedEntry>,
        vector_state: u64,
    ) -> Option<X86ChainEntry> {
        self.0
            .x86_chain_entry(guest_pc, entry_offset, linked, vector_state)
    }

    /// Execute a state-backed AArch64-on-x86 lowered block.
    ///
    /// # Safety
    /// The mapped code must follow the System V ABI on x86-64, as functions of
    /// the state-backed AArch64 lowerer do. The callback pointers in `regs` that
    /// it calls must be valid.
    pub fn run_aarch64(&self, entry_offset: usize, regs: &mut Aarch64GuestRegs) {
        // Forward the existing entry offset and register file under the caller's ABI contract.
        unsafe { self.0.run_aarch64(entry_offset, regs) };
    }

    /// Run a bounded slice emitted by the AArch32-to-x86-64 lowerer.
    ///
    /// # Safety
    /// The entry must use the private slice ABI and its callbacks must remain
    /// valid for this synchronous invocation.
    #[cfg(all(feature = "guest-arm", target_os = "linux", target_arch = "x86_64"))]
    pub unsafe fn run_aarch32_slice(&self, offset: usize, state: &mut Aarch32NativeSlice) {
        type Entry = unsafe extern "sysv64" fn(*mut Aarch32NativeSlice);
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
    /// ABI boundary.  [`is_aarch32_aarch64_native_clobber_safe_excluding`](super::admission::is_aarch32_aarch64_native_clobber_safe_excluding)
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
        self.run_aarch32_configured(entry_offset, regs, None)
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
        self.run_aarch32_configured(entry_offset, regs, Some(helpers))
            .pc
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

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn run_aarch32_configured(
        &self,
        entry_offset: usize,
        regs: &mut Aarch32GuestRegs,
        helpers: Option<Aarch32MemHelpers>,
    ) -> Aarch32NativeExit {
        regs.with_native_state(helpers, |state| {
            #[cfg(target_arch = "aarch64")]
            self.run_aarch64_identity(entry_offset, state);

            #[cfg(target_arch = "x86_64")]
            self.run_aarch64(entry_offset, state);
        })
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

    /// Enter a region of an x86 guest, whose callbacks reach the register file
    /// through their own pointers.
    ///
    /// # Safety
    /// `entry_offset` must be the entry offset that
    /// [`lower_x86_region`](crate::lower::aarch64::lower_x86_region) returned
    /// with the code of this mapping. `regs` must be valid, followed by its
    /// extension state, and hold pointers to callbacks and tables that stay
    /// valid during the call. No reference to the register file may be live
    /// during the call.
    #[cfg(target_arch = "aarch64")]
    pub unsafe fn run_x86_region(&self, entry_offset: usize, regs: *mut Aarch64GuestRegs) {
        // SAFETY: the caller guarantees the entry contract.
        unsafe { self.0.run_x86_region(entry_offset, regs) }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod x86_64;

#[cfg(all(test, target_arch = "aarch64"))]
mod aarch64;
