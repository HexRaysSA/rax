//! Process-level (user-mode) execution for the x86-64 software CPU.
//!
//! In user mode the vCPU executes one guest process's ring-3 code while an
//! embedder implements the operating system. Three things change relative to
//! system emulation, and nothing else:
//!
//! 1. **Translation.** Paging is not used. Every linear access is translated
//!    by an installed [`FlatTranslation`], which enforces the page's read,
//!    write, and execute permissions; instruction fetches are checked as
//!    executes. A permission or unmapped fault is returned as
//!    [`Error::GuestAccess`] with the faulting linear address, and the
//!    instruction does not retire.
//! 2. **System calls.** `SYSCALL` performs its architectural register effects
//!    (RCX = return RIP, R11 = RFLAGS) and then returns
//!    [`VcpuExit::SystemCall`] with RIP at the return address, which is the
//!    state a `SYSRET` from the embedder's handler would restore. `SYSENTER`
//!    also exits, without architectural effects, so the embedder can apply its
//!    own ABI.
//! 3. **Events.** An exception or software interrupt that would be delivered
//!    through the IDT is instead recorded as an [`X86UserEvent`] and reported
//!    as [`Error::GuestEvent`]. The instruction does not retire: RIP is the
//!    faulting instruction, and the event carries the return RIP that the
//!    architectural exception frame would have held.
//!
//! Privilege checks are architectural: user code runs at CPL 3, so privileged
//! instructions raise #GP and become events. `HLT`, which system emulation
//! deliberately permits at any CPL for test harnesses, raises #GP(0) at CPL 3
//! in user mode as the SDM specifies.
//!
//! [`VcpuExit::SystemCall`]: rax_contracts::VcpuExit::SystemCall

use std::sync::Arc;

use super::cpu::X86_64Vcpu;
use rax_contracts::VCpu;
use rax_core::error::{Error, Result};
use rax_core::sync::VcpuKick;
use rax_memory::FlatTranslation;
use rax_state::snapshot::Registers;

/// How the recorded event was raised.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum X86EventSource {
    /// A processor-detected exception (fault or trap class).
    Exception,
    /// `INT n`, `INT3`, or `INTO`: a software interrupt instruction.
    SoftwareInterrupt,
}

/// An exception or software interrupt reported to the user-mode embedder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct X86UserEvent {
    /// IDT vector the event would have used.
    pub vector: u8,
    /// Error code the event would have pushed, if any.
    pub error_code: Option<u64>,
    /// Exception or software-interrupt origin.
    pub source: X86EventSource,
    /// Address of the instruction that raised the event. After the report the
    /// vCPU's RIP equals this address.
    pub insn_rip: u64,
    /// RIP the architectural exception frame would have saved: `insn_rip` for
    /// fault-class exceptions, the following instruction for software
    /// interrupts and trap-class exceptions.
    pub return_rip: u64,
}

/// The system-call instruction that ended a user-mode run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum X86SyscallInsn {
    /// 64-bit `SYSCALL`. RCX and R11 hold the architectural save values and
    /// RIP is the return address.
    Syscall,
    /// `SYSENTER`. No register was modified and RIP is the return address
    /// (`SYSENTER` has no architectural return address; Linux's compat entry
    /// resumes after the instruction).
    Sysenter,
}

/// A user-mode trap recorded by the vCPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum X86UserTrap {
    /// A system-call instruction at `insn_rip` retired.
    SystemCall { insn: X86SyscallInsn, insn_rip: u64 },
    /// An exception or software interrupt.
    Event(X86UserEvent),
}

/// Per-vCPU user-mode state.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct UserMode {
    pub(super) trap: Option<X86UserTrap>,
    /// Running 32-bit compatibility-mode code (`set_user_compat`).
    pub(super) compat: bool,
    /// MOV/POP SS suppresses the trace trap of this instruction attempt.
    /// Reset before and consumed after each step; not persistent CPU state.
    pub(super) step_suppressed: bool,
    /// MOV/POP SS inhibits instruction breakpoints at the next boundary.
    pub(super) instruction_debug_inhibit: bool,
    /// Last status consumed by the personality's debug-exception entry.
    pub(super) last_debug_status: u64,
}

/// Linux x86-64 user code selector (`__USER_CS`, GDT entry 6, RPL 3).
pub const LINUX_USER_CS: u16 = 0x33;
/// Linux x86-64 user data/stack selector (`__USER_DS`, GDT entry 5, RPL 3).
pub const LINUX_USER_DS: u16 = 0x2b;
/// Linux 32-bit compatibility code selector (`__USER32_CS`, GDT entry 4).
pub const LINUX_USER32_CS: u16 = 0x23;

/// XCR0 bits the emulated CPU accepts (x87, SSE, AVX, AVX-512 opmask/ZMM
/// state, PKRU); mirrors the `XSETBV` validation.
const XCR0_X87: u64 = 1 << 0;
const XCR0_SSE: u64 = 1 << 1;
const XCR0_AVX: u64 = 1 << 2;
const XCR0_AVX512: u64 = (1 << 5) | (1 << 6) | (1 << 7);
const XCR0_PKRU: u64 = 1 << 9;
const XCR0_APX_F: u64 = 1 << 19;

pub(super) fn xcr0_value_is_valid(value: u64, apx: bool) -> bool {
    let supported =
        XCR0_X87 | XCR0_SSE | XCR0_AVX | XCR0_AVX512 | XCR0_PKRU | if apx { XCR0_APX_F } else { 0 };
    let avx512 = value & XCR0_AVX512;
    let invalid = value & XCR0_X87 == 0
        || value & !supported != 0
        || (value & XCR0_AVX != 0 && value & XCR0_SSE == 0)
        || (avx512 != 0
            && (avx512 != XCR0_AVX512 || value & (XCR0_SSE | XCR0_AVX) != XCR0_SSE | XCR0_AVX));
    !invalid
}

impl X86_64Vcpu {
    /// Switches this vCPU to user mode with `translation` as its address
    /// space, and installs the flat ring-3 64-bit register state that Linux
    /// establishes at `execve`: long mode with paging disabled in the
    /// emulator (the translation replaces it), CS = `__USER_CS`, SS/DS/ES =
    /// `__USER_DS`, FS/GS null with zero bases, `EFER.SCE` set, and
    /// `CR4.OSFXSR | OSXMMEXCPT | OSXSAVE | FSGSBASE` so SSE, XSAVE-managed
    /// state, and the FS/GS-base instructions behave as they do under Linux.
    /// `CR0.AM` is set as well: unaligned accesses raise #AC while the program
    /// has RFLAGS.AC set. [`X86_64Vcpu::set_user_alignment_checks`] turns this off.
    ///
    /// General-purpose, vector, and flag state are reset to their `execve`
    /// values (all zero except RFLAGS = 0x202 and MXCSR = 0x1F80). XCR0 is set
    /// to x87 | SSE | AVX | AVX-512 state, the set a Linux kernel enables on a
    /// CPU with this CPUID profile.
    pub fn enable_user_mode(&mut self, translation: Arc<dyn FlatTranslation>) {
        use rax_state::snapshot::Segment;
        let flat = |selector: u16, code: bool, long: bool| Segment {
            base: 0,
            limit: 0xFFFF_FFFF,
            selector,
            type_: if code { 0xB } else { 0x3 },
            present: true,
            dpl: 3,
            db: !long,
            s: true,
            l: long,
            g: true,
            avl: false,
            unusable: false,
        };
        let null = rax_state::snapshot::Segment {
            unusable: true,
            present: false,
            ..flat(0, false, false)
        };

        self.regs = Registers::default();
        self.regs.rflags = 0x202;
        self.lazy_flags = Default::default();
        self.sregs.cs = flat(LINUX_USER_CS, true, true);
        self.sregs.ss = flat(LINUX_USER_DS, false, false);
        self.sregs.ds = flat(LINUX_USER_DS, false, false);
        self.sregs.es = flat(LINUX_USER_DS, false, false);
        self.sregs.fs = null.clone();
        self.sregs.gs = null;
        // PE | MP | ET | NE | WP | AM with PG clear: paging is replaced by the flat
        // translation, but protected-mode semantics remain in force.
        self.sregs.cr0 = 0x0005_0033;
        self.sregs.cr3 = 0;
        // PAE | OSFXSR | OSXMMEXCPT | FSGSBASE | OSXSAVE.
        self.sregs.cr4 = (1 << 5) | (1 << 9) | (1 << 10) | (1 << 16) | (1 << 18);
        // SCE | LME | LMA | NXE.
        self.sregs.efer = 1 | (1 << 8) | (1 << 10) | (1 << 11);
        self.fpu = Default::default();
        self.mxcsr = 0x1F80;
        self.xcr0 = XCR0_X87 | XCR0_SSE | XCR0_AVX | XCR0_AVX512;
        self.halted = false;
        self.interrupt_inhibit = false;
        self.nmi_blocked = false;
        self.mmu.set_flat_translation(Some(translation));
        self.install_user_gdt();
        self.user = Some(Box::new(UserMode {
            trap: None,
            compat: false,
            step_suppressed: false,
            instruction_debug_inhibit: false,
            last_debug_status: 0,
        }));
        self.invalidate_all_code();
    }

    /// Switches user-mode code between 64-bit mode and 32-bit compatibility
    /// mode: CS becomes `__USER32_CS` (L = 0, D = 1) or `__USER_CS`, as
    /// `start_thread_ia32` and `start_thread` load it at `execve`. Without
    /// user mode it does nothing. Compatibility-mode code lifts and executes
    /// via `X86LiftMode::Mode32` in the JIT alongside the direct interpreter.
    pub fn set_user_compat(&mut self, compat: bool) {
        let Some(user) = self.user.as_mut() else {
            return;
        };
        user.compat = compat;
        self.sregs.cs.selector = if compat {
            LINUX_USER32_CS
        } else {
            LINUX_USER_CS
        };
        self.sregs.cs.l = !compat;
        self.sregs.cs.db = compat;
        self.invalidate_all_code();
    }

    /// Whether user-mode code runs in compatibility mode.
    pub fn user_compat(&self) -> bool {
        self.user.as_ref().is_some_and(|u| u.compat)
    }

    /// Whether RFLAGS.AC makes unaligned accesses of the program raise #AC
    /// (`CR0.AM`). A kernel that leaves the bit clear, as XNU does, gives the
    /// flag no effect.
    pub fn set_user_alignment_checks(&mut self, enabled: bool) {
        use super::privilege::CR0_AM;
        if enabled {
            self.sregs.cr0 |= CR0_AM;
        } else {
            self.sregs.cr0 &= !CR0_AM;
        }
    }

    /// The state of [`Self::set_user_alignment_checks`].
    pub fn user_alignment_checks(&self) -> bool {
        self.sregs.cr0 & super::privilege::CR0_AM != 0
    }

    /// Reloads DS, ES, FS, and GS where they hold `selector`, as
    /// `do_set_thread_area` refreshes the registers that point at a TLS entry
    /// it changed. A register whose reload faults becomes null, as the
    /// kernel's `loadsegment` fixup leaves it.
    pub fn reload_user_segments(&mut self, selector: u16) {
        use super::execute::system::X86SegmentLoadTarget as T;
        for target in [T::Ds, T::Es, T::Fs, T::Gs] {
            let current = match target {
                T::Ds => self.sregs.ds.selector,
                T::Es => self.sregs.es.selector,
                T::Fs => self.sregs.fs.selector,
                T::Gs => self.sregs.gs.selector,
                T::Ss => continue,
            };
            if current == selector && self.load_segment_selector(target, selector, false).is_err() {
                let _ = self.load_segment_selector(target, 0, false);
            }
        }
    }

    /// Whether [`X86_64Vcpu::enable_user_mode`] is in effect.
    pub fn user_mode_enabled(&self) -> bool {
        self.user.is_some()
    }

    /// Architectural TF in the fixed user-mode CPU profile.
    pub(super) fn user_single_step_enabled(&self) -> bool {
        self.user.is_some() && self.regs.rflags & super::flags::bits::TF != 0
    }

    /// Only successful MOV/POP SS instructions use this suppression.
    /// LSS, STI, and host-side segment-state installation do not.
    pub(super) fn suppress_user_step(&mut self) {
        if let Some(user) = &mut self.user {
            user.step_suppressed = true;
            user.instruction_debug_inhibit = true;
        }
    }

    /// A repeated string operation has completed an iteration, but not its
    /// instruction. Its debug frame resumes at the prefix with RF set
    /// (Intel SDM Vol. 3B 19.3.1.1). The step wrapper retains partial state
    /// and does not count the unfinished instruction as retired.
    pub(super) fn user_repeat_step_trap(&mut self) -> rax_core::error::Result<()> {
        if self.user_single_step_enabled() {
            self.regs.rflags |= super::flags::bits::RF;
            self.sregs.dr6 |= 1 << 14;
            self.inject_exception(1, None)?;
        }
        Ok(())
    }

    /// Kernel debug entry reads and clears DR6, retaining its thread snapshot.
    pub fn capture_user_debug_status(&mut self) -> u64 {
        if self.user.is_none() {
            return 0;
        }
        let status = std::mem::take(&mut self.sregs.dr6);
        if let Some(user) = &mut self.user {
            user.last_debug_status = status;
        }
        status
    }

    pub fn last_user_debug_status(&self) -> u64 {
        self.user.as_ref().map_or(0, |user| user.last_debug_status)
    }

    /// Replace the OS-consumed debug-status snapshot, leaving live DR6 alone.
    pub fn set_user_debug_status(&mut self, value: u64) {
        if let Some(user) = &mut self.user {
            user.last_debug_status = value;
        }
    }

    /// Trusted OS view of DR0-DR3, DR6 and DR7, in that order. The consumed
    /// thread-status snapshot remains separate from this live hardware bank.
    pub fn user_debug_registers(&self) -> [u64; 6] {
        [
            self.sregs.dr0,
            self.sregs.dr1,
            self.sregs.dr2,
            self.sregs.dr3,
            self.sregs.dr6,
            self.sregs.dr7,
        ]
    }

    /// Replace only the live debug bank at an OS-owned stopped boundary.
    /// The caller owns OS admission. Flags, counters, TLS, private shadows,
    /// pending events and consumed debug status are not context replacements.
    /// Native admission reads the current bank before executing another region.
    pub fn set_user_debug_registers(&mut self, bank: [u64; 6]) {
        self.sregs.dr0 = bank[0];
        self.sregs.dr1 = bank[1];
        self.sregs.dr2 = bank[2];
        self.sregs.dr3 = bank[3];
        self.sregs.dr6 = bank[4];
        self.sregs.dr7 = bank[5];
    }

    /// A personality synthesizing a syscall/ptrace step uses the same BS
    /// status as a hardware trace exception, then enters its kernel handler.
    pub fn report_user_single_step(&mut self) -> u64 {
        if self.user.is_none() {
            return 0;
        }
        self.sregs.dr6 |= 1 << 14;
        self.capture_user_debug_status()
    }

    /// Removes and returns the trap that ended the last user-mode run.
    pub fn take_user_trap(&mut self) -> Option<X86UserTrap> {
        self.user.as_mut().and_then(|u| u.trap.take())
    }

    /// Records a user-mode trap. Returns `false` when user mode is disabled.
    pub(super) fn record_user_trap(&mut self, trap: X86UserTrap) -> bool {
        match self.user.as_mut() {
            Some(user) => {
                user.trap = Some(trap);
                true
            }
            None => false,
        }
    }

    /// Whether a recorded trap is waiting to be taken.
    pub(super) fn user_trap_pending(&self) -> Option<u8> {
        match self.user.as_ref()?.trap? {
            X86UserTrap::Event(event) => Some(event.vector),
            X86UserTrap::SystemCall { .. } => None,
        }
    }

    /// Whether the owner has to see the last instruction before the next one:
    /// it has raised an exception in user mode, made a watched access or opened
    /// the interrupt window that the owner waits for.
    #[cfg(feature = "smir-jit")]
    pub(super) fn must_report(&self) -> bool {
        self.user_trap_pending().is_some()
            || self.mmu.has_watched_access()
            || self.has_open_interrupt_window()
    }

    /// The general-purpose register file. RFLAGS in the returned structure
    /// may be stale; use [`X86_64Vcpu::user_rflags`].
    pub fn user_regs(&self) -> &Registers {
        &self.regs
    }

    /// Mutable access to general-purpose, RIP, and vector registers. RFLAGS
    /// must be written through [`X86_64Vcpu::set_user_rflags`], which also
    /// discards any pending lazily-evaluated flags.
    pub fn user_regs_mut(&mut self) -> &mut Registers {
        &mut self.regs
    }

    /// Architectural RFLAGS with any pending lazy flags evaluated.
    pub fn user_rflags(&self) -> u64 {
        self.compute_materialized_rflags()
    }

    /// Replaces RFLAGS. Bit 1 always reads as one.
    pub fn set_user_rflags(&mut self, value: u64) {
        self.lazy_flags = Default::default();
        self.regs.rflags = value | 0x2;
    }

    /// FS segment base (the Linux x86-64 thread pointer).
    pub fn fs_base(&self) -> u64 {
        self.sregs.fs.base
    }

    /// Sets the FS segment base, as `arch_prctl(ARCH_SET_FS)` does.
    pub fn set_fs_base(&mut self, base: u64) {
        self.sregs.fs.base = base;
    }

    /// GS segment base.
    pub fn gs_base(&self) -> u64 {
        self.sregs.gs.base
    }

    /// Sets the GS segment base, as `arch_prctl(ARCH_SET_GS)` does.
    pub fn set_gs_base(&mut self, base: u64) {
        self.sregs.gs.base = base;
    }

    /// Current XCR0.
    pub fn xcr0(&self) -> u64 {
        self.xcr0
    }

    /// Sets XCR0 with the architectural `XSETBV` validity rules. Returns an
    /// error, leaving XCR0 unchanged, for a value `XSETBV` would reject with
    /// #GP(0).
    pub fn set_xcr0(&mut self, value: u64) -> Result<()> {
        let invalid = !xcr0_value_is_valid(value, self.apx_enabled());
        if invalid {
            return Err(Error::InvalidConfig(format!(
                "XCR0 value {value:#x} would raise #GP(0) on XSETBV"
            )));
        }
        self.xcr0 = value;
        Ok(())
    }

    /// The `(EAX, EBX, ECX, EDX)` result the guest observes for `CPUID` with
    /// `leaf`/`subleaf` in the current CR4/XCR0 state.
    pub fn cpuid(&self, leaf: u32, subleaf: u32) -> (u32, u32, u32, u32) {
        use super::execute::system::{X86CpuidState, evaluate_cpuid};
        evaluate_cpuid(
            leaf,
            subleaf,
            X86CpuidState {
                initial_apic_id: self.id(),
                cr4: self.sregs.cr4,
                xcr0: self.xcr0,
                xeon_phi_avx512: self.xeon_phi_avx512,
                vp2intersect: self.vp2intersect,
                sse4a: self.sse4a_enabled(),
                tbm: self.tbm_enabled(),
                xop: self.xop_enabled(),
                apx: self.apx_enabled(),
                x2apic: false,
            },
        )
    }

    /// MXCSR.
    pub fn mxcsr(&self) -> u32 {
        self.mxcsr
    }

    /// Sets MXCSR. Returns an error for reserved bits, which `LDMXCSR` would
    /// reject with #GP(0).
    pub fn set_mxcsr(&mut self, value: u32) -> Result<()> {
        if !super::mxcsr_value_is_valid(value) {
            return Err(Error::InvalidConfig(format!(
                "MXCSR value {value:#x} sets reserved bits"
            )));
        }
        self.mxcsr = value;
        Ok(())
    }

    /// Whether CR4.TSD is set: `RDTSC` and `RDTSCP` raise #GP(0) at CPL3
    /// (Linux's `TIF_NOTSC`).
    pub fn user_tsc_disabled(&self) -> bool {
        self.sregs.cr4 & (1 << 2) != 0
    }

    /// Sets or clears CR4.TSD. Every execution path checks it when the
    /// instruction runs, so no compiled code needs discarding.
    pub fn set_user_tsc_disabled(&mut self, disabled: bool) {
        if disabled {
            self.sregs.cr4 |= 1 << 2;
        } else {
            self.sregs.cr4 &= !(1 << 2);
        }
    }

    /// Discards every cached decode and compiled region whose source bytes
    /// overlap `[start, start + len)`. The embedder calls this after changing
    /// guest memory or permissions outside this vCPU's own stores (another
    /// vCPU's writes, host writes, unmapping, or removal of execute
    /// permission), so a stale translation can never execute.
    pub fn invalidate_code_range(&mut self, start: u64, len: u64) {
        if len == 0 {
            return;
        }
        let first = start & !0xFFF;
        let last = start.saturating_add(len - 1) & !0xFFF;
        // Bound the page walk: a range larger than the decode cache footprint
        // is cheaper to flush wholesale.
        if (last - first) / 0x1000 >= 1024 {
            self.invalidate_all_code();
            return;
        }
        let mut page = first;
        loop {
            self.invalidate_code_page(page);
            if page == last {
                break;
            }
            page += 0x1000;
        }
    }

    /// Discards every cached decode and compiled region.
    pub fn invalidate_all_code(&mut self) {
        self.invalidate_translation_dependent_caches();
    }

    /// States whether the embedder reports changes of the address space. It then
    /// calls [`Self::invalidate_user_mappings`] before the next run if a page
    /// that this CPU can have accessed has another frame or lost an access, and
    /// [`Self::invalidate_code_range`] if code has changed.
    ///
    /// Without this statement, every run starts without translations. Native code
    /// then looks for all its regions again behind each system call.
    ///
    /// A change while the CPU runs is reported through [`Self::kick`]. It ends
    /// the run before the next instruction, as the end of a time slice does. The
    /// embedder takes the reasons from the kick before it looks for the changes.
    pub fn set_owner_reports_mappings(&mut self, reports: bool) {
        self.mmu.set_owner_reports_mappings(reports);
    }

    /// The requests of other threads to this CPU.
    pub fn kick(&self) -> &Arc<VcpuKick> {
        &self.kick
    }

    /// Discards what the CPU knows about the pages of the address space.
    /// Compiled code stays, but has to be at the same place when it runs again.
    pub fn invalidate_user_mappings(&mut self) {
        self.mmu.flush_tlb();
    }

    /// Makes the CPU compare compiled code with memory before it runs again. An
    /// embedder calls this before each run if others can change code and nothing
    /// reports it.
    pub fn recheck_user_code(&mut self) {
        self.invalidate_code_translations();
    }
}
