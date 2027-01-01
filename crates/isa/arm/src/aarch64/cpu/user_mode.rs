//! Accessors used by process-level (user-mode) embedders.
//!
//! A user-mode embedder executes EL0 code through [`ArmCpu::step`], which
//! returns `SVC`, `BRK`, and synchronous faults to the caller instead of
//! vectoring them to EL1, and implements the operating system itself. These
//! methods expose the EL0 thread state such an embedder maintains.

use super::*;

/// Register state owned by an OS personality when it services a thread-context
/// request. Instruction-level MRS/MSR keep their normal privilege checks.
pub struct UserDebugRegisters {
    pub breakpoint_control: [u64; 16],
    pub breakpoint_value: [u64; 16],
    pub watchpoint_control: [u64; 16],
    pub watchpoint_value: [u64; 16],
}

impl AArch64Cpu {
    /// Implemented bank capacities and the represented architectural DebugVer.
    pub fn user_debug_capabilities(&self) -> (u8, u8, u8) {
        (
            self.config.num_breakpoints,
            self.config.num_watchpoints,
            (self.sysregs.id_aa64dfr0_el1 & 15) as u8,
        )
    }

    pub fn user_debug_registers(&self) -> UserDebugRegisters {
        UserDebugRegisters {
            breakpoint_control: self.sysregs.dbgbcr,
            breakpoint_value: self.sysregs.dbgbvr,
            watchpoint_control: self.sysregs.dbgwcr,
            watchpoint_value: self.sysregs.dbgwvr,
        }
    }

    pub fn set_user_debug_registers(&mut self, value: UserDebugRegisters) {
        self.sysregs.dbgbcr = value.breakpoint_control;
        self.sysregs.dbgbvr = value.breakpoint_value;
        self.sysregs.dbgwcr = value.watchpoint_control;
        self.sysregs.dbgwvr = value.watchpoint_value;
        // The OS personality owns privileged monitor enable. User code cannot
        // write MDSCR_EL1; raw architectural MSR keeps its separate semantics.
        let enabled = self.sysregs.dbgbcr[..usize::from(self.config.num_breakpoints)]
            .iter()
            .chain(&self.sysregs.dbgwcr[..usize::from(self.config.num_watchpoints)])
            .any(|control| control & 1 != 0);
        self.sysregs.mdscr_el1 = (self.sysregs.mdscr_el1 & !(1 << 15)) | (u64::from(enabled) << 15);
    }

    /// Enters EL0 using `SP_EL0` (`EL0t`) with every PSTATE field in its
    /// Linux `execve` state: NZCV, DAIF, BTYPE, and the single-step,
    /// illegal-state, PAN, UAO, DIT, SSBS, and TCO bits clear.
    pub fn enter_el0(&mut self) {
        self.el0_cycle_counter = None;
        self.aarch32 = None;
        self.current_el = 0;
        self.sp_sel = false;
        self.nzcv = 0;
        self.daif = 0;
        self.btype = 0;
        self.ss = false;
        self.il = false;
        self.pan = false;
        self.uao = false;
        self.dit = false;
        self.ssbs = false;
        self.tco = false;
        self.halted = false;
        self.wfi = false;
        self.wfe = false;
        self.clear_event();
        self.pending_exceptions.clear();
        self.update_mmu_config();
    }

    /// Bind an OS-owned, read-only PMCCNTR_EL0 source. Ordinary instruction
    /// execution still owns entry checks, destination handling and retirement.
    /// Reset and entering a fresh EL0 personality remove this host policy.
    pub fn bind_el0_cycle_counter(&mut self, read: fn(u64) -> u64) {
        self.el0_cycle_counter = Some(read);
    }

    /// Sets the top-byte-ignore controls of `TCR_EL1` for the lower
    /// (`TTBR0`) half of the address space, the half EL0 programs run in:
    /// with `tbi` (TBI0) data accesses ignore address bits [63:56]; with
    /// `data_only` (TBID0) instruction addresses keep them.
    pub fn set_el0_top_byte_ignore(&mut self, tbi: bool, data_only: bool) {
        const TBI0: u64 = 1 << 37;
        const TBID0: u64 = 1 << 51;
        let tcr = &mut self.sysregs.el1.tcr;
        *tcr &= !(TBI0 | TBID0);
        if tbi {
            *tcr |= TBI0;
        }
        if data_only {
            *tcr |= TBID0;
        }
        self.update_mmu_config();
    }

    /// `TPIDR_EL0`, the EL0 read/write thread pointer.
    pub fn tpidr_el0(&self) -> u64 {
        self.sysregs.tpidr_el0
    }

    /// Sets `TPIDR_EL0`.
    pub fn set_tpidr_el0(&mut self, value: u64) {
        self.sysregs.tpidr_el0 = value;
    }

    /// `TPIDRRO_EL0`, the EL0 read-only thread pointer.
    pub fn tpidrro_el0(&self) -> u64 {
        self.sysregs.tpidrro_el0
    }

    /// Sets `TPIDRRO_EL0` (writable only above EL0 architecturally).
    pub fn set_tpidrro_el0(&mut self, value: u64) {
        self.sysregs.tpidrro_el0 = value;
    }

    /// Sets the generic-timer physical count; the virtual count follows with
    /// the current `CNTVOFF_EL2`. The system counter, not the PE, advances
    /// this value.
    pub fn set_generic_counter(&mut self, ticks: u64) {
        self.sysregs.cntpct_el0 = ticks;
        self.sysregs.cntvct_el0 = ticks.wrapping_sub(self.sysregs.cntvoff_el2);
    }

    /// The architecture configuration the CPU was created with.
    pub fn config(&self) -> &AArch64Config {
        &self.config
    }

    /// `CNTFRQ_EL0`, the advertised system-counter frequency in hertz.
    pub fn counter_frequency(&self) -> u64 {
        self.sysregs.cntfrq_el0
    }

    /// Sets `CNTFRQ_EL0`, as firmware programs it for the platform's system
    /// counter.
    pub fn set_counter_frequency(&mut self, hz: u64) {
        self.sysregs.cntfrq_el0 = hz;
    }

    /// Clears a pending `WFI`/`WFE` wait so the next step executes an
    /// instruction. Returns whether a wait was pending.
    pub fn clear_wait(&mut self) -> bool {
        let waiting = self.wfi || self.wfe;
        self.wfi = false;
        self.wfe = false;
        self.clear_event();
        waiting
    }

    /// Clears the halted state entered by `HLT`.
    pub fn clear_halt(&mut self) {
        self.halted = false;
    }

    /// Clears the local exclusive monitor, as exception entry and return do.
    pub fn clear_exclusive_monitor(&mut self) {
        self.aarch32_monitor.clear();
        self.memory.clear_exclusive();
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        self.jit.note_clear_monitor();
    }

    /// Discards every compiled region and its promotion state; code runs
    /// interpreted until it is hot again.
    pub fn clear_jit_cache(&mut self) {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        {
            self.jit.cache.clear();
            self.jit.hot.clear();
            self.jit.multi_cache.clear();
            // A fork child cannot execute the parent's MAP_JIT pages. A
            // matching guest byte snapshot must not revive those regions.
            self.jit_reset_translations();
            self.jit.arrivals.clear();
            self.jit.ineligible.clear();
            self.jit.next_entry = Default::default();
            self.jit.code_pages.clear();
            self.jit.stale_code = Default::default();
            self.jit.compat = None;
            self.jit.compat_notes.forget_everything();
            self.jit.bounded_runs = 0;
            self.jit_restart_address_spaces();
            // A restored CPU may have a reservation in the memory system.
            self.jit.note_memory_monitor();
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
            {
                self.jit.slices = Default::default();
            }
        }
    }

    /// Use the native code that `other` compiles and offer it the code of this
    /// CPU, until one of them discards its own with [`Self::clear_jit_cache`].
    /// This saves time if both execute the same program in the same memory.
    pub fn share_native_code_with(&mut self, other: &Self) {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        {
            self.jit.translations = std::sync::Arc::clone(&other.jit.translations);
        }
        #[cfg(not(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        )))]
        let _ = other;
    }

    /// Drop every cached address translation, so that the next access walks the
    /// translation tables and applies the current controls. The caches also hold
    /// host addresses, so a host that starts to observe memory accesses calls
    /// this first.
    pub fn invalidate_cached_translations(&mut self) {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        self.invalidate_jit_fast_tlb();
    }

    /// NZCV as the four-bit field of PSTATE (N in bit 3).
    pub fn nzcv_bits(&self) -> u8 {
        self.nzcv & 0xF
    }

    /// Sets NZCV from a four-bit field (N in bit 3).
    pub fn set_nzcv_bits(&mut self, bits: u8) {
        self.nzcv = bits & 0xF;
    }

    /// PSTATE as `SPSR_ELx` records it for an exception taken from EL0:
    /// NZCV, TCO, DIT, UAO, PAN, SS, IL, SSBS, BTYPE, DAIF, and `M = EL0t`.
    pub fn el0_spsr(&self) -> u64 {
        crate::aarch64::system::exceptions::build_spsr(
            self.nzcv, self.daif, 0, false, self.ssbs, self.pan, self.uao, self.dit, self.tco,
            self.btype, self.il, self.ss,
        )
    }

    /// Loads PSTATE from an `SPSR_ELx` image as an exception return to
    /// AArch64 EL0t (`ERET`) does. Returns `false` and changes nothing when
    /// the image does not select AArch64 EL0t (`M[4:0] != 0b00000`).
    pub fn set_el0_spsr(&mut self, spsr: u64) -> bool {
        if spsr & 0x1F != 0 {
            return false;
        }
        let (nzcv, daif, _, _, ssbs, pan, uao, dit, tco, btype, il, ss) =
            crate::aarch64::system::exceptions::parse_spsr(spsr);
        self.nzcv = nzcv;
        self.daif = daif;
        self.ssbs = ssbs;
        self.pan = pan;
        self.uao = uao;
        self.dit = dit;
        self.tco = tco;
        self.btype = btype;
        self.il = il;
        self.ss = ss;
        true
    }
}
