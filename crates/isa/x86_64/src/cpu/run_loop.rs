//! Software CPU run loop, including exact native-to-direct handoffs.

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use super::JIT_DEFAULT_LOOP_BUDGET;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use super::{ChainLimit, maybe_spawn_mips_reporter};
use super::{
    Error, LAPIC_POLL_STRIDE, Result, VCpu, VcpuExit, X86_64Vcpu, publish_instruction_count,
};
use rax_contracts::budget::{self, ErrorRetirement};
use rax_contracts::{RetirementRun, RetirementStop};

/// Regions that a run with a budget can enter without another look at it.
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
const MAX_BOUNDED_CHAIN_HOPS: usize = 128;

impl X86_64Vcpu {
    /// Whether RFLAGS.IF is set while the owner of the CPU waits for an
    /// interrupt window. The run loop has to look at it in front of the next
    /// instruction.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn has_open_interrupt_window(&self) -> bool {
        self.irq_window_requested && self.regs.rflags & crate::flags::bits::IF != 0
    }

    /// Whether no native code can run because of a request for an interrupt
    /// window. On an x86-64 host, native code that sets RFLAGS.IF leaves its
    /// region while there is a request, so that code with IF clear can run.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn jit_waits_for_interrupt_window(&self) -> bool {
        if cfg!(target_arch = "x86_64") {
            self.has_open_interrupt_window()
        } else {
            self.irq_window_requested
        }
    }

    pub(super) fn run_loop(&mut self) -> Result<VcpuExit> {
        if let Some(exit) = self.jit_callout_exit.take() {
            return Ok(exit);
        }
        self.io_completion_result()?;
        self.mmu.adopt_host_ordering();
        self.mmu.begin_user_run();
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        maybe_spawn_mips_reporter();
        let start_time = rax_core::time::Instant::now();
        let mut batch: u64 = 0;
        // Behind an exit to the owner, for a system call or a port, no branch
        // leads to the first instruction.
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let mut is_first = true;
        loop {
            if self.irq_window_requested && self.can_inject_interrupt() {
                self.irq_window_requested = false;
                self.materialize_flags();
                publish_instruction_count(self.insn_count);
                return Ok(VcpuExit::Hlt);
            }
            // Periodic housekeeping on a stride keeps the per-instruction path
            // free of clock reads, RefCell borrows and 64-bit division.
            batch = batch.saturating_add(1);
            if batch >= LAPIC_POLL_STRIDE {
                batch = 0;
                // Yield to the VMM (~1ms wall-clock slices) so timers/IRQs get
                // serviced. Real-time paced: the guest clock (TSC, elapsed_nanos)
                // tracks host wall time, so delays and timers complete in real
                // time rather than being tied to emulator instruction throughput.
                if self.poll_periodic_housekeeping(&start_time) {
                    self.materialize_flags();
                    publish_instruction_count(self.insn_count);
                    return Ok(VcpuExit::Hlt);
                }
            }

            if self.halted {
                publish_instruction_count(self.insn_count);
                // If halted but an interrupt is pending, keep spinning lightly.
                if self.mmu.has_lapic_pending() {
                    std::thread::yield_now();
                    continue;
                }
                return Ok(VcpuExit::Hlt);
            }

            // Self-modifying-code: drain the MMU's write journal and invalidate
            // decode + JIT caches for any code page written since the previous
            // instruction, so a freshly-modified opcode is re-decoded (and any
            // stale native region dropped) before it next executes. Guarded —
            // zero work when no code page has been written. Sits on the
            // run-loop path (where real guest execution and the JIT live); for
            // a JIT'd hot loop it costs one guarded check per native run-loop
            // slice. This is now the SOLE SMC invalidation point on
            // the run path: `note_smc` (in every MMU `write_u*`) journals the
            // page and this drain invalidates it once — deduplicated — before
            // the next fetch, so no per-store immediate scan is needed.
            if self.is_called_by_owner() {
                self.materialize_flags();
                publish_instruction_count(self.insn_count);
                return Ok(VcpuExit::Hlt);
            }
            self.drain_smc();

            #[cfg(feature = "debug")]
            if !self.single_step {
                if let Some(addr) = self.debug_breakpoint_at_current_rip() {
                    publish_instruction_count(self.insn_count);
                    return Ok(VcpuExit::GdbBreakpoint { addr });
                }
            }

            // SMIR hot-block JIT fast path: if the region at RIP has been
            // compiled, run it natively and fast-chain across up to
            // `MAX_JIT_CHAIN_HOPS` consecutive cached regions (e.g. after native
            // `RET`, indirect `JMP`, or call returns) before re-entering the
            // outer loop. If a region deopts immediately at its entry PC
            // (`delta == 0 && rip unchanged`), fall through directly to one
            // interpreter step so faulting/MMIO/SMC entries always make progress.
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            let _jit_rip_before = {
                const MAX_JIT_CHAIN_HOPS: usize = 128;
                const JIT_CHAIN_POLL_STRIDE: u64 = 16_384;
                let mut chained = false;
                let mut deopted_at_current_rip = false;
                let mut missed_chain_target = false;
                let is_resumed = std::mem::take(&mut is_first);
                for _hop in 0..MAX_JIT_CHAIN_HOPS {
                    if self.halted
                        || self.interrupt_inhibit
                        || self.jit_waits_for_interrupt_window()
                        || self.jit_disabled_for_debugger()
                    {
                        break;
                    }
                    if self.jit_cache.is_empty() {
                        missed_chain_target = is_resumed;
                        break;
                    }
                    if chained {
                        if self.is_called_by_owner() {
                            break;
                        }
                        self.drain_smc();
                        if batch >= JIT_CHAIN_POLL_STRIDE {
                            // Count the target here, too. A long native run ends
                            // at the same place whenever it needs a region there.
                            missed_chain_target = true;
                            break;
                        }
                        #[cfg(feature = "debug")]
                        if !self.single_step && self.debug_breakpoint_at_current_rip().is_some() {
                            break;
                        }
                    }
                    let rip = self.regs.rip;
                    let direct_vsib_restart = self.jit_vsib_resume_pc.take() == Some(rip);
                    if direct_vsib_restart {
                        break;
                    }
                    let key = self.jit_cache_key(rip);
                    let Some(region) = self
                        .jit_cache
                        .get(&key)
                        .cloned()
                        .flatten()
                        .filter(|region| self.jit_source_pages_accessible(region))
                    else {
                        missed_chain_target = chained || is_resumed;
                        break;
                    };
                    let before_insns = self.insn_count;
                    #[cfg(target_arch = "x86_64")]
                    let fast = if region.fast_chainable {
                        self.jit_run_fast_chain(
                            &region,
                            rip,
                            key.1,
                            &mut batch,
                            MAX_JIT_CHAIN_HOPS,
                            ChainLimit::Poll(JIT_CHAIN_POLL_STRIDE),
                        )
                    } else {
                        None
                    };
                    #[cfg(target_arch = "aarch64")]
                    let fast: Option<(bool, bool)> = None;
                    if fast.is_none() {
                        #[cfg(target_arch = "x86_64")]
                        self.jit_run_region_with_budget(&region, JIT_DEFAULT_LOOP_BUDGET);
                        #[cfg(target_arch = "aarch64")]
                        self.jit_run_cached_region(&region, 4 * JIT_CHAIN_POLL_STRIDE);
                        batch = batch.saturating_add(self.insn_count.wrapping_sub(before_insns));
                    }
                    #[cfg(target_arch = "aarch64")]
                    if self.jit_host.has_fault() {
                        deopted_at_current_rip = true;
                        break;
                    }
                    // A lift-through-calls call-out or fallback helper may have
                    // bailed with a VMM-bound exit (I/O, HLT, …) — propagate it.
                    if let Some(exit) = self.jit_callout_exit.take() {
                        publish_instruction_count(self.insn_count);
                        return Ok(exit);
                    }
                    if let Some(vector) = self.user_trap_pending() {
                        publish_instruction_count(self.insn_count);
                        return Err(Error::GuestEvent { vector });
                    }
                    if let Some((deopted, missed)) = fast {
                        deopted_at_current_rip = deopted;
                        missed_chain_target = missed;
                        chained = true;
                        break;
                    }
                    if self.insn_count == before_insns && self.regs.rip == rip {
                        deopted_at_current_rip = true;
                        break;
                    }
                    chained = true;
                }
                if missed_chain_target {
                    self.jit_sample_native_exit_target();
                }
                if chained && !deopted_at_current_rip {
                    continue;
                }
                self.regs.rip
            };

            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            self.jit_count_interpreted();
            #[cfg(feature = "debug")]
            let before = self.insn_count;
            match self.step_or_take_fault() {
                Ok(Some(exit)) => {
                    publish_instruction_count(self.insn_count);
                    return Ok(exit);
                }
                Ok(None) => {
                    // Defensive: an event recorded by a path that did not
                    // propagate the report must still end the user-mode run.
                    if let Some(vector) = self.user_trap_pending() {
                        publish_instruction_count(self.insn_count);
                        return Err(Error::GuestEvent { vector });
                    }
                    #[cfg(all(
                        feature = "smir-jit",
                        any(target_arch = "x86_64", target_arch = "aarch64")
                    ))]
                    {
                        if !self.jit_waits_for_interrupt_window()
                            && !self.jit_disabled_for_debugger()
                        {
                            self.jit_sample_backedge(_jit_rip_before);
                        }
                        // A region run on promotion may have bailed a call-out exit.
                        if let Some(exit) = self.jit_callout_exit.take() {
                            publish_instruction_count(self.insn_count);
                            return Ok(exit);
                        }
                        if let Some(vector) = self.user_trap_pending() {
                            publish_instruction_count(self.insn_count);
                            return Err(Error::GuestEvent { vector });
                        }
                    }
                    // Check for single-step mode (GDB debugging)
                    #[cfg(feature = "debug")]
                    if self.single_step && self.insn_count != before {
                        publish_instruction_count(self.insn_count);
                        return Ok(VcpuExit::GdbStep);
                    }
                    continue;
                }
                Err(Error::PageFault { vaddr, error_code }) => {
                    // Inject the page fault exception into the guest
                    match self.inject_page_fault(vaddr, error_code) {
                        Ok(()) => {
                            // Page faults are frequent, and no branch leads to
                            // their handler.
                            #[cfg(all(
                                feature = "smir-jit",
                                any(target_arch = "x86_64", target_arch = "aarch64")
                            ))]
                            self.jit_sample_native_exit_target();
                            continue;
                        }
                        Err(Error::PageFault {
                            vaddr: _df_vaddr, ..
                        }) => {
                            // Page fault during page fault delivery = double fault
                            // Try to inject #DF (vector 8)
                            match self.inject_exception(8, Some(0)) {
                                Ok(()) => continue,
                                Err(e) => {
                                    // Triple fault - CPU should reset
                                    return Err(Error::FaultDelivery {
                                        fault: Box::new(Error::PageFault { vaddr, error_code }),
                                        diagnosis: format!(
                                            "Triple fault at RIP={:#x} (double fault delivery failed: {:?}, original #PF at {:#x})",
                                            self.regs.rip, e, vaddr
                                        ),
                                    });
                                }
                            }
                        }
                        Err(e @ Error::GuestEvent { .. }) => {
                            publish_instruction_count(self.insn_count);
                            return Err(e);
                        }
                        Err(e) => {
                            // IDT entry not present or other error during #PF injection
                            return Err(Error::FaultDelivery {
                                fault: Box::new(Error::PageFault { vaddr, error_code }),
                                diagnosis: format!(
                                    "#PF at vaddr={:#x} (error_code={:#x}, RIP={:#x}): {}",
                                    vaddr, error_code, self.regs.rip, e
                                ),
                            });
                        }
                    }
                }
                Err(Error::GeneralProtection { error_code }) => {
                    // Inject #GP (vector 13) into the guest. RIP still points at
                    // the faulting instruction (it is advanced only after an
                    // instruction retires), so the pushed frame restarts it.
                    // Unlike #PF, a #GP does not set CR2.
                    match self.inject_exception(13, Some(error_code)) {
                        Ok(()) => continue,
                        Err(e @ Error::GuestEvent { .. }) => {
                            // User mode reports the #GP instead of delivering it.
                            publish_instruction_count(self.insn_count);
                            return Err(e);
                        }
                        Err(e) => {
                            publish_instruction_count(self.insn_count);
                            return Err(Error::FaultDelivery {
                                fault: Box::new(Error::GeneralProtection { error_code }),
                                diagnosis: format!(
                                    "#GP (error_code={:#x}, RIP={:#x}) delivery failed: {}",
                                    error_code, self.regs.rip, e
                                ),
                            });
                        }
                    }
                }
                Err(e) => {
                    publish_instruction_count(self.insn_count);
                    return Err(e);
                }
            }
        }
    }

    /// Whether the next instruction is outside of `jit_pc_bounds`. These are
    /// linear addresses, so a segment with a base is always outside.
    #[inline]
    fn is_outside_bounds(&self) -> bool {
        let is_outside =
            |(low, high)| !(low..high).contains(&self.regs.rip) || !self.has_flat_code();
        self.jit_pc_bounds.is_some_and(is_outside)
    }

    /// Runs at most `budget` instructions in the interpreter. As bounded native
    /// code, the run stays inside `jit_pc_bounds` and ends behind an access that
    /// the owner watches and in front of the next instruction when another
    /// thread has called the CPU.
    fn run_in_steps(&mut self, budget: u64) -> Result<RetirementRun> {
        let mut retired = 0;
        let stop = loop {
            if retired >= budget || self.is_outside_bounds() {
                break RetirementStop::BudgetExhausted;
            }
            // Every run makes progress.
            if retired != 0 && self.is_called_by_owner() {
                break RetirementStop::StateChange;
            }
            if retired != 0 && self.mmu.has_watched_access() {
                break RetirementStop::BudgetExhausted;
            }
            let run = budget::run_with_step(self, 1, ErrorRetirement::NoRetirement, |cpu| {
                let exit = cpu.step_insn()?;
                if let Some(vector) = cpu.user_trap_pending() {
                    return Err(Error::GuestEvent { vector });
                }
                Ok(exit)
            })?;
            retired += run.retired;
            if !matches!(run.stop, RetirementStop::BudgetExhausted) {
                break run.stop;
            }
        };
        Ok(RetirementRun { retired, stop })
    }

    /// Execute at most `budget` retired guest instructions, using bounded
    /// native JIT regions when `budget > 1` while guaranteeing `retired <= budget`
    /// and exact `TimingContext::record_retirement` accounting.
    ///
    /// An exception that native code delivers uses up the budget like an
    /// instruction and is counted in `exception_entries`.
    pub(super) fn run_retirement_budget_inner(&mut self, budget: u64) -> Result<RetirementRun> {
        if budget == 0 {
            return Ok(RetirementRun {
                retired: 0,
                stop: RetirementStop::BudgetExhausted,
            });
        }
        self.mmu.adopt_host_ordering();
        #[cfg(not(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
        return self.run_in_steps(budget);

        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            #[cfg(feature = "debug")]
            let debug_stepping = self.single_step || !self.debug_breakpoints.is_empty();
            #[cfg(not(feature = "debug"))]
            let debug_stepping = false;

            if (budget == 1
                || debug_stepping
                || self.jit_disabled_for_debugger()
                || self.mmu.records_everything())
                && self.jit_pc_bounds.is_none()
            {
                return self.run_in_steps(budget);
            }

            let mut budget = budget;
            let mut retired: u64 = 0;
            let mut is_first = true;
            let stop = loop {
                if retired >= budget {
                    break RetirementStop::BudgetExhausted;
                }
                if self.is_outside_bounds() {
                    break RetirementStop::BudgetExhausted;
                }
                if let Some(exit) = self.jit_callout_exit.take() {
                    break RetirementStop::Exit(exit);
                }
                if self.halted {
                    break RetirementStop::Exit(VcpuExit::Hlt);
                }
                if self.is_called_by_owner() {
                    break RetirementStop::StateChange;
                }
                if self.irq_window_requested && self.can_inject_interrupt() {
                    // The owner waits to deliver an interrupt. Until it looks
                    // again, the CPU does not stop for it a second time.
                    self.irq_window_requested = false;
                    break RetirementStop::StateChange;
                }
                if self.mmu.has_watched_access() {
                    break RetirementStop::BudgetExhausted;
                }

                self.drain_smc();

                // Bounded native JIT fast path: chain across cached regions whose
                // exact acyclic slice bound `max_slice_insns` fits within
                // `remaining`. `ChainLimit::Exact` keeps native transfers within
                // it. A region that runs alone gets a `loop_budget` of
                // `remaining / max_slice_insns`, so that no invocation can ever
                // overshoot `budget`.
                if budget > 1
                    && !debug_stepping
                    && !self.interrupt_inhibit
                    && !self.jit_disabled_for_debugger()
                    && !self.mmu.records_everything()
                    && (is_first || !self.jit_cache.is_empty())
                {
                    let mut chained = false;
                    let mut deopted_at_current_rip = false;
                    let mut missed_chain_target = false;
                    let is_resumed = std::mem::take(&mut is_first);
                    for _hop in 0..16 {
                        if retired >= budget || self.halted || self.interrupt_inhibit {
                            break;
                        }
                        if chained {
                            if self.is_called_by_owner()
                                || self.has_open_interrupt_window()
                                || self.mmu.has_watched_access()
                            {
                                break;
                            }
                            self.drain_smc();
                        }
                        let rip = self.regs.rip;
                        if let Some((lo, hi)) = self.jit_pc_bounds
                            && (rip < lo || rip >= hi)
                        {
                            break;
                        }
                        let direct_vsib_restart = self.jit_vsib_resume_pc.take() == Some(rip);
                        if direct_vsib_restart {
                            break;
                        }
                        let key = self.jit_cache_key(rip);
                        let Some(region) = self.jit_cache.get(&key).cloned().flatten() else {
                            missed_chain_target = chained || is_resumed;
                            break;
                        };
                        let remaining = budget - retired;
                        #[cfg(target_arch = "x86_64")]
                        let must_interpret = !self.jit_respects_limits(&region);
                        #[cfg(target_arch = "aarch64")]
                        let must_interpret = false;
                        let Some(max_slice) = region
                            .max_slice_insns
                            .filter(|_| region.is_within(self.jit_pc_bounds))
                        else {
                            // Compiled for a run without these limits. The next
                            // region here respects them.
                            self.jit_cache.remove(&key);
                            // The jump caches have to learn about writes to its
                            // code from the region table.
                            #[cfg(target_arch = "aarch64")]
                            self.jit_host.invalidate_code();
                            break;
                        };

                        if must_interpret
                            || max_slice == 0
                            || remaining < max_slice
                            || !self.jit_source_pages_accessible(&region)
                        {
                            break;
                        }
                        let entries = self.exception_entries;
                        let before = self.insn_count;
                        #[cfg(target_arch = "x86_64")]
                        let fast = if region.fast_chainable {
                            self.jit_run_fast_chain(
                                &region,
                                rip,
                                key.1,
                                &mut 0,
                                MAX_BOUNDED_CHAIN_HOPS,
                                ChainLimit::Exact(remaining),
                            )
                        } else {
                            None
                        };
                        #[cfg(target_arch = "x86_64")]
                        if fast.is_none() {
                            let max_iters =
                                (remaining / max_slice).clamp(1, JIT_DEFAULT_LOOP_BUDGET);
                            self.jit_run_region_with_budget(&region, max_iters);
                        }
                        #[cfg(target_arch = "aarch64")]
                        let fast: Option<(bool, bool)> = None;
                        #[cfg(target_arch = "aarch64")]
                        self.jit_run_cached_region(&region, remaining);
                        let entries = self.exception_entries.wrapping_sub(entries);
                        budget = budget.saturating_sub(entries);
                        let delta = self.insn_count.wrapping_sub(before);
                        if delta > 0 {
                            #[cfg(target_arch = "x86_64")]
                            rax_core::timing::record_retirement(delta);
                            #[cfg(target_arch = "aarch64")]
                            self.jit_publish_retirement(delta);
                            retired += delta;
                        }
                        #[cfg(target_arch = "aarch64")]
                        if self.jit_host.has_fault() {
                            deopted_at_current_rip = true;
                            break;
                        }
                        if let Some(exit) = self.jit_callout_exit.take() {
                            self.materialize_flags();
                            return Ok(RetirementRun {
                                retired,
                                stop: RetirementStop::Exit(exit),
                            });
                        }
                        if let Some(vector) = self.user_trap_pending() {
                            self.materialize_flags();
                            return Ok(RetirementRun {
                                retired,
                                stop: RetirementStop::Fault(Error::GuestEvent { vector }),
                            });
                        }
                        if let Some((deopted, missed)) = fast {
                            deopted_at_current_rip = deopted;
                            missed_chain_target = missed;
                            chained = true;
                            break;
                        }
                        if delta == 0 && self.regs.rip == rip {
                            deopted_at_current_rip = true;
                            break;
                        }
                        chained = true;
                    }
                    if missed_chain_target {
                        self.jit_sample_native_exit_target_bounded();
                    }
                    if chained && !deopted_at_current_rip {
                        continue;
                    }
                    // Exceptions that native code has delivered can use up the
                    // budget and end at the address of the first instruction. An
                    // attempt whose fault is not delivered yet was part of it.
                    #[cfg(target_arch = "aarch64")]
                    let has_attempt = self.jit_host.has_fault();
                    #[cfg(target_arch = "x86_64")]
                    let has_attempt = false;
                    if retired >= budget && !has_attempt {
                        break RetirementStop::BudgetExhausted;
                    }
                }

                self.jit_count_interpreted();
                let rip_before = self.regs.rip;
                let before = self.insn_count;
                let exit = match self.step_with_faults() {
                    Ok(exit) => exit,
                    Err(error) => break RetirementStop::Fault(error),
                };
                let delta = self.insn_count.wrapping_sub(before);
                if delta > 1 {
                    break RetirementStop::Fault(Error::Emulator(format!(
                        "single step reported {delta} retired units; expected at most one"
                    )));
                }
                rax_core::timing::record_retirement(delta);
                retired += delta;
                if let Some(exit) = exit {
                    break RetirementStop::Exit(exit);
                }
                if let Some(vector) = self.user_trap_pending() {
                    break RetirementStop::Fault(Error::GuestEvent { vector });
                }
                if delta == 0 {
                    break RetirementStop::StateChange;
                }
                if !self.jit_disabled_for_debugger() {
                    self.jit_sample_backedge_bounded(rip_before);
                }
            };

            // Canonicalize lazy flags at the batched retirement boundary so
            // snapshots and private emulator state are invariant to whether
            // the final instruction ran natively or in the interpreter.
            self.materialize_flags();
            Ok(RetirementRun { retired, stop })
        }
    }
}
