//! System stepping, fault delivery, timers and JIT entry points.
use super::*;

pub(super) enum SystemPreparation {
    Ready,
    Exit(CpuExit),
    Interrupt(super::interrupt_delivery::InterruptDelivery),
}

impl AArch64Cpu {
    /// Cycles the counter advances per emulated instruction.
    pub(super) const TIMER_TICKS_PER_INSN: u64 = 16;

    /// Execute one instruction with full system semantics.
    pub fn step_system(&mut self) -> Result<CpuExit, ArmError> {
        self.step_system_policy(false, true)
    }

    /// Retain IRQ, timer and system-call semantics but expose instruction
    /// errors to an embedding caller at the faulting PC for diagnosis/retry.
    pub fn step_system_with_fault_exit(&mut self) -> Result<CpuExit, ArmError> {
        self.step_system_policy(true, true)
    }

    /// One interpreter instruction attempt, even when a cached region is hot.
    pub(crate) fn step_system_interpreted(
        &mut self,
        fault_exit: bool,
    ) -> Result<CpuExit, ArmError> {
        self.step_system_policy(fault_exit, false)
    }

    /// Test alias for the public instruction-sized native system entry.
    #[cfg(test)]
    pub(crate) fn step_system_bounded(&mut self, fault_exit: bool) -> Result<CpuExit, ArmError> {
        self.step_system_policy(fault_exit, true)
    }

    fn step_system_policy(
        &mut self,
        fault_exit: bool,
        allow_native: bool,
    ) -> Result<CpuExit, ArmError> {
        // Native entry already advanced this attempt's time before producing
        // the event. A resumed interpreter must neither re-execute it nor
        // advance time/poll IRQs ahead of its synchronous completion.
        if let Some(error) = self.execution.native_fault.take() {
            return if fault_exit {
                Err(error)
            } else {
                self.deliver_fault(error)
            };
        }
        let preparation = self.prepare_system_instruction()?;
        self.finish_system_preparation(preparation, fault_exit, allow_native)
    }

    pub(super) fn prepare_system_instruction(&mut self) -> Result<SystemPreparation, ArmError> {
        // Drain any pending self-modifying-code invalidation before consulting
        // the region cache (never mid-region — writes during a run defer here).
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        self.jit_drain_smc();
        self.tick_system(Self::TIMER_TICKS_PER_INSN)?;

        if self.halted {
            return Ok(SystemPreparation::Exit(CpuExit::Halt));
        }

        let interrupt = self.pending_interrupts(true)?;
        let deliverable = interrupt.deliverable(self);

        // A pending event completes the previous WFE. Without one, retain the
        // existing single-yield spurious-wakeup policy. Atomic consumption must
        // not erase a signal arriving after the test.
        if self.wfe {
            self.wfe = false;
            if !self.take_event() && deliverable.is_none() {
                return Ok(SystemPreparation::Exit(CpuExit::Wfe));
            }
        }

        if self.wfi {
            if interrupt.any() {
                self.wfi = false;
            } else {
                // Idle: skip the counter ahead to the next timer deadline so
                // a sleeping guest doesn't burn host time waiting for ticks.
                self.fast_forward_timers()?;
                return Ok(SystemPreparation::Exit(CpuExit::Wfi));
            }
        }

        if let Some(delivery) = deliverable {
            return Ok(SystemPreparation::Interrupt(delivery));
        }
        Ok(SystemPreparation::Ready)
    }

    pub(super) fn finish_system_preparation(
        &mut self,
        preparation: SystemPreparation,
        fault_exit: bool,
        allow_native: bool,
    ) -> Result<CpuExit, ArmError> {
        match preparation {
            SystemPreparation::Ready => {}
            SystemPreparation::Exit(exit) => return Ok(exit),
            SystemPreparation::Interrupt(delivery) => {
                delivery.enter(self)?;
                return Ok(CpuExit::Continue);
            }
        }
        if allow_native {
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "aarch64", target_arch = "x86_64")
            ))]
            if self.jit_step_bounded() {
                return if let Some(error) = self.execution.native_fault.take() {
                    if fault_exit {
                        Err(error)
                    } else {
                        self.deliver_fault(error)
                    }
                } else {
                    Ok(CpuExit::Continue)
                };
            }
        }

        self.pc_ring[self.pc_ring_idx] = self.pc;
        self.pc_ring_idx = (self.pc_ring_idx + 1) % self.pc_ring.len();

        match self.execute_instruction(true) {
            Ok(CpuExit::Undefined(instruction)) => {
                let error = ArmError::UndefinedInstruction(instruction);
                if fault_exit {
                    Err(error)
                } else {
                    self.deliver_fault(error)
                }
            }
            Ok(CpuExit::Svc(imm)) => {
                // PC already points past the SVC: that is the preferred
                // return address.
                let syndrome = if self.aarch32.is_some() {
                    SyndromeRegister {
                        value: (0x11 << 26)
                            | (u64::from(self.last_instruction_size == 4) << 25)
                            | u64::from(imm & 0xffff),
                    }
                } else {
                    SyndromeRegister::svc(imm as u16)
                };
                self.enter_sync_exception(syndrome, None)?;
                Ok(CpuExit::Continue)
            }
            Ok(CpuExit::Breakpoint(imm)) if !self.breakpoints.contains(&self.pc) => {
                // Guest BRK instruction (not a host debugger breakpoint):
                // the preferred return address is the BRK itself.
                self.pc = self.pc.wrapping_sub(4);
                self.enter_sync_exception(SyndromeRegister::brk(imm as u16), None)?;
                Ok(CpuExit::Continue)
            }
            Ok(exit) => Ok(exit),
            Err(err) if fault_exit => Err(err),
            Err(err) => self.deliver_fault(err),
        }
    }

    /// Advance the generic timer and mirror its output lines into GIC PPIs
    /// (27 = virtual timer, 30 = non-secure physical timer).
    pub(crate) fn tick_system(&mut self, cycles: u64) -> Result<(), ArmError> {
        if let Some(counter) = &self.system_counter {
            self.sysregs.cntpct_el0 = counter.ticks();
            self.sysregs.tick_timers(0); // Recompute this PE's virtual offset.
        } else {
            self.sysregs.tick_timers(cycles);
        }

        let levels = (
            self.sysregs.cntv_interrupt_pending(),
            self.sysregs.cntp_interrupt_pending(),
        );
        if levels != self.timer_levels {
            if let Some(ref gic) = self.gic {
                let mut gic = gic.lock().map_err(|_| {
                    ArmError::Configuration("GIC lock poisoned while polling timers".into())
                })?;
                if levels.0 != self.timer_levels.0 {
                    gic.set_ppi_level(self.gic_cpu_id, 27, levels.0);
                }
                if levels.1 != self.timer_levels.1 {
                    gic.set_ppi_level(self.gic_cpu_id, 30, levels.1);
                }
            }
            self.timer_levels = levels;
        }
        Ok(())
    }

    /// During WFI, jump the counter to the nearest armed timer deadline (or
    /// nudge it forward when no timer is armed).
    pub(crate) fn fast_forward_timers(&mut self) -> Result<(), ArmError> {
        if self.system_counter.is_some() {
            // A waiting PE cannot advance the common clock ahead of its peers.
            // Wall time progresses independently; Retired keeps its explicit
            // zero-retirement freeze until the VM defines an idle policy.
            return Ok(());
        }
        let cntpct = self.sysregs.cntpct_el0;
        let cntvoff = self.sysregs.cntvoff_el2;
        let mut target: Option<u64> = None;

        // CNTP deadline in physical-counter terms.
        if self.sysregs.cntp_ctl_el0 & 0x3 == 0x1 && self.sysregs.cntp_cval_el0 > cntpct {
            target = Some(self.sysregs.cntp_cval_el0);
        }
        // CNTV deadline converted to physical-counter terms.
        if self.sysregs.cntv_ctl_el0 & 0x3 == 0x1 {
            let phys = self.sysregs.cntv_cval_el0.wrapping_add(cntvoff);
            if phys > cntpct {
                target = Some(target.map_or(phys, |t| t.min(phys)));
            }
        }

        let jump = match target {
            Some(t) => t.saturating_sub(cntpct),
            // No armed timer: advance ~1ms of counter time per idle pass.
            None => self.sysregs.cntfrq_el0 / 1000,
        };
        self.tick_system(jump)
    }

    /// Take an IRQ exception now.
    pub(crate) fn take_irq(&mut self) -> Result<(), ArmError> {
        let target = exception_target_el(
            ExceptionType::Irq,
            self.current_el,
            self.sysregs.hcr_el2,
            self.sysregs.scr_el3,
        );
        self.take_exception(target, ExceptionType::Irq, SyndromeRegister::new())
    }

    /// Convert an execution error into the corresponding guest exception.
    /// PC has been restored to the faulting instruction by
    /// `execute_instruction`.
    pub(crate) fn deliver_fault(&mut self, err: ArmError) -> Result<CpuExit, ArmError> {
        use crate::isa::arm::common::cpu::AccessType;

        // Boot debugging: surface the first faults (and any fault storm).
        self.fault_log_budget = self.fault_log_budget.saturating_sub(1);
        if self.fault_log_budget > 0 {
            tracing::debug!(
                pc = format!("{:#x}", self.pc),
                el = self.current_el,
                insns = self.insn_count,
                err = ?err,
                level = self.last_fault_level.load(std::sync::atomic::Ordering::Relaxed),
                sctlr = format!("{:#x}", self.sysregs.el1.sctlr),
                tcr = format!("{:#x}", self.sysregs.el1.tcr),
                ttbr0 = format!("{:#x}", self.sysregs.el1.ttbr0),
                ttbr1 = format!("{:#x}", self.sysregs.el1.ttbr1),
                "guest fault"
            );
        }

        match err {
            ArmError::ArchitecturalException { ec, iss, target_el } => {
                let syndrome = SyndromeRegister {
                    value: (u64::from(ec) << 26)
                        | (u64::from(
                            self.aarch32.is_none() || ec == 0x0e || self.last_instruction_size == 4,
                        ) << 25)
                        | u64::from(iss & 0x1ffffff),
                };
                if let Some(el) = target_el {
                    self.take_exception(el, ExceptionType::Synchronous, syndrome)?;
                } else {
                    self.enter_sync_exception(syndrome, None)?;
                }
                Ok(CpuExit::Continue)
            }
            ArmError::MemoryError(info) => {
                if info.fault_type == MemoryFaultType::SpAlignment {
                    let controls = self.pauth_controls();
                    let target = if self.current_el < 2
                        && controls.el2_enabled()
                        && controls.hcr_el2 & (1 << 27) != 0
                    {
                        2
                    } else {
                        self.current_el.max(1)
                    };
                    self.take_exception(
                        target,
                        ExceptionType::Synchronous,
                        SyndromeRegister::sp_alignment(),
                    )?;
                    return Ok(CpuExit::Continue);
                }
                let level = self
                    .last_fault_level
                    .load(std::sync::atomic::Ordering::Relaxed);
                let fsc = fsc_for_fault(info.fault_type, level);
                let target = self.abort_target_el(&info);
                let from_lower = self.current_el < target;
                let syndrome = if info.access == AccessType::InstructionFetch {
                    SyndromeRegister::instruction_abort(from_lower, fsc, false)
                } else {
                    SyndromeRegister::data_abort(
                        from_lower,
                        fsc,
                        info.access == AccessType::Write || info.access == AccessType::Atomic,
                        false, // cm
                        false, // s1ptw
                        false, // isv
                        0,     // sas
                        false, // sse
                        0,     // srt
                        false, // sf
                        false, // ar
                        false, // vncr
                        false, // fnv
                        false, // ea
                        0,     // set
                    )
                };
                if !self.record_aarch32_abort(target, &info, level)? {
                    self.sysregs.bank_mut(target).far = info.address;
                }
                self.take_exception(target, ExceptionType::Synchronous, syndrome)?;
                Ok(CpuExit::Continue)
            }
            ArmError::UndefinedInstruction(_) | ArmError::InvalidExceptionLevel(_) => {
                let mut syndrome = SyndromeRegister::unknown();
                if self.aarch32.is_some() && self.last_instruction_size == 2 {
                    syndrome.value &= !(1 << 25);
                }
                self.enter_sync_exception(syndrome, None)?;
                Ok(CpuExit::Continue)
            }
            ArmError::Unimplemented(what) => {
                // Trap-on-unknown: report it once at debug level, then let
                // the guest's undef handler decide.
                tracing::debug!(what, pc = format!("{:#x}", self.pc), "UNDEF injection");
                let mut syndrome = SyndromeRegister::unknown();
                if self.aarch32.is_some() && self.last_instruction_size == 2 {
                    syndrome.value &= !(1 << 25);
                }
                self.enter_sync_exception(syndrome, None)?;
                Ok(CpuExit::Continue)
            }
            other => Err(other),
        }
    }

    /// Note a guest write at `va` (called from the memory-store path). If it
    /// lands in a page covered by a cached region, flag the cache stale so the
    /// next `step_system` drains it (self-modifying-code correctness). The
    /// fast `is_empty()` guard keeps the common no-JIT-code-pages case cheap.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(crate) fn jit_note_write(&mut self, va: u64) {
        if !self.jit.code_pages.is_empty() {
            let eff_page = self.effective_data_address(va, self.current_el) & !0xFFF;
            if self.jit.code_pages.contains(&(va & !0xFFF))
                || self.jit.code_pages.contains(&eff_page)
            {
                self.jit.smc_dirty = true;
            }
        }
    }

    /// Cache-key discriminator: TTBR0 frame, EL, MMU enable, FPEN, SP policy
    /// and effective data/system FP permission. Denied cold-cache memos cannot
    /// suppress promotion after CPTR or host-control permissions are enabled.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(crate) fn jit_mode_tag(&self) -> JitModeTag {
        let fp = self.fp_access_controls();
        let translation_and_controls = (self.sysregs.el1.ttbr0 & !0xFFF)
            | (self.current_el as u64)
            | (((self.sysregs.el1.sctlr & 1) as u64) << 2)
            | (((self.sysregs.el1.cpacr >> 20) & 0x3) << 3)
            | ((self.sp_alignment_enabled() as u64) << 5)
            | (u64::from(
                fp.fault(crate::isa::arm::common::fp_access::FpAccessClass::Data)
                    .is_some(),
            ) << 6)
            | (u64::from(
                fp.fault(crate::isa::arm::common::fp_access::FpAccessClass::System)
                    .is_some(),
            ) << 7)
            | (u64::from(
                fp.fault(crate::isa::arm::common::fp_access::FpAccessClass::Sve)
                    .is_some(),
            ) << 8);
        JitModeTag {
            translation_and_controls,
            features: self.fp_profile_key(),
            bounded: false,
            memory_enabled: self.execution.mem,
        }
    }

    /// Read up to `max` bytes of guest instruction stream from `entry`, stopping
    /// at the first unmapped word (fault-free; tolerates a short mapped tail).
    #[cfg(all(
        test,
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(crate) fn jit_read_window(&self, entry: u64, max: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(max);
        let mut a = entry;
        while bytes.len() + 4 <= max {
            match self.read_instruction_word(a) {
                Ok(w) => {
                    bytes.extend_from_slice(&w.to_le_bytes());
                    a = a.wrapping_add(4);
                }
                Err(_) => break,
            }
        }
        bytes
    }

    /// Marshal live architectural state into the native register file.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(crate) fn jit_marshal_to(&self) -> crate::smir::lower::runtime::Aarch64GuestRegs {
        self.jit_marshal_with_fp(true)
    }

    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(super) fn jit_marshal_with_fp(
        &self,
        include_fp: bool,
    ) -> crate::smir::lower::runtime::Aarch64GuestRegs {
        let mut gr = crate::smir::lower::runtime::Aarch64GuestRegs::default();
        gr.load_fn = rax_a64_mem_load as usize as u64;
        gr.store_fn = rax_a64_mem_store as usize as u64;
        gr.vec_load_fn = rax_a64_vec_load as usize as u64;
        gr.vec_store_fn = rax_a64_vec_store as usize as u64;
        gr.atomic_rmw_fn = rax_a64_atomic_rmw as usize as u64;
        gr.cas_fn = rax_a64_cas as usize as u64;
        gr.cas_pair_fn = rax_a64_cas_pair as usize as u64;
        gr.fp_op_fn = crate::smir::lower::runtime::aarch64_x86_fp_helper as usize as u64;
        gr.simd_op_fn = crate::smir::lower::runtime::aarch64_x86_simd_helper as usize as u64;
        for i in 0..NUM_GPRS {
            gr.x[i] = self.x[i];
        }
        gr.sp = self.current_sp();
        gr.pc = self.pc; // fallback resume PC; a native-exit stub overwrites it
        gr.nzcv = ((self.nzcv as u64) & 0xF) << 28; // u8 [N,Z,C,V] -> PSTATE 31:28
        if include_fp {
            gr.fpcr = mask_fpcr(self.fpcr) as u64;
            gr.fpsr = mask_fpsr(self.fpsr) as u64;
            for i in 0..NUM_SIMD_REGS {
                gr.v[2 * i] = self.v[i] as u64;
                gr.v[2 * i + 1] = (self.v[i] >> 64) as u64;
            }
        }
        gr
    }

    /// Marshal the native register file back, resuming at the recorded PC.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(crate) fn jit_marshal_from(&mut self, gr: &crate::smir::lower::runtime::Aarch64GuestRegs) {
        self.jit_publish_with_fp(gr, true);
    }

    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(super) fn jit_publish_with_fp(
        &mut self,
        gr: &crate::smir::lower::runtime::Aarch64GuestRegs,
        include_fp: bool,
    ) {
        for i in 0..NUM_GPRS {
            self.x[i] = gr.x[i];
        }
        self.set_current_sp(gr.sp);
        self.nzcv = ((gr.nzcv >> 28) & 0xF) as u8;
        if include_fp {
            self.fpcr = mask_fpcr(gr.fpcr as u32);
            self.fpsr = mask_fpsr(gr.fpsr as u32);
            for i in 0..NUM_SIMD_REGS {
                self.v[i] = (gr.v[2 * i] as u128) | ((gr.v[2 * i + 1] as u128) << 64);
            }
        }
        self.pc = gr.pc;
    }

    /// Fast-path lookup: a runnable compiled region at `pc` in the current mode.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(crate) fn jit_lookup(&self, pc: u64) -> Option<std::sync::Arc<JitRegion>> {
        if self.execution.disabled || self.aarch32.is_some() {
            return None;
        }
        let mt = self.jit_mode_tag();
        match self.jit.cache.get(&(pc, mt)) {
            Some(Some(r))
                if r.fp_access.permitted(self.fp_access_controls())
                    && self.config.features.contains(r.fp_features) =>
            {
                Some(r.clone())
            }
            _ => None,
        }
    }
}

#[cfg(test)]
#[path = "system_step_tests.rs"]
mod tests;
