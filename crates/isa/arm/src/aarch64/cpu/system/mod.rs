//! Exception, barrier, and system instruction execution

use crate::aarch64::cpu::*;

use crate::aarch64::exception_return::uses_aarch32;
use crate::aarch64::exceptions::{ExceptionType, SyndromeRegister, vector_offset};

use rax_model_arm::common::cpu::{ArmCpu, ArmError, CpuExit};
use rax_model_arm::common::memory::ArmMemory;
use rax_model_arm::common::sysreg::Aarch64SysRegEncoding;

#[cfg(test)]
mod clrex_tests;

impl AArch64Cpu {
    // =========================================================================
    // Exception Handling
    // =========================================================================

    /// Take an exception.
    pub(crate) fn take_exception(
        &mut self,
        target_el: u8,
        exc_type: ExceptionType,
        syndrome: SyndromeRegister,
    ) -> Result<(), ArmError> {
        if crate::aarch64::exception_return::uses_aarch32(
            self.pauth_controls(),
            self.sysregs.id_aa64pfr0_el1,
            target_el,
        ) == Some(true)
        {
            return self.take_aarch32_exception(target_el, exc_type, syndrome);
        }
        // Build SPSR from current state
        let saved_spsr = self.pstate_bits();
        let from_aarch64 = self.aarch32.is_none();
        self.clear_exclusive_monitor();

        // Save state to target EL. Asynchronous exceptions (IRQ/FIQ) do not
        // report a syndrome; leave ESR untouched for them.
        self.sysregs.bank_mut(target_el).spsr = saved_spsr;
        self.sysregs.bank_mut(target_el).elr = self.pc;
        if !matches!(exc_type, ExceptionType::Irq | ExceptionType::Fiq) {
            self.sysregs.bank_mut(target_el).esr = syndrome.value;
        }

        // Calculate vector offset
        let offset = vector_offset(
            exc_type,
            self.current_el,
            target_el,
            from_aarch64,
            self.sp_sel,
        );

        // Get VBAR
        let vbar = self.sysregs.bank(target_el).vbar;

        // Switch to target EL
        self.current_el = target_el;
        self.aarch32 = None;
        self.sp_sel = true; // Use SP_ELx
        self.daif = 0xF; // Mask all interrupts
        self.uao = false;

        // Clear single-step
        self.ss = false;

        // Clear IL
        self.il = false;

        // Set BTYPE to 0
        self.btype = 0;

        // Branch to handler
        self.pc = vbar.wrapping_add(offset);

        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        self.invalidate_jit_fast_tlb();

        Ok(())
    }

    pub(crate) fn exec_exception_system(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        // Check bits [31:24] to distinguish exception generation from system instructions
        let bits_31_24 = (insn >> 24) & 0xFF;

        if bits_31_24 == 0xD4 {
            // Exception generation: opc (bits 23:21) selects the group and
            // LL (bits 1:0) the target level — SVC/HVC/SMC share opc=000 and
            // differ only in LL.
            let opc = (insn >> 21) & 0x7;
            let op2 = (insn >> 2) & 0x7;
            let ll = insn & 0x3;
            let imm16 = ((insn >> 5) & 0xFFFF) as u16;

            if op2 != 0 {
                return Err(ArmError::UndefinedInstruction(insn));
            }

            return match (opc, ll) {
                (0b000, 0b01) => Ok(CpuExit::Svc(imm16 as u32)),
                (0b000, 0b10) => Ok(CpuExit::Hvc(imm16)),
                (0b000, 0b11) => Ok(CpuExit::Smc(imm16)),
                (0b001, 0b00) => Ok(CpuExit::Breakpoint(imm16 as u32)),
                (0b010, 0b00) | (0b101, 0b01..=0b11) => {
                    // HLT / DCPS1-3: halt into (emulated) debug state.
                    self.halted = true;
                    Ok(CpuExit::Halt)
                }
                _ => Err(ArmError::UndefinedInstruction(insn)),
            };
        }

        // bits [31:22] = 0x354 (1101_0101_00) = system instructions
        // This covers hints, barriers, MSR, MRS, etc.
        let l = (insn >> 21) & 1;
        let op0 = (insn >> 19) & 0x3;

        if l == 0 && op0 == 0 {
            // System instructions with L=0, op0=00 (hints, barriers, MSR imm)
            return self.exec_system(insn);
        }

        // SYS/SYSL (op0=01): cache/TLB maintenance, DC ZVA, AT
        if op0 == 1 {
            return self.exec_sys_insn(insn, l == 1);
        }

        if l == 1 && op0 == 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        // MSR/MRS (system register access)
        // L=0: MSR (write), L=1: MRS (read)
        // op0 = 10 or 11 for different register categories
        if op0 != 0 || l == 1 {
            return self.exec_msr_mrs(insn);
        }

        Err(ArmError::UndefinedInstruction(insn))
    }

    /// Execute SYS/SYSL (op0=01): DC/IC/TLBI/AT space. Maintenance operations
    /// are mostly no-ops for this memory model, but VA-based operations still
    /// perform their architecturally-visible memory fault checks.
    pub(crate) fn exec_sys_insn(&mut self, insn: u32, is_read: bool) -> Result<CpuExit, ArmError> {
        let op1 = ((insn >> 16) & 0x7) as u8;
        let crn = ((insn >> 12) & 0xF) as u8;
        let crm = ((insn >> 8) & 0xF) as u8;
        let op2 = ((insn >> 5) & 0x7) as u8;
        let rt = (insn & 0x1F) as u8;

        let el0_sys_access = !is_read
            && op1 == 3
            && crn == 7
            && (matches!((crm, op2), (4, 1 | 3 | 4) | (5 | 11, 1))
                || (matches!(crm, 10 | 12 | 13 | 14) && matches!(op2, 1 | 3 | 5)));
        if self.current_el == 0 && !el0_sys_access {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        if is_read {
            // SYSL: nothing implemented reads back state
            if rt != 31 {
                self.set_x(rt, 0);
            }
            return Ok(CpuExit::Continue);
        }

        // DC ZVA / DC GZVA: zero a block of memory at X[rt]. Allocation tags
        // are not modeled, so the tag-generation side of GZVA is ignored.
        if (op1, crn, crm) == (3, 7, 4) && matches!(op2, 1 | 4) {
            let block = 4usize << (self.sysregs.dczid_el0 & 0xF);
            let va = self.get_x(rt) & !(block as u64 - 1);
            for off in (0..block as u64).step_by(8) {
                self.mem_write_u64(va + off, 0)?;
            }
            return Ok(CpuExit::Continue);
        }

        // AT S1E1R/S1E1W/S1E0R/S1E0W: stage-1 address translation probe;
        // result lands in PAR_EL1.
        if (op1, crn, crm) == (0, 7, 8) && op2 < 4 {
            // The EL1&0 regime's top-byte-ignore applies, as to a data access.
            let va = self.effective_data_address(self.get_x(rt), 1);
            let privileged = op2 < 2;
            let is_write = op2 & 1 != 0;
            let par = match self.mmu.translate(
                va,
                self.memory.as_ref(),
                is_write,
                false,
                privileged,
                self.current_el,
            ) {
                // F=0, PA in bits 51:12, outer/inner WB cacheable attrs.
                Ok(desc) => (desc.pa & 0x000F_FFFF_FFFF_F000) | (0xFFu64 << 56),
                // F=1, fault status in bits 6:1.
                Err(fault) => {
                    let fsc = fsc_for_fault(translation_fault_type_of(&fault), fault.level) as u64;
                    1 | (fsc << 1)
                }
            };
            let enc = Aarch64SysRegEncoding::new(3, 0, 7, 4, 0); // PAR_EL1
            let _ = self.sysregs.write(enc, par, self.current_el);
            return Ok(CpuExit::Continue);
        }

        // DC GVA and DC CVA*/CGD* VA operations: cache/tag side effects are not
        // modeled, but the VA operand can still fault before the operation retires.
        if op1 == 3
            && crn == 7
            && (matches!((crm, op2), (4, 3))
                || (matches!(crm, 10 | 12 | 13 | 14) && matches!(op2, 1 | 3 | 5)))
        {
            let _ = self.mem_read_u8(self.get_x(rt))?;
            return Ok(CpuExit::Continue);
        }

        // TLBI (CRn == 8) invalidates cached fast-TLB translations; IC (CRn == 7,
        // CRm == 1 | 5) may synchronize self-modified instructions. In SMP clusters
        // broadcast the epoch bump and kick peer PEs out of any active JIT loop.
        if crn == 8 {
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "aarch64", target_arch = "x86_64")
            ))]
            self.invalidate_jit_fast_tlb();
            if let Some(ref coherency) = self.cluster_coherency {
                coherency.broadcast_tlbi(self.gic_cpu_id);
            }
        } else if crn == 7 && matches!(crm, 1 | 5) {
            // `IC IVAU` (op1=3, CRn=7, CRm=5, op2=1) targets a single VA page
            // in X[rt]; avoid nuking the entire kernel JIT cache on unrelated
            // pages (e.g. initramfs/file page cache invalidations).
            let ic_ivau_page = (op1 == 3 && crm == 5 && op2 == 1).then(|| self.get_x(rt) & !0xFFF);
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "aarch64", target_arch = "x86_64")
            ))]
            {
                match ic_ivau_page {
                    Some(page) => {
                        let eff = self.effective_data_address(page, self.current_el) & !0xFFF;
                        if self.jit.code_pages.contains(&page) || self.jit.code_pages.contains(&eff)
                        {
                            self.jit.smc_dirty = true;
                            self.invalidate_jit_fast_tlb();
                        }
                    }
                    None => {
                        self.jit.smc_dirty = true;
                        self.invalidate_jit_fast_tlb();
                    }
                }
            }
            if let Some(ref coherency) = self.cluster_coherency {
                coherency.broadcast_ic(self.gic_cpu_id, ic_ivau_page);
            }
        }

        // Everything else (DC/IC/TLBI/...) is a no-op: there are no caches,
        // and translations are walked on every access.
        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_system(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let crn = ((insn >> 12) & 0xF) as u8;
        let op1 = ((insn >> 16) & 0x7) as u8;
        let crm = ((insn >> 8) & 0xF) as u8;
        let op2 = ((insn >> 5) & 0x7) as u8;
        let rt = (insn & 0x1F) as u8;

        if crn == 4 {
            if rt != 31 {
                return Err(ArmError::UndefinedInstruction(insn));
            }
            // PSTATE space: MSR (immediate) writes of PSTATE fields (CRm
            // carries the immediate) plus the FEAT_FlagM flag-format ops.
            // Kernels lean on DAIFSet/DAIFClr for interrupt masking, so these
            // must not fall through as hints.
            if self.current_el == 0
                && !((op1 == 0 && op2 <= 0b010)
                    || (op1 == 3 && matches!(op2, 0b001 | 0b010 | 0b100)))
            {
                return Err(ArmError::UndefinedInstruction(insn));
            }
            let imm = ((insn >> 8) & 0xF) as u8;
            match (op1, op2) {
                // CFINV
                (0, 0b000) => {
                    let c = self.get_c();
                    self.set_nzcv(self.get_n(), self.get_z(), !c, self.get_v());
                }
                // XAFLAG
                (0, 0b001) => {
                    let (z, c) = (self.get_z(), self.get_c());
                    self.set_nzcv(!c && !z, z && c, c || z, !c && z);
                }
                // AXFLAG
                (0, 0b010) => {
                    let (z, c, v) = (self.get_z(), self.get_c(), self.get_v());
                    self.set_nzcv(false, z || v, c && !v, false);
                }
                // UAO
                (0, 0b011) => {
                    if self.current_el == 0 || !self.has_uao_ext() {
                        return Err(ArmError::UndefinedInstruction(insn));
                    }
                    self.uao = imm & 1 != 0;
                }
                // PAN
                (0, 0b100) => {
                    if self.current_el == 0 || !self.has_pan_ext() {
                        return Err(ArmError::UndefinedInstruction(insn));
                    }
                    self.pan = imm & 1 != 0;
                }
                // SPSel
                (0, 0b101) => self.sp_sel = imm & 1 != 0,
                // SSBS
                (3, 0b001) => self.ssbs = imm & 1 != 0,
                // DIT
                (3, 0b010) => self.dit = imm & 1 != 0,
                // TCO
                (3, 0b100) => self.tco = imm & 1 != 0,
                // DAIFSet
                (3, 0b110) => self.daif |= imm,
                // DAIFClr
                (3, 0b111) => self.daif &= !imm,
                // Unallocated PSTATE ops behave as NOPs here (lenient, like
                // the pre-existing fall-through).
                _ => {}
            }
            return Ok(CpuExit::Continue);
        }

        if crn == 1 && op1 == 3 && crm == 0 && matches!(op2, 0b000 | 0b001) {
            // WFET/WFIT timed wait hints. Timing is not modeled; a zero or
            // expired timeout retires without changing architectural state.
            return Ok(CpuExit::Continue);
        }

        if crn == 2 && op1 == 3 {
            if rt != 31 {
                return Err(ArmError::UndefinedInstruction(insn));
            }
            let immediate = ((crm << 3) | op2) as u8;
            if matches!(immediate, 7 | 8 | 10 | 12 | 14 | 24..=31) {
                return self.exec_pauth_hint(immediate);
            }
            // Hints: HINT #imm7 where imm7 = CRm:op2. Only CRm=0 carries the
            // classic NOP/YIELD/WFE/WFI/SEV/SEVL group; higher CRm values are
            // BTI landing pads and implementation hints. PAuth aliases were
            // handled above, including their feature-disabled NOP behavior.
            if crm != 0 {
                return Ok(CpuExit::Continue);
            }
            match op2 {
                0b000 => Ok(CpuExit::Continue), // NOP
                0b001 => {
                    std::hint::spin_loop();
                    Ok(CpuExit::Continue) // YIELD
                }
                0b010 | 0b011 => self.execute_wait_hint(op2 == 0b010, true),
                0b100 => {
                    // Publish the platform fanout before the local architectural effect.
                    self.memory.send_event()?;
                    self.set_event();
                    Ok(CpuExit::Continue)
                }
                0b101 => {
                    // SEVL
                    self.set_event();
                    Ok(CpuExit::Continue)
                }
                _ => Ok(CpuExit::Continue),
            }
        } else if crn == 3 && op1 == 3 {
            if rt != 31 {
                return Err(ArmError::UndefinedInstruction(insn));
            }
            match op2 {
                0b010 => {
                    // CLREX invalidates this PE's local exclusive reservation.
                    self.memory.clear_exclusive();
                    Ok(CpuExit::Continue)
                }
                0b100 => {
                    let kind = match crm & 0b11 {
                        0b01 => rax_model_arm::common::memory::BarrierKind::Load,
                        0b10 => rax_model_arm::common::memory::BarrierKind::Store,
                        _ => rax_model_arm::common::memory::BarrierKind::FullSystem,
                    };
                    self.memory.data_barrier(kind);
                    Ok(CpuExit::Continue) // DSB
                }
                0b101 => {
                    let kind = match crm & 0b11 {
                        0b01 => rax_model_arm::common::memory::BarrierKind::Load,
                        0b10 => rax_model_arm::common::memory::BarrierKind::Store,
                        _ => rax_model_arm::common::memory::BarrierKind::FullSystem,
                    };
                    self.memory.data_barrier(kind);
                    Ok(CpuExit::Continue) // DMB
                }
                0b110 => {
                    self.memory.instruction_barrier();
                    Ok(CpuExit::Continue) // ISB
                }
                0b111 if crm == 0 => {
                    self.memory
                        .data_barrier(rax_model_arm::common::memory::BarrierKind::FullSystem);
                    Ok(CpuExit::Continue) // SB
                }
                0b001 if matches!(crm, 0b0010 | 0b0110 | 0b1010 | 0b1110) => {
                    self.memory
                        .data_barrier(rax_model_arm::common::memory::BarrierKind::FullSystem);
                    Ok(CpuExit::Continue) // DSB nXS
                }
                _ => Err(ArmError::UndefinedInstruction(insn)),
            }
        } else {
            Err(ArmError::UndefinedInstruction(insn))
        }
    }

    pub(super) fn execute_wait_hint(
        &mut self,
        event: bool,
        honor_wait_controls: bool,
    ) -> Result<CpuExit, ArmError> {
        let ready = if event {
            self.take_event()
        } else {
            // A pending interrupt can complete WFI even when PSTATE masks it.
            honor_wait_controls && self.pending_interrupts(true)?.any()
        };
        if ready {
            // Retain WFI's scheduler boundary without entering wait state.
            return Ok(if event {
                CpuExit::Continue
            } else {
                CpuExit::Wfi
            });
        }
        if honor_wait_controls {
            self.check_wait_trap(event)?;
        }
        if event {
            self.wfe = true;
            Ok(CpuExit::Wfe)
        } else {
            self.wfi = true;
            Ok(CpuExit::Wfi)
        }
    }

    fn check_wait_trap(&self, event: bool) -> Result<(), ArmError> {
        if self.current_el == 3 {
            return Ok(());
        }
        // Arm AArch64_CheckForWFxTrap. EL0 uses the SCTLR of its effective
        // translation regime. The ordinary EL3 trap follows EL1 and EL2.
        let (sctlr_bit, hcr_bit, scr_bit) = if event { (18, 14, 13) } else { (16, 13, 12) };
        let controls = self.pauth_controls();
        let regime_el = controls.regime_el();
        let el2_enabled = controls.el2_enabled();
        let local_trap = self.current_el == 0 && controls.sctlr[regime_el] & (1 << sctlr_bit) == 0;
        let target_el = if local_trap {
            if el2_enabled && controls.hcr_el2 & (1 << 27) != 0 {
                2
            } else {
                1
            }
        } else if self.current_el < 2
            && el2_enabled
            && regime_el != 2
            && controls.hcr_el2 & (1 << hcr_bit) != 0
        {
            2
        } else if controls.implemented_els & (1 << 3) != 0 && controls.scr_el3 & (1 << scr_bit) != 0
        {
            3
        } else {
            return Ok(());
        };
        if self.aarch32.is_some() && local_trap {
            let pfr0 = self.sysregs.id_aa64pfr0_el1;
            if uses_aarch32(controls, pfr0, 1) == Some(true)
                && uses_aarch32(controls, pfr0, target_el) == Some(true)
            {
                // SCTLR.nTW* in an AArch32 EL1 regime takes UNDEF,
                // including a general exception routed to AArch32 Hyp.
                return Err(ArmError::ArchitecturalException {
                    ec: 0,
                    iss: 0,
                    target_el: Some(target_el),
                });
            }
        }
        // Use CV=0 for Thumb. A32 hints that passed their predicate can
        // report COND=0xe, the same value used by A64 hints.
        let condition = if self.aarch32.is_some_and(|state| state.t) {
            0
        } else {
            0x1e0_0000
        };
        Err(ArmError::ArchitecturalException {
            ec: 1,
            iss: condition | u32::from(event),
            target_el: Some(target_el),
        })
    }

    /// Take a synchronous exception with the given syndrome (and FAR, for
    /// aborts).
    pub(crate) fn enter_sync_exception(
        &mut self,
        syndrome: SyndromeRegister,
        far: Option<u64>,
    ) -> Result<(), ArmError> {
        let target = self.pauth_controls().local_exception_target();
        if let Some(addr) = far {
            self.sysregs.bank_mut(target).far = addr;
        }
        self.take_exception(target, ExceptionType::Synchronous, syndrome)
    }

    /// Drain a pending SMC invalidation: evict every cached region (and hot
    /// counters + code-page set). Whole-cache eviction is coarse but correct and
    /// SMC is rare; heads re-promote from the modified bytes. Called at the top
    /// of `step_system`, never mid-region.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(crate) fn jit_drain_smc(&mut self) {
        if self.jit.smc_dirty {
            self.jit.cache.clear();
            self.jit.hot.clear();
            self.jit.multi_cache.clear();
            self.jit.multi_hot.clear();
            self.jit.ineligible.clear();
            self.jit.code_pages.clear();
            self.jit.fast_tlb.invalidate_all();
            self.jit.mmu_gen = self.jit.mmu_gen.wrapping_add(1).max(1);
            self.jit.smc_dirty = false;
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
            {
                self.jit.slices = Default::default();
            }
        }
    }
}
