//! System-register access and the translation configuration derived from it

use crate::aarch32::execute::fp_traps::ENABLES;
use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::execute::math::{FPCR_NEP, mask_fpsr};
use crate::aarch64::execute::tags::TAG_BLOCK_SIZE;
use crate::aarch64::memory::mmu::{MmuConfig, TranslationGranule};
use crate::aarch64::sysregs::HSTR_EL2;
use rax_model_arm::aarch64::control::sctlr;
use rax_model_arm::common::cpu::{ArmCpu, ArmError, CpuExit};
use rax_model_arm::common::features::ArmFeatures;
use rax_model_arm::common::sysreg::Aarch64SysRegEncoding;

impl AArch64Cpu {
    pub(crate) fn has_uao_ext(&self) -> bool {
        ((self.sysregs.id_aa64mmfr2_el1 >> 4) & 0xF) != 0
    }

    pub(crate) fn has_pan_ext(&self) -> bool {
        ((self.sysregs.id_aa64mmfr1_el1 >> 20) & 0xF) != 0
    }

    /// Whether the CPU has FEAT_AFP, the alternate handling of floating point.
    pub(crate) fn has_alternate_fp(&self) -> bool {
        ((self.sysregs.id_aa64mmfr1_el1 >> 44) & 0xF) != 0
    }

    /// Give the CPU FEAT_AFP, which none of the feature sets has:
    /// `ID_AA64MMFR1_EL1.AFP` reads as 1, and `FPCR` holds `FIZ`, `AH` and `NEP`.
    /// Call it before the CPU runs, because compiled code depends on the feature.
    pub fn enable_alternate_fp(&mut self) {
        self.sysregs.id_aa64mmfr1_el1 = self.sysregs.id_aa64mmfr1_el1 & !(0xF << 44) | (1 << 44);
    }

    /// FPCR as the instructions of the current mode follow it. Streaming mode ignores
    /// NEP and the enable bits of the exceptions, because no CPU has FEAT_SME_FA64
    /// (`IsMerging`, `FPProcessException`; shared pseudocode of 2025-12).
    pub(in crate::aarch64) fn effective_fpcr(&self) -> u32 {
        if self.is_streaming() {
            self.fpcr & !(FPCR_NEP | ENABLES)
        } else {
            self.fpcr
        }
    }

    // =========================================================================
    // System Register Access
    // =========================================================================

    /// Read system register.
    pub(crate) fn read_sysreg(&self, encoding: Aarch64SysRegEncoding) -> Result<u64, ArmError> {
        if self.current_el < 2
            && (encoding == Aarch64SysRegEncoding::new(3, 4, 14, 0, 3) || encoding == HSTR_EL2)
        {
            return Err(ArmError::InvalidExceptionLevel(self.current_el));
        }
        // A trusted process personality can provide its kernel's user cycle
        // counter. This grants only this read; PMU controls and writes retain
        // their normal checks. Default/full-system CPUs have no such binding.
        if self.current_el == 0
            && encoding == Aarch64SysRegEncoding::new(3, 3, 9, 13, 0)
            && let Some(read) = self.el0_cycle_counter
        {
            return Ok(read(self.cycle_count));
        }
        if self.current_el == 0 && !Self::sysreg_read_allowed_at_el0(encoding) {
            return Err(ArmError::InvalidExceptionLevel(0));
        }

        // Handle special cases first
        match (
            encoding.op0,
            encoding.op1,
            encoding.crn,
            encoding.crm,
            encoding.op2,
        ) {
            (3, 4, 5, 3, 0) => {
                if self.current_el < 2 {
                    return Err(ArmError::InvalidExceptionLevel(self.current_el));
                }
                return Ok(self.read_aarch32_fpexc());
            }
            // GMID_EL1, which reads as zero without FEAT_MTE2
            (3, 1, 0, 0, 4)
                if self
                    .config
                    .features
                    .intersects(ArmFeatures::MTE2 | ArmFeatures::MTE3) =>
            {
                return Ok(TAG_BLOCK_SIZE);
            }
            // NZCV
            (3, 3, 4, 2, 0) => {
                return Ok((self.nzcv as u64) << 28);
            }
            // DAIF
            (3, 3, 4, 2, 1) => {
                return Ok((self.daif as u64) << 6);
            }
            // DIT
            (3, 3, 4, 2, 5) => {
                return Ok(if self.dit { 1 << 24 } else { 0 });
            }
            // SSBS
            (3, 3, 4, 2, 6) => {
                return Ok(if self.ssbs { 1 << 12 } else { 0 });
            }
            // TCO
            (3, 3, 4, 2, 7) => {
                return Ok(if self.tco { 1 << 25 } else { 0 });
            }
            // CurrentEL
            (3, 0, 4, 2, 2) => {
                return Ok((self.current_el as u64) << 2);
            }
            // SPSel
            (3, 0, 4, 2, 0) => {
                return Ok(self.sp_sel as u64);
            }
            // SP_EL0
            (3, 0, 4, 1, 0) => {
                return Ok(self.sp_el[0]);
            }
            // SP_EL1
            (3, 4, 4, 1, 0) => {
                return Ok(self.sp_el[1]);
            }
            // SP_EL2
            (3, 6, 4, 1, 0) => {
                return Ok(self.sp_el[2]);
            }
            // FPCR
            (3, 3, 4, 4, 0) => {
                return Ok(u64::from(self.fpcr_value()));
            }
            // FPSR
            (3, 3, 4, 4, 1) => {
                return Ok(mask_fpsr(self.fpsr) as u64);
            }
            _ => {}
        }

        // GICv3 CPU interface (ICC_*)
        if let Some(value) = self.read_icc(encoding) {
            return Ok(value);
        }

        // Unallocated registers in the ID/cache-info space (op0=3, crn=0:
        // ID_*, AIDR, CCSIDR, ...) and the debug ID space (op0=2, crn=0:
        // MDCCSR, DBGDTR, ...) are RAZ by architecture; a booting kernel
        // reads the whole block.
        if (encoding.op0 == 3 || encoding.op0 == 2) && encoding.crn == 0 {
            return Ok(self.sysregs.read(encoding, self.current_el).unwrap_or(0));
        }

        // Read from sysregs
        self.sysregs
            .read(encoding, self.current_el)
            .ok_or_else(|| ArmError::Unimplemented(format!("System register {}", encoding)))
    }

    /// Read a GICv3 CPU interface (ICC_*) register. Returns None when the
    /// encoding is not an implemented ICC register.
    pub(crate) fn read_icc(&self, encoding: Aarch64SysRegEncoding) -> Option<u64> {
        let gic = self.gic.as_ref()?;
        let enc = (
            encoding.op0,
            encoding.op1,
            encoding.crn,
            encoding.crm,
            encoding.op2,
        );
        let mut gic = gic.lock().ok()?;
        let value = match enc {
            // ICC_PMR_EL1
            (3, 0, 4, 6, 0) => gic.cpu(self.gic_cpu_id)?.priority_mask as u64,
            // ICC_IAR0_EL1 / ICC_IAR1_EL1 (read acknowledges that group).
            (3, 0, 12, 8, 0) => gic.acknowledge_group(self.gic_cpu_id, 0) as u64,
            (3, 0, 12, 12, 0) => gic.acknowledge_group(self.gic_cpu_id, 1) as u64,
            // ICC_HPPIR0_EL1 / ICC_HPPIR1_EL1
            (3, 0, 12, 8, 2) => gic.highest_pending_in_group(self.gic_cpu_id, 0) as u64,
            (3, 0, 12, 12, 2) => gic.highest_pending_in_group(self.gic_cpu_id, 1) as u64,
            // ICC_BPR0_EL1
            (3, 0, 12, 8, 3) => gic.cpu(self.gic_cpu_id)?.binary_point(0) as u64,
            // ICC_BPR1_EL1
            (3, 0, 12, 12, 3) => gic.cpu(self.gic_cpu_id)?.binary_point(1) as u64,
            // ICC_AP0Rn_EL1 and ICC_AP1Rn_EL1, four 32-bit registers per group.
            (3, 0, 12, 8, n @ 4..=7) => {
                gic.cpu(self.gic_cpu_id)?
                    .active_priority_register(0, usize::from(n - 4)) as u64
            }
            (3, 0, 12, 9, n @ 0..=3) => {
                gic.cpu(self.gic_cpu_id)?
                    .active_priority_register(1, usize::from(n)) as u64
            }
            // ICC_RPR_EL1
            (3, 0, 12, 11, 3) => gic.cpu(self.gic_cpu_id)?.running_priority_register() as u64,
            // ICC_CTLR_EL1: PRIbits=7 (8 priority bits), IDbits=0 (16-bit)
            (3, 0, 12, 12, 4) => {
                let cpu = gic.cpu(self.gic_cpu_id)?;
                (7 << 8) | (1 << 18) | (cpu.eoi_mode as u64) << 1 | cpu.ctlr_el1 & 1
            }
            // ICC_SRE_EL1: system register interface enabled, locked on
            (3, 0, 12, 12, 5) => 0x7,
            // ICC_IGRPEN0_EL1
            (3, 0, 12, 12, 6) => gic.cpu(self.gic_cpu_id)?.igrpen0,
            // ICC_IGRPEN1_EL1
            (3, 0, 12, 12, 7) => gic.cpu(self.gic_cpu_id)?.igrpen1,
            _ => return None,
        };
        Some(value)
    }

    /// Write a GICv3 CPU interface (ICC_*) register. Returns true when the
    /// encoding was handled.
    pub(crate) fn write_icc(&mut self, encoding: Aarch64SysRegEncoding, value: u64) -> bool {
        let Some(gic) = self.gic.as_ref() else {
            return false;
        };
        let enc = (
            encoding.op0,
            encoding.op1,
            encoding.crn,
            encoding.crm,
            encoding.op2,
        );
        let Ok(mut gic) = gic.lock() else {
            return false;
        };
        match enc {
            // ICC_PMR_EL1
            (3, 0, 4, 6, 0) => gic.set_priority_mask(self.gic_cpu_id, value as u8),
            // ICC_EOIR0_EL1 / ICC_EOIR1_EL1
            (3, 0, 12, 8, 1) => gic.end_of_interrupt_group(self.gic_cpu_id, value as u32, 0),
            (3, 0, 12, 12, 1) => gic.end_of_interrupt_group(self.gic_cpu_id, value as u32, 1),
            // ICC_BPR0_EL1
            (3, 0, 12, 8, 3) => gic.set_binary_point(self.gic_cpu_id, 0, value),
            // ICC_BPR1_EL1
            (3, 0, 12, 12, 3) => gic.set_binary_point(self.gic_cpu_id, 1, value),
            // ICC_AP0Rn_EL1 and ICC_AP1Rn_EL1. Bits [63:32] are RES0.
            (3, 0, 12, 8, n @ 4..=7) => gic.write_active_priority_register(
                self.gic_cpu_id,
                0,
                usize::from(n - 4),
                value as u32,
            ),
            (3, 0, 12, 9, n @ 0..=3) => {
                gic.write_active_priority_register(self.gic_cpu_id, 1, usize::from(n), value as u32)
            }
            // ICC_DIR_EL1
            (3, 0, 12, 11, 1) => gic.deactivate(self.gic_cpu_id, value as u32),
            // ICC_SGI1R_EL1 / ICC_ASGI1R_EL1 / ICC_SGI0R_EL1
            (3, 0, 12, 11, 5) | (3, 0, 12, 11, 6) | (3, 0, 12, 11, 7) => {
                // IHI0069H Table12-14: with DS=1 the Secure Group1
                // configuration is treated as Group0. Without EL3 the
                // effective SCR_EL3.NS is 1 (Table4-8).
                let have_el3 = self.pauth_controls().implemented_els & 8 != 0;
                let secure = have_el3 && (self.current_el == 3 || self.is_secure());
                let groups = match enc.4 {
                    5 => {
                        if secure {
                            1
                        } else {
                            3
                        }
                    } // SGI1R
                    6 => {
                        if secure {
                            2
                        } else {
                            1
                        }
                    } // ASGI1R
                    7 => 1, // SGI0R
                    _ => return false,
                };
                gic.raise_sgi_from_groups(self.gic_cpu_id, value, groups)
            }
            // ICC_CTLR_EL1: common binary point and EOImode.
            (3, 0, 12, 12, 4) => gic.set_cpu_control(self.gic_cpu_id, value),
            // ICC_SRE_EL1: WI (system register interface is always on)
            (3, 0, 12, 12, 5) => {}
            // ICC_IGRPEN0_EL1
            (3, 0, 12, 12, 6) => gic.set_group_enable(self.gic_cpu_id, false, value & 1 != 0),
            // ICC_IGRPEN1_EL1
            (3, 0, 12, 12, 7) => gic.set_group_enable(self.gic_cpu_id, true, value & 1 != 0),
            _ => return false,
        }
        true
    }

    /// Write system register.
    pub fn write_sysreg(
        &mut self,
        encoding: Aarch64SysRegEncoding,
        value: u64,
    ) -> Result<(), ArmError> {
        if self.current_el < 2
            && (encoding == Aarch64SysRegEncoding::new(3, 4, 14, 0, 3) || encoding == HSTR_EL2)
        {
            return Err(ArmError::InvalidExceptionLevel(self.current_el));
        }
        if self.current_el == 0 && !Self::sysreg_write_allowed_at_el0(encoding) {
            return Err(ArmError::InvalidExceptionLevel(0));
        }

        // Handle special cases first
        match (
            encoding.op0,
            encoding.op1,
            encoding.crn,
            encoding.crm,
            encoding.op2,
        ) {
            (3, 4, 5, 3, 0) => {
                if self.current_el < 2 {
                    return Err(ArmError::InvalidExceptionLevel(self.current_el));
                }
                self.write_aarch32_fpexc(value);
                return Ok(());
            }
            // NZCV
            (3, 3, 4, 2, 0) => {
                self.nzcv = ((value >> 28) & 0xF) as u8;
                return Ok(());
            }
            // DAIF
            (3, 3, 4, 2, 1) => {
                self.daif = ((value >> 6) & 0xF) as u8;
                return Ok(());
            }
            // DIT
            (3, 3, 4, 2, 5) => {
                self.dit = ((value >> 24) & 1) != 0;
                return Ok(());
            }
            // SSBS
            (3, 3, 4, 2, 6) => {
                self.ssbs = ((value >> 12) & 1) != 0;
                return Ok(());
            }
            // TCO
            (3, 3, 4, 2, 7) => {
                self.tco = ((value >> 25) & 1) != 0;
                return Ok(());
            }
            // SPSel
            (3, 0, 4, 2, 0) => {
                self.sp_sel = (value & 1) != 0;
                return Ok(());
            }
            // SP_EL0
            (3, 0, 4, 1, 0) => {
                self.sp_el[0] = value;
                return Ok(());
            }
            // SP_EL1
            (3, 4, 4, 1, 0) => {
                self.sp_el[1] = value;
                return Ok(());
            }
            // SP_EL2
            (3, 6, 4, 1, 0) => {
                self.sp_el[2] = value;
                return Ok(());
            }
            // FPCR
            (3, 3, 4, 4, 0) => {
                self.set_fpcr_value(value as u32);
                return Ok(());
            }
            // FPSR
            (3, 3, 4, 4, 1) => {
                self.fpsr = mask_fpsr(value as u32);
                return Ok(());
            }
            // HCR/SCR writes can change the effective translation regime.
            (3, 4, 1, 1, 0) => {
                self.sysregs.hcr_el2 = value;
                self.update_mmu_config();
                self.clear_jit_cache();
                return Ok(());
            }
            (3, 6, 1, 1, 0) => {
                self.sysregs.scr_el3 = value;
                self.update_mmu_config();
                self.clear_jit_cache();
                return Ok(());
            }
            // SCTLR_ELx - update MMU config
            (3, 0, 1, 0, 0) | (3, 4, 1, 0, 0) | (3, 6, 1, 0, 0) => {
                let el = encoding.op1 / 2; // 0->EL1, 4->EL2, 6->EL3
                let el = if el == 0 { 1 } else { el };
                self.sysregs.bank_mut(el).sctlr = value;
                self.update_mmu_config();
                self.invalidate_cached_translations();
                return Ok(());
            }
            // TCR_ELx - update MMU config
            (3, 0, 2, 0, 2) | (3, 4, 2, 0, 2) | (3, 6, 2, 0, 2) => {
                let el = encoding.op1 / 2;
                let el = if el == 0 { 1 } else { el };
                self.sysregs.bank_mut(el).tcr = value;
                self.update_mmu_config();
                self.invalidate_cached_translations();
                return Ok(());
            }
            // TTBR0_ELx - update MMU config
            (3, 0, 2, 0, 0) | (3, 4, 2, 0, 0) | (3, 6, 2, 0, 0) => {
                let el = encoding.op1 / 2;
                let el = if el == 0 { 1 } else { el };
                self.sysregs.bank_mut(el).ttbr0 = value;
                self.update_mmu_config();
                return Ok(());
            }
            // TTBR1_EL1 and the FEAT_VHE EL2 host regime.
            (3, 0, 2, 0, 1) | (3, 4, 2, 0, 1) => {
                let el = if encoding.op1 == 0 { 1 } else { 2 };
                self.sysregs.bank_mut(el).ttbr1 = value;
                self.update_mmu_config();
                return Ok(());
            }
            // MAIR_ELx
            (3, 0, 10, 2, 0) | (3, 4, 10, 2, 0) | (3, 6, 10, 2, 0) => {
                let el = encoding.op1 / 2;
                let el = if el == 0 { 1 } else { el };
                self.sysregs.bank_mut(el).mair = value;
                self.update_mmu_config();
                return Ok(());
            }
            _ => {}
        }

        // GICv3 CPU interface (ICC_*)
        if self.write_icc(encoding, value) {
            return Ok(());
        }

        // Write to sysregs
        if self.sysregs.write(encoding, value, self.current_el) {
            Ok(())
        } else {
            Err(ArmError::Unimplemented(format!(
                "System register write {}",
                encoding
            )))
        }
    }

    pub(crate) fn sysreg_read_allowed_at_el0(encoding: Aarch64SysRegEncoding) -> bool {
        matches!(
            (
                encoding.op0,
                encoding.op1,
                encoding.crn,
                encoding.crm,
                encoding.op2,
            ),
            // Architectural EL0 status/control registers. Linux's CPUID ABI
            // is emulated by its personality after the architectural fault.
            (3, 3, 4, 2, 0) // NZCV
                | (3, 3, 4, 2, 5)  // DIT
                | (3, 3, 4, 2, 6)  // SSBS
                | (3, 3, 4, 2, 7)  // TCO
                | (3, 3, 4, 4, 0)  // FPCR
                | (3, 3, 4, 4, 1)  // FPSR
                // EL0-visible debug ID/status registers on Linux.
                | (2, 3, 0, 1, 0)  // S2_3_C0_C1_0
                // EL0-visible cache/timer/thread state.
                | (3, 3, 0, 0, 1)  // CTR_EL0
                | (3, 3, 0, 0, 7)  // DCZID_EL0
                | (3, 3, 13, 0, 2) // TPIDR_EL0
                | (3, 3, 13, 0, 3) // TPIDRRO_EL0
                | (3, 3, 14, 0, 0) // CNTFRQ_EL0
                | (3, 3, 14, 0, 2) // CNTVCT_EL0
                | (3, 3, 14, 0, 6) // CNTVCTSS_EL0
                // Random-number registers are architecturally EL0-readable.
                | (3, 3, 2, 4, 0)  // RNDR
                | (3, 3, 2, 4, 1) // RNDRRS
        )
    }

    pub(crate) fn sysreg_write_allowed_at_el0(encoding: Aarch64SysRegEncoding) -> bool {
        matches!(
            (
                encoding.op0,
                encoding.op1,
                encoding.crn,
                encoding.crm,
                encoding.op2,
            ),
            (3, 3, 4, 2, 0)  // NZCV
                | (3, 3, 4, 2, 5)  // DIT
                | (3, 3, 4, 2, 6)  // SSBS
                | (3, 3, 4, 2, 7)  // TCO
                | (3, 3, 4, 4, 0)  // FPCR
                | (3, 3, 4, 4, 1)  // FPSR
                | (2, 3, 0, 4, 0)  // S2_3_C0_C4_0
                | (3, 3, 13, 0, 2) // TPIDR_EL0
        )
    }

    /// Update MMU configuration from system registers.
    pub(crate) fn update_mmu_config(&mut self) {
        let controls = self.pauth_controls();
        let bank = self.sysregs.bank(controls.regime_el() as u8);
        let sctlr = bank.sctlr;
        let tcr = bank.tcr;
        let ttbr0 = bank.ttbr0;
        let ttbr1 = if controls.two_ranges() { bank.ttbr1 } else { 0 };
        let mair = bank.mair;

        let enabled = (sctlr & sctlr::M) != 0;
        let wxn = (sctlr & sctlr::WXN) != 0;

        let t0sz = (tcr & 0x3F) as u8;
        let t1sz = ((tcr >> 16) & 0x3F) as u8;
        let tg0 = ((tcr >> 14) & 0x3) as u8;
        let tg1 = ((tcr >> 30) & 0x3) as u8;
        // EL1 and EL2 host regimes use IPS[34:32]; single-privilege EL2/EL3
        // regimes use PS[18:16]. The modeled physical profile ends at 48 bits.
        let ps_shift = if controls.two_ranges() { 32 } else { 16 };
        let pa_size = match (tcr >> ps_shift) & 7 {
            0 => 32,
            1 => 36,
            2 => 40,
            3 => 42,
            4 => 44,
            _ => 48,
        };

        let granule0 = TranslationGranule::from_tg0(tg0).unwrap_or(TranslationGranule::Granule4KB);
        let granule1 = TranslationGranule::from_tg1(tg1).unwrap_or(TranslationGranule::Granule4KB);

        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        let before = self.mmu.config().clone();
        self.mmu.set_config(MmuConfig {
            enabled,
            pa_size,
            t0sz,
            t1sz,
            tg0: granule0,
            tg1: granule1,
            ttbr0,
            ttbr1,
            mair,
            wxn,
        });
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        self.jit_translation_changed(&before);
    }

    pub(crate) fn exec_msr_mrs(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let l = (insn >> 21) & 1; // 0 = MSR, 1 = MRS
        let o0 = ((insn >> 19) & 0x1) as u8 + 2;
        let op1 = ((insn >> 16) & 0x7) as u8;
        let crn = ((insn >> 12) & 0xF) as u8;
        let crm = ((insn >> 8) & 0xF) as u8;
        let op2 = ((insn >> 5) & 0x7) as u8;
        let rt = (insn & 0x1F) as u8;

        let encoding = Aarch64SysRegEncoding::new(o0, op1, crn, crm, op2);
        // This architectural ID sub-block has no MSR encodings. Reject before
        // a guest write can enter implementation-defined register storage.
        if l == 0 && o0 == 3 && op1 == 0 && crn == 0 && crm <= 7 {
            return Err(ArmError::UndefinedInstruction(insn));
        }
        self.check_aarch32_fp_id_instruction(insn, encoding, l != 0, rt)?;
        self.check_aarch32_fpexc_instruction(insn)?;
        if rax_model_arm::common::fp_access::is_fp_system_instruction(insn) {
            self.check_fp_access(rax_model_arm::common::fp_access::FpAccessClass::System)?;
        }
        if (o0, op1, crn, crm, op2) == (3, 4, 2, 0, 1)
            && !self.config.features.contains(ArmFeatures::VHE)
        {
            return Err(ArmError::UndefinedInstruction(insn));
        }
        self.check_pauth_key_instruction(insn, encoding, l != 0, rt)?;

        if l != 0 {
            // MRS
            if self.current_el == 0
                && rt != 0
                && matches!(
                    (
                        encoding.op0,
                        encoding.op1,
                        encoding.crn,
                        encoding.crm,
                        encoding.op2
                    ),
                    (2, 3, 0, 1, 0)
                )
            {
                return Err(ArmError::InvalidExceptionLevel(0));
            }
            let value = self.read_sysreg(encoding)?;
            self.set_x(rt, value);
            if matches!(
                (
                    encoding.op0,
                    encoding.op1,
                    encoding.crn,
                    encoding.crm,
                    encoding.op2
                ),
                (3, 3, 2, 4, 0) | (3, 3, 2, 4, 1)
            ) {
                self.set_nzcv(false, value == 0, false, false);
            }
        } else {
            // MSR
            let value = self.get_x(rt);
            self.write_sysreg(encoding, value)?;
        }

        Ok(CpuExit::Continue)
    }
}
