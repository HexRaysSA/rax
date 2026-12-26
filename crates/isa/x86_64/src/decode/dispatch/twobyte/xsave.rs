//! XSAVE-family state-area transfers for the direct x86-64 interpreter.

use crate::cpu::{FpuState, InsnContext, X86_64Vcpu};
use crate::mxcsr_value_is_valid;
use rax_contracts::VcpuExit;
use rax_core::error::Result;

const CR0_EM: u64 = 1 << 2;
const XSAVE_COMPACTED_FORMAT: u64 = 1 << 63;
const XSAVE_EXTENDED_COMPONENTS: [u8; 6] = [2, 5, 6, 7, 9, 19];

/// Offsets of the extended components in the standard format (CPUID leaf 0xD).
const XSAVE_STANDARD_OFFSETS: [(u8, u64); 6] = [
    (2, 576),
    (5, 1088),
    (6, 1152),
    (7, 1664),
    (9, 2688),
    (19, 960),
];

/// Header-derived selection and the already-validated MXCSR value. This is
/// private to the direct two-byte dispatcher, not a snapshot representation.
pub(super) struct XsaveRestore {
    requested: u64,
    present: u64,
    pub(super) compacted: bool,
    format: u64,
    mxcsr: Option<u32>,
    /// Whether the x87 pointers in the area have 64 bits.
    wide_pointers: bool,
}

impl X86_64Vcpu {
    /// Raise #NM or #GP(0) for an FXSAVE or FXRSTOR that cannot access its
    /// area at `addr` (Intel SDM Vol. 2A). Returns whether it can proceed.
    pub(super) fn check_fxsave_area(&mut self, addr: u64) -> Result<bool> {
        if !self.require_cr0_ts_clear_for_nm()? {
            return Ok(false);
        }
        if self.sregs.cr0 & CR0_EM != 0 {
            self.inject_exception(7, None)?;
            return Ok(false);
        }
        if addr & 0xF != 0 {
            self.inject_exception(13, Some(0))?;
            return Ok(false);
        }
        Ok(true)
    }

    /// Store the x87 instruction and data pointers in the legacy region at
    /// `area_addr`. Without REX.W the region holds 32-bit offsets, and the
    /// segment selectors behind them are zero (Intel SDM Vol. 1 §10.5.1).
    pub(super) fn save_x87_pointers(&mut self, area_addr: u64, wide: bool) -> Result<()> {
        let mask = if wide { u64::MAX } else { u32::MAX.into() };
        self.write_mem64(area_addr + 8, self.fpu.instr_ptr & mask)?;
        self.write_mem64(area_addr + 16, self.fpu.data_ptr & mask)
    }

    /// Load the x87 pointers in the format of [`Self::save_x87_pointers`].
    pub(super) fn restore_x87_pointers(&mut self, area_addr: u64, wide: bool) -> Result<()> {
        let mask = if wide { u64::MAX } else { u32::MAX.into() };
        self.fpu.instr_ptr = self.read_mem64(area_addr + 8)? & mask;
        self.fpu.data_ptr = self.read_mem64(area_addr + 16)? & mask;
        Ok(())
    }

    fn xsave_requested_feature_bitmap(&self) -> u64 {
        ((self.regs.rax & 0xFFFF_FFFF) | ((self.regs.rdx & 0xFFFF_FFFF) << 32)) & self.xcr0
    }

    /// XINUSE of the implemented components: a component is in use when its
    /// state differs from its initial configuration (Intel SDM Vol. 1 §13.6).
    /// MXCSR does not count for the SSE component.
    pub(super) fn xsave_components_in_use(&self) -> u64 {
        let fpu = &self.fpu;
        let regs = &self.regs;
        let x87 = (fpu.control_word, fpu.status_word, fpu.tag_word) != (0x037F, 0, 0xFFFF)
            || (fpu.instr_ptr, fpu.data_ptr, fpu.last_opcode) != (0, 0, 0);
        let extended_registers = (16..32).any(|index| self.get_reg(index, 8) != 0);
        [
            (0, x87),
            (1, regs.xmm[..16].iter().flatten().any(|&lane| lane != 0)),
            (2, regs.ymm_high.iter().flatten().any(|&lane| lane != 0)),
            (5, regs.k.iter().any(|&mask| mask != 0)),
            (6, regs.zmm_high.iter().flatten().any(|&lane| lane != 0)),
            (7, regs.zmm_ext.iter().flatten().any(|&lane| lane != 0)),
            (9, self.pkru != 0),
            (19, extended_registers),
        ]
        .into_iter()
        .filter(|&(_, in_use)| in_use)
        .fold(0, |components, (index, _)| components | 1 << index)
    }

    /// Check the XSAVE header before reading the selected MXCSR, and validate
    /// that value before restoring any component. Intel SDM 086 Vol. 1
    /// §§13.8.1, 13.8.2, and 13.12 distinguish the two MXCSR selection rules.
    ///
    /// CR4.OSXSAVE and CR0.TS are checked by the owning instruction dispatcher;
    /// XRSTORS additionally checks CPL before calling this helper. IA32_XSS is
    /// fixed to zero in the implemented MSR profile, so XCR0 is the enabled
    /// component bitmap for both XRSTOR and XRSTORS.
    pub(super) fn prepare_xsave_restore(
        &mut self,
        addr: u64,
        supervisor: bool,
        wide_pointers: bool,
    ) -> Result<Option<XsaveRestore>> {
        if addr & 0x3F != 0 {
            // The SDM permits #GP in place of #AC for this alignment check.
            self.inject_exception(13, Some(0))?;
            return Ok(None);
        }
        let xcomp_bv = self.read_mem64(addr + 520)?;
        let present = self.read_mem64(addr + 512)?;
        let compacted = xcomp_bv & XSAVE_COMPACTED_FORMAT != 0;
        let format = xcomp_bv & !XSAVE_COMPACTED_FORMAT;
        let malformed = if compacted {
            // XSTATE_BV is a subset of the full XCOMP_BV, including bit 63.
            // Only the component-enable comparison excludes the format bit.
            format & !self.xcr0 != 0 || present & !xcomp_bv != 0
        } else {
            present & !self.xcr0 != 0 || xcomp_bv != 0
        };
        if malformed || (supervisor && !compacted) {
            self.inject_exception(13, Some(0))?;
            return Ok(None);
        }
        // Standard XRSTOR checks header bytes 23:8, but not bytes 63:24.
        // Compacted XRSTOR(S) requires every header byte 63:16 to be zero.
        let reserved = self.read_bytes(addr + 528, if compacted { 48 } else { 8 })?;
        if reserved.iter().any(|byte| *byte != 0) {
            self.inject_exception(13, Some(0))?;
            return Ok(None);
        }

        let requested = self.xsave_requested_feature_bitmap();
        let mxcsr = if compacted {
            if requested & 2 == 0 {
                None
            } else if present & 2 == 0 {
                Some(0x1F80)
            } else {
                Some(self.read_mem32(addr + 24)?)
            }
        } else if requested & 6 != 0 {
            // Standard XRSTOR loads MXCSR for SSE OR AVX, regardless of
            // XSTATE_BV, including an SSE request that initializes XMM state.
            Some(self.read_mem32(addr + 24)?)
        } else {
            None
        };
        if mxcsr.is_some_and(|value| !mxcsr_value_is_valid(value)) {
            self.inject_exception(13, Some(0))?;
            return Ok(None);
        }
        Ok(Some(XsaveRestore {
            requested,
            present,
            compacted,
            format,
            mxcsr,
            wide_pointers,
        }))
    }

    fn xsave_extended_component_size(component: u8) -> u64 {
        match component {
            2 => 256,
            5 => 64,
            6 => 512,
            7 => 1024,
            9 => 8,
            19 => 128,
            _ => unreachable!("XSAVE component is filtered by XSAVE_EXTENDED_COMPONENTS"),
        }
    }

    fn save_xsave_x87_component(&mut self, area_addr: u64, wide_pointers: bool) -> Result<()> {
        self.write_mem16(area_addr, self.fpu.control_word)?;
        self.write_mem16(area_addr + 2, self.fpu.status_word)?;
        let mut abtw = 0u8;
        for i in 0..8 {
            if (self.fpu.tag_word >> (i * 2)) & 3 != 3 {
                abtw |= 1 << i;
            }
        }
        self.mmu.write_u8(area_addr + 4, abtw, &self.sregs)?;
        self.write_mem16(area_addr + 6, self.fpu.last_opcode)?;
        self.save_x87_pointers(area_addr, wide_pointers)?;
        for i in 0..8 {
            let bytes = self.fpu.get_st_raw(i as u8);
            self.write_bytes(area_addr + 32 + (i as u64) * 16, &bytes)?;
        }
        Ok(())
    }

    fn save_xsave_sse_component(&mut self, area_addr: u64) -> Result<()> {
        self.write_mem32(area_addr + 24, self.mxcsr)?;
        self.write_mem32(area_addr + 28, 0xFFFF)?;
        for i in 0..16 {
            self.write_mem64(area_addr + 160 + (i as u64) * 16, self.regs.xmm[i][0])?;
            self.write_mem64(area_addr + 160 + (i as u64) * 16 + 8, self.regs.xmm[i][1])?;
        }
        Ok(())
    }

    fn save_xsave_extended_component(&mut self, component: u8, component_addr: u64) -> Result<()> {
        match component {
            2 => {
                for i in 0..16 {
                    self.write_mem64(component_addr + (i as u64) * 16, self.regs.ymm_high[i][0])?;
                    self.write_mem64(
                        component_addr + (i as u64) * 16 + 8,
                        self.regs.ymm_high[i][1],
                    )?;
                }
            }
            5 => {
                for i in 0..8 {
                    self.write_mem64(component_addr + (i as u64) * 8, self.regs.k[i])?;
                }
            }
            6 => {
                for i in 0..16 {
                    for lane in 0..4 {
                        self.write_mem64(
                            component_addr + (i as u64) * 32 + (lane as u64) * 8,
                            self.regs.zmm_high[i][lane],
                        )?;
                    }
                }
            }
            7 => {
                for i in 0..16 {
                    for lane in 0..8 {
                        self.write_mem64(
                            component_addr + (i as u64) * 64 + (lane as u64) * 8,
                            self.regs.zmm_ext[i][lane],
                        )?;
                    }
                }
            }
            9 => self.write_mem64(component_addr, u64::from(self.pkru))?,
            19 => {
                for i in 0..16 {
                    self.write_mem64(
                        component_addr + (i as u64) * 8,
                        self.get_reg(16 + i as u8, 8),
                    )?;
                }
            }
            _ => unreachable!("XSAVE component is filtered by XSAVE_EXTENDED_COMPONENTS"),
        }
        Ok(())
    }

    /// XSAVE and XSAVEOPT: the standard format (Intel SDM Vol. 1 §§13.7, 13.9).
    /// XSTATE_BV receives XINUSE for the requested components and keeps its
    /// other bits, and nothing else of the header is written. XSAVEOPT writes
    /// only the components in use.
    pub(super) fn save_xsave_standard(
        &mut self,
        addr: u64,
        optimized: bool,
        wide_pointers: bool,
    ) -> Result<()> {
        let rfbm = self.xsave_requested_feature_bitmap();
        let in_use = self.xsave_components_in_use();
        let saved = if optimized { rfbm & in_use } else { rfbm };
        let previous = self.read_mem64(addr + 512)?;

        if saved & 0x1 != 0 {
            self.save_xsave_x87_component(addr, wide_pointers)?;
        }
        if rfbm & 0x6 != 0 {
            self.write_mem32(addr + 24, self.mxcsr)?;
            self.write_mem32(addr + 28, 0xFFFF)?;
        }
        if saved & 0x2 != 0 {
            self.save_xsave_sse_component(addr)?;
        }
        for (component, offset) in XSAVE_STANDARD_OFFSETS {
            if saved & (1u64 << component) != 0 {
                self.save_xsave_extended_component(component, addr + offset)?;
            }
        }
        self.write_mem64(addr + 512, (previous & !rfbm) | (rfbm & in_use))
    }

    pub(super) fn execute_xsave_compacted(
        &mut self,
        ctx: &mut InsnContext,
    ) -> Result<Option<VcpuExit>> {
        let (_, _, is_memory, addr, _) = self.decode_modrm(ctx)?;
        if !is_memory {
            return self.inject_undefined_instruction();
        }

        // Intel SDM Vol. 1 §13.10: only components in use are written, and the
        // SSE component counts as in use for a nondefault MXCSR.
        let rfbm = self.xsave_requested_feature_bitmap();
        let mut xstate_bv = rfbm & self.xsave_components_in_use();
        if self.mxcsr != 0x1F80 {
            xstate_bv |= rfbm & 0x2;
        }

        if xstate_bv & 0x1 != 0 {
            self.save_xsave_x87_component(addr, ctx.any_rex_w())?;
        }
        if xstate_bv & 0x2 != 0 {
            self.save_xsave_sse_component(addr)?;
        }

        let mut next_component_addr = addr + 576;
        for component in XSAVE_EXTENDED_COMPONENTS {
            if xstate_bv & (1u64 << component) != 0 {
                self.save_xsave_extended_component(component, next_component_addr)?;
            }
            if rfbm & (1u64 << component) != 0 {
                next_component_addr += Self::xsave_extended_component_size(component);
            }
        }

        self.write_mem64(addr + 512, xstate_bv)?;
        self.write_mem64(addr + 520, XSAVE_COMPACTED_FORMAT | rfbm)?;
        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    fn restore_xsave_x87_component(&mut self, area_addr: u64, wide_pointers: bool) -> Result<()> {
        self.fpu.control_word = self.read_mem16(area_addr)?;
        self.fpu.status_word = self.read_mem16(area_addr + 2)?;
        self.fpu.top = ((self.fpu.status_word >> 11) & 7) as u8;
        let abtw = self.mmu.read_u8(area_addr + 4, &self.sregs)?;
        self.fpu.last_opcode = self.read_mem16(area_addr + 6)? & FpuState::OPCODE_BITS;
        self.restore_x87_pointers(area_addr, wide_pointers)?;
        for i in 0..8 {
            let bytes = self.read_bytes(area_addr + 32 + (i as u64) * 16, 10)?;
            // Stack order.
            let idx = self.fpu.st_index(i as u8);
            self.fpu.st[idx].copy_from_slice(&bytes);
        }
        // Full tags from the abridged word and the loaded registers.
        self.fpu.restore_abridged_tag_word(abtw);
        Ok(())
    }

    fn restore_xsave_xmm_component(&mut self, area_addr: u64) -> Result<()> {
        for i in 0..16 {
            self.regs.xmm[i][0] = self.read_mem64(area_addr + 160 + (i as u64) * 16)?;
            self.regs.xmm[i][1] = self.read_mem64(area_addr + 160 + (i as u64) * 16 + 8)?;
        }
        Ok(())
    }

    fn restore_xsave_extended_component(
        &mut self,
        component: u8,
        component_addr: u64,
    ) -> Result<()> {
        match component {
            2 => {
                for i in 0..16 {
                    self.regs.ymm_high[i][0] = self.read_mem64(component_addr + (i as u64) * 16)?;
                    self.regs.ymm_high[i][1] =
                        self.read_mem64(component_addr + (i as u64) * 16 + 8)?;
                }
            }
            5 => {
                for i in 0..8 {
                    self.regs.k[i] = self.read_mem64(component_addr + (i as u64) * 8)?;
                }
            }
            6 => {
                for i in 0..16 {
                    for lane in 0..4 {
                        self.regs.zmm_high[i][lane] =
                            self.read_mem64(component_addr + (i as u64) * 32 + (lane as u64) * 8)?;
                    }
                }
            }
            7 => {
                for i in 0..16 {
                    for lane in 0..8 {
                        self.regs.zmm_ext[i][lane] =
                            self.read_mem64(component_addr + (i as u64) * 64 + (lane as u64) * 8)?;
                    }
                }
            }
            9 => self.pkru = self.read_mem32(component_addr)?,
            19 => {
                for i in 0..16 {
                    let value = self.read_mem64(component_addr + (i as u64) * 8)?;
                    self.set_reg(16 + i as u8, value, 8);
                }
            }
            _ => unreachable!("XSAVE component is filtered by XSAVE_EXTENDED_COMPONENTS"),
        }
        Ok(())
    }

    fn init_xsave_component(&mut self, component: u8) {
        match component {
            0 => self.fpu.init(),
            1 => {
                self.mxcsr = 0x1F80;
                for i in 0..16 {
                    self.regs.xmm[i] = [0, 0];
                }
            }
            2 => {
                for i in 0..16 {
                    self.regs.ymm_high[i] = [0, 0];
                }
            }
            5 => self.regs.k = [0; 8],
            6 => self.regs.zmm_high = [[0; 4]; 16],
            7 => self.regs.zmm_ext = [[0; 8]; 16],
            9 => self.pkru = 0,
            19 => {
                for i in 0..16 {
                    self.set_reg(16 + i as u8, 0, 8);
                }
            }
            _ => {}
        }
    }

    /// Restore or initialize the requested x87 and SSE state, which both
    /// formats keep in the legacy region. The validated MXCSR does not depend
    /// on XSTATE_BV and is written last.
    fn restore_xsave_legacy_region(&mut self, addr: u64, restore: &XsaveRestore) -> Result<()> {
        if restore.requested & 1 != 0 {
            if restore.present & 1 != 0 {
                self.restore_xsave_x87_component(addr, restore.wide_pointers)?;
            } else {
                self.init_xsave_component(0);
            }
        }
        if restore.requested & 2 != 0 {
            if restore.present & 2 != 0 {
                self.restore_xsave_xmm_component(addr)?;
            } else {
                self.init_xsave_component(1);
            }
        }
        if let Some(mxcsr) = restore.mxcsr {
            self.mxcsr = mxcsr;
        }
        Ok(())
    }

    fn restore_or_init_xsave_component(
        &mut self,
        component: u8,
        component_addr: u64,
        restore: &XsaveRestore,
    ) -> Result<()> {
        let bit = 1u64 << component;
        if restore.requested & bit == 0 {
            return Ok(());
        }
        if restore.present & bit != 0 {
            return self.restore_xsave_extended_component(component, component_addr);
        }
        self.init_xsave_component(component);
        Ok(())
    }

    pub(super) fn restore_xsave_standard_area(
        &mut self,
        addr: u64,
        restore: XsaveRestore,
    ) -> Result<()> {
        self.restore_xsave_legacy_region(addr, &restore)?;
        for (component, offset) in XSAVE_STANDARD_OFFSETS {
            self.restore_or_init_xsave_component(component, addr + offset, &restore)?;
        }
        Ok(())
    }

    /// The header check has established that XSTATE_BV is a subset of
    /// XCOMP_BV, so a component without space in the area is never present.
    pub(super) fn restore_xsave_compacted_area(
        &mut self,
        addr: u64,
        restore: XsaveRestore,
    ) -> Result<()> {
        self.restore_xsave_legacy_region(addr, &restore)?;
        let mut next_component_addr = addr + 576;
        for component in XSAVE_EXTENDED_COMPONENTS {
            self.restore_or_init_xsave_component(component, next_component_addr, &restore)?;
            if restore.format & (1u64 << component) != 0 {
                next_component_addr += Self::xsave_extended_component_size(component);
            }
        }
        Ok(())
    }

    pub(super) fn execute_xrstors(&mut self, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
        let (_, _, is_memory, addr, _) = self.decode_modrm(ctx)?;
        if !is_memory {
            return self.inject_undefined_instruction();
        }

        // Real mode has effective CPL0; VM86 has effective CPL3 independently
        // of CS.RPL. SDM 086 Vol. 1 §13.12 checks privilege before the header.
        if self.sregs.cr0 & 1 != 0
            && (self.regs.rflags & (1 << 17) != 0 || self.sregs.cs.selector & 3 != 0)
        {
            self.inject_exception(13, Some(0))?;
            return Ok(None);
        }
        let Some(restore) = self.prepare_xsave_restore(addr, true, ctx.any_rex_w())? else {
            return Ok(None);
        };
        self.restore_xsave_compacted_area(addr, restore)?;
        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }
}
