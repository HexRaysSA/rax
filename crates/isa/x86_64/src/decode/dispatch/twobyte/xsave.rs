//! XSAVE-family state-area transfers for the direct x86-64 interpreter.

use crate::cpu::{FpuState, InsnContext, X86_64Vcpu};
use crate::memory::AccessType;
use crate::mxcsr_value_is_valid;
use rax_contracts::VcpuExit;
use rax_core::error::Result;

const CR0_EM: u64 = 1 << 2;
const XSAVE_COMPACTED_FORMAT: u64 = 1 << 63;
const XSAVE_EXTENDED_COMPONENTS: [u8; 6] = [2, 5, 6, 7, XSAVE_PKRU_COMPONENT, 19];
const XSAVE_PKRU_COMPONENT: u8 = 9;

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
    compacted: bool,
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

    /// Raise #GP(0) for an XSAVE area at `addr` that is not aligned to 64 bytes.
    /// The SDM permits #GP in place of #AC. Returns whether the instruction can
    /// proceed.
    pub(super) fn check_xsave_area(&mut self, addr: u64) -> Result<bool> {
        if addr & 0x3F != 0 {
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
        self.write_area(area_addr, 8, self.fpu.instr_ptr & mask)?;
        self.write_area(area_addr, 16, self.fpu.data_ptr & mask)
    }

    /// Load the x87 pointers in the format of [`Self::save_x87_pointers`].
    pub(super) fn restore_x87_pointers(&mut self, area_addr: u64, wide: bool) -> Result<()> {
        let mask = if wide { u64::MAX } else { u32::MAX.into() };
        self.fpu.instr_ptr = self.read_area(area_addr, 8)? & mask;
        self.fpu.data_ptr = self.read_area(area_addr, 16)? & mask;
        Ok(())
    }

    /// Read the quadword `offset` bytes behind `area_addr`. The area wraps at the
    /// end of the linear address space.
    #[inline]
    pub(super) fn read_area(&mut self, area_addr: u64, offset: u64) -> Result<u64> {
        self.read_mem64(self.segment_linear(area_addr, offset))
    }

    /// Write the quadword `offset` bytes behind `area_addr`, as
    /// [`Self::read_area`] reads it.
    #[inline]
    pub(super) fn write_area(&mut self, area_addr: u64, offset: u64, value: u64) -> Result<()> {
        self.write_mem64(self.segment_linear(area_addr, offset), value)
    }

    /// Store the x87 environment and registers in the first 160 bytes of the
    /// legacy region at `area_addr`, without the MXCSR fields.
    pub(super) fn save_x87_area(&mut self, area_addr: u64, wide_pointers: bool) -> Result<()> {
        self.write_mem16(area_addr, self.fpu.control_word)?;
        self.write_mem16(self.segment_linear(area_addr, 2), self.fpu.status_word)?;
        let mut abridged_tags = 0u8;
        for i in 0..8 {
            if (self.fpu.tag_word >> (i * 2)) & 3 != 3 {
                abridged_tags |= 1 << i;
            }
        }
        let tags_addr = self.segment_linear(area_addr, 4);
        self.mmu.write_u8(tags_addr, abridged_tags, &self.sregs)?;
        self.write_mem16(self.segment_linear(area_addr, 6), self.fpu.last_opcode)?;
        self.save_x87_pointers(area_addr, wide_pointers)?;
        for i in 0..8 {
            let bytes = self.fpu.get_st_raw(i as u8);
            self.write_bytes(self.segment_linear(area_addr, 32 + i * 16), &bytes)?;
        }
        Ok(())
    }

    /// Load the state that [`Self::save_x87_area`] stores.
    pub(super) fn restore_x87_area(&mut self, area_addr: u64, wide_pointers: bool) -> Result<()> {
        self.fpu.control_word = self.read_mem16(area_addr)?;
        self.fpu.status_word = self.read_mem16(self.segment_linear(area_addr, 2))?;
        self.fpu.top = ((self.fpu.status_word >> 11) & 7) as u8;
        let tags_addr = self.segment_linear(area_addr, 4);
        let abridged_tags = self.mmu.read_u8(tags_addr, &self.sregs)?;
        let opcode = self.read_mem16(self.segment_linear(area_addr, 6))?;
        self.fpu.last_opcode = opcode & FpuState::OPCODE_BITS;
        self.restore_x87_pointers(area_addr, wide_pointers)?;
        for i in 0..8 {
            let bytes = self.read_bytes(self.segment_linear(area_addr, 32 + i * 16), 10)?;
            // Stack order.
            let index = self.fpu.st_index(i as u8);
            self.fpu.st[index].copy_from_slice(&bytes);
        }
        // Full tags from the abridged word and the loaded registers.
        self.fpu.restore_abridged_tag_word(abridged_tags);
        Ok(())
    }

    /// Store MXCSR and its mask in the legacy region at `area_addr`.
    pub(super) fn save_mxcsr_area(&mut self, area_addr: u64) -> Result<()> {
        self.write_mem32(self.segment_linear(area_addr, 24), self.mxcsr)?;
        self.write_mem32(self.segment_linear(area_addr, 28), 0xFFFF)
    }

    fn xsave_requested_feature_bitmap(&self) -> u64 {
        ((self.regs.rax & 0xFFFF_FFFF) | ((self.regs.rdx & 0xFFFF_FFFF) << 32)) & self.xcr0
    }

    /// Number of XMM, YMM and ZMM registers that the instructions transfer.
    ///
    /// Outside 64-bit mode they neither use the upper eight and ZMM16 to ZMM31
    /// nor the locations of these in memory (Intel SDM Vol. 1 §§10.5.1.2,
    /// 13.13). R16 to R31 have no such rule (Intel APX specification 7.0,
    /// §3.1.4.1.2).
    pub(super) fn transferred_vector_registers(&self) -> usize {
        if self.sregs.cs.l { 16 } else { 8 }
    }

    /// XINUSE of the implemented components: a component is in use when its
    /// state differs from its initial configuration (Intel SDM Vol. 1 §13.6).
    /// MXCSR does not count for the SSE component.
    pub(super) fn xsave_components_in_use(&self) -> u64 {
        let fpu = &self.fpu;
        let regs = &self.regs;
        let registers = self.transferred_vector_registers();
        let x87 = (fpu.control_word, fpu.status_word, fpu.tag_word) != (0x037F, 0, 0xFFFF)
            || (fpu.instr_ptr, fpu.data_ptr, fpu.last_opcode) != (0, 0, 0);
        let extended_registers = (16..32).any(|index| self.get_reg(index, 8) != 0);
        // Without an early exit, the host compares several lanes at once.
        let is_nonzero = |lanes: &[u64]| lanes.iter().fold(0, |all, &lane| all | lane) != 0;
        [
            (0, x87),
            (1, is_nonzero(regs.xmm[..registers].as_flattened())),
            (2, is_nonzero(regs.ymm_high[..registers].as_flattened())),
            (5, is_nonzero(&regs.k)),
            (6, is_nonzero(regs.zmm_high[..registers].as_flattened())),
            (
                7,
                self.sregs.cs.l && is_nonzero(regs.zmm_ext.as_flattened()),
            ),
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
        if !self.check_xsave_area(addr)? {
            return Ok(None);
        }
        let xcomp_bv = self.read_area(addr, 520)?;
        let present = self.read_area(addr, 512)?;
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
        let reserved_addr = self.segment_linear(addr, 528);
        let reserved = self.read_bytes(reserved_addr, if compacted { 48 } else { 8 })?;
        if reserved.iter().any(|byte| *byte != 0) {
            self.inject_exception(13, Some(0))?;
            return Ok(None);
        }

        let requested = self.xsave_requested_feature_bitmap();
        let mxcsr_addr = self.segment_linear(addr, 24);
        let mxcsr = if compacted {
            if requested & 2 == 0 {
                None
            } else if present & 2 == 0 {
                Some(0x1F80)
            } else {
                Some(self.read_mem32(mxcsr_addr)?)
            }
        } else if requested & 6 != 0 {
            // Standard XRSTOR loads MXCSR for SSE OR AVX, regardless of
            // XSTATE_BV, including an SSE request that initializes XMM state.
            Some(self.read_mem32(mxcsr_addr)?)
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

    /// Store the XMM registers in the legacy region at `area_addr`.
    pub(super) fn save_xmm_area(&mut self, area_addr: u64) -> Result<()> {
        let registers = self.regs.xmm;
        let registers = &registers[..self.transferred_vector_registers()];
        self.write_quadwords(
            self.segment_linear(area_addr, 160),
            registers.as_flattened(),
        )
    }

    fn save_xsave_sse_component(&mut self, area_addr: u64) -> Result<()> {
        self.save_mxcsr_area(area_addr)?;
        self.save_xmm_area(area_addr)
    }

    fn save_xsave_extended_component(&mut self, component: u8, component_addr: u64) -> Result<()> {
        let registers = self.transferred_vector_registers();
        match component {
            2 => {
                let upper = self.regs.ymm_high;
                self.write_quadwords(component_addr, upper[..registers].as_flattened())
            }
            5 => {
                let masks = self.regs.k;
                self.write_quadwords(component_addr, &masks)
            }
            6 => {
                let upper = self.regs.zmm_high;
                self.write_quadwords(component_addr, upper[..registers].as_flattened())
            }
            7 if !self.sregs.cs.l => Ok(()),
            7 => {
                let upper = self.regs.zmm_ext;
                self.write_quadwords(component_addr, upper.as_flattened())
            }
            9 => self.write_mem64(component_addr, u64::from(self.pkru)),
            19 => {
                let mut values = [0; 16];
                for (index, value) in (16..).zip(&mut values) {
                    *value = self.get_reg(index, 8);
                }
                self.write_quadwords(component_addr, &values)
            }
            _ => unreachable!("XSAVE component is filtered by XSAVE_EXTENDED_COMPONENTS"),
        }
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
        let previous = self.read_area(addr, 512)?;

        // A page fault leaves the area unchanged.
        if saved & 0x1 != 0 {
            self.check_area_is_writable(addr, 0, 160)?;
        }
        if rfbm & 0x6 != 0 {
            self.check_area_is_writable(addr, 24, 8)?;
        }
        if saved & 0x2 != 0 {
            self.check_area_is_writable(addr, 160, 256)?;
        }
        self.check_area_is_writable(addr, 512, 8)?;
        for (component, offset) in XSAVE_STANDARD_OFFSETS {
            if saved & (1u64 << component) != 0 {
                let size = Self::xsave_extended_component_size(component);
                self.check_area_is_writable(addr, offset, size)?;
            }
        }

        if saved & 0x1 != 0 {
            self.save_x87_area(addr, wide_pointers)?;
        }
        if rfbm & 0x6 != 0 {
            self.save_mxcsr_area(addr)?;
        }
        if saved & 0x2 != 0 {
            self.save_xmm_area(addr)?;
        }
        for (component, offset) in XSAVE_STANDARD_OFFSETS {
            if saved & (1u64 << component) != 0 {
                let component_addr = self.segment_linear(addr, offset);
                self.save_xsave_extended_component(component, component_addr)?;
            }
        }
        self.write_area(addr, 512, (previous & !rfbm) | (rfbm & in_use))
    }

    /// XSAVEC, or XSAVES if `supervisor` is set. IA32_XSS is zero, so both save
    /// the same components, but XSAVES needs CPL 0.
    pub(super) fn execute_xsave_compacted(
        &mut self,
        ctx: &mut InsnContext,
        supervisor: bool,
    ) -> Result<Option<VcpuExit>> {
        let (_, _, is_memory, addr, _) = self.decode_modrm(ctx)?;
        if !is_memory {
            return self.inject_undefined_instruction();
        }
        if supervisor && self.cpl() != 0 {
            self.inject_exception(13, Some(0))?;
            return Ok(None);
        }
        if !self.check_xsave_area(addr)? {
            return Ok(None);
        }

        // Intel SDM Vol. 1 §13.10: only components in use are written, and the
        // SSE component counts as in use for a nondefault MXCSR.
        let rfbm = self.xsave_requested_feature_bitmap();
        let mut xstate_bv = rfbm & self.xsave_components_in_use();
        if self.mxcsr != 0x1F80 {
            xstate_bv |= rfbm & 0x2;
        }

        // A page fault leaves the area unchanged.
        let first = if xstate_bv & 0x3 != 0 { 0 } else { 512 };
        self.check_area_is_writable(addr, first, 576 - first)?;
        let mut components = [None; XSAVE_EXTENDED_COMPONENTS.len()];
        let mut component_offset = 576;
        for (entry, component) in components.iter_mut().zip(XSAVE_EXTENDED_COMPONENTS) {
            if rfbm & (1u64 << component) == 0 {
                continue;
            }
            let size = Self::xsave_extended_component_size(component);
            if xstate_bv & (1u64 << component) != 0 {
                self.check_area_is_writable(addr, component_offset, size)?;
                *entry = Some((component, self.segment_linear(addr, component_offset)));
            }
            component_offset += size;
        }

        if xstate_bv & 0x1 != 0 {
            self.save_x87_area(addr, ctx.any_rex_w())?;
        }
        if xstate_bv & 0x2 != 0 {
            self.save_xsave_sse_component(addr)?;
        }
        for (component, component_addr) in components.into_iter().flatten() {
            self.save_xsave_extended_component(component, component_addr)?;
        }

        self.write_area(addr, 512, xstate_bv)?;
        self.write_area(addr, 520, XSAVE_COMPACTED_FORMAT | rfbm)?;
        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    /// Load the XMM registers from the legacy region at `area_addr`.
    pub(super) fn restore_xmm_area(&mut self, area_addr: u64) -> Result<()> {
        let mut registers = self.regs.xmm;
        self.read_quadwords(
            self.segment_linear(area_addr, 160),
            registers[..self.transferred_vector_registers()].as_flattened_mut(),
        )?;
        self.regs.xmm = registers;
        Ok(())
    }

    fn restore_xsave_extended_component(
        &mut self,
        component: u8,
        component_addr: u64,
    ) -> Result<()> {
        let registers = self.transferred_vector_registers();
        match component {
            2 => {
                let mut upper = self.regs.ymm_high;
                self.read_quadwords(component_addr, upper[..registers].as_flattened_mut())?;
                self.regs.ymm_high = upper;
            }
            5 => {
                let mut masks = [0; 8];
                self.read_quadwords(component_addr, &mut masks)?;
                self.regs.k = masks;
            }
            6 => {
                let mut upper = self.regs.zmm_high;
                self.read_quadwords(component_addr, upper[..registers].as_flattened_mut())?;
                self.regs.zmm_high = upper;
            }
            7 if !self.sregs.cs.l => {}
            7 => {
                let mut upper = [[0; 8]; 16];
                self.read_quadwords(component_addr, upper.as_flattened_mut())?;
                self.regs.zmm_ext = upper;
            }
            9 => self.pkru = self.read_mem32(component_addr)?,
            19 => {
                let mut values = [0; 16];
                self.read_quadwords(component_addr, &mut values)?;
                for (index, value) in (16..).zip(values) {
                    self.set_reg(index, value, 8);
                }
            }
            _ => unreachable!("XSAVE component is filtered by XSAVE_EXTENDED_COMPONENTS"),
        }
        Ok(())
    }

    fn init_xsave_component(&mut self, component: u8) {
        let registers = self.transferred_vector_registers();
        match component {
            0 => self.fpu.init(),
            1 => {
                self.mxcsr = 0x1F80;
                self.regs.xmm[..registers].fill([0; 2]);
            }
            2 => self.regs.ymm_high[..registers].fill([0; 2]),
            5 => self.regs.k = [0; 8],
            6 => self.regs.zmm_high[..registers].fill([0; 4]),
            7 if !self.sregs.cs.l => {}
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
                self.restore_x87_area(addr, restore.wide_pointers)?;
            } else {
                self.init_xsave_component(0);
            }
        }
        if restore.requested & 2 != 0 {
            if restore.present & 2 != 0 {
                self.restore_xmm_area(addr)?;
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

    /// Extended components of the area with their offsets. The header check has
    /// established that XSTATE_BV is a subset of XCOMP_BV, so a component
    /// without space in the area, which gets the offset of the next one, is
    /// never present. PKRU comes last, because it applies to the reads of the
    /// other components.
    fn xsave_component_offsets(restore: &XsaveRestore) -> [(u8, u64); 6] {
        let mut offsets = XSAVE_STANDARD_OFFSETS;
        if restore.compacted {
            let mut next = 576;
            offsets = XSAVE_EXTENDED_COMPONENTS.map(|component| {
                let offset = next;
                if restore.format & (1u64 << component) != 0 {
                    next += Self::xsave_extended_component_size(component);
                }
                (component, offset)
            });
        }
        offsets.sort_unstable_by_key(|&(component, _)| component == XSAVE_PKRU_COMPONENT);
        offsets
    }

    /// Load the state that the area at `addr` holds. A page fault leaves every
    /// component unchanged.
    pub(super) fn restore_xsave_area(&mut self, addr: u64, restore: XsaveRestore) -> Result<()> {
        let loaded = restore.requested & restore.present;
        if loaded & 1 != 0 {
            self.check_area_is_readable(addr, 0, 160)?;
        }
        if loaded & 2 != 0 {
            self.check_area_is_readable(addr, 160, 256)?;
        }
        let offsets = Self::xsave_component_offsets(&restore);
        for (component, offset) in offsets {
            if loaded & (1u64 << component) != 0 {
                let size = Self::xsave_extended_component_size(component);
                self.check_area_is_readable(addr, offset, size)?;
            }
        }

        self.restore_xsave_legacy_region(addr, &restore)?;
        for (component, offset) in offsets {
            let component_addr = self.segment_linear(addr, offset);
            self.restore_or_init_xsave_component(component, component_addr, &restore)?;
        }
        Ok(())
    }

    /// Raise the page fault of a store of `length` bytes `offset` bytes behind
    /// `area_addr`.
    pub(super) fn check_area_is_writable(
        &mut self,
        area_addr: u64,
        offset: u64,
        length: u64,
    ) -> Result<()> {
        let address = self.segment_linear(area_addr, offset);
        self.mmu
            .preflight_operand_write(address, length as usize, &self.sregs)
    }

    /// Raise the page fault of a load of `length` bytes, at most one page,
    /// `offset` bytes behind `area_addr`.
    pub(super) fn check_area_is_readable(
        &mut self,
        area_addr: u64,
        offset: u64,
        length: u64,
    ) -> Result<()> {
        let first = self.segment_linear(area_addr, offset);
        let last = self.segment_linear(area_addr, offset + length - 1);
        self.mmu.translate(first, AccessType::Read, &self.sregs)?;
        if first >> 12 != last >> 12 {
            // The first byte that is missing.
            self.mmu
                .translate(last & !0xFFF, AccessType::Read, &self.sregs)?;
        }
        Ok(())
    }

    pub(super) fn execute_xrstors(&mut self, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
        let (_, _, is_memory, addr, _) = self.decode_modrm(ctx)?;
        if !is_memory {
            return self.inject_undefined_instruction();
        }

        // SDM 086 Vol. 1 §13.12 checks privilege before the header.
        if self.cpl() != 0 {
            self.inject_exception(13, Some(0))?;
            return Ok(None);
        }
        let Some(restore) = self.prepare_xsave_restore(addr, true, ctx.any_rex_w())? else {
            return Ok(None);
        };
        self.restore_xsave_area(addr, restore)?;
        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }
}
