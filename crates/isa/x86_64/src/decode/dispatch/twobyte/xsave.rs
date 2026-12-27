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

    /// The first 24 bytes of the legacy region: the x87 control registers and
    /// pointers. Without REX.W the region holds 32-bit offsets, and the segment
    /// selectors behind them are zero (Intel SDM Vol. 1 §10.5.1).
    fn x87_environment(&self, wide_pointers: bool) -> [u64; 3] {
        let fpu = &self.fpu;
        let mut abridged_tags = 0u64;
        for register in 0..8 {
            if (fpu.tag_word >> (register * 2)) & 3 != 3 {
                abridged_tags |= 1 << register;
            }
        }
        let mask = if wide_pointers {
            u64::MAX
        } else {
            u32::MAX.into()
        };
        [
            u64::from(fpu.control_word)
                | u64::from(fpu.status_word) << 16
                | abridged_tags << 32
                | u64::from(fpu.last_opcode) << 48,
            fpu.instr_ptr & mask,
            fpu.data_ptr & mask,
        ]
    }

    /// The MXCSR field of the legacy region, and the mask behind it.
    fn mxcsr_field(&self) -> u64 {
        u64::from(self.mxcsr) | 0xFFFF << 32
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

    /// Store the legacy region of FXSAVE at `area_addr` with zeros in its
    /// reserved fields. Bytes 464 to 511 are available to software and are not
    /// written, and outside 64-bit mode neither are those behind XMM7.
    pub(super) fn save_fxsave_area(&mut self, area_addr: u64, wide_pointers: bool) -> Result<()> {
        const WORDS: usize = 464 / 8;
        const FIRST_XMM: usize = 160 / 8;
        let mut image = [0; WORDS];
        image[..3].copy_from_slice(&self.x87_environment(wide_pointers));
        image[3] = self.mxcsr_field();
        for index in 0..8 {
            let [low @ .., high_0, high_1] = self.fpu.get_st_raw(index);
            let slot = 4 + 2 * usize::from(index);
            image[slot] = u64::from_le_bytes(low);
            image[slot + 1] = u16::from_le_bytes([high_0, high_1]).into();
        }
        let registers = self.transferred_vector_registers();
        for (index, lanes) in self.regs.xmm[..registers].iter().enumerate() {
            let slot = FIRST_XMM + 2 * index;
            [image[slot], image[slot + 1]] = *lanes;
        }
        let words = if self.sregs.cs.l {
            WORDS
        } else {
            FIRST_XMM + 2 * registers
        };
        self.write_quadwords(area_addr, &image[..words])
    }

    /// Store the x87 environment and registers in the first 160 bytes of the
    /// legacy region at `area_addr`, without the MXCSR fields. The reserved
    /// bytes, 5 and the last six of each register, keep their values.
    fn save_x87_area(&mut self, area_addr: u64, wide_pointers: bool) -> Result<()> {
        let mut environment = [0; 24];
        let words = self.x87_environment(wide_pointers);
        for (bytes, word) in environment.as_chunks_mut().0.iter_mut().zip(words) {
            *bytes = word.to_le_bytes();
        }
        let registers: [_; 8] = std::array::from_fn(|index| self.fpu.get_st_raw(index as u8));
        let mut parts: [(usize, &[u8]); 10] = [(0, &environment[..5]); 10];
        parts[1] = (6, &environment[6..]);
        for (index, register) in registers.iter().enumerate() {
            parts[2 + index] = (32 + 16 * index, register);
        }
        self.write_parts(area_addr, 160, &parts)
    }

    /// Load the state that [`Self::save_x87_area`] stores.
    pub(super) fn restore_x87_area(&mut self, area_addr: u64, wide_pointers: bool) -> Result<()> {
        let mut image = [0; 160 / 8];
        self.read_quadwords(area_addr, &mut image)?;
        let mask = if wide_pointers {
            u64::MAX
        } else {
            u32::MAX.into()
        };
        let fpu = &mut self.fpu;
        fpu.control_word = image[0] as u16;
        fpu.status_word = (image[0] >> 16) as u16;
        fpu.top = ((fpu.status_word >> 11) & 7) as u8;
        fpu.last_opcode = (image[0] >> 48) as u16 & FpuState::OPCODE_BITS;
        fpu.instr_ptr = image[1] & mask;
        fpu.data_ptr = image[2] & mask;
        for index in 0..8 {
            // Stack order.
            let slot = 4 + 2 * usize::from(index);
            let value = u128::from(image[slot]) | u128::from(image[slot + 1]) << 64;
            let [register @ .., _, _, _, _, _, _] = value.to_le_bytes();
            let physical = fpu.st_index(index);
            fpu.st[physical] = register;
        }
        // Full tags from the abridged word and the loaded registers.
        fpu.restore_abridged_tag_word((image[0] >> 32) as u8);
        Ok(())
    }

    /// Store MXCSR and its mask in the legacy region at `area_addr`.
    fn save_mxcsr_area(&mut self, area_addr: u64) -> Result<()> {
        self.write_area(area_addr, 24, self.mxcsr_field())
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
    fn save_xmm_area(&mut self, area_addr: u64) -> Result<()> {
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
