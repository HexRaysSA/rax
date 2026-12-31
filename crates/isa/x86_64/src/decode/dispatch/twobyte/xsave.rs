//! XSAVE-family state-area transfers for the direct x86-64 interpreter.

use std::ops::Range;

use super::save_area::SaveArea;
use crate::cpu::{FpuState, InsnContext, X86_64Vcpu};
use crate::decode::MemoryOperand;
use crate::memory::AccessType;
use crate::mxcsr_value_is_valid;
use rax_contracts::VcpuExit;
use rax_core::error::Result;

const CR0_EM: u64 = 1 << 2;
const CR4_OSXSAVE: u64 = 1 << 18;
const XSAVE_COMPACTED_FORMAT: u64 = 1 << 63;
const XSAVE_SSE_COMPONENT: u8 = 1;
const XSAVE_PKRU_COMPONENT: u8 = 9;
const XSAVE_APX_COMPONENT: u8 = 19;

/// Components behind the header, in the order of the compacted format.
const EXTENDED_COMPONENTS: [u8; 6] = [2, 5, 6, 7, XSAVE_PKRU_COMPONENT, XSAVE_APX_COMPONENT];
/// Positions of [`EXTENDED_COMPONENTS`] in the order in which XRSTOR loads them:
/// PKRU, which applies to the reads of the other components, comes last.
const RESTORE_ORDER: [usize; 6] = [0, 1, 2, 3, 5, 4];
/// Bytes of each extended component in the area.
const EXTENDED_SIZES: [u64; 6] = [256, 64, 512, 1024, 8, 128];
/// Bytes of each that the instructions transfer outside of 64-bit mode.
const NARROW_SIZES: [u64; 6] = [128, 64, 256, 0, 8, 128];
/// Offset of each in the standard format (CPUID leaf 0xD).
const STANDARD_OFFSETS: [u64; 6] = [576, 1088, 1152, 1664, 2688, 960];

/// Quadwords of the largest component, which are ZMM16 to ZMM31.
const MAX_COMPONENT_LANES: usize = 128;

/// Value of MXCSR behind a reset.
const MXCSR_RESET: u32 = 0x1F80;

// Offsets in the legacy region (Intel SDM Vol. 1 Table 13-1) and of the header.
const MXCSR_OFFSET: u64 = 24;
/// XMM0, behind the slot of the last x87 register.
const XMM_OFFSET: u64 = 160;
/// Bytes that FXRSTOR reads.
const FXRSTOR_SIZE: u64 = 416;
const HEADER_OFFSET: u64 = 512;
/// XCOMP_BV, behind XSTATE_BV.
const FORMAT_OFFSET: u64 = HEADER_OFFSET + 8;
const EXTENDED_REGION_OFFSET: u64 = HEADER_OFFSET + 64;

/// Instruction that moves the state of the x87 and vector units to or from
/// memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StateTransfer {
    FxSave,
    FxRestore,
    /// XSAVE, or XSAVEOPT if `optimized` is set.
    XSave {
        optimized: bool,
    },
    /// XSAVEC, or XSAVES if `supervisor` is set.
    XSaveCompacted {
        supervisor: bool,
    },
    /// XRSTOR, or XRSTORS if `supervisor` is set.
    XRestore {
        supervisor: bool,
    },
}

impl StateTransfer {
    /// The instruction 0F AE /`group` with a memory operand. Its prefixes must be
    /// valid.
    pub(crate) fn in_group_15(ctx: &InsnContext, group: u8) -> Option<Self> {
        match group {
            0 => Some(Self::FxSave),
            1 => Some(Self::FxRestore),
            4 => Some(Self::XSave { optimized: false }),
            5 => Some(Self::XRestore { supervisor: false }),
            // A prefix selects CLWB.
            6 if ctx.rep_prefix.is_none() && !ctx.operand_size_override => {
                Some(Self::XSave { optimized: true })
            }
            _ => None,
        }
    }

    /// The instruction 0F C7 /`group` with a memory operand.
    pub(crate) fn in_group_9(ctx: &InsnContext, group: u8) -> Option<Self> {
        if ctx.operand_size_override || ctx.rep_prefix.is_some() {
            return None;
        }
        match group {
            3 => Some(Self::XRestore { supervisor: true }),
            4 => Some(Self::XSaveCompacted { supervisor: false }),
            5 => Some(Self::XSaveCompacted { supervisor: true }),
            _ => None,
        }
    }
}

/// Header-derived selection and the already-validated MXCSR value. This is
/// private to the direct two-byte dispatcher, not a snapshot representation.
struct XsaveRestore {
    /// The parts of the area that the instruction loads.
    area: SaveArea,
    requested: u64,
    present: u64,
    /// Offsets of [`EXTENDED_COMPONENTS`].
    offsets: [u64; 6],
    mxcsr: Option<u32>,
    /// Whether the x87 pointers in the area have 64 bits.
    wide_pointers: bool,
}

/// Whether `components` has the extended component at `position` of
/// [`EXTENDED_COMPONENTS`].
fn has_extended(components: u64, position: usize) -> bool {
    components >> EXTENDED_COMPONENTS[position] & 1 != 0
}

/// Offsets of [`EXTENDED_COMPONENTS`] in an area with the compacted form
/// `format`, which is that of XCOMP_BV. The checks of the header establish that
/// XSTATE_BV is a subset of XCOMP_BV, so a component without space in the area,
/// which gets the offset of the next one, is never present.
fn compacted_offsets(format: u64) -> [u64; 6] {
    let mut offsets = [0; 6];
    let mut next = EXTENDED_REGION_OFFSET;
    for (position, offset) in offsets.iter_mut().enumerate() {
        *offset = next;
        if has_extended(format, position) {
            next += EXTENDED_SIZES[position];
        }
    }
    offsets
}

impl X86_64Vcpu {
    /// Raise #NM or #GP(0) for an FXSAVE or FXRSTOR that cannot access its
    /// area at `addr` (Intel SDM Vol. 2A). Returns whether it can proceed.
    fn check_fxsave_area(&mut self, addr: u64) -> Result<bool> {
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
    fn check_xsave_area(&mut self, addr: u64) -> Result<bool> {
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

    /// Store the legacy region of FXSAVE at `addr` with zeros in its reserved
    /// fields. Bytes 464 to 511 are available to software and are not written,
    /// and outside 64-bit mode neither are those behind XMM7. A page fault leaves
    /// the region unchanged.
    fn save_fxsave_area(&mut self, addr: u64, wide_pointers: bool) -> Result<()> {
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
        let size = 8 * WORDS as u64;
        let area = self.open_save_area(addr, 0..size, AccessType::Write);
        self.check_area_is_writable(&area, 0, size)?;
        self.write_area_words(&area, 0, &image[..words])?;
        self.close_save_area(&area);
        Ok(())
    }

    /// Store the x87 environment and registers in the first 160 bytes of the
    /// legacy region of `area`, without the MXCSR fields. The reserved bytes, 5
    /// and the last six of each register, keep their values.
    fn save_x87_area(&mut self, area: &SaveArea, wide_pointers: bool) -> Result<()> {
        let mut environment = [0; 24];
        let words = self.x87_environment(wide_pointers);
        for (bytes, word) in environment.as_chunks_mut().0.iter_mut().zip(words) {
            *bytes = word.to_le_bytes();
        }
        let registers: [_; 8] = std::array::from_fn(|index| self.fpu.get_st_raw(index as u8));
        let mut parts: [(u64, &[u8]); 10] = [(0, &environment[..5]); 10];
        parts[1] = (6, &environment[6..]);
        for (part, (offset, register)) in parts[2..]
            .iter_mut()
            .zip((32..).step_by(16).zip(&registers))
        {
            *part = (offset, register);
        }
        self.write_area_parts(area, &parts)
    }

    /// Load the state that [`Self::save_x87_area`] stores.
    fn restore_x87_area(&mut self, area: &SaveArea, wide_pointers: bool) -> Result<()> {
        let mut image = [0; 160 / 8];
        self.read_area_words(area, 0, &mut image)?;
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

    /// Store MXCSR and its mask in the legacy region of `area`.
    fn save_mxcsr_area(&mut self, area: &SaveArea) -> Result<()> {
        self.write_area(area, MXCSR_OFFSET, self.mxcsr_field())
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
    fn transferred_vector_registers(&self) -> usize {
        if self.sregs.cs.l { 16 } else { 8 }
    }

    /// Bytes of each extended component that the instructions transfer.
    fn transferred_sizes(&self) -> &'static [u64; 6] {
        if self.sregs.cs.l {
            &EXTENDED_SIZES
        } else {
            &NARROW_SIZES
        }
    }

    /// XINUSE of the implemented components in `requested`: a component is in use
    /// when its state differs from its initial configuration (Intel SDM Vol. 1
    /// §13.6). MXCSR does not count for the SSE component, but the contents of an
    /// empty x87 register count for the x87 component.
    fn xsave_components_in_use(&self, requested: u64) -> u64 {
        let fpu = &self.fpu;
        let regs = &self.regs;
        let registers = self.transferred_vector_registers();
        // Without an early exit, the host compares several lanes at once.
        let is_nonzero = |lanes: &[u64]| lanes.iter().fold(0, |all, &lane| all | lane) != 0;
        let x87_bytes = fpu.st.as_flattened().iter();
        let has_x87_values = x87_bytes.fold(0, |all, &byte| all | byte) != 0;
        let mut in_use = 0;
        for (component, is_used) in [
            (
                0,
                has_x87_values
                    || (fpu.control_word, fpu.status_word, fpu.tag_word) != (0x037F, 0, 0xFFFF)
                    || (fpu.instr_ptr, fpu.data_ptr, fpu.last_opcode) != (0, 0, 0),
            ),
            (1, is_nonzero(regs.xmm[..registers].as_flattened())),
            (2, is_nonzero(regs.ymm_high[..registers].as_flattened())),
            (5, is_nonzero(&regs.k)),
            (6, is_nonzero(regs.zmm_high[..registers].as_flattened())),
            (
                7,
                self.sregs.cs.l && is_nonzero(regs.zmm_ext.as_flattened()),
            ),
            (XSAVE_PKRU_COMPONENT, self.pkru != 0),
            (
                XSAVE_APX_COMPONENT,
                requested >> XSAVE_APX_COMPONENT & 1 != 0 && self.uses_extended_registers(),
            ),
        ] {
            in_use |= u64::from(is_used) << component;
        }
        requested & in_use
    }

    /// Whether one of R16 to R31 is not zero.
    fn uses_extended_registers(&self) -> bool {
        (16..32).any(|index| self.get_reg(index, 8) != 0)
    }

    /// What XGETBV returns for ECX = 1: XCR0 AND XINUSE. Unlike XSAVE and its
    /// variants, the instruction reports the SSE component as in use as well if
    /// only MXCSR differs from its reset value (Intel SDM Vol. 1 §13.6).
    pub(crate) fn enabled_components_in_use(&self) -> u64 {
        let sse = if self.mxcsr == MXCSR_RESET {
            0
        } else {
            1 << XSAVE_SSE_COMPONENT
        };
        self.xsave_components_in_use(self.xcr0) | self.xcr0 & (sse | self.xgetbv1_value)
    }

    /// Check the XSAVE header before reading the selected MXCSR, and validate
    /// that value before restoring any component. Intel SDM 086 Vol. 1
    /// §§13.8.1, 13.8.2, and 13.12 distinguish the two MXCSR selection rules.
    ///
    /// CR4.OSXSAVE and CR0.TS are checked by the owning instruction dispatcher;
    /// XRSTORS additionally checks CPL before calling this helper. IA32_XSS is
    /// fixed to zero in the implemented MSR profile, so XCR0 is the enabled
    /// component bitmap for both XRSTOR and XRSTORS.
    fn prepare_xsave_restore(
        &mut self,
        addr: u64,
        supervisor: bool,
        wide_pointers: bool,
    ) -> Result<Option<XsaveRestore>> {
        if !self.check_xsave_area(addr)? {
            return Ok(None);
        }
        let header = self.open_save_area(
            addr,
            HEADER_OFFSET..EXTENDED_REGION_OFFSET,
            AccessType::Read,
        );
        let xcomp_bv = self.read_area(&header, FORMAT_OFFSET)?;
        let present = self.read_area(&header, HEADER_OFFSET)?;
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
        let mut reserved = [0; 6];
        let checked = if compacted { 6 } else { 1 };
        self.read_area_words(&header, HEADER_OFFSET + 16, &mut reserved[..checked])?;
        if reserved != [0; 6] {
            self.inject_exception(13, Some(0))?;
            return Ok(None);
        }

        let requested = self.xsave_requested_feature_bitmap();
        let offsets = if compacted {
            compacted_offsets(format)
        } else {
            STANDARD_OFFSETS
        };
        let reads_mxcsr = if compacted {
            requested & present & 2 != 0
        } else {
            requested & 6 != 0
        };
        let accessed =
            self.accessed_save_area(requested & present, reads_mxcsr, &offsets, u64::MAX..0);
        let area = if accessed.is_empty() {
            header
        } else {
            self.open_save_area(addr, accessed, AccessType::Read)
        };
        let mxcsr = if compacted {
            if requested & 2 == 0 {
                None
            } else if present & 2 == 0 {
                Some(MXCSR_RESET)
            } else {
                Some(self.read_area_doubleword(&area, MXCSR_OFFSET)?)
            }
        } else if requested & 6 != 0 {
            // Standard XRSTOR loads MXCSR for SSE OR AVX, regardless of
            // XSTATE_BV, including an SSE request that initializes XMM state.
            Some(self.read_area_doubleword(&area, MXCSR_OFFSET)?)
        } else {
            None
        };
        if mxcsr.is_some_and(|value| !mxcsr_value_is_valid(value)) {
            self.inject_exception(13, Some(0))?;
            return Ok(None);
        }
        Ok(Some(XsaveRestore {
            area,
            requested,
            present,
            offsets,
            mxcsr,
            wide_pointers,
        }))
    }

    /// The bytes from the first to the last one that an instruction accesses if
    /// it transfers `components`, MXCSR if `has_mxcsr` is set, and `others`. The
    /// extended components are at `offsets`.
    fn accessed_save_area(
        &self,
        components: u64,
        has_mxcsr: bool,
        offsets: &[u64; 6],
        others: Range<u64>,
    ) -> Range<u64> {
        let Range { mut start, mut end } = others;
        let mut add = |offset: u64, size: u64| {
            if size != 0 {
                start = start.min(offset);
                end = end.max(offset + size);
            }
        };
        if components & 1 != 0 {
            add(0, XMM_OFFSET);
        }
        if has_mxcsr {
            add(MXCSR_OFFSET, 4);
        }
        if components & 2 != 0 {
            add(XMM_OFFSET, self.transferred_xmm_size());
        }
        let sizes = self.transferred_sizes();
        for (position, &offset) in offsets.iter().enumerate() {
            if has_extended(components, position) {
                add(offset, sizes[position]);
            }
        }
        start..end
    }

    /// Bytes of the XMM registers that the instructions transfer.
    fn transferred_xmm_size(&self) -> u64 {
        16 * self.transferred_vector_registers() as u64
    }

    /// Raise the page fault of the first extended component in `components` that
    /// the instruction cannot store.
    fn check_extended_are_writable(
        &mut self,
        area: &SaveArea,
        components: u64,
        offsets: &[u64; 6],
    ) -> Result<()> {
        if area.is_translated() {
            return Ok(());
        }
        let sizes = self.transferred_sizes();
        for (position, &offset) in offsets.iter().enumerate() {
            if has_extended(components, position) {
                self.check_area_is_writable(area, offset, sizes[position])?;
            }
        }
        Ok(())
    }

    /// Store the extended components in `components`.
    fn save_extended_components(
        &mut self,
        area: &SaveArea,
        components: u64,
        offsets: &[u64; 6],
    ) -> Result<()> {
        for (position, &offset) in offsets.iter().enumerate() {
            if has_extended(components, position) {
                self.save_xsave_component(EXTENDED_COMPONENTS[position], area, offset)?;
            }
        }
        Ok(())
    }

    /// The registers of a vector or mask component that the instructions
    /// transfer. The area has the same quadwords in the same order.
    fn component_lanes(&mut self, component: u8) -> &mut [u64] {
        let registers = self.transferred_vector_registers();
        let regs = &mut self.regs;
        match component {
            1 => regs.xmm[..registers].as_flattened_mut(),
            2 => regs.ymm_high[..registers].as_flattened_mut(),
            5 => &mut regs.k,
            6 => regs.zmm_high[..registers].as_flattened_mut(),
            7 if !self.sregs.cs.l => &mut [],
            7 => regs.zmm_ext.as_flattened_mut(),
            _ => unreachable!("component {component} has no vector or mask registers"),
        }
    }

    /// Store `component`, any but that of the x87 state, at `offset`.
    fn save_xsave_component(&mut self, component: u8, area: &SaveArea, offset: u64) -> Result<()> {
        match component {
            XSAVE_PKRU_COMPONENT => self.write_area(area, offset, u64::from(self.pkru)),
            XSAVE_APX_COMPONENT => {
                let mut values = [0; 16];
                for (index, value) in (16..).zip(&mut values) {
                    *value = self.get_reg(index, 8);
                }
                self.write_area_words(area, offset, &values)
            }
            _ => {
                let lanes = self.component_lanes(component);
                if lanes.is_empty() || area.write_words(offset, lanes) {
                    return Ok(());
                }
                self.save_lanes_in_parts(component, area, offset)
            }
        }
    }

    /// [`Self::save_xsave_component`] for vector or mask registers if each part of
    /// the area is an access of its own.
    #[cold]
    fn save_lanes_in_parts(&mut self, component: u8, area: &SaveArea, offset: u64) -> Result<()> {
        let mut copy = [0; MAX_COMPONENT_LANES];
        let lanes = self.component_lanes(component);
        let copy = &mut copy[..lanes.len()];
        copy.copy_from_slice(lanes);
        self.write_area_words(area, offset, copy)
    }

    /// XSAVE and XSAVEOPT: the standard format (Intel SDM Vol. 1 §§13.7, 13.9).
    /// XSTATE_BV receives XINUSE for the requested components and keeps its
    /// other bits, and nothing else of the header is written. XSAVEOPT writes
    /// only the components in use.
    fn save_xsave_standard(
        &mut self,
        addr: u64,
        optimized: bool,
        wide_pointers: bool,
    ) -> Result<()> {
        let rfbm = self.xsave_requested_feature_bitmap();
        let in_use = self.xsave_components_in_use(rfbm);
        let saved = if optimized { in_use } else { rfbm };
        let has_mxcsr = rfbm & 0x6 != 0;
        let header = HEADER_OFFSET..FORMAT_OFFSET;
        let written = self.accessed_save_area(saved, has_mxcsr, &STANDARD_OFFSETS, header);
        let area = self.open_save_area(addr, written, AccessType::Write);
        let previous = self.read_area(&area, HEADER_OFFSET)?;

        // A page fault leaves the area unchanged.
        if saved & 0x1 != 0 {
            self.check_area_is_writable(&area, 0, 160)?;
        }
        if has_mxcsr {
            self.check_area_is_writable(&area, MXCSR_OFFSET, 8)?;
        }
        if saved & 0x2 != 0 {
            let size = self.transferred_xmm_size();
            self.check_area_is_writable(&area, XMM_OFFSET, size)?;
        }
        self.check_area_is_writable(&area, HEADER_OFFSET, 8)?;
        self.check_extended_are_writable(&area, saved, &STANDARD_OFFSETS)?;

        if saved & 0x1 != 0 {
            self.save_x87_area(&area, wide_pointers)?;
        }
        if has_mxcsr {
            self.save_mxcsr_area(&area)?;
        }
        if saved & 0x2 != 0 {
            self.save_xsave_component(XSAVE_SSE_COMPONENT, &area, XMM_OFFSET)?;
        }
        self.save_extended_components(&area, saved, &STANDARD_OFFSETS)?;
        self.write_area(&area, HEADER_OFFSET, previous & !rfbm | in_use)?;
        self.close_save_area(&area);
        Ok(())
    }

    /// XSAVEC, or XSAVES if `supervisor` is set. IA32_XSS is zero, so both save
    /// the same components, but XSAVES needs CPL 0.
    ///
    /// Returns false if the guest has received an exception.
    fn save_xsave_compacted(
        &mut self,
        addr: u64,
        supervisor: bool,
        wide_pointers: bool,
    ) -> Result<bool> {
        if supervisor && self.cpl() != 0 {
            self.inject_exception(13, Some(0))?;
            return Ok(false);
        }
        if !self.check_xsave_area(addr)? {
            return Ok(false);
        }

        // Intel SDM Vol. 1 §13.10: only components in use are written, and the
        // SSE component counts as in use for a nondefault MXCSR.
        let rfbm = self.xsave_requested_feature_bitmap();
        let mut xstate_bv = self.xsave_components_in_use(rfbm);
        if self.mxcsr != MXCSR_RESET {
            xstate_bv |= rfbm & 0x2;
        }

        let offsets = compacted_offsets(rfbm);
        let header = HEADER_OFFSET..FORMAT_OFFSET + 8;
        let written = self.accessed_save_area(xstate_bv, xstate_bv & 0x2 != 0, &offsets, header);
        let area = self.open_save_area(addr, written, AccessType::Write);

        // A page fault leaves the area unchanged.
        let first = if xstate_bv & 0x3 != 0 {
            0
        } else {
            HEADER_OFFSET
        };
        self.check_area_is_writable(&area, first, EXTENDED_REGION_OFFSET - first)?;
        self.check_extended_are_writable(&area, xstate_bv, &offsets)?;

        if xstate_bv & 0x1 != 0 {
            self.save_x87_area(&area, wide_pointers)?;
        }
        if xstate_bv & 0x2 != 0 {
            self.save_mxcsr_area(&area)?;
            self.save_xsave_component(XSAVE_SSE_COMPONENT, &area, XMM_OFFSET)?;
        }
        self.save_extended_components(&area, xstate_bv, &offsets)?;

        self.write_area(&area, HEADER_OFFSET, xstate_bv)?;
        self.write_area(&area, FORMAT_OFFSET, XSAVE_COMPACTED_FORMAT | rfbm)?;
        self.close_save_area(&area);
        Ok(true)
    }

    /// Load the XMM registers from the legacy region of `area`.
    fn restore_xmm_area(&mut self, area: &SaveArea) -> Result<()> {
        self.restore_xsave_component(XSAVE_SSE_COMPONENT, area, XMM_OFFSET)
    }

    /// Load `component`, any but that of the x87 state, from `offset`.
    fn restore_xsave_component(
        &mut self,
        component: u8,
        area: &SaveArea,
        offset: u64,
    ) -> Result<()> {
        match component {
            XSAVE_PKRU_COMPONENT => self.pkru = self.read_area_doubleword(area, offset)?,
            XSAVE_APX_COMPONENT => {
                let mut values = [0; 16];
                self.read_area_words(area, offset, &mut values)?;
                for (index, value) in (16..).zip(values) {
                    self.set_reg(index, value, 8);
                }
            }
            _ => {
                let lanes = self.component_lanes(component);
                if !lanes.is_empty() && !area.read_words(offset, lanes) {
                    self.restore_lanes_in_parts(component, area, offset)?;
                }
            }
        }
        Ok(())
    }

    /// [`Self::restore_xsave_component`] for vector or mask registers if each part
    /// of the area is an access of its own.
    #[cold]
    fn restore_lanes_in_parts(
        &mut self,
        component: u8,
        area: &SaveArea,
        offset: u64,
    ) -> Result<()> {
        let mut copy = [0; MAX_COMPONENT_LANES];
        let copy = &mut copy[..self.component_lanes(component).len()];
        self.read_area_words(area, offset, copy)?;
        self.component_lanes(component).copy_from_slice(copy);
        Ok(())
    }

    fn init_xsave_component(&mut self, component: u8) {
        match component {
            0 => self.fpu.init(),
            XSAVE_PKRU_COMPONENT => self.pkru = 0,
            XSAVE_APX_COMPONENT => {
                for index in 16..32 {
                    self.set_reg(index, 0, 8);
                }
            }
            _ => self.component_lanes(component).fill(0),
        }
        if component == XSAVE_SSE_COMPONENT {
            self.mxcsr = MXCSR_RESET;
        }
    }

    /// Restore or initialize the requested x87 and SSE state, which both
    /// formats keep in the legacy region. The validated MXCSR does not depend
    /// on XSTATE_BV and is written last.
    fn restore_xsave_legacy_region(&mut self, restore: &XsaveRestore) -> Result<()> {
        if restore.requested & 1 != 0 {
            if restore.present & 1 != 0 {
                self.restore_x87_area(&restore.area, restore.wide_pointers)?;
            } else {
                self.init_xsave_component(0);
            }
        }
        if restore.requested & 2 != 0 {
            if restore.present & 2 != 0 {
                self.restore_xmm_area(&restore.area)?;
            } else {
                self.init_xsave_component(1);
            }
        }
        if let Some(mxcsr) = restore.mxcsr {
            self.mxcsr = mxcsr;
        }
        Ok(())
    }

    /// Raise the page fault of the first component that the instruction cannot
    /// load.
    fn check_components_are_readable(&mut self, restore: &XsaveRestore) -> Result<()> {
        let XsaveRestore { area, offsets, .. } = restore;
        if area.is_translated() {
            return Ok(());
        }
        let loaded = restore.requested & restore.present;
        if loaded & 1 != 0 {
            self.check_area_is_readable(area, 0, 160)?;
        }
        if loaded & 2 != 0 {
            self.check_area_is_readable(area, XMM_OFFSET, self.transferred_xmm_size())?;
        }
        let sizes = self.transferred_sizes();
        for position in RESTORE_ORDER {
            if has_extended(loaded, position) {
                self.check_area_is_readable(area, offsets[position], sizes[position])?;
            }
        }
        Ok(())
    }

    /// Load the state that the area holds. A page fault leaves every component
    /// unchanged.
    fn restore_xsave_area(&mut self, restore: XsaveRestore) -> Result<()> {
        self.check_components_are_readable(&restore)?;
        self.restore_xsave_legacy_region(&restore)?;
        for position in RESTORE_ORDER {
            if !has_extended(restore.requested, position) {
                continue;
            }
            let component = EXTENDED_COMPONENTS[position];
            if has_extended(restore.present, position) {
                self.restore_xsave_component(component, &restore.area, restore.offsets[position])?;
            } else {
                self.init_xsave_component(component);
            }
        }
        Ok(())
    }

    /// XRSTOR, or XRSTORS if `supervisor` is set. Returns false if the guest has
    /// received an exception.
    fn restore_xsave(&mut self, addr: u64, supervisor: bool, wide_pointers: bool) -> Result<bool> {
        // SDM 086 Vol. 1 §13.12 checks privilege before the header.
        if supervisor && self.cpl() != 0 {
            self.inject_exception(13, Some(0))?;
            return Ok(false);
        }
        let Some(restore) = self.prepare_xsave_restore(addr, supervisor, wide_pointers)? else {
            return Ok(false);
        };
        self.restore_xsave_area(restore)?;
        Ok(true)
    }

    /// FXRSTOR. Returns false if the guest has received an exception.
    fn restore_fxsave_area(&mut self, addr: u64, wide_pointers: bool) -> Result<bool> {
        // SDM 086 Vol. 1 §10.5.3: reject an illegal MXCSR before loading x87/SSE
        // state. MXCSR_MASK in the image is ignored.
        let area = self.open_save_area(addr, 0..FXRSTOR_SIZE, AccessType::Read);
        let mxcsr = self.read_area_doubleword(&area, MXCSR_OFFSET)?;
        if !mxcsr_value_is_valid(mxcsr) {
            self.inject_exception(13, Some(0))?;
            return Ok(false);
        }
        // A page fault leaves the state unchanged.
        self.check_area_is_readable(&area, 0, FXRSTOR_SIZE)?;
        self.restore_x87_area(&area, wide_pointers)?;
        self.mxcsr = mxcsr;
        self.restore_xmm_area(&area)?;
        Ok(true)
    }

    /// Execute `transfer` with the area at `operand`. The x87 pointers in the area
    /// have 64 bits if `wide_pointers` is set. `length` is that of the instruction.
    pub(crate) fn execute_state_transfer(
        &mut self,
        transfer: StateTransfer,
        operand: &MemoryOperand,
        wide_pointers: bool,
        length: u64,
    ) -> Result<Option<VcpuExit>> {
        let uses_xcr0 = !matches!(transfer, StateTransfer::FxSave | StateTransfer::FxRestore);
        if uses_xcr0 {
            if self.sregs.cr4 & CR4_OSXSAVE == 0 {
                return self.inject_undefined_instruction();
            }
            if !self.require_cr0_ts_clear_for_nm()? {
                return Ok(None);
            }
        }
        let addr = operand.linear_address(self);
        let has_completed = match transfer {
            StateTransfer::FxSave => {
                let can_proceed = self.check_fxsave_area(addr)?;
                if can_proceed {
                    self.save_fxsave_area(addr, wide_pointers)?;
                }
                can_proceed
            }
            StateTransfer::FxRestore => {
                self.check_fxsave_area(addr)? && self.restore_fxsave_area(addr, wide_pointers)?
            }
            StateTransfer::XSave { optimized } => {
                let can_proceed = self.check_xsave_area(addr)?;
                if can_proceed {
                    self.save_xsave_standard(addr, optimized, wide_pointers)?;
                }
                can_proceed
            }
            StateTransfer::XSaveCompacted { supervisor } => {
                self.save_xsave_compacted(addr, supervisor, wide_pointers)?
            }
            StateTransfer::XRestore { supervisor } => {
                self.restore_xsave(addr, supervisor, wide_pointers)?
            }
        };
        if has_completed {
            self.regs.rip += length;
        }
        Ok(None)
    }
}
