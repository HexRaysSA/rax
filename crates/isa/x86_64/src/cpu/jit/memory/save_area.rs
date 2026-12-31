//! `FXSAVE`, `FXRSTOR`, the `XSAVE` family and `XGETBV` with `ECX = 1` in native
//! code.
//!
//! The helper copies the state components between the register file of the
//! region and the area in guest memory. It checks everything that can stop the
//! instruction before it changes a register or a byte, and refuses such an
//! instruction, so that the interpreter raises the exception.
//!
//! Where the area is plain RAM, its pages are translated once. A verification
//! run records each part of the area instead.

use super::helper_ops::{
    range_is_canonical, raw_x87_register, write_range_is_plain_non_code_ram, write_recorded,
    x87_from_guest_regs, x87_to_guest_regs,
};
use crate::cpu::X86_64Vcpu;
use crate::cpu::jit::jit_mxcsr_masks_all_exceptions;
use crate::cpu::jit::state::has_vector_registers;
use crate::flags;
use crate::memory::AccessType;
use crate::memory::area::AreaWindow;
use rax_smir::abi::x86_64::{GuestRegs, X86_VECTORS_IN_STATE};
use rax_smir_x86_64::lower::{
    X86_XSAVE_TAG_FXRSTOR, X86_XSAVE_TAG_FXSAVE, X86_XSAVE_TAG_REX_W_BIT, X86_XSAVE_TAG_XGETBV,
    X86_XSAVE_TAG_XRSTOR, X86_XSAVE_TAG_XRSTORS, X86_XSAVE_TAG_XSAVE, X86_XSAVE_TAG_XSAVEC,
    X86_XSAVE_TAG_XSAVEOPT, X86_XSAVE_TAG_XSAVES,
};

const CR0_EM: u64 = 1 << 2;
const CR0_TS: u64 = 1 << 3;
const CR4_OSXSAVE: u64 = 1 << 18;
const FSW_ES: u16 = 1 << 7;
const MXCSR_DEFAULT: u32 = 0x1F80;
/// Implemented bits of MXCSR, as FXSAVE reports them.
const MXCSR_MASK: u32 = 0xFFFF;

// State components by their numbers in XCR0 (Intel SDM Vol. 1, 13.1, and Intel
// APX specification 7.0, 3.1.4).
const X87: u64 = 1 << 0;
const SSE: u64 = 1 << 1;
const AVX: u64 = 1 << 2;
const OPMASK: u64 = 1 << 5;
const ZMM_HI256: u64 = 1 << 6;
const HI16_ZMM: u64 = 1 << 7;
const PKRU: u64 = 1 << 9;
const APX: u64 = 1 << 19;
const COMPONENTS: u64 = X87 | SSE | AVX | OPMASK | ZMM_HI256 | HI16_ZMM | PKRU | APX;

/// Components behind the header in the order of the compacted format, with
/// their offsets in the standard format and their sizes.
const EXTENDED: [(u64, usize, usize); 6] = [
    (AVX, 576, 256),
    (OPMASK, 1088, 64),
    (ZMM_HI256, 1152, 512),
    (HI16_ZMM, 1664, 1024),
    (PKRU, 2688, 8),
    (APX, 960, 128),
];

/// Offsets of [`EXTENDED`] in the standard format.
const STANDARD_OFFSETS: [usize; 6] = {
    let mut offsets = [0; 6];
    let mut index = 0;
    while index < offsets.len() {
        offsets[index] = EXTENDED[index].1;
        index += 1;
    }
    offsets
};

const COMPACTED_FORMAT: u64 = 1 << 63;

// Offsets in the legacy region and of the header.
const MXCSR_OFFSET: usize = 24;
const STACK_OFFSET: usize = 32;
/// End of the last x87 register. The bytes 10 to 15 of its slot are reserved.
const X87_END: usize = STACK_OFFSET + 7 * 16 + 10;
const XMM_OFFSET: usize = 160;
const HEADER_OFFSET: usize = 512;
const FORMAT_OFFSET: usize = HEADER_OFFSET + 8;
const EXTENDED_OFFSET: usize = HEADER_OFFSET + 64;

/// Bytes that FXRSTOR reads, and the end of those that FXSAVE writes in 64-bit
/// mode.
const FXRSTOR_BYTES: usize = 512;
const FXSAVE_END: usize = 464;

/// One of these instructions and its area.
struct Transfer<'a> {
    state: &'a mut GuestRegs,
    vcpu: &'a mut X86_64Vcpu,
    address: u64,
    /// Whether the x87 pointers in the area have 64 bits.
    wide_pointers: bool,
    /// Offset of the first byte that [`Self::open`] made accessible, and the
    /// host addresses from there on. `None` accesses each part through the MMU.
    first: usize,
    window: Option<AreaWindow>,
}

/// Transfer the state of `op_tag` between `state` and the area at the linear
/// address `addr`. Returns 1, or 0 without a change of registers or memory if
/// the interpreter has to execute the instruction.
///
/// # Safety
/// `state` must be the register file of the running region, or null, and its
/// context the CPU that executes the region.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_xsave(
    state: *mut GuestRegs,
    addr: u64,
    op_tag: u64,
) -> u64 {
    // SAFETY: the caller passes the register file of its frame.
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    // SAFETY: native code runs on behalf of this CPU, which is not part of the
    // register file, and nothing else accesses it during the call.
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    let kind = op_tag & 0xFF;
    if kind == X86_XSAVE_TAG_XGETBV {
        report_components_in_use(state, vcpu);
        return 1;
    }
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    if state.cr0 & (CR0_EM | CR0_TS) != 0 {
        return 0;
    }
    if matches!(kind, X86_XSAVE_TAG_FXSAVE | X86_XSAVE_TAG_FXRSTOR) {
        if addr & 0xF != 0 {
            return 0;
        }
    } else {
        let is_supervisor = matches!(kind, X86_XSAVE_TAG_XSAVES | X86_XSAVE_TAG_XRSTORS);
        if state.cr4 & CR4_OSXSAVE == 0 || addr & 0x3F != 0 || (is_supervisor && state.cpl != 0) {
            return 0;
        }
    }

    let requested = u64::from(state.gpr[0] as u32) | u64::from(state.gpr[2] as u32) << 32;
    let requested = requested & state.xcr0 & COMPONENTS;
    let mut transfer = Transfer {
        state,
        vcpu,
        address: addr,
        wide_pointers: op_tag & X86_XSAVE_TAG_REX_W_BIT != 0,
        first: 0,
        window: None,
    };
    let completed = match kind {
        X86_XSAVE_TAG_FXSAVE => transfer.save_legacy_region(),
        X86_XSAVE_TAG_FXRSTOR => transfer.restore_legacy_region(),
        X86_XSAVE_TAG_XSAVE => transfer.save_standard(requested, false),
        X86_XSAVE_TAG_XSAVEOPT => transfer.save_standard(requested, true),
        // No supervisor component exists, so XSAVES writes what XSAVEC does.
        X86_XSAVE_TAG_XSAVEC | X86_XSAVE_TAG_XSAVES => transfer.save_compacted(requested),
        X86_XSAVE_TAG_XRSTOR => transfer.restore(requested, false),
        X86_XSAVE_TAG_XRSTORS => transfer.restore(requested, true),
        _ => None,
    };
    completed.is_some().into()
}

/// XGETBV for ECX = 1: XCR0 AND XINUSE in EDX:EAX. Unlike XSAVE, it reports the
/// SSE component as in use as well if only MXCSR differs from its reset value
/// (Intel SDM Vol. 1, 13.6). Native code has checked CR4.OSXSAVE.
fn report_components_in_use(state: &mut GuestRegs, vcpu: &mut X86_64Vcpu) {
    let mut transfer = Transfer {
        state,
        vcpu,
        address: 0,
        wide_pointers: true,
        first: 0,
        window: None,
    };
    let mut in_use = transfer.components_in_use(COMPONENTS) | transfer.state.xgetbv1;
    if transfer.state.mxcsr != MXCSR_DEFAULT {
        in_use |= SSE;
    }
    in_use &= transfer.state.xcr0;
    transfer.state.gpr[0] = u64::from(in_use as u32);
    transfer.state.gpr[2] = in_use >> 32;
}

/// Access to the area.
impl Transfer<'_> {
    /// Make the bytes from `start` to `end` accessible. The instruction
    /// accesses the first and the last of them. `None` if one of them faults or
    /// is not plain RAM, or if native code must not write there.
    fn open(&mut self, start: usize, end: usize, access: AccessType) -> Option<()> {
        let address = self.address.wrapping_add(start as u64);
        let len = end - start;
        // Outside 64-bit mode, the interpreter wraps the address.
        let wraps = self.state.cs_l == 0 && address + len as u64 > 1 << 32;
        if wraps || !range_is_canonical(self.vcpu, address, len) {
            return None;
        }
        let vcpu = &mut *self.vcpu;
        self.first = start;
        self.window = if vcpu.jit_mem_log.is_none() {
            vcpu.mmu.area_window(address, len, access, &vcpu.sregs)
        } else {
            None
        };
        let is_accessible = self.window.is_some()
            || match access {
                AccessType::Write => write_range_is_plain_non_code_ram(vcpu, address, len),
                _ => vcpu.mmu.read_range_is_plain_ram(address, len, &vcpu.sregs),
            };
        is_accessible.then_some(())
    }

    #[inline]
    fn read_bytes(&mut self, offset: usize, bytes: &mut [u8]) -> Option<()> {
        if let Some(window) = &self.window {
            // SAFETY: this call of the helper has opened the window, and
            // nothing changes the memory map of the guest during the call.
            unsafe { window.read(offset - self.first, bytes) };
            return Some(());
        }
        let address = self.address.wrapping_add(offset as u64);
        let vcpu = &mut *self.vcpu;
        vcpu.mmu.read(address, bytes, &vcpu.sregs).ok()
    }

    #[inline]
    fn read_words<const COUNT: usize>(&mut self, offset: usize) -> Option<[u64; COUNT]> {
        let mut bytes = [[0; 8]; COUNT];
        self.read_bytes(offset, bytes.as_flattened_mut())?;
        let mut words = [0; COUNT];
        for (word, bytes) in words.iter_mut().zip(bytes) {
            *word = u64::from_le_bytes(bytes);
        }
        Some(words)
    }

    #[inline]
    fn write_bytes(&mut self, offset: usize, bytes: &[u8]) -> Option<()> {
        if let Some(window) = &self.window {
            // SAFETY: as in `read_bytes`, and the caller has opened the window
            // for writes.
            unsafe { window.write(offset - self.first, bytes) };
            return Some(());
        }
        let address = self.address.wrapping_add(offset as u64);
        write_recorded(self.vcpu, address, bytes).then_some(())
    }

    #[inline]
    fn write_words<const COUNT: usize>(
        &mut self,
        offset: usize,
        words: [u64; COUNT],
    ) -> Option<()> {
        let mut bytes = [[0; 8]; COUNT];
        for (bytes, word) in bytes.iter_mut().zip(words) {
            *bytes = word.to_le_bytes();
        }
        self.write_bytes(offset, bytes.as_flattened())
    }

    /// Report the stores to the other CPUs.
    fn close(&mut self) -> Option<()> {
        if let Some(window) = &self.window {
            self.vcpu.mmu.report_area_store(window);
        }
        Some(())
    }
}

/// The registers.
impl Transfer<'_> {
    /// Number of XMM, YMM and ZMM registers that the instructions transfer.
    /// Outside 64-bit mode they neither use the upper eight and ZMM16 to ZMM31
    /// nor the locations of these in memory (Intel SDM Vol. 1, 10.5.1.2 and
    /// 13.13). R16 to R31 have no such rule (Intel APX specification 7.0,
    /// 3.1.4.1.2).
    fn vector_registers(&self) -> usize {
        if self.state.cs_l != 0 { 16 } else { 8 }
    }

    /// Bytes of an extended component that the instructions transfer.
    fn component_bytes(&self, component: u64, size: usize) -> usize {
        match component {
            AVX | ZMM_HI256 => size / 16 * self.vector_registers(),
            HI16_ZMM if self.state.cs_l == 0 => 0,
            _ => size,
        }
    }

    /// K0 to K7, which regions without vector registers leave in the CPU.
    fn masks(&mut self) -> &mut [u64; 8] {
        if has_vector_registers(self.state) {
            &mut self.state.k
        } else {
            &mut self.vcpu.regs.k
        }
    }

    /// Physical register of ST(`logical`).
    fn stack_register(&self, logical: usize) -> usize {
        ((self.state.x87_status_word >> 11) as usize + logical) & 7
    }

    /// The first 24 bytes of the legacy region.
    fn x87_environment(&self) -> [u64; 3] {
        let state = &*self.state;
        // A register is empty if both bits of its tag are set. One bit for each
        // of the others remains, and they move together.
        let tags = state.x87_tag_word;
        let mut full = !(tags & tags >> 1) & 0x5555;
        full = (full | full >> 1) & 0x3333;
        full = (full | full >> 2) & 0x0F0F;
        full = (full | full >> 4) & 0x00FF;
        let mask = if self.wide_pointers {
            u64::MAX
        } else {
            u32::MAX.into()
        };
        [
            state.x87_control_word & 0xFFFF
                | (state.x87_status_word & 0xFFFF) << 16
                | full << 32
                | (state.x87_last_opcode & 0x07FF) << 48,
            state.x87_instr_ptr & mask,
            state.x87_data_ptr & mask,
        ]
    }

    /// XINUSE for `components`: one is in use if its state differs from the
    /// initial one (Intel SDM Vol. 1, 13.6). MXCSR does not count.
    fn components_in_use(&mut self, components: u64) -> u64 {
        let registers = self.vector_registers();
        let masks = *self.masks();
        let state = &*self.state;
        // Without an early exit, the host compares several lanes at once.
        let is_nonzero = |values: &[u64]| values.iter().fold(0, |all, value| all | value) != 0;
        // The components have different lanes of the same registers.
        let mut lanes = [0; 8];
        for register in &state.zmm[..registers] {
            for (index, lane) in lanes.iter_mut().enumerate() {
                *lane |= register[index];
            }
        }
        let mut in_use = 0;
        for component in [X87, SSE, AVX, OPMASK, ZMM_HI256, HI16_ZMM, PKRU, APX] {
            if components & component == 0 {
                continue;
            }
            let is_used = match component {
                X87 => {
                    state.x87_control_word as u16 != 0x037F
                        || state.x87_status_word as u16 != 0
                        || state.x87_tag_word as u16 != 0xFFFF
                        || state.x87_data_ptr != 0
                        || state.x87_instr_ptr != 0
                        || state.x87_last_opcode as u16 != 0
                        // The contents of empty registers count as well.
                        || is_nonzero(&state.x87_payload)
                        || is_nonzero(&state.x87_payload_high)
                }
                SSE => is_nonzero(&lanes[..2]),
                AVX => is_nonzero(&lanes[2..4]),
                OPMASK => is_nonzero(&masks),
                ZMM_HI256 => is_nonzero(&lanes[4..]),
                HI16_ZMM => state.cs_l != 0 && is_nonzero(state.zmm[16..].as_flattened()),
                PKRU => state.pkru != 0,
                _ => is_nonzero(&state.gpr[16..]),
            };
            if is_used {
                in_use |= component;
            }
        }
        in_use
    }
}

/// FXSAVE and the XSAVE family.
impl Transfer<'_> {
    fn save_legacy_region(&mut self) -> Option<()> {
        const WORDS: usize = FXSAVE_END / 8;
        let registers = self.vector_registers();
        let mut image = [[0; 8]; WORDS];
        for (slot, word) in image.iter_mut().zip(self.x87_environment()) {
            *slot = word.to_le_bytes();
        }
        image[MXCSR_OFFSET / 8] = self.mxcsr_word().to_le_bytes();
        for logical in 0..8 {
            let register = self.stack_register(logical);
            let slot = STACK_OFFSET / 8 + 2 * logical;
            let high = self.state.x87_payload_high[register] & 0xFFFF;
            image[slot] = self.state.x87_payload[register].to_le_bytes();
            image[slot + 1] = high.to_le_bytes();
        }
        for (register, lanes) in self.state.zmm[..registers].iter().enumerate() {
            let slot = XMM_OFFSET / 8 + 2 * register;
            image[slot] = lanes[0].to_le_bytes();
            image[slot + 1] = lanes[1].to_le_bytes();
        }
        // Outside 64-bit mode, the stores end behind XMM7, but the interpreter
        // checks the same bytes in each mode.
        let end = if registers == 16 {
            FXSAVE_END
        } else {
            XMM_OFFSET + registers * 16
        };
        self.open(0, FXSAVE_END, AccessType::Write)?;
        self.write_bytes(0, &image.as_flattened()[..end])?;
        self.close()
    }

    fn mxcsr_word(&self) -> u64 {
        u64::from(self.state.mxcsr) | u64::from(MXCSR_MASK) << 32
    }

    /// Store the x87 state. Reserved bytes keep their values.
    fn save_x87(&mut self) -> Option<()> {
        let [control, instruction, data] = self.x87_environment();
        let control = control.to_le_bytes();
        self.write_bytes(0, &control[..5])?;
        self.write_bytes(6, &control[6..])?;
        self.write_words(8, [instruction, data])?;
        for logical in 0..8 {
            let register = self.stack_register(logical);
            let high = self.state.x87_payload_high[register] as u16;
            let value = raw_x87_register(self.state.x87_payload[register], high);
            self.write_bytes(STACK_OFFSET + 16 * logical, &value)?;
        }
        Some(())
    }

    /// Store `LANES` lanes of `registers`, from `FIRST` on, at `offset`. The host
    /// copies them in blocks because both numbers are constant.
    fn save_lanes<const FIRST: usize, const LANES: usize>(
        &mut self,
        offset: usize,
        registers: std::ops::Range<usize>,
    ) -> Option<()> {
        let mut image = [[[0u8; 8]; LANES]; 16];
        let count = registers.len();
        for (slot, lanes) in image.iter_mut().zip(&self.state.zmm[registers]) {
            for lane in 0..LANES {
                slot[lane] = lanes[FIRST + lane].to_le_bytes();
            }
        }
        self.write_bytes(offset, image[..count].as_flattened().as_flattened())
    }

    fn save_component(&mut self, component: u64, offset: usize) -> Option<()> {
        let registers = self.vector_registers();
        match component {
            SSE => self.save_lanes::<0, 2>(offset, 0..registers),
            AVX => self.save_lanes::<2, 2>(offset, 0..registers),
            OPMASK => {
                let masks = *self.masks();
                self.write_words(offset, masks)
            }
            ZMM_HI256 => self.save_lanes::<4, 4>(offset, 0..registers),
            HI16_ZMM if self.state.cs_l == 0 => Some(()),
            HI16_ZMM => self.save_lanes::<0, 8>(offset, 16..32),
            PKRU => self.write_words(offset, [u64::from(self.state.pkru)]),
            APX => {
                let registers: [u64; 16] = std::array::from_fn(|index| self.state.gpr[16 + index]);
                self.write_words(offset, registers)
            }
            _ => None,
        }
    }

    /// Store the components of `saved` behind the header at `offsets`.
    fn save_extended(&mut self, saved: u64, offsets: &[usize; 6]) -> Option<()> {
        for (index, &offset) in offsets.iter().enumerate() {
            let component = EXTENDED[index].0;
            if saved & component != 0 {
                self.save_component(component, offset)?;
            }
        }
        Some(())
    }

    /// End of the last component of `saved` behind the header, where `offsets`
    /// has the place of each, or `end`.
    fn end_of(&self, saved: u64, offsets: &[usize; 6], end: usize) -> usize {
        let mut last = end;
        for (index, offset) in offsets.iter().enumerate() {
            let (component, _, size) = EXTENDED[index];
            if saved & component == 0 {
                continue;
            }
            let bytes = self.component_bytes(component, size);
            if bytes != 0 {
                last = last.max(offset + bytes);
            }
        }
        last
    }

    /// XSAVE, and XSAVEOPT, which stores only the components in use (Intel SDM
    /// Vol. 1, 13.7 and 13.9). Neither writes the header behind XSTATE_BV.
    fn save_standard(&mut self, requested: u64, optimized: bool) -> Option<()> {
        let in_use = self.components_in_use(requested);
        let saved = if optimized { in_use } else { requested };
        let has_mxcsr = requested & (SSE | AVX) != 0;
        let start = if saved & X87 != 0 {
            0
        } else if has_mxcsr {
            MXCSR_OFFSET
        } else {
            HEADER_OFFSET
        };
        let end = self.end_of(saved, &STANDARD_OFFSETS, FORMAT_OFFSET);
        self.open(start, end, AccessType::Write)?;

        let [present] = self.read_words(HEADER_OFFSET)?;
        if saved & X87 != 0 {
            self.save_x87()?;
        }
        if has_mxcsr {
            self.write_words(MXCSR_OFFSET, [self.mxcsr_word()])?;
        }
        if saved & SSE != 0 {
            self.save_component(SSE, XMM_OFFSET)?;
        }
        self.save_extended(saved, &STANDARD_OFFSETS)?;
        self.write_words(HEADER_OFFSET, [present & !requested | in_use])?;
        self.close()
    }

    /// XSAVEC and XSAVES, which place the components without gaps and store
    /// those in use (Intel SDM Vol. 1, 13.10 and 13.11).
    fn save_compacted(&mut self, requested: u64) -> Option<()> {
        let mut saved = self.components_in_use(requested);
        if self.state.mxcsr != MXCSR_DEFAULT {
            saved |= requested & SSE;
        }
        let start = if saved & X87 != 0 {
            0
        } else if saved & SSE != 0 {
            MXCSR_OFFSET
        } else {
            HEADER_OFFSET
        };
        let offsets = compacted_offsets(requested);
        let end = self.end_of(saved, &offsets, FORMAT_OFFSET + 8);
        self.open(start, end, AccessType::Write)?;

        if saved & X87 != 0 {
            self.save_x87()?;
        }
        if saved & SSE != 0 {
            self.write_words(MXCSR_OFFSET, [self.mxcsr_word()])?;
            self.save_component(SSE, XMM_OFFSET)?;
        }
        self.save_extended(saved, &offsets)?;
        self.write_words(HEADER_OFFSET, [saved, COMPACTED_FORMAT | requested])?;
        self.close()
    }
}

/// Offsets of the components in an area with the compacted format `format`.
fn compacted_offsets(format: u64) -> [usize; 6] {
    let mut offsets = [0; 6];
    let mut next = EXTENDED_OFFSET;
    for (index, offset) in offsets.iter_mut().enumerate() {
        let (component, _, size) = EXTENDED[index];
        *offset = next;
        if format & component != 0 {
            next += size;
        }
    }
    offsets
}

/// FXRSTOR, XRSTOR and XRSTORS.
impl Transfer<'_> {
    /// Whether native code can go on with these values. An unmasked exception of
    /// a native vector instruction would become a signal of the host, so other
    /// masks select other regions of a chain. Native MMX instructions do not
    /// check for a pending x87 exception.
    fn accepts(&self, mxcsr: u32, x87_status: u16) -> Option<()> {
        let is_masked = jit_mxcsr_masks_all_exceptions(mxcsr);
        let can_go_on = if self.state.xmm_state_active == X86_VECTORS_IN_STATE {
            is_masked == jit_mxcsr_masks_all_exceptions(self.state.mxcsr)
        } else {
            is_masked || self.state.vector_active == 0
        };
        let raises = x87_status & FSW_ES != 0 && self.state.x87_status_word as u16 & FSW_ES == 0;
        (mxcsr & !MXCSR_MASK == 0 && can_go_on && !raises).then_some(())
    }

    fn restore_legacy_region(&mut self) -> Option<()> {
        self.open(0, FXRSTOR_BYTES, AccessType::Read)?;
        let mut image = [[0; 8]; FXRSTOR_BYTES / 8];
        self.read_bytes(0, image.as_flattened_mut())?;
        let word = |offset: usize| u64::from_le_bytes(image[offset / 8]);
        let mxcsr = word(MXCSR_OFFSET) as u32;
        self.accepts(mxcsr, (word(0) >> 16) as u16)?;

        let stack = std::array::from_fn(|logical| {
            let slot = STACK_OFFSET + 16 * logical;
            (word(slot), word(slot + 8) as u16)
        });
        self.load_x87([word(0), word(8), word(16)], &stack);
        self.load_mxcsr(mxcsr);
        let registers = self.vector_registers();
        for (register, lanes) in self.state.zmm[..registers].iter_mut().enumerate() {
            let slot = XMM_OFFSET + 16 * register;
            (lanes[0], lanes[1]) = (word(slot), word(slot + 8));
        }
        Some(())
    }

    /// Take over the first 24 bytes of the legacy region and ST(0) to ST(7).
    fn load_x87(&mut self, environment: [u64; 3], stack: &[(u64, u16); 8]) {
        let [control, instruction, data] = environment;
        let mask = if self.wide_pointers {
            u64::MAX
        } else {
            u32::MAX.into()
        };
        let mut x87 = x87_from_guest_regs(self.state);
        x87.control_word = control as u16;
        x87.status_word = (control >> 16) as u16;
        x87.last_opcode = (control >> 48) as u16 & 0x07FF;
        x87.instr_ptr = instruction & mask;
        x87.data_ptr = data & mask;
        for (logical, &(low, high)) in (0u8..).zip(stack) {
            let physical = x87.physical_index(logical);
            x87.regs[physical] = raw_x87_register(low, high);
        }
        x87.restore_abridged_tag_word((control >> 32) as u8);
        x87_to_guest_regs(self.state, &x87);
        self.vcpu.fpu.load_x87(&x87);
    }

    fn load_mxcsr(&mut self, mxcsr: u32) {
        self.state.mxcsr = mxcsr;
        self.vcpu.mxcsr = mxcsr;
    }

    /// Take over the protection keys. The MMU checks the components behind this
    /// one with the previous keys: the next access takes the new ones from the
    /// register file.
    fn load_pkru(&mut self, pkru: u32) {
        if self.state.pkru == pkru {
            return;
        }
        self.state.pkru = pkru;
        self.vcpu.pkru = pkru;
        // The inline TLB holds pages that the previous keys permitted.
        let mut rflags = self.vcpu.regs.rflags & !flags::bits::AC;
        if self.state.ac_flag != 0 {
            rflags |= flags::bits::AC;
        }
        self.vcpu.prepare_jit_fast_tlbs(rflags, pkru);
    }

    /// Load `LANES` lanes of `registers`, from `FIRST` on, from `offset`, or
    /// clear them.
    fn load_lanes<const FIRST: usize, const LANES: usize>(
        &mut self,
        offset: Option<usize>,
        registers: std::ops::Range<usize>,
    ) -> Option<()> {
        let Some(offset) = offset else {
            for lanes in &mut self.state.zmm[registers] {
                lanes[FIRST..FIRST + LANES].fill(0);
            }
            return Some(());
        };
        let mut image = [[[0u8; 8]; LANES]; 16];
        let used = &mut image[..registers.len()];
        self.read_bytes(offset, used.as_flattened_mut().as_flattened_mut())?;
        for (slot, lanes) in image.iter().zip(&mut self.state.zmm[registers]) {
            for lane in 0..LANES {
                lanes[FIRST + lane] = u64::from_le_bytes(slot[lane]);
            }
        }
        Some(())
    }

    /// Load `component` from `offset`, or give it its initial state.
    fn load_component(&mut self, component: u64, offset: Option<usize>) -> Option<()> {
        let registers = self.vector_registers();
        match component {
            SSE => self.load_lanes::<0, 2>(offset, 0..registers),
            AVX => self.load_lanes::<2, 2>(offset, 0..registers),
            OPMASK => {
                let masks = match offset {
                    Some(offset) => self.read_words(offset)?,
                    None => [0; 8],
                };
                *self.masks() = masks;
                Some(())
            }
            ZMM_HI256 => self.load_lanes::<4, 4>(offset, 0..registers),
            HI16_ZMM if self.state.cs_l == 0 => Some(()),
            HI16_ZMM => self.load_lanes::<0, 8>(offset, 16..32),
            PKRU => {
                let [pkru] = match offset {
                    Some(offset) => self.read_words(offset)?,
                    None => [0],
                };
                self.load_pkru(pkru as u32);
                Some(())
            }
            APX => {
                let registers: [u64; 16] = match offset {
                    Some(offset) => self.read_words(offset)?,
                    None => [0; 16],
                };
                self.state.gpr[16..].copy_from_slice(&registers);
                Some(())
            }
            _ => None,
        }
    }

    /// XRSTOR and XRSTORS (Intel SDM Vol. 1, 13.8 and 13.12). An invalid header
    /// or MXCSR raises #GP, before a register changes.
    fn restore(&mut self, requested: u64, supervisor: bool) -> Option<()> {
        self.open(HEADER_OFFSET, EXTENDED_OFFSET, AccessType::Read)?;
        let [present, compaction, reserved @ ..] = self.read_words::<8>(HEADER_OFFSET)?;
        let is_compacted = compaction & COMPACTED_FORMAT != 0;
        let format = compaction & !COMPACTED_FORMAT;
        let enabled = self.state.xcr0 & COMPONENTS;
        let is_valid = if is_compacted {
            format & !enabled == 0 && present & !compaction == 0 && reserved == [0; 6]
        } else {
            !supervisor && present & !enabled == 0 && compaction == 0 && reserved[0] == 0
        };
        if !is_valid {
            return None;
        }
        // The others receive their initial state.
        let (loaded, offsets) = if is_compacted {
            let loaded = requested & format & present;
            (loaded, compacted_offsets(format))
        } else {
            (requested & present, STANDARD_OFFSETS)
        };
        // The standard form loads MXCSR for AVX as well, also if the area has no
        // SSE state.
        let has_mxcsr = if is_compacted {
            loaded & SSE != 0
        } else {
            requested & (SSE | AVX) != 0
        };

        let mut start = usize::MAX;
        let mut end = 0;
        let mut need = |offset: usize, bytes: usize| {
            if bytes != 0 {
                start = start.min(offset);
                end = end.max(offset + bytes);
            }
        };
        if loaded & X87 != 0 {
            need(0, X87_END);
        }
        if has_mxcsr {
            need(MXCSR_OFFSET, 4);
        }
        if loaded & SSE != 0 {
            need(XMM_OFFSET, 16 * self.vector_registers());
        }
        for (index, &offset) in offsets.iter().enumerate() {
            let (component, _, size) = EXTENDED[index];
            if loaded & component != 0 {
                need(offset, self.component_bytes(component, size));
            }
        }
        if start < end {
            self.open(start, end, AccessType::Read)?;
        }

        let mut environment = [0; 3];
        let mut stack = [(0, 0); 8];
        let mut status = self.state.x87_status_word as u16;
        if loaded & X87 != 0 {
            environment = self.read_words(0)?;
            status = (environment[0] >> 16) as u16;
            for (logical, (low, high)) in stack.iter_mut().enumerate() {
                let mut value = [0; 10];
                self.read_bytes(STACK_OFFSET + 16 * logical, &mut value)?;
                *low = u64::from_le_bytes(*value.first_chunk()?);
                *high = u16::from_le_bytes(*value.last_chunk()?);
            }
        } else if requested & X87 != 0 {
            status = 0;
        }
        let mxcsr = if has_mxcsr {
            let mut bytes = [0; 4];
            self.read_bytes(MXCSR_OFFSET, &mut bytes)?;
            u32::from_le_bytes(bytes)
        } else if is_compacted && requested & SSE != 0 {
            MXCSR_DEFAULT
        } else {
            self.state.mxcsr
        };
        self.accepts(mxcsr, status)?;

        // All reads behind this point are in the pages that `open` has checked.
        if loaded & X87 != 0 {
            self.load_x87(environment, &stack);
        } else if requested & X87 != 0 {
            let mut x87 = x87_from_guest_regs(self.state);
            x87.init();
            x87_to_guest_regs(self.state, &x87);
            self.vcpu.fpu.load_x87(&x87);
        }
        self.load_mxcsr(mxcsr);
        if requested & SSE != 0 {
            let offset = (loaded & SSE != 0).then_some(XMM_OFFSET);
            self.load_component(SSE, offset)?;
        }
        for (index, &offset) in offsets.iter().enumerate() {
            let component = EXTENDED[index].0;
            if requested & component != 0 {
                let offset = (loaded & component != 0).then_some(offset);
                self.load_component(component, offset)?;
            }
        }
        Some(())
    }
}
