//! Load/store, exclusive, atomic, and address-translation execution

mod alignment;
mod fault;
mod range;

use crate::isa::arm::aarch64::cpu::*;
use std::collections::HashSet;
use std::fmt::Debug;

use crate::isa::arm::aarch64::exceptions::{
    ExceptionType, SyndromeRegister, build_spsr, exception_target_el, parse_spsr, vector_offset,
};
use crate::isa::arm::aarch64::gic::{Gic, GicConfig};
use crate::isa::arm::aarch64::mmu::{Mmu, MmuConfig, TranslationFault, TranslationGranule};
use crate::isa::arm::aarch64::sysregs::SystemRegisters;
use crate::isa::arm::aarch64::{NUM_ELS, NUM_GPRS, NUM_SIMD_REGS, sctlr};

use crate::isa::arm::common::cpu::{
    AccessType, ArmCpu, ArmError, ArmException, ArmProfile, ArmVersion, CpuExit, MemoryFaultInfo,
    MemoryFaultType, ProcessorState, WatchpointKind,
};
use crate::isa::arm::common::features::ArmFeatures;
use crate::isa::arm::common::memory::ArmMemory;
use crate::isa::arm::common::sysreg::Aarch64SysRegEncoding;
use crate::vm::vcpu::Aarch64SystemRegisters;

/// Bits [63:56] of an address: the tag top-byte-ignore leaves out of
/// translation.
const TOP_BYTE: u64 = 0xFF00_0000_0000_0000;

impl AArch64Cpu {
    // =========================================================================
    // Memory Access
    // =========================================================================

    /// Fetch an aligned A64 instruction independently of data byte order.
    pub(crate) fn read_instruction_word(&self, va: u64) -> Result<u32, ArmError> {
        self.read_instruction_word_with_pa(va).map(|(word, _)| word)
    }

    pub(super) fn read_instruction_word_with_pa(&self, va: u64) -> Result<(u32, u64), ArmError> {
        let pa = self.translate_address(va, false, true)?;
        let word = self.memory.fetch_u32(pa).map_err(|error| {
            self.physical_memory_error(
                error,
                va,
                pa,
                4,
                crate::isa::arm::common::cpu::AccessType::InstructionFetch,
            )
        })?;
        Ok((word, pa))
    }

    /// Read byte from memory (with MMU translation).
    pub fn mem_read_u8(&self, va: u64) -> Result<u8, ArmError> {
        self.read_data_value(va, 1, self.current_el > 0)
            .map(|value| value as u8)
    }

    /// Read halfword from memory.
    pub fn mem_read_u16(&self, va: u64) -> Result<u16, ArmError> {
        self.read_data_value(va, 2, self.current_el > 0)
            .map(|value| value as u16)
    }

    /// Read word from memory.
    pub fn mem_read_u32(&self, va: u64) -> Result<u32, ArmError> {
        self.read_data_value(va, 4, self.current_el > 0)
            .map(|value| value as u32)
    }

    /// Read doubleword from memory.
    pub fn mem_read_u64(&self, va: u64) -> Result<u64, ArmError> {
        self.read_data_value(va, 8, self.current_el > 0)
    }

    /// Write byte to memory.
    pub fn mem_write_u8(&mut self, va: u64, value: u8) -> Result<(), ArmError> {
        self.write_data_value(va, value as u64, 1, self.current_el > 0)
    }

    /// Write halfword to memory.
    pub fn mem_write_u16(&mut self, va: u64, value: u16) -> Result<(), ArmError> {
        self.write_data_value(va, value as u64, 2, self.current_el > 0)
    }

    /// Write word to memory.
    pub fn mem_write_u32(&mut self, va: u64, value: u32) -> Result<(), ArmError> {
        self.write_data_value(va, value as u64, 4, self.current_el > 0)
    }

    /// Write doubleword to memory.
    pub fn mem_write_u64(&mut self, va: u64, value: u64) -> Result<(), ArmError> {
        self.write_data_value(va, value, 8, self.current_el > 0)
    }

    /// Translate virtual address to physical address, using the privilege level
    /// implied by the current EL (EL0 ⇒ unprivileged, EL1+ ⇒ privileged).
    pub(crate) fn translate_address(
        &self,
        va: u64,
        is_write: bool,
        is_execute: bool,
    ) -> Result<u64, ArmError> {
        self.translate_address_at(va, is_write, is_execute, self.current_el > 0)
    }

    /// Translate as an unprivileged access. PSTATE.UAO lets EL1+ unprivileged
    /// load/store instructions use privileged permissions instead.
    /// Used by LDTR/STTR and the FEAT_LRCPC3 unprivileged pairs
    /// LDTP/STTP/LDTNP/STTNP. (#39)
    pub(crate) fn translate_address_unprivileged(
        &self,
        va: u64,
        is_write: bool,
        is_execute: bool,
    ) -> Result<u64, ArmError> {
        self.translate_address_at(
            va,
            is_write,
            is_execute,
            self.current_el > 0 && self.uao && self.has_uao_ext(),
        )
    }

    /// Whether the top byte of `va` takes no part in a data access in the
    /// translation regime of `el` (`AddrTop` returning 55; `EffectiveTBI`
    /// with `IsInstr` false, `docs/architecture/arm/asl/arm_defs.asl`): the
    /// regime's `TCR_ELx.TBI` for `va`'s half (TBI0 or TBI1 by bit 55 where
    /// the regime has two halves). `TBID` narrows TBI to data accesses, so
    /// it does not matter for this data-address query.
    pub(crate) fn top_byte_ignored(&self, va: u64, el: u8) -> bool {
        let mut controls = self.pauth_controls();
        controls.current_el = el;
        controls.top_byte_ignored(va, true)
    }

    /// The address a data access to `va` translates: with top-byte-ignore
    /// in effect, bits [63:56] follow the regime's sign/zero extension, and
    /// the original tag is kept for
    /// [`Self::retag_fault_address`].
    fn data_address(&self, va: u64) -> u64 {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.top_byte_ignored(va, self.current_el) {
            self.tbi_tag.store(0, Relaxed);
            return va;
        }
        self.tbi_tag.store((va & TOP_BYTE) | 1, Relaxed);
        self.pauth_controls().effective_address(va, true)
    }

    /// The address a data access to `va` in the translation regime of `el`
    /// translates, without remembering the tag.
    pub(crate) fn effective_data_address(&self, va: u64, el: u8) -> u64 {
        let mut controls = self.pauth_controls();
        controls.current_el = el;
        controls.effective_address(va, true)
    }

    /// Restores the tag of a data address whose top byte translation
    /// ignored to the address its fault reports: `FAR_ELx` holds the
    /// address as the instruction formed it.
    pub(crate) fn retag_fault_address(&self, info: &mut MemoryFaultInfo) {
        use crate::isa::arm::common::cpu::AccessType;
        let tag = self.tbi_tag.load(std::sync::atomic::Ordering::Relaxed);
        if tag != 0 && info.access != AccessType::InstructionFetch {
            info.address = (info.address & !TOP_BYTE) | (tag & TOP_BYTE);
        }
    }

    pub(crate) fn translate_address_at(
        &self,
        va: u64,
        is_write: bool,
        is_execute: bool,
        privileged: bool,
    ) -> Result<u64, ArmError> {
        self.translate_address_span(va, is_write, is_execute, privileged)
            .map(|(descriptor, _)| {
                if is_execute {
                    self.instruction_guarded
                        .store(descriptor.gp, std::sync::atomic::Ordering::Relaxed);
                }
                descriptor.pa
            })
    }

    fn translate_address_span(
        &self,
        va: u64,
        is_write: bool,
        is_execute: bool,
        privileged: bool,
    ) -> Result<(crate::isa::arm::aarch64::mmu::AddressDescriptor, u64), ArmError> {
        // Check alignment for execute
        let instruction_mask = if self.aarch32.is_some_and(|state| state.t) {
            1
        } else {
            3
        };
        if is_execute && (va & instruction_mask) != 0 {
            return Err(ArmError::MemoryError(MemoryFaultInfo {
                address: va,
                access: if is_write {
                    crate::isa::arm::common::cpu::AccessType::Write
                } else if is_execute {
                    crate::isa::arm::common::cpu::AccessType::InstructionFetch
                } else {
                    crate::isa::arm::common::cpu::AccessType::Read
                },
                fault_type: MemoryFaultType::Alignment,
                stage2: false,
            }));
        }

        let controls = self.pauth_controls();
        let va = if is_execute {
            controls.branch_address(va)
        } else {
            self.data_address(va)
        };
        // Single-range EL2/EL3 regimes have no sign-extended TTBR1 range.
        // Validate before the generic two-range walker can select TTBR1.
        if self.mmu.is_enabled()
            && !controls.two_ranges()
            && va >> (64 - self.mmu.config().t0sz) != 0
        {
            return Err(ArmError::MemoryError(MemoryFaultInfo {
                address: va,
                access: if is_execute {
                    crate::isa::arm::common::cpu::AccessType::InstructionFetch
                } else if is_write {
                    crate::isa::arm::common::cpu::AccessType::Write
                } else {
                    crate::isa::arm::common::cpu::AccessType::Read
                },
                fault_type: MemoryFaultType::AddressSize,
                stage2: false,
            }));
        }

        // Use MMU if enabled
        match self.mmu.translate_with_span(
            va,
            self.memory.as_ref(),
            is_write,
            is_execute,
            privileged,
            self.current_el,
        ) {
            Ok(mapping) => Ok(mapping),
            Err(fault) => {
                let access = if is_execute {
                    crate::isa::arm::common::cpu::AccessType::InstructionFetch
                } else if is_write {
                    crate::isa::arm::common::cpu::AccessType::Write
                } else {
                    crate::isa::arm::common::cpu::AccessType::Read
                };
                Err(self.translation_fault_to_error(fault, access))
            }
        }
    }

    /// Read a doubleword through unprivileged access translation. See
    /// [`Self::translate_address_unprivileged`]. (#39)
    pub(crate) fn mem_read_u64_unprivileged(&self, va: u64) -> Result<u64, ArmError> {
        self.read_data_value(va, 8, self.current_el > 0 && self.uao && self.has_uao_ext())
    }

    pub(crate) fn mem_read_u8_unprivileged(&self, va: u64) -> Result<u8, ArmError> {
        self.read_data_value(va, 1, self.current_el > 0 && self.uao && self.has_uao_ext())
            .map(|value| value as u8)
    }

    pub(crate) fn mem_read_u16_unprivileged(&self, va: u64) -> Result<u16, ArmError> {
        self.read_data_value(va, 2, self.current_el > 0 && self.uao && self.has_uao_ext())
            .map(|value| value as u16)
    }

    pub(crate) fn mem_read_u32_unprivileged(&self, va: u64) -> Result<u32, ArmError> {
        self.read_data_value(va, 4, self.current_el > 0 && self.uao && self.has_uao_ext())
            .map(|value| value as u32)
    }

    /// Write a doubleword through unprivileged access translation. See
    /// [`Self::translate_address_unprivileged`]. (#39)
    pub(crate) fn mem_write_u64_unprivileged(
        &mut self,
        va: u64,
        value: u64,
    ) -> Result<(), ArmError> {
        self.write_data_value(
            va,
            value,
            8,
            self.current_el > 0 && self.uao && self.has_uao_ext(),
        )
    }

    pub(crate) fn mem_write_u8_unprivileged(&mut self, va: u64, value: u8) -> Result<(), ArmError> {
        self.write_data_value(
            va,
            value as u64,
            1,
            self.current_el > 0 && self.uao && self.has_uao_ext(),
        )
    }

    pub(crate) fn mem_write_u16_unprivileged(
        &mut self,
        va: u64,
        value: u16,
    ) -> Result<(), ArmError> {
        self.write_data_value(
            va,
            value as u64,
            2,
            self.current_el > 0 && self.uao && self.has_uao_ext(),
        )
    }

    pub(crate) fn mem_write_u32_unprivileged(
        &mut self,
        va: u64,
        value: u32,
    ) -> Result<(), ArmError> {
        self.write_data_value(
            va,
            value as u64,
            4,
            self.current_el > 0 && self.uao && self.has_uao_ext(),
        )
    }

    /// Execute load/store instruction.
    pub(crate) fn exec_load_store(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        // SIMD&FP register load/stores (V=1, bit 26) respect FP access controls:
        // lazy FP context switching depends on the first FP touch
        // (including vector loads in memcpy) trapping.
        if (insn >> 26) & 1 != 0 {
            self.check_fp_access(crate::isa::arm::common::fp_access::FpAccessClass::Data)?;
        }

        // Advanced SIMD load/store multiple structures (LD1-4 / ST1-4).
        // bits[31]=0, bits[29:24] = 001100 (no-offset or post-index variant).
        if (insn >> 31) & 1 == 0 && (insn >> 24) & 0x3F == 0b001100 {
            return self.exec_ldst_structures(insn);
        }
        // Advanced SIMD load/store single structure (LD1-4 element, LD1R-LD4R).
        if (insn >> 31) & 1 == 0 && (insn >> 24) & 0x3F == 0b001101 {
            return self.exec_ldst_single(insn);
        }

        let op0 = (insn >> 28) & 0xF;
        let op1 = (insn >> 26) & 0x1;
        let bits_29_27 = (insn >> 27) & 0x7;
        let bit_24 = (insn >> 24) & 0x1;

        // Load/store exclusive: bits[29:27] = 00x, bit[24] = 0
        if bits_29_27 & 0b110 == 0b000 && bit_24 == 0 && op1 == 0 {
            return self.exec_ldst_exclusive(insn);
        }

        // FEAT_LRCPC3 ordered unscaled load/stores: STLUR* / LDAPUR*.
        // These share top-byte space with MTE's 0xD9 encodings, so route the
        // even bits[23:21] ordered forms before the MTE tag handler below.
        if bits_29_27 == 0b011
            && bit_24 == 1
            && op1 == 0
            && matches!((insn >> 21) & 0x7, 0 | 2 | 4 | 6)
        {
            return self.exec_ordered_unscaled(insn);
        }

        // FEAT_MTE tag load/stores: bits[31:24] = 0xD9. Without tag-capable
        // memory the tag side is a no-op, but the architected data side-
        // effects (granule zeroing, writeback, LDG's register write) are
        // honoured. The 16-byte tag granule is TG.
        if (insn >> 24) & 0xFF == 0xD9 {
            const TG: u64 = 16;
            let opc = (insn >> 22) & 0x3;
            let imm9 = (((insn >> 12) & 0x1FF) as i32) << 23 >> 23;
            let op2 = (insn >> 10) & 0x3;
            let rn = ((insn >> 5) & 0x1F) as u8;
            let rt = (insn & 0x1F) as u8;
            let base = if rn == 31 {
                self.checked_sp(if op2 == 0b00 && (opc == 0b01 || opc == 0b11) {
                    crate::isa::arm::common::cpu::AccessType::Read
                } else {
                    crate::isa::arm::common::cpu::AccessType::Write
                })?
            } else {
                self.get_x(rn)
            };
            let off = (imm9 as i64).wrapping_mul(TG as i64);

            // MCSETTAGARRAY/MCGETTAGARRAY use implementation-defined array
            // chunking. In the flat tagless memory model, process one aligned
            // tag granule: writes only advance the base, reads return zero tag
            // data and advance the base unless writeback overlaps the target.
            if op2 == 0b00 && imm9 == 0 && ((insn >> 10) & 0xfff) == 0x800 {
                match opc {
                    0b10 => {
                        let addr = base & !(TG - 1);
                        self.set_gpr_or_sp(rn, addr.wrapping_add(TG));
                        return Ok(CpuExit::Continue);
                    }
                    0b11 => {
                        if rt != 31 {
                            self.set_x(rt, 0);
                        }
                        if rn != rt {
                            let addr = base & !(TG - 1);
                            self.set_gpr_or_sp(rn, addr.wrapping_add(TG));
                        }
                        return Ok(CpuExit::Continue);
                    }
                    _ => {}
                }
            }

            // op2==00 contains LDG and unallocated zeroing/bulk tag forms.
            if op2 == 0b00 {
                if opc != 0b01 {
                    return Err(ArmError::UndefinedInstruction(insn));
                }
                // LDG Xt, [Xn, #imm]: load the allocation tag for the
                // address into Xt's tag field. No tag memory: tag 0.
                let v = self.get_x(rt) & !(0xFu64 << 56);
                self.set_x(rt, v);
                return Ok(CpuExit::Continue);
            }

            // Indexed forms: op2 01=post-index, 10=signed-offset, 11=pre-index.
            let addr = if op2 == 0b01 {
                base
            } else {
                (base as i64).wrapping_add(off) as u64
            } & !(TG - 1);
            // STG (00) / ST2G (10): tag-only stores, no data effect.
            // STZG (01) / STZ2G (11): also zero the granule(s).
            if opc == 0b01 || opc == 0b11 {
                let granules = if opc == 0b11 { 2 } else { 1 };
                for g in 0..granules {
                    for o in (0..TG).step_by(8) {
                        self.mem_write_u64(addr + g * TG + o, 0)?;
                    }
                }
            }
            if op2 == 0b01 || op2 == 0b11 {
                let nb = (base as i64).wrapping_add(off) as u64;
                self.set_gpr_or_sp(rn, nb);
            }
            return Ok(CpuExit::Continue);
        }

        // Load register (literal), integer and SIMD&FP forms:
        // bits[29:27] = 01x, bits[25:24] = 00.
        if bits_29_27 & 0b110 == 0b010 && (insn >> 24) & 0x3 == 0 {
            return self.exec_ldr_literal(insn);
        }

        // Load/store pair: bits[29:27] = 10x (post-index, offset, pre-index)
        // bit[28] = 0 distinguishes pair from single register
        if bits_29_27 & 0b110 == 0b100 {
            return self.exec_ldst_pair(insn);
        }

        // Load/store single register: bits[29:27] = 11x
        if bits_29_27 & 0b110 == 0b110 {
            return self.exec_ldst_reg(insn);
        }

        // Fallback to single register for any remaining cases
        self.exec_ldst_reg(insn)
    }

    // Load/Store implementations
    /// Execute Load/Store Exclusive instructions (LDXR, STXR, LDAXR, STLXR, etc.)
    ///
    /// Encoding (from ASL):
    /// 31:30 size (00=8-bit, 01=16-bit, 10=32-bit, 11=64-bit)
    /// 29:24 001000
    /// 23:23 o2 (pair indicator)
    /// 22:22 L (0=store, 1=load)
    /// 21:21 o1
    /// 20:16 Rs (status register for store)
    /// 15:15 o0 (1=acquire/release semantics)
    /// 14:10 Rt2 (for pair)
    /// 9:5   Rn (base register)
    /// 4:0   Rt (data register)
    pub(crate) fn exec_ldst_exclusive(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let size = (insn >> 30) & 0x3;
        let o2 = (insn >> 23) & 0x1; // 1 = pair
        let l = (insn >> 22) & 0x1; // 1 = load, 0 = store
        let o1 = (insn >> 21) & 0x1;
        let rs = ((insn >> 16) & 0x1F) as u8;
        let o0 = (insn >> 15) & 0x1; // 1 = acquire/release
        let rt2 = ((insn >> 10) & 0x1F) as u8;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rt = (insn & 0x1F) as u8;

        // CAS/CASA/CASL/CASAL (FEAT_LSE): o2==1 (bit23) and o1==1 (bit21).
        // Real host atomic compare-and-swap preserving Acquire (L=bit22) / Release (o0=bit15).
        if o2 == 1 && o1 == 1 {
            if rt2 != 31 {
                return Err(ArmError::UndefinedInstruction(insn));
            }
            let bits = 8u32 << size;
            let width = 1usize << size;
            let m = elem_mask(bits);
            let addr = if rn == 31 {
                self.checked_sp(crate::isa::arm::common::cpu::AccessType::Write)?
            } else {
                self.get_x(rn)
            };
            let order = match (l != 0, o0 != 0) {
                (true, true) => std::sync::atomic::Ordering::SeqCst,
                (true, false) => std::sync::atomic::Ordering::Acquire,
                (false, true) => std::sync::atomic::Ordering::Release,
                (false, false) => std::sync::atomic::Ordering::Relaxed,
            };
            let compare = self.get_x(rs) & m;
            let newval = self.get_x(rt) & m;
            let old = if !self.memory.is_big_endian() && (addr & 0xFFF) + (width as u64) <= 4096 {
                let pa = self.translate_address(addr, true, false)?;
                self.memory
                    .atomic_cas_le(pa, width, compare, newval, order)?
                    .0
            } else {
                let old = match size {
                    0 => self.mem_read_u8(addr)? as u64,
                    1 => self.mem_read_u16(addr)? as u64,
                    2 => self.mem_read_u32(addr)? as u64,
                    _ => self.mem_read_u64(addr)?,
                };
                if (old & m) == compare {
                    match size {
                        0 => self.mem_write_u8(addr, newval as u8)?,
                        1 => self.mem_write_u16(addr, newval as u16)?,
                        2 => self.mem_write_u32(addr, newval as u32)?,
                        _ => self.mem_write_u64(addr, newval)?,
                    }
                }
                if order != std::sync::atomic::Ordering::Relaxed {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                }
                old
            };
            if size == 3 {
                self.set_x(rs, old);
            } else {
                self.set_w(rs, old as u32);
            }
            return Ok(CpuExit::Continue);
        }

        // CASP/CASPA/CASPL/CASPAL (FEAT_LSE): atomic compare-and-swap pair.
        if o2 == 0 && o1 == 1 && (insn >> 31) & 1 == 0 {
            if rt2 != 31 || rs == 31 || rt == 31 || (rs & 1) != 0 || (rt & 1) != 0 {
                return Err(ArmError::UndefinedInstruction(insn));
            }
            let sz = (insn >> 30) & 1; // 0 = 32-bit pair, 1 = 64-bit pair
            let elsize = if sz == 0 { 4usize } else { 8usize };
            let total = elsize * 2;
            let addr = if rn == 31 {
                self.checked_sp(crate::isa::arm::common::cpu::AccessType::Write)?
            } else {
                self.get_x(rn)
            };
            if sz == 1 && (addr & 0xF) != 0 {
                return Err(ArmError::MemoryError(MemoryFaultInfo {
                    address: addr,
                    access: crate::isa::arm::common::cpu::AccessType::Write,
                    fault_type: MemoryFaultType::Alignment,
                    stage2: false,
                }));
            }
            let order = match (l != 0, o0 != 0) {
                (true, true) => std::sync::atomic::Ordering::SeqCst,
                (true, false) => std::sync::atomic::Ordering::Acquire,
                (false, true) => std::sync::atomic::Ordering::Release,
                (false, false) => std::sync::atomic::Ordering::Relaxed,
            };
            let s = rs as usize;
            let t = rt as usize;
            let s1 = self.get_x(rs);
            let s2 = self.get_x((s + 1) as u8);
            let t1 = self.get_x(rt);
            let t2 = self.get_x((t + 1) as u8);
            let (lo, hi) =
                if !self.memory.is_big_endian() && (addr & 0xFFF) + (total as u64) <= 4096 {
                    let pa = self.translate_address(addr, true, false)?;
                    self.memory
                        .atomic_cas_pair_le(pa, elsize, (s1, s2), (t1, t2), order)?
                        .0
                } else if sz == 0 {
                    let hi_addr = addr.wrapping_add(4);
                    let lo = self.mem_read_u32(addr)?;
                    let hi = self.mem_read_u32(hi_addr)?;
                    if lo == s1 as u32 && hi == s2 as u32 {
                        self.mem_write_u32(addr, t1 as u32)?;
                        self.mem_write_u32(hi_addr, t2 as u32)?;
                    }
                    if order != std::sync::atomic::Ordering::Relaxed {
                        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    }
                    (u64::from(lo), u64::from(hi))
                } else {
                    let hi_addr = addr.wrapping_add(8);
                    let lo = self.mem_read_u64(addr)?;
                    let hi = self.mem_read_u64(hi_addr)?;
                    if lo == s1 && hi == s2 {
                        self.mem_write_u64(addr, t1)?;
                        self.mem_write_u64(hi_addr, t2)?;
                    }
                    if order != std::sync::atomic::Ordering::Relaxed {
                        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    }
                    (lo, hi)
                };
            if sz == 0 {
                self.set_w(rs, lo as u32);
                self.set_w((s + 1) as u8, hi as u32);
            } else {
                self.set_x(rs, lo);
                self.set_x((s + 1) as u8, hi);
            }
            return Ok(CpuExit::Continue);
        }

        // LDAR/STLR (and LDARB/LDARH/STLRB/STLRH, LDLAR/STLLR): ordered
        // RCsc accesses. Use SeqCst for STLR so STLR -> LDAR Store-Load
        // ordering holds even on x86-64 TSO hosts.
        if o2 == 1 && o1 == 0 {
            let width = 1usize << size;
            let address = if rn == 31 {
                self.checked_sp(if l == 1 {
                    crate::isa::arm::common::cpu::AccessType::Read
                } else {
                    crate::isa::arm::common::cpu::AccessType::Write
                })?
            } else {
                self.get_x(rn)
            };
            let pa = self.translate_address(address, l == 0, false)?;
            if l == 1 {
                let val = if !self.memory.is_big_endian() {
                    self.memory
                        .atomic_load_le(pa, width, std::sync::atomic::Ordering::Acquire)?
                } else {
                    let v = match size {
                        0 => self.memory.read_u8(pa)? as u64,
                        1 => self.memory.read_u16(pa)? as u64,
                        2 => self.memory.read_u32(pa)? as u64,
                        _ => self.memory.read_u64(pa)?,
                    };
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                    v
                };
                if size == 3 {
                    self.set_x(rt, val);
                } else {
                    self.set_w(rt, val as u32);
                }
            } else {
                let val = if rt == 31 { 0 } else { self.get_x(rt) };
                if !self.memory.is_big_endian() {
                    self.memory.atomic_store_le(
                        pa,
                        width,
                        val,
                        std::sync::atomic::Ordering::SeqCst,
                    )?;
                } else {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                    match size {
                        0 => self.memory.write_u8(pa, val as u8)?,
                        1 => self.memory.write_u16(pa, val as u16)?,
                        2 => self.memory.write_u32(pa, val as u32)?,
                        _ => self.memory.write_u64(pa, val)?,
                    }
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                }
            }
            return Ok(CpuExit::Continue);
        }

        // Pair exclusive ops (LDXP/STXP/LDAXP/STLXP) are flagged by o1 (bit21);
        // single LDXR/STXR have o1==0.
        let is_pair = o1 == 1;
        let is_load = l == 1;
        let is_ordered = o0 == 1; // acquire/release semantics (LDAXR/STLXR)

        // Element size in bytes
        let elsize = 1usize << size; // 1, 2, 4, or 8 bytes
        let datasize = if is_pair { elsize * 2 } else { elsize };

        // Get address from base register
        let address = if rn == 31 {
            // SP - check alignment
            self.checked_sp(if is_load {
                AccessType::Read
            } else {
                AccessType::Write
            })?
        } else {
            self.get_x(rn)
        };

        if address & (datasize as u64 - 1) != 0 {
            return Err(ArmError::MemoryError(MemoryFaultInfo {
                address,
                access: if is_load {
                    AccessType::Read
                } else {
                    AccessType::Write
                },
                fault_type: MemoryFaultType::Alignment,
                stage2: false,
            }));
        }
        if is_load && is_pair && rt == rt2 {
            return Err(ArmError::UndefinedInstruction(insn));
        }
        let pa = self.translate_address(address, !is_load, false)?;
        // Arm ASL MemOp_LOAD/STORE and ExclusiveMonitorsPass require the
        // monitor decision and associated memory transaction to agree. The
        // bridge owns their shared physical-memory exclusion boundary.
        let big_endian = self.memory.is_big_endian();
        if is_ordered && !is_load {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        }
        if is_load {
            let data = self.memory.read_exclusive(pa, datasize)?;
            for (index, bytes) in data.chunks_exact(elsize).enumerate() {
                let mut word = [0; 8];
                let value = if big_endian {
                    word[8 - elsize..].copy_from_slice(bytes);
                    u64::from_be_bytes(word)
                } else {
                    word[..elsize].copy_from_slice(bytes);
                    u64::from_le_bytes(word)
                };
                let register = if index == 0 { rt } else { rt2 };
                if elsize == 8 {
                    self.set_x(register, value);
                } else {
                    self.set_w(register, value as u32);
                }
            }
        } else {
            let mut data = Vec::with_capacity(datasize);
            for register in [rt, rt2].into_iter().take(if is_pair { 2 } else { 1 }) {
                let value = self.get_x(register);
                if big_endian {
                    data.extend_from_slice(&value.to_be_bytes()[8 - elsize..]);
                } else {
                    data.extend_from_slice(&value.to_le_bytes()[..elsize]);
                }
            }
            let written = self.memory.write_exclusive(pa, &data)?;
            self.set_w(rs, u32::from(!written));
        }
        if is_ordered && is_load {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        }

        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_ldr_literal(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let opc = (insn >> 30) & 0x3;
        let v = (insn >> 26) & 1;
        let imm19 = ((insn >> 5) & 0x7FFFF) as i64;
        let rt = (insn & 0x1F) as u8;

        let offset = ((imm19 << 45) >> 43) as i64;
        let address = ((self.pc as i64).wrapping_sub(4).wrapping_add(offset)) as u64;

        if v != 0 {
            // LDR (literal, SIMD&FP): opc selects S/D/Q; opc=11 unallocated.
            let bytes = match opc {
                0b00 => 4usize,
                0b01 => 8,
                0b10 => 16,
                _ => return Err(ArmError::UndefinedInstruction(insn)),
            };
            let mut buf = [0u8; 16];
            for (i, b) in buf.iter_mut().enumerate().take(bytes) {
                *b = self.mem_read_u8(address + i as u64)?;
            }
            self.v[rt as usize] = u128::from_le_bytes(buf);
            return Ok(CpuExit::Continue);
        }

        match opc {
            0b00 => {
                // LDR (32-bit)
                let value = self.mem_read_u32(address)?;
                self.set_w(rt, value);
            }
            0b01 => {
                // LDR (64-bit)
                let value = self.mem_read_u64(address)?;
                self.set_x(rt, value);
            }
            0b10 => {
                // LDRSW
                let value = self.mem_read_u32(address)? as i32 as i64 as u64;
                self.set_x(rt, value);
            }
            0b11 => {
                // PRFM - prefetch, NOP
                return Ok(CpuExit::Continue);
            }
            _ => unreachable!(),
        }

        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_ldst_pair(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let opc = (insn >> 30) & 0x3;
        let v = (insn >> 26) & 1;
        let mode = (insn >> 23) & 0x3; // 00=no-alloc, 01=post, 10=signed, 11=pre
        let l = (insn >> 22) & 1; // 0=store, 1=load
        let imm7 = ((insn >> 15) & 0x7F) as i32;
        let rt2 = ((insn >> 10) & 0x1F) as u8;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rt = (insn & 0x1F) as u8;

        // Element (per-register) size in bytes and whether LDPSW sign-extends.
        let (bytes, ldpsw) = if v != 0 {
            let b = match opc {
                0b00 => 4usize, // S
                0b01 => 8,      // D
                0b10 => 16,     // Q
                _ => return Err(ArmError::UndefinedInstruction(insn)),
            };
            (b, false)
        } else {
            match opc {
                0b00 => (4usize, false), // 32-bit
                0b01 => (4, true),       // LDPSW (load only)
                0b10 => (8, false),      // 64-bit
                // STTP/LDTP/STTNP/LDTNP (FEAT_LRCPC3 unprivileged pair):
                // privilege-checking aside, plain 64-bit pair semantics.
                0b11 => (8, false),
                _ => unreachable!(),
            }
        };
        if v == 0 && opc == 0b01 && mode == 0b00 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        // opc=0b11, V=0 is the FEAT_LRCPC3 unprivileged 64-bit pair (LDTP/STTP/
        // LDTNP/STTNP): its memory accesses are checked at EL0 even when run at
        // EL1, so route them through the unprivileged translation. (#39)
        let unpriv = v == 0 && opc == 0b11;
        if unpriv && !self.config.features.contains(ArmFeatures::RCPC3) {
            return Err(ArmError::UndefinedInstruction(insn));
        }
        // opc=01, V=0 splits by the L bit: L=1 is LDPSW, L=0 is STGP
        // (FEAT_MTE store-allocation-tag pair). STGP stores two 64-bit
        // registers; the tag write is a no-op in our flat memory model, and
        // its immediate is scaled by the 16-byte tag granule (LSL #4).
        // STGP has no no-allocate (STNP-style) form.
        let stgp = v == 0 && opc == 0b01 && l == 0 && mode != 0b00;
        if stgp {
            let off = (((imm7 << 25) >> 25) as i64) * 16;
            let base = if rn == 31 {
                self.checked_sp(crate::isa::arm::common::cpu::AccessType::Write)?
            } else {
                self.get_x(rn)
            };
            let addr = if mode == 0b01 {
                base
            } else {
                (base as i64).wrapping_add(off) as u64
            };
            self.mem_write_u64(addr, self.get_x(rt))?;
            self.mem_write_u64(addr.wrapping_add(8), self.get_x(rt2))?;
            if mode == 0b01 || mode == 0b11 {
                let nb = (base as i64).wrapping_add(off) as u64;
                if rn == 31 {
                    self.set_current_sp(nb);
                } else {
                    self.set_x(rn, nb);
                }
            }
            return Ok(CpuExit::Continue);
        }
        if ldpsw && l == 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }
        if l != 0 && rt == rt2 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        let offset = (((imm7 << 25) >> 25) as i64) * (bytes as i64);
        let wback = mode == 0b01 || mode == 0b11;
        let postindex = mode == 0b01;

        let base = if rn == 31 {
            self.checked_sp(if l != 0 {
                crate::isa::arm::common::cpu::AccessType::Read
            } else {
                crate::isa::arm::common::cpu::AccessType::Write
            })?
        } else {
            self.get_x(rn)
        };
        let address = if postindex {
            base
        } else {
            (base as i64).wrapping_add(offset) as u64
        };
        let addr2 = address.wrapping_add(bytes as u64);

        if v != 0 {
            if l != 0 {
                let mut b1 = [0u8; 16];
                let mut b2 = [0u8; 16];
                for i in 0..bytes {
                    b1[i] = self.mem_read_u8(address + i as u64)?;
                    b2[i] = self.mem_read_u8(addr2 + i as u64)?;
                }
                self.v[rt as usize] = u128::from_le_bytes(b1);
                self.v[rt2 as usize] = u128::from_le_bytes(b2);
            } else {
                let v1 = self.v[rt as usize].to_le_bytes();
                let v2 = self.v[rt2 as usize].to_le_bytes();
                for i in 0..bytes {
                    self.mem_write_u8(address + i as u64, v1[i])?;
                    self.mem_write_u8(addr2 + i as u64, v2[i])?;
                }
            }
        } else if bytes == 4 {
            if l != 0 {
                let val1 = self.mem_read_u32(address)?;
                let val2 = self.mem_read_u32(addr2)?;
                if ldpsw {
                    self.set_x(rt, val1 as i32 as i64 as u64);
                    self.set_x(rt2, val2 as i32 as i64 as u64);
                } else {
                    self.set_w(rt, val1);
                    self.set_w(rt2, val2);
                }
            } else {
                self.mem_write_u32(address, self.get_w(rt))?;
                self.mem_write_u32(addr2, self.get_w(rt2))?;
            }
        } else if l != 0 {
            let (v1, v2) = if unpriv {
                (
                    self.mem_read_u64_unprivileged(address)?,
                    self.mem_read_u64_unprivileged(addr2)?,
                )
            } else {
                (self.mem_read_u64(address)?, self.mem_read_u64(addr2)?)
            };
            self.set_x(rt, v1);
            self.set_x(rt2, v2);
        } else if unpriv {
            self.mem_write_u64_unprivileged(address, self.get_x(rt))?;
            self.mem_write_u64_unprivileged(addr2, self.get_x(rt2))?;
        } else {
            self.mem_write_u64(address, self.get_x(rt))?;
            self.mem_write_u64(addr2, self.get_x(rt2))?;
        }

        let suppress_load_wback = l != 0 && v == 0 && rn != 31 && (rn == rt || rn == rt2);
        if wback && !suppress_load_wback {
            let new_base = (base as i64).wrapping_add(offset) as u64;
            if rn == 31 {
                self.set_current_sp(new_base);
            } else {
                self.set_x(rn, new_base);
            }
        }

        Ok(CpuExit::Continue)
    }

    /// Advanced SIMD load/store single structure: one element to/from a lane of
    /// `selem` consecutive registers (LD1-LD4 by element), and the replicating
    /// loads LD1R-LD4R (broadcast one element across all lanes).
    pub(crate) fn exec_ldst_single(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let q = (insn >> 30) & 1;
        let post = (insn >> 23) & 1;
        let l = (insn >> 22) & 1;
        let r = (insn >> 21) & 1;
        let rm = ((insn >> 16) & 0x1F) as u8;
        let opcode = (insn >> 13) & 0x7;
        let s_bit = (insn >> 12) & 1;
        let size = (insn >> 10) & 0x3;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rt = (insn & 0x1F) as usize;

        // No-offset form (post==0): the Rm field (bits[20:16]) is reserved and
        // must be 0. A non-zero Rm here is an unallocated encoding that must
        // trap rather than execute a memory access.
        if post == 0 && rm != 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        let scale = opcode >> 1; // bits[15:14]
        let selem = (((opcode & 1) << 1) | r) as usize + 1;

        let (esize, index, replicate) = match scale {
            0b00 => (8u32, ((q << 3) | (s_bit << 2) | size) as usize, false),
            0b01 => {
                if size & 1 != 0 {
                    return Err(ArmError::UndefinedInstruction(insn));
                }
                (16, ((q << 2) | (s_bit << 1) | (size >> 1)) as usize, false)
            }
            0b10 => {
                if size & 2 != 0 {
                    return Err(ArmError::UndefinedInstruction(insn));
                }
                if size & 1 == 0 {
                    (32, ((q << 1) | s_bit) as usize, false)
                } else {
                    if s_bit != 0 {
                        return Err(ArmError::UndefinedInstruction(insn));
                    }
                    (64, q as usize, false)
                }
            }
            _ => {
                // Replicate (LD1R-LD4R): load-only, S must be 0.
                if l == 0 || s_bit != 0 {
                    return Err(ArmError::UndefinedInstruction(insn));
                }
                (8u32 << size, 0usize, true)
            }
        };
        let ebytes = (esize / 8) as u64;
        let datasize = if q == 1 { 16usize } else { 8 };
        let emask = elem_mask_u128(esize);

        let base = if rn == 31 {
            self.checked_sp(if l != 0 {
                crate::isa::arm::common::cpu::AccessType::Read
            } else {
                crate::isa::arm::common::cpu::AccessType::Write
            })?
        } else {
            self.get_x(rn)
        };
        let mut addr = base;

        for sct in 0..selem {
            let reg = (rt + sct) % 32;
            if replicate {
                let mut bytes = [0u8; 8];
                for (b, slot) in bytes.iter_mut().enumerate().take(ebytes as usize) {
                    *slot = self.mem_read_u8(addr + b as u64)?;
                }
                let val = u64::from_le_bytes(bytes) as u128 & emask;
                let elements = datasize / ebytes as usize;
                let mut result = 0u128;
                for e in 0..elements {
                    result |= val << (e * esize as usize);
                }
                self.v[reg] = result;
            } else {
                let shift = index * esize as usize;
                if l != 0 {
                    let mut bytes = [0u8; 8];
                    for (b, slot) in bytes.iter_mut().enumerate().take(ebytes as usize) {
                        *slot = self.mem_read_u8(addr + b as u64)?;
                    }
                    let val = u64::from_le_bytes(bytes) as u128 & emask;
                    self.v[reg] = (self.v[reg] & !(emask << shift)) | (val << shift);
                } else {
                    let val = (self.v[reg] >> shift) & emask;
                    for b in 0..ebytes as usize {
                        self.mem_write_u8(addr + b as u64, (val >> (b * 8)) as u8)?;
                    }
                }
            }
            addr += ebytes;
        }

        if post != 0 {
            let inc = if rm == 31 {
                selem as u64 * ebytes
            } else {
                self.get_x(rm)
            };
            let new = base.wrapping_add(inc);
            if rn == 31 {
                self.set_current_sp(new);
            } else {
                self.set_x(rn, new);
            }
        }
        Ok(CpuExit::Continue)
    }

    /// Advanced SIMD load/store multiple structures: LD1/ST1 (1-4 registers),
    /// LD2/ST2, LD3/ST3, LD4/ST4 (de-interleaving). Contiguous, optional
    /// post-index writeback.
    pub(crate) fn exec_ldst_structures(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let q = (insn >> 30) & 1;
        let post = (insn >> 23) & 1;
        let l = (insn >> 22) & 1;
        let rm = ((insn >> 16) & 0x1F) as u8;
        let opcode = (insn >> 12) & 0xF;
        let size = (insn >> 10) & 0x3;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rt = (insn & 0x1F) as usize;

        // No-offset form (post==0): bits[20:16] are reserved and must be 0.
        if post == 0 && rm != 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        // (rpt, selem): number of register groups and structure size.
        let (rpt, selem): (usize, usize) = match opcode {
            0b0000 => (1, 4), // LD4/ST4
            0b0010 => (4, 1), // LD1 x4
            0b0100 => (1, 3), // LD3/ST3
            0b0110 => (3, 1), // LD1 x3
            0b0111 => (1, 1), // LD1 x1
            0b1000 => (1, 2), // LD2/ST2
            0b1010 => (2, 1), // LD1 x2
            _ => return Err(ArmError::UndefinedInstruction(insn)),
        };
        // A single 64-bit element (1D, size=11 with Q=0) is only valid when the
        // structure spans a single register per group.
        if size == 0b11 && q == 0 && selem != 1 && rpt == 1 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        let esize = 8u32 << size; // bits
        let ebytes = (esize / 8) as u64;
        let datasize = if q == 1 { 16usize } else { 8 };
        let elements = datasize / ebytes as usize;
        let nregs = rpt * selem;

        let base = if rn == 31 {
            self.checked_sp(if l != 0 {
                crate::isa::arm::common::cpu::AccessType::Read
            } else {
                crate::isa::arm::common::cpu::AccessType::Write
            })?
        } else {
            self.get_x(rn)
        };
        let mut addr = base;

        // Loads rewrite each touched register fully (upper bits zeroed for Q=0).
        if l != 0 {
            for i in 0..nregs {
                self.v[(rt + i) % 32] = 0;
            }
        }
        let emask = elem_mask_u128(esize);
        for r in 0..rpt {
            for e in 0..elements {
                for sct in 0..selem {
                    let reg = (rt + r * selem + sct) % 32;
                    let shift = e * esize as usize;
                    if l != 0 {
                        let mut bytes = [0u8; 8];
                        for (b, slot) in bytes.iter_mut().enumerate().take(ebytes as usize) {
                            *slot = self.mem_read_u8(addr.wrapping_add(b as u64))?;
                        }
                        let val = u64::from_le_bytes(bytes) as u128 & emask;
                        self.v[reg] = (self.v[reg] & !(emask << shift)) | (val << shift);
                    } else {
                        let val = (self.v[reg] >> shift) & emask;
                        for b in 0..ebytes as usize {
                            self.mem_write_u8(addr.wrapping_add(b as u64), (val >> (b * 8)) as u8)?;
                        }
                    }
                    addr = addr.wrapping_add(ebytes);
                }
            }
        }

        if post != 0 {
            let inc = if rm == 31 {
                (nregs * elements) as u64 * ebytes
            } else {
                self.get_x(rm)
            };
            let new = base.wrapping_add(inc);
            if rn == 31 {
                self.set_current_sp(new);
            } else {
                self.set_x(rn, new);
            }
        }
        Ok(CpuExit::Continue)
    }

    /// Atomic memory operations (FEAT_LSE): LDADD/LDCLR/LDEOR/LDSET/LDSMAX/
    /// LDSMIN/LDUMAX/LDUMIN, SWP, and FEAT_LRCPC LDAPR.
    /// Executes real host atomic operations on shared RAM with exact A/R ordering.
    pub(crate) fn exec_atomic_memop(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        use crate::vm::memory::atomic_ram::RamAtomicOp;
        let size = (insn >> 30) & 0x3;
        let acq = ((insn >> 23) & 1) != 0;
        let rel = ((insn >> 22) & 1) != 0;
        let rs = ((insn >> 16) & 0x1F) as u8;
        let o3 = (insn >> 15) & 1;
        let opc = (insn >> 12) & 0x7;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rt = (insn & 0x1F) as u8;
        let bits = 8u32 << size;
        let width = 1usize << size;
        let m = elem_mask(bits);

        let addr = if rn == 31 {
            self.checked_sp(crate::isa::arm::common::cpu::AccessType::Read)?
        } else {
            self.get_x(rn)
        };

        // LDAPR/LDAPRB/LDAPRH (FEAT_LRCPC): load-acquire RCpc (no store!).
        if o3 == 1 && opc == 0b100 && rs == 31 && acq && !rel {
            let val = if !self.memory.is_big_endian() && (addr & 0xFFF) + (width as u64) <= 4096 {
                let pa = self.translate_address(addr, false, false)?;
                self.memory
                    .atomic_load_le(pa, width, std::sync::atomic::Ordering::Acquire)?
            } else {
                let v = match size {
                    0 => self.mem_read_u8(addr)? as u64,
                    1 => self.mem_read_u16(addr)? as u64,
                    2 => self.mem_read_u32(addr)? as u64,
                    _ => self.mem_read_u64(addr)?,
                };
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                v
            };
            if size == 3 {
                self.set_x(rt, val);
            } else {
                self.set_w(rt, val as u32);
            }
            return Ok(CpuExit::Continue);
        }

        let (ram_op, operand) = if o3 == 1 {
            if opc == 0 {
                (RamAtomicOp::Swap, self.get_x(rs) & m)
            } else {
                return Err(ArmError::UndefinedInstruction(insn));
            }
        } else {
            let op_val = self.get_x(rs) & m;
            match opc {
                0b000 => (RamAtomicOp::Add, op_val),
                0b001 => (RamAtomicOp::And, (!op_val) & m), // LDCLR = old & !operand
                0b010 => (RamAtomicOp::Xor, op_val),
                0b011 => (RamAtomicOp::Or, op_val),
                0b100 => (RamAtomicOp::Max, op_val),
                0b101 => (RamAtomicOp::Min, op_val),
                0b110 => (RamAtomicOp::Umax, op_val),
                0b111 => (RamAtomicOp::Umin, op_val),
                _ => return Err(ArmError::UndefinedInstruction(insn)),
            }
        };

        let order = match (acq && rt != 31, rel) {
            (true, true) => std::sync::atomic::Ordering::SeqCst,
            (true, false) => std::sync::atomic::Ordering::Acquire,
            (false, true) => std::sync::atomic::Ordering::Release,
            (false, false) => std::sync::atomic::Ordering::Relaxed,
        };

        let old = if !self.memory.is_big_endian() && (addr & 0xFFF) + (width as u64) <= 4096 {
            let pa = self.translate_address(addr, true, false)?;
            self.memory
                .atomic_rmw_le(pa, width, ram_op, operand, order)?
        } else {
            let old = match size {
                0 => self.mem_read_u8(addr)? as u64,
                1 => self.mem_read_u16(addr)? as u64,
                2 => self.mem_read_u32(addr)? as u64,
                _ => self.mem_read_u64(addr)?,
            };
            let new = ram_op.apply(old, operand, width) & m;
            match size {
                0 => self.mem_write_u8(addr, new as u8)?,
                1 => self.mem_write_u16(addr, new as u16)?,
                2 => self.mem_write_u32(addr, new as u32)?,
                _ => self.mem_write_u64(addr, new)?,
            }
            if order != std::sync::atomic::Ordering::Relaxed {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            }
            old
        };

        if rt != 31 {
            if size == 3 {
                self.set_x(rt, old);
            } else {
                self.set_w(rt, old as u32);
            }
        }
        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_ldst_reg(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let size = (insn >> 30) & 0x3;
        let v = (insn >> 26) & 1;
        let opc = (insn >> 22) & 0x3;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rt = (insn & 0x1F) as u8;

        // Atomic memory operations (FEAT_LSE): bit24=0, bit21=1, bits[11:10]=00.
        if v == 0 && (insn >> 24) & 1 == 0 && (insn >> 21) & 1 == 1 && (insn >> 10) & 0x3 == 0 {
            return self.exec_atomic_memop(insn);
        }

        // Load register (pac): LDRAA/LDRAB, size=11, bit24=0, bit21=1,
        // bits[11:10]=W1.
        if v == 0
            && size == 0b11
            && (insn >> 24) & 1 == 0
            && (insn >> 21) & 1 == 1
            && (insn >> 10) & 1 == 1
        {
            return self.exec_ldraa(insn);
        }

        if v != 0 {
            // SIMD/FP load/store: access size is 1 << ((opc<1>:size)).
            let scale = (((opc >> 1) & 1) << 2) | size;
            if scale > 4 {
                return Err(ArmError::UndefinedInstruction(insn));
            }
            let bit24 = (insn >> 24) & 1;
            let bit21 = (insn >> 21) & 1;
            let op2 = (insn >> 10) & 0x3;
            if bit24 == 0 && bit21 == 0 && op2 == 0b10 {
                return Err(ArmError::UndefinedInstruction(insn));
            }
            // Register-offset form: the extend option must have bit 1 set
            // (UXTW/LSL/SXTW/SXTX); other options are unallocated.
            if bit24 == 0 && bit21 == 1 && op2 == 0b10 {
                let option = (insn >> 13) & 0x7;
                if option & 0b010 == 0 {
                    return Err(ArmError::UndefinedInstruction(insn));
                }
            }
            let access = 1usize << scale;
            let is_load = (opc & 1) == 1;
            let (address, wback, wback_value) = self.decode_address(
                insn,
                rn,
                scale,
                if is_load {
                    crate::isa::arm::common::cpu::AccessType::Read
                } else {
                    crate::isa::arm::common::cpu::AccessType::Write
                },
            )?;
            if is_load {
                let mut bytes = [0u8; 16];
                for (i, b) in bytes.iter_mut().enumerate().take(access) {
                    *b = self.mem_read_u8(address + i as u64)?;
                }
                self.v[rt as usize] = u128::from_le_bytes(bytes);
            } else {
                let val = self.v[rt as usize].to_le_bytes();
                for (i, b) in val.iter().enumerate().take(access) {
                    self.mem_write_u8(address + i as u64, *b)?;
                }
            }
            if wback {
                if rn == 31 {
                    self.set_current_sp(wback_value);
                } else {
                    self.set_x(rn, wback_value);
                }
            }
            return Ok(CpuExit::Continue);
        }

        let bit24 = (insn >> 24) & 1;
        let bit21 = (insn >> 21) & 1;
        let op2 = (insn >> 10) & 0x3;
        if size == 0b11 && opc >= 0b10 {
            let is_unsigned_offset = bit24 == 1;
            let is_signed_offset = bit24 == 0 && bit21 == 0 && op2 == 0b00;
            let is_register_offset = bit24 == 0 && bit21 == 1 && op2 == 0b10;

            if opc == 0b10 && (is_unsigned_offset || is_signed_offset || is_register_offset) {
                if is_register_offset {
                    let option = ((insn >> 13) & 0x7) as u8;
                    if option & 0b010 == 0 {
                        return Err(ArmError::UndefinedInstruction(insn));
                    }
                }
                return Ok(CpuExit::Continue);
            }

            return Err(ArmError::UndefinedInstruction(insn));
        }
        if size == 0b10 && opc == 0b11 {
            return Err(ArmError::UndefinedInstruction(insn));
        }
        if bit24 == 0 && bit21 == 1 && op2 == 0b10 {
            let option = ((insn >> 13) & 0x7) as u8;
            if option & 0b010 == 0 {
                return Err(ArmError::UndefinedInstruction(insn));
            }
        }

        // Determine addressing mode
        let unprivileged = bit24 == 0 && bit21 == 0 && op2 == 0b10;
        let is_load = (opc & 1) != 0 || opc == 0b10;
        let is_signed = opc >= 0b10;
        let (address, wback, wback_value) = self.decode_address(
            insn,
            rn,
            size,
            if is_load {
                crate::isa::arm::common::cpu::AccessType::Read
            } else {
                crate::isa::arm::common::cpu::AccessType::Write
            },
        )?;

        if is_load {
            let value = match size {
                0b00 => {
                    let v = if unprivileged {
                        self.mem_read_u8_unprivileged(address)?
                    } else {
                        self.mem_read_u8(address)?
                    };
                    if is_signed && opc == 0b11 {
                        v as i8 as i64 as u64
                    } else if is_signed {
                        v as i8 as i32 as u64
                    } else {
                        v as u64
                    }
                }
                0b01 => {
                    let v = if unprivileged {
                        self.mem_read_u16_unprivileged(address)?
                    } else {
                        self.mem_read_u16(address)?
                    };
                    if is_signed && opc == 0b11 {
                        v as i16 as i64 as u64
                    } else if is_signed {
                        v as i16 as i32 as u64
                    } else {
                        v as u64
                    }
                }
                0b10 => {
                    let v = if unprivileged {
                        self.mem_read_u32_unprivileged(address)?
                    } else {
                        self.mem_read_u32(address)?
                    };
                    if is_signed {
                        v as i32 as i64 as u64
                    } else {
                        v as u64
                    }
                }
                0b11 => {
                    if unprivileged {
                        self.mem_read_u64_unprivileged(address)?
                    } else {
                        self.mem_read_u64(address)?
                    }
                }
                _ => unreachable!(),
            };

            if size == 0b11 || (is_signed && opc == 0b10) {
                self.set_x(rt, value);
            } else {
                self.set_w(rt, value as u32);
            }
        } else {
            // Store
            match size {
                0b00 => {
                    if unprivileged {
                        self.mem_write_u8_unprivileged(address, self.get_w(rt) as u8)?
                    } else {
                        self.mem_write_u8(address, self.get_w(rt) as u8)?
                    }
                }
                0b01 => {
                    if unprivileged {
                        self.mem_write_u16_unprivileged(address, self.get_w(rt) as u16)?
                    } else {
                        self.mem_write_u16(address, self.get_w(rt) as u16)?
                    }
                }
                0b10 => {
                    if unprivileged {
                        self.mem_write_u32_unprivileged(address, self.get_w(rt))?
                    } else {
                        self.mem_write_u32(address, self.get_w(rt))?
                    }
                }
                0b11 => {
                    if unprivileged {
                        self.mem_write_u64_unprivileged(address, self.get_x(rt))?
                    } else {
                        self.mem_write_u64(address, self.get_x(rt))?
                    }
                }
                _ => unreachable!(),
            }
        }

        // Writeback
        let suppress_load_wback = is_load && rn != 31 && rn == rt;
        if wback && !suppress_load_wback {
            if rn == 31 {
                self.set_current_sp(wback_value);
            } else {
                self.set_x(rn, wback_value);
            }
        }

        Ok(CpuExit::Continue)
    }
}
