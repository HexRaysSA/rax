//! Load/store, load/store-multiple execution

use crate::aarch32::cpu::{ArmMemory, MemoryError, sign_extend};
use crate::aarch32::execute::instructions::*;
use rax_model_arm::decoder::{DecodedInsn, Mnemonic};

impl<'a, M: ArmMemory> Executor<'a, M> {
    /// Table Branch Byte (TBB) - Thumb-2.
    ///
    /// TBB [Rn, Rm]
    ///
    /// Reads a byte from memory[Rn + Rm] and branches forward by 2*byte.
    pub(crate) fn exec_tbb(&mut self, insn: &DecodedInsn) -> ExecResult {
        // TBB encoding: 11101000 1101nnnn 1111 0000 0000mmmm
        let n = ((insn.raw >> 16) & 0xF) as usize;
        let m = (insn.raw & 0xF) as usize;

        let base = self.reg(n);
        let index = self.reg(m);
        let address = base.wrapping_add(index);

        match self.mem.read_byte(address) {
            Ok(offset) => {
                // Branch forward by 2 * offset from PC
                let pc = self.cpu.regs[15];
                let target = pc.wrapping_add(4).wrapping_add((offset as u32) * 2);
                ExecResult::Branch(target)
            }
            Err(e) => ExecResult::MemoryFault(e),
        }
    }

    /// Table Branch Halfword (TBH) - Thumb-2.
    ///
    /// TBH [Rn, Rm, LSL #1]
    ///
    /// Reads a halfword from memory[Rn + Rm*2] and branches forward by 2*halfword.
    pub(crate) fn exec_tbh(&mut self, insn: &DecodedInsn) -> ExecResult {
        // TBH encoding: 11101000 1101nnnn 1111 0000 0001mmmm
        let n = ((insn.raw >> 16) & 0xF) as usize;
        let m = (insn.raw & 0xF) as usize;

        let base = self.reg(n);
        let index = self.reg(m);
        let address = base.wrapping_add(index << 1);

        match self.mem.read_halfword(address) {
            Ok(offset) => {
                // Branch forward by 2 * offset from PC
                let pc = self.cpu.regs[15];
                let target = pc.wrapping_add(4).wrapping_add((offset as u32) * 2);
                ExecResult::Branch(target)
            }
            Err(e) => ExecResult::MemoryFault(e),
        }
    }

    // =========================================================================
    // Pre-ARMv6 Unaligned Rotation / Alignment & LoadWritePC Helpers
    // =========================================================================

    #[inline]
    fn pre_v6_hw_unaligned(&self) -> bool {
        self.cpu.core_profile().unaligned
            == crate::aarch32::profile::UnalignedModel::PreV6RotateAndAlign
            && !self.mem.linux_user_unaligned_fixup()
    }

    #[inline]
    fn pre_v6_align_fault(&mut self, addr: u32) -> ExecResult {
        if self.cpu.core_profile().is_pre_v6() {
            // VMSAv4/VMSAv5 DFSR Alignment Fault = 0b0001.
            self.cpu.cp15.dfsr = 0x01;
            self.cpu.cp15.dfar = addr;
        }
        ExecResult::MemoryFault(MemoryError::Unaligned(addr))
    }

    #[inline]
    fn store_reg_value(&self, insn: &DecodedInsn, r: usize) -> u32 {
        if r == 15 && !insn.state.is_thumb() {
            self.cpu.regs[15].wrapping_add(self.cpu.core_profile().str_pc_offset)
        } else {
            self.reg(r)
        }
    }

    /// Architectural `LoadWritePC` (`ARM DDI 0100I` §A2.4.2 / `ARM DDI 0406C.d` §A2.3.2):
    /// - `ARMv4` / `ARMv4T`: never interworks (`CPSR.T` unchanged).
    /// - `ARMv5T+` / `ARMv6`: interworks unless `SCTLR.L4 == 1`.
    /// - `ARMv6T2` / `ARMv7+`: always interworks (`CPSR.T = value[0]`).
    #[inline]
    pub(crate) fn load_write_pc(&mut self, value: u32) -> ExecResult {
        let profile = self.cpu.core_profile();
        if profile.load_pc_interworks(self.cpu.cp15.sctlr.l4()) {
            self.cpu.cpsr.t = (value & 1) != 0;
            ExecResult::Branch(value & !1)
        } else if self.cpu.cpsr.t {
            ExecResult::Branch(value & !1)
        } else {
            ExecResult::Branch(value & !3)
        }
    }

    // =========================================================================
    // Load/Store Operations
    // =========================================================================

    /// Does what [`execute_for_vcpu`](Self::execute_for_vcpu) does for a load or
    /// store that the core has in its current state.
    pub(crate) fn execute_transfer(&mut self, insn: &DecodedInsn) -> ExecResult {
        // The registers of another mode depend on the current one.
        if Self::a32_s_bit(insn) && insn.raw & 0x0e00_0000 == 0x0800_0000 {
            return self.execute_for_vcpu(insn);
        }
        self.cpu.instruction_size = insn.size;
        if !self.condition_matches(insn) {
            return ExecResult::Continue;
        }
        match insn.mnemonic {
            Mnemonic::LDR
            | Mnemonic::LDRB
            | Mnemonic::LDRH
            | Mnemonic::LDRSB
            | Mnemonic::LDRSH
            | Mnemonic::STR
            | Mnemonic::STRB
            | Mnemonic::STRH => self.exec_single_transfer(insn),
            Mnemonic::LDP => self.exec_ldrd(insn),
            Mnemonic::STP => self.exec_strd(insn),
            Mnemonic::LDM | Mnemonic::LDMIA => self.exec_ldm_stm(insn, true, false, true),
            Mnemonic::STM | Mnemonic::STMIA => self.exec_ldm_stm(insn, false, false, true),
            _ => self.execute_for_vcpu(insn),
        }
    }

    /// A load or store of one register, with the permissions of User mode if
    /// the encoding asks for them. In Hyp mode, such an encoding is
    /// UNPREDICTABLE and has these permissions as well.
    pub(crate) fn exec_single_transfer(&mut self, insn: &DecodedInsn) -> ExecResult {
        let as_user = insn.accesses_as_user() && self.cpu.is_privileged();
        if as_user {
            self.mem.set_user_access(true);
        }
        let result = match insn.mnemonic {
            Mnemonic::LDR => self.exec_ldr(insn),
            Mnemonic::LDRB => self.exec_ldrb(insn),
            Mnemonic::LDRH => self.exec_ldrh(insn),
            Mnemonic::LDRSB => self.exec_ldrsb(insn),
            Mnemonic::LDRSH => self.exec_ldrsh(insn),
            Mnemonic::STR => self.exec_str(insn),
            Mnemonic::STRB => self.exec_strb(insn),
            Mnemonic::STRH => self.exec_strh(insn),
            _ => ExecResult::Undefined,
        };
        if as_user {
            self.mem.set_user_access(false);
        }
        result
    }

    pub(crate) fn exec_ldr(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (t, address, writeback) = match self.decode_ldst_operands(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };

        let loaded = if self.pre_v6_hw_unaligned() {
            if self.cpu.cp15.sctlr.a() && (address & 3) != 0 {
                return self.pre_v6_align_fault(address);
            }
            let rot = (address & 3) * 8;
            self.mem
                .read_word(address & !3)
                .map(|w| w.rotate_right(rot))
        } else {
            if self.cpu.cp15.sctlr.a() && (address & 3) != 0 {
                return self.pre_v6_align_fault(address);
            }
            self.mem.read_word(address)
        };

        match loaded {
            Ok(data) => {
                if let Some((n, addr)) = writeback {
                    self.cpu.regs[n] = addr;
                }
                if t == 15 {
                    self.load_write_pc(data)
                } else {
                    self.set_reg(t, data)
                }
            }
            Err(e) => ExecResult::MemoryFault(e),
        }
    }

    /// Whether a T32 byte or halfword load names R15 as its destination.
    ///
    /// ARM DDI 0406C.d A6.3.8 and A6.3.9 assign these encodings to PLD, PLDW,
    /// PLI and unallocated memory hints. None of them reads memory in this
    /// model, so none can abort.
    #[inline]
    fn is_t32_memory_hint(insn: &DecodedInsn, t: usize) -> bool {
        t == 15 && insn.state.is_thumb()
    }

    pub(crate) fn exec_ldrb(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (t, address, writeback) = match self.decode_ldst_operands(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };
        if Self::is_t32_memory_hint(insn, t) {
            return ExecResult::Continue;
        }

        match self.mem.read_byte(address) {
            Ok(data) => {
                if let Some((n, addr)) = writeback {
                    self.cpu.regs[n] = addr;
                }
                self.cpu.regs[t] = data as u32;
                ExecResult::Continue
            }
            Err(e) => ExecResult::MemoryFault(e),
        }
    }

    pub(crate) fn exec_ldrh(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (t, address, writeback) = match self.decode_ldst_halfword_operands(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };
        if Self::is_t32_memory_hint(insn, t) {
            return ExecResult::Continue;
        }

        let loaded = if self.pre_v6_hw_unaligned() {
            if self.cpu.cp15.sctlr.a() && (address & 1) != 0 {
                return self.pre_v6_align_fault(address);
            }
            self.mem.read_halfword(address & !1).map(|hw| {
                let v = hw as u32;
                if (address & 1) != 0 {
                    v.rotate_right(8)
                } else {
                    v
                }
            })
        } else {
            if self.cpu.cp15.sctlr.a() && (address & 1) != 0 {
                return self.pre_v6_align_fault(address);
            }
            self.mem.read_halfword(address).map(u32::from)
        };

        match loaded {
            Ok(data) => {
                if let Some((n, addr)) = writeback {
                    self.cpu.regs[n] = addr;
                }
                self.cpu.regs[t] = data;
                ExecResult::Continue
            }
            Err(e) => ExecResult::MemoryFault(e),
        }
    }

    pub(crate) fn exec_ldrsb(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (t, address, writeback) = match self.decode_ldst_halfword_operands(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };
        if Self::is_t32_memory_hint(insn, t) {
            return ExecResult::Continue;
        }

        match self.mem.read_byte(address) {
            Ok(data) => {
                if let Some((n, addr)) = writeback {
                    self.cpu.regs[n] = addr;
                }
                self.cpu.regs[t] = sign_extend(data as u32, 8);
                ExecResult::Continue
            }
            Err(e) => ExecResult::MemoryFault(e),
        }
    }

    pub(crate) fn exec_ldrsh(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (t, address, writeback) = match self.decode_ldst_halfword_operands(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };
        if Self::is_t32_memory_hint(insn, t) {
            return ExecResult::Continue;
        }

        let loaded = if self.pre_v6_hw_unaligned() {
            if self.cpu.cp15.sctlr.a() && (address & 1) != 0 {
                return self.pre_v6_align_fault(address);
            }
            if (address & 1) != 0 {
                self.mem
                    .read_halfword(address & !1)
                    .map(|hw| sign_extend((hw >> 8) as u32, 8))
            } else {
                self.mem
                    .read_halfword(address)
                    .map(|hw| sign_extend(hw as u32, 16))
            }
        } else {
            if self.cpu.cp15.sctlr.a() && (address & 1) != 0 {
                return self.pre_v6_align_fault(address);
            }
            self.mem
                .read_halfword(address)
                .map(|hw| sign_extend(hw as u32, 16))
        };

        match loaded {
            Ok(data) => {
                if let Some((n, addr)) = writeback {
                    self.cpu.regs[n] = addr;
                }
                self.cpu.regs[t] = data;
                ExecResult::Continue
            }
            Err(e) => ExecResult::MemoryFault(e),
        }
    }

    pub(crate) fn exec_str(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (t, address, writeback) = match self.decode_ldst_operands(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };

        let val = self.store_reg_value(insn, t);
        let target_addr = if self.pre_v6_hw_unaligned() {
            if self.cpu.cp15.sctlr.a() && (address & 3) != 0 {
                return self.pre_v6_align_fault(address);
            }
            address & !3
        } else {
            if self.cpu.cp15.sctlr.a() && (address & 3) != 0 {
                return self.pre_v6_align_fault(address);
            }
            address
        };

        match self.mem.write_word(target_addr, val) {
            Ok(()) => {
                if let Some((n, addr)) = writeback {
                    self.cpu.regs[n] = addr;
                }
                ExecResult::Continue
            }
            Err(e) => ExecResult::MemoryFault(e),
        }
    }

    pub(crate) fn exec_strb(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (t, address, writeback) = match self.decode_ldst_operands(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };

        match self.mem.write_byte(address, self.reg(t) as u8) {
            Ok(()) => {
                if let Some((n, addr)) = writeback {
                    self.cpu.regs[n] = addr;
                }
                ExecResult::Continue
            }
            Err(e) => ExecResult::MemoryFault(e),
        }
    }

    pub(crate) fn exec_strh(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (t, address, writeback) = match self.decode_ldst_halfword_operands(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };

        let target_addr = if self.pre_v6_hw_unaligned() {
            if self.cpu.cp15.sctlr.a() && (address & 1) != 0 {
                return self.pre_v6_align_fault(address);
            }
            address & !1
        } else {
            if self.cpu.cp15.sctlr.a() && (address & 1) != 0 {
                return self.pre_v6_align_fault(address);
            }
            address
        };

        match self.mem.write_halfword(target_addr, self.reg(t) as u16) {
            Ok(()) => {
                if let Some((n, addr)) = writeback {
                    self.cpu.regs[n] = addr;
                }
                ExecResult::Continue
            }
            Err(e) => ExecResult::MemoryFault(e),
        }
    }

    // =========================================================================
    // Load/Store Double
    // =========================================================================

    /// The second register of LDRD and STRD: A32 pairs Rt with Rt+1, T32
    /// encodes Rt2 in bits 11:8.
    fn dual_rt2(insn: &DecodedInsn, t: usize) -> usize {
        if insn.state.is_thumb() {
            ((insn.raw >> 8) & 0xF) as usize
        } else {
            (t + 1) & 0xF
        }
    }

    pub(crate) fn exec_ldrd(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (t, address, writeback) = match self.decode_ldst_halfword_operands(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };
        let t2 = Self::dual_rt2(insn, t);
        let align_mask = if self.pre_v6_hw_unaligned() && self.cpu.cp15.sctlr.a() {
            7
        } else {
            3
        };
        if address & align_mask != 0 {
            return self.pre_v6_align_fault(address);
        }

        match self.mem.read_word(address) {
            Ok(data1) => match self.mem.read_word(address.wrapping_add(4)) {
                Ok(data2) => {
                    self.cpu.regs[t] = data1;
                    self.cpu.regs[t2] = data2;
                    if let Some((n, addr)) = writeback {
                        self.cpu.regs[n] = addr;
                    }
                    ExecResult::Continue
                }
                Err(e) => ExecResult::MemoryFault(e),
            },
            Err(e) => ExecResult::MemoryFault(e),
        }
    }

    pub(crate) fn exec_strd(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (t, address, writeback) = match self.decode_ldst_halfword_operands(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };
        let t2 = Self::dual_rt2(insn, t);
        let align_mask = if self.pre_v6_hw_unaligned() && self.cpu.cp15.sctlr.a() {
            7
        } else {
            3
        };
        if address & align_mask != 0 {
            return self.pre_v6_align_fault(address);
        }

        match self.mem.write_word(address, self.reg(t)) {
            Ok(()) => match self.mem.write_word(address.wrapping_add(4), self.reg(t2)) {
                Ok(()) => {
                    if let Some((n, addr)) = writeback {
                        self.cpu.regs[n] = addr;
                    }
                    ExecResult::Continue
                }
                Err(e) => ExecResult::MemoryFault(e),
            },
            Err(e) => ExecResult::MemoryFault(e),
        }
    }

    // =========================================================================
    // Load/Store Exclusive
    // =========================================================================

    /// The registers of an exclusive or acquire/release access, and the
    /// offset added to Rn. A32 keeps the status register Rd in bits 15:12,
    /// a load's Rt in 15:12 and a store's in 3:0, pairs Rt with Rt+1, and
    /// has no offset. T32 keeps Rt in bits 15:12 and Rt2 in 11:8; LDREX and
    /// STREX (`1110 1000 010L`) add `imm8:'00'` and STREX keeps Rd in
    /// 11:8, the other stores in 3:0.
    fn sync_regs(insn: &DecodedInsn) -> SyncRegs {
        let raw = insn.raw;
        let n = ((raw >> 16) & 0xF) as usize;
        let field = |lsb: u32| ((raw >> lsb) & 0xF) as usize;
        if insn.state.is_thumb() {
            if raw & 0xFFE0_0000 == 0xE840_0000 {
                SyncRegs {
                    d: field(8),
                    t: field(12),
                    t2: field(12),
                    n,
                    imm32: (raw & 0xFF) << 2,
                }
            } else {
                SyncRegs {
                    d: field(0),
                    t: field(12),
                    t2: field(8),
                    n,
                    imm32: 0,
                }
            }
        } else {
            let t = if (raw >> 20) & 1 == 0 {
                field(0)
            } else {
                field(12)
            };
            SyncRegs {
                d: field(12),
                t,
                t2: t + 1,
                n,
                imm32: 0,
            }
        }
    }

    pub fn exclusive_access(&self, insn: &DecodedInsn) -> Option<ExclusiveAccess> {
        let (size, write) = match insn.mnemonic {
            Mnemonic::LDXR | Mnemonic::LDAXR => (4, false),
            Mnemonic::LDXRB | Mnemonic::LDAXRB => (1, false),
            Mnemonic::LDXRH | Mnemonic::LDAXRH => (2, false),
            Mnemonic::LDXP | Mnemonic::LDAXP => (8, false),
            Mnemonic::STXR | Mnemonic::STLXR => (4, true),
            Mnemonic::STXRB | Mnemonic::STLXRB => (1, true),
            Mnemonic::STXRH | Mnemonic::STLXRH => (2, true),
            Mnemonic::STXP | Mnemonic::STLXP => (8, true),
            _ => return None,
        };
        let regs = Self::sync_regs(insn);
        let low = self.cpu.regs.get(regs.t).copied().unwrap_or(0);
        let high = self.cpu.regs.get(regs.t2).copied().unwrap_or(0);
        let value = if size == 8 && self.cpu.has_big_endian_data() {
            (u64::from(low) << 32) | u64::from(high)
        } else {
            u64::from(low) | if size == 8 { u64::from(high) << 32 } else { 0 }
        };
        Some(ExclusiveAccess {
            address: self.reg(regs.n).wrapping_add(regs.imm32),
            size,
            status: write.then_some(regs.d),
            value,
        })
    }

    /// Whether a doubleword exclusive names registers it cannot use:
    /// UNPREDICTABLE, which this model makes UNDEFINED. A32 needs an even
    /// Rt below r14 (Rt2 is Rt+1); T32 needs Rt and Rt2 distinct and
    /// neither the PC.
    fn bad_pair(insn: &DecodedInsn, r: &SyncRegs) -> bool {
        if insn.state.is_thumb() {
            r.t == 15 || r.t2 == 15 || r.t == r.t2
        } else {
            r.t & 1 != 0 || r.t == 14
        }
    }

    /// LDA, LDAB, LDAH (ARMv8): a load-acquire of `size` bytes from [Rn]
    /// into Rt, zero-extended; the address must be aligned to the size
    /// (`MemO`). Rt or Rn being PC is CONSTRAINED UNPREDICTABLE: UNDEFINED.
    pub(crate) fn exec_lda(&mut self, insn: &DecodedInsn, size: u32) -> ExecResult {
        let SyncRegs { t, n, .. } = Self::sync_regs(insn);
        if t == 15 || n == 15 {
            return ExecResult::Undefined;
        }
        let address = self.reg(n);
        if address % size != 0 {
            return ExecResult::MemoryFault(MemoryError::Unaligned(address));
        }
        let value = match size {
            1 => self.mem.read_byte(address).map(u32::from),
            2 => self.mem.read_halfword(address).map(u32::from),
            _ => self.mem.read_word(address),
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        match value {
            Ok(v) => {
                self.cpu.regs[t] = v;
                ExecResult::Continue
            }
            Err(e) => ExecResult::MemoryFault(e),
        }
    }

    /// STL, STLB, STLH (ARMv8): a store-release of Rt's low `size` bytes
    /// to [Rn], which must be aligned to the size.
    pub(crate) fn exec_stl(&mut self, insn: &DecodedInsn, size: u32) -> ExecResult {
        let SyncRegs { t, n, .. } = Self::sync_regs(insn);
        if t == 15 || n == 15 {
            return ExecResult::Undefined;
        }
        let address = self.reg(n);
        if address % size != 0 {
            return ExecResult::MemoryFault(MemoryError::Unaligned(address));
        }
        let value = self.reg(t);
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let stored = match size {
            1 => self.mem.write_byte(address, value as u8),
            2 => self.mem.write_halfword(address, value as u16),
            _ => self.mem.write_word(address, value),
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        match stored {
            Ok(()) => ExecResult::Continue,
            Err(e) => ExecResult::MemoryFault(e),
        }
    }

    pub(super) fn exec_load_exclusive(&mut self, insn: &DecodedInsn, size: u8) -> ExecResult {
        let r = Self::sync_regs(insn);
        if size == 8 && Self::bad_pair(insn, &r) {
            return ExecResult::Undefined;
        }
        let address = self.reg(r.n).wrapping_add(r.imm32);
        if address % u32::from(size) != 0 {
            return ExecResult::MemoryFault(MemoryError::Unaligned(address));
        }

        let value = if let Some(result) = self.mem.load_exclusive(address, size) {
            if result.is_ok() {
                self.exclusive_monitor.mark_exclusive(address, size);
            } else {
                self.exclusive_monitor.clear();
            }
            result
        } else {
            self.exclusive_monitor.mark_exclusive(address, size);
            self.load_exclusive_local(address, size)
        };
        match value {
            Ok(value) => {
                self.cpu.regs[r.t] = value as u32;
                if size == 8 {
                    self.cpu.regs[r.t2] = (value >> 32) as u32;
                }
                ExecResult::Continue
            }
            Err(error) => ExecResult::MemoryFault(error),
        }
    }

    fn load_exclusive_local(&self, address: u32, size: u8) -> Result<u64, MemoryError> {
        match size {
            1 => self.mem.read_byte(address).map(u64::from),
            2 => self.mem.read_halfword(address).map(u64::from),
            4 => self.mem.read_word(address).map(u64::from),
            8 => {
                let first = self.mem.read_word(address)?;
                let second = self.mem.read_word(address.wrapping_add(4))?;
                Ok(u64::from(first) | (u64::from(second) << 32))
            }
            _ => unreachable!("invalid exclusive load width"),
        }
    }

    pub(super) fn exec_store_exclusive(&mut self, insn: &DecodedInsn, size: u8) -> ExecResult {
        let r = Self::sync_regs(insn);
        if size == 8 && Self::bad_pair(insn, &r) {
            return ExecResult::Undefined;
        }
        let address = self.reg(r.n).wrapping_add(r.imm32);
        if address % u32::from(size) != 0 {
            return ExecResult::MemoryFault(MemoryError::Unaligned(address));
        }
        if !self.exclusive_monitor.check_and_clear(address, size) {
            self.mem.clear_exclusive();
            self.cpu.regs[r.d] = 1;
            return ExecResult::Continue;
        }

        let first = self.reg(r.t);
        let second = if size == 8 { self.reg(r.t2) } else { 0 };
        let value = u64::from(first) | (u64::from(second) << 32);
        let stored = self
            .mem
            .store_exclusive(address, size, value)
            .unwrap_or_else(|| self.store_exclusive_local(address, size, first, second));
        match stored {
            Ok(success) => {
                self.cpu.regs[r.d] = u32::from(!success);
                ExecResult::Continue
            }
            Err(error) => ExecResult::MemoryFault(error),
        }
    }

    fn store_exclusive_local(
        &mut self,
        address: u32,
        size: u8,
        first: u32,
        second: u32,
    ) -> Result<bool, MemoryError> {
        match size {
            1 => self.mem.write_byte(address, first as u8)?,
            2 => self.mem.write_halfword(address, first as u16)?,
            4 => self.mem.write_word(address, first)?,
            8 => {
                self.mem.write_word(address, first)?;
                self.mem.write_word(address.wrapping_add(4), second)?;
            }
            _ => unreachable!("invalid exclusive store width"),
        }
        Ok(true)
    }

    // =========================================================================
    // Load/Store Multiple
    // =========================================================================

    /// Unified LDM/STM for all four addressing modes (IA/IB/DA/DB), A32 and T32.
    /// The lowest-numbered register always maps to the lowest address.
    pub(crate) fn exec_ldm_stm(
        &mut self,
        insn: &DecodedInsn,
        is_load: bool,
        p: bool,
        u: bool,
    ) -> ExecResult {
        let (n, reglist, wback) = match self.decode_ldstm_operands(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };
        let count = reglist.count_ones();
        let base = self.reg(n);
        let low = if u {
            if p { base.wrapping_add(4) } else { base }
        } else if p {
            base.wrapping_sub(count * 4)
        } else {
            base.wrapping_sub(count * 4).wrapping_add(4)
        };
        let wb_val = if u {
            base.wrapping_add(count * 4)
        } else {
            base.wrapping_sub(count * 4)
        };
        // Pre-v6 with SCTLR.A == 0 ignores low[1:0] while keeping wb_val unmasked;
        // SCTLR.A == 1 or ARMv7 MemA faults on unaligned low before state changes.
        let low = if self.pre_v6_hw_unaligned() && !self.cpu.cp15.sctlr.a() {
            low & !3
        } else {
            if low & 3 != 0 {
                return self.pre_v6_align_fault(low);
            }
            low
        };

        // A32 S bit (the `^` forms): without PC in an LDM list it selects the
        // USER bank for the transfer; an LDM with PC additionally restores
        // CPSR from the current SPSR (exception return).
        let s_bit = Self::a32_s_bit(insn);
        let exception_return = s_bit && is_load && reglist & 0x8000 != 0;
        if exception_return && !self.exception_return_mode_admitted(self.current_spsr_bits()) {
            return ExecResult::Undefined;
        }
        let user_bank = s_bit && !exception_return && !self.cpu.is_user_or_system();

        let mut branch_target = None;
        if is_load {
            branch_target = match self.load_register_list(reglist, low, n, user_bank) {
                Ok(target) => target,
                Err(e) => return ExecResult::MemoryFault(e),
            };
        } else {
            let mut addr = low;
            for i in 0..16 {
                if reglist & (1 << i) == 0 {
                    continue;
                }
                let val = if i == 15 {
                    self.store_reg_value(insn, 15)
                } else if user_bank {
                    self.read_user_bank_reg(i)
                } else {
                    self.reg(i)
                };
                if let Err(e) = self.mem.write_word(addr, val) {
                    return ExecResult::MemoryFault(e);
                }
                addr = addr.wrapping_add(4);
            }
        }

        // Writeback (suppressed for LDM when the base is in the loaded list).
        if wback && !(is_load && reglist & (1 << n) != 0) {
            self.cpu.regs[n] = wb_val;
        }

        if exception_return {
            let spsr = self.current_spsr_bits();
            self.write_cpsr_all(spsr);
        }

        if let Some(target) = branch_target {
            if exception_return {
                self.exception_return_branch(target)
            } else {
                self.load_write_pc(target)
            }
        } else {
            ExecResult::Continue
        }
    }

    /// Loads the registers of `reglist` from the words at `address`, or those
    /// of User mode if `user_bank` is set. Returns the word for the PC.
    ///
    /// The register `base` changes last. It can be in the list, and a data abort
    /// leaves it as it was before the instruction (ARM DDI 0406C.d, "Effects of
    /// data-aborted instructions"). The other registers with words before the
    /// one that faults have their new values then.
    fn load_register_list(
        &mut self,
        reglist: u16,
        address: u32,
        base: usize,
        user_bank: bool,
    ) -> Result<Option<u32>, MemoryError> {
        let mut next = address;
        let mut new_base = None;
        let mut branch_target = None;
        for register in (0..16usize).filter(|&register| reglist & 1 << register != 0) {
            let word = self.mem.read_word(next)?;
            next = next.wrapping_add(4);
            if register == 15 {
                branch_target = Some(word);
            } else if register == base {
                new_base = Some(word);
            } else {
                self.write_loaded_register(register, word, user_bank);
            }
        }
        if let Some(word) = new_base {
            self.write_loaded_register(base, word, user_bank);
        }
        Ok(branch_target)
    }

    fn write_loaded_register(&mut self, register: usize, word: u32, user_bank: bool) {
        if user_bank {
            self.write_user_bank_reg(register, word);
        } else {
            self.cpu.regs[register] = word;
        }
    }

    #[allow(dead_code)]
    pub(crate) fn exec_ldm(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (n, reglist, wback) = match self.decode_ldstm_operands(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };

        let mut address = self.reg(n);
        let mut branch_target = None;

        for i in 0..16 {
            if (reglist & (1 << i)) != 0 {
                match self.mem.read_word(address) {
                    Ok(data) => {
                        if i == 15 {
                            branch_target = Some(data);
                        } else {
                            self.cpu.regs[i] = data;
                        }
                        address = address.wrapping_add(4);
                    }
                    Err(e) => return ExecResult::MemoryFault(e),
                }
            }
        }

        if wback {
            self.cpu.regs[n] = address;
        }

        if let Some(target) = branch_target {
            ExecResult::Branch(target)
        } else {
            ExecResult::Continue
        }
    }

    pub(crate) fn exec_ldmdb(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (n, reglist, wback) = match self.decode_ldstm_operands(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };

        let count = reglist.count_ones();
        let mut address = self.reg(n).wrapping_sub(count * 4);
        let start_address = address;
        let mut branch_target = None;

        for i in 0..16 {
            if (reglist & (1 << i)) != 0 {
                match self.mem.read_word(address) {
                    Ok(data) => {
                        if i == 15 {
                            branch_target = Some(data);
                        } else {
                            self.cpu.regs[i] = data;
                        }
                        address = address.wrapping_add(4);
                    }
                    Err(e) => return ExecResult::MemoryFault(e),
                }
            }
        }

        if wback {
            self.cpu.regs[n] = start_address;
        }

        if let Some(target) = branch_target {
            ExecResult::Branch(target)
        } else {
            ExecResult::Continue
        }
    }

    pub(crate) fn exec_stm(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (n, reglist, wback) = match self.decode_ldstm_operands(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };

        let mut address = self.reg(n);

        for i in 0..16 {
            if (reglist & (1 << i)) != 0 {
                match self.mem.write_word(address, self.reg(i)) {
                    Ok(()) => {
                        address = address.wrapping_add(4);
                    }
                    Err(e) => return ExecResult::MemoryFault(e),
                }
            }
        }

        if wback {
            self.cpu.regs[n] = address;
        }

        ExecResult::Continue
    }

    pub(crate) fn exec_stmdb(&mut self, insn: &DecodedInsn) -> ExecResult {
        let (n, reglist, wback) = match self.decode_ldstm_operands(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };

        let count = reglist.count_ones();
        let mut address = self.reg(n).wrapping_sub(count * 4);
        let start_address = address;

        for i in 0..16 {
            if (reglist & (1 << i)) != 0 {
                match self.mem.write_word(address, self.reg(i)) {
                    Ok(()) => {
                        address = address.wrapping_add(4);
                    }
                    Err(e) => return ExecResult::MemoryFault(e),
                }
            }
        }

        if wback {
            self.cpu.regs[n] = start_address;
        }

        ExecResult::Continue
    }

    pub(crate) fn exec_push(&mut self, insn: &DecodedInsn) -> ExecResult {
        let reglist = match self.decode_reglist(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };

        let count = reglist.count_ones();
        let start_address = self.cpu.regs[13].wrapping_sub(count * 4);
        let user_bank = Self::a32_s_bit(insn) && !self.cpu.is_user_or_system();
        let mut address = if self.pre_v6_hw_unaligned() && !self.cpu.cp15.sctlr.a() {
            start_address & !3
        } else {
            if start_address & 3 != 0 {
                return self.pre_v6_align_fault(start_address);
            }
            start_address
        };

        for i in 0..16 {
            if (reglist & (1 << i)) != 0 {
                let val = if i == 15 {
                    self.store_reg_value(insn, 15)
                } else if user_bank {
                    self.read_user_bank_reg(i)
                } else {
                    self.reg(i)
                };
                match self.mem.write_word(address, val) {
                    Ok(()) => {
                        address = address.wrapping_add(4);
                    }
                    Err(e) => return ExecResult::MemoryFault(e),
                }
            }
        }

        self.cpu.regs[13] = start_address;
        ExecResult::Continue
    }

    pub(crate) fn exec_pop(&mut self, insn: &DecodedInsn) -> ExecResult {
        let reglist = match self.decode_reglist(insn) {
            Some(v) => v,
            None => return ExecResult::Undefined,
        };

        let sp = self.cpu.regs[13];
        let count = reglist.count_ones();
        let address = if self.pre_v6_hw_unaligned() && !self.cpu.cp15.sctlr.a() {
            sp & !3
        } else {
            if sp & 3 != 0 {
                return self.pre_v6_align_fault(sp);
            }
            sp
        };
        let s_bit = Self::a32_s_bit(insn);
        let exception_return = s_bit && (reglist & 0x8000) != 0 && !self.cpu.is_user_or_system();
        if exception_return && !self.exception_return_mode_admitted(self.current_spsr_bits()) {
            return ExecResult::Undefined;
        }
        let user_bank = s_bit && !exception_return && !self.cpu.is_user_or_system();

        let branch_target = match self.load_register_list(reglist, address, 13, user_bank) {
            Ok(target) => target,
            Err(e) => return ExecResult::MemoryFault(e),
        };

        self.cpu.regs[13] = sp.wrapping_add(count * 4);

        // A32 `LDM sp!, {..., pc}^` (the S-bit form, e.g. an IRQ handler's
        // exception-return `e8fd900f`) is decoded here as a POP. With PC in the
        // list and the S bit set, it additionally restores CPSR from the
        // current mode's SPSR — without this the CPU stays in the handler's
        // mode (e.g. IRQ) on return, corrupting the resumed context.
        if let Some(target) = branch_target {
            if exception_return {
                let spsr = self.current_spsr_bits();
                self.write_cpsr_all(spsr);
                self.exception_return_branch(target)
            } else {
                self.load_write_pc(target)
            }
        } else {
            ExecResult::Continue
        }
    }

    /// SWP/SWPB: atomic swap (ARMv6-deprecated but still used).
    pub(crate) fn exec_swp(&mut self, insn: &DecodedInsn) -> ExecResult {
        let raw = insn.raw;
        let byte = (raw >> 22) & 1 == 1;
        let n = ((raw >> 16) & 0xF) as usize;
        let d = ((raw >> 12) & 0xF) as usize;
        let m = (raw & 0xF) as usize;
        let addr = self.cpu.regs[n];
        if byte {
            let old = match self.mem.atomic_swap_byte(addr, self.cpu.regs[m] as u8) {
                Ok(v) => v,
                Err(e) => return ExecResult::MemoryFault(e),
            };
            self.cpu.regs[d] = old as u32;
        } else if self.pre_v6_hw_unaligned() {
            if self.cpu.cp15.sctlr.a() && (addr & 3) != 0 {
                return self.pre_v6_align_fault(addr);
            }
            let rot = (addr & 3) * 8;
            let aligned = addr & !3;
            let old = match self.mem.atomic_swap_word(aligned, self.cpu.regs[m]) {
                Ok(v) => v.rotate_right(rot),
                Err(e) => return ExecResult::MemoryFault(e),
            };
            self.cpu.regs[d] = old;
        } else {
            // An aligned access (`MemA`), which faults whatever SCTLR.A is, as
            // those of the exclusive instructions do. The kernel fixes up only
            // other accesses.
            if addr & 3 != 0 {
                return self.pre_v6_align_fault(addr);
            }
            let old = match self.mem.atomic_swap_word(addr, self.cpu.regs[m]) {
                Ok(v) => v,
                Err(e) => return ExecResult::MemoryFault(e),
            };
            self.cpu.regs[d] = old;
        }
        ExecResult::Continue
    }
}

/// Where an exclusive or acquire/release access keeps its registers
/// (`Executor::sync_regs`): the status register Rd of a store exclusive,
/// Rt and the doubleword forms' Rt2, the base Rn, and the offset.
struct SyncRegs {
    d: usize,
    t: usize,
    t2: usize,
    n: usize,
    imm32: u32,
}
