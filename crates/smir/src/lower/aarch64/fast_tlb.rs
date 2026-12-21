//! Inline 1024-entry direct-mapped fast-TLB probe for `Aarch64Lowerer`.
//!
//! When `self.mem_helpers && self.fast_tlb_enabled`, scalar `Load` and `Store`
//! operations probe `Aarch64GuestRegs::read_tlb_ptr` / `write_tlb_ptr` inline
//! using 3 push/pop-saved scratch registers and **zero** `NZCV` modifications
//! (`and`, `add`, `tbnz`, `ubfx`, `ldp`, `eor`, `lsr`, `cbz`, `cbnz` are all
//! flag-neutral on AArch64).
//!
//! Any disabled TLB pointer (`0`), page-crossing access, MMIO/code-page/RO miss,
//! or TLB tag mismatch jumps cleanly to a deferred cold slow path emitted at the
//! tail of `lower_function`, which runs the exact MMU-translated helper callout.

use crate::abi::aarch64::{A64_FAST_TLB_BITS, Aarch64GuestRegs};
use crate::ir::types::{Address, MemWidth, OpWidth, SignExtend, VReg};
use crate::lower::LowerError;

use super::{A64_STATE_REG, Aarch64Lowerer, BranchFixup, BranchFixupKind};

/// Deferred cold helper-backed slow path for a scalar fast-TLB memory op.
pub(super) struct DeferredA64MemSlowPath {
    /// Byte offsets of branches into this slow path: `(offset, kind)`.
    pub(super) branch_sites: Vec<(usize, SlowBranchKind)>,
    /// Resume byte offset immediately after the inline fast path.
    pub(super) resume_pos: usize,
    /// Scratch registers that must be popped before entering the helper slow path.
    pub(super) scratches: [u8; 3],
    pub(super) guest_pc: u64,
    pub(super) is_load: bool,
    pub(super) reg: VReg,
    pub(super) addr: Address,
    pub(super) width: MemWidth,
    pub(super) sign: SignExtend,
}

#[derive(Clone, Copy)]
pub(super) enum SlowBranchKind {
    Cbz(u8),
    Cbnz(u8),
    TbnzBit12(u8),
}

impl Aarch64Lowerer {
    /// Enable inline fast-TLB probing ahead of MMU memory helpers.
    pub fn set_fast_tlb(&mut self, enable: bool) {
        self.fast_tlb_enabled = enable;
    }

    /// True if `addr` is eligible for inline fast-TLB address formation.
    fn fast_tlb_addr_supported(&self, addr: &Address) -> bool {
        if !matches!(self.mem_helper_addr_width, OpWidth::W64 | OpWidth::W32) {
            return false;
        }
        let ok_reg = |v: VReg| {
            self.resolve_hybrid_backing(v).is_some()
                || Self::gpr_arm_or_x86(v).is_ok()
                || matches!(v, VReg::Imm(_))
        };
        match addr {
            Address::Direct(base) => ok_reg(*base),
            Address::BaseOffset { base, .. } => ok_reg(*base),
            Address::BaseIndexScale {
                base,
                index,
                scale: 1 | 2 | 4 | 8,
                ..
            } => base.is_none_or(ok_reg) && ok_reg(*index),
            Address::Absolute(_) => true,
            _ => false,
        }
    }

    /// Emit guest effective address into `dst_phys` without clobbering `NZCV`.
    /// `sp_delta` is the current stack push delta above the virtual frame.
    fn emit_fast_tlb_addr(
        &mut self,
        addr: &Address,
        dst_phys: u8,
        tmp_phys: u8,
        sp_delta: u32,
    ) -> Result<(), LowerError> {
        let load_vreg = |this: &mut Self, target: u8, vreg: VReg| -> Result<(), LowerError> {
            match vreg {
                VReg::Imm(imm) => this.emit_mov_imm(target, imm, OpWidth::W64),
                _ => {
                    if let Some(backing) = this.resolve_hybrid_backing(vreg) {
                        this.emit_load_backing(target, backing, sp_delta)
                    } else {
                        let phys = Self::gpr_arm_or_x86(vreg)?;
                        this.emit_mov_reg(target, phys, OpWidth::W64)
                    }
                }
            }
        };
        match addr {
            Address::Direct(base) => load_vreg(self, dst_phys, *base)?,
            Address::BaseOffset { base, offset, .. } => {
                load_vreg(self, dst_phys, *base)?;
                if *offset != 0 {
                    if Self::signed_addsub_imm_fits(*offset) {
                        self.emit_add_signed_imm(dst_phys, dst_phys, *offset, OpWidth::W64)?;
                    } else {
                        self.emit_mov_imm(tmp_phys, *offset, OpWidth::W64)?;
                        self.emit_addsub_reg(
                            dst_phys,
                            dst_phys,
                            tmp_phys,
                            false,
                            false,
                            OpWidth::W64,
                        )?;
                    }
                }
            }
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => {
                if let Some(b) = base {
                    load_vreg(self, dst_phys, *b)?;
                } else {
                    self.emit_mov_imm(dst_phys, 0, OpWidth::W64)?;
                }
                load_vreg(self, tmp_phys, *index)?;
                let shift = (*scale as u32).trailing_zeros();
                self.emit_addsub_shifted(
                    dst_phys,
                    dst_phys,
                    tmp_phys,
                    false,
                    false,
                    0,
                    shift,
                    OpWidth::W64,
                )?;
                let disp = i64::from(*disp);
                if disp != 0 {
                    if Self::signed_addsub_imm_fits(disp) {
                        self.emit_add_signed_imm(dst_phys, dst_phys, disp, OpWidth::W64)?;
                    } else {
                        self.emit_mov_imm(tmp_phys, disp, OpWidth::W64)?;
                        self.emit_addsub_reg(
                            dst_phys,
                            dst_phys,
                            tmp_phys,
                            false,
                            false,
                            OpWidth::W64,
                        )?;
                    }
                }
            }
            Address::Absolute(a) => self.emit_mov_imm(dst_phys, *a as i64, OpWidth::W64)?,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 fast-TLB address {other:?}"),
                });
            }
        }
        if self.mem_helper_addr_width == OpWidth::W32 {
            self.emit_mov_reg(dst_phys, dst_phys, OpWidth::W32)?;
        }
        Ok(())
    }

    /// Try to emit a flag-neutral inline fast-TLB load or store with a deferred
    /// cold helper slow path. Returns `Ok(true)` if emitted, or `Ok(false)` to
    /// fall back directly to the helper-backed lowering.
    pub(super) fn try_emit_jit_mem_fast_tlb(
        &mut self,
        guest_pc: u64,
        is_load: bool,
        reg: VReg,
        addr: &Address,
        width: MemWidth,
        sign: SignExtend,
    ) -> Result<bool, LowerError> {
        if !self.fast_tlb_enabled || !self.fast_tlb_addr_supported(addr) {
            return Ok(false);
        }
        let size = Self::mem_width_bytes(width)?;
        if !matches!(size, 1 | 2 | 4 | 8)
            || (self.mem_helper_addr_width == OpWidth::W32 && size > 4)
        {
            return Ok(false);
        }
        if !is_load
            && !matches!(reg, VReg::Imm(_))
            && self.resolve_hybrid_backing(reg).is_none()
            && Self::gpr_arm_or_x86(reg).is_err()
        {
            return Ok(false);
        }
        if is_load
            && self.resolve_hybrid_backing(reg).is_none()
            && Self::dst_gpr_arm_or_x86(reg).is_err()
        {
            return Ok(false);
        }

        // Avoid clobbering any physical register used by `reg` or `addr`.
        let mut avoid = Vec::new();
        let mut add_phys = |v: VReg| {
            if let Some(super::state_regs::A64OperandBacking::Phys(p)) =
                self.resolve_hybrid_backing(v)
            {
                avoid.push(p);
            } else if let Ok(p) = Self::gpr_arm_or_x86(v)
                && p < 31
            {
                avoid.push(p);
            }
        };
        add_phys(reg);
        match addr {
            Address::Direct(b) | Address::BaseOffset { base: b, .. } => add_phys(*b),
            Address::BaseIndexScale { base, index, .. } => {
                if let Some(b) = base {
                    add_phys(*b);
                }
                add_phys(*index);
            }
            _ => {}
        }

        let sc = Self::scratch_regs(&avoid, 3)?;
        let s_addr = sc[0];
        let s_tlb = sc[1];
        let s_tmp = sc[2];
        let scratches = [s_addr, s_tlb, s_tmp];
        let sp_delta = 3 * 16u32;

        self.emit_scratch_save(&scratches);
        let mut slow_sites = Vec::with_capacity(3);

        // 1. Compute guest virtual address into `s_addr`.
        self.emit_fast_tlb_addr(addr, s_addr, s_tmp, sp_delta)?;

        // 2. Page-crossing check (only needed when size > 1):
        //    s_tmp = (s_addr & 0xFFF) + (size - 1); if bit 12 is set -> slow path.
        if size > 1 {
            let (n, immr, imms) = Self::logical_bitmask_imm(0xFFF, OpWidth::W64)?;
            self.emit_logic_imm(s_tmp, s_addr, 0b00, n, immr, imms, OpWidth::W64)?;
            self.emit_addsub_imm(
                s_tmp,
                s_tmp,
                i64::from(size - 1),
                false,
                false,
                OpWidth::W64,
            )?;
            let off = self.code.position();
            self.emit(0x3760_0000 | u32::from(s_tmp)); // tbnz s_tmp, #12, slow
            slow_sites.push((off, SlowBranchKind::TbnzBit12(s_tmp)));
        }

        // 3. Load fast-TLB base pointer (`read_tlb_ptr` or `write_tlb_ptr`).
        let tlb_field_off = if is_load {
            Aarch64GuestRegs::READ_TLB_PTR_OFFSET
        } else {
            Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET
        };
        self.emit_ldst_unsigned(s_tlb, A64_STATE_REG, 3, 0b01, (tlb_field_off as u32) / 8);
        let null_tlb = self.code.position();
        self.emit(0xb400_0000 | u32::from(s_tlb)); // cbz s_tlb, slow
        slow_sites.push((null_tlb, SlowBranchKind::Cbz(s_tlb)));

        // 4. Index = (va >> 12) & 0x3FF; entry_ptr = tlb_ptr + (index << 4).
        self.emit_bitfield(
            s_tmp,
            s_addr,
            0b10,
            12,
            12 + A64_FAST_TLB_BITS - 1,
            OpWidth::W64,
        )?;
        self.emit_addsub_shifted(s_tlb, s_tlb, s_tmp, false, false, 0, 4, OpWidth::W64)?;

        // 5. Load `(vpage_tag -> s_tmp, host_addend -> s_tlb)` via `ldp s_tmp, s_tlb, [s_tlb]`.
        self.emit(
            0xa940_0000 | (u32::from(s_tlb) << 10) | (u32::from(s_tlb) << 5) | u32::from(s_tmp),
        );

        // 6. Check INVALID tag first (`vpage_tag == u64::MAX` has bit 0 = 1;
        //    any valid page-aligned tag has bit 0 = 0), then verify high 52 bits
        //    match `s_addr >> 12` cleanly without touching NZCV.
        let inv_check = self.code.position();
        self.emit(0x3700_0000 | u32::from(s_tmp)); // tbnz s_tmp, #0, slow

        self.emit_logic_reg_n(s_tmp, s_tmp, s_addr, 0b10, false, OpWidth::W64)?; // eor s_tmp, s_tmp, s_addr
        self.emit_bitfield(s_tmp, s_tmp, 0b10, 12, 63, OpWidth::W64)?; // lsr s_tmp, s_tmp, #12
        let tag_miss = self.code.position();
        self.emit(0xb500_0000 | u32::from(s_tmp)); // cbnz s_tmp, slow
        slow_sites.push((tag_miss, SlowBranchKind::Cbnz(s_tmp)));
        slow_sites.push((inv_check, SlowBranchKind::Cbz(s_tmp | 0x80)));

        // 8. Hit! `s_addr = s_addr + s_tlb` (host address).
        self.emit_addsub_reg(s_addr, s_addr, s_tlb, false, false, OpWidth::W64)?;

        let size_enc = match size {
            1 => 0u32,
            2 => 1,
            4 => 2,
            _ => 3,
        };
        if is_load {
            let opc = match (size, sign, self.mem_helper_addr_width) {
                (1 | 2, SignExtend::Sign, OpWidth::W32) => 0b11u32, // LDRSB/LDRSH Wt (32-bit sign-extend, zero-extend 63:32)
                (1 | 2 | 4, SignExtend::Sign, _) => 0b10u32, // LDRSB/LDRSH/LDRSW Xt (64-bit sign-extend)
                _ => 0b01u32,                                // LDRB/LDRH/LDRW/LDR
            };
            self.emit_ldst_unsigned(s_tmp, s_addr, size_enc, opc, 0);
            // Deliver loaded value to `reg` (preserving scratch restore order).
            if let Some(backing) = self.resolve_hybrid_backing(reg) {
                self.emit_store_backing(s_tmp, backing, sp_delta)?;
            } else {
                let dst_phys = Self::dst_gpr_arm_or_x86(reg)?;
                self.emit_mov_reg(dst_phys, s_tmp, OpWidth::W64)?;
            }
        } else {
            // Load store source value into `s_tmp`, then native STR to `[s_addr]`.
            match reg {
                VReg::Imm(imm) => self.emit_mov_imm(s_tmp, imm, OpWidth::W64)?,
                _ => {
                    if let Some(backing) = self.resolve_hybrid_backing(reg) {
                        self.emit_load_backing(s_tmp, backing, sp_delta)?;
                    } else {
                        let src_phys = Self::gpr_arm_or_x86(reg)?;
                        self.emit_mov_reg(s_tmp, src_phys, OpWidth::W64)?;
                    }
                }
            }
            self.emit_ldst_unsigned(s_tmp, s_addr, size_enc, 0b00, 0);
        }

        self.emit_scratch_restore(&scratches);
        let resume_pos = self.code.position();
        self.deferred_mem_slow_paths.push(DeferredA64MemSlowPath {
            branch_sites: slow_sites,
            resume_pos,
            scratches,
            guest_pc,
            is_load,
            reg,
            addr: addr.clone(),
            width,
            sign,
        });
        Ok(true)
    }

    /// Emit all deferred cold helper slow paths at the tail of `lower_function`,
    /// patching each fast-path miss branch and branching back to `resume_pos`.
    pub(super) fn emit_deferred_mem_slow_paths(&mut self) -> Result<(), LowerError> {
        let slow_paths = std::mem::take(&mut self.deferred_mem_slow_paths);
        for item in slow_paths {
            let slow_start = self.code.position();
            for (site_off, kind) in item.branch_sites {
                let word = match kind {
                    SlowBranchKind::Cbz(rt) if rt & 0x80 != 0 => {
                        // TBNZ rt, #0, imm14
                        let reg = rt & 0x7f;
                        let imm14 = Self::branch_scaled_imm(site_off, slow_start, 14)?;
                        0x3700_0000 | (imm14 << 5) | u32::from(reg)
                    }
                    SlowBranchKind::Cbz(rt) => {
                        let imm19 = Self::branch_scaled_imm(site_off, slow_start, 19)?;
                        0xb400_0000 | (imm19 << 5) | u32::from(rt)
                    }
                    SlowBranchKind::Cbnz(rt) => {
                        let imm19 = Self::branch_scaled_imm(site_off, slow_start, 19)?;
                        0xb500_0000 | (imm19 << 5) | u32::from(rt)
                    }
                    SlowBranchKind::TbnzBit12(rt) => {
                        let imm14 = Self::branch_scaled_imm(site_off, slow_start, 14)?;
                        0x3760_0000 | (imm14 << 5) | u32::from(rt)
                    }
                };
                self.code.patch_i32(site_off, word as i32);
            }
            // Restore the 3 fast-path scratch registers before entering the exact
            // helper-backed slow path (which spills full guest state cleanly).
            self.emit_scratch_restore(&item.scratches);
            if item.is_load {
                self.emit_jit_mem_load_op(
                    item.guest_pc,
                    item.reg,
                    &item.addr,
                    item.width,
                    item.sign,
                )?;
            } else {
                self.emit_jit_mem_store_op(item.guest_pc, item.reg, &item.addr, item.width)?;
            }
            let jmp_off = self.code.position();
            let imm26 = Self::branch_scaled_imm(jmp_off, item.resume_pos, 26)?;
            self.emit(0x1400_0000 | imm26);
        }
        let _ = BranchFixup {
            offset: 0,
            target: crate::ir::types::BlockId(0),
            kind: BranchFixupKind::Uncond,
        };
        Ok(())
    }
}
