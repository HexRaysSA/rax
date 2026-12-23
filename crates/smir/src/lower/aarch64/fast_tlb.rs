//! Inline 1024-entry direct-mapped fast-TLB probe for `Aarch64Lowerer`.
//!
//! When `self.mem_helpers && self.fast_tlb_enabled`, loads, stores, and register
//! pairs probe `Aarch64GuestRegs::read_tlb_ptr` / `write_tlb_ptr` inline
//! using 3 push/pop-saved scratch registers and **zero** `NZCV` modifications
//! (`and`, `add`, `ubfx`, `ldp`, `eor`, `lsr`, `cbz`, `cbnz` are all
//! flag-neutral on AArch64). One probe covers both halves of a pair, and the
//! access itself is the host's own `LDP`/`STP` or vector load or store, so it
//! keeps the guest instruction's single-copy atomicity.
//!
//! Misses branch with `cbz`/`cbnz`, which reach 1 MiB. The slow paths of a
//! region full of accesses lie further away than the 32 KiB of a `tbnz`.
//!
//! Any disabled TLB pointer (`0`), page-crossing access, MMIO/code-page/RO miss,
//! or TLB tag mismatch jumps cleanly to a deferred cold slow path emitted at the
//! tail of `lower_function`, which runs the exact MMU-translated helper callout.

use crate::abi::aarch64::{A64_FAST_TLB_BITS, Aarch64GuestRegs};
use crate::ir::types::{Address, MemWidth, OpWidth, SignExtend, VReg, VecWidth};
use crate::lower::LowerError;

use super::{A64_STATE_REG, Aarch64Lowerer, BranchFixup, BranchFixupKind};

/// Bytes that the three saved scratch registers occupy on the host stack.
const SCRATCH_BYTES: u32 = 3 * 16;

/// An access with an inline fast-TLB form and a checked helper form.
#[derive(Clone, Copy, Debug)]
pub(super) enum FastTlbAccess {
    Load {
        dst: VReg,
        width: MemWidth,
        sign: SignExtend,
    },
    Store {
        src: VReg,
        width: MemWidth,
    },
    LoadPair {
        dsts: [VReg; 2],
        width: MemWidth,
    },
    StorePair {
        srcs: [VReg; 2],
        width: MemWidth,
    },
    VectorLoad {
        dst: VReg,
        width: VecWidth,
    },
    VectorStore {
        src: VReg,
        width: VecWidth,
    },
    VectorPair {
        registers: [VReg; 2],
        width: MemWidth,
        is_load: bool,
    },
}

/// A completed inline probe.
pub(super) struct FastTlbProbe {
    /// All three saved registers, in save order.
    scratches: [u8; 3],
    /// The scratch register that holds the host address.
    host_addr: u8,
    /// The scratch registers that are free for the access.
    free: [u8; 2],
    branch_sites: Vec<(usize, SlowBranchKind)>,
}

impl FastTlbProbe {
    pub(super) fn host_addr(&self) -> u8 {
        self.host_addr
    }
}

/// Deferred cold helper-backed slow path for a fast-TLB memory op.
pub(super) struct DeferredA64MemSlowPath {
    /// Byte offsets of branches into this slow path: `(offset, kind)`.
    branch_sites: Vec<(usize, SlowBranchKind)>,
    /// Resume byte offset immediately after the inline fast path.
    resume_pos: usize,
    /// Scratch registers that must be popped before entering the helper slow path.
    scratches: [u8; 3],
    guest_pc: u64,
    addr: Address,
    access: FastTlbAccess,
}

#[derive(Clone, Copy)]
pub(super) enum SlowBranchKind {
    Cbz(u8),
    Cbnz(u8),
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
            Address::Absolute(_) | Address::PcRel { base: Some(_), .. } => true,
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
            Address::PcRel {
                offset,
                base: Some(base),
                ..
            } => {
                let target = base.wrapping_add_signed(*offset);
                self.emit_mov_imm(dst_phys, target as i64, OpWidth::W64)?;
            }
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

        let probe = self.emit_fast_tlb_probe(addr, &[reg], size, is_load)?;
        let (s_addr, [s_tmp, _]) = (probe.host_addr, probe.free);

        let size_enc = match size {
            1 => 0u32,
            2 => 1,
            4 => 2,
            _ => 3,
        };
        let access = if is_load {
            let opc = match (size, sign, self.mem_helper_addr_width) {
                (1 | 2, SignExtend::Sign, OpWidth::W32) => 0b11u32, // LDRSB/LDRSH Wt (32-bit sign-extend, zero-extend 63:32)
                (1 | 2 | 4, SignExtend::Sign, _) => 0b10u32, // LDRSB/LDRSH/LDRSW Xt (64-bit sign-extend)
                _ => 0b01u32,                                // LDRB/LDRH/LDRW/LDR
            };
            self.emit_ldst_unsigned(s_tmp, s_addr, size_enc, opc, 0);
            self.emit_deliver_loaded(s_tmp, reg)?;
            FastTlbAccess::Load {
                dst: reg,
                width,
                sign,
            }
        } else {
            self.emit_fetch_stored(s_tmp, reg)?;
            self.emit_ldst_unsigned(s_tmp, s_addr, size_enc, 0b00, 0);
            FastTlbAccess::Store { src: reg, width }
        };
        self.finish_fast_tlb_access(guest_pc, addr, probe, access);
        Ok(true)
    }

    /// Whether the inline form can serve a pair or vector access to `addr`.
    /// These have 64-bit guest addresses and no per-access alignment check.
    pub(super) fn wide_fast_tlb_supported(&self, addr: &Address) -> bool {
        self.fast_tlb_enabled
            && self.mem_helper_addr_width == OpWidth::W64
            && !self.require_word_aligned_pairs
            && self.fast_tlb_addr_supported(addr)
    }

    /// Try to emit an inline fast-TLB `LDP` or `STP` of two 4- or 8-byte
    /// general-purpose registers. Returns `Ok(false)` to fall back to the pair
    /// helper.
    pub(super) fn try_emit_fast_tlb_gpr_pair(
        &mut self,
        guest_pc: u64,
        registers: [VReg; 2],
        addr: &Address,
        width: MemWidth,
        is_load: bool,
    ) -> Result<bool, LowerError> {
        // LDP/STP (signed offset) of W and X registers, without the L bit.
        let opcode: u32 = match width {
            MemWidth::B4 => 0x2900_0000,
            MemWidth::B8 => 0xa900_0000,
            _ => return Ok(false),
        };
        let register_supported = |register: VReg| {
            self.resolve_hybrid_backing(register).is_some()
                || if is_load {
                    Self::dst_gpr_arm_or_x86(register).is_ok()
                } else {
                    matches!(register, VReg::Imm(_)) || Self::gpr_arm_or_x86(register).is_ok()
                }
        };
        if !self.wide_fast_tlb_supported(addr) || !registers.into_iter().all(register_supported) {
            return Ok(false);
        }

        let bytes = 2 * Self::mem_width_bytes(width)?;
        let probe = self.emit_fast_tlb_probe(addr, &registers, bytes, is_load)?;
        let (host_addr, [first, second]) = (probe.host_addr, probe.free);
        let operands = (u32::from(second) << 10) | (u32::from(host_addr) << 5) | u32::from(first);
        let access = if is_load {
            const LOAD: u32 = 1 << 22;
            self.emit(opcode | LOAD | operands);
            self.emit_deliver_loaded(first, registers[0])?;
            self.emit_deliver_loaded(second, registers[1])?;
            FastTlbAccess::LoadPair {
                dsts: registers,
                width,
            }
        } else {
            self.emit_fetch_stored(first, registers[0])?;
            self.emit_fetch_stored(second, registers[1])?;
            self.emit(opcode | operands);
            FastTlbAccess::StorePair {
                srcs: registers,
                width,
            }
        };
        self.finish_fast_tlb_access(guest_pc, addr, probe, access);
        Ok(true)
    }

    /// Move a loaded value from a scratch register to its guest destination
    /// while the scratch registers are still saved on the host stack.
    fn emit_deliver_loaded(&mut self, scratch: u8, dst: VReg) -> Result<(), LowerError> {
        if let Some(backing) = self.resolve_hybrid_backing(dst) {
            self.emit_store_backing(scratch, backing, SCRATCH_BYTES)
        } else {
            let dst_phys = Self::dst_gpr_arm_or_x86(dst)?;
            self.emit_mov_reg(dst_phys, scratch, OpWidth::W64)
        }
    }

    /// Copy a value to store into a scratch register while the scratch
    /// registers are saved on the host stack.
    fn emit_fetch_stored(&mut self, scratch: u8, src: VReg) -> Result<(), LowerError> {
        if let VReg::Imm(imm) = src {
            self.emit_mov_imm(scratch, imm, OpWidth::W64)
        } else if let Some(backing) = self.resolve_hybrid_backing(src) {
            self.emit_load_backing(scratch, backing, SCRATCH_BYTES)
        } else {
            let src_phys = Self::gpr_arm_or_x86(src)?;
            self.emit_mov_reg(scratch, src_phys, OpWidth::W64)
        }
    }

    /// Restore the scratch registers after the inline access and queue the
    /// helper-backed slow path that its misses branch to.
    pub(super) fn finish_fast_tlb_access(
        &mut self,
        guest_pc: u64,
        addr: &Address,
        probe: FastTlbProbe,
        access: FastTlbAccess,
    ) {
        self.emit_scratch_restore(&probe.scratches);
        let resume_pos = self.code.position();
        self.deferred_mem_slow_paths.push(DeferredA64MemSlowPath {
            branch_sites: probe.branch_sites,
            resume_pos,
            scratches: probe.scratches,
            guest_pc,
            addr: addr.clone(),
            access,
        });
    }

    /// Save three scratch registers, form the guest address, and probe the fast
    /// TLB for an access of `bytes` bytes, leaving the host address in a scratch
    /// register. Every miss branches with the scratch registers still saved.
    /// `operands` are the transferred registers, which the scratch registers
    /// must not alias.
    pub(super) fn emit_fast_tlb_probe(
        &mut self,
        addr: &Address,
        operands: &[VReg],
        bytes: u32,
        is_load: bool,
    ) -> Result<FastTlbProbe, LowerError> {
        // Avoid clobbering any physical register used by `operands` or `addr`.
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
        for &operand in operands {
            add_phys(operand);
        }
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

        self.emit_scratch_save(&scratches);
        let mut slow_sites = Vec::with_capacity(3);

        // 1. Compute guest virtual address into `s_addr`.
        self.emit_fast_tlb_addr(addr, s_addr, s_tmp, SCRATCH_BYTES)?;

        // 2. Page-crossing check (only needed when bytes > 1):
        //    s_tmp = ((s_addr & 0xFFF) + (bytes - 1)) >> 12; nonzero -> slow path.
        if bytes > 1 {
            let (n, immr, imms) = Self::logical_bitmask_imm(0xFFF, OpWidth::W64)?;
            self.emit_logic_imm(s_tmp, s_addr, 0b00, n, immr, imms, OpWidth::W64)?;
            self.emit_addsub_imm(
                s_tmp,
                s_tmp,
                i64::from(bytes - 1),
                false,
                false,
                OpWidth::W64,
            )?;
            self.emit_bitfield(s_tmp, s_tmp, 0b10, 12, 63, OpWidth::W64)?; // lsr s_tmp, s_tmp, #12
            let crossing = self.code.position();
            self.emit(0xb500_0000 | u32::from(s_tmp)); // cbnz s_tmp, slow
            slow_sites.push((crossing, SlowBranchKind::Cbnz(s_tmp)));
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

        // 6. Form the host address `s_tlb = s_addr + s_tlb` before `s_addr` is
        //    reduced to its page. A miss discards both.
        self.emit_addsub_reg(s_tlb, s_addr, s_tlb, false, false, OpWidth::W64)?;

        // 7. Compare the whole tag with the page, without touching NZCV. The
        //    INVALID tag `u64::MAX` is not page-aligned, so it never matches.
        let (n, immr, imms) = Self::logical_bitmask_imm(!0xFFF, OpWidth::W64)?;
        self.emit_logic_imm(s_addr, s_addr, 0b00, n, immr, imms, OpWidth::W64)?;
        self.emit_logic_reg_n(s_tmp, s_tmp, s_addr, 0b10, false, OpWidth::W64)?; // eor s_tmp, s_tmp, s_addr
        let tag_miss = self.code.position();
        self.emit(0xb500_0000 | u32::from(s_tmp)); // cbnz s_tmp, slow
        slow_sites.push((tag_miss, SlowBranchKind::Cbnz(s_tmp)));

        Ok(FastTlbProbe {
            scratches,
            host_addr: s_tlb,
            free: [s_tmp, s_addr],
            branch_sites: slow_sites,
        })
    }

    /// Emit all deferred cold helper slow paths at the tail of `lower_function`,
    /// patching each fast-path miss branch and branching back to `resume_pos`.
    pub(super) fn emit_deferred_mem_slow_paths(&mut self) -> Result<(), LowerError> {
        let slow_paths = std::mem::take(&mut self.deferred_mem_slow_paths);
        for item in slow_paths {
            let slow_start = self.code.position();
            for (site_off, kind) in item.branch_sites {
                let imm19 = Self::branch_scaled_imm(site_off, slow_start, 19)?;
                let word = match kind {
                    SlowBranchKind::Cbz(rt) => 0xb400_0000 | (imm19 << 5) | u32::from(rt),
                    SlowBranchKind::Cbnz(rt) => 0xb500_0000 | (imm19 << 5) | u32::from(rt),
                };
                self.code.patch_i32(site_off, word as i32);
            }
            // Restore the 3 fast-path scratch registers before entering the exact
            // helper-backed slow path (which spills full guest state cleanly).
            self.emit_scratch_restore(&item.scratches);
            let (guest_pc, addr) = (item.guest_pc, &item.addr);
            match item.access {
                FastTlbAccess::Load { dst, width, sign } => {
                    self.emit_jit_mem_load_op(guest_pc, dst, addr, width, sign)?
                }
                FastTlbAccess::Store { src, width } => {
                    self.emit_jit_mem_store_op(guest_pc, src, addr, width)?
                }
                FastTlbAccess::LoadPair { dsts, width } => {
                    self.emit_jit_atomic_pair_load(guest_pc, dsts[0], dsts[1], addr, width)?
                }
                FastTlbAccess::StorePair { srcs, width } => {
                    self.emit_jit_atomic_pair_store(guest_pc, srcs[0], srcs[1], addr, width)?
                }
                FastTlbAccess::VectorLoad { dst, width } => {
                    self.emit_jit_vload_op(guest_pc, dst, addr, width)?
                }
                FastTlbAccess::VectorStore { src, width } => {
                    self.emit_jit_vstore_op(guest_pc, src, addr, width)?
                }
                FastTlbAccess::VectorPair {
                    registers,
                    width,
                    is_load,
                } => self.emit_jit_vector_pair_op(guest_pc, registers, addr, width, is_load)?,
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
