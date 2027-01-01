//! Inline 1024-entry direct-mapped fast-TLB probe for `Aarch64Lowerer`.
//!
//! When `self.mem_helpers && self.fast_tlb_enabled`, loads, stores, register
//! pairs, and `fast_atomic` probe `Aarch64GuestRegs::read_tlb_ptr` / `write_tlb_ptr` inline
//! using 3 scratch registers, which `linked` regions have free and others save
//! with push and pop, and **zero** `NZCV` modifications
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
//! In a linked region, a large access looks for its second page before that; see
//! `page_crossings`.
//!
//! Accesses that lie close together share a probe in linked regions; see
//! `shared_probes`. In a memory with allocation tags, an access that misses looks at
//! another table before the slow path; see `tagged_pages`.

use crate::abi::aarch64::{A64_FAST_TLB_BITS, Aarch64GuestRegs};
use crate::ir::types::{Address, MemWidth, OpWidth, SignExtend, VReg, VecWidth};
use crate::lower::LowerError;

use super::fast_atomic::CompareAndSwap;
use super::host::InterpretedAccess;
use super::linked::{Scratches, TemporaryHome};
use super::page_crossings::{PageLookup, SplitAccess};
use super::recent_pages::RecentMiss;
use super::shared_probes::HostAddress;
use super::state_regs::A64OperandBacking;
use super::tagged_pages::TaggedLookup;
use super::{A64_STATE_REG, Aarch64Lowerer, BranchFixup, BranchFixupKind};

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
    Swap(CompareAndSwap),
    /// An instruction in its original encoding, which the runtime interprets
    /// after a miss.
    Host(InterpretedAccess),
    /// An instruction whose transfer is `host`, see
    /// [`ArmHostAccess`](crate::ir::ops::ArmHostAccess).
    Transfer {
        host: u32,
        interpreted: InterpretedAccess,
    },
    /// An instruction without a memory operand, which the runtime interprets if
    /// its inline form does not know the result.
    Instruction {
        raw: u32,
        target: Option<VReg>,
    },
    /// `CLREX` while the monitor of the memory system may be armed.
    ClearExclusive,
}

/// A completed inline probe.
pub(super) struct FastTlbProbe {
    /// All three scratch registers.
    pub(super) scratches: Scratches,
    /// The register that holds the host address.
    pub(super) host_addr: u8,
    /// A register to add to it, for an access of one element.
    pub(super) index: Option<u8>,
    /// The index counts elements of the size of the access, not bytes.
    pub(super) index_is_scaled: bool,
    /// Distance of the access from it, in transferred elements. Is 0 if there is
    /// an `index`.
    pub(super) offset: u32,
    /// The scratch registers that are free for the access.
    pub(super) free: [u8; 2],
    pub(super) branch_sites: Vec<(usize, SlowBranchKind)>,
    /// The host address belongs to a run of accesses.
    pub(super) shared: Option<HostAddress>,
    /// The probe only looked at one page.
    pub(super) recent: Option<RecentMiss>,
    /// The probe looked at the table, and its access can cross a page.
    pub(super) lookup: Option<PageLookup>,
}

impl FastTlbProbe {
    pub(super) fn host_addr(&self) -> u8 {
        self.host_addr
    }

    /// The immediate of an unsigned-offset load or store at the host address,
    /// which counts the bytes in units of the transferred elements.
    pub(super) fn offset(&self) -> u32 {
        self.offset
    }

    /// The word of a load or store of `rt` at the host address, given the bits of
    /// its size, whether it is an access of a vector register, and its operation.
    pub(super) fn access_word(&self, rt: u8, size: u32, vector: bool, opc: u32) -> u32 {
        let common = size << 30
            | 0b111 << 27
            | u32::from(vector) << 26
            | opc << 22
            | u32::from(self.host_addr) << 5
            | u32::from(rt);
        match self.index {
            // LDR/STR (register) with an X register.
            Some(index) => {
                let shift = u32::from(self.index_is_scaled) << 12;
                common | 1 << 21 | u32::from(index) << 16 | 0b011 << 13 | shift | 0b10 << 10
            }
            // LDR/STR (immediate) with an unsigned offset.
            None => common | 0b01 << 24 | self.offset << 10,
        }
    }

    /// Bytes on the host stack until the access is finished.
    pub(super) fn stack_bytes(&self) -> u32 {
        self.scratches.stack_bytes()
    }

    /// The scratch registers that are free for the access.
    pub(super) fn free(&self) -> [u8; 2] {
        self.free
    }
}

/// Deferred cold helper-backed slow path for a fast-TLB memory op.
pub(super) struct DeferredA64MemSlowPath {
    /// Byte offsets of branches into this slow path: `(offset, kind)`.
    branch_sites: Vec<(usize, SlowBranchKind)>,
    /// Resume byte offset immediately after the inline fast path.
    resume_pos: usize,
    /// Scratch registers that must be popped before entering the helper slow path.
    scratches: Scratches,
    /// Temporary values of the instruction that are in registers.
    temporaries: Vec<TemporaryHome>,
    /// Guest PC of the block with the access.
    block_pc: u64,
    guest_pc: u64,
    addr: Address,
    access: FastTlbAccess,
    /// The access shares a probe that failed. Its own one can succeed.
    shared: Option<HostAddress>,
    /// The rest of the probe, which precedes the slow path.
    recent: Option<RecentMiss>,
    /// The lookup that missed, if a second page is worth another one.
    lookup: Option<PageLookup>,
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

    /// The host register that holds the guest register `vreg`, or its home. `None`
    /// for values that have to be loaded.
    pub(super) fn host_register(&self, vreg: VReg) -> Option<u8> {
        match self.resolve_hybrid_backing(vreg) {
            Some(A64OperandBacking::Phys(register)) => Some(register),
            Some(_) => None,
            None => Self::gpr_arm_or_x86(vreg)
                .ok()
                .filter(|&register| register < 31),
        }
    }

    /// The register that a store of `vreg` can name, which is XZR for zero.
    pub(super) fn stored_register(&self, vreg: VReg) -> Option<u8> {
        match vreg {
            VReg::Imm(0) => Some(31),
            _ => self.host_register(vreg),
        }
    }

    /// Emit guest effective address into `dst_phys` without clobbering `NZCV`.
    /// `sp_delta` is the current stack push delta above the virtual frame.
    pub(super) fn emit_fast_tlb_addr(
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
            Address::BaseOffset { base, offset, .. }
                if *offset != 0
                    && Self::signed_addsub_imm_fits(*offset)
                    && self.host_register(*base).is_some() =>
            {
                if let Some(base) = self.host_register(*base) {
                    self.emit_add_signed_imm(dst_phys, base, *offset, OpWidth::W64)?;
                }
            }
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
                let base_phys = match base.map(|base| (base, self.host_register(base))) {
                    Some((_, Some(register))) => register,
                    Some((base, None)) => {
                        load_vreg(self, dst_phys, base)?;
                        dst_phys
                    }
                    None => {
                        self.emit_mov_imm(dst_phys, 0, OpWidth::W64)?;
                        dst_phys
                    }
                };
                let index_phys = match self.host_register(*index) {
                    Some(register) => register,
                    None => {
                        load_vreg(self, tmp_phys, *index)?;
                        tmp_phys
                    }
                };
                let shift = (*scale as u32).trailing_zeros();
                self.emit_addsub_shifted(
                    dst_phys,
                    base_phys,
                    index_phys,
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

        let probe = self.emit_fast_tlb_probe(guest_pc, addr, &[reg], size, 1, is_load)?;
        let [s_tmp, _] = probe.free;
        let stack_bytes = probe.stack_bytes();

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
            let loaded = self.host_register(reg).unwrap_or(s_tmp);
            self.emit(probe.access_word(loaded, size_enc, false, opc));
            if loaded == s_tmp {
                self.emit_deliver_loaded(s_tmp, reg, stack_bytes)?;
            }
            FastTlbAccess::Load {
                dst: reg,
                width,
                sign,
            }
        } else {
            let stored = self.emit_stored_register(s_tmp, reg, stack_bytes)?;
            self.emit(probe.access_word(stored, size_enc, false, 0b00));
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
        let probe = self.emit_fast_tlb_probe(guest_pc, addr, &registers, bytes, 2, is_load)?;
        let (host_addr, offset, free) = (probe.host_addr, probe.offset, probe.free);
        let stack_bytes = probe.stack_bytes();
        let operands = |[first, second]: [u8; 2]| {
            (offset << 15)
                | (u32::from(second) << 10)
                | (u32::from(host_addr) << 5)
                | u32::from(first)
        };
        let access = if is_load {
            const LOAD: u32 = 1 << 22;
            let [first, second] = registers.map(|register| self.host_register(register));
            // Equal registers are not a valid encoding.
            let loaded = match (first, second) {
                (Some(first), Some(second)) if first == second => free,
                _ => [first.unwrap_or(free[0]), second.unwrap_or(free[1])],
            };
            self.emit(opcode | LOAD | operands(loaded));
            for index in 0..2 {
                if loaded[index] == free[index] {
                    self.emit_deliver_loaded(free[index], registers[index], stack_bytes)?;
                }
            }
            FastTlbAccess::LoadPair {
                dsts: registers,
                width,
            }
        } else {
            let first = self.emit_stored_register(free[0], registers[0], stack_bytes)?;
            let second = self.emit_stored_register(free[1], registers[1], stack_bytes)?;
            self.emit(opcode | operands([first, second]));
            FastTlbAccess::StorePair {
                srcs: registers,
                width,
            }
        };
        self.finish_fast_tlb_access(guest_pc, addr, probe, access);
        Ok(true)
    }

    /// The register that holds the value of `src` to store: its host register, XZR,
    /// or `scratch`. `stack_bytes` are on the host stack.
    pub(super) fn emit_stored_register(
        &mut self,
        scratch: u8,
        src: VReg,
        stack_bytes: u32,
    ) -> Result<u8, LowerError> {
        if let Some(register) = self.stored_register(src) {
            return Ok(register);
        }
        self.emit_fetch_stored(scratch, src, stack_bytes)?;
        Ok(scratch)
    }

    /// Move a loaded value from a scratch register to its guest destination
    /// while `stack_bytes` are on the host stack.
    pub(super) fn emit_deliver_loaded(
        &mut self,
        scratch: u8,
        dst: VReg,
        stack_bytes: u32,
    ) -> Result<(), LowerError> {
        if let Some(backing) = self.resolve_hybrid_backing(dst) {
            self.emit_store_backing(scratch, backing, stack_bytes)
        } else {
            let dst_phys = Self::dst_gpr_arm_or_x86(dst)?;
            self.emit_mov_reg(dst_phys, scratch, OpWidth::W64)
        }
    }

    /// Copy a value to store into a scratch register while `stack_bytes` are on
    /// the host stack.
    pub(super) fn emit_fetch_stored(
        &mut self,
        scratch: u8,
        src: VReg,
        stack_bytes: u32,
    ) -> Result<(), LowerError> {
        if let VReg::Imm(imm) = src {
            self.emit_mov_imm(scratch, imm, OpWidth::W64)
        } else if let Some(backing) = self.resolve_hybrid_backing(src) {
            self.emit_load_backing(scratch, backing, stack_bytes)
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
        self.finish_inline_access(guest_pc, addr, probe.branch_sites, probe.scratches, access);
        if let Some(last) = self.deferred_mem_slow_paths.last_mut() {
            last.shared = probe.shared;
            let missed = probe.recent.as_ref().map(|miss| miss.lookup.clone());
            last.lookup = probe.lookup.or(missed).filter(PageLookup::can_cross);
            last.recent = probe.recent;
        }
    }

    /// Restore `scratches` after the inline form of an instruction and queue the
    /// slow path that the branches at `branch_sites` lead to.
    pub(super) fn finish_inline_access(
        &mut self,
        guest_pc: u64,
        addr: &Address,
        branch_sites: Vec<(usize, SlowBranchKind)>,
        scratches: Scratches,
        access: FastTlbAccess,
    ) {
        self.release_scratches(&scratches);
        let resume_pos = self.code.position();
        self.deferred_mem_slow_paths.push(DeferredA64MemSlowPath {
            branch_sites,
            resume_pos,
            scratches,
            temporaries: self.current_temporaries(),
            block_pc: self.block_pc,
            guest_pc,
            addr: addr.clone(),
            access,
            shared: None,
            recent: None,
            lookup: None,
        });
    }

    /// Let the slow path of the last access continue at the current position,
    /// past operations that it has performed itself.
    pub(super) fn resume_slow_path_here(&mut self) {
        let position = self.code.position();
        if let Some(last) = self.deferred_mem_slow_paths.last_mut() {
            last.resume_pos = position;
        }
    }

    /// Probe the TLB for reads or writes of `bytes` bytes in `elements` elements
    /// at any alignment. See [`Self::emit_fast_tlb_probe_in`]. The probe can be
    /// one that several accesses share, so the access has to use
    /// [`FastTlbProbe::offset`], and [`FastTlbProbe::index`] for one element.
    pub(super) fn emit_fast_tlb_probe(
        &mut self,
        guest_pc: u64,
        addr: &Address,
        operands: &[VReg],
        bytes: u32,
        elements: u32,
        is_load: bool,
    ) -> Result<FastTlbProbe, LowerError> {
        let table_offset = if is_load {
            Aarch64GuestRegs::READ_TLB_PTR_OFFSET
        } else {
            Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET
        };
        if self.has_tagged_memory() {
            // The other probes find no page whose accesses are checked.
            return self.emit_fast_tlb_probe_in(
                guest_pc,
                table_offset,
                addr,
                operands,
                bytes,
                false,
            );
        }
        if let Some(probe) = self.try_emit_page_probe(guest_pc, addr, operands, bytes, elements)? {
            return Ok(probe);
        }
        if let Some(probe) =
            self.try_emit_shared_probe(guest_pc, addr, operands, bytes, elements)?
        {
            return Ok(probe);
        }
        let recent = self.try_emit_recent_probe(
            guest_pc,
            table_offset,
            addr,
            operands,
            bytes,
            elements,
            None,
        )?;
        if let Some(probe) = recent {
            return Ok(probe);
        }
        if is_load
            && elements == 1
            && let Some(probe) =
                self.try_emit_expecting_probe(guest_pc, table_offset, addr, operands, bytes)?
        {
            return Ok(probe);
        }
        let mut probe =
            self.emit_fast_tlb_probe_in(guest_pc, table_offset, addr, operands, bytes, false)?;
        probe.lookup = self.completed_lookup(&probe, table_offset, addr, bytes);
        Ok(probe)
    }

    /// Save three scratch registers, form the guest address, and probe the fast
    /// TLB whose address is at `table_offset` of the state for an access of
    /// `bytes` bytes, leaving the host address in a scratch register. Every miss
    /// branches with the scratch registers still saved. With `aligned`, an
    /// address that is not a multiple of `bytes` misses. `operands` are the
    /// transferred registers, which the scratch registers must not alias.
    pub(super) fn emit_fast_tlb_probe_in(
        &mut self,
        guest_pc: u64,
        table_offset: i32,
        addr: &Address,
        operands: &[VReg],
        bytes: u32,
        aligned: bool,
    ) -> Result<FastTlbProbe, LowerError> {
        self.emit_range_probe(guest_pc, table_offset, addr, operands, bytes, aligned, None)
    }

    /// The host registers that hold one of `registers`.
    pub(super) fn physical_registers(&self, registers: impl Iterator<Item = VReg>) -> Vec<u8> {
        registers
            .filter_map(|register| match self.resolve_hybrid_backing(register) {
                Some(A64OperandBacking::Phys(physical)) => Some(physical),
                _ => Self::gpr_arm_or_x86(register)
                    .ok()
                    .filter(|&physical| physical < 31),
            })
            .collect()
    }

    /// The host registers that an access to `addr` uses, `operands` being those
    /// that it transfers.
    pub(super) fn access_registers(&self, addr: &Address, operands: &[VReg]) -> Vec<u8> {
        let address_registers = match addr {
            Address::Direct(base) | Address::BaseOffset { base, .. } => [Some(*base), None],
            Address::BaseIndexScale { base, index, .. } => [*base, Some(*index)],
            _ => [None, None],
        };
        let used = operands.iter().copied();
        self.physical_registers(used.chain(address_registers.into_iter().flatten()))
    }

    /// The host register that holds the guest address `addr`, if there is one.
    pub(super) fn held_address_register(&self, addr: &Address) -> Option<u8> {
        match addr {
            Address::Direct(base)
            | Address::BaseOffset {
                base, offset: 0, ..
            } if self.mem_helper_addr_width == OpWidth::W64 => self.host_register(*base),
            _ => None,
        }
    }

    /// As [`Self::emit_fast_tlb_probe_in`], but with the host address in `result`
    /// if there is one. After a miss, `result` has an undefined value.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_range_probe(
        &mut self,
        guest_pc: u64,
        table_offset: i32,
        addr: &Address,
        operands: &[VReg],
        bytes: u32,
        aligned: bool,
        result: Option<u8>,
    ) -> Result<FastTlbProbe, LowerError> {
        // Avoid clobbering any physical register used by `operands` or `addr`.
        let avoid = self.access_registers(addr, operands);
        let is_tagged = self.has_tagged_memory();
        let scratches = self.take_scratches(&avoid, 3 + usize::from(is_tagged), true)?;
        let s_addr = scratches.registers[0];
        let s_tlb = scratches.registers[1];
        let s_tmp = scratches.registers[2];
        // A second lookup needs the address again.
        let s_page = scratches.registers.get(3).copied().unwrap_or(s_addr);
        let mut slow_sites = Vec::with_capacity(3);

        // 1. Compute the guest virtual address, unless a register holds it.
        let held = self.held_address_register(addr);
        if held.is_none() {
            self.emit_fast_tlb_addr(addr, s_addr, s_tmp, scratches.stack_bytes())?;
        }
        let va = held.unwrap_or(s_addr);

        // 2. An access that has to be aligned stays within its page then.
        //    s_tmp = va & (bytes - 1); nonzero -> slow path.
        if bytes > 1 && aligned {
            debug_assert!(bytes.is_power_of_two());
            self.emit_logic_imm_mask(s_tmp, va, 0b00, i64::from(bytes - 1), OpWidth::W64)?;
            let misaligned = self.code.position();
            self.emit(0xb500_0000 | u32::from(s_tmp)); // cbnz s_tmp, slow
            slow_sites.push((misaligned, SlowBranchKind::Cbnz(s_tmp)));
        }

        // 3. Load the fast-TLB base pointer, which a linked region always has.
        let table = self.emit_slot_value(table_offset as u32, s_tlb);
        if self.linked.is_none() {
            let null_tlb = self.code.position();
            self.emit(0xb400_0000 | u32::from(table)); // cbz s_tlb, slow
            slow_sites.push((null_tlb, SlowBranchKind::Cbz(table)));
        }

        // 4. Index = (va >> 12) & 0x3FF; entry_ptr = tlb_ptr + (index << 4).
        self.emit_bitfield(
            s_tmp,
            va,
            0b10,
            12,
            12 + A64_FAST_TLB_BITS - 1,
            OpWidth::W64,
        )?;
        self.emit_addsub_shifted(s_tlb, table, s_tmp, false, false, 0, 4, OpWidth::W64)?;

        // 5. Load `(vpage_tag -> s_tmp, host_addend -> s_tlb)` via `ldp s_tmp, s_tlb, [s_tlb]`.
        self.emit(
            0xa940_0000 | (u32::from(s_tlb) << 10) | (u32::from(s_tlb) << 5) | u32::from(s_tmp),
        );

        // 6. Form the host address `va + s_tlb` before `s_addr` is reduced to a
        //    page. A miss discards both.
        let host_addr = result.unwrap_or(s_tlb);
        self.emit_addsub_reg(host_addr, va, s_tlb, false, false, OpWidth::W64)?;

        // 7. Compare the whole tag with the page of the last byte, without
        //    touching NZCV. The tag is a page with the index of the first byte,
        //    so an access that crosses into the next page misses. The INVALID
        //    tag `u64::MAX` is not page-aligned, so it never matches.
        let mut last = va;
        if bytes > 1 && !aligned {
            let beyond = i64::from(bytes - 1);
            self.emit_addsub_imm(s_page, va, beyond, false, false, OpWidth::W64)?;
            last = s_page;
        }
        self.emit_logic_imm_mask(s_page, last, 0b00, !0xFFF, OpWidth::W64)?;
        self.emit_logic_reg_n(s_tmp, s_tmp, s_page, 0b10, false, OpWidth::W64)?; // eor s_tmp, s_tmp, s_page
        let tag_miss = self.code.position();
        if is_tagged {
            self.emit(0xb400_0000 | u32::from(s_tmp)); // cbz s_tmp, <found>
            let lookup = TaggedLookup {
                guest_pc,
                table: table_offset,
                va,
                bytes,
                aligned,
                work: [s_page, s_tlb, s_tmp],
            };
            let found = self.emit_tagged_lookup(lookup, &mut slow_sites)?;
            if found != host_addr {
                self.emit_mov_reg(host_addr, found, OpWidth::W64)?;
            }
            self.patch_compare_branch_to_current(tag_miss, s_tmp, false)?;
        } else {
            self.emit(0xb500_0000 | u32::from(s_tmp)); // cbnz s_tmp, slow
            slow_sites.push((tag_miss, SlowBranchKind::Cbnz(s_tmp)));
        }

        Ok(FastTlbProbe {
            scratches,
            host_addr,
            index: None,
            index_is_scaled: false,
            offset: 0,
            free: [s_tmp, s_addr],
            branch_sites: slow_sites,
            shared: None,
            recent: None,
            lookup: None,
        })
    }

    /// Emit all deferred cold helper slow paths at the tail of `lower_function`,
    /// patching each fast-path miss branch and branching back to `resume_pos`.
    pub(super) fn emit_deferred_mem_slow_paths(&mut self) -> Result<(), LowerError> {
        self.end_linked_blocks();
        // The slow path of a shared probe has a probe with its own slow path.
        while !self.deferred_mem_slow_paths.is_empty() {
            let slow_paths = std::mem::take(&mut self.deferred_mem_slow_paths);
            self.emit_mem_slow_paths(slow_paths)?;
        }
        Ok(())
    }

    fn emit_mem_slow_paths(
        &mut self,
        slow_paths: Vec<DeferredA64MemSlowPath>,
    ) -> Result<(), LowerError> {
        for item in slow_paths {
            // An access with a translation from in front of its loop has no miss.
            if item.branch_sites.is_empty() && item.recent.is_none() {
                continue;
            }
            let mut branch_sites = item.branch_sites;
            if let Some(miss) = &item.recent {
                let (absent, register) = self.emit_recent_miss(miss)?;
                branch_sites.push((absent, SlowBranchKind::Cbnz(register)));
            }
            let slow_start = self.code.position();
            for (site_off, kind) in branch_sites {
                let imm19 = Self::branch_scaled_imm(site_off, slow_start, 19)?;
                let word = match kind {
                    SlowBranchKind::Cbz(rt) => 0xb400_0000 | (imm19 << 5) | u32::from(rt),
                    SlowBranchKind::Cbnz(rt) => 0xb500_0000 | (imm19 << 5) | u32::from(rt),
                };
                self.code.patch_i32(site_off, word as i32);
            }
            self.set_current_temporaries(item.temporaries);
            self.block_pc = item.block_pc;
            if let Some(lookup) = &item.lookup {
                // The lookup of a run is for more than the pair.
                let split = item.shared.is_none().then_some(SplitAccess {
                    access: item.access,
                    scratches: &item.scratches,
                    end: item.resume_pos,
                });
                self.emit_lookup_of_two_pages(lookup, split)?;
            }
            // Restore the saved fast-path scratch registers before entering the exact
            // helper-backed slow path (which spills full guest state cleanly).
            self.emit_saved_scratches(&item.scratches);
            if let Some(shared) = item.shared {
                self.emit_access_alone(item.guest_pc, &item.addr, item.access, shared)?;
            } else {
                self.emit_access_helper(item.guest_pc, &item.addr, item.access)?;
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

    /// Perform an access through the runtime.
    fn emit_access_helper(
        &mut self,
        guest_pc: u64,
        addr: &Address,
        access: FastTlbAccess,
    ) -> Result<(), LowerError> {
        match access {
            FastTlbAccess::Load { dst, width, sign } => {
                self.emit_jit_mem_load_op(guest_pc, dst, addr, width, sign)
            }
            FastTlbAccess::Store { src, width } => {
                self.emit_jit_mem_store_op(guest_pc, src, addr, width)
            }
            FastTlbAccess::LoadPair { dsts, width } => {
                self.emit_jit_atomic_pair_load(guest_pc, dsts[0], dsts[1], addr, width)
            }
            FastTlbAccess::StorePair { srcs, width } => {
                self.emit_jit_atomic_pair_store(guest_pc, srcs[0], srcs[1], addr, width)
            }
            FastTlbAccess::VectorLoad { dst, width } => {
                self.emit_jit_vload_op(guest_pc, dst, addr, width)
            }
            FastTlbAccess::VectorStore { src, width } => {
                self.emit_jit_vstore_op(guest_pc, src, addr, width)
            }
            FastTlbAccess::VectorPair {
                registers,
                width,
                is_load,
            } => self.emit_jit_vector_pair_op(guest_pc, registers, addr, width, is_load),
            FastTlbAccess::Swap(swap) => self.emit_checked_swap(guest_pc, addr, swap),
            FastTlbAccess::Host(interpreted) | FastTlbAccess::Transfer { interpreted, .. } => {
                self.emit_access_callout(interpreted, addr)
            }
            FastTlbAccess::Instruction { raw, target } => {
                self.emit_instruction_helper(guest_pc, raw, target)
            }
            FastTlbAccess::ClearExclusive => self.emit_jit_clear_exclusive(),
        }
    }
}
