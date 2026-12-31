//! Hybrid identity + state-backed reserved/virtual register support for `Aarch64Lowerer`.
//!
//! The AArch64 entry trampolines (`rax_a64_enter_native*`) reserve four host
//! registers:
//! - `x18`: macOS / platform register
//! - `x28`: persistent `*mut Aarch64GuestRegs` state pointer (`A64_STATE_REG`)
//! - `x30`: trampoline return link register
//! - `sp`:  host stack pointer
//!
//! Guest `X0..X17`, `X19..X27`, `X29`, and `V0..V31` remain 1:1 identity-mapped
//! with zero overhead. When `hybrid_state_regs` is enabled (the default for any
//! runtime-backed region with `X28` holding `*mut Aarch64GuestRegs`), any
//! operation referencing guest `SP`, `X18`, `X28`, `X30`, or an uneliminated
//! `VReg::Virtual(id)` transparently materializes those operands into temporary
//! push/pop-saved scratch registers, runs the exact physical lowerer, and stores
//! non-physical destinations back to `[x28, #slot]` or `[sp, #virtual_slot]`
//! without disturbing `NZCV`.
//!
//! A linked region keeps the slots that it uses often, and its scratch values, in
//! host registers that its guest code does not name. If the code names too many, the
//! least used of them are accessed like `X18`; see `linked`.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::hash::FastHashSet;
use crate::ir::ops::{ArmRuntimeOp, OpKind, SmirOp};
use crate::ir::types::{Address, ArchReg, ArmReg, OpWidth, SrcOperand, VReg, VirtualId};
use crate::ir::{SmirFunction, Terminator};
use crate::lower::LowerError;

use super::kept_values::PlacedOperand;
use super::operand_table::OperandTable;
use super::{A64_GUEST_SP_OFFSET, A64_STATE_REG, Aarch64Lowerer};

/// Storage class of an operand in hybrid `Aarch64Lowerer` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum A64OperandBacking {
    /// Live in host GPR `reg`.
    Phys(u8),
    /// Stored in `Aarch64GuestRegs` at `[x28, #byte_offset]`.
    StateSlot(u32),
    /// Stored in the function's stack frame at `[sp, #(frame_offset + sp_delta)]`.
    VirtualSlot(u32),
}

impl Aarch64Lowerer {
    /// Enable hybrid state-backed materialization for guest `SP`/`X18`/`X28`/`X30`
    /// and stack-frame allocation for uneliminated `VReg::Virtual` temporaries.
    /// Requires `X28` to hold `*mut Aarch64GuestRegs` (true for all runtime
    /// trampoline invocations).
    pub fn set_hybrid_state_regs(&mut self, enable: bool) {
        self.hybrid_state_regs = enable;
    }

    /// Guest registers whose physical names belong to the host trampoline.
    #[inline]
    pub(super) fn is_reserved_gpr(vreg: VReg) -> bool {
        matches!(
            vreg,
            VReg::Arch(ArchReg::Arm(
                ArmReg::Sp | ArmReg::X(18) | ArmReg::X(28) | ArmReg::X(30)
            ))
        )
    }

    /// Whether `vreg` is in guest state: a reserved register, or one that a linked
    /// region leaves there.
    #[inline]
    pub(super) fn is_state_backed_gpr(&self, vreg: VReg) -> bool {
        Self::is_reserved_gpr(vreg)
            || matches!(vreg, VReg::Arch(ArchReg::Arm(ArmReg::X(n))) if self.is_left_in_file(n))
    }

    /// True if `vreg` requires backing in guest state or the virtual stack frame.
    #[inline]
    pub(super) fn is_non_physical_gpr(&self, vreg: VReg) -> bool {
        self.is_state_backed_gpr(vreg) || matches!(vreg, VReg::Virtual(_))
    }

    /// The low half of a product of 128 bits if nothing reads it, as for `UMULH`. It
    /// needs no storage.
    pub(super) fn unread_product(&self, kind: &OpKind) -> Option<VReg> {
        match *kind {
            OpKind::MulU {
                dst_lo,
                dst_hi: Some(_),
                width: OpWidth::W64,
                ..
            }
            | OpKind::MulS {
                dst_lo,
                dst_hi: Some(_),
                width: OpWidth::W64,
                ..
            } => self.is_unread(dst_lo).then_some(dst_lo),
            _ => None,
        }
    }

    /// Resolve a GPR or virtual `VReg` to its hybrid backing storage.
    pub(super) fn resolve_hybrid_backing(&self, vreg: VReg) -> Option<A64OperandBacking> {
        if let Some(home) = self.register_home(vreg) {
            return Some(A64OperandBacking::Phys(home));
        }
        match vreg {
            VReg::Arch(ArchReg::Arm(ArmReg::X(n @ 0..=30))) => {
                Some(if self.is_state_backed_gpr(vreg) {
                    A64OperandBacking::StateSlot(u32::from(n) * 8)
                } else {
                    A64OperandBacking::Phys(n)
                })
            }
            VReg::Arch(ArchReg::Arm(ArmReg::Sp)) => {
                Some(A64OperandBacking::StateSlot(A64_GUEST_SP_OFFSET))
            }
            VReg::Virtual(id) => self
                .virtual_slots
                .get(&id)
                .copied()
                .map(A64OperandBacking::VirtualSlot),
            _ => None,
        }
    }

    /// Collect all `VReg::Virtual` IDs in non-exit blocks that may need stack
    /// slots, assigning 16-byte-aligned offsets from `[sp + 0]`.
    pub(super) fn allocate_virtual_frame(&mut self, func: &SmirFunction, operands: &OperandTable) {
        self.virtual_slots.clear();
        self.virtual_frame_size = 0;
        if !self.hybrid_state_regs {
            return;
        }
        let mut ids = FastHashSet::default();
        for (block_index, block) in func.blocks.iter().enumerate() {
            if self.native_exits.contains_key(&block.id)
                || self.fallback_blocks.contains_key(&block.id)
            {
                continue;
            }
            let (folded_idx, _) = Self::folded_branch_condition(block);
            for position in 0..block.ops.len() {
                if Some(position) == folded_idx {
                    continue;
                }
                for &(register, _) in operands.get(block_index, position) {
                    if let VReg::Virtual(id) = register {
                        ids.insert(id);
                    }
                }
            }
            match &block.terminator {
                Terminator::CondBranch { cond, .. } if folded_idx.is_none() => {
                    if let VReg::Virtual(id) = *cond {
                        ids.insert(id);
                    }
                }
                Terminator::IndirectBranch { target, .. }
                | Terminator::Switch { index: target, .. } => {
                    if let VReg::Virtual(id) = *target {
                        ids.insert(id);
                    }
                }
                Terminator::Call { target, .. } | Terminator::TailCall { target, .. } => {
                    for reg in target.regs() {
                        if let VReg::Virtual(id) = reg {
                            ids.insert(id);
                        }
                    }
                }
                _ => {}
            }
        }
        let mut sorted: Vec<VirtualId> = ids.into_iter().collect();
        sorted.sort_by_key(|id| id.0);
        let mut slots = self.temporary_homes();
        for id in sorted {
            let index = self.temporary_number(id).unwrap_or_else(|| {
                slots += 1;
                slots - 1
            });
            self.virtual_slots.insert(id, (index as u32) * 16);
        }
        self.virtual_frame_size = (slots as u32) * 16;
    }

    /// Emit function-entry stack-frame allocation (`sub sp, sp, #frame_size`),
    /// preserving `NZCV`.
    pub(super) fn emit_virtual_frame_prologue(&mut self) -> Result<(), LowerError> {
        self.emit_sp_adjust(-(self.virtual_frame_size as i64))
    }

    /// Emit stack-frame teardown (`add sp, sp, #frame_size`) right before `ret`,
    /// preserving `NZCV`.
    pub(super) fn emit_virtual_frame_epilogue(&mut self) -> Result<(), LowerError> {
        self.emit_sp_adjust(self.virtual_frame_size as i64)
    }

    fn emit_sp_adjust(&mut self, mut delta: i64) -> Result<(), LowerError> {
        if delta == 0 {
            return Ok(());
        }
        let sub = delta < 0;
        let mut rem = delta.unsigned_abs();
        while rem > 0 {
            // Unshifted imm12 fits up to 4080 (multiple of 16).
            let chunk = rem.min(4080) as i64;
            self.emit_addsub_imm(31, 31, chunk, sub, false, OpWidth::W64)?;
            rem -= chunk as u64;
        }
        let _ = &mut delta;
        Ok(())
    }

    /// Load a 64-bit value from `backing` into physical GPR `dst_phys` without
    /// modifying `NZCV`. `sp_delta` is the number of bytes currently pushed onto
    /// the host stack above the virtual frame base.
    pub(super) fn emit_load_backing(
        &mut self,
        dst_phys: u8,
        backing: A64OperandBacking,
        sp_delta: u32,
    ) -> Result<(), LowerError> {
        match backing {
            A64OperandBacking::Phys(src) => {
                if dst_phys != src {
                    self.emit_mov_reg(dst_phys, src, OpWidth::W64)?;
                }
            }
            A64OperandBacking::StateSlot(byte_off) => {
                debug_assert_eq!(byte_off % 8, 0);
                self.emit_ldst_unsigned(dst_phys, A64_STATE_REG, 3, 0b01, byte_off / 8);
            }
            A64OperandBacking::VirtualSlot(slot_off) => {
                let total =
                    slot_off
                        .checked_add(sp_delta)
                        .ok_or_else(|| LowerError::InvalidOperand {
                            op: "AArch64 virtual stack load".into(),
                            operand: format!("slot={slot_off} sp_delta={sp_delta}"),
                        })?;
                self.emit_sp_offset_ldst(dst_phys, total, true)?;
            }
        }
        Ok(())
    }

    /// Store a 64-bit value from physical GPR `src_phys` into `backing` without
    /// modifying `NZCV`.
    pub(super) fn emit_store_backing(
        &mut self,
        src_phys: u8,
        backing: A64OperandBacking,
        sp_delta: u32,
    ) -> Result<(), LowerError> {
        self.drop_kept_place(backing);
        match backing {
            A64OperandBacking::Phys(dst) => {
                if dst != src_phys {
                    self.emit_mov_reg(dst, src_phys, OpWidth::W64)?;
                }
            }
            A64OperandBacking::StateSlot(byte_off) => {
                debug_assert_eq!(byte_off % 8, 0);
                self.emit_ldst_unsigned(src_phys, A64_STATE_REG, 3, 0b00, byte_off / 8);
            }
            A64OperandBacking::VirtualSlot(slot_off) => {
                let total =
                    slot_off
                        .checked_add(sp_delta)
                        .ok_or_else(|| LowerError::InvalidOperand {
                            op: "AArch64 virtual stack store".into(),
                            operand: format!("slot={slot_off} sp_delta={sp_delta}"),
                        })?;
                self.emit_sp_offset_ldst(src_phys, total, false)?;
            }
        }
        Ok(())
    }

    fn emit_sp_offset_ldst(
        &mut self,
        rt: u8,
        byte_offset: u32,
        is_load: bool,
    ) -> Result<(), LowerError> {
        if byte_offset % 8 == 0 && (byte_offset / 8) < 4096 {
            self.emit_ldst_unsigned(
                rt,
                31,
                3,
                if is_load { 0b01 } else { 0b00 },
                byte_offset / 8,
            );
            return Ok(());
        }
        Err(LowerError::InvalidOperand {
            op: "AArch64 virtual frame offset".into(),
            operand: format!("offset {byte_offset} out of unsigned imm12 range"),
        })
    }

    /// Try to lower `op` by materializing any non-physical GPR/virtual operands
    /// into temporary push/pop-saved scratch registers, delegating to
    /// [`Self::lower_op_phys`], and storing modified destinations back.
    ///
    /// Returns `Ok(true)` if handled (or if no non-physical operands exist, returns
    /// `Ok(false)` so the caller runs `lower_op_phys` with zero overhead).
    pub(super) fn try_lower_op_hybrid(&mut self, op: &SmirOp) -> Result<bool, LowerError> {
        if !self.hybrid_state_regs {
            return Ok(false);
        }
        // Operations that natively handle `Aarch64GuestRegs` slots or memory helpers
        // directly (without rewriting operands to physical GPRs).
        if matches!(
            op.kind,
            OpKind::ArmInstructionBegin { .. }
                | OpKind::ArmInstructionCommit { .. }
                | OpKind::ArmPauth(..)
                | OpKind::ArmHostAccess(..)
                | OpKind::ArmRuntime(ArmRuntimeOp::Execute { .. } | ArmRuntimeOp::Sequence(_))
                | OpKind::Load { .. }
                | OpKind::Store { .. }
                | OpKind::LoadPair { .. }
                | OpKind::StorePair { .. }
                | OpKind::VLoad { .. }
                | OpKind::VStore { .. }
                | OpKind::AtomicLoad { .. }
                | OpKind::AtomicStore { .. }
                | OpKind::AtomicRmw { .. }
                | OpKind::Cas { .. }
                | OpKind::CasPair { .. }
                | OpKind::LoadExclusive { .. }
                | OpKind::StoreExclusive { .. }
                | OpKind::ClearExclusive
                | OpKind::Prefetch { .. }
        ) {
            return Ok(false);
        }

        let sources = op.kind.source_vregs();
        let dests = op.kind.dests();
        // The physical lowerer does not compute a low half that is a temporary value.
        let unread = self.unread_product(&op.kind);
        let mut non_phys: Vec<VReg> = Vec::new();
        for v in sources.iter().chain(dests.iter()) {
            if self.is_non_physical_gpr(*v) && !non_phys.contains(v) && Some(*v) != unread {
                non_phys.push(*v);
            }
        }
        if non_phys.is_empty() {
            return Ok(false);
        }

        // Verify every non-physical operand has a valid backing slot before
        // emitting any instructions.
        let mut backings = Vec::with_capacity(non_phys.len());
        for &v in &non_phys {
            let Some(backing) = self.resolve_hybrid_backing(v) else {
                return Ok(false);
            };
            backings.push(backing);
        }

        // Collect all physical registers already referenced by `op` so our
        // scratch allocator never aliases them.
        let mut avoid: Vec<u8> = Vec::new();
        for v in sources.iter().chain(dests.iter()) {
            match v {
                VReg::Arch(ArchReg::Arm(ArmReg::X(n @ 0..=30)))
                    if !self.is_state_backed_gpr(*v) =>
                {
                    avoid.push(*n);
                }
                VReg::Arch(ArchReg::X86(reg)) => {
                    if let Some(n) = reg.gpr_index()
                        && n < 16
                    {
                        avoid.push(n);
                    }
                }
                _ => {}
            }
        }

        // Only the operand kinds that can be replaced need registers.
        if !rewrite_a64_scalar_op_vregs(&mut op.kind.clone(), &|v| v) {
            let is_reserved = |&v: &VReg| Self::is_reserved_gpr(v) || matches!(v, VReg::Virtual(_));
            if !non_phys.iter().all(is_reserved) {
                // The region is lowered again with these registers in the host.
                return Err(LowerError::UnsupportedOp {
                    op: format!("registers in the file for {:?}", op.kind),
                });
            }
            return Ok(false);
        }

        // Take scratch registers for the operands that have no home, load
        // source operands (flag-neutral), run exact physical lowering, store
        // destination operands (flag-neutral), and release the scratches.
        let operands: Vec<PlacedOperand> = non_phys
            .iter()
            .zip(backings)
            .map(|(register, place)| PlacedOperand {
                place,
                is_source: sources.contains(register),
                is_result: dests.contains(register),
            })
            .collect();
        let results = dests.iter().filter(|&&dst| Some(dst) != unread).count();
        let can_replace = results == 1 && can_replace_a_source(&op.kind);
        let placement = self.place_operands(&operands, &avoid, can_replace)?;
        let mut rewritten = op.clone();
        rewrite_a64_scalar_op_vregs(&mut rewritten.kind, &|v| {
            if let Some(pos) = non_phys.iter().position(|&item| item == v) {
                VReg::Arch(ArchReg::Arm(ArmReg::X(placement.registers[pos])))
            } else {
                v
            }
        });
        self.with_host_names(|this| this.lower_op_phys(&rewritten))?;
        self.release_operands(&operands, &placement)?;
        Ok(true)
    }

    /// Emit one instruction for a fused sequence. `emit` gets `dst` and `sources`
    /// with a scratch register in place of every register without a host register
    /// of its own. This does not change NZCV.
    pub(super) fn with_operands_in_registers(
        &mut self,
        dst: VReg,
        sources: [VReg; 2],
        emit: impl FnOnce(&mut Self, VReg, [VReg; 2]) -> Result<(), LowerError>,
    ) -> Result<(), LowerError> {
        let operands = [dst, sources[0], sources[1]];
        let is_loaded = |operand| self.is_non_physical_gpr(operand);
        if !self.hybrid_state_regs || !operands.into_iter().any(is_loaded) {
            return emit(self, dst, sources);
        }

        let mut avoid = Vec::new();
        let mut moved: Vec<VReg> = Vec::new();
        let mut placed: Vec<PlacedOperand> = Vec::new();
        for operand in operands {
            if !self.is_non_physical_gpr(operand) {
                avoid.push(Self::gpr_arm_or_x86(operand)?);
            } else if !moved.contains(&operand) {
                let place = self.resolve_hybrid_backing(operand).ok_or_else(|| {
                    LowerError::InvalidRegister(format!("{operand:?} has no storage"))
                })?;
                moved.push(operand);
                placed.push(PlacedOperand {
                    place,
                    is_source: sources.contains(&operand),
                    is_result: operand == dst,
                });
            }
        }
        let placement = self.place_operands(&placed, &avoid, false)?;
        let replaced = |operand: VReg| {
            let position = moved.iter().position(|&other| other == operand);
            position.map_or(operand, |position| {
                VReg::Arch(ArchReg::Arm(ArmReg::X(placement.registers[position])))
            })
        };
        self.with_host_names(|this| emit(this, replaced(dst), sources.map(replaced)))?;
        self.release_operands(&placed, &placement)
    }

    /// Resolve a memory-helper register slot (for `Address` base/index, `Store`
    /// source, or `Load` destination) when `mem_helpers` is enabled. Supports
    /// `X0..X30`, `SP`, and `VReg::Virtual(id)` (via stack slot).
    pub(super) fn emit_load_mem_operand(
        &mut self,
        dst_phys: u8,
        vreg: VReg,
        sp_delta: u32,
    ) -> Result<(), LowerError> {
        match vreg {
            VReg::Imm(imm) => self.emit_mov_imm(dst_phys, imm, OpWidth::W64),
            VReg::Arch(ArchReg::Arm(ArmReg::X(n))) if n < 31 => {
                self.emit_ldst_unsigned(dst_phys, A64_STATE_REG, 3, 0b01, u32::from(n));
                Ok(())
            }
            VReg::Arch(ArchReg::Arm(ArmReg::Sp)) => {
                self.emit_ldst_unsigned(dst_phys, A64_STATE_REG, 3, 0b01, A64_GUEST_SP_OFFSET / 8);
                Ok(())
            }
            VReg::Arch(ArchReg::X86(reg)) if reg.gpr_index().is_some_and(|n| n < 16) => {
                let n = reg.gpr_index().unwrap();
                self.emit_ldst_unsigned(dst_phys, A64_STATE_REG, 3, 0b01, u32::from(n));
                Ok(())
            }
            VReg::Virtual(id) => {
                let Some(&slot) = self.virtual_slots.get(&id) else {
                    return Err(LowerError::InvalidRegister(format!(
                        "unallocated virtual operand {vreg:?}"
                    )));
                };
                self.emit_load_backing(dst_phys, A64OperandBacking::VirtualSlot(slot), sp_delta)
            }
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 mem-helper operand {other:?}"),
            }),
        }
    }

    /// Store a 64-bit result from `src_phys` into a `Load`/helper destination
    /// slot while guest GPRs are spilled in `Aarch64GuestRegs`.
    pub(super) fn emit_store_spilled_mem_dst(
        &mut self,
        src_phys: u8,
        dst: VReg,
        sp_delta: u32,
    ) -> Result<(), LowerError> {
        match dst {
            VReg::Imm(_) => Ok(()),
            VReg::Arch(ArchReg::Arm(ArmReg::X(n))) if n < 31 => {
                self.emit_ldst_unsigned(src_phys, A64_STATE_REG, 3, 0b00, u32::from(n));
                Ok(())
            }
            VReg::Arch(ArchReg::Arm(ArmReg::Sp)) => {
                self.emit_ldst_unsigned(src_phys, A64_STATE_REG, 3, 0b00, A64_GUEST_SP_OFFSET / 8);
                Ok(())
            }
            VReg::Arch(ArchReg::X86(reg)) if reg.gpr_index().is_some_and(|n| n < 16) => {
                let n = reg.gpr_index().unwrap();
                self.emit_ldst_unsigned(src_phys, A64_STATE_REG, 3, 0b00, u32::from(n));
                Ok(())
            }
            VReg::Virtual(id) => {
                let Some(&slot) = self.virtual_slots.get(&id) else {
                    return Err(LowerError::InvalidRegister(format!(
                        "unallocated virtual destination {dst:?}"
                    )));
                };
                self.emit_store_backing(src_phys, A64OperandBacking::VirtualSlot(slot), sp_delta)
            }
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 mem-helper destination {other:?}"),
            }),
        }
    }

    /// The dispatcher counts the completed prefix of the current block only
    /// for a fault exit. Resume on the memory instruction for a precise retry.
    ///
    /// It cannot do that if the region was entered from another one, so a linked
    /// region counts the prefix itself.
    pub(super) fn emit_mem_fault_exit(&mut self, guest_pc: u64) -> Result<(), LowerError> {
        let completed = self.instruction_position(guest_pc).completed;
        self.emit_linked_retirement(completed)?;
        self.emit_native_exit_with_reason(guest_pc, Aarch64GuestRegs::EXIT_REASON_FAULT)
    }

    /// Emit a native exit stub with an explicit `EXIT_REASON_*` and frame
    /// teardown before returning to the trampoline.
    pub(super) fn emit_native_exit_with_reason(
        &mut self,
        resume_pc: u64,
        reason: u64,
    ) -> Result<(), LowerError> {
        const SCRATCH: u8 = 9;
        if self.emit_linked_exit(resume_pc, reason)? {
            return Ok(());
        }
        self.emit_push_scratch(SCRATCH);
        self.emit_mov_imm(SCRATCH, resume_pc as i64, OpWidth::W64)?;
        self.emit_ldst_unsigned(
            SCRATCH,
            A64_STATE_REG,
            3,
            0b00,
            Aarch64GuestRegs::PC_OFFSET as u32 / 8,
        );
        self.emit_mov_imm(SCRATCH, Aarch64GuestRegs::EXIT_VALID as i64, OpWidth::W64)?;
        self.emit_ldst_unsigned(
            SCRATCH,
            A64_STATE_REG,
            3,
            0b00,
            Aarch64GuestRegs::EXIT_FLAGS_OFFSET as u32 / 8,
        );
        self.emit_mov_imm(SCRATCH, reason as i64, OpWidth::W64)?;
        self.emit_ldst_unsigned(
            SCRATCH,
            A64_STATE_REG,
            3,
            0b00,
            Aarch64GuestRegs::EXIT_REASON_OFFSET as u32 / 8,
        );
        self.emit_pop_scratch(SCRATCH);
        self.emit_virtual_frame_epilogue()?;
        self.emit(0xd65f_03c0); // ret
        Ok(())
    }

    /// Emit a dynamic native exit whose resume PC lives in `target` (any
    /// physical GPR, reserved guest register, or virtual slot).
    pub(super) fn emit_dynamic_native_exit(
        &mut self,
        target: VReg,
        reason: u64,
    ) -> Result<(), LowerError> {
        let scratch = 9u8;
        if self.emit_linked_dynamic_exit(target)? {
            return Ok(());
        }
        self.emit_push_scratch(scratch);
        match target {
            VReg::Imm(imm) => self.emit_mov_imm(scratch, imm, OpWidth::W64)?,
            other => {
                if let Some(backing) = self.resolve_hybrid_backing(other) {
                    self.emit_load_backing(scratch, backing, 16)?;
                } else {
                    let phys = Self::gpr_arm_or_x86(other)?;
                    if phys == scratch {
                        // Reload saved x9 from [sp, #0] before storing as PC.
                        self.emit_ldst_unsigned(scratch, 31, 3, 0b01, 0);
                    } else {
                        self.emit_mov_reg(scratch, phys, OpWidth::W64)?;
                    }
                }
            }
        }
        self.emit_ldst_unsigned(
            scratch,
            A64_STATE_REG,
            3,
            0b00,
            Aarch64GuestRegs::PC_OFFSET as u32 / 8,
        );
        self.emit_mov_imm(scratch, Aarch64GuestRegs::EXIT_VALID as i64, OpWidth::W64)?;
        self.emit_ldst_unsigned(
            scratch,
            A64_STATE_REG,
            3,
            0b00,
            Aarch64GuestRegs::EXIT_FLAGS_OFFSET as u32 / 8,
        );
        self.emit_mov_imm(scratch, reason as i64, OpWidth::W64)?;
        self.emit_ldst_unsigned(
            scratch,
            A64_STATE_REG,
            3,
            0b00,
            Aarch64GuestRegs::EXIT_REASON_OFFSET as u32 / 8,
        );
        self.emit_pop_scratch(scratch);
        self.emit_virtual_frame_epilogue()?;
        self.emit(0xd65f_03c0); // ret
        Ok(())
    }
}

/// Whether the code for `kind` permits a result in the register of any source. Guest
/// instructions for these operations name the same register twice in every way.
fn can_replace_a_source(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Add { .. }
            | OpKind::Sub { .. }
            | OpKind::Adc { .. }
            | OpKind::Sbb { .. }
            | OpKind::And { .. }
            | OpKind::AndNot { .. }
            | OpKind::Or { .. }
            | OpKind::Xor { .. }
            | OpKind::MulU { .. }
            | OpKind::MulS { .. }
            | OpKind::MulAdd { .. }
            | OpKind::MulSub { .. }
    )
}

fn map_src_operand(src: &mut SrcOperand, f: &impl Fn(VReg) -> VReg) {
    match src {
        SrcOperand::Reg(r)
        | SrcOperand::Shifted { reg: r, .. }
        | SrcOperand::Extended { reg: r, .. } => *r = f(*r),
        SrcOperand::Imm(_) | SrcOperand::Imm64(_) => {}
    }
}

fn map_address(addr: &mut Address, f: &impl Fn(VReg) -> VReg) {
    match addr {
        Address::X86Addr16(inner) | Address::X86Addr32(inner) => map_address(inner, f),
        Address::Direct(b) | Address::BaseOffset { base: b, .. } => *b = f(*b),
        Address::BaseIndexScale { base, index, .. } => {
            if let Some(b) = base {
                *b = f(*b);
            }
            *index = f(*index);
        }
        Address::SegmentRel { base, index, .. } => {
            if let Some(b) = base {
                *b = f(*b);
            }
            if let Some(i) = index {
                *i = f(*i);
            }
        }
        Address::GpRel { .. } | Address::Absolute(_) | Address::PcRel { .. } => {}
    }
}

/// Rewrite all scalar/GPR `VReg` operands in `kind` using `f`. Returns `false`
/// for op kinds whose operand structure is not handled here (fail-closed).
pub(super) fn rewrite_a64_scalar_op_vregs(kind: &mut OpKind, f: &impl Fn(VReg) -> VReg) -> bool {
    match kind {
        OpKind::ArmHost(operation) => operation.general = operation.general.map(f),
        OpKind::ArmRuntime(ArmRuntimeOp::Load { dst: register, .. })
        | OpKind::ArmRuntime(ArmRuntimeOp::Store { src: register, .. }) => {
            *register = f(*register);
        }
        OpKind::Mov { dst, src, .. } => {
            *dst = f(*dst);
            map_src_operand(src, f);
        }
        OpKind::Add {
            dst, src1, src2, ..
        }
        | OpKind::Sub {
            dst, src1, src2, ..
        }
        | OpKind::Adc {
            dst, src1, src2, ..
        }
        | OpKind::Sbb {
            dst, src1, src2, ..
        }
        | OpKind::And {
            dst, src1, src2, ..
        }
        | OpKind::AndNot {
            dst, src1, src2, ..
        }
        | OpKind::Or {
            dst, src1, src2, ..
        }
        | OpKind::Xor {
            dst, src1, src2, ..
        } => {
            *dst = f(*dst);
            *src1 = f(*src1);
            map_src_operand(src2, f);
        }
        OpKind::Neg { dst, src, .. }
        | OpKind::Inc { dst, src, .. }
        | OpKind::Dec { dst, src, .. }
        | OpKind::Not { dst, src, .. }
        | OpKind::Clz { dst, src, .. }
        | OpKind::Ctz { dst, src, .. }
        | OpKind::Popcnt { dst, src, .. }
        | OpKind::X86Count { dst, src, .. }
        | OpKind::Bsf { dst, src, .. }
        | OpKind::Bsr { dst, src, .. }
        | OpKind::Bswap { dst, src, .. }
        | OpKind::Rbit { dst, src, .. }
        | OpKind::Bfx { dst, src, .. }
        | OpKind::ZeroExtend { dst, src, .. }
        | OpKind::SignExtend { dst, src, .. }
        | OpKind::Truncate { dst, src, .. }
        | OpKind::Cwd { dst, src, .. }
        | OpKind::X86Bls { dst, src, .. }
        | OpKind::X86Tbm { dst, src, .. } => {
            *dst = f(*dst);
            *src = f(*src);
        }
        OpKind::Bfi {
            dst, dst_in, src, ..
        } => {
            *dst = f(*dst);
            *dst_in = f(*dst_in);
            *src = f(*src);
        }
        OpKind::MulU {
            dst_lo,
            dst_hi,
            src1,
            src2,
            ..
        }
        | OpKind::MulS {
            dst_lo,
            dst_hi,
            src1,
            src2,
            ..
        } => {
            *dst_lo = f(*dst_lo);
            if let Some(hi) = dst_hi {
                *hi = f(*hi);
            }
            *src1 = f(*src1);
            map_src_operand(src2, f);
        }
        OpKind::MulAdd {
            dst,
            acc,
            src1,
            src2,
            ..
        }
        | OpKind::MulSub {
            dst,
            acc,
            src1,
            src2,
            ..
        } => {
            *dst = f(*dst);
            *acc = f(*acc);
            *src1 = f(*src1);
            *src2 = f(*src2);
        }
        OpKind::DivU {
            quot,
            rem,
            src1,
            src2,
            ..
        }
        | OpKind::DivS {
            quot,
            rem,
            src1,
            src2,
            ..
        } => {
            *quot = f(*quot);
            if let Some(r) = rem {
                *r = f(*r);
            }
            *src1 = f(*src1);
            map_src_operand(src2, f);
        }
        OpKind::Cmp { src1, src2, .. }
        | OpKind::Cmn { src1, src2, .. }
        | OpKind::Test { src1, src2, .. } => {
            *src1 = f(*src1);
            map_src_operand(src2, f);
        }
        OpKind::Shl {
            dst, src, amount, ..
        }
        | OpKind::Shr {
            dst, src, amount, ..
        }
        | OpKind::Sar {
            dst, src, amount, ..
        }
        | OpKind::Rol {
            dst, src, amount, ..
        }
        | OpKind::Ror {
            dst, src, amount, ..
        }
        | OpKind::Rcl {
            dst, src, amount, ..
        }
        | OpKind::Rcr {
            dst, src, amount, ..
        }
        | OpKind::Shld {
            dst, src, amount, ..
        }
        | OpKind::Shrd {
            dst, src, amount, ..
        }
        | OpKind::ArmRegShift {
            dst, src, amount, ..
        } => {
            *dst = f(*dst);
            *src = f(*src);
            map_src_operand(amount, f);
        }
        OpKind::Select {
            dst,
            cond,
            src_true,
            src_false,
            ..
        } => {
            *dst = f(*dst);
            *cond = f(*cond);
            *src_true = f(*src_true);
            *src_false = f(*src_false);
        }
        OpKind::CMove { dst, src, .. } => {
            *dst = f(*dst);
            *src = f(*src);
        }
        OpKind::SetCC { dst, .. } | OpKind::TestCondition { dst, .. } => {
            *dst = f(*dst);
        }
        OpKind::ReadSysReg { dst, .. } => {
            *dst = f(*dst);
        }
        OpKind::WriteSysReg { src, .. } => {
            *src = f(*src);
        }
        OpKind::Lea { dst, addr } | OpKind::X86Lea { dst, addr, .. } => {
            *dst = f(*dst);
            map_address(addr, f);
        }
        OpKind::Crc32C { dst, crc, data, .. } => {
            *dst = f(*dst);
            *crc = f(*crc);
            *data = f(*data);
        }
        OpKind::Bextr {
            dst, src, control, ..
        } => {
            *dst = f(*dst);
            *src = f(*src);
            *control = f(*control);
        }
        OpKind::Bzhi {
            dst, src, index, ..
        } => {
            *dst = f(*dst);
            *src = f(*src);
            *index = f(*index);
        }
        OpKind::Pdep { dst, src, mask, .. } | OpKind::Pext { dst, src, mask, .. } => {
            *dst = f(*dst);
            *src = f(*src);
            *mask = f(*mask);
        }
        OpKind::Xchg { reg1, reg2, .. } => {
            *reg1 = f(*reg1);
            *reg2 = f(*reg2);
        }
        OpKind::IntToFp { src, .. } => {
            *src = f(*src);
        }
        OpKind::FpToInt { dst, .. } => {
            *dst = f(*dst);
        }
        OpKind::VInsertLane { scalar, .. } => {
            *scalar = f(*scalar);
        }
        OpKind::VExtractLane { dst, .. } => {
            *dst = f(*dst);
        }
        OpKind::VBroadcast { scalar, .. } => {
            *scalar = f(*scalar);
        }
        OpKind::Bt { src, index, .. } => {
            *src = f(*src);
            map_src_operand(index, f);
        }
        OpKind::Bts {
            dst, src, index, ..
        }
        | OpKind::Btr {
            dst, src, index, ..
        }
        | OpKind::Btc {
            dst, src, index, ..
        } => {
            *dst = f(*dst);
            *src = f(*src);
            map_src_operand(index, f);
        }
        _ => return false,
    }
    true
}
