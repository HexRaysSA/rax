//! Calls into the instruction and byte helpers of the extension state, and the
//! code and constants that follow the instructions of a region.
//!
//! The code buffer has at most one thunk for each helper. A call site passes one
//! or two arguments in X16 and X17 and gets the helper result in X17. The thunk
//! publishes the complete register state, so the call preserves every register
//! except X16, X17, X30 and what the helper changes in the published state.
//! The routines of [`x87`](super::x87) are thunks too, but have their own
//! register conventions and call no helper.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::x86_guest::{X86A64ExtState, X86A64HelperOp};
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{ArchReg, ArmReg, OpWidth, VReg, X86Reg};
use crate::lower::LowerError;

use super::super::{A64_STATE_REG, Aarch64Lowerer};
use super::x87::Routine;
use super::{EXT, KeptLoads, TMP, X86VectorExit};

/// The helper that a thunk calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Thunk {
    /// `X86A64OpHelper(state, X16)`.
    Instruction,
    /// `X86A64ReadBytes(state, X16, transfer, X17)`.
    Read,
    /// `X86A64WriteBytes(state, X16, transfer, X17)`.
    Write,
    X87(Routine),
}

/// A helper call for operands that the inline sequence rejects.
pub(super) struct DeferredHelper {
    /// Compare-and-branch sites that lead here.
    branches: Vec<usize>,
    /// End of the instruction.
    resume: usize,
    /// [`X86VectorExit::id`] of the instruction.
    id: u64,
    /// Address of the [`X86A64HelperOp`].
    descriptor: u64,
    /// Register with the value that FPSR had before the instruction.
    saved_fpsr: Option<u8>,
    /// What the code behind the instruction expects in V16 to V31.
    kept_loads: KeptLoads,
}

fn zmm_index(reg: &VReg) -> Option<u8> {
    match reg {
        VReg::Arch(ArchReg::X86(X86Reg::Xmm(n) | X86Reg::Ymm(n) | X86Reg::Zmm(n))) => Some(n & 31),
        _ => None,
    }
}

/// The bit mask of the vector registers among `regs`.
fn zmm_mask(regs: &[VReg]) -> u32 {
    let registers = regs.iter().filter_map(zmm_index);
    registers.fold(0, |mask, reg| mask | 1 << reg)
}

/// The bit mask of the vector registers that the operations change.
pub(in crate::lower::aarch64) fn vectors_written(ops: &[SmirOp]) -> u32 {
    let written = ops.iter().map(|op| zmm_mask(&op.kind.dests()));
    written.fold(0, |all, registers| all | registers)
}

impl Aarch64Lowerer {
    /// Put the address of the extension state into `target`.
    pub(super) fn load_ext_pointer(&mut self, target: u8) {
        const DISTANCE: u32 = X86A64ExtState::DISTANCE as u32;
        const { assert!(DISTANCE < 1 << 12) };
        let registers = u32::from(A64_STATE_REG) << 5 | u32::from(target);
        self.emit(0x9100_0000 | DISTANCE << 10 | registers); // add
    }

    /// Execute the instruction with the semantics of the SMIR interpreter.
    pub(super) fn lower_x86_by_helper(&mut self, ops: &[SmirOp]) -> Result<(), LowerError> {
        let descriptor = self.helper_descriptor(ops);
        self.emit_mov_imm(EXT, descriptor as i64, OpWidth::W64)?;
        self.emit_thunk_call(Thunk::Instruction);
        self.exit_if_zero(TMP, self.x86_simd.insn.id);
        Ok(())
    }

    /// Create the descriptor of an instruction and return its address.
    fn helper_descriptor(&mut self, ops: &[SmirOp]) -> u64 {
        let written = vectors_written(ops);
        let read = ops.iter().fold(0, |registers, op| {
            registers | zmm_mask(&op.kind.source_vregs())
        });
        let x87 = ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::X86X87Control { .. } | OpKind::X86X87Data { .. }
            )
        });
        let descriptor = Box::new(X86A64HelperOp {
            ops: ops.into(),
            // A legacy instruction keeps the upper part of its destination.
            vectors_read: read | written,
            vectors_written: written,
            x87,
            linear32: self.x86_simd.settings.mode32,
        });
        let address = std::ptr::from_ref(&*descriptor) as u64;
        self.x86_simd.helper_ops.push(descriptor);
        address
    }

    /// Run the instruction that is being lowered in the helper if `register` is
    /// not zero. No guest state may have changed yet.
    pub(super) fn use_helper_if_nonzero(&mut self, register: u8) {
        let site = self.code.position();
        self.emit(0xb500_0000 | u32::from(register)); // cbnz
        self.use_helper_from(site);
    }

    /// Run the instruction in the helper if the compare-and-branch at `site` is
    /// taken.
    pub(super) fn use_helper_from(&mut self, site: usize) {
        self.x86_simd.insn.helper_branches.push(site);
    }

    /// Take the deferred helper call `index` if `register` is zero.
    pub(super) fn call_deferred_helper_if_zero(&mut self, register: u8, index: usize) {
        let site = self.code.position();
        self.emit(0xb400_0000 | u32::from(register)); // cbz
        self.x86_simd.deferred_helpers[index].branches.push(site);
    }

    /// Like [`Self::use_helper_if_nonzero`] after floating-point operations of
    /// the instruction. `saved_fpsr` holds the value that FPSR had before them.
    pub(super) fn restart_in_helper_if_nonzero(&mut self, register: u8, saved_fpsr: u8) {
        let site = self.code.position();
        self.emit(0xb500_0000 | u32::from(register)); // cbnz
        self.x86_simd.insn.restart_branches.push((site, saved_fpsr));
    }

    /// Create the cold paths of the branches to the helper. The current position
    /// is the end of the instruction.
    pub(super) fn finish_helper_branches(&mut self, ops: &[SmirOp]) {
        let branches = std::mem::take(&mut self.x86_simd.insn.helper_branches);
        let accesses = std::mem::take(&mut self.x86_simd.insn.helper_accesses);
        let restarts = std::mem::take(&mut self.x86_simd.insn.restart_branches);
        if branches.is_empty() && accesses.is_empty() && restarts.is_empty() {
            return;
        }
        let (resume, id) = (self.code.position(), self.x86_simd.insn.id);
        let descriptor = self.helper_descriptor(ops);
        let kept_loads = self.x86_simd.insn.kept_loads();
        if !branches.is_empty() || !accesses.is_empty() {
            let index = self.x86_simd.deferred_helpers.len();
            for access in accesses {
                self.x86_simd.deferred_accesses[access].helper = Some(index);
            }
            self.x86_simd.deferred_helpers.push(DeferredHelper {
                branches,
                resume,
                id,
                descriptor,
                saved_fpsr: None,
                kept_loads: kept_loads.clone(),
            });
        }
        if let Some((_, saved_fpsr)) = restarts.first().copied() {
            self.x86_simd.deferred_helpers.push(DeferredHelper {
                branches: restarts.into_iter().map(|(site, _)| site).collect(),
                resume,
                id,
                descriptor,
                saved_fpsr: Some(saved_fpsr),
                kept_loads,
            });
        }
    }

    /// Call a thunk. X17 holds the result afterwards.
    pub(super) fn emit_thunk_call(&mut self, thunk: Thunk) {
        self.x86_simd
            .thunk_calls
            .push((self.code.position(), thunk));
        self.emit(0x9400_0000); // bl
    }

    /// Leave the instruction `id` if `register` is zero.
    pub(super) fn exit_if_zero(&mut self, register: u8, id: u64) {
        let site = self.code.position();
        self.emit(0xb400_0000 | u32::from(register));
        self.x86_simd.exits.push(X86VectorExit { site, id });
    }

    /// Leave the instruction `id` if `register` is not zero.
    pub(super) fn exit_if_nonzero(&mut self, register: u8, id: u64) {
        let site = self.code.position();
        self.emit(0xb500_0000 | u32::from(register));
        self.x86_simd.exits.push(X86VectorExit { site, id });
    }

    /// Skip the following code if bit `bit` of `register` is clear. Returns the
    /// site for [`Self::patch_imm14_to_current`].
    pub(super) fn skip_if_clear(&mut self, register: u8, bit: u8) -> usize {
        let site = self.code.position();
        let bit = u32::from(bit);
        let position = (bit >> 5) << 31 | (bit & 31) << 19;
        self.emit(0x3600_0000 | position | u32::from(register)); // tbz
        site
    }

    /// Complete the test-and-branch instruction at `site`.
    pub(super) fn patch_imm14_to_current(&mut self, site: usize) -> Result<(), LowerError> {
        let offset = Self::branch_scaled_imm(site, self.code.position(), 14)?;
        let bytes = &self.code.as_slice()[site..site + 4];
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        self.code.patch_i32(site, (word | (offset << 5)) as i32);
        Ok(())
    }

    /// Complete a PC-relative instruction whose 19-bit offset field is empty.
    pub(super) fn patch_imm19_to_current(&mut self, site: usize) -> Result<(), LowerError> {
        self.patch_imm19(site, self.code.position())
    }

    fn patch_imm19(&mut self, site: usize, target: usize) -> Result<(), LowerError> {
        let offset = Self::branch_scaled_imm(site, target, 19)?;
        let bytes = &self.code.as_slice()[site..site + 4];
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        self.code.patch_i32(site, (word | (offset << 5)) as i32);
        Ok(())
    }

    /// Fill `d` with a constant. The value comes from an immediate or from a
    /// literal behind the region.
    pub(super) fn v_literal(&mut self, d: u8, bytes: [u8; 16]) {
        if self.v_immediate(d, bytes) {
            return;
        }
        let site = self.code.position();
        self.x86_simd.literals.push((site, bytes));
        self.emit(0x9c00_0000 | u32::from(d)); // ldr q, literal
    }

    /// Emit the cold paths, thunks and constants of all vector instructions
    /// since the last call. The caller has to complete the exits that this adds.
    pub(in crate::lower::aarch64) fn emit_x86_vector_tail(&mut self) -> Result<(), LowerError> {
        self.emit_deferred_accesses()?;
        self.emit_deferred_helpers()?;

        self.emit_thunks()?;
        self.emit_literals()
    }

    /// Emit each thunk that has calls once. A thunk can call others.
    fn emit_thunks(&mut self) -> Result<(), LowerError> {
        let mut emitted: Vec<(Thunk, usize)> = Vec::new();
        while let Some((site, thunk)) = self.x86_simd.thunk_calls.pop() {
            let known = emitted.iter().find(|(other, _)| *other == thunk);
            let target = match known {
                Some((_, target)) => *target,
                None => {
                    let target = self.code.position();
                    emitted.push((thunk, target));
                    match thunk {
                        Thunk::X87(routine) => self.emit_x87_routine(routine)?,
                        _ => self.emit_thunk(thunk)?,
                    }
                    target
                }
            };
            let distance = Self::branch_scaled_imm(site, target, 26)?;
            self.code.patch_i32(site, (0x9400_0000 | distance) as i32);
        }
        Ok(())
    }

    fn emit_literals(&mut self) -> Result<(), LowerError> {
        let mut literals = std::mem::take(&mut self.x86_simd.literals);
        if literals.is_empty() {
            return Ok(());
        }
        while self.code.position() % 16 != 0 {
            self.emit(0xd503_201f); // nop
        }
        literals.sort_by_key(|(_, bytes)| *bytes);
        let mut current: Option<([u8; 16], usize)> = None;
        for (site, bytes) in literals {
            let position = match current {
                Some((value, position)) if value == bytes => position,
                _ => {
                    let position = self.code.position();
                    for word in bytes.chunks_exact(4) {
                        self.code
                            .emit_u32(u32::from_le_bytes([word[0], word[1], word[2], word[3]]));
                    }
                    current = Some((bytes, position));
                    position
                }
            };
            self.patch_imm19(site, position)?;
        }
        Ok(())
    }

    fn emit_deferred_helpers(&mut self) -> Result<(), LowerError> {
        for call in std::mem::take(&mut self.x86_simd.deferred_helpers) {
            for site in &call.branches {
                self.patch_imm19_to_current(*site)?;
            }
            if let Some(saved) = call.saved_fpsr {
                self.emit_sysreg(saved, ArmReg::Fpsr, false)?;
            }
            self.emit_mov_imm(EXT, call.descriptor as i64, OpWidth::W64)?;
            self.emit_thunk_call(Thunk::Instruction);
            self.exit_if_zero(TMP, call.id);
            self.load_kept_x86_values(&call.kept_loads);
            self.emit_branch_to_offset(call.resume)?;
        }
        Ok(())
    }

    fn state_word(&mut self, register: u8, offset: i32, load: bool) {
        self.emit_ldst_unsigned(
            register,
            A64_STATE_REG,
            3,
            u32::from(load),
            offset as u32 / 8,
        );
    }

    /// Move X0..X15, X19..X27, X29 and V0..V31 between host and guest state.
    fn transfer_registers(&mut self, load: bool) {
        for first in (0..32u8).step_by(2) {
            let offset = Aarch64GuestRegs::V_OFFSET + 16 * i32::from(first);
            self.v_ldst_pair(first, first + 1, A64_STATE_REG, offset, load);
        }
        for first in (0..16u8).step_by(2).chain([19, 21, 23, 25]) {
            let offset = 8 * i32::from(first);
            self.x_ldst_pair(first, first + 1, A64_STATE_REG, offset, load);
        }
        self.state_word(27, 8 * 27, load);
        self.state_word(29, 8 * 29, load);
    }

    fn emit_thunk(&mut self, thunk: Thunk) -> Result<(), LowerError> {
        self.transfer_registers(false);
        self.emit_sysreg(0, ArmReg::Nzcv, true)?;
        self.state_word(0, Aarch64GuestRegs::NZCV_OFFSET, false);
        self.emit_sysreg(0, ArmReg::Fpcr, true)?;
        self.state_word(0, Aarch64GuestRegs::FPCR_OFFSET, false);
        self.emit_sysreg(0, ArmReg::Fpsr, true)?;
        self.state_word(0, Aarch64GuestRegs::FPSR_OFFSET, false);
        self.state_word(0, Aarch64GuestRegs::HOST_FPCR_OFFSET, true);
        self.emit_sysreg(0, ArmReg::Fpcr, false)?;

        self.emit_mov_reg(1, EXT, OpWidth::W64)?;
        self.load_ext_pointer(EXT);
        let function = match thunk {
            Thunk::Instruction => X86A64ExtState::OP_HELPER_FN_OFFSET,
            Thunk::X87(routine) => {
                return Err(LowerError::Internal(format!(
                    "x87 routine {routine:?} calls no helper"
                )));
            }
            Thunk::Read | Thunk::Write => {
                let transfer = i64::from(X86A64ExtState::TRANSFER_OFFSET);
                self.emit_addsub_imm(2, EXT, transfer, false, false, OpWidth::W64)?;
                self.emit_mov_reg(3, TMP, OpWidth::W64)?;
                if thunk == Thunk::Read {
                    X86A64ExtState::READ_BYTES_FN_OFFSET
                } else {
                    X86A64ExtState::WRITE_BYTES_FN_OFFSET
                }
            }
        };
        self.emit_ldst_unsigned(EXT, EXT, 3, 0b01, function as u32 / 8);
        self.emit_mov_reg(0, A64_STATE_REG, OpWidth::W64)?;
        self.emit_push_scratch(30);
        self.emit_blr_reg(EXT);
        self.emit_pop_scratch(30);
        self.emit_mov_reg(TMP, 0, OpWidth::W64)?;

        self.state_word(0, Aarch64GuestRegs::FPCR_OFFSET, true);
        self.emit_sysreg(0, ArmReg::Fpcr, false)?;
        self.state_word(0, Aarch64GuestRegs::FPSR_OFFSET, true);
        self.emit_sysreg(0, ArmReg::Fpsr, false)?;
        self.state_word(0, Aarch64GuestRegs::NZCV_OFFSET, true);
        self.emit_sysreg(0, ArmReg::Nzcv, false)?;
        self.transfer_registers(true);
        self.emit(0xd65f_03c0); // ret
        Ok(())
    }
}
