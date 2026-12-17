//! Helper-backed (`mem_helpers == true`) lowering for generic pair/atomic
//! memory operations (`LoadPair`, `StorePair`, `AtomicLoad`, `AtomicStore`,
//! `Cas`, `CasPair`) and `CheckMemoryAlignment`.
//!
//! All values are staged through a caller-owned host stack frame so:
//! - Virtual registers, ordinary GPRs, and state-backed GPRs (`RSP`/`RBP`/
//!   `R16..R31`) are supported uniformly without clobbering `RFLAGS`.
//! - Any MMU fault (`#PF`/`#GP`) during a multi-element operation cleans up
//!   the temporary stack frame and exits at `guest_pc` before mutating any
//!   destination register.

use crate::smir::ir::types::{Address, MemWidth, MemoryOrder, OpWidth, SignExtend, VReg};
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::x86_64::{X86_64Lowerer, X86Cond, X86Emitter, x86_state_backed_arch_gpr};
use crate::smir::lower::{LowerError, X86_STATE_PTR_AT_RBP};

impl X86_64Lowerer {
    /// Store 64-bit value of `vreg` into `[rsp + stack_off]` without touching
    /// `RFLAGS` (supports virtual, ordinary GPR, and state-backed GPRs).
    fn emit_stage_vreg_to_stack(&mut self, vreg: VReg, stack_off: i32) -> Result<(), LowerError> {
        if x86_state_backed_arch_gpr(&vreg) {
            let idx = Self::x86_gpr_index(vreg).ok_or_else(|| LowerError::InvalidOperand {
                op: "mem_helpers stage".to_string(),
                operand: format!("non-GPR state register {vreg:?}"),
            })?;
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(PhysReg::Rax); // shifts caller rsp by +8
            if idx == 5 {
                e.emit_mov_rm(PhysReg::Rax, PhysReg::Rbp, 0, OpWidth::W64);
            } else {
                e.emit_mov_rm(
                    PhysReg::Rax,
                    PhysReg::Rbp,
                    X86_STATE_PTR_AT_RBP,
                    OpWidth::W64,
                );
                e.emit_mov_rm(PhysReg::Rax, PhysReg::Rax, i32::from(idx) * 8, OpWidth::W64);
            }
            e.emit_mov_mr(PhysReg::Rsp, stack_off + 8, PhysReg::Rax, OpWidth::W64);
            e.emit_pop(PhysReg::Rax);
            return Ok(());
        }
        let reg = self.get_reg(vreg)?;
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_mr(PhysReg::Rsp, stack_off, reg, OpWidth::W64);
        Ok(())
    }

    /// Commit 64-bit value from `[rsp + stack_off]` into `dst` without touching
    /// `RFLAGS` (supports virtual, ordinary GPR, and state-backed GPRs).
    fn emit_commit_stack_to_vreg(&mut self, dst: VReg, stack_off: i32) -> Result<(), LowerError> {
        if x86_state_backed_arch_gpr(&dst) {
            let idx = Self::x86_gpr_index(dst).ok_or_else(|| LowerError::InvalidOperand {
                op: "mem_helpers commit".to_string(),
                operand: format!("non-GPR state register {dst:?}"),
            })?;
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(PhysReg::Rax); // +8
            e.emit_push(PhysReg::Rcx); // +16
            e.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, stack_off + 16, OpWidth::W64);
            e.emit_mov_rm(
                PhysReg::Rcx,
                PhysReg::Rbp,
                X86_STATE_PTR_AT_RBP,
                OpWidth::W64,
            );
            e.emit_mov_mr(PhysReg::Rcx, i32::from(idx) * 8, PhysReg::Rax, OpWidth::W64);
            if idx == 5 {
                e.emit_mov_mr(PhysReg::Rbp, 0, PhysReg::Rax, OpWidth::W64);
            }
            e.emit_pop(PhysReg::Rcx);
            e.emit_pop(PhysReg::Rax);
            return Ok(());
        }
        let reg = self.get_dst_reg(dst)?;
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rm(reg, PhysReg::Rsp, stack_off, OpWidth::W64);
        Ok(())
    }

    fn validate_scalar_mem_width(op_name: &str, width: MemWidth) -> Result<i32, LowerError> {
        match width {
            MemWidth::B1 => Ok(1),
            MemWidth::B2 => Ok(2),
            MemWidth::B4 => Ok(4),
            MemWidth::B8 => Ok(8),
            _ => Err(LowerError::UnsupportedOp {
                op: format!("{op_name} mem_helpers width {width:?}"),
            }),
        }
    }

    /// Helper-backed `OpKind::LoadPair`: loads both adjacent elements into a
    /// 16-byte stack staging frame before committing either destination so a
    /// fault on the second element leaves both destinations untouched.
    pub(crate) fn lower_load_pair_mem_helpers(
        &mut self,
        guest_pc: u64,
        dst1: VReg,
        dst2: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let stride = Self::validate_scalar_mem_width("LoadPair", width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
        }
        // Inside `emit_jit_mem_op_linear_offset`, RSP shifts by -16 (`push rax; pushfq`),
        // so caller [rsp+0] is at +16 and caller [rsp+8] is at +24.
        self.emit_jit_mem_op_linear_offset(
            guest_pc,
            true,
            None,
            Some(16),
            None,
            None,
            None,
            addr,
            width,
            SignExtend::Zero,
            16,
            0,
        )?;
        self.emit_jit_mem_op_linear_offset(
            guest_pc,
            true,
            None,
            Some(24),
            None,
            None,
            None,
            addr,
            width,
            SignExtend::Zero,
            16,
            stride,
        )?;
        self.emit_commit_stack_to_vreg(dst1, 0)?;
        self.emit_commit_stack_to_vreg(dst2, 8)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        Ok(())
    }

    /// Helper-backed `OpKind::StorePair`.
    pub(crate) fn lower_store_pair_mem_helpers(
        &mut self,
        guest_pc: u64,
        src1: VReg,
        src2: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let stride = Self::validate_scalar_mem_width("StorePair", width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
        }
        self.emit_stage_vreg_to_stack(src1, 0)?;
        self.emit_stage_vreg_to_stack(src2, 8)?;
        self.emit_jit_mem_op_linear_offset(
            guest_pc,
            false,
            None,
            None,
            None,
            None,
            Some(16),
            addr,
            width,
            SignExtend::Zero,
            16,
            0,
        )?;
        self.emit_jit_mem_op_linear_offset(
            guest_pc,
            false,
            None,
            None,
            None,
            None,
            Some(24),
            addr,
            width,
            SignExtend::Zero,
            16,
            stride,
        )?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        Ok(())
    }

    /// Helper-backed `OpKind::AtomicLoad`.
    pub(crate) fn lower_atomic_load_mem_helpers(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let _ = Self::validate_scalar_mem_width("AtomicLoad", width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
        }
        self.emit_jit_mem_op(
            guest_pc,
            true,
            None,
            Some(16),
            None,
            None,
            None,
            addr,
            width,
            SignExtend::Zero,
            16,
        )?;
        if matches!(
            order,
            MemoryOrder::Acquire | MemoryOrder::AcqRel | MemoryOrder::SeqCst
        ) {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lfence();
        }
        self.emit_commit_stack_to_vreg(dst, 0)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        Ok(())
    }

    /// Helper-backed `OpKind::AtomicStore`.
    pub(crate) fn lower_atomic_store_mem_helpers(
        &mut self,
        guest_pc: u64,
        src: VReg,
        addr: &Address,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let _ = Self::validate_scalar_mem_width("AtomicStore", width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
        }
        self.emit_stage_vreg_to_stack(src, 0)?;
        if matches!(order, MemoryOrder::Release | MemoryOrder::AcqRel) {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sfence();
        }
        self.emit_jit_mem_op(
            guest_pc,
            false,
            None,
            None,
            None,
            None,
            Some(16),
            addr,
            width,
            SignExtend::Zero,
            16,
        )?;
        if order == MemoryOrder::SeqCst {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mfence();
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        Ok(())
    }

    /// Helper-backed `OpKind::Cas`: loads old value, compares against `expected`
    /// masked to `width`, conditionally stores `new_val`, then commits `dst` and
    /// `success` (0 or 1) without touching `RFLAGS`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_cas_mem_helpers(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        success: VReg,
        addr: &Address,
        expected: VReg,
        new_val: VReg,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let _ = Self::validate_scalar_mem_width("Cas", width)?;
        let op_width = match width {
            MemWidth::B1 => OpWidth::W8,
            MemWidth::B2 => OpWidth::W16,
            MemWidth::B4 => OpWidth::W32,
            MemWidth::B8 => OpWidth::W64,
            _ => unreachable!(),
        };
        // Frame (32 bytes, 16-byte aligned):
        //   [rsp+0]  loaded old value
        //   [rsp+8]  expected
        //   [rsp+16] new_val
        //   [rsp+24] success flag (0 or 1)
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -32);
        }
        self.emit_stage_vreg_to_stack(expected, 8)?;
        self.emit_stage_vreg_to_stack(new_val, 16)?;

        // Prefer single indivisible atomic CAS helper (`GuestRegs::cas_fn`)
        // whenever installed on the vCPU; fall back to split load+store only
        // when `cas_fn == 0` (e.g. standalone unit tests without a CAS helper).
        // Preserves all GPRs (including R11!) and guest RFLAGS across the call.
        let atomic_done_jmp;
        {
            self.code.emit_u8(0x50); // push rax (+8)
            self.code.emit_u8(0x9C); // pushfq (+16 -> 16-byte aligned!)
            self.emit_load_state_ptr_rax();
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(
                    PhysReg::Rax,
                    PhysReg::Rax,
                    crate::smir::lower::X86_GUEST_CAS_FN_OFFSET,
                    OpWidth::W64,
                );
                e.emit_test_rr(PhysReg::Rax, PhysReg::Rax, OpWidth::W64);
            }
            let no_cas_fn = self.emit_jcc_placeholder(X86Cond::E);

            // Reload state pointer into RAX and spill all live guest GPRs into
            // GuestRegs BEFORE clobbering any register.
            self.emit_load_state_ptr_rax();
            for enc in [1u8, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
                self.emit_struct_mov(PhysReg::Rax, enc, i32::from(enc) * 8, true);
            }
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(PhysReg::Rcx, PhysReg::Rsp, 8, OpWidth::W64); // saved RAX
            }
            self.emit_struct_mov(PhysReg::Rax, 1, 0, true);
            self.emit_helper_call_state(PhysReg::Rax, true, self.preserve_vector_mem_helpers);
            self.emit_jit_mem_effective_address(addr, false)?; // RSI = effective address
            self.emit_struct_mov(
                PhysReg::Rax,
                7,
                crate::smir::lower::X86_GUEST_CTX_OFFSET,
                false,
            ); // RDI = ctx
            self.emit_struct_mov(
                PhysReg::Rax,
                11,
                crate::smir::lower::X86_GUEST_CAS_FN_OFFSET,
                false,
            );
            {
                let mut e = X86Emitter::new(&mut self.code);
                // Frame sits at [rsp+16]: expected=[rsp+24], new_val=[rsp+32].
                e.emit_mov_rm(PhysReg::Rdx, PhysReg::Rsp, 16 + 8, OpWidth::W64); // RDX = expected
                e.emit_mov_rm(PhysReg::Rcx, PhysReg::Rsp, 16 + 16, OpWidth::W64); // RCX = new_val
                e.emit_mov_ri_imm64(PhysReg::R8, width.bytes() as i64); // R8 = size
            }
            self.emit_host_c_helper_reg(PhysReg::R11, true);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(
                    PhysReg::Rcx,
                    PhysReg::Rbp,
                    X86_STATE_PTR_AT_RBP,
                    OpWidth::W64,
                );
                e.emit_test_rr(PhysReg::Rdx, PhysReg::Rdx, OpWidth::W64);
            }
            let cas_fault = self.emit_jcc_placeholder(X86Cond::E);
            {
                let mut e = X86Emitter::new(&mut self.code);
                // Store old_value -> [rsp+16+0], (status - 1) -> [rsp+16+24].
                e.emit_mov_mr(PhysReg::Rsp, 16, PhysReg::Rax, OpWidth::W64);
                e.emit_sub_ri(PhysReg::Rdx, 1, OpWidth::W64);
                e.emit_mov_mr(PhysReg::Rsp, 16 + 24, PhysReg::Rdx, OpWidth::W64);
            }
            self.emit_helper_call_state(PhysReg::Rcx, false, self.preserve_vector_mem_helpers);
            self.emit_reload_all(PhysReg::Rcx);
            self.code.emit_u8(0x9D); // popfq
            self.code.emit_u8(0x58); // pop rax
            let done_off = {
                let off = self.code.position();
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_jmp_rel32(0);
                off + 1
            };
            atomic_done_jmp = Some(done_off);

            // Fault path: restore all state and exit cleanly at `guest_pc`.
            self.patch_rel32_to_current(cas_fault)?;
            self.emit_helper_call_state(PhysReg::Rcx, false, self.preserve_vector_mem_helpers);
            self.emit_reload_all(PhysReg::Rcx);
            self.code.emit_u8(0x9D); // popfq
            self.code.emit_u8(0x58); // pop rax
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 32);
            }
            self.emit_native_exit(guest_pc);

            // Fallback path when `cas_fn == 0`: restore flags+rax and use split helper.
            self.patch_rel32_to_current(no_cas_fn)?;
            self.code.emit_u8(0x9D); // popfq
            self.code.emit_u8(0x58); // pop rax
        }

        self.emit_jit_mem_op(
            guest_pc,
            true,
            None,
            Some(16),
            None,
            None,
            None,
            addr,
            width,
            SignExtend::Zero,
            32,
        )?;

        // Compare loaded [rsp+0] vs expected [rsp+8] at `op_width` while preserving RFLAGS.
        // We save RFLAGS on the stack only around the comparison, then drop it before the
        // conditional store helper so RSP stays 16-byte aligned!
        self.code.emit_u8(0x9C); // pushfq (+8)
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(PhysReg::Rax); // +16
            e.emit_push(PhysReg::Rcx); // +24
            e.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 24, OpWidth::W64); // loaded
            e.emit_mov_rm(PhysReg::Rcx, PhysReg::Rsp, 24 + 8, OpWidth::W64); // expected
            e.emit_cmp_rr(PhysReg::Rax, PhysReg::Rcx, op_width);
            e.emit_setcc(X86Cond::E, PhysReg::Rax);
            e.emit_movzx(PhysReg::Rax, PhysReg::Rax, OpWidth::W8, OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rsp, 24 + 24, PhysReg::Rax, OpWidth::W64);
            e.emit_pop(PhysReg::Rcx);
            e.emit_pop(PhysReg::Rax);
        }
        self.code.emit_u8(0x9D); // popfq (back to 32-byte frame)

        // Branch on [rsp+24] == 0 using flag-preserving test!
        self.code.emit_u8(0x9C); // pushfq (+8)
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(PhysReg::Rax); // +16
            e.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 24 + 16, OpWidth::W64);
            e.emit_test_rr(PhysReg::Rax, PhysReg::Rax, OpWidth::W64);
            e.emit_pop(PhysReg::Rax); // preserves ZF!
        }
        let skip_store = self.emit_jcc_placeholder(X86Cond::E);
        self.code.emit_u8(0x9D); // popfq (matched path: 32-byte frame!)
        self.emit_jit_mem_op(
            guest_pc,
            false,
            None,
            None,
            None,
            None,
            Some(16 + 16), // caller [rsp+16] = new_val
            addr,
            width,
            SignExtend::Zero,
            32,
        )?;
        if order == MemoryOrder::SeqCst {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mfence();
        }
        let done = {
            let off = self.code.position();
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_jmp_rel32(0);
            off + 1
        };
        self.patch_rel32_to_current(skip_store)?;
        self.code.emit_u8(0x9D); // popfq (mismatched path: 32-byte frame!)
        self.patch_rel32_to_current(done)?;
        if let Some(atomic_done) = atomic_done_jmp {
            self.patch_rel32_to_current(atomic_done)?;
        }

        self.emit_commit_stack_to_vreg(dst, 0)?;
        self.emit_commit_stack_to_vreg(success, 24)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 32);
        }
        Ok(())
    }

    /// Helper-backed `OpKind::CasPair` (128-bit compare-and-swap via two 64-bit
    /// MMU helper operations with full fault precision and RFLAGS preservation).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_cas_pair_mem_helpers(
        &mut self,
        guest_pc: u64,
        dst_lo: VReg,
        dst_hi: VReg,
        success: VReg,
        addr: &Address,
        expected_lo: VReg,
        expected_hi: VReg,
        new_lo: VReg,
        new_hi: VReg,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        // Frame (64 bytes, 16-byte aligned):
        //   [rsp+0]  loaded_lo
        //   [rsp+8]  loaded_hi
        //   [rsp+16] expected_lo
        //   [rsp+24] expected_hi
        //   [rsp+32] new_lo
        //   [rsp+40] new_hi
        //   [rsp+48] success (0 or 1)
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -64);
        }
        self.emit_stage_vreg_to_stack(expected_lo, 16)?;
        self.emit_stage_vreg_to_stack(expected_hi, 24)?;
        self.emit_stage_vreg_to_stack(new_lo, 32)?;
        self.emit_stage_vreg_to_stack(new_hi, 40)?;
        self.emit_jit_mem_op_linear_offset(
            guest_pc,
            true,
            None,
            Some(16),
            None,
            None,
            None,
            addr,
            MemWidth::B8,
            SignExtend::Zero,
            64,
            0,
        )?;
        self.emit_jit_mem_op_linear_offset(
            guest_pc,
            true,
            None,
            Some(24),
            None,
            None,
            None,
            addr,
            MemWidth::B8,
            SignExtend::Zero,
            64,
            8,
        )?;

        self.code.emit_u8(0x9C); // pushfq (+8)
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(PhysReg::Rax); // +16
            e.emit_push(PhysReg::Rcx); // +24
            e.emit_push(PhysReg::Rdx); // +32
            e.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 32, OpWidth::W64); // loaded_lo
            e.emit_mov_rm(PhysReg::Rdx, PhysReg::Rsp, 32 + 16, OpWidth::W64); // expected_lo
            e.emit_xor_rr(PhysReg::Rax, PhysReg::Rdx, OpWidth::W64);
            e.emit_mov_rm(PhysReg::Rcx, PhysReg::Rsp, 32 + 8, OpWidth::W64); // loaded_hi
            e.emit_mov_rm(PhysReg::Rdx, PhysReg::Rsp, 32 + 24, OpWidth::W64); // expected_hi
            e.emit_xor_rr(PhysReg::Rcx, PhysReg::Rdx, OpWidth::W64);
            e.emit_or_rr(PhysReg::Rax, PhysReg::Rcx, OpWidth::W64);
            e.emit_setcc(X86Cond::E, PhysReg::Rax);
            e.emit_movzx(PhysReg::Rax, PhysReg::Rax, OpWidth::W8, OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rsp, 32 + 48, PhysReg::Rax, OpWidth::W64);
            e.emit_pop(PhysReg::Rdx);
            e.emit_pop(PhysReg::Rcx);
            e.emit_pop(PhysReg::Rax);
        }
        self.code.emit_u8(0x9D); // popfq

        self.code.emit_u8(0x9C); // pushfq (+8)
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(PhysReg::Rax); // +16
            e.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 48 + 16, OpWidth::W64);
            e.emit_test_rr(PhysReg::Rax, PhysReg::Rax, OpWidth::W64);
            e.emit_pop(PhysReg::Rax); // preserves ZF!
        }
        let skip_store = self.emit_jcc_placeholder(X86Cond::E);
        self.code.emit_u8(0x9D); // popfq
        self.emit_jit_mem_op_linear_offset(
            guest_pc,
            false,
            None,
            None,
            None,
            None,
            Some(16 + 32), // new_lo
            addr,
            MemWidth::B8,
            SignExtend::Zero,
            64,
            0,
        )?;
        self.emit_jit_mem_op_linear_offset(
            guest_pc,
            false,
            None,
            None,
            None,
            None,
            Some(16 + 40), // new_hi
            addr,
            MemWidth::B8,
            SignExtend::Zero,
            64,
            8,
        )?;
        if order == MemoryOrder::SeqCst {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mfence();
        }
        let done = {
            let off = self.code.position();
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_jmp_rel32(0);
            off + 1
        };
        self.patch_rel32_to_current(skip_store)?;
        self.code.emit_u8(0x9D); // popfq
        self.patch_rel32_to_current(done)?;

        self.emit_commit_stack_to_vreg(dst_lo, 0)?;
        self.emit_commit_stack_to_vreg(dst_hi, 8)?;
        self.emit_commit_stack_to_vreg(success, 48)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 64);
        }
        Ok(())
    }

    /// Lower `OpKind::CheckMemoryAlignment`: evaluates `cond` (if present) and
    /// checks `(effective_addr & (width.bytes() - 1)) == 0`. On misalignment,
    /// performs a clean native exit at `guest_pc` without clobbering `RFLAGS`
    /// or any live register.
    pub(crate) fn lower_check_memory_alignment(
        &mut self,
        guest_pc: u64,
        addr: &Address,
        width: MemWidth,
        cond: Option<VReg>,
    ) -> Result<(), LowerError> {
        let alignment = width.bytes();
        if alignment <= 1 || !alignment.is_power_of_two() {
            return Ok(());
        }
        let mask = i64::from(alignment - 1);

        // Save RFLAGS + scratch RAX/RSI across the alignment check.
        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(PhysReg::Rax);
            e.emit_push(PhysReg::Rsi);
        }
        let skip_pred = if let Some(pred) = cond {
            if x86_state_backed_arch_gpr(&pred) {
                let idx = Self::x86_gpr_index(pred).ok_or_else(|| LowerError::InvalidOperand {
                    op: "CheckMemoryAlignment".to_string(),
                    operand: format!("invalid predicate register {pred:?}"),
                })?;
                let mut e = X86Emitter::new(&mut self.code);
                if idx == 5 {
                    e.emit_mov_rm(PhysReg::Rax, PhysReg::Rbp, 0, OpWidth::W64);
                } else {
                    e.emit_mov_rm(
                        PhysReg::Rax,
                        PhysReg::Rbp,
                        X86_STATE_PTR_AT_RBP,
                        OpWidth::W64,
                    );
                    e.emit_mov_rm(PhysReg::Rax, PhysReg::Rax, i32::from(idx) * 8, OpWidth::W64);
                }
                e.emit_test_ri(PhysReg::Rax, 1, OpWidth::W64);
            } else {
                let preg = self.get_reg(pred)?;
                let mut e = X86Emitter::new(&mut self.code);
                match preg {
                    PhysReg::Rax => e.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 8, OpWidth::W64),
                    PhysReg::Rsi => e.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 0, OpWidth::W64),
                    other => e.emit_mov_rr(PhysReg::Rax, other, OpWidth::W64),
                }
                e.emit_test_ri(PhysReg::Rax, 1, OpWidth::W64);
            }
            Some(self.emit_jcc_placeholder(X86Cond::E))
        } else {
            None
        };

        // Compute effective address into RSI.
        if self.mem_helpers {
            // Restore original RAX/RSI? Wait: `emit_jit_mem_effective_address` reads
            // architectural GPRs from `GuestRegs` via `RAX` (state pointer)!
            // Ensure legacy GPRs are spilled to GuestRegs? Easier: compute directly
            // when all registers are in `GuestRegs` or evaluate via `lower_lea_to_rsi`!
            self.emit_eval_addr_to_rsi(addr, &[PhysReg::Rax, PhysReg::Rsi])?;
        } else {
            self.emit_eval_addr_to_rsi(addr, &[PhysReg::Rax, PhysReg::Rsi])?;
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_ri(PhysReg::Rsi, mask, OpWidth::W64);
        }
        let aligned = self.emit_jcc_placeholder(X86Cond::E);

        // Misaligned: restore RSI, RAX, RFLAGS and exit at `guest_pc`!
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_pop(PhysReg::Rsi);
            e.emit_pop(PhysReg::Rax);
        }
        self.code.emit_u8(0x9D); // popfq
        self.emit_native_exit(guest_pc);

        if let Some(skip) = skip_pred {
            self.patch_rel32_to_current(skip)?;
        }
        self.patch_rel32_to_current(aligned)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_pop(PhysReg::Rsi);
            e.emit_pop(PhysReg::Rax);
        }
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    /// Evaluate `addr` into `PhysReg::Rsi` (using `PhysReg::Rax` as scratch),
    /// where `saved` lists the pushed registers on top of `RSP` (in push order,
    /// so `saved[last]` is at `[rsp+0]`).
    fn emit_eval_addr_to_rsi(
        &mut self,
        addr: &Address,
        saved: &[PhysReg],
    ) -> Result<(), LowerError> {
        let load_vreg = |this: &mut Self, dst: PhysReg, v: VReg| -> Result<(), LowerError> {
            if x86_state_backed_arch_gpr(&v) {
                let idx = Self::x86_gpr_index(v).ok_or_else(|| LowerError::InvalidOperand {
                    op: "CheckMemoryAlignment".to_string(),
                    operand: format!("non-GPR address register {v:?}"),
                })?;
                let mut e = X86Emitter::new(&mut this.code);
                if idx == 5 {
                    e.emit_mov_rm(dst, PhysReg::Rbp, 0, OpWidth::W64);
                } else {
                    e.emit_mov_rm(dst, PhysReg::Rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
                    e.emit_mov_rm(dst, dst, i32::from(idx) * 8, OpWidth::W64);
                }
                return Ok(());
            }
            let r = this.get_reg(v)?;
            let mut e = X86Emitter::new(&mut this.code);
            if let Some(pos) = saved.iter().position(|&s| s == r) {
                let off = ((saved.len() - 1 - pos) * 8) as i32;
                e.emit_mov_rm(dst, PhysReg::Rsp, off, OpWidth::W64);
            } else {
                e.emit_mov_rr(dst, r, OpWidth::W64);
            }
            Ok(())
        };

        match addr {
            Address::Absolute(a) => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_ri_imm64(PhysReg::Rsi, *a as i64);
            }
            Address::Direct(base) => {
                load_vreg(self, PhysReg::Rsi, *base)?;
            }
            Address::BaseOffset { base, offset, .. } => {
                load_vreg(self, PhysReg::Rsi, *base)?;
                if *offset != 0 {
                    let mut e = X86Emitter::new(&mut self.code);
                    if let Ok(d32) = i32::try_from(*offset) {
                        e.emit_lea(PhysReg::Rsi, PhysReg::Rsi, d32);
                    } else {
                        e.emit_mov_ri_imm64(PhysReg::Rax, *offset);
                        e.emit_add_rr(PhysReg::Rsi, PhysReg::Rax, OpWidth::W64);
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
                load_vreg(self, PhysReg::Rax, *index)?;
                if let Some(b) = base {
                    load_vreg(self, PhysReg::Rsi, *b)?;
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_lea_sib_disp_width(
                        PhysReg::Rsi,
                        Some(PhysReg::Rsi),
                        PhysReg::Rax,
                        *scale,
                        *disp,
                        crate::smir::ir::types::DispSize::Auto,
                        OpWidth::W64,
                    );
                } else {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_lea_sib_disp_width(
                        PhysReg::Rsi,
                        None,
                        PhysReg::Rax,
                        *scale,
                        *disp,
                        crate::smir::ir::types::DispSize::Auto,
                        OpWidth::W64,
                    );
                }
            }
            Address::X86Addr16(inner) => {
                self.emit_eval_addr_to_rsi(inner, saved)?;
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_movzx(PhysReg::Rsi, PhysReg::Rsi, OpWidth::W16, OpWidth::W32);
            }
            Address::X86Addr32(inner) => {
                self.emit_eval_addr_to_rsi(inner, saved)?;
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rr(PhysReg::Rsi, PhysReg::Rsi, OpWidth::W32);
            }
            Address::PcRel { offset, base, .. } => {
                let Some(base_pc) = base else {
                    return Err(LowerError::UnsupportedOp {
                        op: "CheckMemoryAlignment PcRel without base".to_string(),
                    });
                };
                let target = base_pc.wrapping_add_signed(*offset);
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_ri_imm64(PhysReg::Rsi, target as i64);
            }
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("CheckMemoryAlignment with address {other:?}"),
                });
            }
        }
        Ok(())
    }
}
