//! Shared calls of the memory helpers behind the inline TLB probe.
//!
//! A probe that misses leaves its frame on the stack and the linear address in
//! RSI. The helper reads no guest register, so the call saves only those that
//! the platform ABI does not preserve. The hot code of the access continues
//! with the value or with the release of the frame.

use super::super::{X86_64Lowerer, X86Emitter};
use super::fast_tlb::{DeferredMemSlowPath, host_supports_lahf_lm};
use super::fast_tlb_vector::VectorMemAccess;
use super::shared::SharedCode;
use crate::regalloc::PhysReg;
use crate::{
    LowerError, X86_GUEST_ATOMIC_RMW_FN_OFFSET, X86_GUEST_CAS_FN_OFFSET, X86_GUEST_CTX_OFFSET,
    X86_GUEST_LOAD_FN_OFFSET, X86_GUEST_STORE_FN_OFFSET, X86_GUEST_VEC_LOAD_FN_OFFSET,
    X86_GUEST_VEC_STORE_FN_OFFSET, X86_STATE_PTR_AT_RBP,
};
use rax_smir::abi::x86_64::{
    X86_JIT_VECTOR_LOAD_CLEAR, X86_JIT_VECTOR_LOAD_PLAIN_RAM, X86AtomicRmwOp,
};
use rax_smir::ir::types::{MemWidth, OpWidth, SignExtend};

/// One memory helper with the arguments that do not depend on the access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum AccessHelper {
    /// Leave the value in RAX, extended to 64 bits.
    Load { size: u8, signed: bool },
    /// Store the value in RAX.
    Store { size: u8 },
    /// Transfer a vector slot. EAX holds the index in bits 7:0, the size in
    /// bits 15:8 and the flags of a load above them.
    Vector { is_load: bool, vectors: bool },
    /// Combine the element with the value in RAX. Leave the previous element in
    /// RAX.
    ReadModifyWrite { operation: X86AtomicRmwOp, size: u8 },
    /// Replace the element with the value in RDI if it is the one in RAX. Leave
    /// the previous element in RAX.
    CompareExchange { size: u8 },
}

/// Guest registers that a call does not preserve, apart from the three in the
/// frame of the probe.
const CALLER_SAVED: [PhysReg; 6] = [
    PhysReg::Rcx,
    PhysReg::Rdx,
    PhysReg::R8,
    PhysReg::R9,
    PhysReg::R10,
    PhysReg::R11,
];

impl X86_64Lowerer {
    /// Body of [`SharedCode::Access`]. ZF is set behind it if the helper has
    /// refused the access. `has_vectors` says whether the host can have guest
    /// vector registers at a scalar access.
    pub(super) fn emit_access_helper_call(&mut self, helper: AccessHelper, has_vectors: bool) {
        let (rax, rcx, rdx) = (PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx);
        // The frame of the probe leaves RSP a multiple of 16. The return
        // address, six registers and the flags with DF are 64 bytes.
        let mut emitter = X86Emitter::new(&mut self.code);
        for register in CALLER_SAVED {
            emitter.emit_push(register);
        }
        emitter.code.emit_u8(0x9C); // pushfq

        let vectors = match helper {
            AccessHelper::Load { .. } => has_vectors,
            AccessHelper::Store { .. } => {
                emitter.emit_mov_rr(rdx, rax, OpWidth::W64);
                has_vectors
            }
            AccessHelper::ReadModifyWrite { operation, size } => {
                emitter.emit_mov_rr(rdx, rax, OpWidth::W64);
                emitter.emit_mov_ri(rcx, i64::from(size), OpWidth::W32);
                emitter.emit_mov_ri(PhysReg::R8, operation as i64, OpWidth::W32);
                has_vectors
            }
            AccessHelper::CompareExchange { size } => {
                emitter.emit_mov_rr(rdx, rax, OpWidth::W64);
                emitter.emit_mov_rr(rcx, PhysReg::Rdi, OpWidth::W64);
                emitter.emit_mov_ri(PhysReg::R8, i64::from(size), OpWidth::W32);
                has_vectors
            }
            AccessHelper::Vector { is_load, vectors } => {
                emitter.code.emit_bytes(&[0x0F, 0xB6, 0xD0]); // movzx edx, al
                emitter.code.emit_bytes(&[0x0F, 0xB6, 0xCC]); // movzx ecx, ah
                if is_load {
                    emitter.emit_shr_ri(rax, 16, OpWidth::W32);
                    emitter.emit_mov_rr(PhysReg::R8, rax, OpWidth::W32);
                }
                vectors
            }
        };
        self.emit_load_state_ptr_rax();
        self.emit_helper_call_state(rax, true, vectors);
        let mut emitter = X86Emitter::new(&mut self.code);
        let function = match helper {
            AccessHelper::Load { size, signed } => {
                emitter.emit_mov_rm(PhysReg::Rdi, rax, X86_GUEST_CTX_OFFSET, OpWidth::W64);
                emitter.emit_mov_ri(rdx, i64::from(size), OpWidth::W32);
                emitter.emit_mov_ri(rcx, i64::from(signed), OpWidth::W32);
                X86_GUEST_LOAD_FN_OFFSET
            }
            AccessHelper::Store { size } => {
                emitter.emit_mov_rm(PhysReg::Rdi, rax, X86_GUEST_CTX_OFFSET, OpWidth::W64);
                emitter.emit_mov_ri(rcx, i64::from(size), OpWidth::W32);
                X86_GUEST_STORE_FN_OFFSET
            }
            AccessHelper::ReadModifyWrite { .. } => {
                emitter.emit_mov_rm(PhysReg::Rdi, rax, X86_GUEST_CTX_OFFSET, OpWidth::W64);
                X86_GUEST_ATOMIC_RMW_FN_OFFSET
            }
            AccessHelper::CompareExchange { .. } => {
                emitter.emit_mov_rm(PhysReg::Rdi, rax, X86_GUEST_CTX_OFFSET, OpWidth::W64);
                X86_GUEST_CAS_FN_OFFSET
            }
            AccessHelper::Vector { is_load, .. } => {
                emitter.emit_mov_rr(PhysReg::Rdi, rax, OpWidth::W64);
                if is_load {
                    X86_GUEST_VEC_LOAD_FN_OFFSET
                } else {
                    X86_GUEST_VEC_STORE_FN_OFFSET
                }
            }
        };
        self.emit_host_c_helper_call(function as u32);

        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(rcx, PhysReg::Rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
        self.emit_helper_call_state(rcx, false, vectors);
        let accepted = match helper {
            AccessHelper::Load { .. }
            | AccessHelper::ReadModifyWrite { .. }
            | AccessHelper::CompareExchange { .. } => rdx,
            AccessHelper::Store { .. } | AccessHelper::Vector { .. } => rax,
        };
        self.code.emit_u8(0x9D); // popfq
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_test_rr(accepted, accepted, OpWidth::W64);
        for register in CALLER_SAVED.into_iter().rev() {
            emitter.emit_pop(register);
        }
    }

    /// Body of [`SharedCode::AccessFault`].
    pub(super) fn emit_access_fault_exit(&mut self, high: u32, retired: i32, cleanup: i32) {
        self.emit_load_state_ptr_rdi();
        if retired != 0 {
            self.emit_add_retired_count(PhysReg::Rdi, retired);
            self.emit_shared_jump(SharedCode::AccessFault {
                high,
                retired: 0,
                cleanup,
            });
            return;
        }
        self.emit_shared_exit_pc(PhysReg::Rdi, high);
        self.emit_fast_tlb_slow_restore(host_supports_lahf_lm());
        if cleanup != 0 {
            X86Emitter::new(&mut self.code).emit_lea(PhysReg::Rsp, PhysReg::Rsp, cleanup);
        }
        self.emit_epilogue_with_ret(None);
    }

    /// Leave at `guest_pc` with the frame of the probe on the stack.
    pub(super) fn emit_access_fault(&mut self, guest_pc: u64, cleanup: i32) {
        self.emit_exit_pc_low(guest_pc);
        self.emit_shared_jump(SharedCode::AccessFault {
            high: (guest_pc >> 32) as u32,
            retired: self.unpublished_retirement,
            cleanup,
        });
    }

    /// Emit what a miss of a scalar access executes, at its slow jumps.
    pub(super) fn emit_shared_scalar_access(
        &mut self,
        access: &DeferredMemSlowPath,
    ) -> Result<(), LowerError> {
        let size = access.size as u8;
        let mut resume = access.release_pos;
        if access.is_load {
            let signed = access.sign == SignExtend::Sign;
            self.emit_shared_call(SharedCode::Access(AccessHelper::Load { size, signed }));
            match (access.value_pos, access.load_dst_enc) {
                (Some(position), _) => resume = position,
                (None, Some(destination)) => {
                    // A refused access must not change the destination.
                    let refused = self.emit_short_jump(0x74); // jz
                    self.emit_mov_loaded_value(destination, access.mem_width, access.sign);
                    self.emit_jump_back(&[0xE9], resume)?;
                    self.patch_short_jump(refused);
                    self.emit_access_fault(access.guest_pc, access.fault_stack_cleanup);
                    return Ok(());
                }
                (None, None) => {
                    return Err(LowerError::UnsupportedOp {
                        op: "jit-mem: load without destination".to_string(),
                    });
                }
            }
        } else {
            self.emit_fast_tlb_store_value(
                access.store_src_enc,
                access.store_src_imm,
                access.store_stack_src,
                access.zero_extend_stack_store,
                access.mem_width,
            );
            self.emit_shared_call(SharedCode::Access(AccessHelper::Store { size }));
        }
        self.emit_jump_back(&[0x0F, 0x85], resume)?; // jnz
        self.emit_access_fault(access.guest_pc, access.fault_stack_cleanup);
        Ok(())
    }

    /// Emit what a miss of a vector access executes, at its slow jumps.
    /// `release` is the end of the hot code, where only the frame is left.
    pub(super) fn emit_shared_vector_access(
        &mut self,
        access: &VectorMemAccess,
        release: usize,
    ) -> Result<(), LowerError> {
        let misaligned = if access.alignment > 1 {
            self.code.emit_bytes(&[0xF7, 0xC6]); // test esi, imm32
            self.code.emit_u32(u32::from(access.alignment - 1));
            Some(self.emit_short_jump(0x75)) // jnz .fault
        } else {
            None
        };
        let mut arguments = u32::from(access.index) | access.size << 8;
        if access.is_load {
            let clear = u32::from(access.zero_upper) * X86_JIT_VECTOR_LOAD_CLEAR;
            let restricted = u32::from(access.plain_ram) * X86_JIT_VECTOR_LOAD_PLAIN_RAM;
            arguments |= (clear | restricted) << 16;
        }
        self.code.emit_u8(0xB8); // mov eax, arguments
        self.code.emit_u32(arguments);
        self.emit_shared_call(SharedCode::Access(AccessHelper::Vector {
            is_load: access.is_load,
            vectors: access.preserve_vectors,
        }));
        self.emit_jump_back(&[0x0F, 0x85], release)?; // jnz
        if let Some(jump) = misaligned {
            self.patch_short_jump(jump);
        }
        self.emit_access_fault(access.guest_pc, 0);
        Ok(())
    }

    /// Move the value of a load from RAX to a destination in a host register.
    fn emit_mov_loaded_value(&mut self, destination: u8, width: MemWidth, sign: SignExtend) {
        let extension = u8::from(destination >= 8);
        let modrm = 0xC0 | (destination & 7);
        match (width, sign) {
            // An unsigned load of 1 or 2 bytes keeps the bits above them.
            (MemWidth::B1, SignExtend::Zero) => {
                if extension != 0 {
                    self.code.emit_u8(0x41);
                }
                self.code.emit_bytes(&[0x88, modrm]);
            }
            (MemWidth::B2, SignExtend::Zero) => {
                self.code.emit_u8(0x66);
                if extension != 0 {
                    self.code.emit_u8(0x41);
                }
                self.code.emit_bytes(&[0x89, modrm]);
            }
            _ => self.code.emit_bytes(&[0x48 | extension, 0x89, modrm]),
        }
    }

    /// Conditional jump `opcode` over less than 128 bytes. Returns the position
    /// behind it.
    pub(super) fn emit_short_jump(&mut self, opcode: u8) -> usize {
        self.code.emit_bytes(&[opcode, 0]);
        self.code.position()
    }

    /// Point the short jump that ends at `end` to the current position.
    pub(super) fn patch_short_jump(&mut self, end: usize) {
        let distance = self.code.position() - end;
        debug_assert!(distance < 128, "short jump over {distance} bytes");
        self.code.patch_u8(end - 1, distance as u8);
    }

    /// Jump with a `rel32` behind `opcode` to code in front of this one.
    pub(super) fn emit_jump_back(
        &mut self,
        opcode: &[u8],
        target: usize,
    ) -> Result<(), LowerError> {
        self.code.emit_bytes(opcode);
        let field = self.code.position();
        self.code.emit_u32(0);
        self.patch_rel32(field, target)
    }
}
