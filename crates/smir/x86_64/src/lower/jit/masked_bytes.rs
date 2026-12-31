//! MASKMOVQ, MASKMOVDQU and VMASKMOVDQU.
//!
//! On a hit in the inline TLB, the selected bytes go directly to host memory.
//! The stores are ordinary ones: the non-temporal stores of the host instruction
//! would evict the cache line of the guest.
//!
//! An operand in two pages, a store that needs the helper and an offset that
//! wraps inside of the operand use one store per selected byte in the order of
//! the bytes. Such a store completes or leaves the region at the instruction,
//! and the bytes below it are in memory then.

use super::super::{X86_64Lowerer, X86Cond, X86Emitter};
use super::fast_tlb::host_supports_lahf_lm;
use crate::admission::X86MaskedByteStores;
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_GUEST_VECTOR_SCRATCH_OFFSET, X86_GUEST_ZMM_OFFSET};
use rax_smir::ir::types::{Address, DispSize, MemWidth, OpWidth, SignExtend};

/// Number of lanes of MASKMOVQ. The other instructions have 16.
const MMX_LANES: u8 = 8;

/// The slow path of one instruction at the end of the region.
pub(in super::super) struct DeferredMaskedBytes {
    /// `rel32` fields of the jumps to this code.
    misses: Vec<usize>,
    resume: usize,
    use_lahf: bool,
    /// Completed instructions in front of the access that no code has counted.
    retired: i32,
    guest_pc: u64,
    stores: X86MaskedByteStores,
}

impl X86_64Lowerer {
    /// Store the bytes of the data register whose mask byte has bit 7 set.
    pub(in super::super) fn emit_masked_bytes(
        &mut self,
        guest_pc: u64,
        stores: X86MaskedByteStores,
    ) -> Result<(), LowerError> {
        let size = u32::from(stores.lanes);
        let address = self
            .classify_fast_tlb_addr(&stores.address)
            .ok_or_else(|| LowerError::InvalidOperand {
                op: "masked byte store".to_string(),
                operand: "address".to_string(),
            })?;
        let use_lahf = host_supports_lahf_lm();
        let mut misses =
            vec![self.emit_fast_tlb_probe(address, false, size as i32, 1, 0, use_lahf)];
        misses.extend(self.emit_offset_wrap_check(&stores.address, size));
        self.emit_load_state_ptr_rdi();
        self.emit_masked_byte_operands(&stores);
        self.emit_selected_bytes(size)?;
        self.emit_fast_tlb_release(use_lahf);

        let mut deferred = DeferredMaskedBytes {
            misses,
            resume: self.code.position(),
            use_lahf,
            retired: self.unpublished_retirement,
            guest_pc,
            stores,
        };
        if self.in_lower_function {
            self.deferred_masked_bytes.push(deferred);
            return Ok(());
        }
        self.code.emit_u8(0xE9); // jmp .done
        let done = self.code.position();
        self.code.emit_u32(0);
        // The jump back leads to the one above.
        deferred.resume = done - 1;
        self.emit_masked_bytes_slow_path(deferred)?;
        self.patch_rel32_to_current(done)
    }

    /// Emit the slow paths. Their stores have deferred code themselves.
    pub(in super::super) fn emit_deferred_masked_bytes(&mut self) -> Result<(), LowerError> {
        self.compact_block = false;
        for deferred in std::mem::take(&mut self.deferred_masked_bytes) {
            self.unpublished_retirement = deferred.retired;
            self.emit_masked_bytes_slow_path(deferred)?;
        }
        self.unpublished_retirement = 0;
        Ok(())
    }

    /// Leave for the slow path if a narrow offset wraps inside of the operand,
    /// in front of a segment base. Returns the `rel32` field of the jump. RAX
    /// and the flags are free in the frame of the probe.
    ///
    /// Outside of 64-bit mode, a linear address has 32 bits as well. The sum of
    /// a 32-bit offset and a base then wraps in the same way. Without a segment
    /// base, a 32-bit offset wraps at the end of a page.
    fn emit_offset_wrap_check(&mut self, address: &Address, size: u32) -> Option<usize> {
        const GUEST_RDI: u8 = 8;
        match address {
            Address::X86Addr16(_) => {
                self.code.emit_bytes(&[0x0F, 0xB7, 0x44, 0x24, GUEST_RDI]); // movzx eax, word [rsp+8]
                self.code.emit_u8(0x3D); // cmp eax, imm32
                self.code.emit_u32(0x1_0000 - size);
            }
            Address::X86Addr32(offset)
                if !self.x86_mode16
                    && !self.x86_mode32
                    && matches!(**offset, Address::SegmentRel { .. }) =>
            {
                self.code.emit_bytes(&[0x8B, 0x44, 0x24, GUEST_RDI]); // mov eax, [rsp+8]
                self.code.emit_u8(0x3D); // cmp eax, imm32
                self.code.emit_u32(size.wrapping_neg());
            }
            _ => return None,
        }
        Some(self.emit_jcc_placeholder(X86Cond::A))
    }

    /// Copy the data register to the transfer slot, and the most significant bit
    /// of each mask byte to RAX. RDI holds the state pointer.
    fn emit_masked_byte_operands(&mut self, stores: &X86MaskedByteStores) {
        let (data, mask) = (stores.data_index, stores.mask_index);
        let rdi = PhysReg::Rdi;
        let slot = X86_GUEST_VECTOR_SCRATCH_OFFSET;
        if stores.lanes == MMX_LANES {
            self.code.emit_bytes(&[0x0F, 0xD7, 0xC0 | mask]); // pmovmskb eax, mm
            self.code.emit_bytes(&[0x0F, 0x7F]); // movq [rdi+disp], mm
            X86Emitter::new(&mut self.code).emit_modrm_mem_disp(
                PhysReg::Mm(data),
                rdi,
                slot,
                DispSize::Auto,
            );
            return;
        }

        // A region without another vector instruction leaves the registers in the
        // state. XMM0 has no value of the guest then.
        let resident = self.preserve_vector_mem_helpers;
        let mut register_of = |lowerer: &mut Self, index: u8| {
            let register = PhysReg::Xmm(if resident { index } else { 0 });
            if !resident {
                let offset = X86_GUEST_ZMM_OFFSET + i32::from(index) * 64;
                lowerer.emit_sse2_unaligned_xmm_mem(register, rdi, offset, DispSize::Auto, false);
            }
            register
        };
        let mask = register_of(self, mask);
        self.code.emit_u8(0x66); // pmovmskb eax, xmm
        if mask.vec_ext() != 0 {
            self.code.emit_u8(0x41);
        }
        let register_bits = mask.encoding() & 7;
        self.code.emit_bytes(&[0x0F, 0xD7, 0xC0 | register_bits]);
        let data = register_of(self, data);
        self.emit_sse2_unaligned_xmm_mem(data, rdi, slot, DispSize::Auto, true);
    }

    /// Store the bytes of the transfer slot that RAX selects to `[RSI]`. RDI
    /// holds the state pointer. RAX and the flags are free.
    fn emit_selected_bytes(&mut self, size: u32) -> Result<(), LowerError> {
        self.code.emit_bytes(&[0x51, 0x52]); // push rcx; push rdx
        self.code.emit_bytes(&[0x85, 0xC0]); // test eax, eax
        let none = self.emit_jcc_placeholder(X86Cond::E);
        // The lowest bytes up to some byte need no loop. This includes all.
        self.code.emit_bytes(&[0x8D, 0x48, 0x01]); // lea ecx, [rax+1]
        self.code.emit_bytes(&[0x85, 0xC1]); // test ecx, eax
        let prefix = self.emit_jcc_placeholder(X86Cond::E);
        self.emit_single_stores(1);
        self.code.emit_u8(0xE9); // jmp .done
        let single = self.code.position();
        self.code.emit_u32(0);

        self.patch_rel32_to_current(prefix)?;
        self.code.emit_bytes(&[0x0F, 0xBC, 0xC1]); // bsf eax, ecx
        self.emit_prefix_store(1, size)?;

        self.patch_rel32_to_current(none)?;
        self.patch_rel32_to_current(single)?;
        self.code.emit_bytes(&[0x5A, 0x59]); // pop rdx; pop rcx
        Ok(())
    }

    /// One store per selected byte. The frame of the probe is on the stack.
    fn emit_masked_bytes_slow_path(
        &mut self,
        deferred: DeferredMaskedBytes,
    ) -> Result<(), LowerError> {
        for miss in deferred.misses {
            self.patch_rel32_to_current(miss)?;
        }
        self.begin_unparked_code();
        self.emit_fast_tlb_slow_restore(deferred.use_lahf);

        // The operands stay on the stack, because a helper can change registers.
        let stores = &deferred.stores;
        let lanes = i32::from(stores.lanes);
        let frame = 2 * lanes;
        X86Emitter::new(&mut self.code).emit_lea(PhysReg::Rsp, PhysReg::Rsp, -frame);
        self.emit_masked_byte_snapshot(stores);
        for lane in 0..stores.lanes {
            self.code.emit_u8(0x9C); // pushfq
            // The mask lies above the flags and the data.
            let mask_byte = 8 + stores.lanes + lane;
            // test byte [rsp+disp8], 0x80
            self.code.emit_bytes(&[0xF6, 0x44, 0x24, mask_byte, 0x80]);
            let inactive = self.emit_jcc_placeholder(X86Cond::E);
            self.code.emit_u8(0x9D); // popfq
            self.emit_jit_mem_op(
                deferred.guest_pc,
                false,
                None,
                None,
                None,
                None,
                // The frame of the call takes 16 bytes.
                Some(16 + i32::from(lane)),
                &stores.lane_address(lane),
                MemWidth::B1,
                SignExtend::Zero,
                frame,
            )?;
            self.code.emit_u8(0xE9); // jmp .next
            let next = self.code.position();
            self.code.emit_u32(0);

            self.patch_rel32_to_current(inactive)?;
            self.code.emit_u8(0x9D); // popfq
            self.patch_rel32_to_current(next)?;
        }
        X86Emitter::new(&mut self.code).emit_lea(PhysReg::Rsp, PhysReg::Rsp, frame);

        self.code.emit_u8(0xE9); // jmp .resume
        let jump = self.code.position();
        let distance = deferred.resume as i64 - (jump as i64 + 4);
        self.code.emit_i32(distance as i32);
        Ok(())
    }

    /// Copy the data to `[rsp]` and the mask behind it.
    fn emit_masked_byte_snapshot(&mut self, stores: &X86MaskedByteStores) {
        let (rsp, rsi) = (PhysReg::Rsp, PhysReg::Rsi);
        let lanes = i32::from(stores.lanes);
        let operands = [(stores.data_index, 0), (stores.mask_index, lanes)];
        if stores.lanes == MMX_LANES {
            for (index, offset) in operands {
                self.code.emit_bytes(&[0x0F, 0x7F]); // movq [rsp+disp], mm
                X86Emitter::new(&mut self.code).emit_modrm_mem_disp(
                    PhysReg::Mm(index),
                    rsp,
                    offset,
                    DispSize::Auto,
                );
            }
            return;
        }
        if self.preserve_vector_mem_helpers {
            for (index, offset) in operands {
                let register = PhysReg::Xmm(index);
                self.emit_sse2_unaligned_xmm_mem(register, rsp, offset, DispSize::Auto, true);
            }
            return;
        }

        self.code.emit_bytes(&[0x50, 0x56]); // push rax; push rsi
        self.emit_load_state_ptr_rax();
        for (index, offset) in operands {
            for word in [0, 8] {
                let register = X86_GUEST_ZMM_OFFSET + i32::from(index) * 64;
                self.emit_struct_mov(PhysReg::Rax, 6, register + word, false);
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_mov_mr(rsp, 16 + offset + word, rsi, OpWidth::W64);
            }
        }
        self.code.emit_bytes(&[0x5E, 0x58]); // pop rsi; pop rax
    }
}
