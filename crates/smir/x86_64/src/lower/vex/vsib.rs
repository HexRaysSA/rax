//! VEX AVX2 VSIB gather lowering (`VGATHERDPS/DPD/QPS/QPD`,
//! `VPGATHERDD/DQ/QD/QQ`).
//!
//! In regions whose ZMM registers are not on the host, a gather is the loop of
//! `jit/vsib_loop.rs`. Otherwise it calls one scalar MMU helper per lane. Both
//! collect the lanes in `GuestRegs.vector_scratch` and change no guest register
//! before all of them have been read.

use std::collections::HashMap;

use super::vector::vsib::X86JitVsibLane;
use super::{X86_64Lowerer, X86Cond, X86Emitter};
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_GUEST_VECTOR_SCRATCH_OFFSET, X86_GUEST_ZMM_OFFSET};
use rax_smir::ir::types::{Address, DispSize, MemWidth, OpWidth, SignExtend, VReg, VecElementType};
use rax_smir::ir::{SmirBlock, X86EvexVsibMemoryEncoding, X86VexVsibMemoryEncoding};

impl X86_64Lowerer {
    fn emit_guarded_vex_vsib_lane(
        &mut self,
        guest_pc: u64,
        encoding: X86VexVsibMemoryEncoding,
        lane: u8,
    ) -> Result<(), LowerError> {
        let mask_offset = X86_GUEST_ZMM_OFFSET
            + i32::from(encoding.mask_register) * 64
            + i32::from(lane) * encoding.data_elem.bytes() as i32;
        self.code.emit_u8(0x9C); // pushfq
        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            if encoding.data_elem == VecElementType::I32 {
                // Test sign bit (bit 31) of the 32-bit mask lane.
                emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rax, mask_offset, OpWidth::W32);
                emitter.emit_test_rr(PhysReg::Rax, PhysReg::Rax, OpWidth::W32);
            } else {
                // Test sign bit (bit 63) of the 64-bit mask lane.
                emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rax, mask_offset, OpWidth::W64);
                emitter.emit_test_rr(PhysReg::Rax, PhysReg::Rax, OpWidth::W64);
            }
        }
        // SF == 0 means sign bit clear -> inactive lane!
        let inactive = self.emit_jcc_placeholder(X86Cond::Ns);
        self.code.emit_u8(0x58); // pop guest RAX
        self.code.emit_u8(0x9D); // restore pre-guard RFLAGS

        let width = if encoding.data_elem == VecElementType::I32 {
            MemWidth::B4
        } else {
            MemWidth::B8
        };
        let vsib_lane = X86JitVsibLane {
            encoding: X86EvexVsibMemoryEncoding {
                scatter: false,
                data_register: encoding.data_register,
                index_register: encoding.index_register,
                writemask: 1, // unused in `vex_staging` mode
                width: encoding.width,
                data_elem: encoding.data_elem,
                index_elem: encoding.index_elem,
                lanes: encoding.lanes,
                base: encoding.base,
                scale: encoding.scale,
                displacement: encoding.displacement,
                address_32: encoding.address_32,
                segment: encoding.segment,
                requires_apx: false,
            },
            lane,
            vex_staging: true,
        };
        self.emit_jit_mem_op_with_vsib_lane(
            guest_pc,
            true,
            None,
            None,
            None,
            None,
            None,
            &Address::Absolute(0),
            width,
            SignExtend::Zero,
            0,
            false,
            None,
            0,
            false,
            Some(vsib_lane),
        )?;

        self.code.emit_u8(0xE9);
        let done = self.code.position();
        self.code.emit_u32(0);
        self.patch_rel32_to_current(inactive)?;
        self.code.emit_u8(0x58); // pop guest RAX
        self.code.emit_u8(0x9D); // restore pre-guard RFLAGS
        self.patch_rel32_to_current(done)
    }

    /// Lower one validated VEX VSIB gather sequence.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn try_lower_jit_vex_vsib_memory(
        &mut self,
        block: &SmirBlock,
        index: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(sequence) = crate::admission::x86_jit_vex_vsib_memory_sequence(
            block,
            index,
            true,
            &self.x86_instruction_bytes,
            virtual_definitions,
            virtual_uses,
        ) else {
            return Ok(None);
        };

        let guest_pc = block.ops[index].guest_pc;
        let encoding = sequence.encoding;
        let used_bytes = i32::from(encoding.lanes) * encoding.data_elem.bytes() as i32;

        // 1. Check the processor mode before touching scratch or invoking helpers.
        self.check_vsib_address_size(encoding.address_32)?;
        let has_low_registers = self.avx_ymm16_vector_state || self.sse_xmm16_vector_state;
        if self.native_vector_state_active && has_low_registers {
            self.emit_vsib_loop(guest_pc, encoding.into())?;
            return Ok(Some(sequence.consumed));
        }
        self.emit_jit_vsib_mode_guard(guest_pc, false)?;

        // 2. Publish live vector carriers for dst, index, and mask into
        //    `GuestRegs.zmm[]`, and seed `GuestRegs.vector_scratch[0..used]`
        //    from `data_register` so inactive lanes keep their original bits.
        self.code.emit_u8(0x50); // push guest RAX
        self.code.emit_u8(0x52); // push guest RDX
        self.emit_load_state_ptr_rax();
        self.emit_jit_vsib_sync_vec_reg(encoding.data_register, true);
        self.emit_jit_vsib_sync_vec_reg(encoding.index_register, true);
        self.emit_jit_vsib_sync_vec_reg(encoding.mask_register, true);
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            let dst_base = X86_GUEST_ZMM_OFFSET + i32::from(encoding.data_register) * 64;
            for off in (0..used_bytes).step_by(8) {
                emitter.emit_mov_rm(PhysReg::Rdx, PhysReg::Rax, dst_base + off, OpWidth::W64);
                emitter.emit_mov_mr(
                    PhysReg::Rax,
                    X86_GUEST_VECTOR_SCRATCH_OFFSET + off,
                    PhysReg::Rdx,
                    OpWidth::W64,
                );
            }
        }
        self.code.emit_u8(0x5A); // pop guest RDX
        self.code.emit_u8(0x58); // pop guest RAX

        // 3. Execute ascending lane loads into `GuestRegs.vector_scratch`.
        //    Any MMU fault exits at `guest_pc` before committing `dst` or `mask`.
        for lane in 0..encoding.lanes {
            self.emit_guarded_vex_vsib_lane(guest_pc, encoding, lane)?;
        }

        // 4. All lanes succeeded: commit `vector_scratch[0..used]` -> `dst`,
        //    zero `dst[used..64]`, zero all 64 bytes of `mask`, and reload
        //    live carriers for `dst` and `mask`.
        self.code.emit_u8(0x50); // push guest RAX
        self.code.emit_u8(0x52); // push guest RDX
        self.emit_load_state_ptr_rax();
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            let dst_base = X86_GUEST_ZMM_OFFSET + i32::from(encoding.data_register) * 64;
            let mask_base = X86_GUEST_ZMM_OFFSET + i32::from(encoding.mask_register) * 64;
            for off in (0..used_bytes).step_by(8) {
                emitter.emit_mov_rm(
                    PhysReg::Rdx,
                    PhysReg::Rax,
                    X86_GUEST_VECTOR_SCRATCH_OFFSET + off,
                    OpWidth::W64,
                );
                emitter.emit_mov_mr(PhysReg::Rax, dst_base + off, PhysReg::Rdx, OpWidth::W64);
            }
            for off in (used_bytes..64).step_by(8) {
                emitter.emit_mov_mi_disp(
                    PhysReg::Rax,
                    dst_base + off,
                    DispSize::Disp32,
                    0,
                    OpWidth::W64,
                );
            }
            for off in (0..64).step_by(8) {
                emitter.emit_mov_mi_disp(
                    PhysReg::Rax,
                    mask_base + off,
                    DispSize::Disp32,
                    0,
                    OpWidth::W64,
                );
            }
        }
        self.emit_jit_vsib_sync_vec_reg(encoding.data_register, false);
        self.emit_jit_vsib_sync_vec_reg(encoding.mask_register, false);
        self.code.emit_u8(0x5A); // pop guest RDX
        self.code.emit_u8(0x58); // pop guest RAX

        Ok(Some(sequence.consumed))
    }
}
