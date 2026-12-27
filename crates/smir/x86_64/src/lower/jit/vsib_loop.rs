//! Gathers and scatters as a loop over their elements with the inline TLB.
//!
//! The elements are accessed in ascending order. An EVEX instruction clears the
//! opmask bit of an element, and a gather stores the element in the state, before
//! the next access. A fault thus leaves the completed elements recorded, and the
//! instruction continues with the others. A VEX gather collects its elements in
//! `GuestRegs.vector_scratch`, and leaves in front of the instruction without a
//! change of a register. The interpreter then repeats it and delivers the fault
//! with the completed elements.

use super::super::{X86_64Lowerer, X86Cond, X86Emitter};
use super::access_helper::AccessHelper;
use super::fast_tlb::host_supports_lahf_lm;
use super::memory_address::x86_guest_segment_base_offset;
use super::shared::SharedCode;
use crate::regalloc::PhysReg;
use crate::{
    LowerError, X86_GUEST_K_OFFSET, X86_GUEST_READ_TLB_OFFSET, X86_GUEST_VECTOR_SCRATCH_OFFSET,
    X86_GUEST_VSIB_FRONTIER_LANE_PLUS_ONE_OFFSET, X86_GUEST_VSIB_INSTRUCTION_ORDINAL_OFFSET,
    X86_GUEST_WRITE_TLB_OFFSET, X86_GUEST_ZMM_OFFSET,
};
use rax_smir::ir::ops::{X86SsePrefix, X86VecMap};
use rax_smir::ir::types::{ArchReg, DispSize, OpWidth, VReg, VecElementType, VecWidth, X86Reg};
use rax_smir::ir::{X86EvexVsibMemoryEncoding, X86VexVsibMemoryEncoding};

/// Selected elements that the loop has not completed, with a bit for each.
const REMAINING: PhysReg = PhysReg::Rcx;
/// Number of the current element.
const LANE: PhysReg = PhysReg::Rdx;
/// The part of the address that all elements share.
const ADDRESS: PhysReg = PhysReg::R8;
/// Pointer to the guest state.
const STATE: PhysReg = PhysReg::R9;
/// Registers that the loop uses in addition to those of a probe. Their number is
/// even, because a call needs an aligned stack.
const SAVED: [PhysReg; 4] = [REMAINING, LANE, ADDRESS, STATE];

/// Register that selects the elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Selection {
    /// Bits of this opmask register, whose value is in the state.
    Opmask(u8),
    /// Sign bits of the elements of this vector register, which is in the host.
    SignBits(u8),
}

/// One gather or scatter.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct VsibLoop {
    scatter: bool,
    data_register: u8,
    index_register: u8,
    selection: Selection,
    data_elem: VecElementType,
    index_elem: VecElementType,
    lanes: u8,
    base: Option<u8>,
    scale: u8,
    displacement: i64,
    address_32: bool,
    segment: Option<X86Reg>,
}

impl From<X86EvexVsibMemoryEncoding> for VsibLoop {
    fn from(encoding: X86EvexVsibMemoryEncoding) -> Self {
        Self {
            scatter: encoding.scatter,
            data_register: encoding.data_register,
            index_register: encoding.index_register,
            selection: Selection::Opmask(encoding.writemask),
            data_elem: encoding.data_elem,
            index_elem: encoding.index_elem,
            lanes: encoding.lanes,
            base: encoding.base,
            scale: encoding.scale,
            displacement: encoding.displacement,
            address_32: encoding.address_32,
            segment: encoding.segment,
        }
    }
}

impl From<X86VexVsibMemoryEncoding> for VsibLoop {
    fn from(encoding: X86VexVsibMemoryEncoding) -> Self {
        Self {
            scatter: false,
            data_register: encoding.data_register,
            index_register: encoding.index_register,
            selection: Selection::SignBits(encoding.mask_register),
            data_elem: encoding.data_elem,
            index_elem: encoding.index_elem,
            lanes: encoding.lanes,
            base: encoding.base,
            scale: encoding.scale,
            displacement: encoding.displacement,
            address_32: encoding.address_32,
            segment: encoding.segment,
        }
    }
}

impl VsibLoop {
    /// Bit of every element.
    fn lane_bits(&self) -> i64 {
        (1 << self.lanes) - 1
    }

    /// Bytes of the elements in the data register.
    fn used_bytes(&self) -> i32 {
        i32::from(self.lanes) * self.data_elem.bytes() as i32
    }

    /// Offset of the first element in the state.
    fn elements(&self) -> i32 {
        match self.selection {
            Selection::Opmask(_) => zmm_slot(self.data_register),
            Selection::SignBits(_) => X86_GUEST_VECTOR_SCRATCH_OFFSET,
        }
    }

    fn data_width(&self) -> OpWidth {
        if self.data_elem == VecElementType::I32 {
            OpWidth::W32
        } else {
            OpWidth::W64
        }
    }
}

/// Code of a gather or scatter that is not part of the loop, emitted behind the
/// hot code of the function.
pub(in super::super) struct DeferredVsibLoop {
    /// `rel32` field of the jump that leaves in another processor mode.
    wrong_mode: usize,
    /// `rel32` field of the jump of an element without an entry in the TLB.
    miss: usize,
    /// Code of the loop behind the access.
    accessed: usize,
    guest_pc: u64,
    /// Completed instructions in front of this one that no code has counted.
    retired: i32,
    access: VsibLoop,
}

impl X86_64Lowerer {
    /// Emit the gather or scatter at `guest_pc`. The state holds the opmasks, and
    /// at least the upper halves of the vector registers.
    pub(in super::super) fn emit_vsib_loop(
        &mut self,
        guest_pc: u64,
        access: VsibLoop,
    ) -> Result<(), LowerError> {
        let use_lahf = host_supports_lahf_lm();
        self.emit_fast_tlb_frame(use_lahf);
        self.emit_load_state_ptr_rax();
        let wrong_mode = self.emit_jump_if_code_mode(false);
        self.emit_vsib_operands(&access)?;
        let empty = self.emit_vsib_selection(&access);

        let start = self.code.position();
        let miss = self.emit_vsib_lookup(&access)?;
        let accessed = self.emit_vsib_access(&access);
        self.emit_jump_back(&[0x0F, 0x85], start)?; // jnz

        self.patch_rel32_to_current(empty)?;
        self.emit_vsib_result(&access);
        self.emit_vsib_registers(false);
        self.emit_fast_tlb_release(use_lahf);

        let deferred = DeferredVsibLoop {
            wrong_mode,
            miss,
            accessed,
            guest_pc,
            retired: self.unpublished_retirement,
            access,
        };
        if self.in_lower_function {
            self.deferred_vsib_loops.push(deferred);
            return Ok(());
        }
        self.code.emit_u8(0xE9); // jmp done
        let done = self.code.position();
        self.code.emit_u32(0);
        self.emit_vsib_cold_code(&deferred)?;
        self.patch_rel32_to_current(done)
    }

    /// Emit the code behind the loops at the tail of the function.
    pub(in super::super) fn emit_deferred_vsib_loops(&mut self) -> Result<(), LowerError> {
        for deferred in std::mem::take(&mut self.deferred_vsib_loops) {
            self.unpublished_retirement = deferred.retired;
            self.emit_vsib_cold_code(&deferred)?;
        }
        self.unpublished_retirement = 0;
        Ok(())
    }

    /// Save or restore the registers of the loop, inside the frame of a probe.
    fn emit_vsib_registers(&mut self, save: bool) {
        let mut emitter = X86Emitter::new(&mut self.code);
        if save {
            for register in SAVED {
                emitter.emit_push(register);
            }
        } else {
            for register in SAVED.into_iter().rev() {
                emitter.emit_pop(register);
            }
        }
    }

    /// Store the vector operands in the state, and compute the shared part of the
    /// address. RAX holds the state pointer.
    fn emit_vsib_operands(&mut self, access: &VsibLoop) -> Result<(), LowerError> {
        let (rax, rsi) = (PhysReg::Rax, PhysReg::Rsi);
        if matches!(access.selection, Selection::Opmask(_)) {
            // Tells repeated executions of one instruction apart when a region is
            // verified. An instruction without a selected element counts.
            self.code.emit_bytes(&[0x48, 0xFF, 0x80]); // inc qword [rax+disp32]
            self.code
                .emit_i32(X86_GUEST_VSIB_INSTRUCTION_ORDINAL_OFFSET);
        }
        self.emit_jit_vsib_sync_vec_reg(access.index_register, true);
        self.emit_jit_vsib_sync_vec_reg(access.data_register, true);

        // The operand registers can be among those that the loop uses.
        match access.base {
            Some(base) => self.emit_fast_tlb_read_guest_gpr(rsi, base, rax),
            None => self.code.emit_bytes(&[0x31, 0xF6]), // xor esi, esi
        }
        self.emit_vsib_registers(true);
        let displacement =
            i32::try_from(access.displacement).map_err(|_| LowerError::InvalidOperand {
                op: "VSIB memory".to_string(),
                operand: format!("displacement {:#x}", access.displacement),
            })?;
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rr(STATE, rax, OpWidth::W64);
        emitter.emit_lea(ADDRESS, rsi, displacement);
        if let Some(segment) = self.vsib_segment(access)?
            && !self.adds_vsib_segment_last(access)
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(rax, STATE, segment, OpWidth::W64);
            emitter.emit_add_rr(ADDRESS, rax, OpWidth::W64);
        }

        if matches!(access.selection, Selection::SignBits(_)) {
            // Elements that are not selected keep the value of the register.
            let source = zmm_slot(access.data_register);
            self.emit_vsib_copy(source, X86_GUEST_VECTOR_SCRATCH_OFFSET, access.used_bytes());
        }
        Ok(())
    }

    /// Copy `bytes` between two places of the state. RAX changes.
    fn emit_vsib_copy(&mut self, source: i32, destination: i32, bytes: i32) {
        let mut emitter = X86Emitter::new(&mut self.code);
        for offset in (0..bytes).step_by(8) {
            emitter.emit_mov_rm(PhysReg::Rax, STATE, source + offset, OpWidth::W64);
            emitter.emit_mov_mr(STATE, destination + offset, PhysReg::Rax, OpWidth::W64);
        }
    }

    /// Offset of the segment base in the state.
    fn vsib_segment(&self, access: &VsibLoop) -> Result<Option<i32>, LowerError> {
        let Some(segment) = access.segment else {
            return Ok(None);
        };
        let register = VReg::Arch(ArchReg::X86(segment));
        x86_guest_segment_base_offset(register)
            .map(Some)
            .ok_or_else(|| LowerError::InvalidOperand {
                op: "VSIB memory".to_string(),
                operand: format!("segment {segment:?}"),
            })
    }

    /// In 64-bit mode, an offset of 32 bits wraps before the segment base is
    /// added. In the other modes the sum wraps at the same place.
    fn adds_vsib_segment_last(&self, access: &VsibLoop) -> bool {
        access.address_32 && self.lowers_mode64()
    }

    /// Load REMAINING. Returns the jump of an instruction without an element.
    fn emit_vsib_selection(&mut self, access: &VsibLoop) -> usize {
        let bits = access.lane_bits();
        match access.selection {
            Selection::Opmask(register) => {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_mov_rm(REMAINING, STATE, opmask_slot(register), OpWidth::W64);
                emitter.emit_test_ri(REMAINING, bits, OpWidth::W32);
            }
            Selection::SignBits(register) => {
                if self.avx_ymm16_vector_state {
                    self.emit_vsib_sign_bits_avx(access, register);
                } else {
                    self.emit_vsib_sign_bits_sse(access, register);
                }
                // Some forms use only a part of the mask register.
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_and_ri(REMAINING, bits, OpWidth::W32);
            }
        }
        self.emit_jcc_placeholder(X86Cond::E)
    }

    /// `VMOVMSKPS` or `VMOVMSKPD` from the mask register to REMAINING.
    fn emit_vsib_sign_bits_avx(&mut self, access: &VsibLoop, register: u8) {
        let width = if access.used_bytes() > 16 {
            VecWidth::V256
        } else {
            VecWidth::V128
        };
        let prefix = if access.data_elem == VecElementType::I32 {
            X86SsePrefix::None
        } else {
            X86SsePrefix::OpSize
        };
        let (map, mask) = (X86VecMap::Map0F, PhysReg::Ymm(register));
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_vex_prefix(map, prefix, width, false, 0, 0, mask.vec_ext(), 0);
        emitter.code.emit_u8(0x50);
        emitter.emit_modrm_rr(REMAINING, mask);
    }

    /// The same for a mask register whose upper half is in the state. RAX
    /// changes.
    fn emit_vsib_sign_bits_sse(&mut self, access: &VsibLoop, register: u8) {
        let (rax, mask) = (PhysReg::Rax, PhysReg::Xmm(register));
        let prefix = (access.data_elem == VecElementType::I64).then_some(0x66);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_sse_mov_rr(prefix, 0x50, REMAINING, mask);
        if access.used_bytes() <= 16 {
            return;
        }
        let slot = zmm_slot(register);
        self.emit_sse2_unaligned_xmm_mem(mask, STATE, slot, DispSize::Auto, true);
        self.emit_sse2_unaligned_xmm_mem(mask, STATE, slot + 16, DispSize::Auto, false);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_sse_mov_rr(prefix, 0x50, rax, mask);
        let low_elements = 16 / access.data_elem.bytes() as u8;
        emitter.emit_shl_ri(rax, low_elements, OpWidth::W32);
        emitter.emit_or_rr(REMAINING, rax, OpWidth::W32);
        self.emit_sse2_unaligned_xmm_mem(mask, STATE, slot, DispSize::Auto, false);
    }

    /// Set LANE to the next element and RSI to its host address. Returns the jump
    /// of a miss, with the linear address in RSI.
    fn emit_vsib_lookup(&mut self, access: &VsibLoop) -> Result<usize, LowerError> {
        let (rax, rsi) = (PhysReg::Rax, PhysReg::Rsi);
        let segment = self.vsib_segment(access)?;
        let segment = segment.filter(|_| self.adds_vsib_segment_last(access));
        let index = zmm_slot(access.index_register);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_bsf(LANE, REMAINING, OpWidth::W32);
        if access.index_elem == VecElementType::I32 {
            emitter.emit_movsx_rm_sib_disp(
                rsi,
                Some(STATE),
                LANE,
                4,
                index,
                DispSize::Auto,
                OpWidth::W32,
                OpWidth::W64,
            );
        } else {
            emitter.emit_mov_rm_sib(rsi, Some(STATE), LANE, 8, index, OpWidth::W64);
        }
        emitter.emit_lea_sib(rsi, Some(ADDRESS), rsi, access.scale, 0);
        if access.address_32 {
            emitter.emit_mov_rr(rsi, rsi, OpWidth::W32);
        }
        if let Some(segment) = segment {
            emitter.emit_mov_rm(rax, STATE, segment, OpWidth::W64);
            emitter.emit_add_rr(rsi, rax, OpWidth::W64);
        }
        emitter.emit_mov_rr(rax, STATE, OpWidth::W64);
        let table = if access.scatter {
            X86_GUEST_WRITE_TLB_OFFSET
        } else {
            X86_GUEST_READ_TLB_OFFSET
        };
        Ok(self.emit_tlb_lookup(table, access.data_elem.bytes() as i32, 1))
    }

    /// Move an element between RAX and the state.
    fn emit_vsib_element(&mut self, access: &VsibLoop, store: bool) {
        let (scale, offset) = (access.data_elem.bytes() as u8, access.elements());
        let (rax, width) = (PhysReg::Rax, access.data_width());
        let mut emitter = X86Emitter::new(&mut self.code);
        if store {
            emitter.emit_mov_mr_sib(Some(STATE), LANE, scale, offset, rax, width);
        } else {
            emitter.emit_mov_rm_sib(rax, Some(STATE), LANE, scale, offset, width);
        }
    }

    /// Access the element at `[RSI]` and complete it. ZF is set behind the last
    /// one. Returns the position behind the access, where a gather has the element
    /// in RAX.
    fn emit_vsib_access(&mut self, access: &VsibLoop) -> usize {
        let (rax, rsi) = (PhysReg::Rax, PhysReg::Rsi);
        let width = access.data_width();
        let accessed;
        if access.scatter {
            self.emit_vsib_element(access, false);
            X86Emitter::new(&mut self.code).emit_mov_mr(rsi, 0, rax, width);
            accessed = self.code.position();
        } else {
            X86Emitter::new(&mut self.code).emit_mov_rm(rax, rsi, 0, width);
            accessed = self.code.position();
            self.emit_vsib_element(access, true);
        }

        // Clear the lowest bit, which is the one of this element.
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_lea(rsi, REMAINING, -1);
        emitter.emit_and_rr(REMAINING, rsi, OpWidth::W64);
        if let Selection::Opmask(register) = access.selection {
            emitter.emit_mov_mr(STATE, opmask_slot(register), REMAINING, OpWidth::W64);
            // The register can have bits above those of the elements.
            emitter.emit_test_ri(REMAINING, access.lane_bits(), OpWidth::W32);
        }
        accessed
    }

    /// Complete the instruction behind its last element.
    fn emit_vsib_result(&mut self, access: &VsibLoop) {
        let (rax, rdi) = (PhysReg::Rax, PhysReg::Rdi);
        let (data, used) = (zmm_slot(access.data_register), access.used_bytes());
        let mask = match access.selection {
            Selection::Opmask(register) => {
                X86Emitter::new(&mut self.code).emit_mov_mi_disp(
                    STATE,
                    opmask_slot(register),
                    DispSize::Auto,
                    0,
                    OpWidth::W64,
                );
                if access.scatter {
                    return;
                }
                None
            }
            Selection::SignBits(register) => {
                self.emit_vsib_copy(X86_GUEST_VECTOR_SCRATCH_OFFSET, data, used);
                Some(register)
            }
        };
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rr(rdi, STATE, OpWidth::W64);
        emitter.emit_mov_rr(rax, STATE, OpWidth::W64);
        self.emit_clear_state_words(data + used, data + 64);
        self.emit_jit_vsib_sync_vec_reg(access.data_register, false);
        if let Some(register) = mask {
            let slot = zmm_slot(register);
            self.emit_clear_state_words(slot, slot + 64);
            self.emit_jit_vsib_sync_vec_reg(register, false);
        }
    }

    /// Emit the exits and the helper call of a loop.
    fn emit_vsib_cold_code(&mut self, deferred: &DeferredVsibLoop) -> Result<(), LowerError> {
        let access = &deferred.access;
        let (rax, size) = (PhysReg::Rax, access.data_elem.bytes() as u8);
        let has_opmask = matches!(access.selection, Selection::Opmask(_));

        self.patch_rel32_to_current(deferred.miss)?;
        let helper = if access.scatter {
            self.emit_vsib_element(access, false);
            AccessHelper::Store { size }
        } else {
            if has_opmask {
                // The call stores the registers of the host in the state, which
                // already has the completed elements.
                X86Emitter::new(&mut self.code).emit_mov_rr(rax, STATE, OpWidth::W64);
                self.emit_jit_vsib_sync_vec_reg(access.data_register, false);
            }
            AccessHelper::Load {
                size,
                signed: false,
            }
        };
        self.emit_shared_call(SharedCode::Access(helper));
        self.emit_jump_back(&[0x0F, 0x85], deferred.accessed)?; // jnz

        // The helper has refused the element. The registers in the host have the
        // completed ones.
        if has_opmask {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(rax, LANE, 1);
            emitter.emit_mov_mr(
                STATE,
                X86_GUEST_VSIB_FRONTIER_LANE_PLUS_ONE_OFFSET,
                rax,
                OpWidth::W64,
            );
        }
        self.emit_vsib_registers(false);
        self.emit_access_fault(deferred.guest_pc, 0);

        self.patch_rel32_to_current(deferred.wrong_mode)?;
        self.emit_access_fault(deferred.guest_pc, 0);
        Ok(())
    }
}

/// Offset of a vector register in the state.
fn zmm_slot(register: u8) -> i32 {
    X86_GUEST_ZMM_OFFSET + i32::from(register) * 64
}

/// Offset of an opmask register in the state.
fn opmask_slot(register: u8) -> i32 {
    X86_GUEST_K_OFFSET + i32::from(register) * 8
}
