//! Inline fast-TLB path for vector guest memory accesses.
//!
//! The helper boundary publishes and reloads the complete vector file. A hit
//! in the inline TLB needs neither: registers that live in host registers are
//! transferred directly, and slots of `GuestRegs` are copied through RAX or
//! one borrowed vector register.
//!
//! The transfer slot `X86_JIT_VECTOR_SCRATCH_INDEX` keeps the contract of the
//! helper that every host-resident register is published in its state slot.
//! Lowerings borrow registers as carriers and restore them from there. An
//! access without `publish` does not need that.

use super::super::{X86_64Lowerer, X86Emitter};
use super::fast_tlb::host_supports_lahf_lm;
use super::host_operand::VectorHostAccess;
use super::masked_store::MaskedStore;
use crate::regalloc::PhysReg;
use crate::{
    LowerError, X86_GUEST_VECTOR_SCRATCH_OFFSET, X86_GUEST_ZMM_OFFSET, X86_JIT_VECTOR_SCRATCH_INDEX,
};
use rax_smir::ir::ops::{X86SsePrefix, X86VecMap};
use rax_smir::ir::types::{Address, DispSize, OpWidth, VecWidth};

/// One transfer between guest memory and a vector slot of `GuestRegs`.
#[derive(Clone, Copy)]
pub(in super::super) struct VectorMemAccess {
    pub(in super::super) guest_pc: u64,
    pub(in super::super) is_load: bool,
    /// Architectural register or `X86_JIT_VECTOR_SCRATCH_INDEX`, or one of the
    /// masked-store selectors above it.
    pub(in super::super) index: u8,
    pub(in super::super) size: u32,
    /// Alignment that the address needs: 1, or 16, 32 or 64 and at least
    /// `size`. Any other address leaves the region without the access.
    pub(in super::super) alignment: u8,
    /// A load clears the slot above `size`.
    pub(in super::super) zero_upper: bool,
    /// Guest vector registers live in host registers.
    pub(in super::super) preserve_vectors: bool,
    /// The state holds every host-resident register after a transfer through
    /// the scratch slot.
    pub(in super::super) publish: bool,
    /// A load of anything but RAM leaves the region without the access. The
    /// instruction may not access all of the bytes.
    pub(in super::super) plain_ram: bool,
}

/// Helper-backed access emitted behind the hot code of the function.
pub(in super::super) struct DeferredVectorMemSlowPath {
    /// `rel32` field of the jump to this code.
    miss: usize,
    /// Hot code that releases the frame of the probe.
    release: usize,
    resume: usize,
    use_lahf: bool,
    /// Completed instructions in front of the access that no code has counted.
    retired: i32,
    access: VectorMemAccess,
    addr: Address,
}

/// Location of the vector operand on a TLB hit.
#[derive(Clone, Copy)]
enum VectorOperand {
    /// Host register `index` with `resident` valid bytes. The state backs the
    /// bytes above them.
    Register { resident: u32 },
    /// State slot at this offset.
    Slot { offset: i32 },
    /// Selected elements of the transfer slot.
    Masked(MaskedStore),
}

impl X86_64Lowerer {
    /// Bytes of guest registers 0 to 15 that host registers hold.
    pub(super) fn resident_vector_bytes(&self, preserve_vectors: bool) -> Option<u32> {
        if !preserve_vectors {
            Some(0)
        } else if self.avx_ymm16_vector_state {
            Some(32)
        } else if self.sse_xmm16_vector_state {
            Some(16)
        } else {
            // Host registers hold ZMM0-ZMM31 and K0-K7. That boundary keeps
            // the helper call.
            None
        }
    }

    fn inline_vector_operand(&self, access: &VectorMemAccess) -> Option<VectorOperand> {
        let resident = self.resident_vector_bytes(access.preserve_vectors)?;
        let index = u32::from(access.index);
        if index == X86_JIT_VECTOR_SCRATCH_INDEX {
            return Some(VectorOperand::Slot {
                offset: X86_GUEST_VECTOR_SCRATCH_OFFSET,
            });
        }
        if index > X86_JIT_VECTOR_SCRATCH_INDEX {
            // The helper also publishes the registers for some lowerings.
            let is_inline = resident != 0 && !access.publish && Self::host_splits_evex();
            return MaskedStore::from_tag(index)
                .filter(|_| is_inline)
                .map(VectorOperand::Masked);
        }
        if index < 16 && resident != 0 {
            let direct = match access.size {
                4 | 8 => !access.is_load,
                // The state backs the upper parts.
                16 | 32 | 64 => true,
                _ => false,
            };
            return direct.then_some(VectorOperand::Register { resident });
        }
        Some(VectorOperand::Slot {
            offset: X86_GUEST_ZMM_OFFSET + i32::from(access.index) * 64,
        })
    }

    /// Emit the inline probe and the transfer for a hit. Returns false when
    /// the access has no inline form; no code has been emitted then.
    ///
    /// Inside a function the slow path is deferred to its cold tail.
    pub(super) fn try_emit_inline_vector_access(
        &mut self,
        access: VectorMemAccess,
        addr: &Address,
    ) -> Result<bool, LowerError> {
        let Some(operand) = self.inline_vector_operand(&access) else {
            return Ok(false);
        };
        if let VectorOperand::Register { resident } = operand
            && access.size <= resident
            && self
                .try_emit_vector_host_access(&VectorHostAccess::of_move(access, resident), addr)?
        {
            return Ok(true);
        }
        let Some(fast_addr) = self.classify_fast_tlb_addr(addr) else {
            return Ok(false);
        };

        let use_lahf = host_supports_lahf_lm();
        let miss = self.emit_fast_tlb_probe(
            fast_addr,
            access.is_load,
            access.size as i32,
            access.alignment.into(),
            0,
            use_lahf,
        );
        self.emit_load_state_ptr_rdi();
        match operand {
            VectorOperand::Register { resident } => {
                self.emit_resident_vector_access(&access, resident);
            }
            VectorOperand::Slot { offset } => self.emit_slot_vector_access(&access, offset),
            VectorOperand::Masked(store) => self.emit_masked_store(store, access.size)?,
        }
        let release = self.code.position();
        self.emit_fast_tlb_release(use_lahf);

        let deferred = DeferredVectorMemSlowPath {
            miss,
            release,
            resume: self.code.position(),
            use_lahf,
            retired: self.unpublished_retirement,
            access,
            addr: addr.clone(),
        };
        if self.in_lower_function {
            self.deferred_vector_mem_slow_paths.push(deferred);
            return Ok(true);
        }
        self.code.emit_u8(0xE9); // jmp .done
        let done = self.code.position();
        self.code.emit_u32(0);
        self.patch_rel32_to_current(miss)?;
        self.emit_fast_tlb_slow_restore(use_lahf);
        self.emit_vector_mem_slow_path(&access, addr)?;
        self.patch_rel32_to_current(done)?;
        Ok(true)
    }

    /// Emit the helper calls of all inline vector accesses at the tail of the
    /// function.
    pub(in super::super) fn emit_deferred_vector_mem_slow_paths(
        &mut self,
    ) -> Result<(), LowerError> {
        for deferred in std::mem::take(&mut self.deferred_vector_mem_slow_paths) {
            self.patch_rel32_to_current(deferred.miss)?;
            self.unpublished_retirement = deferred.retired;
            if self.shared_code.is_some() {
                self.emit_resident_access_in_two_pages(&deferred.access, deferred.release)?;
                self.emit_shared_vector_access(&deferred.access, deferred.release)?;
                continue;
            }
            self.emit_fast_tlb_slow_restore(deferred.use_lahf);
            self.emit_vector_mem_slow_path(&deferred.access, &deferred.addr)?;
            self.code.emit_u8(0xE9); // jmp .resume
            let jump = self.code.position();
            self.code.emit_u32(0);
            let displacement = deferred.resume as i64 - (jump as i64 + 4);
            self.code.patch_i32(jump, displacement as i32);
        }
        self.unpublished_retirement = 0;
        Ok(())
    }

    /// Perform a missed access of a host-resident register if the inline TLB has the
    /// two pages of its operand, and continue at `release`. RSI holds the linear
    /// address, also in the code behind this one.
    fn emit_resident_access_in_two_pages(
        &mut self,
        access: &VectorMemAccess,
        release: usize,
    ) -> Result<(), LowerError> {
        let Some(VectorOperand::Register { resident }) = self.inline_vector_operand(access) else {
            return Ok(());
        };
        // An aligned operand is in one page.
        if access.alignment > 1 || !matches!(access.size, 16 | 32) {
            return Ok(());
        }
        let (rax, rsi, rdi) = (PhysReg::Rax, PhysReg::Rsi, PhysReg::Rdi);
        if access.is_load {
            self.emit_two_pages(true, access.size);
            let missing = self.emit_short_jump(0x75); // jnz
            self.emit_load_state_ptr_rdi();
            self.emit_resident_vector_access(access, resident);
            self.emit_jump_back(&[0xE9], release)?; // jmp
            self.patch_short_jump(missing);
            return Ok(());
        }
        self.emit_load_state_ptr_rdi();
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rr(rax, rsi, OpWidth::W64);
        emitter.emit_lea(rsi, rdi, X86_GUEST_VECTOR_SCRATCH_OFFSET);
        self.emit_resident_vector_access(access, resident);
        X86Emitter::new(&mut self.code).emit_mov_rr(rsi, rax, OpWidth::W64);
        self.emit_two_pages(false, access.size);
        self.emit_jump_back(&[0x0F, 0x84], release) // jz
    }

    /// Transfer `[RSI]` directly from or to a host-resident register. RDI
    /// holds the state pointer.
    fn emit_resident_vector_access(&mut self, access: &VectorMemAccess, resident: u32) {
        if access.size > resident {
            self.emit_split_vector_access(access, resident);
        } else {
            self.emit_resident_vector_move(access, resident, PhysReg::Rsi);
        }
        if access.is_load && access.zero_upper {
            let slot = X86_GUEST_ZMM_OFFSET + i32::from(access.index) * 64;
            let written = resident.max(access.size) as i32;
            self.emit_clear_state_words(slot + written, slot + 64);
        }
    }

    /// Transfer at most `resident` bytes between `[base]` and a register. This
    /// does not clear the part of a loaded register that is in the state.
    pub(super) fn emit_resident_vector_move(
        &mut self,
        access: &VectorMemAccess,
        resident: u32,
        base: PhysReg,
    ) {
        let store = !access.is_load;
        if access.size < 16 {
            self.emit_low_element_store(access.index, access.size, base);
            return;
        }
        let width = vector_width(access.size);
        let register = vector_register(access.index, width);
        // A legacy load keeps the register above bit 127, which the VEX form
        // clears.
        let merges = access.is_load && !access.zero_upper && access.size < resident;
        if self.sse_xmm16_vector_state || merges {
            self.emit_sse2_unaligned_xmm_mem(register, base, 0, DispSize::Auto, store);
        } else {
            self.emit_vex_unaligned_vector_mem(register, base, 0, width, store);
        }
    }

    /// `MOVD` or `MOVQ` from register `index` to `[base]`.
    fn emit_low_element_store(&mut self, index: u8, size: u32, base: PhysReg) {
        let register = PhysReg::Xmm(index);
        let (extension, base_extension) = (register.vec_ext(), base.vec_ext());
        let opcode = if size == 4 { 0x7E } else { 0xD6 };
        let mut emitter = X86Emitter::new(&mut self.code);
        if self.sse_xmm16_vector_state {
            emitter.code.emit_u8(0x66);
            if extension | base_extension != 0 {
                emitter
                    .code
                    .emit_u8(0x40 | (extension << 2) | base_extension);
            }
            emitter.code.emit_u8(0x0F);
        } else {
            emitter.emit_vex_prefix(
                X86VecMap::Map0F,
                X86SsePrefix::OpSize,
                VecWidth::V128,
                false,
                extension,
                0,
                base_extension,
                0,
            );
        }
        emitter.code.emit_u8(opcode);
        emitter.emit_modrm_mem_disp(register, base, 0, DispSize::Auto);
    }

    /// Transfer 32 or 64 bytes between `[RSI]` and a register of which the first
    /// `resident` bytes are in a host register. RDI holds the state pointer.
    fn emit_split_vector_access(&mut self, access: &VectorMemAccess, resident: u32) {
        let (rsi, rdi) = (PhysReg::Rsi, PhysReg::Rdi);
        let slot = X86_GUEST_ZMM_OFFSET + i32::from(access.index) * 64;
        let upper_parts = (resident as i32..access.size as i32).step_by(resident as usize);
        if access.is_load {
            for part in upper_parts {
                self.emit_full_register_move(access.index, rsi, part, false);
                self.emit_full_register_move(access.index, rdi, slot + part, true);
            }
            self.emit_full_register_move(access.index, rsi, 0, false);
        } else {
            self.emit_full_register_move(access.index, rsi, 0, true);
            let free = self.free_vector();
            self.emit_borrowed_vector(free, true);
            let copy = free.unwrap_or(0);
            for part in upper_parts {
                self.emit_full_register_move(copy, rdi, slot + part, false);
                self.emit_full_register_move(copy, rsi, part, true);
            }
            self.emit_borrowed_vector(free, false);
        }
    }

    /// Copy between `[base + displacement]` and all resident bytes of host
    /// register `index`.
    fn emit_full_register_move(
        &mut self,
        index: u8,
        base: PhysReg,
        displacement: i32,
        store: bool,
    ) {
        if self.avx_ymm16_vector_state {
            let (register, width) = (PhysReg::Ymm(index), VecWidth::V256);
            self.emit_vex_unaligned_vector_mem(register, base, displacement, width, store);
        } else {
            let register = PhysReg::Xmm(index);
            self.emit_sse2_unaligned_xmm_mem(register, base, displacement, DispSize::Auto, store);
        }
    }

    /// Copy between `[RSI]` and the state slot at `offset`. RDI holds the state
    /// pointer; RAX is free.
    fn emit_slot_vector_access(&mut self, access: &VectorMemAccess, offset: i32) {
        let (rax, rsi, rdi) = (PhysReg::Rax, PhysReg::Rsi, PhysReg::Rdi);
        let scratch = u32::from(access.index) == X86_JIT_VECTOR_SCRATCH_INDEX;
        let published = scratch && access.preserve_vectors && access.publish;
        if published {
            self.emit_vector_register_state(rdi, true);
        }

        let (source, destination) = if access.is_load {
            ((rsi, 0), (rdi, offset))
        } else {
            ((rdi, offset), (rsi, 0))
        };
        let size = access.size as i32;
        match access.size {
            1 | 2 | 4 | 8 => {
                let width = match access.size {
                    1 => OpWidth::W8,
                    2 => OpWidth::W16,
                    4 => OpWidth::W32,
                    _ => OpWidth::W64,
                };
                let mut emitter = X86Emitter::new(&mut self.code);
                match width {
                    OpWidth::W8 | OpWidth::W16 => emitter.emit_movzx_rm_disp(
                        rax,
                        source.0,
                        source.1,
                        DispSize::Auto,
                        width,
                        OpWidth::W32,
                    ),
                    _ => emitter.emit_mov_rm(rax, source.0, source.1, width),
                }
                // The value is zero-extended in RAX, so a clearing load writes
                // the complete first word.
                let stored = if access.is_load && access.zero_upper {
                    OpWidth::W64
                } else {
                    width
                };
                emitter.emit_mov_mr(destination.0, destination.1, rax, stored);
            }
            _ => {
                let resident = access.preserve_vectors;
                let avx = resident && self.avx_ymm16_vector_state;
                let piece = if avx && access.size >= 32 { 32 } else { 16 };
                // Without a guest value in the host, every register is free.
                let free = if resident {
                    self.free_vector()
                } else {
                    Some(0)
                };
                let copy = free.unwrap_or(0);
                if !published {
                    self.emit_borrowed_vector(free, true);
                }
                for start in (0..size).step_by(piece) {
                    for ((base, displacement), store) in [(source, false), (destination, true)] {
                        let displacement = displacement + start;
                        if avx {
                            let width = vector_width(piece as u32);
                            self.emit_vex_unaligned_vector_mem(
                                vector_register(copy, width),
                                base,
                                displacement,
                                width,
                                store,
                            );
                        } else {
                            self.emit_sse2_unaligned_xmm_mem(
                                PhysReg::Xmm(copy),
                                base,
                                displacement,
                                DispSize::Auto,
                                store,
                            );
                        }
                    }
                }
                self.emit_borrowed_vector(free, false);
            }
        }
        if access.is_load && access.zero_upper {
            self.emit_clear_state_words(offset + size.max(8), offset + 64);
        }
    }

    /// Host vector register without a guest value.
    fn free_vector(&self) -> Option<u8> {
        let unused = self.unused_vector_registers();
        unused.checked_ilog2().map(|register| register as u8)
    }

    /// Without a `free` register, save or restore guest vector register 0
    /// through its own state slot. While the register is in the host, the slot
    /// may change to its current value.
    fn emit_borrowed_vector(&mut self, free: Option<u8>, store: bool) {
        if free.is_none() {
            self.emit_full_register_move(0, PhysReg::Rdi, X86_GUEST_ZMM_OFFSET, store);
        }
    }

    /// Clear the state words in `[start, end)`. RDI holds the state pointer.
    pub(super) fn emit_clear_state_words(&mut self, start: i32, end: i32) {
        for offset in (start..end).step_by(8) {
            self.code.emit_bytes(&[0x48, 0xC7, 0x87]); // mov qword [rdi+disp32], 0
            self.code.emit_i32(offset);
            self.code.emit_u32(0);
        }
    }
}

fn vector_width(size: u32) -> VecWidth {
    if size == 32 {
        VecWidth::V256
    } else {
        VecWidth::V128
    }
}

fn vector_register(index: u8, width: VecWidth) -> PhysReg {
    if width == VecWidth::V256 {
        PhysReg::Ymm(index)
    } else {
        PhysReg::Xmm(index)
    }
}
