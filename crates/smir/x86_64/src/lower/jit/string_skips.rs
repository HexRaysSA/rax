//! REPE and REPNE CMPS and SCAS in blocks of 16 bytes.
//!
//! A comparison ends with an element that is different or equal. The elements in front
//! of it only advance the registers, so SSE2 comparisons find it, and the host executes
//! the instruction without a prefix for this element, which sets the flags. The search
//! ends at the last element of the count or of the page of an operand. If the string
//! goes on behind it, the helper continues with the registers of the next element.
//!
//! The host instruction with the prefix compares strings of at most [`CHUNK`] bytes. It
//! also compares longer ones if another CPU of the guest can notice the order of the
//! reads, see `GuestRegs::reads_in_order`: the parts of a block that lies in two cache
//! lines have no order.

use super::super::{X86_64Lowerer, X86Cond, X86Emitter};
use super::fast_tlb::{FastTlbAddr, NarrowOffset};
use super::string_operand::{
    DESTINATION, Direction, HostString, RDI, RSI, SAVED_RAX, SAVED_RDI, SAVED_RSI,
};
use crate::regalloc::PhysReg;
use crate::{
    LowerError, X86_GUEST_READ_TLB_OFFSET, X86_GUEST_READS_IN_ORDER_OFFSET, X86_STATE_PTR_AT_RBP,
};
use rax_smir::ir::ops::{X86RepMode, X86StringKind};
use rax_smir::ir::types::{MemWidth, OpWidth};

/// Bytes of a block.
const CHUNK: u8 = 16;

// Slots of the frame of the probe behind `DESTINATION`, which keeps the host address of
// the first element.
/// Bytes up to the end of a page, and later those in front of the last element.
const BYTES: i32 = DESTINATION + 8;
const SAVED_RDX: i32 = BYTES + 8;
const SAVED_RCX: i32 = SAVED_RDX + 8;
const SAVED_VECTORS: i32 = SAVED_RCX + 8;
/// Bytes of all slots from `DESTINATION` on.
pub(super) const SLOT_BYTES: u8 = (SAVED_VECTORS + 32 - DESTINATION) as u8;

impl HostString {
    /// Whether [`X86_64Lowerer::emit_block_comparison`] has code for the string.
    pub(super) fn compares_blocks(self) -> bool {
        self.sets_flags() && self.is_repeated()
    }

    fn ends_at_equal_elements(self) -> bool {
        self.rep == X86RepMode::Repne
    }
}

impl X86_64Lowerer {
    /// Run a repeated comparison upwards inside the frame of the probe, and release the
    /// frame. The jumps leave with the frame and with all registers of the guest.
    pub(super) fn emit_block_comparison(
        &mut self,
        string: HostString,
        jumps: &mut Vec<usize>,
    ) -> Result<(), LowerError> {
        let (rax, rsi, rsp) = (PhysReg::Rax, PhysReg::Rsi, PhysReg::Rsp);
        let shift = string.size_shift();
        let destination = string
            .destination
            .ok_or_else(|| LowerError::UnsupportedOp {
                op: "comparison without a destination".to_string(),
            })?;
        self.emit_string_count(string, 0);
        self.code.emit_bytes(&[0x48, 0xFF, 0xC8]); // dec rax
        self.code.emit_bytes(&[0x48, 0x83, 0xF8, CHUNK >> shift]); // cmp rax, imm8
        let is_short = self.emit_short_jump(0x72); // jb
        self.code.emit_bytes(&[0x48, 0x8B, 0x7D]); // mov rdi, [rbp + state_ptr]
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8);
        self.code.emit_bytes(&[0x83, 0xBF]); // cmp dword [rdi + disp32], 0
        self.code.emit_i32(X86_GUEST_READS_IN_ORDER_OFFSET);
        self.code.emit_u8(0);
        let has_blocks = self.emit_jcc_placeholder(X86Cond::E);
        jumps.push(self.emit_string_count_limit(string, Direction::Upwards));
        self.patch_short_jump(is_short);
        self.emit_complete_string(string, Direction::Upwards, jumps)?;
        self.code.emit_u8(0xE9); // jmp
        let done = self.code.position();
        self.code.emit_u32(0);

        self.patch_rel32_to_current(has_blocks)?;
        self.emit_page_lookup(string, (RDI, destination), jumps);
        X86Emitter::new(&mut self.code).emit_mov_mr(rsp, DESTINATION, rsi, OpWidth::W64);
        if let Some(source) = string.source {
            X86Emitter::new(&mut self.code).emit_mov_mr(rsp, BYTES, rax, OpWidth::W64);
            self.emit_page_lookup(string, (RSI, source), jumps);
            let bytes = BYTES as u8;
            self.code.emit_bytes(&[0x48, 0x3B, 0x44, 0x24, bytes]); // cmp rax, [rsp + disp8]
            self.code.emit_bytes(&[0x48, 0x0F, 0x47, 0x44, 0x24, bytes]); // cmova rax, same
        }
        // The elements up to the end of the page or of the count, without the last one.
        self.code.emit_bytes(&[0xC1, 0xE8, shift]); // shr eax, shift
        self.emit_string_count(string, RDI);
        self.emit_minimum_of_rax_and_rdi();
        self.code.emit_bytes(&[0x48, 0xFF, 0xC8]); // dec rax
        self.code.emit_bytes(&[0x48, 0xC1, 0xE0, shift]); // shl rax, shift
        self.code.emit_bytes(&[0x48, 0x83, 0xF8, CHUNK]); // cmp rax, imm8
        jumps.push(self.emit_jcc_placeholder(X86Cond::L));
        self.emit_search_in_page(string)?;
        self.emit_last_comparison(string, jumps)?;
        self.patch_rel32_to_current(done)
    }

    /// Set RSI to the host address of the element that the register `index` addresses,
    /// and RAX to the number of bytes from there to the end of its page, or to the last
    /// 16-bit offset if that is closer.
    fn emit_page_lookup(
        &mut self,
        string: HostString,
        (index, address): (u8, FastTlbAddr),
        jumps: &mut Vec<usize>,
    ) {
        self.emit_load_state_ptr_rax();
        self.emit_fast_tlb_address(address, 0);
        let size = string.width.bytes() as i32;
        jumps.push(self.emit_tlb_lookup(X86_GUEST_READ_TLB_OFFSET, size, 1));
        // RAX is the page, and RDI points to the entry with the distance to the host.
        self.code.emit_bytes(&[0x48, 0x03, 0x47, 0x08]); // add rax, [rdi + 8]
        self.code.emit_bytes(&[0x48, 0x29, 0xF0]); // sub rax, rsi
        self.code.emit_bytes(&[0x48, 0x05]); // add rax, imm32
        self.code.emit_u32(0x1000);
        if string.index == Some(NarrowOffset::Bits16) {
            let slot = if index == RSI { SAVED_RSI } else { SAVED_RDI };
            self.code.emit_bytes(&[0x0F, 0xB7, 0x7C, 0x24, slot as u8]); // movzx edi, word
            self.code.emit_bytes(&[0x81, 0xF7]); // xor edi, imm32
            self.code.emit_u32(0xFFFF);
            self.emit_minimum_of_rax_and_rdi();
        }
    }

    fn emit_minimum_of_rax_and_rdi(&mut self) {
        self.code.emit_bytes(&[0x48, 0x39, 0xF8]); // cmp rax, rdi
        self.code.emit_bytes(&[0x48, 0x0F, 0x47, 0xC7]); // cmova rax, rdi
    }

    /// Advance the host addresses to the element that ends the string, or to the last
    /// one in the page. EAX has the number of bytes in front of the latter, which is at
    /// least that of a block, and the slot `DESTINATION` the first address in RDI.
    /// Turns the slots of the index registers into distances. Changes RAX, RCX and RDX
    /// after they have been saved.
    fn emit_search_in_page(&mut self, string: HostString) -> Result<(), LowerError> {
        let (rax, rcx, rdx, rdi, rsp) = (
            PhysReg::Rax,
            PhysReg::Rcx,
            PhysReg::Rdx,
            PhysReg::Rdi,
            PhysReg::Rsp,
        );
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_mr(rsp, BYTES, rax, OpWidth::W64);
        emitter.emit_mov_mr(rsp, SAVED_RDX, rdx, OpWidth::W64);
        emitter.emit_mov_mr(rsp, SAVED_RCX, rcx, OpWidth::W64);
        emitter.emit_mov_rm(rdi, rsp, DESTINATION, OpWidth::W64);
        self.emit_operand_distances(string);
        self.emit_saved_vectors(0x11); // movups m128, xmm
        if string.kind == X86StringKind::Scas {
            self.emit_accumulator_copies(string.width);
        }

        // RCX counts from the end of the complete blocks.
        self.code.emit_bytes(&[0x89, 0xC1]); // mov ecx, eax
        self.code.emit_bytes(&[0x83, 0xE1, CHUNK.wrapping_neg()]); // and ecx, imm8
        self.emit_advance_by_rcx(string);
        self.code.emit_bytes(&[0x48, 0xF7, 0xD9]); // neg rcx
        let next = self.code.position();
        self.emit_chunk_comparison(string);
        let found = self.emit_short_jump(0x75); // jne
        self.code.emit_bytes(&[0x48, 0x83, 0xC1, CHUNK]); // add rcx, imm8
        self.emit_jump_back(&[0x0F, 0x85], next)?; // jne

        // The last block overlaps the one in front of it.
        self.code.emit_bytes(&[0x8B, 0x4C, 0x24, BYTES as u8]); // mov ecx, [rsp + disp8]
        self.code.emit_bytes(&[0x83, 0xE1, CHUNK - 1]); // and ecx, imm8
        let at_the_end = self.emit_short_jump(0x74); // je
        self.code.emit_bytes(&[0x48, 0x83, 0xE9, CHUNK]); // sub rcx, imm8
        self.emit_chunk_comparison(string);
        let found_in_rest = self.emit_short_jump(0x75); // jne
        self.code.emit_bytes(&[0xB8]); // mov eax, imm32
        self.code.emit_u32(CHUNK.into());
        let not_found = self.emit_short_jump(0xEB); // jmp
        self.patch_short_jump(found);
        self.patch_short_jump(found_in_rest);
        self.code.emit_bytes(&[0x0F, 0xBC, 0xC0]); // bsf eax, eax
        if string.width == MemWidth::B8 {
            // The comparison of two halves has found the second one.
            self.code.emit_bytes(&[0x83, 0xE0, 0xF8]); // and eax, -8
        }
        self.patch_short_jump(not_found);
        self.code.emit_bytes(&[0x48, 0x01, 0xC1]); // add rcx, rax
        self.patch_short_jump(at_the_end);
        self.emit_advance_by_rcx(string);
        self.emit_saved_vectors(0x10); // movups xmm, m128
        Ok(())
    }

    /// Store or load XMM0 and XMM1 with an opcode of the map 0F.
    fn emit_saved_vectors(&mut self, opcode: u8) {
        let slot = SAVED_VECTORS as u8;
        self.code.emit_bytes(&[0x0F, opcode, 0x44, 0x24, slot]);
        self.code.emit_bytes(&[0x0F, opcode, 0x4C, 0x24, slot + 16]);
    }

    /// Fill XMM0 with copies of the accumulator.
    fn emit_accumulator_copies(&mut self, width: MemWidth) {
        // movq xmm0, [rsp + disp8]
        self.code
            .emit_bytes(&[0xF3, 0x0F, 0x7E, 0x44, 0x24, SAVED_RAX as u8]);
        if width == MemWidth::B1 {
            self.code.emit_bytes(&[0x66, 0x0F, 0x60, 0xC0]); // punpcklbw xmm0, xmm0
        }
        match width {
            MemWidth::B1 | MemWidth::B2 => {
                // pshuflw xmm0, xmm0, 0
                self.code.emit_bytes(&[0xF2, 0x0F, 0x70, 0xC0, 0x00]);
            }
            MemWidth::B4 => {
                // pshufd xmm0, xmm0, 0
                self.code.emit_bytes(&[0x66, 0x0F, 0x70, 0xC0, 0x00]);
            }
            _ => {}
        }
        self.code.emit_bytes(&[0x66, 0x0F, 0x6C, 0xC0]); // punpcklqdq xmm0, xmm0
    }

    /// Add RCX to the host addresses of the operands.
    fn emit_advance_by_rcx(&mut self, string: HostString) {
        if string.source.is_some() {
            self.code.emit_bytes(&[0x48, 0x01, 0xCE]); // add rsi, rcx
        }
        self.code.emit_bytes(&[0x48, 0x01, 0xCF]); // add rdi, rcx
    }

    /// Set EAX to a mask of the bytes at `rsi + rcx` and `rdi + rcx` whose elements end
    /// the string, and ZF if there are none. SCAS has its copies of the accumulator in
    /// XMM0. With elements of eight bytes, the mask can have half of an element.
    /// Changes RDX and the vectors.
    fn emit_chunk_comparison(&mut self, string: HostString) {
        if string.source.is_some() {
            self.code.emit_bytes(&[0xF3, 0x0F, 0x6F, 0x04, 0x0E]); // movdqu xmm0, [rsi + rcx]
        }
        self.code.emit_bytes(&[0xF3, 0x0F, 0x6F, 0x0C, 0x0F]); // movdqu xmm1, [rdi + rcx]
        // SSE2 has no comparison of eight bytes.
        let pcmpeq = 0x74 + string.size_shift().min(2);
        self.code.emit_bytes(&[0x66, 0x0F, pcmpeq, 0xC8]); // pcmpeq xmm1, xmm0
        self.code.emit_bytes(&[0x66, 0x0F, 0xD7, 0xC1]); // pmovmskb eax, xmm1
        if !string.ends_at_equal_elements() {
            self.code.emit_u8(0x35); // xor eax, imm32
            self.code.emit_u32(0xFFFF);
        } else if string.width == MemWidth::B8 {
            self.code.emit_bytes(&[0x89, 0xC2]); // mov edx, eax
            self.code.emit_bytes(&[0xC1, 0xEA, 0x04]); // shr edx, 4
            self.code.emit_bytes(&[0x21, 0xD0]); // and eax, edx
            self.code.emit_u8(0x25); // and eax, imm32
            self.code.emit_u32(0x0F0F);
        } else {
            self.code.emit_bytes(&[0x85, 0xC0]); // test eax, eax
        }
    }

    /// Compare the elements at the host addresses in RSI and RDI, and set the registers
    /// behind them. Release the frame if the string ends. Otherwise, the last jump
    /// leaves with the frame. The slots of the index registers have the distances from
    /// the host addresses to them.
    fn emit_last_comparison(
        &mut self,
        string: HostString,
        jumps: &mut Vec<usize>,
    ) -> Result<(), LowerError> {
        let (rax, rdx, rdi, rsp) = (PhysReg::Rax, PhysReg::Rdx, PhysReg::Rdi, PhysReg::Rsp);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rr(rax, rdi, OpWidth::W64);
        emitter.emit_mov_rm(rdx, rsp, SAVED_RCX, OpWidth::W64);
        // sub rax, [rsp + disp8]
        self.code
            .emit_bytes(&[0x48, 0x2B, 0x44, 0x24, DESTINATION as u8]);
        self.code.emit_bytes(&[0xC1, 0xE8, string.size_shift()]); // shr eax, shift
        self.code.emit_bytes(&[0xFF, 0xC0]); // inc eax
        // RDX becomes the register of the guest, and RCX the number of elements left.
        match string.count {
            None => {
                self.code.emit_bytes(&[0x48, 0x29, 0xC2]); // sub rdx, rax
                self.code.emit_bytes(&[0x48, 0x89, 0xD1]); // mov rcx, rdx
            }
            Some(NarrowOffset::Bits32) => {
                self.code.emit_bytes(&[0x29, 0xC2]); // sub edx, eax
                self.code.emit_bytes(&[0x89, 0xD1]); // mov ecx, edx
            }
            Some(NarrowOffset::Bits16) => {
                self.code.emit_bytes(&[0x66, 0x29, 0xC2]); // sub dx, ax
                self.code.emit_bytes(&[0x0F, 0xB7, 0xCA]); // movzx ecx, dx
            }
        }
        let mut emitter = X86Emitter::new(&mut self.code);
        if string.kind == X86StringKind::Scas {
            emitter.emit_mov_rm(rax, rsp, SAVED_RAX, OpWidth::W64);
        }
        emitter.emit_x86_string(string.kind, X86RepMode::None, string.width, OpWidth::W64)?;
        let is_last = self.emit_short_jump(0xE3); // jrcxz
        let opcode = if string.ends_at_equal_elements() {
            0x74 // je
        } else {
            0x75 // jne
        };
        let ends = self.emit_short_jump(opcode);

        for (register, slot, operand) in [
            (RDI, SAVED_RDI, string.destination),
            (RSI, SAVED_RSI, string.source),
        ] {
            if operand.is_some() {
                // add register, [rsp + disp8]; mov [rsp + disp8], register
                if string.index != Some(NarrowOffset::Bits32) {
                    self.code.emit_u8(0x48); // REX.W
                }
                let operands = [register << 3 | 0x44, 0x24, slot as u8];
                self.code.emit_u8(0x03);
                self.code.emit_bytes(&operands);
                self.code.emit_bytes(&[0x48, 0x89]);
                self.code.emit_bytes(&operands);
            }
        }
        self.emit_counted_registers();
        self.code.emit_u8(0xE9); // jmp
        jumps.push(self.code.position());
        self.code.emit_u32(0);

        self.patch_short_jump(is_last);
        self.patch_short_jump(ends);
        self.emit_counted_registers();
        X86Emitter::new(&mut self.code).emit_lea(rsp, rsp, SAVED_RDI);
        // RCX is complete.
        let counted = HostString {
            count: None,
            ..string
        };
        self.emit_released_string(counted, SLOT_BYTES);
        Ok(())
    }

    /// Move the count of the guest from RDX to RCX, and load RDX of the guest.
    fn emit_counted_registers(&mut self) {
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rr(PhysReg::Rcx, PhysReg::Rdx, OpWidth::W64);
        emitter.emit_mov_rm(PhysReg::Rdx, PhysReg::Rsp, SAVED_RDX, OpWidth::W64);
    }
}
