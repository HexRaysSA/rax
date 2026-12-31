//! Masked and compressed stores from the transfer slot on a hit in the inline
//! TLB.
//!
//! Such a store writes no byte of an unselected element, because another
//! processor can change it at the same time.

use super::super::X86_64Lowerer;
use crate::{LowerError, X86_GUEST_K_OFFSET, X86_GUEST_VECTOR_SCRATCH_OFFSET};
use rax_smir::abi::x86_64::{
    X86_JIT_VECTOR_CHECKED_SCRATCH_BASE, X86_JIT_VECTOR_COMPRESSED_SCRATCH_BASE,
    X86_JIT_VECTOR_MASKED_SCRATCH_BASE, X86_JIT_VECTOR_MASKED_WORD_SCRATCH_BASE,
    X86_JIT_VECTOR_MASKED_WORD_SCRATCH_LAST,
};

/// Meaning of a tag of the vector store helper above the transfer slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MaskedStore {
    /// Bytes per element.
    element: u32,
    /// Opmask register.
    mask: u8,
    /// The opmask selects the number of elements instead of their positions.
    compressed: bool,
}

impl MaskedStore {
    pub(super) fn from_tag(tag: u32) -> Option<Self> {
        if (X86_JIT_VECTOR_MASKED_WORD_SCRATCH_BASE + 1..=X86_JIT_VECTOR_MASKED_WORD_SCRATCH_LAST)
            .contains(&tag)
        {
            return Some(Self {
                element: 2,
                mask: (tag - X86_JIT_VECTOR_MASKED_WORD_SCRATCH_BASE) as u8,
                compressed: false,
            });
        }
        let (base, compressed) = match tag {
            X86_JIT_VECTOR_CHECKED_SCRATCH_BASE.. => (X86_JIT_VECTOR_CHECKED_SCRATCH_BASE, false),
            X86_JIT_VECTOR_COMPRESSED_SCRATCH_BASE.. => {
                (X86_JIT_VECTOR_COMPRESSED_SCRATCH_BASE, true)
            }
            X86_JIT_VECTOR_MASKED_SCRATCH_BASE.. => (X86_JIT_VECTOR_MASKED_SCRATCH_BASE, false),
            _ => return None,
        };
        let selector = tag - base;
        (selector < 32 && selector % 8 != 0).then_some(Self {
            element: 1 << (selector / 8),
            mask: (selector % 8) as u8,
            compressed,
        })
    }
}

/// Opcodes of a load to RDX, with zeros above the element, and of a store of as
/// many bytes from it.
fn element_copy(bytes: u32) -> (&'static [u8], &'static [u8]) {
    match bytes {
        1 => (&[0x0F, 0xB6], &[0x88]),       // movzx edx, byte; mov byte, dl
        2 => (&[0x0F, 0xB7], &[0x66, 0x89]), // movzx edx, word; mov word, dx
        4 => (&[0x8B], &[0x89]),             // mov edx, dword; mov dword, edx
        _ => (&[0x48, 0x8B], &[0x48, 0x89]), // mov rdx, qword; mov qword, rdx
    }
}

impl X86_64Lowerer {
    /// Write the selected elements of the transfer slot to `[RSI]`. RDI holds
    /// the state pointer. RAX and the status flags are free.
    pub(super) fn emit_masked_store(
        &mut self,
        store: MaskedStore,
        size: u32,
    ) -> Result<(), LowerError> {
        // Only AVX2 has a store of selected elements that is no streaming store.
        if store.element >= 4 && !store.compressed && Self::split_blocks_use_ymm() {
            self.code.emit_bytes(&[0x48, 0x89, 0xF8]); // mov rax, rdi
            return self.emit_selected_lanes(store.element, store.mask, size);
        }
        self.code.emit_bytes(&[0x51, 0x52]); // push rcx; push rdx
        self.emit_load_selection(store, size);
        let mut done = Vec::new();
        if !store.compressed {
            self.code.emit_bytes(&[0x48, 0x85, 0xC0]); // test rax, rax
            done.push(self.emit_long_jump(&[0x0F, 0x84])); // jz done
            // The lowest elements up to some element need no loop. Compilers and
            // libraries select the end of a buffer in this way.
            self.code.emit_bytes(&[0x48, 0x8D, 0x48, 0x01]); // lea rcx, [rax+1]
            self.code.emit_bytes(&[0x48, 0x85, 0xC1]); // test rcx, rax
            let prefix = self.emit_long_jump(&[0x0F, 0x84]); // jz prefix
            self.emit_single_stores(store.element);
            done.push(self.emit_long_jump(&[0xE9])); // jmp done
            self.patch_rel32_to_current(prefix)?;
        }
        self.code.emit_bytes(&[0xF3, 0x48, 0x0F, 0xB8, 0xC0]); // popcnt rax, rax
        self.emit_prefix_store(store.element, size)?;
        for jump in done {
            self.patch_rel32_to_current(jump)?;
        }
        self.code.emit_bytes(&[0x5A, 0x59]); // pop rdx; pop rcx
        Ok(())
    }

    /// Emit a jump with a 32-bit displacement and return the position of the
    /// displacement.
    fn emit_long_jump(&mut self, opcode: &[u8]) -> usize {
        self.code.emit_bytes(opcode);
        let displacement = self.code.position();
        self.code.emit_u32(0);
        displacement
    }

    /// Load the opmask bits of the elements into RAX.
    fn emit_load_selection(&mut self, store: MaskedStore, size: u32) {
        let lanes = size / store.element;
        let load: &[u8] = match lanes {
            64 => &[0x48, 0x8B, 0x87], // mov rax, [rdi+disp32]
            32 => &[0x8B, 0x87],       // mov eax, [rdi+disp32]
            16 => &[0x0F, 0xB7, 0x87], // movzx eax, word [rdi+disp32]
            _ => &[0x0F, 0xB6, 0x87],  // movzx eax, byte [rdi+disp32]
        };
        self.code.emit_bytes(load);
        self.code
            .emit_i32(X86_GUEST_K_OFFSET + i32::from(store.mask) * 8);
        if lanes < 8 {
            self.code.emit_bytes(&[0x83, 0xE0, (1 << lanes) - 1]); // and eax, imm8
        }
    }

    /// Store the element of every bit in RAX, which is not zero.
    pub(super) fn emit_single_stores(&mut self, element: u32) {
        let start = self.code.position();
        self.code.emit_bytes(&[0x48, 0x0F, 0xBC, 0xC8]); // bsf rcx, rax
        let (load, store) = element_copy(element);
        let scale = (element.trailing_zeros() as u8) << 6;
        self.code.emit_bytes(load);
        self.code.emit_bytes(&[0x94, scale | 0x0F]); // [rdi+rcx*element+disp32]
        self.code.emit_i32(X86_GUEST_VECTOR_SCRATCH_OFFSET);
        self.code.emit_bytes(store);
        self.code.emit_bytes(&[0x14, scale | 0x0E]); // [rsi+rcx*element]
        self.code.emit_bytes(&[0x48, 0x8D, 0x50, 0xFF]); // lea rdx, [rax-1]
        self.code.emit_bytes(&[0x48, 0x21, 0xD0]); // and rax, rdx
        let distance = start as i64 - (self.code.position() as i64 + 2);
        self.code.emit_bytes(&[0x75, distance as i8 as u8]); // jnz start
    }

    /// Store the lowest elements, whose number is in RAX.
    pub(super) fn emit_prefix_store(&mut self, element: u32, size: u32) -> Result<(), LowerError> {
        if element > 1 {
            let count = element.trailing_zeros() as u8;
            self.code.emit_bytes(&[0xC1, 0xE0, count]); // shl eax, count
        }
        self.code.emit_bytes(&[0x31, 0xC9]); // xor ecx, ecx
        let mut piece = size;
        while piece >= element {
            self.code.emit_bytes(&[0xA8, piece as u8]); // test al, piece
            let skip = self.emit_long_jump(&[0x0F, 0x84]); // jz next
            for offset in (0..piece).step_by(8) {
                self.emit_piece_copy(piece.min(8), offset);
            }
            if piece > element {
                self.code.emit_bytes(&[0x83, 0xC1, piece as u8]); // add ecx, piece
            }
            self.patch_rel32_to_current(skip)?;
            piece /= 2;
        }
        Ok(())
    }

    /// Copy 1, 2, 4 or 8 bytes at `offset` plus RCX from the transfer slot to
    /// `[RSI]` through RDX.
    fn emit_piece_copy(&mut self, bytes: u32, offset: u32) {
        let (load, store) = element_copy(bytes);
        self.code.emit_bytes(load);
        self.code.emit_bytes(&[0x94, 0x0F]); // [rdi+rcx+disp32]
        self.code
            .emit_i32(X86_GUEST_VECTOR_SCRATCH_OFFSET + offset as i32);
        self.code.emit_bytes(store);
        self.code.emit_bytes(&[0x54, 0x0E, offset as u8]); // [rsi+rcx+disp8]
    }
}
