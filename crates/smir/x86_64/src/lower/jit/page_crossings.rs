//! Vector operands that start in one page and end in the next one.
//!
//! A probe looks at one page, so such an operand misses even if the inline TLB has
//! both pages. A loop over vectors without alignment does that once for each page
//! that it walks, and its helper call moves the complete vector state twice. The
//! code of a miss therefore looks for both pages before it calls the helper. This
//! happens under the conditions under which a hit uses one page.
//!
//! An operand of a load is in one piece if the pages follow each other in the
//! host. Otherwise the end of the first page and the start of the second one are
//! put together in the slot of the state that the helper uses as well. A store
//! writes that slot first, see [`X86Emitter::emit_store_to_two_pages`].

use super::super::{X86_64Lowerer, X86Emitter};
use super::shared::SharedCode;
use crate::regalloc::PhysReg;
use crate::{
    X86_GUEST_READ_TLB_OFFSET, X86_GUEST_VECTOR_SCRATCH_OFFSET, X86_GUEST_WRITE_TLB_OFFSET,
    X86_STATE_PTR_AT_RBP,
};
use rax_smir::ir::ops::X86AluEncoding;
use rax_smir::ir::types::{DispSize, OpWidth};

/// Offset of the distance to the host address in an entry of the inline TLB.
const DISTANCE: i32 = 8;
const PAGE_MASK: i64 = -0x1000;

const RAX: PhysReg = PhysReg::Rax;
const RCX: PhysReg = PhysReg::Rcx;
const RDX: PhysReg = PhysReg::Rdx;
const RSI: PhysReg = PhysReg::Rsi;
const RDI: PhysReg = PhysReg::Rdi;

impl X86_64Lowerer {
    /// Look for both pages of the operand of `size` bytes at the linear address in
    /// RSI. RAX, RDI and the flags are free. Returns false without any code for an
    /// operand of another size.
    ///
    /// ZF is clear behind this code if a page is missing, and RSI is the same. If ZF
    /// is set, RSI has the address of the operand of a load. A store is complete then,
    /// with the operand from the slot of the state, and RSI is undefined.
    pub(super) fn emit_two_pages(&mut self, is_load: bool, size: u32) -> bool {
        let has_form = matches!(size, 16 | 32) && self.shared_code.is_some();
        if has_form {
            self.emit_shared_call(SharedCode::OperandInTwoPages {
                is_load,
                size: size as u8,
            });
        }
        has_form
    }

    /// [`Self::emit_two_pages`], with a jump behind it if ZF is set. Returns the `rel8`
    /// field of this jump.
    pub(super) fn emit_operand_in_two_pages(&mut self, is_load: bool, size: u32) -> Option<usize> {
        self.emit_two_pages(is_load, size)
            .then(|| self.emit_short_jump(0x74)) // jz
    }

    /// Body of [`SharedCode::OperandInTwoPages`]. ZF is clear if a page is missing.
    pub(super) fn emit_two_pages_body(&mut self, is_load: bool, size: u8) {
        let (size, width) = (i32::from(size), OpWidth::W64);
        let table = if is_load {
            X86_GUEST_READ_TLB_OFFSET
        } else {
            X86_GUEST_WRITE_TLB_OFFSET
        };
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(RCX);
        emitter.emit_push(RDX);
        emitter.emit_mov_rm(RDI, PhysReg::Rbp, X86_STATE_PTR_AT_RBP, width);
        // Outside 64-bit mode, the operand continues at address 0 behind 4 GiB - 1.
        // 64-bit code can have given the table the page at 4 GiB.
        let wraps = (self.x86_mode32 || self.x86_mode16).then(|| {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(RAX, RSI, size - 1);
            emitter.emit_shr_ri(RAX, 32, width);
            self.emit_jump_if_missing()
        });

        // The first byte is in another page than the last one, or this page has no
        // entry.
        let missing = [(RCX, 0), (RDX, size - 1)].map(|(entry, offset)| {
            let (near, encoding) = (DispSize::Auto, X86AluEncoding::RegRm);
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(RAX, RSI, offset);
            emitter.emit_mov_rr(entry, RAX, OpWidth::W32);
            emitter.emit_shr_ri(entry, 8, OpWidth::W32);
            emitter.emit_and_ri(entry, 0x3FF0, OpWidth::W32);
            emitter.emit_alu_mem_disp(0x00, entry, RDI, table, near, width, encoding); // add
            emitter.emit_and_ri(RAX, PAGE_MASK, width);
            emitter.emit_alu_mem_disp(0x38, RAX, entry, 0, near, width, encoding); // cmp
            emitter.emit_mov_rm(entry, entry, DISTANCE, width);
            self.emit_jump_if_missing()
        });

        // RCX and RDX have the distances of the pages from the guest to the host, and
        // RAX has the guest address of the second page.
        let mut emitter = X86Emitter::new(&mut self.code);
        if is_load {
            emitter.emit_load_from_two_pages(size, RDI, X86_GUEST_VECTOR_SCRATCH_OFFSET);
        } else {
            emitter.emit_add_rr(RCX, RSI, width);
            emitter.emit_add_rr(RDX, RAX, width);
            emitter.emit_sub_rr(RAX, RSI, OpWidth::W32);
            emitter.emit_lea(RDI, RDI, X86_GUEST_VECTOR_SCRATCH_OFFSET);
            emitter.emit_store_to_two_pages(size);
        }
        emitter.emit_cmp_rr(RAX, RAX, OpWidth::W32);
        for field in missing.into_iter().chain(wraps) {
            self.patch_jump_to_current(field);
        }
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_pop(RDX);
        emitter.emit_pop(RCX);
    }

    /// JNE to the end of [`Self::emit_two_pages_body`]. Returns its `rel32` field.
    fn emit_jump_if_missing(&mut self) -> usize {
        self.code.emit_bytes(&[0x0F, 0x85]);
        let field = self.code.position();
        self.code.emit_u32(0);
        field
    }
}
