//! The inline TLB of native code, as the helpers that complete an access fill
//! it.

use super::vector::populate_inline_tlb;
use crate::cpu::X86_64Vcpu;
use crate::memory::AccessType;
use rax_smir::abi::x86_64::GuestRegs;

const PAGE_OFFSET: u64 = 0xFFF;

/// Which tables native code uses in this execution.
#[derive(Clone, Copy)]
pub(super) struct InlineTables {
    reads: bool,
    writes: bool,
}

impl InlineTables {
    pub(super) fn of(state: &GuestRegs) -> Self {
        Self {
            reads: state.has_read_tlb(),
            writes: state.has_write_tlb(),
        }
    }

    /// The tables of the native code that runs now, for a helper without its
    /// state.
    pub(super) fn active(vcpu: &X86_64Vcpu) -> Self {
        let (reads, writes) = vcpu.active_jit_fast_tlb_flags();
        Self { reads, writes }
    }

    /// Enter the first and the last page of an operand, so that native code runs
    /// the next instruction itself. The operand is in plain RAM.
    pub(super) fn fill(self, vcpu: &mut X86_64Vcpu, start: u64, len: usize, access: AccessType) {
        let has_table = match access {
            AccessType::Write => self.writes,
            _ => self.reads,
        };
        if !has_table || len == 0 {
            return;
        }
        let last = start.wrapping_add(len as u64 - 1);
        populate_inline_tlb(vcpu, start, 1, access);
        if last & !PAGE_OFFSET != start & !PAGE_OFFSET {
            populate_inline_tlb(vcpu, last, 1, access);
        }
    }
}
