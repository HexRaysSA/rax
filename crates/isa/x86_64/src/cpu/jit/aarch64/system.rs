//! System state that native code reads or changes.

use rax_model_x86_64::system::flags::{X86CliEffect, X86CliState, evaluate_x86_cli};
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::abi::aarch64::x86_guest::{X86A64ExtState, X86A64SetAlignmentCheck};

use super::context::{NativeContext, running};
use crate::cpu::X86_64Vcpu;
use crate::flags;

const CR4_FSGSBASE: u64 = 1 << 16;

const _: X86A64SetAlignmentCheck = rax_x86_a64_set_alignment_check;

/// Implements [`X86A64SetAlignmentCheck`].
///
/// # Safety
///
/// `state` is the register state in the [`NativeContext`] of a region that this
/// thread is running.
pub(super) unsafe extern "C" fn rax_x86_a64_set_alignment_check(
    state: *mut Aarch64GuestRegs,
    value: u64,
) -> u64 {
    const AC: u64 = flags::bits::AC;
    // SAFETY: see the function contract.
    let (cpu, context) = unsafe { running(state) };
    // The vCPU has the other flags from the last interpreter call.
    for rflags in [&mut cpu.regs.rflags, &mut context.regs.x86_flags_shadow] {
        *rflags = if value != 0 {
            *rflags | AC
        } else {
            *rflags & !AC
        };
    }
    cpu.jit_refresh_fast_tlb(context);
    0
}

impl X86_64Vcpu {
    /// `RIGHT_*` bits for the current mode.
    fn jit_rights(&self) -> u64 {
        const IOPL_MASK: u64 = flags::bits::IOPL_MASK;
        let sregs = &self.sregs;
        let cpl = self.cpl();
        let cli = evaluate_x86_cli(X86CliState {
            cr0: sregs.cr0,
            cr4: sregs.cr4,
            rflags: self.regs.rflags,
            cpl,
        });
        [
            (
                cli == Ok(X86CliEffect::ClearIf),
                X86A64ExtState::RIGHT_INTERRUPT_FLAG,
            ),
            (cpl == 0, X86A64ExtState::RIGHT_READ_CONTROL),
            (sregs.cs.l && cpl == 0, X86A64ExtState::RIGHT_SWAPGS),
            (
                sregs.cr4 & CR4_FSGSBASE != 0,
                X86A64ExtState::RIGHT_FSGSBASE,
            ),
            (cpl == 0, X86A64ExtState::RIGHT_ALIGNMENT_CHECK),
            (
                !self.in_virtual_8086_mode() || self.regs.rflags & IOPL_MASK == IOPL_MASK,
                X86A64ExtState::RIGHT_STACK_FLAGS,
            ),
        ]
        .into_iter()
        .filter_map(|(granted, right)| granted.then_some(right))
        .fold(0, |rights, right| rights | right)
    }

    pub(super) fn jit_export_system(&self, context: &mut NativeContext) {
        let NativeContext { regs, ext, .. } = context;
        let sregs = &self.sregs;
        regs.x86_flags_shadow = self.regs.rflags;
        regs.x86_fs_base = sregs.fs.base;
        regs.x86_gs_base = sregs.gs.base;
        ext.kernel_gs_base = self.kernel_gs_base;
        ext.rights = self.jit_rights();
        ext.cr0 = sregs.cr0;
        ext.cr2 = sregs.cr2;
        ext.cr3 = sregs.cr3;
        ext.cr4 = sregs.cr4;
        // Every system call comes here, and `map` would call a function for each
        // element.
        ext.selectors = [
            sregs.es.selector,
            sregs.cs.selector,
            sregs.ss.selector,
            sregs.ds.selector,
            sregs.fs.selector,
            sregs.gs.selector,
        ];
        // The count increases, so it does not reach a past value again.
        ext.interrupt_shadow = if self.interrupt_inhibit {
            self.insn_count
        } else {
            self.insn_count.wrapping_sub(2)
        };
    }

    /// Reverse of [`Self::jit_export_system`] for what native code changes
    /// besides RFLAGS.
    pub(super) fn jit_import_system(&mut self, context: &NativeContext) {
        let NativeContext { regs, ext, .. } = context;
        self.sregs.fs.base = regs.x86_fs_base;
        self.sregs.gs.base = regs.x86_gs_base;
        self.kernel_gs_base = ext.kernel_gs_base;
        self.interrupt_inhibit = ext.interrupt_shadow == regs.x[27];
    }
}
