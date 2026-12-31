//! System state that native code reads or changes.

use rax_model_x86_64::system::control_regs::CR4_UMIP;
use rax_model_x86_64::system::flags::{X86CliEffect, X86CliState, evaluate_x86_cli};
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::abi::aarch64::x86_guest::X86A64ExtState;

use super::context::NativeContext;
use crate::cpu::X86_64Vcpu;
use crate::execute::system;
use crate::flags;

const CR4_FSGSBASE: u64 = 1 << 16;

impl X86_64Vcpu {
    /// Take over RFLAGS.AC, which CLAC and STAC change without the runtime. The
    /// rights of an access and the translation tables that it fills depend on it.
    /// The vCPU has the other flags from the last interpreter call.
    #[inline(always)]
    pub(super) fn jit_import_alignment_check(&mut self, regs: &Aarch64GuestRegs) {
        const AC: u64 = flags::bits::AC;
        if (self.regs.rflags ^ regs.x86_flags_shadow) & AC != 0 {
            self.regs.rflags ^= AC;
            self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
            self.mmu.select_jit_fast_tlb(&self.sregs, self.regs.rflags);
        }
    }

    /// `RIGHT_*` bits for the current mode with another CPL and other flags.
    pub(super) fn jit_rights(&self, cpl: u8, rflags: u64) -> u64 {
        const IOPL_MASK: u64 = flags::bits::IOPL_MASK;
        let sregs = &self.sregs;
        let cli = evaluate_x86_cli(X86CliState {
            cr0: sregs.cr0,
            cr4: sregs.cr4,
            rflags,
            cpl,
        });
        let stores_system = cpl == 0 || sregs.cr4 & CR4_UMIP == 0;
        [
            (
                // A region has to end where IF opens a requested window.
                cli == Ok(X86CliEffect::ClearIf) && !self.irq_window_requested,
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
                !self.in_virtual_8086_mode() || rflags & IOPL_MASK == IOPL_MASK,
                X86A64ExtState::RIGHT_STACK_FLAGS,
            ),
            (cpl == 0, X86A64ExtState::RIGHT_MONITOR),
            (stores_system, X86A64ExtState::RIGHT_STORE_SYSTEM),
            (
                stores_system && system::has_selector_instructions(self),
                X86A64ExtState::RIGHT_STORE_SELECTOR,
            ),
            (
                cpl == 0 && sregs.dr7 & system::DR7_GD == 0,
                X86A64ExtState::RIGHT_READ_DEBUG,
            ),
            (
                cpl == 0 || sregs.cr4 & system::CR4_TSD == 0,
                X86A64ExtState::RIGHT_WAIT,
            ),
            (
                sregs.cr4 & system::CR4_OSXSAVE != 0,
                X86A64ExtState::RIGHT_READ_EXTENDED_CONTROL,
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
        ext.rights = self.jit_rights(self.cpl(), self.regs.rflags);
        // Until `jit_prepare_levels` has seen the new state.
        ext.level_changes = 0;
        ext.cr0 = sregs.cr0;
        ext.cr2 = sregs.cr2;
        ext.cr3 = sregs.cr3;
        ext.cr4 = sregs.cr4;
        ext.xcr0 = self.xcr0;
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
        ext.system_selectors = [sregs.ldt.selector, sregs.tr.selector];
        ext.tsc_aux = u64::from(self.tsc_aux);
        ext.descriptor_tables = [
            [u64::from(sregs.gdt.limit), sregs.gdt.base],
            [u64::from(sregs.idt.limit), sregs.idt.base],
        ];
        ext.debug_registers = [
            sregs.dr0, sregs.dr1, sregs.dr2, sregs.dr3, 0, 0, sregs.dr6, sregs.dr7,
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
