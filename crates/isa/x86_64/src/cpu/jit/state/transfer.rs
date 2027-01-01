//! State exchange between a running native region and the interpreter.
//!
//! A region loads only the register classes that its native code uses. The
//! activity markers in [`GuestRegs`] name them. For every other class the CPU
//! stays authoritative while the region runs, and the exchange leaves it alone.

use super::{jit_mxcsr_masks_all_exceptions, load_native_rflags};
use crate::cpu::{LazyFlagOp, LazyFlags, X86_64Vcpu};
use crate::flags;
use rax_memory::ordering::HostOrdering;
use rax_smir::abi::x86_64::{GuestRegs, X86_VECTORS_IN_STATE};
use rax_smir_x86_64::admission::x86_native_unmasked_mxcsr_supported;
use rax_state::snapshot::Registers;

/// General registers in encoding order.
fn general_registers(regs: &mut Registers) -> [&mut u64; 32] {
    [
        &mut regs.rax,
        &mut regs.rcx,
        &mut regs.rdx,
        &mut regs.rbx,
        &mut regs.rsp,
        &mut regs.rbp,
        &mut regs.rsi,
        &mut regs.rdi,
        &mut regs.r8,
        &mut regs.r9,
        &mut regs.r10,
        &mut regs.r11,
        &mut regs.r12,
        &mut regs.r13,
        &mut regs.r14,
        &mut regs.r15,
        &mut regs.r16,
        &mut regs.r17,
        &mut regs.r18,
        &mut regs.r19,
        &mut regs.r20,
        &mut regs.r21,
        &mut regs.r22,
        &mut regs.r23,
        &mut regs.r24,
        &mut regs.r25,
        &mut regs.r26,
        &mut regs.r27,
        &mut regs.r28,
        &mut regs.r29,
        &mut regs.r30,
        &mut regs.r31,
    ]
}

/// Whether native code has the vector registers and the opmasks, and MXCSR in the
/// register of the host. `gr` has them behind an exit and in front of a helper.
pub(in crate::cpu::jit) fn has_vector_registers(gr: &GuestRegs) -> bool {
    gr.vector_active != 0 || gr.xmm_state_active == X86_VECTORS_IN_STATE
}

impl X86_64Vcpu {
    /// Whether instructions can reach R16 to R31. XSAVE and XRSTOR need no more than
    /// the bit of XCR0 for them. Otherwise the words of `GuestRegs` for these registers
    /// belong to the native code.
    pub(in crate::cpu::jit) fn has_upper_registers(&self) -> bool {
        const APX_STATE: u64 = 1 << 19;
        self.apx_enabled() || self.xcr0 & APX_STATE != 0
    }

    /// Number of general registers that instructions can reach.
    fn general_register_count(&self) -> usize {
        if self.has_upper_registers() { 32 } else { 16 }
    }

    /// Copy the general registers of the CPU that instructions can reach into
    /// `gr`.
    pub(in crate::cpu::jit) fn load_general_registers(&mut self, gr: &mut GuestRegs) {
        let count = self.general_register_count();
        let registers = general_registers(&mut self.regs);
        for (slot, register) in gr.gpr.iter_mut().zip(registers).take(count) {
            *slot = *register;
        }
    }

    /// Copy the general registers that [`Self::load_general_registers`] has loaded
    /// back into the CPU. XCR0 of the CPU must be the same as then.
    pub(in crate::cpu::jit) fn store_general_registers(&mut self, gr: &GuestRegs) {
        let count = self.general_register_count();
        let registers = general_registers(&mut self.regs);
        for (register, value) in registers.into_iter().zip(gr.gpr).take(count) {
            *register = value;
        }
    }

    /// Copy what native code reads of the loaded segments into `gr`: the bases
    /// except for those of FS and GS, which native code can change, the last
    /// target of a near branch, whether CS is for 64-bit code, and the privilege
    /// level.
    pub(in crate::cpu::jit) fn load_segment_state(&self, gr: &mut GuestRegs) {
        gr.cs_l = u64::from(self.sregs.cs.l);
        if !self.sregs.cs.l {
            // 64-bit code reads none of these.
            gr.cs_base = self.sregs.cs.base;
            gr.ds_base = self.sregs.ds.base;
            gr.es_base = self.sregs.es.base;
            gr.ss_base = self.sregs.ss.base;
            gr.near_target_limit = u64::from(self.jit_near_target_limit());
        }
        self.load_privilege_level(gr);
    }

    /// Set the addresses and counters of `gr` for a run of native code by the calling
    /// thread.
    pub(in crate::cpu::jit) fn start_native_run(&mut self, gr: &mut GuestRegs) {
        gr.retired_count = self.insn_count;
        gr.retirement_active = 1;
        gr.ctx = self as *mut X86_64Vcpu as u64;
        gr.reads_in_order = u64::from(self.mmu.host_ordering() != HostOrdering::Relaxed);
    }

    /// Copy the privilege level into `gr`. While the owner of the CPU waits for
    /// an interrupt window, native code does not set RFLAGS.IF at any level.
    pub(in crate::cpu::jit) fn load_privilege_level(&self, gr: &mut GuestRegs) {
        gr.cpl = u64::from(self.cpl());
        gr.interrupt_enable_cpl = if self.irq_window_requested {
            u64::MAX
        } else {
            gr.cpl
        };
    }

    /// Copy the 32 ZMM registers of the CPU into `gr`.
    pub(in crate::cpu::jit) fn load_vector_lanes(&self, gr: &mut GuestRegs) {
        for index in 0..16 {
            gr.set_zmm(
                index,
                [
                    self.regs.xmm[index][0],
                    self.regs.xmm[index][1],
                    self.regs.ymm_high[index][0],
                    self.regs.ymm_high[index][1],
                    self.regs.zmm_high[index][0],
                    self.regs.zmm_high[index][1],
                    self.regs.zmm_high[index][2],
                    self.regs.zmm_high[index][3],
                ],
            );
            gr.set_zmm(index + 16, self.regs.zmm_ext[index]);
        }
    }

    /// Copy the 32 ZMM registers of `gr` into the CPU.
    pub(in crate::cpu::jit) fn store_vector_lanes(&mut self, gr: &GuestRegs) {
        for index in 0..16 {
            let low = gr.get_zmm(index);
            self.regs.xmm[index] = [low[0], low[1]];
            self.regs.ymm_high[index] = [low[2], low[3]];
            self.regs.zmm_high[index] = [low[4], low[5], low[6], low[7]];
            self.regs.zmm_ext[index] = gr.get_zmm(index + 16);
        }
    }

    /// Let interrupts wait in native code for the first instruction if they do
    /// so in the CPU, which has no shadow meanwhile. Requires `gr.retired_count`.
    pub(in crate::cpu::jit) fn load_interrupt_shadow(&mut self, gr: &mut GuestRegs) {
        gr.interrupt_inhibit = 0;
        gr.interrupt_shadow = if std::mem::take(&mut self.interrupt_inhibit) {
            gr.retired_count
        } else {
            u64::MAX
        };
    }

    /// Load what only the regions with `uses_system_state` need: the debug and
    /// model specific registers, CR2, CR3 and the optional features. CR8 is left
    /// to the caller.
    pub(in crate::cpu::jit) fn load_system_registers(&self, gr: &mut GuestRegs) {
        gr.tsc_adjust = self.tsc_adjust;
        gr.tsc_aux = self.tsc_aux;
        gr.misc_enable = self.misc_enable;
        gr.pat = self.pat;
        gr.umwait_control = self.umwait_control;
        gr.star = self.sregs.star;
        gr.lstar = self.sregs.lstar;
        gr.cstar = self.sregs.cstar;
        gr.fmask = self.sregs.fmask;
        gr.sysenter_cs = self.sregs.sysenter_cs;
        gr.sysenter_esp = self.sregs.sysenter_esp;
        gr.sysenter_eip = self.sregs.sysenter_eip;
        gr.xcr0 = self.xcr0;
        gr.xgetbv1 = self.xgetbv1_value;
        gr.cr2 = self.sregs.cr2;
        gr.cr3 = self.sregs.cr3;
        gr.dr0 = self.sregs.dr0;
        gr.dr1 = self.sregs.dr1;
        gr.dr2 = self.sregs.dr2;
        gr.dr3 = self.sregs.dr3;
        gr.dr6 = self.sregs.dr6;
        gr.dr7 = self.sregs.dr7;
        gr.tr_type = u64::from(self.sregs.tr.type_ & 0x0F);
        gr.cpuid_xeon_phi_avx512 = u64::from(self.xeon_phi_avx512_enabled());
        gr.cpuid_vp2intersect = u64::from(self.vp2intersect_enabled());
        gr.cpuid_sse4a = u64::from(self.sse4a_enabled());
        gr.cpuid_tbm = u64::from(self.tbm_enabled());
        gr.cpuid_xop = u64::from(self.xop_enabled());
    }

    /// Take over the registers that system operations of native code can change.
    /// CR8 is left to the caller.
    pub(in crate::cpu::jit) fn store_system_registers(&mut self, gr: &GuestRegs) {
        self.xcr0 = gr.xcr0;
        self.pkru = gr.pkru;
        self.tsc_adjust = gr.tsc_adjust;
        self.tsc_aux = gr.tsc_aux;
        self.misc_enable = gr.misc_enable;
        self.pat = gr.pat;
        self.umwait_control = gr.umwait_control;
        self.sregs.cr0 = gr.cr0;
        self.sregs.cr2 = gr.cr2;
        self.sregs.cr3 = gr.cr3;
        self.sregs.cr4 = gr.cr4;
        self.sregs.dr0 = gr.dr0;
        self.sregs.dr1 = gr.dr1;
        self.sregs.dr2 = gr.dr2;
        self.sregs.dr3 = gr.dr3;
        self.sregs.dr6 = gr.dr6;
        self.sregs.dr7 = gr.dr7;
        self.sregs.efer = gr.efer;
        self.sregs.star = gr.star;
        self.sregs.lstar = gr.lstar;
        self.sregs.cstar = gr.cstar;
        self.sregs.fmask = gr.fmask;
        self.sregs.sysenter_cs = gr.sysenter_cs;
        self.sregs.sysenter_esp = gr.sysenter_esp;
        self.sregs.sysenter_eip = gr.sysenter_eip;
        self.sregs.fs.base = gr.fs_base;
    }

    /// Value of CR8, the class of the task priority in the local APIC.
    pub(in crate::cpu::jit) fn task_priority_class(&self) -> u64 {
        self.mmu
            .task_priority()
            .map_or(self.sregs.cr8, |priority| u64::from(priority >> 4))
    }

    /// Let the CPU and `gr` agree behind native code that has changed a register
    /// of [`Self::load_system_registers`].
    pub(in crate::cpu::jit) fn settle_system_registers(&mut self, gr: &mut GuestRegs) {
        let count = self.general_register_count();
        if gr.xcr0 != self.xcr0 {
            self.store_general_registers(gr);
        }
        self.store_system_registers(gr);
        self.load_system_registers(gr);
        if self.general_register_count() != count {
            self.load_general_registers(gr);
        }
    }

    /// Copy the state that native code owns into the CPU so that the
    /// interpreter can continue from it. RIP and RFLAGS are left to the caller.
    pub(in crate::cpu::jit) fn publish_native_state(&mut self, gr: &GuestRegs) {
        self.store_general_registers(gr);
        self.interrupt_inhibit = gr.interrupt_inhibit != 0;
        self.store_system_registers(gr);
        self.sregs.gs.base = gr.gs_base;
        self.kernel_gs_base = gr.kernel_gs_base;
        self.xgetbv1_value = gr.xgetbv1;
        self.sregs.cr8 = gr.cr8;
        // Native code works with materialized flags.
        self.lazy_flags = LazyFlags {
            op: LazyFlagOp::None,
            ..Default::default()
        };
        if gr.vector_active != 0 || gr.xmm_state_active != 0 {
            self.store_vector_lanes(gr);
        }
        if has_vector_registers(gr) {
            self.regs.k = gr.k;
        }
        if gr.vector_active != 0 || gr.mxcsr_state_active != 0 {
            self.mxcsr = gr.mxcsr;
        }
        if gr.x87_state_active != 0 {
            self.marshal_x87_environment_from_guest_regs(gr);
        } else if gr.mmx_active != 0 {
            // An MMX region without x87 operations owns only the tag word.
            self.fpu.tag_word = gr.x87_tag_word as u16;
        }
        if gr.x87_payload_active != 0 {
            self.marshal_x87_payload_from_guest_regs(gr);
        }
        if gr.mmx_active != 0 {
            self.regs.mm = gr.mm;
        }
    }

    /// Copy the CPU state back after the interpreter ran. The caller has
    /// materialized RFLAGS. The exit PC, the retirement count and the fast TLB
    /// pointers are left to the caller.
    pub(in crate::cpu::jit) fn reload_native_state(&mut self, gr: &mut GuestRegs) {
        if gr.vector_active != 0 || gr.xmm_state_active != 0 {
            self.load_vector_lanes(gr);
        }
        if has_vector_registers(gr) {
            gr.k = self.regs.k;
            // The native code ends behind such a change, but stores the value of
            // the host.
            if jit_mxcsr_masks_all_exceptions(gr.mxcsr)
                && !jit_mxcsr_masks_all_exceptions(self.mxcsr)
                && !x86_native_unmasked_mxcsr_supported()
            {
                self.jit_chain.unmasked_mxcsr = Some(self.mxcsr);
            }
        }
        if gr.vector_active != 0 || gr.mxcsr_state_active != 0 {
            gr.mxcsr = self.mxcsr;
        }
        if gr.mmx_active != 0 {
            gr.mm = self.regs.mm;
        }
        if gr.x87_state_active != 0 {
            self.marshal_x87_environment_to_guest_regs(gr);
        } else if gr.mmx_active != 0 {
            gr.x87_tag_word = u64::from(self.fpu.tag_word);
        }
        if gr.x87_payload_active != 0 {
            self.marshal_x87_payload_to_guest_regs(gr);
        }

        gr.apx_enabled = u64::from(self.apx_enabled());
        self.load_general_registers(gr);
        let rflags = self.regs.rflags;
        load_native_rflags(gr, rflags);
        gr.interrupt_inhibit = u64::from(self.interrupt_inhibit);
        gr.fs_base = self.sregs.fs.base;
        gr.gs_base = self.sregs.gs.base;
        self.load_segment_state(gr);
        gr.kernel_gs_base = self.kernel_gs_base;
        gr.pkru = self.pkru;
        gr.cr0 = self.sregs.cr0;
        gr.cr4 = self.sregs.cr4;
        gr.cr8 = self.sregs.cr8;
        gr.efer = self.sregs.efer;
        self.load_system_registers(gr);
    }

    /// Give `gr` the MXCSR of an interpreted instruction if the host has lost its
    /// exception masks. Native code has ended behind that instruction.
    pub(in crate::cpu::jit) fn restore_unmasked_mxcsr(&mut self, gr: &mut GuestRegs) {
        if let Some(mxcsr) = self.jit_chain.unmasked_mxcsr.take() {
            gr.mxcsr = mxcsr;
        }
    }
}
