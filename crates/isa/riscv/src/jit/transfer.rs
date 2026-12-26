//! Copies the hart's registers to and from the state of generated code.

use rax_model_riscv::vector::VLENB;
use rax_smir::abi::riscv::registers::RiscVGuestRegs;

use crate::cpu::RiscVCpu;

impl RiscVCpu {
    pub(super) fn export_state(&self, state: &mut RiscVGuestRegs) {
        self.export_scalar_state(state);
        self.export_fp_vector_state(state);
    }

    pub(super) fn import_state(&mut self, state: &RiscVGuestRegs) {
        self.import_scalar_state(state);
        self.import_fp_vector_state(state);
    }

    /// `RiscVGuestRegs::reservation` for the hart's own reservation.
    pub(super) fn reservation_state(&self) -> u64 {
        if self.reservation.is_some() {
            RiscVGuestRegs::RESERVATION_HELD
        } else {
            0
        }
    }

    /// Copy the integer registers, the PC and the unprivileged CSRs.
    pub(super) fn export_scalar_state(&self, state: &mut RiscVGuestRegs) {
        state.x = self.x;
        state.pc = self.pc;
        state.fcsr = u64::from(self.fcsr);
        state.vl = self.vl;
        state.vtype = self.vtype;
        state.vstart = self.vstart;
        state.vcsr = self.vcsr();
        state.jvt = self.jvt;
    }

    pub(super) fn import_scalar_state(&mut self, state: &RiscVGuestRegs) {
        let mask = self.xmask();
        self.x = state.x.map(|value| value & mask);
        self.x[0] = 0;
        self.pc = state.pc & mask;
        self.fcsr = state.fcsr as u32 & 0xff;
        self.vl = state.vl;
        self.vtype = state.vtype;
        self.vstart = state.vstart;
        self.set_vcsr(state.vcsr);
        self.jvt = state.jvt & !0x3f & mask;
    }

    pub(super) fn export_fp_vector_state(&self, state: &mut RiscVGuestRegs) {
        state.f = self.f;
        for (register, bytes) in state.v.iter_mut().zip(self.v.chunks_exact(VLENB as usize)) {
            register.copy_from_slice(bytes);
        }
    }

    pub(super) fn import_fp_vector_state(&mut self, state: &RiscVGuestRegs) {
        self.f = state.f;
        for (bytes, register) in self.v.chunks_exact_mut(VLENB as usize).zip(&state.v) {
            bytes.copy_from_slice(register);
        }
    }
}
