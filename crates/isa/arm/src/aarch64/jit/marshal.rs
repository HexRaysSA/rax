//! Transfer of architectural state to and from the native register file.

use super::memory::{
    rax_a64_atomic_rmw, rax_a64_cas, rax_a64_cas_pair, rax_a64_mem_load, rax_a64_mem_store,
};
use super::system::NATIVE_FPSR;
use super::vector_memory::{rax_a64_vec_load, rax_a64_vec_store};
use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::execute::math::{mask_fpcr, mask_fpsr};
use crate::aarch64::{NUM_GPRS, NUM_SIMD_REGS};

impl AArch64Cpu {
    /// Marshal live architectural state into the native register file.
    pub(crate) fn jit_marshal_to(&self) -> rax_smir::abi::aarch64::Aarch64GuestRegs {
        self.jit_marshal_with_fp(true)
    }

    pub(super) fn jit_marshal_with_fp(
        &self,
        include_fp: bool,
    ) -> rax_smir::abi::aarch64::Aarch64GuestRegs {
        let mut gr = rax_smir::abi::aarch64::Aarch64GuestRegs::default();
        gr.load_fn = rax_a64_mem_load as usize as u64;
        gr.store_fn = rax_a64_mem_store as usize as u64;
        gr.vec_load_fn = rax_a64_vec_load as usize as u64;
        gr.vec_store_fn = rax_a64_vec_store as usize as u64;
        gr.atomic_rmw_fn = rax_a64_atomic_rmw as usize as u64;
        gr.cas_fn = rax_a64_cas as usize as u64;
        gr.cas_pair_fn = rax_a64_cas_pair as usize as u64;
        gr.fp_op_fn = rax_smir_interpreter::runtime::aarch64_x86_fp_helper as usize as u64;
        gr.simd_op_fn = rax_smir_interpreter::runtime::aarch64_x86_simd_helper as usize as u64;
        for i in 0..NUM_GPRS {
            gr.x[i] = self.x[i];
        }
        gr.sp = self.current_sp();
        gr.pc = self.pc; // fallback resume PC; a native-exit stub overwrites it
        gr.nzcv = ((self.nzcv as u64) & 0xF) << 28; // u8 [N,Z,C,V] -> PSTATE 31:28
        if include_fp {
            gr.fpcr = mask_fpcr(self.fpcr) as u64;
            gr.fpsr = mask_fpsr(self.fpsr) as u64;
            for i in 0..NUM_SIMD_REGS {
                gr.v[2 * i] = self.v[i] as u64;
                gr.v[2 * i + 1] = (self.v[i] >> 64) as u64;
            }
        }
        gr
    }

    /// Marshal the native register file back, resuming at the recorded PC.
    pub(crate) fn jit_marshal_from(&mut self, gr: &rax_smir::abi::aarch64::Aarch64GuestRegs) {
        self.jit_publish_with_fp(gr, true);
    }

    pub(super) fn jit_publish_with_fp(
        &mut self,
        gr: &rax_smir::abi::aarch64::Aarch64GuestRegs,
        include_fp: bool,
    ) {
        for i in 0..NUM_GPRS {
            self.x[i] = gr.x[i];
        }
        self.set_current_sp(gr.sp);
        self.nzcv = ((gr.nzcv >> 28) & 0xF) as u8;
        if include_fp {
            self.fpcr = mask_fpcr(gr.fpcr as u32);
            let native = mask_fpsr(gr.fpsr as u32) & NATIVE_FPSR;
            self.fpsr = self.fpsr & !NATIVE_FPSR | native;
            for i in 0..NUM_SIMD_REGS {
                self.v[i] = (gr.v[2 * i] as u128) | ((gr.v[2 * i + 1] as u128) << 64);
            }
        }
        self.pc = gr.pc;
    }
}
