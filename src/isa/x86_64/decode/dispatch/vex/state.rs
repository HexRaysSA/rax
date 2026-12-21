//! Vector zeroing and MXCSR transfers.

use crate::error::Result;
use crate::isa::x86_64::cpu::{InsnContext, X86_64Vcpu};
use crate::isa::x86_64::mxcsr_value_is_valid;
use crate::vm::vcpu::VcpuExit;

impl X86_64Vcpu {
    /// VEX zero: VZEROUPPER, VZEROALL
    pub(in crate::isa::x86_64) fn execute_vex_vzero(
        &mut self,
        ctx: &mut InsnContext,
        vex_l: u8,
    ) -> Result<Option<VcpuExit>> {
        if vex_l == 0 {
            // VZEROUPPER: zero upper 128 bits of all YMM registers
            for i in 0..16 {
                self.regs.ymm_high[i][0] = 0;
                self.regs.ymm_high[i][1] = 0;
            }
        } else {
            // VZEROALL: zero all YMM registers
            for i in 0..16 {
                self.regs.xmm[i][0] = 0;
                self.regs.xmm[i][1] = 0;
                self.regs.ymm_high[i][0] = 0;
                self.regs.ymm_high[i][1] = 0;
            }
        }

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    /// VEX MXCSR: VLDMXCSR, VSTMXCSR
    pub(in crate::isa::x86_64) fn execute_vex_ldst_mxcsr(
        &mut self,
        ctx: &mut InsnContext,
    ) -> Result<Option<VcpuExit>> {
        let modrm = ctx.peek_u8()?;
        let reg_op = (modrm >> 3) & 0x07;
        let (_, _, is_memory, addr, _) = self.decode_modrm(ctx)?;

        if !is_memory {
            return self.inject_undefined_instruction();
        }

        match reg_op {
            2 => {
                if !self.require_cr0_ts_clear_for_nm()? {
                    return Ok(None);
                }
                // VLDMXCSR: load MXCSR from memory
                let value = self.read_mem(addr, 4)? as u32;
                if !mxcsr_value_is_valid(value) {
                    self.inject_exception(13, Some(0))?;
                    return Ok(None);
                }
                self.mxcsr = value;
            }
            3 => {
                if !self.require_cr0_ts_clear_for_nm()? {
                    return Ok(None);
                }
                // VSTMXCSR: store MXCSR to memory
                self.write_mem(addr, self.mxcsr as u64, 4)?;
            }
            _ => {
                return self.inject_undefined_instruction();
            }
        }

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }
}
