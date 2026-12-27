//! VEX mask extraction and masked memory transfers.

use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::execute::simd::vector_memory::sign_mask;
use rax_contracts::VcpuExit;
use rax_core::error::Result;

impl X86_64Vcpu {
    pub(crate) fn execute_vex_movmskp(
        &mut self,
        ctx: &mut InsnContext,
        vex_pp: u8,
        vex_l: u8,
    ) -> Result<Option<VcpuExit>> {
        let (reg, rm, is_memory, _, _) = self.decode_modrm(ctx)?;
        if is_memory {
            return self.inject_undefined_instruction();
        }

        // VMOVMSKPS has no mandatory prefix, VMOVMSKPD has 66.
        let element_bytes = if vex_pp == 0 { 4 } else { 8 };
        let signs = sign_mask(
            self.ymm_words(rm as usize),
            vector_length(vex_l),
            element_bytes,
        );
        self.set_reg(reg, signs, 4);

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    pub(crate) fn execute_vex_pmovmskb(
        &mut self,
        ctx: &mut InsnContext,
        vex_l: u8,
        vvvv: u8,
    ) -> Result<Option<VcpuExit>> {
        if vvvv != 0 {
            return self.inject_undefined_instruction();
        }
        let (reg, rm, is_memory, _, _) = self.decode_modrm(ctx)?;
        if is_memory {
            return self.inject_undefined_instruction();
        }

        let signs = sign_mask(self.ymm_words(rm as usize), vector_length(vex_l), 1);
        self.set_reg(reg, signs, 4);

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    /// VPMASKMOVD and VPMASKMOVQ, which load with opcode 8C and store with 8E.
    pub(crate) fn execute_vex_pmaskmov(
        &mut self,
        ctx: &mut InsnContext,
        vex_l: u8,
        vex_w: u8,
        vvvv: u8,
        opcode: u8,
    ) -> Result<Option<VcpuExit>> {
        let element_bytes = if vex_w == 0 { 4 } else { 8 };
        self.masked_move(ctx, vex_l, vvvv, element_bytes, opcode == 0x8E)
    }

    /// VMASKMOVPS and VMASKMOVPD, which load with opcodes 2C and 2D and store
    /// with 2E and 2F.
    pub(crate) fn execute_vex_maskmov_fp(
        &mut self,
        ctx: &mut InsnContext,
        vex_l: u8,
        vvvv: u8,
        opcode: u8,
    ) -> Result<Option<VcpuExit>> {
        let element_bytes = if opcode & 1 == 0 { 4 } else { 8 };
        self.masked_move(ctx, vex_l, vvvv, element_bytes, opcode >= 0x2E)
    }

    /// Move the elements whose sign bit in register `mask` is set. The others
    /// do not access memory: a load clears them and a store leaves them.
    fn masked_move(
        &mut self,
        ctx: &mut InsnContext,
        vex_l: u8,
        mask: u8,
        element_bytes: usize,
        is_store: bool,
    ) -> Result<Option<VcpuExit>> {
        let (reg, _, is_memory, address, _) = self.decode_modrm(ctx)?;
        if !is_memory {
            return self.inject_undefined_instruction();
        }

        let register = reg as usize;
        let length = vector_length(vex_l);
        let selected = sign_mask(self.ymm_words(mask as usize), length, element_bytes);
        let mut data = [0; 32];
        if is_store {
            for (bytes, word) in data.chunks_exact_mut(8).zip(self.ymm_words(register)) {
                bytes.copy_from_slice(&word.to_le_bytes());
            }
            self.store_elements(address, element_bytes, selected, &data[..length])?;
        } else {
            for (element, bytes) in data[..length].chunks_exact_mut(element_bytes).enumerate() {
                if selected >> element & 1 != 0 {
                    let offset = (element * element_bytes) as u64;
                    let element_address = self.segment_linear(address, offset);
                    let value = self.read_mem_part(element_address, element_bytes as u8)?;
                    bytes.copy_from_slice(&value.to_le_bytes()[..element_bytes]);
                }
            }
            let word = |index: usize| {
                let mut bytes = [0; 8];
                bytes.copy_from_slice(&data[index * 8..index * 8 + 8]);
                u64::from_le_bytes(bytes)
            };
            self.regs.xmm[register] = [word(0), word(1)];
            self.regs.ymm_high[register] = [word(2), word(3)];
        }

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }
}

/// The length in bytes of the vectors that VEX.L selects.
fn vector_length(vex_l: u8) -> usize {
    if vex_l == 0 { 16 } else { 32 }
}
