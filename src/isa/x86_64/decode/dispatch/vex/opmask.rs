//! Opmask transfers, arithmetic and tests.

use crate::error::Result;
use crate::isa::x86_64::cpu::{InsnContext, X86_64Vcpu};
use crate::isa::x86_64::flags;
use crate::vm::vcpu::VcpuExit;

impl X86_64Vcpu {
    fn kmask_bits(size_bits: u8) -> u64 {
        match size_bits {
            8 => 0xFF,
            16 => 0xFFFF,
            32 => 0xFFFF_FFFF,
            64 => !0u64,
            _ => unreachable!(),
        }
    }

    /// KMOV load: Move mask from k reg or memory to k reg
    /// KMOVB/W/D/Q k1, k2/m8/m16/m32/m64
    pub(in crate::isa::x86_64) fn execute_kmov_load(
        &mut self,
        ctx: &mut InsnContext,
        vvvv: u8,
        size_bits: u8,
    ) -> Result<Option<VcpuExit>> {
        let modrm = ctx.consume_u8()?;
        let mode = (modrm >> 6) & 0x03;
        if vvvv != 0 || ctx.rex_r() != 0 || (mode == 3 && ctx.rex_b() != 0) {
            return self.inject_undefined_instruction();
        }
        let k_dst = ((modrm >> 3) & 0x07) as usize;
        let rm = modrm & 0x07;

        let value = if mode == 3 {
            // Register to register: source is another k reg
            let k_src = rm as usize;
            self.regs.k[k_src]
        } else {
            // Memory to register
            ctx.cursor -= 1; // Re-decode with modrm
            let (_, _, _, addr, _) = self.decode_modrm(ctx)?;
            let byte_size = (size_bits / 8) as u8;
            self.read_mem(addr, byte_size)?
        };

        // Mask to size
        let mask = Self::kmask_bits(size_bits);
        self.regs.k[k_dst] = value & mask;

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    /// KMOV store: Move mask from k reg to memory
    /// KMOVB/W/D/Q m8/m16/m32/m64, k1
    pub(in crate::isa::x86_64) fn execute_kmov_store(
        &mut self,
        ctx: &mut InsnContext,
        vvvv: u8,
        size_bits: u8,
    ) -> Result<Option<VcpuExit>> {
        if vvvv != 0 {
            return self.inject_undefined_instruction();
        }
        let (reg, _, is_memory, addr, _) = self.decode_modrm(ctx)?;

        if !is_memory {
            return self.inject_undefined_instruction();
        }

        // ModRM.reg selects the source opmask register. decode_modrm extends reg
        // with REX.R / VEX.R, but opmask registers are only k0-k7, so a VEX.R-
        // extended encoding (reg >= 8) would index past the 8-entry regs.k array
        // and could abort a host built with an aborting panic strategy. Reject
        // the invalid encoding with #UD.
        if reg >= 8 {
            self.inject_exception(6, None)?; // #UD = vector 6
            return Ok(None);
        }

        let k_src = reg as usize;
        let value = self.regs.k[k_src];
        let byte_size = (size_bits / 8) as u8;

        self.write_mem(addr, value, byte_size)?;

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    /// KMOV from GPR: Move from general purpose register to k reg
    /// KMOVB/W/D k1, r32 or KMOVQ k1, r64
    pub(in crate::isa::x86_64) fn execute_kmov_from_gpr(
        &mut self,
        ctx: &mut InsnContext,
        vvvv: u8,
        size_bits: u8,
    ) -> Result<Option<VcpuExit>> {
        let modrm = ctx.consume_u8()?;
        let mode = (modrm >> 6) & 0x03;

        if vvvv != 0 || mode != 3 || ctx.rex_r() != 0 {
            return self.inject_undefined_instruction();
        }
        let k_dst = ((modrm >> 3) & 0x07) as usize;
        let rm = modrm & 0x07;

        // Get the GPR value
        let gpr_idx = rm + if ctx.rex_b() != 0 { 8 } else { 0 };
        let value = self.get_reg(gpr_idx, if size_bits == 64 { 8 } else { 4 });

        // Mask to size
        let mask = Self::kmask_bits(size_bits);
        self.regs.k[k_dst] = value & mask;

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    /// KMOV to GPR: Move from k reg to general purpose register
    /// KMOVB/W/D r32, k1 or KMOVQ r64, k1
    pub(in crate::isa::x86_64) fn execute_kmov_to_gpr(
        &mut self,
        ctx: &mut InsnContext,
        vvvv: u8,
        size_bits: u8,
    ) -> Result<Option<VcpuExit>> {
        let modrm = ctx.consume_u8()?;
        let mode = (modrm >> 6) & 0x03;

        if vvvv != 0 || mode != 3 || ctx.rex_b() != 0 {
            return self.inject_undefined_instruction();
        }
        let gpr_reg = ((modrm >> 3) & 0x07) + if ctx.rex_r() != 0 { 8 } else { 0 };
        let k_src = (modrm & 0x07) as usize;

        let value = self.regs.k[k_src];

        // Mask to size and zero-extend to 32 or 64 bits
        let mask = Self::kmask_bits(size_bits);
        let result = value & mask;

        // Write to GPR (32-bit writes zero-extend to 64-bit in 64-bit mode)
        self.set_reg(gpr_reg, result, if size_bits == 64 { 8 } else { 4 });

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    /// Execute binary mask operation (KAND, KOR, KXOR, KANDN, KXNOR, KADD)
    /// Format: op k1, k2, k3 where k1 = k2 op k3
    pub(in crate::isa::x86_64) fn execute_kmask_binop<F>(
        &mut self,
        ctx: &mut InsnContext,
        vvvv: u8,
        size_bits: u8,
        op: F,
    ) -> Result<Option<VcpuExit>>
    where
        F: Fn(u64, u64) -> u64,
    {
        let modrm = ctx.consume_u8()?;
        let mode = (modrm >> 6) & 0x03;

        if mode != 3 || ctx.rex_r() != 0 || ctx.rex_b() != 0 {
            return self.inject_undefined_instruction();
        }
        let k_dst = ((modrm >> 3) & 0x07) as usize;
        let k_src2 = (modrm & 0x07) as usize;

        // VEX.vvvv selects the first source opmask register. As in execute_kunpck,
        // vvvv is a 4-bit field (0..=15) but only k0-k7 exist, so a guest can set
        // the high bit (e.g. KANDW with VEX.vvvv=8) to name a non-existent opmask
        // register. Indexing the 8-entry regs.k array with it would panic and, under
        // abort a host process built with an aborting panic strategy. Reject the
        // invalid encoding with #UD.
        if vvvv >= 8 {
            self.inject_exception(6, None)?; // #UD = vector 6
            return Ok(None);
        }

        let k_src1 = vvvv as usize;
        let src1 = self.regs.k[k_src1];
        let src2 = self.regs.k[k_src2];

        // Apply operation
        let result = op(src1, src2);

        // Mask to size
        let mask = Self::kmask_bits(size_bits);
        self.regs.k[k_dst] = result & mask;

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    /// Execute unary mask operation (KNOT)
    /// Format: op k1, k2 where k1 = op(k2)
    pub(in crate::isa::x86_64) fn execute_kmask_unaryop<F>(
        &mut self,
        ctx: &mut InsnContext,
        vvvv: u8,
        size_bits: u8,
        op: F,
    ) -> Result<Option<VcpuExit>>
    where
        F: Fn(u64) -> u64,
    {
        let modrm = ctx.consume_u8()?;
        let mode = (modrm >> 6) & 0x03;

        if vvvv != 0 || mode != 3 || ctx.rex_r() != 0 || ctx.rex_b() != 0 {
            return self.inject_undefined_instruction();
        }
        let k_dst = ((modrm >> 3) & 0x07) as usize;
        let k_src = (modrm & 0x07) as usize;

        let src = self.regs.k[k_src];

        // Apply operation
        let result = op(src);

        // Mask to size
        let mask = Self::kmask_bits(size_bits);
        self.regs.k[k_dst] = result & mask;

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    /// KTESTB/W/D/Q: update ZF from SRC1 & SRC2 and CF from !SRC1 & SRC2.
    pub(in crate::isa::x86_64) fn execute_ktest(
        &mut self,
        ctx: &mut InsnContext,
        vvvv: u8,
        size_bits: u8,
    ) -> Result<Option<VcpuExit>> {
        if vvvv != 0 {
            return self.inject_undefined_instruction();
        }

        let modrm = ctx.consume_u8()?;
        if (modrm >> 6) != 3 || ctx.rex_r() != 0 || ctx.rex_b() != 0 {
            return self.inject_undefined_instruction();
        }

        let k_src1 = ((modrm >> 3) & 0x07) as usize;
        let k_src2 = (modrm & 0x07) as usize;
        let mask = Self::kmask_bits(size_bits);
        let src1 = self.regs.k[k_src1] & mask;
        let src2 = self.regs.k[k_src2] & mask;

        self.clear_lazy_flags();
        self.regs.rflags &= !(flags::bits::AF
            | flags::bits::OF
            | flags::bits::PF
            | flags::bits::SF
            | flags::bits::ZF
            | flags::bits::CF);
        if (src1 & src2) == 0 {
            self.regs.rflags |= flags::bits::ZF;
        }
        if ((!src1) & src2 & mask) == 0 {
            self.regs.rflags |= flags::bits::CF;
        }

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    /// KORTESTB/W/D/Q: update ZF if SRC1 | SRC2 is zero and CF if it is all ones.
    pub(in crate::isa::x86_64) fn execute_kortest(
        &mut self,
        ctx: &mut InsnContext,
        vvvv: u8,
        size_bits: u8,
    ) -> Result<Option<VcpuExit>> {
        if vvvv != 0 {
            return self.inject_undefined_instruction();
        }

        let modrm = ctx.consume_u8()?;
        if (modrm >> 6) != 3 || ctx.rex_r() != 0 || ctx.rex_b() != 0 {
            return self.inject_undefined_instruction();
        }

        let k_src1 = ((modrm >> 3) & 0x07) as usize;
        let k_src2 = (modrm & 0x07) as usize;
        let mask = Self::kmask_bits(size_bits);
        let result = (self.regs.k[k_src1] | self.regs.k[k_src2]) & mask;

        self.clear_lazy_flags();
        self.regs.rflags &= !(flags::bits::AF
            | flags::bits::OF
            | flags::bits::PF
            | flags::bits::SF
            | flags::bits::ZF
            | flags::bits::CF);
        if result == 0 {
            self.regs.rflags |= flags::bits::ZF;
        }
        if result == mask {
            self.regs.rflags |= flags::bits::CF;
        }

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    /// KUNPCKBW/WD/DQ: concatenate the low source fields and zero-extend.
    pub(in crate::isa::x86_64) fn execute_kunpck(
        &mut self,
        ctx: &mut InsnContext,
        vvvv: u8,
        lane_bits: u8,
    ) -> Result<Option<VcpuExit>> {
        let modrm = ctx.consume_u8()?;
        if (modrm >> 6) != 3 || ctx.rex_r() != 0 || ctx.rex_b() != 0 {
            return self.inject_undefined_instruction();
        }

        // VEX.vvvv selects the first source opmask register, but only k0-k7
        // exist. VEX decodes vvvv as a 4-bit field (0..=15), so a guest can set
        // the high bit (e.g. KUNPCKBW `C5 BD 4B C0` decodes vvvv=8) to name a
        // non-existent opmask register. Using it as an index into regs.k (an
        // 8-entry array) would panic and, in an aborting build, turn a guest
        // instruction into a host process abort/DoS. Reject the invalid encoding
        // with #UD instead, matching how other invalid encodings are handled
        // (see movdir.rs / evex.rs). RIP is left on the faulting instruction
        // (it is advanced only on retire below), so #UD points at it correctly.
        if vvvv >= 8 {
            self.inject_exception(6, None)?; // #UD = vector 6
            return Ok(None);
        }

        let k_dst = ((modrm >> 3) & 0x07) as usize;
        let k_src1 = vvvv as usize;
        let k_src2 = (modrm & 0x07) as usize;
        let lane_mask = Self::kmask_bits(lane_bits);
        let result =
            ((self.regs.k[k_src1] & lane_mask) << lane_bits) | (self.regs.k[k_src2] & lane_mask);
        self.regs.k[k_dst] = result;

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    /// KSHIFTL*/KSHIFTR*: shift a mask field by imm8 and zero-extend the result.
    pub(in crate::isa::x86_64) fn execute_kshift(
        &mut self,
        ctx: &mut InsnContext,
        vvvv: u8,
        size_bits: u8,
        left: bool,
    ) -> Result<Option<VcpuExit>> {
        if vvvv != 0 {
            return self.inject_undefined_instruction();
        }

        let modrm = ctx.consume_u8()?;
        if (modrm >> 6) != 3 || ctx.rex_r() != 0 || ctx.rex_b() != 0 {
            return self.inject_undefined_instruction();
        }

        let k_dst = ((modrm >> 3) & 0x07) as usize;
        let k_src = (modrm & 0x07) as usize;
        let count = ctx.consume_u8()?;
        let mask = Self::kmask_bits(size_bits);
        let src = self.regs.k[k_src] & mask;
        self.regs.k[k_dst] = if count >= size_bits {
            0
        } else if left {
            (src << count) & mask
        } else {
            src >> count
        };

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }
}
