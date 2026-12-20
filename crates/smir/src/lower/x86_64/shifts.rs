//! Shifts, rotates, multiplication and division.

use super::{ShiftCount, X86Emitter};
use crate::ir::types::{DispSize, OpWidth};
use crate::lower::regalloc::PhysReg;

impl<'a> X86Emitter<'a> {
    /// SHL r/m, imm8
    pub fn emit_shl_ri(&mut self, dst: PhysReg, amount: u8, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        if amount == 1 {
            let opcode = match width {
                OpWidth::W8 => 0xD0,
                _ => 0xD1,
            };
            self.code.emit_u8(opcode);
            self.emit_modrm_digit(0b11, 4, dst);
        } else {
            let opcode = match width {
                OpWidth::W8 => 0xC0,
                _ => 0xC1,
            };
            self.code.emit_u8(opcode);
            self.emit_modrm_digit(0b11, 4, dst);
            self.code.emit_u8(amount);
        }
    }

    /// SHL r/m, CL
    pub fn emit_shl_cl(&mut self, dst: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        let opcode = match width {
            OpWidth::W8 => 0xD2,
            _ => 0xD3,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, 4, dst);
    }

    /// SHR r/m, imm8
    pub fn emit_shr_ri(&mut self, dst: PhysReg, amount: u8, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        if amount == 1 {
            let opcode = match width {
                OpWidth::W8 => 0xD0,
                _ => 0xD1,
            };
            self.code.emit_u8(opcode);
            self.emit_modrm_digit(0b11, 5, dst);
        } else {
            let opcode = match width {
                OpWidth::W8 => 0xC0,
                _ => 0xC1,
            };
            self.code.emit_u8(opcode);
            self.emit_modrm_digit(0b11, 5, dst);
            self.code.emit_u8(amount);
        }
    }

    /// SHR r/m, CL
    pub fn emit_shr_cl(&mut self, dst: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        let opcode = match width {
            OpWidth::W8 => 0xD2,
            _ => 0xD3,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, 5, dst);
    }

    /// SAR r/m, imm8
    pub fn emit_sar_ri(&mut self, dst: PhysReg, amount: u8, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        if amount == 1 {
            let opcode = match width {
                OpWidth::W8 => 0xD0,
                _ => 0xD1,
            };
            self.code.emit_u8(opcode);
            self.emit_modrm_digit(0b11, 7, dst);
        } else {
            let opcode = match width {
                OpWidth::W8 => 0xC0,
                _ => 0xC1,
            };
            self.code.emit_u8(opcode);
            self.emit_modrm_digit(0b11, 7, dst);
            self.code.emit_u8(amount);
        }
    }

    /// SAR r/m, CL
    pub fn emit_sar_cl(&mut self, dst: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        let opcode = match width {
            OpWidth::W8 => 0xD2,
            _ => 0xD3,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, 7, dst);
    }

    /// ROL r/m, imm8
    pub fn emit_rol_ri(&mut self, dst: PhysReg, amount: u8, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        if amount == 1 {
            let opcode = match width {
                OpWidth::W8 => 0xD0,
                _ => 0xD1,
            };
            self.code.emit_u8(opcode);
            self.emit_modrm_digit(0b11, 0, dst);
        } else {
            let opcode = match width {
                OpWidth::W8 => 0xC0,
                _ => 0xC1,
            };
            self.code.emit_u8(opcode);
            self.emit_modrm_digit(0b11, 0, dst);
            self.code.emit_u8(amount);
        }
    }

    /// ROL r/m, CL
    pub fn emit_rol_cl(&mut self, dst: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        let opcode = match width {
            OpWidth::W8 => 0xD2,
            _ => 0xD3,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, 0, dst);
    }

    /// ROR r/m, imm8
    pub fn emit_ror_ri(&mut self, dst: PhysReg, amount: u8, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        if amount == 1 {
            let opcode = match width {
                OpWidth::W8 => 0xD0,
                _ => 0xD1,
            };
            self.code.emit_u8(opcode);
            self.emit_modrm_digit(0b11, 1, dst);
        } else {
            let opcode = match width {
                OpWidth::W8 => 0xC0,
                _ => 0xC1,
            };
            self.code.emit_u8(opcode);
            self.emit_modrm_digit(0b11, 1, dst);
            self.code.emit_u8(amount);
        }
    }

    /// ROR r/m, CL
    pub fn emit_ror_cl(&mut self, dst: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        let opcode = match width {
            OpWidth::W8 => 0xD2,
            _ => 0xD3,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, 1, dst);
    }

    /// RCL r/m, imm8
    pub fn emit_rcl_ri(&mut self, dst: PhysReg, amount: u8, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        if amount == 1 {
            let opcode = match width {
                OpWidth::W8 => 0xD0,
                _ => 0xD1,
            };
            self.code.emit_u8(opcode);
            self.emit_modrm_digit(0b11, 2, dst);
        } else {
            let opcode = match width {
                OpWidth::W8 => 0xC0,
                _ => 0xC1,
            };
            self.code.emit_u8(opcode);
            self.emit_modrm_digit(0b11, 2, dst);
            self.code.emit_u8(amount);
        }
    }

    /// RCL r/m, CL
    pub fn emit_rcl_cl(&mut self, dst: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        let opcode = match width {
            OpWidth::W8 => 0xD2,
            _ => 0xD3,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, 2, dst);
    }

    /// RCR r/m, imm8
    pub fn emit_rcr_ri(&mut self, dst: PhysReg, amount: u8, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        if amount == 1 {
            let opcode = match width {
                OpWidth::W8 => 0xD0,
                _ => 0xD1,
            };
            self.code.emit_u8(opcode);
            self.emit_modrm_digit(0b11, 3, dst);
        } else {
            let opcode = match width {
                OpWidth::W8 => 0xC0,
                _ => 0xC1,
            };
            self.code.emit_u8(opcode);
            self.emit_modrm_digit(0b11, 3, dst);
            self.code.emit_u8(amount);
        }
    }

    /// RCR r/m, CL
    pub fn emit_rcr_cl(&mut self, dst: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        let opcode = match width {
            OpWidth::W8 => 0xD2,
            _ => 0xD3,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, 3, dst);
    }

    pub fn shift_opcode(width: OpWidth, count: ShiftCount) -> u8 {
        match count {
            ShiftCount::One => match width {
                OpWidth::W8 => 0xD0,
                _ => 0xD1,
            },
            ShiftCount::Cl => match width {
                OpWidth::W8 => 0xD2,
                _ => 0xD3,
            },
            ShiftCount::Imm(_) => match width {
                OpWidth::W8 => 0xC0,
                _ => 0xC1,
            },
        }
    }

    pub fn emit_shift_m_disp(
        &mut self,
        digit: u8,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        width: OpWidth,
        count: ShiftCount,
    ) {
        self.emit_rex_for_width_mem(width, base, None);
        let opcode = Self::shift_opcode(width, count);
        self.code.emit_u8(opcode);
        self.emit_modrm_mem_disp(Self::digit_reg(digit), base, disp, disp_size);
        if let ShiftCount::Imm(imm) = count {
            self.code.emit_u8(imm);
        }
    }

    pub fn emit_shift_m_sib_disp(
        &mut self,
        digit: u8,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
        width: OpWidth,
        count: ShiftCount,
    ) {
        let base_reg = base.unwrap_or(PhysReg::Rbp);
        self.emit_rex_for_width_mem(width, base_reg, Some(index));
        let opcode = Self::shift_opcode(width, count);
        self.code.emit_u8(opcode);
        self.emit_modrm_sib_disp(Self::digit_reg(digit), base, index, scale, disp, disp_size);
        if let ShiftCount::Imm(imm) = count {
            self.code.emit_u8(imm);
        }
    }

    pub fn emit_shift_m_abs(&mut self, digit: u8, addr: u64, width: OpWidth, count: ShiftCount) {
        self.emit_rex_for_width_mem(width, PhysReg::Rbp, None);
        let opcode = Self::shift_opcode(width, count);
        self.code.emit_u8(opcode);
        self.emit_modrm_abs(Self::digit_reg(digit), addr);
        if let ShiftCount::Imm(imm) = count {
            self.code.emit_u8(imm);
        }
    }

    pub fn emit_shift_m_pcrel(
        &mut self,
        digit: u8,
        disp: i32,
        width: OpWidth,
        count: ShiftCount,
    ) -> usize {
        self.emit_rex_for_width_mem(width, PhysReg::Rbp, None);
        let opcode = Self::shift_opcode(width, count);
        self.code.emit_u8(opcode);
        let offset = self.emit_modrm_pcrel(Self::digit_reg(digit), disp);
        if let ShiftCount::Imm(imm) = count {
            self.code.emit_u8(imm);
        }
        offset
    }

    pub fn emit_shld_rr_imm(&mut self, dst: PhysReg, src: PhysReg, imm: u8, width: OpWidth) {
        self.emit_rex_for_width(width, src, dst);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0xA4);
        self.emit_modrm_rr(src, dst);
        self.code.emit_u8(imm);
    }

    pub fn emit_shld_rr_cl(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, src, dst);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0xA5);
        self.emit_modrm_rr(src, dst);
    }

    pub fn emit_shrd_rr_imm(&mut self, dst: PhysReg, src: PhysReg, imm: u8, width: OpWidth) {
        self.emit_rex_for_width(width, src, dst);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0xAC);
        self.emit_modrm_rr(src, dst);
        self.code.emit_u8(imm);
    }

    pub fn emit_shrd_rr_cl(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, src, dst);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0xAD);
        self.emit_modrm_rr(src, dst);
    }

    pub fn emit_shld_mr_disp(
        &mut self,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        src: PhysReg,
        imm: Option<u8>,
        width: OpWidth,
    ) {
        self.emit_rex_for_width_mem_reg(width, src, base, None);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(if imm.is_some() { 0xA4 } else { 0xA5 });
        self.emit_modrm_mem_disp(src, base, disp, disp_size);
        if let Some(val) = imm {
            self.code.emit_u8(val);
        }
    }

    pub fn emit_shld_mr_sib_disp(
        &mut self,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
        src: PhysReg,
        imm: Option<u8>,
        width: OpWidth,
    ) {
        let base_reg = base.unwrap_or(PhysReg::Rbp);
        self.emit_rex_for_width_mem_reg(width, src, base_reg, Some(index));
        self.code.emit_u8(0x0F);
        self.code.emit_u8(if imm.is_some() { 0xA4 } else { 0xA5 });
        self.emit_modrm_sib_disp(src, base, index, scale, disp, disp_size);
        if let Some(val) = imm {
            self.code.emit_u8(val);
        }
    }

    pub fn emit_shld_mr_abs(&mut self, addr: u64, src: PhysReg, imm: Option<u8>, width: OpWidth) {
        self.emit_rex_for_width_mem_reg(width, src, PhysReg::Rbp, None);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(if imm.is_some() { 0xA4 } else { 0xA5 });
        self.emit_modrm_abs(src, addr);
        if let Some(val) = imm {
            self.code.emit_u8(val);
        }
    }

    pub fn emit_shld_mr_pcrel(
        &mut self,
        disp: i32,
        src: PhysReg,
        imm: Option<u8>,
        width: OpWidth,
    ) -> usize {
        self.emit_rex_for_width_mem_reg(width, src, PhysReg::Rbp, None);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(if imm.is_some() { 0xA4 } else { 0xA5 });
        let offset = self.emit_modrm_pcrel(src, disp);
        if let Some(val) = imm {
            self.code.emit_u8(val);
        }
        offset
    }

    pub fn emit_shrd_mr_disp(
        &mut self,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        src: PhysReg,
        imm: Option<u8>,
        width: OpWidth,
    ) {
        self.emit_rex_for_width_mem_reg(width, src, base, None);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(if imm.is_some() { 0xAC } else { 0xAD });
        self.emit_modrm_mem_disp(src, base, disp, disp_size);
        if let Some(val) = imm {
            self.code.emit_u8(val);
        }
    }

    pub fn emit_shrd_mr_sib_disp(
        &mut self,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
        src: PhysReg,
        imm: Option<u8>,
        width: OpWidth,
    ) {
        let base_reg = base.unwrap_or(PhysReg::Rbp);
        self.emit_rex_for_width_mem_reg(width, src, base_reg, Some(index));
        self.code.emit_u8(0x0F);
        self.code.emit_u8(if imm.is_some() { 0xAC } else { 0xAD });
        self.emit_modrm_sib_disp(src, base, index, scale, disp, disp_size);
        if let Some(val) = imm {
            self.code.emit_u8(val);
        }
    }

    pub fn emit_shrd_mr_abs(&mut self, addr: u64, src: PhysReg, imm: Option<u8>, width: OpWidth) {
        self.emit_rex_for_width_mem_reg(width, src, PhysReg::Rbp, None);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(if imm.is_some() { 0xAC } else { 0xAD });
        self.emit_modrm_abs(src, addr);
        if let Some(val) = imm {
            self.code.emit_u8(val);
        }
    }

    pub fn emit_shrd_mr_pcrel(
        &mut self,
        disp: i32,
        src: PhysReg,
        imm: Option<u8>,
        width: OpWidth,
    ) -> usize {
        self.emit_rex_for_width_mem_reg(width, src, PhysReg::Rbp, None);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(if imm.is_some() { 0xAC } else { 0xAD });
        let offset = self.emit_modrm_pcrel(src, disp);
        if let Some(val) = imm {
            self.code.emit_u8(val);
        }
        offset
    }

    // ========================================================================
    // Multiply/Divide
    // ========================================================================

    /// IMUL r, r/m (two-operand form, dst = dst * src)
    pub fn emit_imul_rr(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, dst, src);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0xAF);
        self.emit_modrm_rr(dst, src);
    }

    pub fn emit_imul_immediate(&mut self, imm: i32, width: OpWidth, use_imm8: bool) {
        if use_imm8 {
            self.code.emit_i8(imm as i8);
        } else if width == OpWidth::W16 {
            self.code.emit_u16(imm as u16);
        } else {
            self.code.emit_i32(imm);
        }
    }

    /// IMUL r, r/m using a base-plus-displacement memory source.
    pub fn emit_imul_rm_disp(
        &mut self,
        dst: PhysReg,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        width: OpWidth,
    ) {
        self.emit_rex_for_width_mem_reg(width, dst, base, None);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0xAF);
        self.emit_modrm_mem_disp(dst, base, disp, disp_size);
    }

    /// IMUL r, r/m, imm (three-operand form)
    pub fn emit_imul_rri(&mut self, dst: PhysReg, src: PhysReg, imm: i32, width: OpWidth) {
        self.emit_rex_for_width(width, dst, src);
        let use_imm8 = (-128..=127).contains(&imm);
        self.code.emit_u8(if use_imm8 { 0x6B } else { 0x69 });
        self.emit_modrm_rr(dst, src);
        self.emit_imul_immediate(imm, width, use_imm8);
    }

    pub fn emit_imul_rri_force(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        imm: i32,
        width: OpWidth,
        use_imm8: bool,
    ) {
        self.emit_rex_for_width(width, dst, src);
        self.code.emit_u8(if use_imm8 { 0x6B } else { 0x69 });
        self.emit_modrm_rr(dst, src);
        self.emit_imul_immediate(imm, width, use_imm8);
    }

    pub fn emit_imul_rmi_disp(
        &mut self,
        dst: PhysReg,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        imm: i32,
        width: OpWidth,
        use_imm8: bool,
    ) {
        self.emit_rex_for_width_mem_reg(width, dst, base, None);
        self.code.emit_u8(if use_imm8 { 0x6B } else { 0x69 });
        self.emit_modrm_mem_disp(dst, base, disp, disp_size);
        self.emit_imul_immediate(imm, width, use_imm8);
    }

    pub fn emit_imul_rmi_sib_disp(
        &mut self,
        dst: PhysReg,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
        imm: i32,
        width: OpWidth,
        use_imm8: bool,
    ) {
        let base_reg = base.unwrap_or(PhysReg::Rbp);
        self.emit_rex_for_width_mem_reg(width, dst, base_reg, Some(index));
        self.code.emit_u8(if use_imm8 { 0x6B } else { 0x69 });
        self.emit_modrm_sib_disp(dst, base, index, scale, disp, disp_size);
        self.emit_imul_immediate(imm, width, use_imm8);
    }

    pub fn emit_imul_rmi_abs(
        &mut self,
        dst: PhysReg,
        addr: u64,
        imm: i32,
        width: OpWidth,
        use_imm8: bool,
    ) {
        self.emit_rex_for_width_mem_reg(width, dst, PhysReg::Rbp, None);
        self.code.emit_u8(if use_imm8 { 0x6B } else { 0x69 });
        self.emit_modrm_abs(dst, addr);
        self.emit_imul_immediate(imm, width, use_imm8);
    }

    pub fn emit_imul_rmi_pcrel(
        &mut self,
        dst: PhysReg,
        disp: i32,
        imm: i32,
        width: OpWidth,
        use_imm8: bool,
    ) -> usize {
        self.emit_rex_for_width_mem_reg(width, dst, PhysReg::Rbp, None);
        self.code.emit_u8(if use_imm8 { 0x6B } else { 0x69 });
        let offset = self.emit_modrm_pcrel(dst, disp);
        self.emit_imul_immediate(imm, width, use_imm8);
        offset
    }

    /// MUL r/m (unsigned, RDX:RAX = RAX * r/m)
    pub fn emit_mul(&mut self, src: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, src);

        let opcode = match width {
            OpWidth::W8 => 0xF6,
            _ => 0xF7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, 4, src);
    }

    /// IMUL r/m (signed, RDX:RAX = RAX * r/m)
    pub fn emit_imul(&mut self, src: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, src);

        let opcode = match width {
            OpWidth::W8 => 0xF6,
            _ => 0xF7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, 5, src);
    }

    /// DIV r/m (unsigned)
    pub fn emit_div(&mut self, src: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, src);

        let opcode = match width {
            OpWidth::W8 => 0xF6,
            _ => 0xF7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, 6, src);
    }

    /// IDIV r/m (signed)
    pub fn emit_idiv(&mut self, src: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, src);

        let opcode = match width {
            OpWidth::W8 => 0xF6,
            _ => 0xF7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, 7, src);
    }

    /// CQO (sign-extend RAX into RDX:RAX)
    pub fn emit_cqo(&mut self) {
        self.code.emit_u8(0x48); // REX.W
        self.code.emit_u8(0x99);
    }

    /// CDQ (sign-extend EAX into EDX:EAX)
    pub fn emit_cdq(&mut self) {
        self.code.emit_u8(0x99);
    }

    /// CWD (sign-extend AX into DX:AX)
    pub fn emit_cwd(&mut self) {
        self.code.emit_u8(0x66);
        self.code.emit_u8(0x99);
    }

    /// XOR RDX, RDX (zero RDX for unsigned division)
    pub fn emit_zero_rdx(&mut self) {
        self.emit_xor_rr(PhysReg::Rdx, PhysReg::Rdx, OpWidth::W64);
    }
}
