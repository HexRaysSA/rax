//! Integer arithmetic and logic.

use super::X86Emitter;
use crate::ir::ops::X86AluEncoding;
use crate::ir::types::{DispSize, OpWidth};
use crate::lower::regalloc::PhysReg;

impl<'a> X86Emitter<'a> {
    /// Generic ALU r/m, r instruction
    pub fn emit_alu_rr(&mut self, opcode: u8, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, src, dst);

        let op = match width {
            OpWidth::W8 => opcode,
            _ => opcode + 1,
        };
        self.code.emit_u8(op);
        self.emit_modrm_rr(src, dst);
    }

    pub fn emit_alu_rr_dir(
        &mut self,
        opcode: u8,
        dst: PhysReg,
        src: PhysReg,
        width: OpWidth,
        encoding: X86AluEncoding,
    ) {
        if encoding == X86AluEncoding::RegRm {
            self.emit_rex_for_width(width, dst, src);
            let op = match width {
                OpWidth::W8 => opcode + 2,
                _ => opcode + 3,
            };
            self.code.emit_u8(op);
            self.emit_modrm_rr(dst, src);
        } else {
            self.emit_alu_rr(opcode, dst, src, width);
        }
    }

    pub fn alu_op_byte(opcode: u8, width: OpWidth, encoding: X86AluEncoding) -> u8 {
        match width {
            OpWidth::W8 => match encoding {
                X86AluEncoding::RegRm => opcode + 2,
                _ => opcode,
            },
            _ => match encoding {
                X86AluEncoding::RegRm => opcode + 3,
                _ => opcode + 1,
            },
        }
    }

    pub fn emit_alu_mem_disp(
        &mut self,
        opcode: u8,
        reg: PhysReg,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        width: OpWidth,
        encoding: X86AluEncoding,
    ) {
        self.emit_rex_for_width_mem_reg(width, reg, base, None);
        let op = Self::alu_op_byte(opcode, width, encoding);
        self.code.emit_u8(op);
        self.emit_modrm_mem_disp(reg, base, disp, disp_size);
    }

    pub fn emit_alu_mem_sib_disp(
        &mut self,
        opcode: u8,
        reg: PhysReg,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
        width: OpWidth,
        encoding: X86AluEncoding,
    ) {
        let base_reg = base.unwrap_or(PhysReg::Rbp);
        self.emit_rex_for_width_mem_reg(width, reg, base_reg, Some(index));
        let op = Self::alu_op_byte(opcode, width, encoding);
        self.code.emit_u8(op);
        self.emit_modrm_sib_disp(reg, base, index, scale, disp, disp_size);
    }

    pub fn emit_alu_mem_abs(
        &mut self,
        opcode: u8,
        reg: PhysReg,
        addr: u64,
        width: OpWidth,
        encoding: X86AluEncoding,
    ) {
        self.emit_rex_for_width_mem_reg(width, reg, PhysReg::Rbp, None);
        let op = Self::alu_op_byte(opcode, width, encoding);
        self.code.emit_u8(op);
        self.emit_modrm_abs(reg, addr);
    }

    pub fn emit_alu_mem_pcrel(
        &mut self,
        opcode: u8,
        reg: PhysReg,
        disp: i32,
        width: OpWidth,
        encoding: X86AluEncoding,
    ) -> usize {
        self.emit_rex_for_width_mem_reg(width, reg, PhysReg::Rbp, None);
        let op = Self::alu_op_byte(opcode, width, encoding);
        self.code.emit_u8(op);
        self.emit_modrm_pcrel(reg, disp)
    }

    /// Generic ALU r/m, imm instruction
    pub fn emit_alu_ri(&mut self, digit: u8, dst: PhysReg, imm: i64, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        match width {
            OpWidth::W8 => {
                self.code.emit_u8(0x80);
                self.emit_modrm_digit(0b11, digit, dst);
                self.code.emit_u8(imm as u8);
            }
            _ => {
                if imm >= -128 && imm <= 127 {
                    // Use sign-extended imm8
                    self.code.emit_u8(0x83);
                    self.emit_modrm_digit(0b11, digit, dst);
                    self.code.emit_i8(imm as i8);
                } else {
                    self.code.emit_u8(0x81);
                    self.emit_modrm_digit(0b11, digit, dst);
                    // Immediate width follows the operand: 16-bit op (0x66
                    // prefix) takes imm16, else imm32 (sign-extended for 64-bit).
                    // Emitting imm32 for a W16 op left 2 stray bytes that the CPU
                    // decoded as a separate instruction (`add [rax],al`).
                    if width == OpWidth::W16 {
                        self.code.emit_u16(imm as u16);
                    } else {
                        self.code.emit_i32(imm as i32);
                    }
                }
            }
        }
    }

    pub fn digit_reg(digit: u8) -> PhysReg {
        match digit & 0x7 {
            0 => PhysReg::Rax,
            1 => PhysReg::Rcx,
            2 => PhysReg::Rdx,
            3 => PhysReg::Rbx,
            4 => PhysReg::Rsp,
            5 => PhysReg::Rbp,
            6 => PhysReg::Rsi,
            _ => PhysReg::Rdi,
        }
    }

    pub fn emit_alu_mi_disp(
        &mut self,
        digit: u8,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        imm: i64,
        width: OpWidth,
    ) {
        self.emit_rex_for_width_mem(width, base, None);
        let reg = Self::digit_reg(digit);
        let use_imm8 = width != OpWidth::W8 && imm >= -128 && imm <= 127;
        let opcode = if width == OpWidth::W8 {
            0x80
        } else if use_imm8 {
            0x83
        } else {
            0x81
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_mem_disp(reg, base, disp, disp_size);
        if width == OpWidth::W8 || use_imm8 {
            self.code.emit_i8(imm as i8);
        } else if width == OpWidth::W16 {
            self.code.emit_u16(imm as u16);
        } else {
            self.code.emit_i32(imm as i32);
        }
    }

    pub fn emit_alu_mi_sib_disp(
        &mut self,
        digit: u8,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
        imm: i64,
        width: OpWidth,
    ) {
        let base_reg = base.unwrap_or(PhysReg::Rbp);
        self.emit_rex_for_width_mem(width, base_reg, Some(index));
        let reg = Self::digit_reg(digit);
        let use_imm8 = width != OpWidth::W8 && imm >= -128 && imm <= 127;
        let opcode = if width == OpWidth::W8 {
            0x80
        } else if use_imm8 {
            0x83
        } else {
            0x81
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_sib_disp(reg, base, index, scale, disp, disp_size);
        if width == OpWidth::W8 || use_imm8 {
            self.code.emit_i8(imm as i8);
        } else if width == OpWidth::W16 {
            self.code.emit_u16(imm as u16);
        } else {
            self.code.emit_i32(imm as i32);
        }
    }

    pub fn emit_alu_mi_abs(&mut self, digit: u8, addr: u64, imm: i64, width: OpWidth) {
        self.emit_rex_for_width_mem(width, PhysReg::Rbp, None);
        let reg = Self::digit_reg(digit);
        let use_imm8 = width != OpWidth::W8 && imm >= -128 && imm <= 127;
        let opcode = if width == OpWidth::W8 {
            0x80
        } else if use_imm8 {
            0x83
        } else {
            0x81
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_abs(reg, addr);
        if width == OpWidth::W8 || use_imm8 {
            self.code.emit_i8(imm as i8);
        } else if width == OpWidth::W16 {
            self.code.emit_u16(imm as u16);
        } else {
            self.code.emit_i32(imm as i32);
        }
    }

    pub fn emit_alu_mi_pcrel(&mut self, digit: u8, disp: i32, imm: i64, width: OpWidth) -> usize {
        self.emit_rex_for_width_mem(width, PhysReg::Rbp, None);
        let reg = Self::digit_reg(digit);
        let use_imm8 = width != OpWidth::W8 && imm >= -128 && imm <= 127;
        let opcode = if width == OpWidth::W8 {
            0x80
        } else if use_imm8 {
            0x83
        } else {
            0x81
        };
        self.code.emit_u8(opcode);
        let offset = self.emit_modrm_pcrel(reg, disp);
        if width == OpWidth::W8 || use_imm8 {
            self.code.emit_i8(imm as i8);
        } else if width == OpWidth::W16 {
            self.code.emit_u16(imm as u16);
        } else {
            self.code.emit_i32(imm as i32);
        }
        offset
    }

    pub fn emit_alu_acc_imm(&mut self, opcode: u8, imm: i64, width: OpWidth) {
        match width {
            OpWidth::W8 => {
                self.code.emit_u8(opcode);
                self.code.emit_u8(imm as u8);
            }
            OpWidth::W16 => {
                self.code.emit_u8(0x66);
                self.code.emit_u8(opcode + 1);
                self.code.emit_u16(imm as u16);
            }
            OpWidth::W32 => {
                self.code.emit_u8(opcode + 1);
                self.code.emit_u32(imm as u32);
            }
            OpWidth::W64 => {
                self.emit_rex_w(PhysReg::Rax);
                self.code.emit_u8(opcode + 1);
                self.code.emit_i32(imm as i32);
            }
            OpWidth::W128 => {}
        }
    }

    /// ADD r/m, r
    pub fn emit_add_rr(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.emit_alu_rr(0x00, dst, src, width);
    }

    /// ADD r/m, imm
    pub fn emit_add_ri(&mut self, dst: PhysReg, imm: i64, width: OpWidth) {
        self.emit_alu_ri(0, dst, imm, width);
    }

    /// SUB r/m, r
    pub fn emit_sub_rr(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.emit_alu_rr(0x28, dst, src, width);
    }

    /// SUB r/m, imm
    pub fn emit_sub_ri(&mut self, dst: PhysReg, imm: i64, width: OpWidth) {
        self.emit_alu_ri(5, dst, imm, width);
    }

    /// ADC r/m, r (add with carry)
    pub fn emit_adc_rr(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.emit_alu_rr(0x10, dst, src, width);
    }

    /// ADC r/m, imm
    pub fn emit_adc_ri(&mut self, dst: PhysReg, imm: i64, width: OpWidth) {
        self.emit_alu_ri(2, dst, imm, width);
    }

    /// SBB r/m, r (subtract with borrow)
    pub fn emit_sbb_rr(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.emit_alu_rr(0x18, dst, src, width);
    }

    /// SBB r/m, imm
    pub fn emit_sbb_ri(&mut self, dst: PhysReg, imm: i64, width: OpWidth) {
        self.emit_alu_ri(3, dst, imm, width);
    }

    /// AND r/m, r
    pub fn emit_and_rr(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.emit_alu_rr(0x20, dst, src, width);
    }

    /// AND r/m, imm
    pub fn emit_and_ri(&mut self, dst: PhysReg, imm: i64, width: OpWidth) {
        self.emit_alu_ri(4, dst, imm, width);
    }

    /// OR r/m, r
    pub fn emit_or_rr(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.emit_alu_rr(0x08, dst, src, width);
    }

    /// OR r/m, imm
    pub fn emit_or_ri(&mut self, dst: PhysReg, imm: i64, width: OpWidth) {
        self.emit_alu_ri(1, dst, imm, width);
    }

    /// XOR r/m, r
    pub fn emit_xor_rr(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.emit_alu_rr(0x30, dst, src, width);
    }

    /// XOR r/m, imm
    pub fn emit_xor_ri(&mut self, dst: PhysReg, imm: i64, width: OpWidth) {
        self.emit_alu_ri(6, dst, imm, width);
    }

    /// CMP r/m, r
    pub fn emit_cmp_rr(&mut self, op1: PhysReg, op2: PhysReg, width: OpWidth) {
        self.emit_alu_rr(0x38, op1, op2, width);
    }

    /// CMP r/m, imm
    pub fn emit_cmp_ri(&mut self, op1: PhysReg, imm: i64, width: OpWidth) {
        self.emit_alu_ri(7, op1, imm, width);
    }

    /// TEST r/m, r
    pub fn emit_test_rr(&mut self, op1: PhysReg, op2: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, op2, op1);

        let opcode = match width {
            OpWidth::W8 => 0x84,
            _ => 0x85,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(op2, op1);
    }

    /// TEST r/m, imm
    pub fn emit_test_ri(&mut self, op1: PhysReg, imm: i64, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, op1);
        self.code
            .emit_u8(if width == OpWidth::W8 { 0xF6 } else { 0xF7 });
        self.emit_modrm_digit(0b11, 0, op1);
        // TEST follows the operand width through W32; W64 alone uses the
        // architectural sign-extended imm32. Emitting four bytes for W16 made
        // the trailing 00 00 decode as `add byte ptr [rax],al`.
        self.emit_imm_by_width(imm, width);
    }

    pub fn emit_test_mr_disp(
        &mut self,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        reg: PhysReg,
        width: OpWidth,
    ) {
        self.emit_rex_for_width_mem_reg(width, reg, base, None);
        let opcode = match width {
            OpWidth::W8 => 0x84,
            _ => 0x85,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_mem_disp(reg, base, disp, disp_size);
    }

    pub fn emit_test_mr_sib_disp(
        &mut self,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
        reg: PhysReg,
        width: OpWidth,
    ) {
        let base_reg = base.unwrap_or(PhysReg::Rbp);
        self.emit_rex_for_width_mem_reg(width, reg, base_reg, Some(index));
        let opcode = match width {
            OpWidth::W8 => 0x84,
            _ => 0x85,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_sib_disp(reg, base, index, scale, disp, disp_size);
    }

    pub fn emit_test_mr_abs(&mut self, addr: u64, reg: PhysReg, width: OpWidth) {
        self.emit_rex_for_width_mem_reg(width, reg, PhysReg::Rbp, None);
        let opcode = match width {
            OpWidth::W8 => 0x84,
            _ => 0x85,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_abs(reg, addr);
    }

    pub fn emit_test_mr_pcrel(&mut self, disp: i32, reg: PhysReg, width: OpWidth) -> usize {
        self.emit_rex_for_width_mem_reg(width, reg, PhysReg::Rbp, None);
        let opcode = match width {
            OpWidth::W8 => 0x84,
            _ => 0x85,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_pcrel(reg, disp)
    }

    pub fn emit_test_mi_disp(
        &mut self,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        imm: i64,
        width: OpWidth,
    ) {
        self.emit_rex_for_width_mem(width, base, None);
        let opcode = match width {
            OpWidth::W8 => 0xF6,
            _ => 0xF7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_mem_disp(PhysReg::Rax, base, disp, disp_size);
        self.emit_imm_by_width(imm, width);
    }

    pub fn emit_test_mi_sib_disp(
        &mut self,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
        imm: i64,
        width: OpWidth,
    ) {
        let base_reg = base.unwrap_or(PhysReg::Rbp);
        self.emit_rex_for_width_mem(width, base_reg, Some(index));
        let opcode = match width {
            OpWidth::W8 => 0xF6,
            _ => 0xF7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_sib_disp(PhysReg::Rax, base, index, scale, disp, disp_size);
        self.emit_imm_by_width(imm, width);
    }

    pub fn emit_test_mi_abs(&mut self, addr: u64, imm: i64, width: OpWidth) {
        self.emit_rex_for_width_mem(width, PhysReg::Rbp, None);
        let opcode = match width {
            OpWidth::W8 => 0xF6,
            _ => 0xF7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_abs(PhysReg::Rax, addr);
        self.emit_imm_by_width(imm, width);
    }

    pub fn emit_test_mi_pcrel(&mut self, disp: i32, imm: i64, width: OpWidth) -> usize {
        self.emit_rex_for_width_mem(width, PhysReg::Rbp, None);
        let opcode = match width {
            OpWidth::W8 => 0xF6,
            _ => 0xF7,
        };
        self.code.emit_u8(opcode);
        let offset = self.emit_modrm_pcrel(PhysReg::Rax, disp);
        self.emit_imm_by_width(imm, width);
        offset
    }

    // ========================================================================
    // Unary ALU Instructions
    // ========================================================================

    /// NEG r/m
    pub fn emit_neg(&mut self, dst: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        let opcode = match width {
            OpWidth::W8 => 0xF6,
            _ => 0xF7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, 3, dst);
    }

    /// NOT r/m
    pub fn emit_not(&mut self, dst: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        let opcode = match width {
            OpWidth::W8 => 0xF6,
            _ => 0xF7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, 2, dst);
    }

    /// INC r/m
    pub fn emit_inc(&mut self, dst: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        let opcode = match width {
            OpWidth::W8 => 0xFE,
            _ => 0xFF,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, 0, dst);
    }

    /// DEC r/m
    pub fn emit_dec(&mut self, dst: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        let opcode = match width {
            OpWidth::W8 => 0xFE,
            _ => 0xFF,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, 1, dst);
    }

    pub fn emit_group3_m_disp(
        &mut self,
        digit: u8,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        width: OpWidth,
    ) {
        self.emit_rex_for_width_mem(width, base, None);
        let opcode = match width {
            OpWidth::W8 => 0xF6,
            _ => 0xF7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_mem_disp(Self::digit_reg(digit), base, disp, disp_size);
    }

    pub fn emit_group3_m_sib_disp(
        &mut self,
        digit: u8,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
        width: OpWidth,
    ) {
        let base_reg = base.unwrap_or(PhysReg::Rbp);
        self.emit_rex_for_width_mem(width, base_reg, Some(index));
        let opcode = match width {
            OpWidth::W8 => 0xF6,
            _ => 0xF7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_sib_disp(Self::digit_reg(digit), base, index, scale, disp, disp_size);
    }

    pub fn emit_group3_m_abs(&mut self, digit: u8, addr: u64, width: OpWidth) {
        self.emit_rex_for_width_mem(width, PhysReg::Rbp, None);
        let opcode = match width {
            OpWidth::W8 => 0xF6,
            _ => 0xF7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_abs(Self::digit_reg(digit), addr);
    }

    pub fn emit_group3_m_pcrel(&mut self, digit: u8, disp: i32, width: OpWidth) -> usize {
        self.emit_rex_for_width_mem(width, PhysReg::Rbp, None);
        let opcode = match width {
            OpWidth::W8 => 0xF6,
            _ => 0xF7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_pcrel(Self::digit_reg(digit), disp)
    }

    pub fn emit_group5_m_disp(&mut self, digit: u8, base: PhysReg, disp: i32, disp_size: DispSize) {
        self.emit_rex_for_mem(base, None);
        self.code.emit_u8(0xFF);
        self.emit_modrm_mem_disp(Self::digit_reg(digit), base, disp, disp_size);
    }

    pub fn emit_group5_m_sib_disp(
        &mut self,
        digit: u8,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
    ) {
        let base_reg = base.unwrap_or(PhysReg::Rbp);
        self.emit_rex_for_mem(base_reg, Some(index));
        self.code.emit_u8(0xFF);
        self.emit_modrm_sib_disp(Self::digit_reg(digit), base, index, scale, disp, disp_size);
    }

    pub fn emit_group5_m_abs(&mut self, digit: u8, addr: u64) {
        self.emit_rex_for_mem(PhysReg::Rbp, None);
        self.code.emit_u8(0xFF);
        self.emit_modrm_abs(Self::digit_reg(digit), addr);
    }

    pub fn emit_group5_m_pcrel(&mut self, digit: u8, disp: i32) -> usize {
        self.emit_rex_for_mem(PhysReg::Rbp, None);
        self.code.emit_u8(0xFF);
        self.emit_modrm_pcrel(Self::digit_reg(digit), disp)
    }
}
