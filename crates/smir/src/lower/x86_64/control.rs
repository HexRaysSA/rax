//! Stack, branches, flags and bit manipulation.

use super::{BitTestRegOp, X86Cond, X86Emitter};
use crate::ir::ops::{X86AdxKind, X86BlsKind, X86CountKind, X86SsePrefix};
use crate::ir::types::{DispSize, OpWidth};
use crate::lower::regalloc::PhysReg;

impl<'a> X86Emitter<'a> {
    /// PUSH r64
    pub fn emit_push(&mut self, src: PhysReg) {
        if src.is_extended() {
            self.code.emit_u8(0x41); // REX.B
        }
        self.code.emit_u8(0x50 + src.low3());
    }

    pub fn emit_push16(&mut self, src: PhysReg) {
        self.code.emit_u8(0x66);
        self.emit_push(src);
    }

    pub fn emit_push_imm8(&mut self, imm: i8) {
        self.code.emit_u8(0x6A);
        self.code.emit_i8(imm);
    }

    pub fn emit_push_imm8_16(&mut self, imm: i8) {
        self.code.emit_u8(0x66);
        self.emit_push_imm8(imm);
    }

    pub fn emit_push_imm16(&mut self, imm: i16) {
        self.code.emit_u8(0x66);
        self.code.emit_u8(0x68);
        self.code.emit_u16(imm as u16);
    }

    pub fn emit_push_imm32(&mut self, imm: i32) {
        self.code.emit_u8(0x68);
        self.code.emit_i32(imm);
    }

    /// POP r64
    pub fn emit_pop(&mut self, dst: PhysReg) {
        if dst.is_extended() {
            self.code.emit_u8(0x41); // REX.B
        }
        self.code.emit_u8(0x58 + dst.low3());
    }

    pub fn emit_pop16(&mut self, dst: PhysReg) {
        self.code.emit_u8(0x66);
        self.emit_pop(dst);
    }

    // ========================================================================
    // Control Flow
    // ========================================================================

    /// CALL rel32
    pub fn emit_call_rel32(&mut self, rel: i32) {
        self.code.emit_u8(0xE8);
        self.code.emit_i32(rel);
    }

    /// CALL r/m64
    pub fn emit_call_reg(&mut self, target: PhysReg) {
        if target.is_extended() {
            self.code.emit_u8(0x41); // REX.B
        }
        self.code.emit_u8(0xFF);
        self.emit_modrm_digit(0b11, 2, target);
    }

    /// RET
    pub fn emit_ret(&mut self) {
        self.code.emit_u8(0xC3);
    }

    /// RET imm16
    pub fn emit_ret_imm16(&mut self, imm: u16) {
        self.code.emit_u8(0xC2);
        self.code.emit_u16(imm);
    }

    /// JMP rel8
    pub fn emit_jmp_rel8(&mut self, rel: i8) {
        self.code.emit_u8(0xEB);
        self.code.emit_i8(rel);
    }

    /// JMP rel32
    pub fn emit_jmp_rel32(&mut self, rel: i32) {
        self.code.emit_u8(0xE9);
        self.code.emit_i32(rel);
    }

    /// JMP r/m64
    pub fn emit_jmp_reg(&mut self, target: PhysReg) {
        if target.is_extended() {
            self.code.emit_u8(0x41);
        }
        self.code.emit_u8(0xFF);
        self.emit_modrm_digit(0b11, 4, target);
    }

    /// Jcc rel8
    pub fn emit_jcc_rel8(&mut self, cond: X86Cond, rel: i8) {
        self.code.emit_u8(0x70 + cond as u8);
        self.code.emit_i8(rel);
    }

    /// Jcc rel32
    pub fn emit_jcc_rel32(&mut self, cond: X86Cond, rel: i32) {
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x80 + cond as u8);
        self.code.emit_i32(rel);
    }

    /// SETcc r/m8
    pub fn emit_setcc(&mut self, cond: X86Cond, dst: PhysReg) {
        // Need REX for certain registers
        if dst.is_extended()
            || matches!(
                dst,
                PhysReg::Rsp | PhysReg::Rbp | PhysReg::Rsi | PhysReg::Rdi
            )
        {
            self.code
                .emit_u8(0x40 | if dst.is_extended() { 0x01 } else { 0 });
        }
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x90 + cond as u8);
        self.emit_modrm_digit(0b11, 0, dst);
    }

    /// CMOVcc r, r/m
    pub fn emit_cmovcc(&mut self, cond: X86Cond, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, dst, src);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x40 + cond as u8);
        self.emit_modrm_rr(dst, src);
    }

    /// CMOVcc r, [base+disp]
    pub fn emit_cmovcc_rm_disp(
        &mut self,
        cond: X86Cond,
        dst: PhysReg,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        width: OpWidth,
    ) {
        self.emit_rex_for_width_mem_reg(width, dst, base, None);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x40 + cond as u8);
        self.emit_modrm_mem_disp(dst, base, disp, disp_size);
    }

    // ========================================================================
    // Miscellaneous
    // ========================================================================

    /// NOP (single-byte)
    pub fn emit_nop(&mut self) {
        self.code.emit_u8(0x90);
    }

    /// MFENCE
    pub fn emit_mfence(&mut self) {
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0xAE);
        self.code.emit_u8(0xF0);
    }

    /// CLC
    pub fn emit_clc(&mut self) {
        self.code.emit_u8(0xF8);
    }

    /// STC
    pub fn emit_stc(&mut self) {
        self.code.emit_u8(0xF9);
    }

    /// CMC
    pub fn emit_cmc(&mut self) {
        self.code.emit_u8(0xF5);
    }

    /// CLD
    pub fn emit_cld(&mut self) {
        self.code.emit_u8(0xFC);
    }

    /// STD
    pub fn emit_std(&mut self) {
        self.code.emit_u8(0xFD);
    }

    /// Multi-byte NOP
    pub fn emit_nop_n(&mut self, n: usize) {
        // Use optimal multi-byte NOPs
        let mut remaining = n;
        while remaining > 0 {
            match remaining {
                1 => {
                    self.code.emit_u8(0x90);
                    remaining -= 1;
                }
                2 => {
                    self.code.emit_bytes(&[0x66, 0x90]);
                    remaining -= 2;
                }
                3 => {
                    self.code.emit_bytes(&[0x0F, 0x1F, 0x00]);
                    remaining -= 3;
                }
                4 => {
                    self.code.emit_bytes(&[0x0F, 0x1F, 0x40, 0x00]);
                    remaining -= 4;
                }
                5 => {
                    self.code.emit_bytes(&[0x0F, 0x1F, 0x44, 0x00, 0x00]);
                    remaining -= 5;
                }
                6 => {
                    self.code.emit_bytes(&[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00]);
                    remaining -= 6;
                }
                7 => {
                    self.code
                        .emit_bytes(&[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00]);
                    remaining -= 7;
                }
                8 => {
                    self.code
                        .emit_bytes(&[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00]);
                    remaining -= 8;
                }
                _ => {
                    self.code
                        .emit_bytes(&[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00]);
                    remaining -= 9;
                }
            }
        }
    }

    /// INT3 (breakpoint)
    pub fn emit_int3(&mut self) {
        self.code.emit_u8(0xCC);
    }

    /// UD2 (undefined instruction)
    pub fn emit_ud2(&mut self) {
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x0B);
    }

    /// LEA r64, [base + disp]
    pub fn emit_lea(&mut self, dst: PhysReg, base: PhysReg, disp: i32) {
        self.emit_lea_disp(dst, base, disp, DispSize::Auto);
    }

    pub fn emit_lea_disp(&mut self, dst: PhysReg, base: PhysReg, disp: i32, disp_size: DispSize) {
        self.emit_lea_disp_width(dst, base, disp, disp_size, OpWidth::W64);
    }

    pub fn emit_lea_disp_width(
        &mut self,
        dst: PhysReg,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        width: OpWidth,
    ) {
        self.emit_rex_for_width_mem_reg(width, dst, base, None);
        self.code.emit_u8(0x8D);
        self.emit_modrm_mem_disp(dst, base, disp, disp_size);
    }

    /// LEA r64, [base + index*scale + disp]
    pub fn emit_lea_sib(
        &mut self,
        dst: PhysReg,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
    ) {
        self.emit_lea_sib_disp(dst, base, index, scale, disp, DispSize::Auto);
    }

    pub fn emit_lea_sib_disp(
        &mut self,
        dst: PhysReg,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
    ) {
        self.emit_lea_sib_disp_width(dst, base, index, scale, disp, disp_size, OpWidth::W64);
    }

    pub fn emit_lea_sib_disp_width(
        &mut self,
        dst: PhysReg,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
        width: OpWidth,
    ) {
        self.emit_rex_for_width_mem_reg(width, dst, base.unwrap_or(PhysReg::Rbp), Some(index));
        self.code.emit_u8(0x8D);
        self.emit_modrm_sib_disp(dst, base, index, scale, disp, disp_size);
    }

    /// LEA r64, [rip + disp32]
    pub fn emit_lea_pcrel(&mut self, dst: PhysReg, disp: i32) -> usize {
        self.emit_lea_pcrel_width(dst, disp, OpWidth::W64)
    }

    pub fn emit_lea_pcrel_width(&mut self, dst: PhysReg, disp: i32, width: OpWidth) -> usize {
        self.emit_rex_for_width_mem_reg(width, dst, PhysReg::Rbp, None);
        self.code.emit_u8(0x8D);
        self.emit_modrm_pcrel(dst, disp)
    }

    /// XCHG register, register.
    pub fn emit_xchg(&mut self, r1: PhysReg, r2: PhysReg, width: OpWidth) {
        if width != OpWidth::W8 && r1 != r2 && (r1 == PhysReg::Rax || r2 == PhysReg::Rax) {
            let other = if r1 == PhysReg::Rax { r2 } else { r1 };
            // 90+rd extends its opcode-encoded register with REX.B, not REX.R.
            self.emit_rex_for_width(width, PhysReg::Rax, other);
            self.code.emit_u8(0x90 + other.low3());
            return;
        }

        self.emit_rex_for_width(width, r1, r2);

        let opcode = match width {
            OpWidth::W8 => 0x86,
            _ => 0x87,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(r1, r2);
    }

    /// BSWAP r64/r32
    pub fn emit_bswap(&mut self, reg: PhysReg, width: OpWidth) {
        match width {
            OpWidth::W64 => {
                self.emit_rex_w(reg);
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xC8 + reg.low3());
            }
            OpWidth::W32 => {
                if reg.is_extended() {
                    self.code.emit_u8(0x41);
                }
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xC8 + reg.low3());
            }
            _ => {
                debug_assert!(
                    false,
                    "BSWAP only supports W32 and W64; callers must use try_emit_bswap"
                );
            }
        }
    }

    /// BT/BTS/BTR/BTC r/m, r. The register operand supplies the bit index.
    pub fn emit_bit_test_rr(
        &mut self,
        kind: BitTestRegOp,
        operand: PhysReg,
        index: PhysReg,
        width: OpWidth,
    ) {
        self.emit_rex_for_width(width, index, operand);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(kind.register_opcode());
        self.emit_modrm_rr(index, operand);
    }

    /// Group-8 BT/BTS/BTR/BTC r/m, imm8.
    pub fn emit_bit_test_ri(
        &mut self,
        kind: BitTestRegOp,
        operand: PhysReg,
        index: u8,
        width: OpWidth,
    ) {
        self.emit_rex_for_width(width, PhysReg::Rax, operand);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0xBA);
        self.emit_modrm_digit(0b11, kind.immediate_digit(), operand);
        self.code.emit_u8(index);
    }

    /// Group-8 BT/BTS/BTR/BTC [base + disp], imm8.
    pub fn emit_bit_test_mi_disp(
        &mut self,
        kind: BitTestRegOp,
        base: PhysReg,
        disp: i32,
        index: u8,
        width: OpWidth,
    ) {
        self.emit_rex_for_width_mem(width, base, None);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0xBA);
        self.emit_modrm_mem_disp(
            Self::digit_reg(kind.immediate_digit()),
            base,
            disp,
            DispSize::Auto,
        );
        self.code.emit_u8(index);
    }

    /// CRC32 r32/r64, r/m8/r/m16/r/m32/r/m64 (SSE4.2).
    pub fn emit_crc32_rr(&mut self, dst: PhysReg, data: PhysReg, data_width: OpWidth) {
        self.code.emit_u8(0xF2);
        self.emit_rex_for_width(data_width, dst, data);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x38);
        self.code.emit_u8(if data_width == OpWidth::W8 {
            0xF0
        } else {
            0xF1
        });
        self.emit_modrm_rr(dst, data);
    }

    /// RDRAND/RDSEED r16/r32/r64. The instructions define CF as the readiness
    /// result and clear OF/SF/ZF/AF/PF; every other RFLAGS bit is unchanged.
    pub fn emit_x86_random(&mut self, dst: PhysReg, width: OpWidth, seed: bool) {
        if width == OpWidth::W16 {
            self.code.emit_u8(0x66);
        }
        self.emit_rex(width == OpWidth::W64, PhysReg::Rax, None, dst);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0xC7);
        self.emit_modrm_digit(0b11, if seed { 7 } else { 6 }, dst);
    }

    /// CRC32 r32/r64, [base + disp] (SSE4.2).
    pub fn emit_crc32_rm(&mut self, dst: PhysReg, base: PhysReg, disp: i32, data_width: OpWidth) {
        self.code.emit_u8(0xF2);
        self.emit_rex_for_width_mem_reg(data_width, dst, base, None);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x38);
        self.code.emit_u8(if data_width == OpWidth::W8 {
            0xF0
        } else {
            0xF1
        });
        self.emit_modrm_mem_disp(dst, base, disp, DispSize::Auto);
    }

    /// BSF r, r/m
    pub fn emit_bsf(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, dst, src);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0xBC);
        self.emit_modrm_rr(dst, src);
    }

    /// BSR r, r/m
    pub fn emit_bsr(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.emit_rex_for_width(width, dst, src);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0xBD);
        self.emit_modrm_rr(dst, src);
    }

    /// BSF/BSR r, [base + disp].
    pub fn emit_bit_scan_rm(
        &mut self,
        reverse: bool,
        dst: PhysReg,
        base: PhysReg,
        disp: i32,
        width: OpWidth,
    ) {
        self.emit_rex_for_width_mem_reg(width, dst, base, None);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(if reverse { 0xBD } else { 0xBC });
        self.emit_modrm_mem_disp(dst, base, disp, DispSize::Auto);
    }

    /// LZCNT r, r/m (requires LZCNT support)
    pub fn emit_lzcnt(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.code.emit_u8(0xF3); // Rep prefix
        self.emit_rex_for_width(width, dst, src);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0xBD);
        self.emit_modrm_rr(dst, src);
    }

    /// TZCNT r, r/m (requires BMI1)
    pub fn emit_tzcnt(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.code.emit_u8(0xF3); // Rep prefix
        self.emit_rex_for_width(width, dst, src);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0xBC);
        self.emit_modrm_rr(dst, src);
    }

    /// POPCNT r, r/m
    pub fn emit_popcnt(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.code.emit_u8(0xF3); // Rep prefix
        self.emit_rex_for_width(width, dst, src);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0xB8);
        self.emit_modrm_rr(dst, src);
    }

    /// POPCNT/TZCNT/LZCNT r, [base + disp].
    pub fn emit_x86_count_rm(
        &mut self,
        kind: X86CountKind,
        dst: PhysReg,
        base: PhysReg,
        disp: i32,
        width: OpWidth,
    ) {
        self.code.emit_u8(0xF3);
        self.emit_rex_for_width_mem_reg(width, dst, base, None);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(match kind {
            X86CountKind::Popcnt => 0xB8,
            X86CountKind::Tzcnt => 0xBC,
            X86CountKind::Lzcnt => 0xBD,
        });
        self.emit_modrm_mem_disp(dst, base, disp, DispSize::Auto);
    }

    /// VEX.LZ.0F38.W{0,1} BMI r, r/m, vvvv
    pub fn emit_vex_bmi_rr(
        &mut self,
        opcode: u8,
        dst: PhysReg,
        src: PhysReg,
        control: PhysReg,
        width: OpWidth,
    ) {
        self.emit_vex_bmi_rr_pp(opcode, X86SsePrefix::None, dst, src, control, width);
    }

    pub fn emit_vex_bmi_rr_pp(
        &mut self,
        opcode: u8,
        pp: X86SsePrefix,
        dst: PhysReg,
        src: PhysReg,
        control: PhysReg,
        width: OpWidth,
    ) {
        let r = (dst.encoding() >> 3) & 0x1;
        let b = (src.encoding() >> 3) & 0x1;
        let vvvv = control.encoding() & 0x0f;
        let w = u8::from(width == OpWidth::W64);
        let pp = Self::vex_pp_bits(pp);

        self.code.emit_u8(0xC4);
        self.code
            .emit_u8((((r ^ 1) & 1) << 7) | (1 << 6) | (((b ^ 1) & 1) << 5) | 0x02);
        self.code
            .emit_u8((w << 7) | (((vvvv ^ 0x0f) & 0x0f) << 3) | pp);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(dst, src);
    }

    pub fn emit_vex_bmi_rm_disp_pp(
        &mut self,
        opcode: u8,
        pp: X86SsePrefix,
        dst: PhysReg,
        base: PhysReg,
        disp: i32,
        control: PhysReg,
        width: OpWidth,
    ) {
        let r = (dst.encoding() >> 3) & 0x1;
        let b = (base.encoding() >> 3) & 0x1;
        let vvvv = control.encoding() & 0x0f;
        let w = u8::from(width == OpWidth::W64);
        let pp = Self::vex_pp_bits(pp);

        self.code.emit_u8(0xC4);
        self.code
            .emit_u8((((r ^ 1) & 1) << 7) | (1 << 6) | (((b ^ 1) & 1) << 5) | 0x02);
        self.code
            .emit_u8((w << 7) | (((vvvv ^ 0x0f) & 0x0f) << 3) | pp);
        self.code.emit_u8(opcode);
        self.emit_modrm_mem_disp(dst, base, disp, DispSize::Auto);
    }

    /// VEX.LZ.0F38.F3 /1..=/3 BLSR/BLSMSK/BLSI r, r/m.
    pub fn emit_vex_bls_rr(
        &mut self,
        kind: X86BlsKind,
        dst: PhysReg,
        src: PhysReg,
        width: OpWidth,
    ) {
        let group = match kind {
            X86BlsKind::Blsr => 1,
            X86BlsKind::Blsmsk => 2,
            X86BlsKind::Blsi => 3,
        };
        let b = (src.encoding() >> 3) & 0x1;
        let vvvv = dst.encoding() & 0x0f;
        let w = u8::from(width == OpWidth::W64);

        self.code.emit_u8(0xC4);
        self.code
            .emit_u8((1 << 7) | (1 << 6) | (((b ^ 1) & 1) << 5) | 0x02);
        self.code.emit_u8((w << 7) | (((vvvv ^ 0x0f) & 0x0f) << 3));
        self.code.emit_u8(0xF3);
        self.code.emit_u8(0xC0 | (group << 3) | src.low3());
    }

    /// ADCX/ADOX r, r/m (requires ADX support).
    pub fn emit_adx_rr(&mut self, kind: X86AdxKind, dst: PhysReg, src: PhysReg, width: OpWidth) {
        self.code.emit_u8(match kind {
            X86AdxKind::Adcx => 0x66,
            X86AdxKind::Adox => 0xF3,
        });
        self.emit_rex_for_width(width, dst, src);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x38);
        self.code.emit_u8(0xF6);
        self.emit_modrm_rr(dst, src);
    }

    /// ADCX/ADOX r, [rsp], used to preserve a source destroyed by the
    /// three-operand-to-two-operand destination move.
    pub fn emit_adx_rsp_mem(&mut self, kind: X86AdxKind, dst: PhysReg, width: OpWidth) {
        self.code.emit_u8(match kind {
            X86AdxKind::Adcx => 0x66,
            X86AdxKind::Adox => 0xF3,
        });
        self.emit_rex_for_width(width, dst, PhysReg::Rsp);
        self.code.emit_u8(0x0F);
        self.code.emit_u8(0x38);
        self.code.emit_u8(0xF6);
        self.code.emit_u8((dst.low3() << 3) | 0x04);
        self.code.emit_u8(0x24);
    }
}
