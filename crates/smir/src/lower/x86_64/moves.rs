//! Register and memory moves with sign and zero extension.

use super::X86Emitter;
use crate::ir::ops::{X86RepMode, X86StringKind};
use crate::ir::types::{DispSize, MemWidth, OpWidth};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

impl<'a> X86Emitter<'a> {
    /// MOV r64, r64 (or r32/r16/r8)
    pub fn emit_mov_rr(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        if dst == src && width != OpWidth::W32 {
            // A same-register move is a true no-op for 8/16/64/128-bit widths,
            // but a 32-bit `mov eax, eax` ZERO-EXTENDS bits 63:32 (the canonical
            // x86-64 zero-extend idiom), so it must still be emitted.
            return;
        }

        self.emit_rex_for_width(width, src, dst);

        let opcode = match width {
            OpWidth::W8 => 0x88,
            _ => 0x89,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(src, dst);
    }

    /// MOV r/m, imm using ModR/M encoding
    pub fn emit_mov_rm_imm(&mut self, dst: PhysReg, imm: i64, width: OpWidth) {
        self.emit_rex_for_width(width, PhysReg::Rax, dst);

        let opcode = match width {
            OpWidth::W8 => 0xC6,
            _ => 0xC7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_digit(0b11, 0, dst);

        match width {
            OpWidth::W8 => self.code.emit_u8(imm as u8),
            OpWidth::W16 => self.code.emit_u16(imm as u16),
            OpWidth::W32 => self.code.emit_u32(imm as u32),
            OpWidth::W64 => self.code.emit_i32(imm as i32),
            OpWidth::W128 => {}
        }
    }

    /// MOV r64, imm64 (or r32, imm32 / etc.)
    pub fn emit_mov_ri(&mut self, dst: PhysReg, imm: i64, width: OpWidth) {
        match width {
            OpWidth::W64 => {
                if imm >= i32::MIN as i64 && imm <= i32::MAX as i64 {
                    // Use MOV r/m64, imm32 (sign-extended)
                    self.emit_rex_w(dst);
                    self.code.emit_u8(0xC7);
                    self.emit_modrm_digit(0b11, 0, dst);
                    self.code.emit_i32(imm as i32);
                } else {
                    // Full 64-bit immediate: MOV r64, imm64
                    self.emit_mov_ri_imm64(dst, imm);
                }
            }
            OpWidth::W32 => {
                if dst.is_extended() {
                    self.code.emit_u8(0x41); // REX.B
                }
                self.code.emit_u8(0xB8 + dst.low3());
                self.code.emit_u32(imm as u32);
            }
            OpWidth::W16 => {
                self.code.emit_u8(0x66); // Operand size prefix
                if dst.is_extended() {
                    self.code.emit_u8(0x41);
                }
                self.code.emit_u8(0xB8 + dst.low3());
                self.code.emit_u16(imm as u16);
            }
            OpWidth::W8 => {
                if dst.is_extended()
                    || matches!(
                        dst,
                        PhysReg::Rsp | PhysReg::Rbp | PhysReg::Rsi | PhysReg::Rdi
                    )
                {
                    self.code
                        .emit_u8(0x40 | if dst.is_extended() { 0x01 } else { 0 });
                }
                self.code.emit_u8(0xB0 + dst.low3());
                self.code.emit_u8(imm as u8);
            }
            OpWidth::W128 => {} // Not applicable
        }
    }

    /// MOV r64, imm64 (always use imm64 encoding)
    pub fn emit_mov_ri_imm64(&mut self, dst: PhysReg, imm: i64) {
        self.emit_rex_w(dst);
        self.code.emit_u8(0xB8 + dst.low3());
        self.code.emit_u64(imm as u64);
    }

    /// MOV r64, [base + disp]
    pub fn emit_mov_rm(&mut self, dst: PhysReg, base: PhysReg, disp: i32, width: OpWidth) {
        self.emit_mov_rm_disp(dst, base, disp, DispSize::Auto, width);
    }

    pub fn emit_mov_rm_disp(
        &mut self,
        dst: PhysReg,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        width: OpWidth,
    ) {
        self.emit_rex_for_width(width, dst, base);

        let opcode = match width {
            OpWidth::W8 => 0x8A,
            _ => 0x8B,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_mem_disp(dst, base, disp, disp_size);
    }

    pub fn emit_mov_mi_disp(
        &mut self,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        imm: i64,
        width: OpWidth,
    ) {
        self.emit_rex_for_width_mem(width, base, None);
        let opcode = match width {
            OpWidth::W8 => 0xC6,
            _ => 0xC7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_mem_disp(PhysReg::Rax, base, disp, disp_size);
        self.emit_imm_by_width(imm, width);
    }

    /// MOV [base + disp], r64
    pub fn emit_mov_mr(&mut self, base: PhysReg, disp: i32, src: PhysReg, width: OpWidth) {
        self.emit_mov_mr_disp(base, disp, DispSize::Auto, src, width);
    }

    pub fn emit_mov_mr_disp(
        &mut self,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        src: PhysReg,
        width: OpWidth,
    ) {
        self.emit_rex_for_width(width, src, base);

        let opcode = match width {
            OpWidth::W8 => 0x88,
            _ => 0x89,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_mem_disp(src, base, disp, disp_size);
    }

    /// MOV r64, [abs32] - Load from absolute 32-bit address
    pub fn emit_mov_rm_abs(&mut self, dst: PhysReg, addr: u64, width: OpWidth) {
        // REX prefix for width and extended registers
        // Note: we use Rax as placeholder for rm since we're using SIB mode
        self.emit_rex_for_width(width, dst, PhysReg::Rax);

        let opcode = match width {
            OpWidth::W8 => 0x8A,
            _ => 0x8B,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_abs(dst, addr);
    }

    pub fn emit_mov_mi_abs(&mut self, addr: u64, imm: i64, width: OpWidth) {
        self.emit_rex_for_width_mem(width, PhysReg::Rbp, None);
        let opcode = match width {
            OpWidth::W8 => 0xC6,
            _ => 0xC7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_abs(PhysReg::Rax, addr);
        self.emit_imm_by_width(imm, width);
    }

    /// MOV [abs32], r64 - Store to absolute 32-bit address
    pub fn emit_mov_mr_abs(&mut self, addr: u64, src: PhysReg, width: OpWidth) {
        // REX prefix for width and extended registers
        self.emit_rex_for_width(width, src, PhysReg::Rax);

        let opcode = match width {
            OpWidth::W8 => 0x88,
            _ => 0x89,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_abs(src, addr);
    }

    /// MOV r64, [base + index*scale + disp] - Load with SIB addressing
    pub fn emit_mov_rm_sib(
        &mut self,
        dst: PhysReg,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        width: OpWidth,
    ) {
        self.emit_mov_rm_sib_disp(dst, base, index, scale, disp, DispSize::Auto, width);
    }

    pub fn emit_mov_rm_sib_disp(
        &mut self,
        dst: PhysReg,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
        width: OpWidth,
    ) {
        if width == OpWidth::W16 {
            self.code.emit_u8(0x66);
        }
        // REX prefix - use index for the rm extension bit since it's in the SIB
        let base_for_rex = base.unwrap_or(PhysReg::Rax);
        let w = width == OpWidth::W64;
        if width == OpWidth::W8
            && !dst.is_extended()
            && !base_for_rex.is_extended()
            && !index.is_extended()
            && matches!(
                dst,
                PhysReg::Rsp | PhysReg::Rbp | PhysReg::Rsi | PhysReg::Rdi
            )
        {
            self.emit_rex_force(false, dst, Some(index), base_for_rex);
        } else {
            self.emit_rex(w, dst, Some(index), base_for_rex);
        }

        let opcode = match width {
            OpWidth::W8 => 0x8A,
            _ => 0x8B,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_sib_disp(dst, base, index, scale, disp, disp_size);
    }

    pub fn emit_mov_mi_sib_disp(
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
            OpWidth::W8 => 0xC6,
            _ => 0xC7,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_sib_disp(PhysReg::Rax, base, index, scale, disp, disp_size);
        self.emit_imm_by_width(imm, width);
    }

    /// MOV [base + index*scale + disp], r64 - Store with SIB addressing
    pub fn emit_mov_mr_sib(
        &mut self,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        src: PhysReg,
        width: OpWidth,
    ) {
        self.emit_mov_mr_sib_disp(base, index, scale, disp, DispSize::Auto, src, width);
    }

    pub fn emit_mov_mr_sib_disp(
        &mut self,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
        src: PhysReg,
        width: OpWidth,
    ) {
        if width == OpWidth::W16 {
            self.code.emit_u8(0x66);
        }
        let base_for_rex = base.unwrap_or(PhysReg::Rax);
        let w = width == OpWidth::W64;
        if width == OpWidth::W8
            && !src.is_extended()
            && !base_for_rex.is_extended()
            && !index.is_extended()
            && matches!(
                src,
                PhysReg::Rsp | PhysReg::Rbp | PhysReg::Rsi | PhysReg::Rdi
            )
        {
            self.emit_rex_force(false, src, Some(index), base_for_rex);
        } else {
            self.emit_rex(w, src, Some(index), base_for_rex);
        }

        let opcode = match width {
            OpWidth::W8 => 0x88,
            _ => 0x89,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_sib_disp(src, base, index, scale, disp, disp_size);
    }

    /// MOV r64, [rip + disp32]
    pub fn emit_mov_rm_pcrel(&mut self, dst: PhysReg, disp: i32, width: OpWidth) -> usize {
        self.emit_rex_for_width(width, dst, PhysReg::Rbp);

        let opcode = match width {
            OpWidth::W8 => 0x8A,
            _ => 0x8B,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_pcrel(dst, disp)
    }

    pub fn emit_mov_mi_pcrel(&mut self, disp: i32, width: OpWidth, imm: i64) -> usize {
        self.emit_rex_for_width_mem(width, PhysReg::Rbp, None);
        let opcode = match width {
            OpWidth::W8 => 0xC6,
            _ => 0xC7,
        };
        self.code.emit_u8(opcode);
        let offset = self.emit_modrm_pcrel(PhysReg::Rax, disp);
        self.emit_imm_by_width(imm, width);
        offset
    }

    /// MOV [rip + disp32], r64
    pub fn emit_mov_mr_pcrel(&mut self, disp: i32, src: PhysReg, width: OpWidth) -> usize {
        self.emit_rex_for_width(width, src, PhysReg::Rbp);

        let opcode = match width {
            OpWidth::W8 => 0x88,
            _ => 0x89,
        };
        self.code.emit_u8(opcode);
        self.emit_modrm_pcrel(src, disp)
    }

    /// REP STOS (store AL/AX/EAX/RAX to [RDI])
    pub fn emit_rep_stos(&mut self, width: MemWidth) {
        match width {
            MemWidth::B1 => {
                self.code.emit_bytes(&[0xF3, 0xAA]); // REP STOSB
            }
            MemWidth::B2 => {
                self.code.emit_bytes(&[0xF3, 0x66, 0xAB]); // REP STOSW
            }
            MemWidth::B4 => {
                self.code.emit_bytes(&[0xF3, 0xAB]); // REP STOSD
            }
            MemWidth::B8 => {
                self.code.emit_bytes(&[0xF3, 0x48, 0xAB]); // REP STOSQ
            }
            MemWidth::B16 | MemWidth::B32 | MemWidth::B64 => {}
        }
    }

    /// REP MOVS (move [RSI] -> [RDI])
    pub fn emit_rep_movs(&mut self, width: MemWidth) {
        match width {
            MemWidth::B1 => {
                self.code.emit_bytes(&[0xF3, 0xA4]); // REP MOVSB
            }
            MemWidth::B2 => {
                self.code.emit_bytes(&[0xF3, 0x66, 0xA5]); // REP MOVSW
            }
            MemWidth::B4 => {
                self.code.emit_bytes(&[0xF3, 0xA5]); // REP MOVSD
            }
            MemWidth::B8 => {
                self.code.emit_bytes(&[0xF3, 0x48, 0xA5]); // REP MOVSQ
            }
            MemWidth::B16 | MemWidth::B32 | MemWidth::B64 => {}
        }
    }

    /// Emit a scalar x86 string instruction in canonical prefix order.
    pub fn emit_x86_string(
        &mut self,
        kind: X86StringKind,
        rep: X86RepMode,
        width: MemWidth,
        address_width: OpWidth,
    ) -> Result<(), LowerError> {
        match address_width {
            OpWidth::W32 => self.code.emit_u8(0x67),
            OpWidth::W64 => {}
            _ => {
                return Err(LowerError::InvalidOperand {
                    op: "X86String".to_string(),
                    operand: format!("unsupported address width {address_width:?}"),
                });
            }
        }
        match rep {
            X86RepMode::None => {}
            X86RepMode::Rep | X86RepMode::Repe => self.code.emit_u8(0xF3),
            X86RepMode::Repne => self.code.emit_u8(0xF2),
        }

        let byte_form = width == MemWidth::B1;
        if !byte_form {
            match width {
                MemWidth::B2 => self.code.emit_u8(0x66),
                MemWidth::B4 => {}
                MemWidth::B8 => self.code.emit_u8(0x48),
                MemWidth::B1 => unreachable!(),
                MemWidth::B16 | MemWidth::B32 | MemWidth::B64 => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("X86String width {width:?}"),
                    });
                }
            }
        }

        let opcode = match (kind, byte_form) {
            (X86StringKind::Movs, true) => 0xA4,
            (X86StringKind::Movs, false) => 0xA5,
            (X86StringKind::Cmps, true) => 0xA6,
            (X86StringKind::Cmps, false) => 0xA7,
            (X86StringKind::Stos, true) => 0xAA,
            (X86StringKind::Stos, false) => 0xAB,
            (X86StringKind::Lods, true) => 0xAC,
            (X86StringKind::Lods, false) => 0xAD,
            (X86StringKind::Scas, true) => 0xAE,
            (X86StringKind::Scas, false) => 0xAF,
        };
        self.code.emit_u8(opcode);
        Ok(())
    }

    /// MOVZX r64, r/m8 or r/m16 (and MOV r32, r32 for W32->W64 / same-width).
    pub fn emit_movzx(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        src_width: OpWidth,
        dst_width: OpWidth,
    ) {
        match src_width {
            OpWidth::W8 => {
                if dst_width == OpWidth::W8 {
                    if dst != src {
                        self.emit_mov_rr(dst, src, OpWidth::W8);
                    }
                    return;
                }
                self.emit_rex_ext(dst_width, src_width, dst, src);
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xB6);
                self.emit_modrm_rr(dst, src);
            }
            OpWidth::W16 => {
                if dst_width == OpWidth::W16 {
                    if dst != src {
                        self.emit_mov_rr(dst, src, OpWidth::W16);
                    }
                    return;
                }
                self.emit_rex_ext(dst_width, src_width, dst, src);
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xB7);
                self.emit_modrm_rr(dst, src);
            }
            OpWidth::W32 => {
                // 32-bit MOV zero-extends automatically to 64-bit.
                self.emit_mov_rr(dst, src, OpWidth::W32);
            }
            OpWidth::W64 => {
                if dst != src {
                    self.emit_mov_rr(dst, src, OpWidth::W64);
                }
            }
            OpWidth::W128 => {}
        }
    }

    /// MOVSX r64, r/m8 or r/m16 or r/m32 (and MOV for same-width).
    pub fn emit_movsx(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        src_width: OpWidth,
        dst_width: OpWidth,
    ) {
        match src_width {
            OpWidth::W8 => {
                if dst_width == OpWidth::W8 {
                    if dst != src {
                        self.emit_mov_rr(dst, src, OpWidth::W8);
                    }
                    return;
                }
                self.emit_rex_ext(dst_width, src_width, dst, src);
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xBE);
                self.emit_modrm_rr(dst, src);
            }
            OpWidth::W16 => {
                if dst_width == OpWidth::W16 {
                    if dst != src {
                        self.emit_mov_rr(dst, src, OpWidth::W16);
                    }
                    return;
                }
                self.emit_rex_ext(dst_width, src_width, dst, src);
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xBF);
                self.emit_modrm_rr(dst, src);
            }
            OpWidth::W32 => {
                if dst_width == OpWidth::W32 {
                    self.emit_mov_rr(dst, src, OpWidth::W32);
                    return;
                }
                // MOVSXD r64, r/m32
                self.emit_rex_ext(dst_width, src_width, dst, src);
                self.code.emit_u8(0x63);
                self.emit_modrm_rr(dst, src);
            }
            OpWidth::W64 => {
                if dst != src {
                    self.emit_mov_rr(dst, src, OpWidth::W64);
                }
            }
            OpWidth::W128 => {}
        }
    }

    pub fn emit_movzx_rm_disp(
        &mut self,
        dst: PhysReg,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        src_width: OpWidth,
        dst_width: OpWidth,
    ) {
        if src_width == OpWidth::W32 {
            self.emit_rex_for_width_mem_reg(OpWidth::W32, dst, base, None);
            self.code.emit_u8(0x8B);
            self.emit_modrm_mem_disp(dst, base, disp, disp_size);
            return;
        }

        self.emit_rex_for_width_mem_reg(dst_width, dst, base, None);
        match src_width {
            OpWidth::W8 => {
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xB6);
            }
            OpWidth::W16 => {
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xB7);
            }
            _ => {}
        }
        self.emit_modrm_mem_disp(dst, base, disp, disp_size);
    }

    pub fn emit_movzx_rm_sib_disp(
        &mut self,
        dst: PhysReg,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
        src_width: OpWidth,
        dst_width: OpWidth,
    ) {
        let base_reg = base.unwrap_or(PhysReg::Rbp);
        if src_width == OpWidth::W32 {
            self.emit_rex_for_width_mem_reg(OpWidth::W32, dst, base_reg, Some(index));
            self.code.emit_u8(0x8B);
            self.emit_modrm_sib_disp(dst, base, index, scale, disp, disp_size);
            return;
        }

        self.emit_rex_for_width_mem_reg(dst_width, dst, base_reg, Some(index));
        match src_width {
            OpWidth::W8 => {
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xB6);
            }
            OpWidth::W16 => {
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xB7);
            }
            _ => {}
        }
        self.emit_modrm_sib_disp(dst, base, index, scale, disp, disp_size);
    }

    pub fn emit_movzx_rm_abs(
        &mut self,
        dst: PhysReg,
        addr: u64,
        src_width: OpWidth,
        dst_width: OpWidth,
    ) {
        if src_width == OpWidth::W32 {
            self.emit_rex_for_width(OpWidth::W32, dst, PhysReg::Rax);
            self.code.emit_u8(0x8B);
            self.emit_modrm_abs(dst, addr);
            return;
        }

        self.emit_rex_for_width(dst_width, dst, PhysReg::Rax);
        match src_width {
            OpWidth::W8 => {
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xB6);
            }
            OpWidth::W16 => {
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xB7);
            }
            _ => {}
        }
        self.emit_modrm_abs(dst, addr);
    }

    pub fn emit_movzx_rm_pcrel(
        &mut self,
        dst: PhysReg,
        disp: i32,
        src_width: OpWidth,
        dst_width: OpWidth,
    ) -> usize {
        if src_width == OpWidth::W32 {
            self.emit_rex_for_width(OpWidth::W32, dst, PhysReg::Rbp);
            self.code.emit_u8(0x8B);
            return self.emit_modrm_pcrel(dst, disp);
        }

        self.emit_rex_for_width(dst_width, dst, PhysReg::Rbp);
        match src_width {
            OpWidth::W8 => {
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xB6);
            }
            OpWidth::W16 => {
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xB7);
            }
            _ => {}
        }
        self.emit_modrm_pcrel(dst, disp)
    }

    pub fn emit_movsx_rm_disp(
        &mut self,
        dst: PhysReg,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        src_width: OpWidth,
        dst_width: OpWidth,
    ) {
        self.emit_rex_for_width_mem_reg(dst_width, dst, base, None);
        match src_width {
            OpWidth::W8 => {
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xBE);
            }
            OpWidth::W16 => {
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xBF);
            }
            OpWidth::W32 => {
                self.code.emit_u8(0x63);
            }
            _ => {}
        }
        self.emit_modrm_mem_disp(dst, base, disp, disp_size);
    }

    pub fn emit_movsx_rm_sib_disp(
        &mut self,
        dst: PhysReg,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
        src_width: OpWidth,
        dst_width: OpWidth,
    ) {
        let base_reg = base.unwrap_or(PhysReg::Rbp);
        self.emit_rex_for_width_mem_reg(dst_width, dst, base_reg, Some(index));
        match src_width {
            OpWidth::W8 => {
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xBE);
            }
            OpWidth::W16 => {
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xBF);
            }
            OpWidth::W32 => {
                self.code.emit_u8(0x63);
            }
            _ => {}
        }
        self.emit_modrm_sib_disp(dst, base, index, scale, disp, disp_size);
    }

    pub fn emit_movsx_rm_abs(
        &mut self,
        dst: PhysReg,
        addr: u64,
        src_width: OpWidth,
        dst_width: OpWidth,
    ) {
        self.emit_rex_for_width(dst_width, dst, PhysReg::Rax);
        match src_width {
            OpWidth::W8 => {
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xBE);
            }
            OpWidth::W16 => {
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xBF);
            }
            OpWidth::W32 => {
                self.code.emit_u8(0x63);
            }
            _ => {}
        }
        self.emit_modrm_abs(dst, addr);
    }

    pub fn emit_movsx_rm_pcrel(
        &mut self,
        dst: PhysReg,
        disp: i32,
        src_width: OpWidth,
        dst_width: OpWidth,
    ) -> usize {
        self.emit_rex_for_width(dst_width, dst, PhysReg::Rbp);
        match src_width {
            OpWidth::W8 => {
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xBE);
            }
            OpWidth::W16 => {
                self.code.emit_u8(0x0F);
                self.code.emit_u8(0xBF);
            }
            OpWidth::W32 => {
                self.code.emit_u8(0x63);
            }
            _ => {}
        }
        self.emit_modrm_pcrel(dst, disp)
    }
}
