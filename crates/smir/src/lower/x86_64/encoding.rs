//! REX prefixes, immediates and memory addressing.

use super::X86Emitter;
use crate::ir::types::{DispSize, OpWidth};
use crate::lower::CodeBuffer;
use crate::lower::regalloc::PhysReg;

impl<'a> X86Emitter<'a> {
    pub fn new(code: &'a mut CodeBuffer) -> Self {
        Self { code }
    }

    // ========================================================================
    // REX Prefix
    // ========================================================================

    /// Emit REX prefix if needed
    /// REX = 0100WRXB where:
    /// - W: 64-bit operand size
    /// - R: ModRM.reg extension
    /// - X: SIB.index extension
    /// - B: ModRM.rm or SIB.base extension
    pub fn emit_rex(&mut self, w: bool, r: PhysReg, x: Option<PhysReg>, b: PhysReg) {
        let mut rex = 0x40u8;
        if w {
            rex |= 0x08;
        }
        if r.is_extended() {
            rex |= 0x04;
        }
        if x.map_or(false, |reg| reg.is_extended()) {
            rex |= 0x02;
        }
        if b.is_extended() {
            rex |= 0x01;
        }
        if rex != 0x40 {
            self.code.emit_u8(rex);
        }
    }

    pub fn emit_rex_force(&mut self, w: bool, r: PhysReg, x: Option<PhysReg>, b: PhysReg) {
        let mut rex = 0x40u8;
        if w {
            rex |= 0x08;
        }
        if r.is_extended() {
            rex |= 0x04;
        }
        if x.map_or(false, |reg| reg.is_extended()) {
            rex |= 0x02;
        }
        if b.is_extended() {
            rex |= 0x01;
        }
        self.code.emit_u8(rex);
    }

    /// Emit REX prefix for 64-bit operation with single register
    pub fn emit_rex_w(&mut self, reg: PhysReg) {
        let mut rex = 0x48u8; // REX.W
        if reg.is_extended() {
            rex |= 0x01; // REX.B
        }
        self.code.emit_u8(rex);
    }

    /// Emit REX prefix for two-register operation
    pub fn emit_rex_rr(&mut self, w: bool, reg: PhysReg, rm: PhysReg) {
        self.emit_rex(w, reg, None, rm);
    }

    /// Emit optional REX for width
    pub fn emit_rex_for_width(&mut self, width: OpWidth, r: PhysReg, rm: PhysReg) {
        match width {
            OpWidth::W64 => self.emit_rex_rr(true, r, rm),
            OpWidth::W32 => {
                // Only need REX if using extended registers
                if r.is_extended() || rm.is_extended() {
                    self.emit_rex_rr(false, r, rm);
                }
            }
            OpWidth::W16 => {
                self.code.emit_u8(0x66); // Operand size prefix
                if r.is_extended() || rm.is_extended() {
                    self.emit_rex_rr(false, r, rm);
                }
            }
            OpWidth::W8 => {
                // Need REX for SPL, BPL, SIL, DIL or extended registers
                if r.is_extended()
                    || rm.is_extended()
                    || matches!(r, PhysReg::Rsp | PhysReg::Rbp | PhysReg::Rsi | PhysReg::Rdi)
                    || matches!(
                        rm,
                        PhysReg::Rsp | PhysReg::Rbp | PhysReg::Rsi | PhysReg::Rdi
                    )
                {
                    if r.is_extended() || rm.is_extended() {
                        self.emit_rex_rr(false, r, rm);
                    } else {
                        self.emit_rex_force(false, r, None, rm);
                    }
                }
            }
            OpWidth::W128 => {
                // XMM operations handled separately
            }
        }
    }

    /// REX/operand-size prefix for a width-EXTENDING reg-reg op (movzx/movsx),
    /// where the destination and source widths differ. The destination width
    /// drives REX.W and the 0x66 prefix, but a W8 *source* in SPL/BPL/SIL/DIL
    /// still requires a REX prefix to be PRESENT — otherwise ModRM rm 4-7 selects
    /// the legacy high bytes AH/CH/DH/BH. `emit_rex_for_width` keys that rule on
    /// the single operand width, so it misses it here (it sees the wider dst).
    pub fn emit_rex_ext(
        &mut self,
        dst_width: OpWidth,
        src_width: OpWidth,
        dst: PhysReg,
        src: PhysReg,
    ) {
        if matches!(dst_width, OpWidth::W16) {
            self.code.emit_u8(0x66);
        }
        let w = matches!(dst_width, OpWidth::W64);
        let byte_src_needs_rex = matches!(src_width, OpWidth::W8)
            && matches!(
                src,
                PhysReg::Rsp | PhysReg::Rbp | PhysReg::Rsi | PhysReg::Rdi
            );
        if w || dst.is_extended() || src.is_extended() || byte_src_needs_rex {
            self.emit_rex_force(w, dst, None, src);
        }
    }

    pub fn emit_rex_for_width_mem(
        &mut self,
        width: OpWidth,
        base: PhysReg,
        index: Option<PhysReg>,
    ) {
        let needs_rex = base.is_extended() || index.map_or(false, |reg| reg.is_extended());
        match width {
            OpWidth::W64 => self.emit_rex(true, PhysReg::Rax, index, base),
            OpWidth::W32 => {
                if needs_rex {
                    self.emit_rex(false, PhysReg::Rax, index, base);
                }
            }
            OpWidth::W16 => {
                self.code.emit_u8(0x66);
                if needs_rex {
                    self.emit_rex(false, PhysReg::Rax, index, base);
                }
            }
            OpWidth::W8 => {
                if needs_rex {
                    self.emit_rex(false, PhysReg::Rax, index, base);
                }
            }
            OpWidth::W128 => {}
        }
    }

    pub fn emit_rex_for_mem(&mut self, base: PhysReg, index: Option<PhysReg>) {
        if base.is_extended() || index.map_or(false, |reg| reg.is_extended()) {
            self.emit_rex(false, PhysReg::Rax, index, base);
        }
    }

    pub fn emit_rex_for_width_mem_reg(
        &mut self,
        width: OpWidth,
        reg: PhysReg,
        base: PhysReg,
        index: Option<PhysReg>,
    ) {
        let needs_rex =
            reg.is_extended() || base.is_extended() || index.map_or(false, |r| r.is_extended());
        match width {
            OpWidth::W64 => self.emit_rex(true, reg, index, base),
            OpWidth::W32 => {
                if needs_rex {
                    self.emit_rex(false, reg, index, base);
                }
            }
            OpWidth::W16 => {
                self.code.emit_u8(0x66);
                if needs_rex {
                    self.emit_rex(false, reg, index, base);
                }
            }
            OpWidth::W8 => {
                if needs_rex
                    || matches!(
                        reg,
                        PhysReg::Rsp | PhysReg::Rbp | PhysReg::Rsi | PhysReg::Rdi
                    )
                {
                    if needs_rex {
                        self.emit_rex(false, reg, index, base);
                    } else {
                        self.emit_rex_force(false, reg, index, base);
                    }
                }
            }
            OpWidth::W128 => {}
        }
    }

    pub fn emit_rex_for_xmm(&mut self, reg: PhysReg, rm: PhysReg) {
        if reg.is_extended() || rm.is_extended() {
            self.emit_rex(false, reg, None, rm);
        }
    }

    pub fn emit_rex_for_xmm_mem(&mut self, reg: PhysReg, base: PhysReg, index: Option<PhysReg>) {
        let needs_rex =
            reg.is_extended() || base.is_extended() || index.map_or(false, |r| r.is_extended());
        if needs_rex {
            self.emit_rex(false, reg, index, base);
        }
    }

    pub fn emit_imm_by_width(&mut self, imm: i64, width: OpWidth) {
        match width {
            OpWidth::W8 => self.code.emit_u8(imm as u8),
            OpWidth::W16 => self.code.emit_u16(imm as u16),
            OpWidth::W32 => self.code.emit_u32(imm as u32),
            OpWidth::W64 => self.code.emit_i32(imm as i32),
            OpWidth::W128 => {
                debug_assert!(false, "x86 immediate cannot be emitted with OpWidth::W128");
            }
        }
    }

    // ========================================================================
    // ModR/M and SIB
    // ========================================================================

    /// Emit ModR/M byte
    /// ModR/M = mod(2) | reg(3) | rm(3)
    pub fn emit_modrm(&mut self, mode: u8, reg: PhysReg, rm: PhysReg) {
        let byte = (mode << 6) | (reg.low3() << 3) | rm.low3();
        self.code.emit_u8(byte);
    }

    /// Emit ModR/M for register-register operation (mod=11)
    pub fn emit_modrm_rr(&mut self, reg: PhysReg, rm: PhysReg) {
        self.emit_modrm(0b11, reg, rm);
    }

    /// Emit ModR/M with /digit extension
    pub fn emit_modrm_digit(&mut self, mode: u8, digit: u8, rm: PhysReg) {
        let byte = (mode << 6) | (digit << 3) | rm.low3();
        self.code.emit_u8(byte);
    }

    /// Emit SIB byte
    /// SIB = scale(2) | index(3) | base(3)
    pub fn emit_sib(&mut self, scale: u8, index: PhysReg, base: PhysReg) {
        let scale_bits = match scale {
            1 => 0b00,
            2 => 0b01,
            4 => 0b10,
            8 => 0b11,
            _ => 0b00,
        };
        let byte = (scale_bits << 6) | (index.low3() << 3) | base.low3();
        self.code.emit_u8(byte);
    }

    // ========================================================================
    // Memory Operand Encoding
    // ========================================================================

    /// Emit ModR/M and optional SIB for memory operand [base + disp]
    pub fn emit_modrm_mem(&mut self, reg: PhysReg, base: PhysReg, disp: i32) {
        self.emit_modrm_mem_disp(reg, base, disp, DispSize::Auto);
    }

    pub fn emit_modrm_mem_disp(
        &mut self,
        reg: PhysReg,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
    ) -> Option<usize> {
        // RSP/R12 needs SIB byte
        let needs_sib = base == PhysReg::Rsp || base == PhysReg::R12;

        // RBP/R13 with no displacement needs explicit disp8=0
        let force_disp = (base == PhysReg::Rbp || base == PhysReg::R13) && disp == 0;

        let (mode, disp_bytes) = match disp_size {
            DispSize::Auto => {
                if disp == 0 && !force_disp {
                    (0b00, 0) // [base]
                } else if disp >= -128 && disp <= 127 {
                    (0b01, 1) // [base + disp8]
                } else {
                    (0b10, 4) // [base + disp32]
                }
            }
            DispSize::Disp8 => (0b01, 1),
            DispSize::Disp32 => (0b10, 4),
        };

        if needs_sib {
            self.emit_modrm(mode, reg, PhysReg::Rsp); // rm=100 signals SIB
            self.emit_sib(1, PhysReg::Rsp, base); // index=RSP means no index
        } else {
            self.emit_modrm(mode, reg, base);
        }

        let disp_offset = if disp_bytes > 0 {
            let off = self.code.position();
            match disp_bytes {
                1 => self.code.emit_i8(disp as i8),
                4 => self.code.emit_i32(disp),
                _ => {}
            }
            Some(off)
        } else {
            None
        };

        disp_offset
    }

    /// Emit ModR/M for [base + index*scale + disp]
    pub fn emit_modrm_sib(
        &mut self,
        reg: PhysReg,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
    ) {
        self.emit_modrm_sib_disp(reg, base, index, scale, disp, DispSize::Auto);
    }

    pub fn emit_modrm_sib_disp(
        &mut self,
        reg: PhysReg,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
    ) -> Option<usize> {
        let (mode, base_reg, disp_bytes) = match base {
            Some(b) => match disp_size {
                DispSize::Auto => {
                    if disp == 0 && b != PhysReg::Rbp && b != PhysReg::R13 {
                        (0b00, b, 0)
                    } else if disp >= -128 && disp <= 127 {
                        (0b01, b, 1)
                    } else {
                        (0b10, b, 4)
                    }
                }
                DispSize::Disp8 => (0b01, b, 1),
                DispSize::Disp32 => (0b10, b, 4),
            },
            None => (0b00, PhysReg::Rbp, 4), // disp32 only mode
        };

        debug_assert_ne!(
            index,
            PhysReg::Rsp,
            "PhysReg::Rsp cannot be encoded as a SIB index register"
        );
        self.emit_modrm(mode, reg, PhysReg::Rsp); // rm=100 signals SIB
        self.emit_sib(scale, index, base_reg);

        let disp_offset = if disp_bytes > 0 {
            let off = self.code.position();
            match disp_bytes {
                1 => self.code.emit_i8(disp as i8),
                4 => self.code.emit_i32(disp),
                _ => {}
            }
            Some(off)
        } else {
            None
        };

        disp_offset
    }

    pub fn emit_modrm_pcrel(&mut self, reg: PhysReg, disp: i32) -> usize {
        // mod=00, rm=101 indicates RIP-relative
        self.emit_modrm(0b00, reg, PhysReg::Rbp);
        let off = self.code.position();
        self.code.emit_i32(disp);
        off
    }

    /// Emit ModR/M for absolute address [disp32] (no base, no index)
    /// Uses SIB mode with base=RBP (101), index=RSP (100) meaning no index
    pub fn emit_modrm_abs(&mut self, reg: PhysReg, addr: u64) {
        // ModR/M: mod=00, rm=100 (SIB follows)
        self.emit_modrm(0b00, reg, PhysReg::Rsp); // rm=100 signals SIB
        // SIB: scale=00, index=100 (none), base=101 (disp32)
        self.code.emit_u8(0x25); // scale=0, index=RSP(4), base=RBP(5)
        // 32-bit displacement (address)
        self.code.emit_u32(addr as u32);
    }
}
