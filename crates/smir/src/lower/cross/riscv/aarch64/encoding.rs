use super::*;

impl RiscVAarch64Lowerer {
    pub(super) fn emit(&mut self, word: u32) {
        self.code.emit_u32(word);
    }

    pub(super) fn sf(width: OpWidth) -> Result<u32, LowerError> {
        match width {
            OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => Ok(0),
            OpWidth::W64 => Ok(1),
            OpWidth::W128 => Err(LowerError::UnsupportedOp {
                op: "RISC-V AArch64 scalar width W128".into(),
            }),
        }
    }

    pub(super) fn emit_mov_reg(
        &mut self,
        dst: u8,
        src: u8,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(width)?;
        self.emit(
            (sf << 31)
                | (0b01 << 29)
                | (0b01010 << 24)
                | (u32::from(src) << 16)
                | (31 << 5)
                | u32::from(dst),
        );
        Ok(())
    }

    pub(super) fn emit_mov_imm(
        &mut self,
        dst: u8,
        imm: i64,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let emit_width = if width == OpWidth::W64 {
            OpWidth::W64
        } else {
            OpWidth::W32
        };
        let sf = Self::sf(emit_width)?;
        let bits = if emit_width == OpWidth::W32 {
            u64::from(imm as u32)
        } else {
            imm as u64
        };
        let chunks = if sf == 0 { 2 } else { 4 };
        let mut emitted = false;
        for index in 0..chunks {
            let chunk = ((bits >> (index * 16)) & 0xffff) as u32;
            if !emitted || chunk != 0 {
                let opc = if emitted { 0b11 } else { 0b10 }; // MOVK / MOVZ
                self.emit(
                    (sf << 31)
                        | (opc << 29)
                        | (0b100101 << 23)
                        | ((index as u32) << 21)
                        | (chunk << 5)
                        | u32::from(dst),
                );
                emitted = true;
            }
        }
        Ok(())
    }

    pub(super) fn emit_addsub_reg(
        &mut self,
        dst: u8,
        left: u8,
        right: u8,
        subtract: bool,
        set_flags: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(width)?;
        self.emit(
            (sf << 31)
                | (u32::from(subtract) << 30)
                | (u32::from(set_flags) << 29)
                | (0b01011 << 24)
                | (u32::from(right) << 16)
                | (u32::from(left) << 5)
                | u32::from(dst),
        );
        Ok(())
    }

    pub(super) fn emit_addsub_imm(
        &mut self,
        dst: u8,
        src: u8,
        imm: u32,
        subtract: bool,
        set_flags: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if imm > 0xfff {
            return Err(LowerError::InvalidOperand {
                op: "RISC-V AArch64 add/sub immediate".into(),
                operand: format!("{imm:#x}"),
            });
        }
        let sf = Self::sf(width)?;
        self.emit(
            (sf << 31)
                | (u32::from(subtract) << 30)
                | (u32::from(set_flags) << 29)
                | (0b10001 << 24)
                | (imm << 10)
                | (u32::from(src) << 5)
                | u32::from(dst),
        );
        Ok(())
    }

    pub(super) fn emit_logic_reg(
        &mut self,
        dst: u8,
        left: u8,
        right: u8,
        opc: u32,
        invert_right: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(width)?;
        self.emit(
            (sf << 31)
                | (opc << 29)
                | (0b01010 << 24)
                | (u32::from(invert_right) << 21)
                | (u32::from(right) << 16)
                | (u32::from(left) << 5)
                | u32::from(dst),
        );
        Ok(())
    }

    pub(super) fn emit_bitfield(
        &mut self,
        dst: u8,
        src: u8,
        signed: bool,
        immr: u32,
        imms: u32,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(width)?;
        let opc = if signed { 0b00 } else { 0b10 };
        self.emit(
            (sf << 31)
                | (opc << 29)
                | (0b100110 << 23)
                | (sf << 22)
                | (immr << 16)
                | (imms << 10)
                | (u32::from(src) << 5)
                | u32::from(dst),
        );
        Ok(())
    }

    pub(super) fn emit_extract(
        &mut self,
        dst: u8,
        src: u8,
        amount: u32,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(width)?;
        self.emit(
            (sf << 31)
                | (0b100111 << 23)
                | (sf << 22)
                | (u32::from(src) << 16)
                | (amount << 10)
                | (u32::from(src) << 5)
                | u32::from(dst),
        );
        Ok(())
    }

    pub(super) fn emit_dp1(
        &mut self,
        dst: u8,
        src: u8,
        opcode: u32,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(width)?;
        self.emit(
            (sf << 31)
                | (0b1011010110 << 21)
                | (opcode << 10)
                | (u32::from(src) << 5)
                | u32::from(dst),
        );
        Ok(())
    }

    pub(super) fn emit_dp2(
        &mut self,
        dst: u8,
        left: u8,
        right: u8,
        opcode: u32,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(width)?;
        self.emit(
            (sf << 31)
                | (0b0011010110 << 21)
                | (u32::from(right) << 16)
                | (opcode << 10)
                | (u32::from(left) << 5)
                | u32::from(dst),
        );
        Ok(())
    }

    pub(super) fn emit_dp3(
        &mut self,
        dst: u8,
        left: u8,
        right: u8,
        addend: u8,
        op31: u32,
        subtract: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(width)?;
        self.emit(
            (sf << 31)
                | (0b11011 << 24)
                | (op31 << 21)
                | (u32::from(right) << 16)
                | (u32::from(subtract) << 15)
                | (u32::from(addend) << 10)
                | (u32::from(left) << 5)
                | u32::from(dst),
        );
        Ok(())
    }

    pub(super) fn emit_cond_select(
        &mut self,
        dst: u8,
        if_true: u8,
        if_false: u8,
        cond: u32,
        increment_false: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(width)?;
        self.emit(
            (sf << 31)
                | (0b11010100 << 21)
                | (u32::from(if_false) << 16)
                | (cond << 12)
                | (u32::from(increment_false) << 10)
                | (u32::from(if_true) << 5)
                | u32::from(dst),
        );
        Ok(())
    }

    pub(super) fn emit_ldst_unsigned(&mut self, rt: u8, rn: u8, load: bool, offset: u32) {
        debug_assert_eq!(offset & 7, 0);
        self.emit(
            (3 << 30)
                | (0b111 << 27)
                | (0b01 << 24)
                | (u32::from(load) << 22)
                | ((offset / 8) << 10)
                | (u32::from(rn) << 5)
                | u32::from(rt),
        );
    }

    fn emit_ldst_pair(&mut self, rt: u8, rt2: u8, rn: u8, load: bool, imm7: i32, mode: u32) {
        self.emit(
            (0b10 << 30)
                | (0b101 << 27)
                | (mode << 23)
                | (u32::from(load) << 22)
                | (((imm7 as u32) & 0x7f) << 15)
                | (u32::from(rt2) << 10)
                | (u32::from(rn) << 5)
                | u32::from(rt),
        );
    }

    pub(super) fn emit_blr(&mut self, reg: u8) {
        self.emit(0xd63f_0000 | (u32::from(reg) << 5));
    }

    pub(super) fn emit_prologue(&mut self) -> Result<(), LowerError> {
        self.emit_ldst_pair(29, 30, 31, false, -2, 0b11);
        self.emit_addsub_imm(29, 31, 0, false, false, OpWidth::W64)?;
        self.emit_ldst_pair(19, 20, 31, false, -2, 0b11);
        self.emit_mov_reg(STATE, 0, OpWidth::W64)?;
        if self.frame_size != 0 {
            self.emit_addsub_imm(31, 31, self.frame_size as u32, true, false, OpWidth::W64)?;
        }
        // Canonicalize the externally visible x0 slot on every native entry.
        self.emit_mov_imm(ACC, 0, OpWidth::W64)?;
        self.emit_ldst_unsigned(ACC, STATE, false, Regs::X_OFFSET as u32);
        Ok(())
    }

    pub(super) fn emit_epilogue(&mut self) -> Result<(), LowerError> {
        if self.frame_size != 0 {
            self.emit_addsub_imm(31, 31, self.frame_size as u32, false, false, OpWidth::W64)?;
        }
        self.emit_ldst_pair(19, 20, 31, true, 2, 0b01);
        self.emit_ldst_pair(29, 30, 31, true, 2, 0b01);
        self.emit(0xd65f_03c0); // ret
        Ok(())
    }
}
