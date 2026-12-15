//! AAPCS64 leaf. X0 is the frame pointer, X1..X3 and NZCV are scratch.
//! All offsets are unsigned cell indices scaled by the 8-byte access.
use super::*;

pub(super) struct Emitter<'a>(pub(super) &'a mut CodeBuffer);

fn scratch(reg: Reg) -> u32 {
    match reg {
        A => 1,
        B => 2,
        C => 3,
    }
}

fn sf(width: OpWidth) -> u32 {
    u32::from(width == OpWidth::W64) << 31
}

impl Host for Emitter<'_> {
    fn load(&mut self, reg: Reg, cell: usize) {
        self.0
            .emit_u32(0xf940_0000 | (cell as u32) << 10 | scratch(reg));
    }
    fn store(&mut self, cell: usize, reg: Reg) {
        self.0
            .emit_u32(0xf900_0000 | (cell as u32) << 10 | scratch(reg));
    }
    fn immediate(&mut self, reg: Reg, value: u64) {
        // MOVZ then MOVK for nonzero high halfwords.
        for hw in 0..4 {
            let part = ((value >> (16 * hw)) & 0xffff) as u32;
            if hw == 0 || part != 0 {
                let base = if hw == 0 { 0xd280_0000 } else { 0xf280_0000 };
                self.0.emit_u32(base | hw << 21 | part << 5 | scratch(reg));
            }
        }
    }
    fn copy(&mut self, dst: Reg, src: Reg, width: OpWidth) {
        self.0
            .emit_u32(sf(width) | 0x2a00_03e0 | scratch(src) << 16 | scratch(dst)); // ORR ZR
    }
    fn binary(&mut self, op: Binary, width: OpWidth) {
        let base = match op {
            Add => 0x0b00_0000,
            Sub => 0x4b00_0000,
            And => 0x0a00_0000,
            Or => 0x2a00_0000,
            Xor => 0x4a00_0000,
            Mul => 0x1b00_7c00, // MADD with Ra=ZR
            Shl => 0x1ac0_2000,
            Shr => 0x1ac0_2400,
            Sar => 0x1ac0_2800,
            Rol | Ror => {
                if matches!(op, Rol) {
                    self.0.emit_u32(sf(width) | 0x4b02_03e2); // NEG R2,R2
                }
                0x1ac0_2c00 // RORV
            }
        };
        // Rd=Rn=1, Rm=2
        self.0.emit_u32(sf(width) | base | 0x0002_0021);
    }
    fn compare(&mut self, cond: Condition, width: OpWidth) -> Option<()> {
        use Condition::*;
        let cc = match cond {
            Eq => 0,
            Ne => 1,
            Uge => 2,
            Ult => 3,
            Ugt => 8,
            Ule => 9,
            Sge => 10,
            Slt => 11,
            Sgt => 12,
            Sle => 13,
            _ => return None,
        };
        self.0.emit_u32(sf(width) | 0x6b02_003f); // CMP R1,R2
        self.0.emit_u32(0x1a9f_07e1 | ((cc ^ 1) << 12)); // CSET W1,cc
        Some(())
    }
    fn select(&mut self) {
        self.0.emit_u32(0xf100_007f); // CMP X3,#0
        self.0.emit_u32(0x9a82_1021); // CSEL X1,X1,X2,NE
    }
    fn finish(&mut self) {
        self.0.emit_u32(0xd65f_03c0); // RET
    }
}
