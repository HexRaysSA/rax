//! A64 conditional selects and their inverted-condition aliases.

use super::{
    Aarch64Decoder, Condition, DecodeError, DecodedInsn, ExecutionState, Mnemonic, Operand,
    Register,
};

impl Aarch64Decoder {
    pub(super) fn decode_cond_select(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let sf = (raw >> 31) & 1;
        let op = (raw >> 30) & 1;
        let s = (raw >> 29) & 1;
        let rm = ((raw >> 16) & 0x1F) as u8;
        let cond = ((raw >> 12) & 0xF) as u8;
        let op2 = (raw >> 10) & 0x3;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;

        if s != 0 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        let is_64bit = sf == 1;

        let mnemonic = match (op, op2) {
            (0, 0b00) => Mnemonic::CSEL,
            (0, 0b01) => Mnemonic::CSINC,
            (1, 0b00) => Mnemonic::CSINV,
            (1, 0b01) => Mnemonic::CSNEG,
            _ => {
                return Ok(DecodedInsn::new(
                    Mnemonic::UNDEFINED,
                    ExecutionState::Aarch64,
                    raw,
                    4,
                ));
            }
        };

        // The aliases negate the encoded condition. AL and NV both hold in
        // A64, so inverting their low bit cannot represent the false arm.
        let mnemonic = if rn == rm && cond < 0b1110 {
            match (mnemonic, rn) {
                (Mnemonic::CSINC, 31) => Mnemonic::CSET,
                (Mnemonic::CSINV, 31) => Mnemonic::CSETM,
                (Mnemonic::CSINC, _) => Mnemonic::CINC,
                (Mnemonic::CSINV, _) => Mnemonic::CINV,
                (Mnemonic::CSNEG, 0..=30) => Mnemonic::CNEG,
                _ => mnemonic,
            }
        } else {
            mnemonic
        };

        let mut insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::with_zr(rd, is_64bit)));
        let condition = Condition::from_bits(cond);
        let condition = match mnemonic {
            Mnemonic::CSET | Mnemonic::CSETM => condition.invert(),
            Mnemonic::CINC | Mnemonic::CINV | Mnemonic::CNEG => {
                insn = insn.with_operand(Operand::Reg(Register::with_zr(rn, is_64bit)));
                condition.invert()
            }
            _ => {
                insn = insn
                    .with_operand(Operand::Reg(Register::with_zr(rn, is_64bit)))
                    .with_operand(Operand::Reg(Register::with_zr(rm, is_64bit)));
                condition
            }
        };
        Ok(insn.with_operand(Operand::Cond(condition)))
    }
}

#[cfg(test)]
mod tests {
    use super::{Aarch64Decoder, Condition, Mnemonic, Operand};

    #[test]
    fn unconditional_forms_keep_both_sources_and_the_encoded_condition() {
        for (opcode, mnemonic) in [
            (0x1a80_0000, Mnemonic::CSEL),
            (0x1a80_0400, Mnemonic::CSINC),
            (0x5a80_0000, Mnemonic::CSINV),
            (0x5a80_0400, Mnemonic::CSNEG),
        ] {
            for sf in [0, 1 << 31] {
                for reg in [18, 28, 30, 31] {
                    for (bits, cond) in [(14, Condition::AL), (15, Condition::NV)] {
                        let raw = sf | opcode | reg << 16 | bits << 12 | reg << 5;
                        let insn = Aarch64Decoder::decode(raw).unwrap();
                        assert_eq!(insn.mnemonic, mnemonic, "{raw:#010x}");
                        assert_eq!(insn.operands.len(), 4, "{raw:#010x}");
                        assert_eq!(insn.operands.get(3), Some(&Operand::Cond(cond)));
                    }
                }
            }
        }
    }
}
