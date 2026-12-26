use super::*;

impl Aarch64Decoder {
    /// Decode SVE (Scalable Vector Extension) instructions.
    ///
    /// SVE encoding space: bits[28:25] = 0010
    /// Further classification by bits[24:21] and other fields.
    #[allow(clippy::bad_bit_mask)]
    pub(super) fn decode_sve(raw: u32) -> Result<DecodedInsn, DecodeError> {
        // Extract primary classification bits
        let op0 = (raw >> 29) & 0x7; // bits[31:29]
        let op1 = (raw >> 23) & 0x3; // bits[24:23]
        let op2 = (raw >> 17) & 0x1F; // bits[21:17]
        let op3 = (raw >> 10) & 0x3F; // bits[15:10]

        // Common register fields
        let zd = (raw & 0x1F) as u8;
        let zn = ((raw >> 5) & 0x1F) as u8;
        let zm = ((raw >> 16) & 0x1F) as u8;
        let pg = ((raw >> 10) & 0x7) as u8; // predicate register (3 bits)

        // Create SVE register operands
        let sve_z = |num| Operand::Reg(Register::sve_z(num));
        let sve_p = |num| Operand::Reg(Register::sve_p(num));

        match op0 {
            // ADD/SUB (vectors, unpredicated) have Zm in bits 20:16.
            // The broad predicated multiply group below also matches them.
            0 if raw & 0xff20_f800 == 0x0420_0000 => {
                let mnemonic = if raw & (1 << 10) == 0 {
                    Mnemonic::SVE_ADD
                } else {
                    Mnemonic::SVE_SUB
                };

                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(sve_z(zd))
                    .with_operand(sve_z(zn))
                    .with_operand(sve_z(zm)))
            }
            // Integer multiply-add predicated
            0b000
                if (raw >> 24) & 0xFF == 0x04
                    && (raw >> 21) & 1 == 0
                    && matches!((raw >> 13) & 0x7, 0b010 | 0b011) =>
            {
                let op = (raw >> 13) & 1;
                let mnemonic = match op {
                    0 => Mnemonic::SVE_MLA,
                    1 => Mnemonic::SVE_MLS,
                    _ => unreachable!(),
                };
                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(sve_z(zd))
                    .with_operand(sve_p(pg))
                    .with_operand(sve_z(zn))
                    .with_operand(sve_z(zm)))
            }

            // Integer predicated binary operations
            0b000 if (op1 & 0x2) == 0 && (op2 & 0x10) == 0 && (op3 & 0x38) == 0 => {
                let opc = (raw >> 16) & 0x7;
                let mnemonic = match opc {
                    0b000 => Mnemonic::SVE_ADD,
                    0b001 => Mnemonic::SVE_SUB,
                    0b011 => Mnemonic::SVE_SUBR,
                    _ => Mnemonic::UNKNOWN,
                };
                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(sve_z(zd))
                    .with_operand(sve_p(pg))
                    .with_operand(sve_z(zn)))
            }

            // Integer min/max predicated
            0b000 if (op1 & 0x2) == 0 && (op2 & 0x18) == 0x08 => {
                let opc = (raw >> 17) & 0x3;
                let u = (raw >> 16) & 1;
                let mnemonic = match (opc, u) {
                    (0b00, 0) => Mnemonic::SVE_SMAX,
                    (0b00, 1) => Mnemonic::SVE_UMAX,
                    (0b01, 0) => Mnemonic::SVE_SMIN,
                    (0b01, 1) => Mnemonic::SVE_UMIN,
                    (0b10, 0) => Mnemonic::SVE_SABD,
                    (0b10, 1) => Mnemonic::SVE_UABD,
                    _ => Mnemonic::UNKNOWN,
                };
                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(sve_z(zd))
                    .with_operand(sve_p(pg))
                    .with_operand(sve_z(zm)))
            }

            // Integer multiply/divide predicated
            0b000 if (op1 & 0x2) == 0 && (op2 & 0x18) == 0x10 => {
                let h = (raw >> 17) & 1;
                let u = (raw >> 16) & 1;
                let mnemonic = match (h, u) {
                    (0, 0) => Mnemonic::SVE_MUL,
                    (1, 0) => Mnemonic::SVE_SMULH,
                    (1, 1) => Mnemonic::SVE_UMULH,
                    _ => Mnemonic::UNKNOWN,
                };
                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(sve_z(zd))
                    .with_operand(sve_p(pg))
                    .with_operand(sve_z(zm)))
            }

            // Integer divide predicated
            0b000 if (op1 & 0x2) == 0 && (op2 & 0x18) == 0x14 => {
                let r = (raw >> 17) & 1;
                let u = (raw >> 16) & 1;
                let mnemonic = match (r, u) {
                    (0, 0) => Mnemonic::SVE_SDIV,
                    (0, 1) => Mnemonic::SVE_UDIV,
                    _ => Mnemonic::UNKNOWN,
                };
                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(sve_z(zd))
                    .with_operand(sve_p(pg))
                    .with_operand(sve_z(zm)))
            }

            // Logical predicated
            0b000 if (op1 & 0x2) == 0 && (op2 & 0x18) == 0x18 => {
                let opc = (raw >> 16) & 0x7;
                let mnemonic = match opc {
                    0b000 => Mnemonic::SVE_ORR,
                    0b001 => Mnemonic::SVE_EOR,
                    0b010 => Mnemonic::SVE_AND,
                    0b011 => Mnemonic::SVE_BIC,
                    _ => Mnemonic::UNKNOWN,
                };
                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(sve_z(zd))
                    .with_operand(sve_p(pg))
                    .with_operand(sve_z(zm)))
            }

            // Unpredicated arithmetic
            0b000 if op1 == 0b01 => {
                let opc = (raw >> 10) & 0x7;
                let mnemonic = match opc {
                    0b000 => Mnemonic::SVE_ADD,
                    0b001 => Mnemonic::SVE_SUB,
                    0b100 => Mnemonic::SVE_MUL, // sqadd actually, simplified
                    _ => Mnemonic::UNKNOWN,
                };
                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(sve_z(zd))
                    .with_operand(sve_z(zn))
                    .with_operand(sve_z(zm)))
            }

            // Predicate operations
            0b001 if op1 == 0b00 => {
                // While instructions
                let lt = (raw >> 4) & 1;
                let sf = (raw >> 12) & 1;
                let mnemonic = if lt == 1 {
                    Mnemonic::SVE_WHILELT
                } else {
                    Mnemonic::SVE_WHILELE
                };
                let pd = (raw & 0xF) as u8;
                let rn = ((raw >> 5) & 0x1F) as u8;
                let rm = ((raw >> 16) & 0x1F) as u8;
                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(sve_p(pd))
                    .with_operand(Operand::Reg(if sf == 1 {
                        Register::x(rn)
                    } else {
                        Register::w(rn)
                    }))
                    .with_operand(Operand::Reg(if sf == 1 {
                        Register::x(rm)
                    } else {
                        Register::w(rm)
                    })))
            }

            // PTRUE/PTRUES
            0b001
                if (raw >> 24) & 0xFF == 0x25
                    && op2 == 0b01100
                    && op3 == 0b111000
                    && (raw >> 4) & 1 == 0 =>
            {
                let pd = (raw & 0xF) as u8;
                Ok(
                    DecodedInsn::new(Mnemonic::SVE_PTRUE, ExecutionState::Aarch64, raw, 4)
                        .with_operand(sve_p(pd)),
                )
            }

            // PFALSE
            0b001 if raw & 0xFFFF_FFF0 == 0x2518_E400 => {
                let pd = (raw & 0xF) as u8;
                Ok(
                    DecodedInsn::new(Mnemonic::SVE_PFALSE, ExecutionState::Aarch64, raw, 4)
                        .with_operand(sve_p(pd)),
                )
            }

            // DUP/SEL/MOV
            0b000 if op1 == 0b10 => {
                let mnemonic = Mnemonic::SVE_DUP;
                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(sve_z(zd))
                    .with_operand(sve_z(zn)))
            }

            // INDEX
            0b000 if op1 == 0b11 && (op2 & 0x10) == 0 => {
                let mnemonic = Mnemonic::SVE_INDEX;
                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(sve_z(zd))
                    .with_operand(Operand::Reg(Register::x(zn)))
                    .with_operand(Operand::Reg(Register::x(zm))))
            }

            // Count/Inc/Dec
            0b000 if op1 == 0b11 && (op2 & 0x18) == 0x10 => {
                let opc = (raw >> 16) & 0x7;
                let mnemonic = match opc {
                    0b000 => Mnemonic::SVE_CNTB,
                    0b001 => Mnemonic::SVE_CNTH,
                    0b010 => Mnemonic::SVE_CNTW,
                    0b011 => Mnemonic::SVE_CNTD,
                    _ => Mnemonic::UNKNOWN,
                };
                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(Operand::Reg(Register::x(zd))))
            }

            // Permute - ZIP/UZP/TRN
            0b000 if op1 == 0b10 && (op3 & 0x30) == 0x00 => {
                let opc = (raw >> 10) & 0x7;
                let mnemonic = match opc {
                    0b000 => Mnemonic::SVE_ZIP1,
                    0b001 => Mnemonic::SVE_ZIP2,
                    0b010 => Mnemonic::SVE_UZP1,
                    0b011 => Mnemonic::SVE_UZP2,
                    0b100 => Mnemonic::SVE_TRN1,
                    0b101 => Mnemonic::SVE_TRN2,
                    _ => Mnemonic::UNKNOWN,
                };
                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(sve_z(zd))
                    .with_operand(sve_z(zn))
                    .with_operand(sve_z(zm)))
            }

            // REV
            0b000 if op1 == 0b10 && (op3 & 0x38) == 0x18 => {
                let opc = (raw >> 16) & 0x3;
                let mnemonic = match opc {
                    0b00 => Mnemonic::SVE_REV,
                    0b01 => Mnemonic::SVE_REVB,
                    0b10 => Mnemonic::SVE_REVH,
                    0b11 => Mnemonic::SVE_REVW,
                    _ => Mnemonic::UNKNOWN,
                };
                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(sve_z(zd))
                    .with_operand(sve_z(zn)))
            }

            // Load/Store contiguous
            0b100 | 0b101 | 0b110 | 0b111 => Self::decode_sve_ldst(raw),

            // FP arithmetic predicated
            0b011 if (op1 & 0x2) == 0 => {
                let opc = (raw >> 16) & 0xF;
                let mnemonic = match opc {
                    0b0000 => Mnemonic::SVE_FADD,
                    0b0001 => Mnemonic::SVE_FSUB,
                    0b0010 => Mnemonic::SVE_FMUL,
                    0b0011 => Mnemonic::SVE_FDIV,
                    0b0100 => Mnemonic::SVE_FMIN,
                    0b0101 => Mnemonic::SVE_FMAX,
                    0b1000 => Mnemonic::SVE_FABS,
                    0b1001 => Mnemonic::SVE_FNEG,
                    0b1010 => Mnemonic::SVE_FSQRT,
                    _ => Mnemonic::UNKNOWN,
                };
                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(sve_z(zd))
                    .with_operand(sve_p(pg))
                    .with_operand(sve_z(zn)))
            }

            // FP multiply-add predicated
            0b011 if op1 == 0b01 => {
                let op = (raw >> 13) & 1;
                let mnemonic = match op {
                    0 => Mnemonic::SVE_FMLA,
                    1 => Mnemonic::SVE_FMLS,
                    _ => unreachable!(),
                };
                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(sve_z(zd))
                    .with_operand(sve_p(pg))
                    .with_operand(sve_z(zn))
                    .with_operand(sve_z(zm)))
            }

            // Reduction operations
            0b000 if (op1 & 0x2) == 0x2 && (op3 & 0x20) != 0 => {
                let opc = (raw >> 16) & 0x7;
                let u = (raw >> 19) & 1;
                let mnemonic = match (opc, u) {
                    (0b000, 0) => Mnemonic::SVE_SADDV,
                    (0b000, 1) => Mnemonic::SVE_UADDV,
                    (0b001, 0) => Mnemonic::SVE_SMAXV,
                    (0b001, 1) => Mnemonic::SVE_UMAXV,
                    (0b010, 0) => Mnemonic::SVE_SMINV,
                    (0b010, 1) => Mnemonic::SVE_UMINV,
                    (0b011, _) => Mnemonic::SVE_ANDV,
                    (0b100, _) => Mnemonic::SVE_ORV,
                    (0b101, _) => Mnemonic::SVE_EORV,
                    _ => Mnemonic::UNKNOWN,
                };
                let vd = zd; // destination is a scalar V register
                Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                    .with_operand(Operand::FpReg(FpRegister {
                        num: vd,
                        size: FpRegSize::D,
                    }))
                    .with_operand(sve_p(pg))
                    .with_operand(sve_z(zn)))
            }

            // RDVL - read vector length
            0b000 if op1 == 0b11 && op2 == 0x1F && (op3 & 0x3E) == 0x10 => {
                let rd = zd;
                let imm6 = ((raw >> 5) & 0x3F) as i8;
                // Sign extend
                let imm = if imm6 & 0x20 != 0 {
                    imm6 as i64 | !0x3F
                } else {
                    imm6 as i64
                };
                Ok(
                    DecodedInsn::new(Mnemonic::SVE_RDVL, ExecutionState::Aarch64, raw, 4)
                        .with_operand(Operand::Reg(Register::x(rd)))
                        .with_operand(Operand::Imm(Immediate::new(imm))),
                )
            }

            // Fallback for unrecognized patterns
            _ => Ok(DecodedInsn::new(
                Mnemonic::UNKNOWN,
                ExecutionState::Aarch64,
                raw,
                4,
            )),
        }
    }

    /// Decode SVE load/store instructions.
    fn decode_sve_ldst(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let op0 = (raw >> 29) & 0x7;
        let msz = (raw >> 23) & 0x3; // memory element size

        let zt = (raw & 0x1F) as u8;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let pg = ((raw >> 10) & 0x7) as u8;

        let sve_z = |num| Operand::Reg(Register::sve_z(num));
        let sve_p = |num| Operand::Reg(Register::sve_p(num));

        // Determine if load or store and element size
        let is_load = (op0 & 0x1) == 0;

        let mnemonic = if is_load {
            match msz {
                0b00 => Mnemonic::SVE_LD1B,
                0b01 => Mnemonic::SVE_LD1H,
                0b10 => Mnemonic::SVE_LD1W,
                0b11 => Mnemonic::SVE_LD1D,
                _ => Mnemonic::SVE_LD1,
            }
        } else {
            match msz {
                0b00 => Mnemonic::SVE_ST1B,
                0b01 => Mnemonic::SVE_ST1H,
                0b10 => Mnemonic::SVE_ST1W,
                0b11 => Mnemonic::SVE_ST1D,
                _ => Mnemonic::SVE_ST1,
            }
        };

        // Extract immediate offset if present
        let imm4 = ((raw >> 16) & 0xF) as i64;
        let offset = if imm4 & 0x8 != 0 {
            imm4 | !0xF // sign extend
        } else {
            imm4
        };

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(sve_z(zt))
            .with_operand(sve_p(pg))
            .with_operand(Operand::Mem(MemOperand::base_offset(
                Register::x(rn),
                offset * (1 << msz), // scale by element size
            ))))
    }
}
