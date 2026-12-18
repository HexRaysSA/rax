//! VFP memory and neighboring core-pair transfer decoding.
use super::*;

impl Aarch32Decoder {
    pub(super) fn decode_vfp_pair_register_transfer(raw: u32) -> Option<DecodedInsn> {
        let coproc = (raw >> 8) & 0xF;
        // FMDRR/FMRRD/FMSRR/FMRRS: fixed bits 27:21 = 1100010
        // (ARM DDI 0274H, sections 3.3.1–3.3.4). Checking only 23:21
        // aliases negative-offset VLDR/VSTR with D=1, corrupting core regs.
        if raw & 0x0fe0_0000 != 0x0c40_0000
            || ((raw >> 4) & 1) != 1
            || !matches!(coproc, 0b1010 | 0b1011)
            || (raw & 0xC0) != 0
        {
            return None;
        }

        let rt = ((raw >> 12) & 0xF) as u8;
        let rt2 = ((raw >> 16) & 0xF) as u8;
        let fp = if coproc == 0b1010 {
            FpRegister::s(((raw & 0xF) as u8) << 1)
        } else {
            FpRegister::d(((((raw >> 5) & 1) << 4) | (raw & 0xF)) as u8)
        };
        Some(
            DecodedInsn::new(Mnemonic::VMOV, ExecutionState::Aarch32, raw, 4)
                .with_operand(Operand::FpReg(fp))
                .with_operand(Operand::Reg(Register::raw(rt, false, false)))
                .with_operand(Operand::Reg(Register::raw(rt2, false, false))),
        )
    }

    pub(super) fn decode_vfp_load_store(raw: u32) -> Option<DecodedInsn> {
        let p = (raw >> 24) & 1;
        let u = (raw >> 23) & 1;
        let w = (raw >> 21) & 1;
        let size = (raw >> 8) & 0x3;
        if ((raw >> 10) & 0x3) != 0b10 || size == 0 {
            return None;
        }

        if let Some(insn) = Self::decode_vfp_block_load_store(raw, p, u, w, size) {
            return Some(insn);
        }

        if p != 1 || w != 0 {
            return None;
        }

        let l = (raw >> 20) & 1;
        let d_bit = ((raw >> 22) & 1) as u8;
        let rn = ((raw >> 16) & 0xF) as u8;
        let vd = ((raw >> 12) & 0xF) as u8;
        let imm8 = (raw & 0xFF) as i64;
        let scale = if size == 1 { 2 } else { 4 };
        let offset = if u == 1 {
            imm8 * scale
        } else {
            -(imm8 * scale)
        };
        let fp = match size {
            1 | 2 => FpRegister::s((vd << 1) | d_bit),
            3 => FpRegister::d((d_bit << 4) | vd),
            _ => return None,
        };
        let mnemonic = if l == 1 {
            Mnemonic::VLDR
        } else {
            Mnemonic::VSTR
        };

        Some(
            DecodedInsn::new(mnemonic, ExecutionState::Aarch32, raw, 4)
                .with_operand(Operand::FpReg(fp))
                .with_operand(Operand::Mem(MemOperand::imm_offset(
                    Register::raw(rn, false, rn == 13),
                    offset,
                ))),
        )
    }

    fn decode_vfp_block_load_store(
        raw: u32,
        p: u32,
        u: u32,
        w: u32,
        size: u32,
    ) -> Option<DecodedInsn> {
        if !matches!((p, u, w), (0, 1, _) | (1, 0, 1)) {
            return None;
        }

        let imm8 = raw & 0xFF;
        if imm8 == 0 {
            return None;
        }
        // An odd double-register word count is the legacy FLDMX/FSTMX
        // format-1 form, not a generic coprocessor instruction. Its extra
        // word contributes to address calculation but is not transferred.
        if size == 3 {
            let first = ((raw >> 12) & 15) | ((raw >> 18) & 16);
            let count = imm8 / 2;
            if count == 0 || count > 16 || first + count > 32 {
                return None;
            }
        }

        let l = (raw >> 20) & 1;
        let rn = ((raw >> 16) & 0xF) as u8;
        let mnemonic = match (l, rn, p, u, w) {
            (0, 13, 1, 0, 1) => Mnemonic::VPUSH,
            (1, 13, 0, 1, 1) => Mnemonic::VPOP,
            (0, _, _, _, _) => Mnemonic::VSTM,
            (1, _, _, _, _) => Mnemonic::VLDM,
            _ => return None,
        };

        Some(
            DecodedInsn::new(mnemonic, ExecutionState::Aarch32, raw, 4).with_operand(Operand::Mem(
                MemOperand::imm_offset(Register::raw(rn, false, rn == 13), 0),
            )),
        )
    }
}
