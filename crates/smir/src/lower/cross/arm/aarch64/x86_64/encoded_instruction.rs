//! Data processing that keeps its A64 encoding, see [`ArmHostOp`].
//!
//! The lifter has no operations for these instructions. The CPU behind the guest
//! state executes one again if its inline code does not give the result, and
//! always if the host lacks the instructions for the inline code.

use crate::ir::ops::ArmHostOp;
use crate::ir::types::{ArchReg, ArmReg, Condition, FpPrecision, OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::x86_64::X86Cond;

use super::asm::{X0, X2};
use super::encoded_arithmetic::ArithmeticInstruction;
use super::encoded_crypto::CryptoInstruction;
use super::encoded_estimate::UnsignedEstimate;
use super::encoded_float::{FloatInstruction, SCALAR_DOUBLE};
use super::encoded_half::HalfInstruction;
use super::encoded_narrow::NarrowInstruction;
use super::encoded_products::ProductInstruction;
use super::encoded_vector::VectorInstruction;
use super::float_convert::CONVERT_TRUNCATE;
use super::float_environment::FloatControls;
use super::{ACC, Aarch64X86_64Lowerer, B0, HI, HostFeatures, NZCV_C, NZCV_N, NZCV_V, RHS};

/// An A64 instruction word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Word(pub(super) u32);

fn vector(number: u32) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::V((number & 31) as u8)))
}

impl Word {
    /// The `bits` bits from bit `low` on.
    pub(super) fn field(self, low: u32, bits: u32) -> u32 {
        self.0 >> low & ((1 << bits) - 1)
    }

    pub(super) fn bit(self, position: u32) -> bool {
        self.0 >> position & 1 != 0
    }

    pub(super) fn matches(self, mask: u32, value: u32) -> bool {
        self.0 & mask == value
    }

    pub(super) fn vd(self) -> VReg {
        vector(self.0)
    }

    pub(super) fn vn(self) -> VReg {
        vector(self.0 >> 5)
    }

    pub(super) fn vm(self) -> VReg {
        vector(self.0 >> 16)
    }

    pub(super) fn va(self) -> VReg {
        vector(self.0 >> 10)
    }

    /// The general-purpose register whose number starts at bit `low`. `XZR` reads
    /// as 0 and ignores writes, like an immediate.
    pub(super) fn general(self, low: u32) -> VReg {
        match self.field(low, 5) {
            31 => VReg::Imm(0),
            number => VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8))),
        }
    }

    /// Whether the word belongs to a class of vector instructions (`false`) or to
    /// its scalar form (`true`). `mask` and `value` describe the vector form.
    pub(super) fn class(self, mask: u32, value: u32) -> Option<bool> {
        const SCALAR: u32 = 0x5000_0000;
        if self.matches(mask | 0x9000_0000, value) {
            return Some(false);
        }
        self.matches(mask | 0xd000_0000, value | SCALAR)
            .then_some(true)
    }

    /// Bytes of the vector that bit 30 selects.
    pub(super) fn vector_bytes(self) -> usize {
        if self.bit(30) { 16 } else { 8 }
    }

    /// The second operand of an instruction by element: the register, and the
    /// number of the element of `bytes` bytes in it. `None` if that is reserved.
    pub(super) fn indexed_element(self, bytes: u32) -> Option<(VReg, u8)> {
        let [h, l, m] = [11, 21, 20].map(|position| self.field(position, 1) as u8);
        match bytes {
            2 => Some((vector(self.field(16, 4)), h << 2 | l << 1 | m)),
            4 => Some((self.vm(), h << 1 | l)),
            _ => (l == 0).then_some((self.vm(), h)),
        }
    }
}

/// The condition with the A64 encoding `code`.
fn condition(code: u32) -> Condition {
    match code {
        0 => Condition::Eq,
        1 => Condition::Ne,
        2 => Condition::Uge,
        3 => Condition::Ult,
        4 => Condition::Negative,
        5 => Condition::Positive,
        6 => Condition::Overflow,
        7 => Condition::NoOverflow,
        8 => Condition::Ugt,
        9 => Condition::Ule,
        10 => Condition::Sge,
        11 => Condition::Slt,
        12 => Condition::Sgt,
        13 => Condition::Sle,
        _ => Condition::Always,
    }
}

/// An instruction that changes NZCV.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlagInstruction {
    /// `FCCMP` and, if `signaling`, `FCCMPE`.
    ConditionalCompare {
        condition: Condition,
        precision: FpPrecision,
        signaling: bool,
        /// NZCV if the condition does not hold, with N in bit 3.
        otherwise: u32,
    },
    /// `FCMP` and, if `signaling`, `FCMPE`.
    Compare {
        precision: FpPrecision,
        signaling: bool,
        with_zero: bool,
    },
    /// `FJCVTZS`: convert to a word and set Z if the number is that word.
    ToWord,
    /// `RMIF`: replace the flags in `mask` by bits of a register.
    Rotate { amount: u8, mask: u32 },
    /// `SETF8` and `SETF16`: test a number of `bits` bits.
    Test { bits: u8 },
}

impl FlagInstruction {
    fn decode(word: Word) -> Option<Self> {
        let precision = match word.field(22, 2) {
            0 => Some(FpPrecision::F32),
            1 => Some(FpPrecision::F64),
            3 => Some(FpPrecision::F16),
            _ => None,
        };
        if word.matches(0xff20_0c00, 0x1e20_0400) {
            return Some(Self::ConditionalCompare {
                condition: condition(word.field(12, 4)),
                precision: precision?,
                signaling: word.bit(4),
                otherwise: word.field(0, 4),
            });
        }
        if word.matches(0xff20_fc07, 0x1e20_2000) {
            return Some(Self::Compare {
                precision: precision?,
                signaling: word.bit(4),
                with_zero: word.bit(3),
            });
        }
        if word.matches(0xffff_fc00, 0x1e7e_0000) {
            return Some(Self::ToWord);
        }
        if word.matches(0xffe0_7c10, 0xba00_0400) {
            return Some(Self::Rotate {
                amount: word.field(15, 6) as u8,
                mask: word.field(0, 4),
            });
        }
        word.matches(0xffff_bc1f, 0x3a00_080d).then(|| Self::Test {
            bits: if word.bit(14) { 16 } else { 8 },
        })
    }

    fn is_inline(&self, host: &HostFeatures, controls: FloatControls) -> bool {
        let half = matches!(
            self,
            Self::ConditionalCompare {
                precision: FpPrecision::F16,
                ..
            } | Self::Compare {
                precision: FpPrecision::F16,
                ..
            }
        );
        !half || host.converts_halves() && controls.has_ieee_halves()
    }
}

/// An instruction with inline code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Instruction {
    Vector(VectorInstruction),
    Arithmetic(ArithmeticInstruction),
    Float(FloatInstruction),
    Half(HalfInstruction),
    Narrow(NarrowInstruction),
    /// `URECPE` and `URSQRTE`.
    UnsignedEstimate(UnsignedEstimate),
    /// It sets and restores the host's floating-point environment itself.
    Product(ProductInstruction),
    Crypto(CryptoInstruction),
    Flags(FlagInstruction),
}

impl Instruction {
    fn decode(word: Word) -> Option<Self> {
        VectorInstruction::decode(word)
            .map(Self::Vector)
            .or_else(|| ArithmeticInstruction::decode(word).map(Self::Arithmetic))
            .or_else(|| FloatInstruction::decode(word).map(Self::Float))
            .or_else(|| HalfInstruction::decode(word).map(Self::Half))
            .or_else(|| NarrowInstruction::decode(word).map(Self::Narrow))
            .or_else(|| UnsignedEstimate::decode(word).map(Self::UnsignedEstimate))
            .or_else(|| ProductInstruction::decode(word).map(Self::Product))
            .or_else(|| CryptoInstruction::decode(word).map(Self::Crypto))
            .or_else(|| FlagInstruction::decode(word).map(Self::Flags))
    }
}

/// Whether the lowerer has inline code for `operation`, at least for hosts with
/// every extension. Whoever creates the operation checks that it is allocated.
pub fn lowers_encoded_instruction(operation: &ArmHostOp) -> bool {
    // The CPU uses the registers in the word.
    ArmHostOp::decode(operation.raw) == Some(*operation)
        && Instruction::decode(Word(operation.raw)).is_some()
}

impl Aarch64X86_64Lowerer {
    /// The instruction `raw` if this host has inline code for it.
    fn inline_instruction(&self, raw: u32) -> Option<Instruction> {
        Instruction::decode(Word(raw)).filter(|instruction| match instruction {
            Instruction::Vector(_)
            | Instruction::Arithmetic(_)
            | Instruction::Narrow(_)
            | Instruction::UnsignedEstimate(_)
            | Instruction::Product(_) => true,
            Instruction::Float(instruction) => instruction.is_inline(&self.host, self.controls),
            Instruction::Half(instruction) => instruction.is_inline(&self.host, self.controls),
            Instruction::Crypto(instruction) => instruction.is_inline(&self.host),
            Instruction::Flags(instruction) => instruction.is_inline(&self.host, self.controls),
        })
    }

    pub(super) fn has_inline_instruction(&self, raw: u32) -> bool {
        self.inline_instruction(raw).is_some()
    }

    /// Whether the inline code for `raw` computes with host floating-point
    /// instructions.
    pub(super) fn encoded_uses_float_environment(&self, raw: u32) -> bool {
        matches!(
            self.inline_instruction(raw),
            Some(
                Instruction::Float(_)
                    | Instruction::Half(_)
                    | Instruction::Narrow(_)
                    | Instruction::Flags(
                        FlagInstruction::ConditionalCompare { .. }
                            | FlagInstruction::Compare { .. }
                            | FlagInstruction::ToWord
                    )
            )
        )
    }

    pub(super) fn lower_encoded_instruction(
        &mut self,
        guest_pc: u64,
        operation: &ArmHostOp,
    ) -> Result<(), LowerError> {
        if !lowers_encoded_instruction(operation) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 instruction {:#010x}", operation.raw),
            });
        }
        let raw = operation.raw;
        let position = self.position(guest_pc);
        if !self.has_inline_instruction(raw) {
            return self.emit_instruction_helper(position, raw);
        }
        let slow = self.emit_inline_instruction(raw)?;
        let helper = move |s: &mut Self| s.emit_instruction_helper(position, raw);
        if self.encoded_uses_float_environment(raw) {
            self.emit_float_cold_path(slow, helper);
        } else {
            self.emit_cold_path(slow, helper);
        }
        Ok(())
    }

    /// The inline code for `raw`, which this host has. Returns the jumps for
    /// results that need the CPU. No register has changed at them.
    pub(super) fn emit_inline_instruction(&mut self, raw: u32) -> Result<Vec<usize>, LowerError> {
        let word = Word(raw);
        match self.inline_instruction(raw) {
            Some(Instruction::Vector(instruction)) => self.lower_encoded_vector(word, instruction),
            Some(Instruction::Arithmetic(instruction)) => {
                self.lower_encoded_arithmetic(word, instruction)
            }
            Some(Instruction::Float(instruction)) => self.lower_encoded_float(word, instruction),
            Some(Instruction::Half(instruction)) => self.lower_encoded_half(word, instruction),
            Some(Instruction::Narrow(instruction)) => self.lower_encoded_narrow(word, instruction),
            Some(Instruction::UnsignedEstimate(estimate)) => {
                self.lower_unsigned_estimate(word, estimate)?;
                Ok(Vec::new())
            }
            Some(Instruction::Product(instruction)) => {
                self.lower_encoded_product(word, instruction)
            }
            Some(Instruction::Crypto(instruction)) => {
                self.lower_encoded_crypto(word, instruction)?;
                Ok(Vec::new())
            }
            Some(Instruction::Flags(instruction)) => self.lower_encoded_flags(word, instruction),
            None => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 instruction {raw:#010x} on this host"),
            }),
        }
    }

    /// Returns the jumps that need the CPU. NZCV is in its slot before and after
    /// the instruction.
    fn lower_encoded_flags(
        &mut self,
        word: Word,
        instruction: FlagInstruction,
    ) -> Result<Vec<usize>, LowerError> {
        match instruction {
            FlagInstruction::ConditionalCompare {
                condition,
                precision,
                signaling,
                otherwise,
            } => {
                let holds = self.emit_condition(condition)?;
                let skips = self.emit_jump_unless(holds)?;
                let mut slow = self.begin_float();
                self.emit_encoded_compare(word, precision, signaling, false, &mut slow)?;
                self.store_host_nzcv();
                self.set_stored_nzcv();
                if !skips.is_empty() {
                    let done = self.emit_jmp_placeholder();
                    self.patch_all_to_current(&skips)?;
                    self.emit_store_constant_nzcv(i64::from(otherwise) << 28);
                    self.patch_rel32_to_current(done)?;
                }
                return Ok(slow);
            }
            FlagInstruction::Compare {
                precision,
                signaling,
                with_zero,
            } => {
                let mut slow = self.begin_float();
                self.emit_encoded_compare(word, precision, signaling, with_zero, &mut slow)?;
                self.store_host_nzcv();
                self.set_stored_nzcv();
                return Ok(slow);
            }
            FlagInstruction::ToWord => {
                let mut slow = self.begin_float();
                let source = self.read_vector(word.vn(), X0)?;
                self.emit_report_subnormal(SCALAR_DOUBLE, source);
                self.end_float(&mut slow);
                self.emit_to_integer(CONVERT_TRUNCATE, true, ACC, source, OpWidth::W32);
                // The result is the smallest integer for every number out of
                // range, of which the instruction takes the low bits.
                self.asm().emit_cmp_ri(ACC, 1, OpWidth::W32);
                slow.push(self.emit_jcc_placeholder(X86Cond::O));
                // Negative zero gives another zero, and clears Z.
                self.emit_convert_integer(true, X2, ACC, OpWidth::W32);
                self.vector_to_gpr(RHS, X2);
                self.vector_to_gpr(HI, source);
                let mut e = self.asm();
                e.emit_cmp_rr(RHS, HI, OpWidth::W64);
                e.emit_setcc(X86Cond::E, B0);
                e.emit_movzx(B0, B0, OpWidth::W8, OpWidth::W32);
                e.emit_shl_ri(B0, 30, OpWidth::W32);
                self.emit_store_nzcv(B0);
                self.write_gpr(word.general(0), ACC)?;
                self.set_stored_nzcv();
                return Ok(slow);
            }
            FlagInstruction::Rotate { amount, mask } => {
                self.load_vreg_to(word.general(5), ACC, OpWidth::W64)?;
                let kept = i64::from(!(mask << 28) as i32);
                let mut e = self.asm();
                // Bits 3 to 0 of the rotated register go to bits 31 to 28.
                e.emit_rol_ri(ACC, (28 + 64 - amount) % 64, OpWidth::W64);
                e.emit_and_ri(ACC, i64::from((mask << 28) as i32), OpWidth::W32);
                self.emit_load_nzcv(RHS);
                let mut e = self.asm();
                e.emit_and_ri(RHS, kept, OpWidth::W32);
                e.emit_or_rr(ACC, RHS, OpWidth::W32);
            }
            FlagInstruction::Test { bits } => {
                self.load_vreg_to(word.general(5), HI, OpWidth::W64)?;
                self.emit_load_nzcv(ACC);
                let mut e = self.asm();
                e.emit_and_ri(ACC, NZCV_C, OpWidth::W32);
                // The sign of the number goes to bit 31.
                e.emit_mov_rr(RHS, HI, OpWidth::W32);
                e.emit_shl_ri(RHS, 32 - bits, OpWidth::W32);
                e.emit_setcc(X86Cond::E, B0);
                e.emit_movzx(B0, B0, OpWidth::W8, OpWidth::W32);
                e.emit_shl_ri(B0, 30, OpWidth::W32);
                e.emit_or_rr(ACC, B0, OpWidth::W32);
                // V is the difference between the sign and the bit above it.
                e.emit_shr_ri(HI, 1, OpWidth::W32);
                e.emit_shl_ri(HI, 32 - bits, OpWidth::W32);
                e.emit_xor_rr(HI, RHS, OpWidth::W32);
                e.emit_shr_ri(HI, 3, OpWidth::W32);
                e.emit_and_ri(HI, NZCV_V, OpWidth::W32);
                e.emit_or_rr(ACC, HI, OpWidth::W32);
                e.emit_and_ri(RHS, NZCV_N, OpWidth::W32);
                e.emit_or_rr(ACC, RHS, OpWidth::W32);
            }
        }
        self.emit_store_nzcv(ACC);
        self.set_stored_nzcv();
        Ok(Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elements_are_numbered_by_their_size() {
        // sqdmull v1.4s, v31.4h, v8.h[7]: H, L and M are set.
        let word = Word(0x0f78_bbe1);
        assert_eq!(word.indexed_element(2), Some((vector(8), 7)));
        // fmul v31.4s, v30.4s, v27.s[2]
        let word = Word(0x4f9b_9bdf);
        assert_eq!(word.indexed_element(4), Some((vector(27), 2)));
        // fmul v0.2d, v10.2d, v10.d[0], and with the reserved L
        assert_eq!(Word(0x4fca_9140).indexed_element(8), Some((vector(10), 0)));
        assert_eq!(Word(0x4fea_9140).indexed_element(8), None);
    }

    #[test]
    fn renamed_and_unknown_instructions_have_no_code() {
        // rmif x5, #12, #15
        let operation = ArmHostOp::decode(0xba06_04af).unwrap();
        assert!(lowers_encoded_instruction(&operation));
        let renamed = ArmHostOp {
            general: Some(VReg::Arch(ArchReg::Arm(ArmReg::X(6)))),
            ..operation
        };
        assert!(!lowers_encoded_instruction(&renamed));
        // tbl v0.8b, { v1.16b }, v0.8b is a table lookup of the IR.
        let table = ArmHostOp::decode(0x0e00_0020).unwrap();
        assert!(!lowers_encoded_instruction(&table));
    }
}
