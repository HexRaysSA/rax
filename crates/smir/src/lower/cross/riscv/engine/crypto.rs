//! Carry-less multiplication, crossbar permutation and scalar cryptography.

use std::sync::LazyLock;

use rax_model_riscv::{Op as RvOp, crypto};

use super::calls::Argument;
use super::masm::{AesRound, Alu, Gpr, Masm, Shift};
use super::{Engine, unsupported};
use crate::abi::riscv::helpers::RiscVIntCryptoOpCode;
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::ir::types::VReg;
use crate::lower::LowerError;

/// Round constants of the AES key schedule; round 10 uses zero.
const AES_RCON: [u8; 11] = [
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36, 0x00,
];

/// Results of `sm4ed` and `sm4ks` for every value of byte 0 and a first operand
/// of zero. The results for the other bytes are rotations of these.
static SM4_TABLES: LazyLock<[[u32; 256]; 2]> = LazyLock::new(|| {
    [crypto::sm4ed, crypto::sm4ks]
        .map(|round| std::array::from_fn(|byte| round(0, byte as u64, 0) as u32))
});

fn callback_code(op: RvOp) -> Option<u64> {
    use RiscVIntCryptoOpCode as Code;
    let code = match op {
        RvOp::Clmul => Code::Clmul,
        RvOp::Clmulh => Code::Clmulh,
        RvOp::Clmulr => Code::Clmulr,
        RvOp::Xperm4 => Code::Xperm4,
        RvOp::Xperm8 => Code::Xperm8,
        RvOp::Sha512Sig0l => Code::Sha512Sig0l,
        RvOp::Sha512Sig0h => Code::Sha512Sig0h,
        RvOp::Sha512Sig1l => Code::Sha512Sig1l,
        RvOp::Sha512Sig1h => Code::Sha512Sig1h,
        RvOp::Sha512Sum0r => Code::Sha512Sum0r,
        RvOp::Sha512Sum1r => Code::Sha512Sum1r,
        RvOp::Sm4ed => Code::Sm4ed,
        RvOp::Sm4ks => Code::Sm4ks,
        RvOp::Aes32esi => Code::Aes32esi,
        RvOp::Aes32esmi => Code::Aes32esmi,
        RvOp::Aes32dsi => Code::Aes32dsi,
        RvOp::Aes32dsmi => Code::Aes32dsmi,
        RvOp::Aes64es => Code::Aes64es,
        RvOp::Aes64esm => Code::Aes64esm,
        RvOp::Aes64ds => Code::Aes64ds,
        RvOp::Aes64dsm => Code::Aes64dsm,
        RvOp::Aes64im => Code::Aes64im,
        RvOp::Aes64ks1i => Code::Aes64ks1i,
        RvOp::Aes64ks2 => Code::Aes64ks2,
        _ => return None,
    };
    Some(code as u64)
}

/// Terms of the RV32 SHA-512 functions as (second source, left shift, amount).
/// The result is the exclusive OR of all shifted sources.
fn sha512_terms(op: RvOp) -> Option<&'static [(bool, bool, u32)]> {
    Some(match op {
        RvOp::Sha512Sig0h => &[
            (false, false, 1),
            (false, false, 7),
            (false, false, 8),
            (true, true, 31),
            (true, true, 24),
        ],
        RvOp::Sha512Sig0l => &[
            (false, false, 1),
            (false, false, 7),
            (false, false, 8),
            (true, true, 31),
            (true, true, 25),
            (true, true, 24),
        ],
        RvOp::Sha512Sig1h => &[
            (false, true, 3),
            (false, false, 6),
            (false, false, 19),
            (true, false, 29),
            (true, true, 13),
        ],
        RvOp::Sha512Sig1l => &[
            (false, true, 3),
            (false, false, 6),
            (false, false, 19),
            (true, false, 29),
            (true, true, 26),
            (true, true, 13),
        ],
        RvOp::Sha512Sum0r => &[
            (false, true, 25),
            (false, true, 30),
            (false, false, 28),
            (true, false, 7),
            (true, false, 2),
            (true, true, 4),
        ],
        RvOp::Sha512Sum1r => &[
            (false, true, 23),
            (false, false, 14),
            (false, false, 18),
            (true, false, 9),
            (true, true, 18),
            (true, true, 14),
        ],
        _ => return None,
    })
}

impl<'a, M: Masm> Engine<'a, M> {
    pub(super) fn lower_int_crypto(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        op: RvOp,
        imm: u8,
        xlen: u8,
    ) -> Result<(), LowerError> {
        if !matches!(xlen, 32 | 64) {
            return unsupported(format_args!("integer cryptography with XLEN {xlen}"));
        }
        let Some(code) = callback_code(op) else {
            return unsupported(format_args!("integer-cryptography helper operation {op:?}"));
        };
        let a = self.value(src1, M::T0)?;
        let b = self.value(src2, M::T1)?;
        if self.inline_int_crypto(op, imm, xlen, a, b) {
            return self.define(dst, M::T0);
        }
        self.call(
            Regs::INT_CRYPTO_FN_OFFSET,
            &[
                Argument::Immediate(code),
                Argument::Register(a),
                Argument::Register(b),
                Argument::Immediate(u64::from(imm)),
                Argument::Immediate(u64::from(xlen)),
            ],
        )?;
        self.define(dst, M::T0)
    }

    /// Compute the result in `T0` with host instructions. `a` may be `T0` and
    /// `b` may be `T1`. Returns false without emitting code when the host has
    /// no suitable instruction.
    fn inline_int_crypto(&mut self, op: RvOp, imm: u8, xlen: u8, a: Gpr, b: Gpr) -> bool {
        let wide = xlen == 64;
        if let Some(terms) = sha512_terms(op) {
            if wide {
                return false;
            }
            self.m.imm(M::T2, 0);
            for &(second, left, amount) in terms {
                let source = if second { b } else { a };
                let shift = if left { Shift::Shl } else { Shift::Shr };
                self.m.shift_imm(shift, false, M::SPARE, source, amount);
                self.m.alu(Alu::Xor, false, M::T2, M::T2, M::SPARE);
            }
            self.m.mov(M::T0, M::T2);
            return true;
        }
        match op {
            RvOp::Clmul | RvOp::Clmulh | RvOp::Clmulr if self.m.has_carryless() => {
                self.inline_carryless(op, wide, a, b);
                true
            }
            RvOp::Xperm8 if self.m.has_permute() => {
                self.m.permute_bytes(M::T0, a, b);
                if !wide {
                    self.m.mov_w(false, M::T0, M::T0);
                }
                true
            }
            RvOp::Xperm4 if self.m.has_permute() => {
                self.m.permute_nibbles(M::T0, a, b);
                if !wide {
                    self.m.mov_w(false, M::T0, M::T0);
                }
                true
            }
            RvOp::Aes64es | RvOp::Aes64esm | RvOp::Aes64ds | RvOp::Aes64dsm
                if wide && self.m.has_aes() =>
            {
                let round = match op {
                    RvOp::Aes64es => AesRound::EncryptLast,
                    RvOp::Aes64esm => AesRound::Encrypt,
                    RvOp::Aes64ds => AesRound::DecryptLast,
                    _ => AesRound::Decrypt,
                };
                self.m.aes_round(round, M::T0, a, b);
                true
            }
            RvOp::Aes64im if wide && self.m.has_aes() => {
                self.m.aes_inverse_mix(M::T0, a);
                true
            }
            RvOp::Aes64ks1i if wide && imm <= 10 && self.m.has_aes() => {
                self.m.shift_imm(Shift::Shr, true, M::T0, a, 32);
                self.m.aes_sub_word(M::T0, M::T0);
                if imm != 10 {
                    self.m.shift_imm(Shift::Ror, false, M::T0, M::T0, 8);
                    let rcon = i64::from(AES_RCON[usize::from(imm)]);
                    self.m.alu_imm(Alu::Xor, false, M::T0, M::T0, rcon);
                }
                self.m.shift_imm(Shift::Shl, true, M::T1, M::T0, 32);
                self.m.alu(Alu::Or, true, M::T0, M::T0, M::T1);
                true
            }
            RvOp::Aes64ks2 if wide => {
                // w0 = a[63:32] ^ b[31:0]; w1 = w0 ^ b[63:32]; rd = w1:w0.
                self.m.shift_imm(Shift::Shr, true, M::T0, a, 32);
                self.m.mov_w(false, M::T2, b);
                self.m.alu(Alu::Xor, true, M::T0, M::T0, M::T2);
                self.m.shift_imm(Shift::Shr, true, M::T2, b, 32);
                self.m.alu(Alu::Xor, true, M::T2, M::T2, M::T0);
                self.m.shift_imm(Shift::Shl, true, M::T2, M::T2, 32);
                self.m.alu(Alu::Or, true, M::T0, M::T0, M::T2);
                true
            }
            RvOp::Aes32esi | RvOp::Aes32esmi | RvOp::Aes32dsi | RvOp::Aes32dsmi
                if !wide && self.m.has_aes() =>
            {
                let decrypt = matches!(op, RvOp::Aes32dsi | RvOp::Aes32dsmi);
                let mix = matches!(op, RvOp::Aes32esmi | RvOp::Aes32dsmi);
                let position = 8 * u32::from(imm & 3);
                self.m.shift_imm(Shift::Shr, false, M::T2, b, position);
                self.m.extend(M::T2, M::T2, 8, false);
                self.m.aes_sub_byte(decrypt, mix, M::T2, M::T2);
                if position != 0 {
                    self.m
                        .shift_imm(Shift::Ror, false, M::T2, M::T2, 32 - position);
                }
                self.m.alu(Alu::Xor, false, M::T0, a, M::T2);
                true
            }
            RvOp::Sm4ed | RvOp::Sm4ks => {
                let position = 8 * u32::from(imm & 3);
                let table = &SM4_TABLES[usize::from(op == RvOp::Sm4ks)];
                self.m.shift_imm(Shift::Shr, false, M::T2, b, position);
                self.m.extend(M::T2, M::T2, 8, false);
                self.m.imm(M::T1, table.as_ptr() as u64);
                self.m.add_shifted(M::T2, M::T1, M::T2, 2);
                self.m.load(M::T2, M::T2, 0, 4, false);
                if position != 0 {
                    self.m
                        .shift_imm(Shift::Ror, false, M::T2, M::T2, 32 - position);
                }
                self.m.alu(Alu::Xor, false, M::T0, a, M::T2);
                if wide {
                    self.m.extend(M::T0, M::T0, 32, true);
                }
                true
            }
            _ => false,
        }
    }

    fn inline_carryless(&mut self, op: RvOp, wide: bool, a: Gpr, b: Gpr) {
        if !wide {
            // The 64-bit product of two 32-bit operands holds every result.
            self.m.mov_w(false, M::T0, a);
            self.m.mov_w(false, M::T1, b);
            self.m.carryless(false, M::T0, M::T0, M::T1);
            let shift = match op {
                RvOp::Clmulh => 32,
                RvOp::Clmulr => 31,
                _ => 0,
            };
            if shift != 0 {
                self.m.shift_imm(Shift::Shr, true, M::T0, M::T0, shift);
            }
            self.m.mov_w(false, M::T0, M::T0);
            return;
        }
        match op {
            RvOp::Clmul => self.m.carryless(false, M::T0, a, b),
            RvOp::Clmulh => self.m.carryless(true, M::T0, a, b),
            _ => {
                // Bits 126:63 of the product.
                self.m.carryless(true, M::T2, a, b);
                self.m.carryless(false, M::T0, a, b);
                self.m.shift_imm(Shift::Shr, true, M::T0, M::T0, 63);
                self.m.add_shifted(M::T0, M::T0, M::T2, 1);
            }
        }
    }
}
