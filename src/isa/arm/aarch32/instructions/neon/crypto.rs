//! AArch32 crypto operands use the Advanced SIMD D register bank.
use super::*;
use crate::isa::arm::aarch64::cpu::{
    aes_mix_columns, aes_shift_rows, aes_sub_bytes, poly_mul_64, sha_choose, sha_majority,
    sha_parity, sha1_hash, sha1_schedule_0, sha1_schedule_1, sha256_hash, sha256_schedule_0,
    sha256_schedule_1,
};
use crate::isa::arm::decoder::Aarch32Decoder;

impl<M: ArmMemory> Executor<'_, M> {
    pub(crate) fn exec_aarch32_crypto(&mut self, insn: &DecodedInsn) -> ExecResult {
        use Mnemonic::*;

        let Some(Ok(fields)) = Aarch32Decoder::crypto_fields(insn.raw) else {
            return ExecResult::Undefined;
        };
        let vfp = &mut self.cpu.vfp;
        let read_quad = |d| {
            let (low, high) = vfp.read_q(d >> 1);
            u128::from(low) | (u128::from(high) << 64)
        };
        let result = if fields.mnemonic == VMULL_P64 {
            poly_mul_64(vfp.read_d_bits(fields.n), vfp.read_d_bits(fields.m))
        } else {
            let d = read_quad(fields.d);
            let n = read_quad(fields.n);
            let m = read_quad(fields.m);
            match fields.mnemonic {
                AESE | AESD => {
                    let inverse = fields.mnemonic == AESD;
                    aes_sub_bytes(aes_shift_rows(d ^ m, inverse), inverse)
                }
                AESMC | AESIMC => aes_mix_columns(m, fields.mnemonic == AESIMC),
                SHA1C => sha1_hash(d, n as u32, m, sha_choose),
                SHA1P => sha1_hash(d, n as u32, m, sha_parity),
                SHA1M => sha1_hash(d, n as u32, m, sha_majority),
                SHA1H => u128::from((m as u32).rotate_left(30)),
                SHA1SU0 => sha1_schedule_0(d, n, m),
                SHA1SU1 => sha1_schedule_1(d, m),
                SHA256H => sha256_hash(d, n, m, true),
                SHA256H2 => sha256_hash(n, d, m, false),
                SHA256SU0 => sha256_schedule_0(d, m),
                SHA256SU1 => sha256_schedule_1(d, n, m),
                _ => return ExecResult::Undefined,
            }
        };
        vfp.write_q(fields.d >> 1, result as u64, (result >> 64) as u64);
        ExecResult::Continue
    }
}
