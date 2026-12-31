//! Instructions that are functions of vector registers alone.
//!
//! Most of them have host code, which needs these functions for special operands or
//! on a host that lacks an extension: SM4 needs instructions for AES, the permutations
//! of bits need `PEXT` on x86-64, and the rounds of SHA-1 and SHA-256 need their own
//! instructions on AArch64.
//! [`rax_a64_instruction_helper`](super::helper::rax_a64_instruction_helper)
//! computes them from the registers of the region. The CPU neither decodes the
//! instruction nor receives the registers.

use super::words::is_scalable;
use super::*;
use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::execute::math::{
    bf16_dot_products, bf16_matrix_product, permute_bits, same_words, unsigned_recip_estimate,
    unsigned_rsqrt_estimate,
};
use crate::simd::crypto::{
    sha_choose, sha_majority, sha_parity, sha1_hash, sha256_hash, sm3_partw1, sm3_partw2, sm3_ss1,
    sm3_tt, sm4_rounds,
};
use rax_smir::abi::aarch64::Aarch64GuestRegs;

/// The value that `word` writes to its register `Vd` if it is such a function on
/// a CPU with `features`. `vector` reads a register.
fn vector_function(
    word: u32,
    features: ArmFeatures,
    fpcr: u32,
    vector: impl Fn(u32) -> u128,
) -> Option<u128> {
    hash_rounds(word, &vector)
        .or_else(|| bit_function(word, features, &vector))
        .or_else(|| bf16_product(word, features, fpcr, &vector))
        .or_else(|| unsigned_estimates(word, &vector))
}

/// Four rounds of SHA-1 or SHA-256.
fn hash_rounds(word: u32, vector: impl Fn(u32) -> u128) -> Option<u128> {
    let [first, second, schedule] = [0, 5, 16].map(|shift| word >> shift & 31);
    let sha1 = |function| {
        let e = vector(second) as u32;
        sha1_hash(vector(first), e, vector(schedule), function)
    };
    let sha256 =
        |abcd, efgh, is_first| sha256_hash(vector(abcd), vector(efgh), vector(schedule), is_first);
    Some(match word & 0xffe0_fc00 {
        0x5e00_0000 => sha1(sha_choose),
        0x5e00_1000 => sha1(sha_parity),
        0x5e00_2000 => sha1(sha_majority),
        0x5e00_4000 => sha256(first, second, true),
        0x5e00_5000 => sha256(second, first, false),
        _ => return None,
    })
}

/// `BFDOT` and `BFMMLA` of Advanced SIMD and SVE.
fn bf16_product(
    word: u32,
    features: ArmFeatures,
    fpcr: u32,
    vector: impl Fn(u32) -> u128,
) -> Option<u128> {
    let [rd, rn, rm] = [0, 5, 16].map(|shift| word >> shift & 31);
    let is_sve = word >> 24 == 0x64;
    let needed = if is_sve {
        ArmFeatures::SVE | ArmFeatures::BF16
    } else {
        ArmFeatures::BF16
    };
    if !features.contains(needed) {
        return None;
    }
    let element = |register, index| same_words((vector(register) >> (32 * index)) as u32);
    let dot_products =
        |second, lanes| bf16_dot_products(vector(rd), vector(rn), second, lanes, fpcr);
    let lanes = 2 << (word >> 30 & 1);
    Some(match word & 0xffe0_fc00 {
        0x6e40_ec00 | 0x6460_e400 => bf16_matrix_product(vector(rd), vector(rn), vector(rm), fpcr),
        0x2e40_fc00 | 0x6e40_fc00 => dot_products(vector(rm), lanes),
        0x6460_8000 => dot_products(vector(rm), 4),
        0x6460_4000 => dot_products(element(rm & 7, rm >> 3), 4),
        _ if word & 0xbfc0_f400 == 0x0f40_f000 => {
            let index = (word >> 11 & 1) << 1 | (word >> 21 & 1);
            dot_products(element(rm, index), lanes)
        }
        _ => return None,
    })
}

/// `URECPE` and `URSQRTE` of Advanced SIMD.
fn unsigned_estimates(word: u32, vector: impl Fn(u32) -> u128) -> Option<u128> {
    let estimate = match word & 0xbfff_fc00 {
        0x0ea1_c800 => unsigned_recip_estimate,
        0x2ea1_c800 => unsigned_rsqrt_estimate,
        _ => return None,
    };
    let source = vector(word >> 5 & 31);
    let lanes = 2 << (word >> 30 & 1);
    Some((0..lanes).map(|lane| lane * 32).fold(0, |result, shift| {
        result | u128::from(estimate((source >> shift) as u32)) << shift
    }))
}

/// The functions of SM3 and SM4, and the permutations of bits.
fn bit_function(word: u32, features: ArmFeatures, vector: impl Fn(u32) -> u128) -> Option<u128> {
    let [rd, rn, ra, rm] = [0, 5, 10, 16].map(|shift| word >> shift & 31);
    let has_sve2 = |extension| {
        word >> 24 == 0x45 && features.contains(ArmFeatures::SVE | ArmFeatures::SVE2 | extension)
    };
    Some(match word & 0xffe0_fc00 {
        0xce60_c000 => sm3_partw1(vector(rd), vector(rn), vector(rm)),
        0xce60_c400 => sm3_partw2(vector(rd), vector(rn), vector(rm)),
        0xce60_c800 => sm4_rounds(vector(rn), vector(rm), false), // sm4ekey
        0xcec0_8400 if rm == 0 => sm4_rounds(vector(rd), vector(rn), true), // sm4e
        0x4520_f000 if has_sve2(ArmFeatures::SVE2_SM4) => sm4_rounds(vector(rn), vector(rm), false),
        0x4520_e000 if rm == 3 && has_sve2(ArmFeatures::SVE2_SM4) => {
            sm4_rounds(vector(rd), vector(rn), true)
        }
        _ => match (word & 0xff20_f000, word & 0xffe0_c000) {
            // bext, bdep and bgrp
            (0x4500_b000, _) if has_sve2(ArmFeatures::SVE2_BITPERM) => {
                let bytes = 1 << (word >> 22 & 3);
                permute_bits(word >> 10 & 3, bytes, vector(rn), vector(rm))?
            }
            (_, 0xce40_0000 | 0xce40_4000) => sm3_ss1(vector(rn), vector(rm), vector(ra)),
            (_, 0xce40_8000) => {
                let (index, operation) = (word >> 12 & 3, word >> 10 & 3);
                sm3_tt(vector(rd), vector(rn), vector(rm), index, operation)
            }
            _ => return None,
        },
    })
}

/// Whether the helper computes `word` without the CPU.
#[cfg(test)]
pub(super) fn is_vector_function(word: u32, features: ArmFeatures) -> bool {
    vector_function(word, features, 0, |_| 0).is_some()
}

impl AArch64Cpu {
    /// Execute `word` in the registers of a region if it is a function of its
    /// vector registers. Returns `false` if the CPU has to execute it.
    pub(super) fn execute_vector_function(
        &mut self,
        registers: &mut Aarch64GuestRegs,
        word: u32,
    ) -> bool {
        // A region without floating point leaves the registers in the CPU.
        // The functions of SVE are for vectors of 128 bits.
        if !self.jit.native_fp || self.sve_vl != 128 && is_scalable(word) {
            return false;
        }
        let vector = |number: u32| {
            let index = 2 * number as usize;
            u128::from(registers.v[index]) | u128::from(registers.v[index + 1]) << 64
        };
        let features = self.config.features;
        let fpcr = self.guest_fpcr(registers.fpcr);
        let Some(result) = vector_function(word, features, fpcr, vector) else {
            return false;
        };
        let index = 2 * (word & 31) as usize;
        registers.v[index] = result as u64;
        registers.v[index + 1] = (result >> 64) as u64;
        self.jit_count(|stats| stats.count_helped(word));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SVE2: ArmFeatures = ArmFeatures::SVE.union(ArmFeatures::SVE2);

    #[test]
    fn functions_need_the_extension_that_the_cpu_checks() {
        for (word, extension) in [
            (0x4523_e041, ArmFeatures::SVE2_SM4), // sm4e z1.s, z1.s, z2.s
            (0x4523_f041, ArmFeatures::SVE2_SM4), // sm4ekey z1.s, z2.s, z3.s
            (0x4503_b041, ArmFeatures::SVE2_BITPERM), // bext z1.b, z2.b, z3.b
            (0x4543_b441, ArmFeatures::SVE2_BITPERM), // bdep z1.h, z2.h, z3.h
            (0x45c3_b841, ArmFeatures::SVE2_BITPERM), // bgrp z1.d, z2.d, z3.d
        ] {
            assert!(is_vector_function(word, SVE2 | extension), "{word:#010x}");
            assert!(!is_vector_function(word, SVE2), "{word:#010x}");
            assert!(!is_vector_function(word, extension), "{word:#010x}");
        }
        for word in [
            0x2e43_fc41, // bfdot v1.2s, v2.4h, v3.4h
            0x6e43_fc41, // bfdot v1.4s, v2.8h, v3.8h
            0x4f63_f841, // bfdot v1.4s, v2.8h, v3.2h[3]
            0x6e43_ec41, // bfmmla v1.4s, v2.8h, v3.8h
        ] {
            assert!(is_vector_function(word, ArmFeatures::BF16), "{word:#010x}");
            assert!(!is_vector_function(word, SVE2), "{word:#010x}");
        }
        for word in [
            0x6463_8041, // bfdot z1.s, z2.h, z3.h
            0x647b_4041, // bfdot z1.s, z2.h, z3.h[3]
            0x6463_e441, // bfmmla z1.s, z2.h, z3.h
        ] {
            assert!(
                is_vector_function(word, SVE2 | ArmFeatures::BF16),
                "{word:#010x}"
            );
            assert!(!is_vector_function(word, SVE2), "{word:#010x}");
            assert!(!is_vector_function(word, ArmFeatures::BF16), "{word:#010x}");
        }
        for word in [
            0x5e03_0041, // sha1c q1, s2, v3.4s
            0x5e03_1041, // sha1p q1, s2, v3.4s
            0x5e03_2041, // sha1m q1, s2, v3.4s
            0x5e03_4041, // sha256h q1, q2, v3.4s
            0x5e03_5041, // sha256h2 q1, q2, v3.4s
            0x0ea1_c841, // urecpe v1.2s, v2.2s
            0x6ea1_c841, // ursqrte v1.4s, v2.4s
            0xce43_1041, // sm3ss1 v1.4s, v2.4s, v3.4s, v4.4s
            0xce43_9041, // sm3tt1a v1.4s, v2.4s, v3.s[1]
            0xce63_c041, // sm3partw1 v1.4s, v2.4s, v3.4s
            0xce63_c441, // sm3partw2 v1.4s, v2.4s, v3.4s
            0xce63_c841, // sm4ekey v1.4s, v2.4s, v3.4s
            0xcec0_8441, // sm4e v1.4s, v2.4s
        ] {
            assert!(
                is_vector_function(word, ArmFeatures::empty()),
                "{word:#010x}"
            );
        }
    }

    #[test]
    fn other_instructions_are_none() {
        let features = SVE2 | ArmFeatures::SVE2_SM4 | ArmFeatures::SVE2_BITPERM | ArmFeatures::BF16;
        for word in [
            0x5e03_3041, // sha1su0 v1.4s, v2.4s, v3.4s
            0x5e03_6041, // sha256su1 v1.4s, v2.4s, v3.4s
            0x5e03_7041, // unallocated
            0x2ec3_fc41, // bfmlalb v1.4s, v2.8h, v3.8h
            0x2e43_ec41, // unallocated
            0x6423_8041, // fdot z1.s, z2.h, z3.h
            0x64a3_e441, // fmmla z1.s, z2.s, z3.s
            0x4ea1_d841, // frecpe v1.4s, v2.4s
            0x4ee1_c841, // unallocated
            0xcec0_8041, // sha512su0 v1.2d, v2.2d
            0xcec1_8441, // unallocated
            0xce63_8c41, // rax1 v1.2d, v2.2d, v3.2d
            0xce63_8041, // sha512h q1, q2, v3.2d
            0xce43_c041, // unallocated
            0xce23_1041, // bcax v1.16b, v2.16b, v3.16b, v4.16b
            0x4523_f441, // rax1 z1.d, z2.d, z3.d
            0x4522_e041, // aese z1.b, z1.b, z2.b
            0x4503_bc41, // unallocated
            0x450b_a041, // sshllb z1.h, z2.b, #3
            0x4ea3_8441, // add v1.4s, v2.4s, v3.4s
            0x8b03_0041, // add x1, x2, x3
        ] {
            assert!(!is_vector_function(word, features), "{word:#010x}");
        }
    }
}
