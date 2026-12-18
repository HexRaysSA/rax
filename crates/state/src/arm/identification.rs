//! Shared AArch32 feature fields and their AArch64 system register aliases.

/// Full-precision, non-trapping D32 profile used for both MVFR views.
pub const PROFILE_IDS: [u32; 3] = [0x10110222, 0x13211111, 0x43];

pub const ID_ISAR5_AES: u32 = 15 << 4;
pub const ID_ISAR5_SHA1: u32 = 15 << 8;
pub const ID_ISAR5_SHA2: u32 = 15 << 12;
pub const ID_ISAR5_CRYPTO: u32 = ID_ISAR5_AES | ID_ISAR5_SHA1 | ID_ISAR5_SHA2;
pub const ID_ISAR5_VCMA: u32 = 15 << 28;
pub const ID_ISAR5_RDM: u32 = 15 << 24;
pub const ID_ISAR6_JSCVT: u32 = 15;
pub const ID_ISAR6_DP: u32 = 15 << 4;

pub const ID_ISAR6_I8MM: u32 = 0x0f00_0000;
pub const ID_ISAR6_BF16: u32 = 0x00f0_0000;

pub fn sanitize_id_isar5_crypto(mut value: u32) -> u32 {
    if value & ID_ISAR5_AES > 2 << 4 {
        value &= !ID_ISAR5_AES;
    }
    if value & ID_ISAR5_SHA1 > 1 << 8 {
        value &= !ID_ISAR5_SHA1;
    }
    if value & ID_ISAR5_SHA2 > 1 << 12 {
        value &= !ID_ISAR5_SHA2;
    }
    value
}

pub const ID_ISAR6_FHM: u32 = 15 << 8;

fn has_integer_simd(mvfr0: u32, mvfr1: u32) -> bool {
    mvfr0 & 15 == 2 && (mvfr1 >> 12) & 15 == 1
}

/// Both extensions require integer Advanced SIMD. FCMA adds FP32 and leaves
/// FP16 arithmetic independently optional.
pub fn effective_id_isar5(mut id_isar5: u32, mvfr0: u32, mvfr1: u32) -> u32 {
    let has_integer_simd = has_integer_simd(mvfr0, mvfr1);
    let has_simd_single = (mvfr1 >> 16) & 15 == 1;
    if !has_integer_simd || id_isar5 & ID_ISAR5_RDM != 1 << 24 {
        id_isar5 &= !ID_ISAR5_RDM;
    }
    if !(has_integer_simd && has_simd_single) || id_isar5 & ID_ISAR5_VCMA != 1 << 28 {
        id_isar5 &= !ID_ISAR5_VCMA;
    }
    if has_integer_simd {
        sanitize_id_isar5_crypto(id_isar5)
    } else {
        id_isar5 & !ID_ISAR5_CRYPTO
    }
}

/// Project the optional SIMD and FP fields through the active AArch32 profile.
pub fn effective_id_isar6(mut id_isar6: u32, mvfr0: u32, mvfr1: u32) -> u32 {
    // VJCVT consumes binary64, unlike the raw 64-bit storage operations.
    let has_scalar_double = matches!(mvfr0 & 15, 1 | 2) && matches!((mvfr0 >> 8) & 15, 1 | 2);
    if !has_scalar_double || id_isar6 & ID_ISAR6_JSCVT != 1 {
        id_isar6 &= !ID_ISAR6_JSCVT;
    }
    let has_simd_integer = has_integer_simd(mvfr0, mvfr1);
    let has_simd_single = (mvfr1 >> 16) & 15 == 1;
    let has_simd_half = (mvfr1 >> 20) & 15 == 2;
    if !has_simd_integer || id_isar6 & ID_ISAR6_DP != 1 << 4 {
        id_isar6 &= !ID_ISAR6_DP;
    }
    if !has_simd_integer || id_isar6 & ID_ISAR6_I8MM != 1 << 24 {
        id_isar6 &= !ID_ISAR6_I8MM;
    }
    if !(has_simd_integer && has_simd_single && has_simd_half) || id_isar6 & ID_ISAR6_FHM != 1 << 8
    {
        id_isar6 &= !ID_ISAR6_FHM;
    }
    let has_scalar_single = matches!((mvfr0 >> 4) & 15, 1 | 2);
    if !(has_simd_integer && has_simd_single && has_scalar_single)
        || id_isar6 & ID_ISAR6_BF16 != 1 << 20
    {
        id_isar6 &= !ID_ISAR6_BF16;
    }
    id_isar6
}
