//! Optional extensions of AArch64 hosts.
//!
//! Armv8.0 is the base of all native code: Cortex-A53, A57 and A72 and the first
//! Neoverse servers have nothing else but CRC32 and sometimes the cryptographic
//! instructions. CRC32 is optional in Armv8.0, but every one of them has it, so the
//! baseline contains it.

use std::cell::Cell;
use std::ops::{BitOr, BitOrAssign};

use super::Baseline;

/// A set of optional extensions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extensions(u32);

impl Extensions {
    /// The base instructions.
    pub const NONE: Self = Self(0);
    /// `CRC32B` to `CRC32CX`.
    pub const CRC: Self = Self(1 << 0);
    /// Atomic memory operations, `SWP`, `CAS` and `CASP`.
    pub const LSE: Self = Self(1 << 1);
    /// An access within 16 aligned bytes is atomic, whatever its alignment, and so
    /// are `LDP` and `STP` of 16 aligned bytes. No instruction belongs to it.
    pub const LSE2: Self = Self(1 << 2);
    /// `LDAPR`.
    pub const RCPC: Self = Self(1 << 3);
    /// `LDAPUR` and `STLUR`.
    pub const RCPC2: Self = Self(1 << 4);
    /// `CFINV`, `RMIF` and `SETF`.
    pub const FLAGM: Self = Self(1 << 5);
    /// `AXFLAG` and `XAFLAG`.
    pub const FLAGM2: Self = Self(1 << 6);
    /// `FJCVTZS`.
    pub const JSCVT: Self = Self(1 << 7);
    /// `FCMLA` and `FCADD`.
    pub const FCMA: Self = Self(1 << 8);
    /// `SQRDMLAH` and `SQRDMLSH`.
    pub const RDM: Self = Self(1 << 9);
    /// `SDOT` and `UDOT`.
    pub const DOTPROD: Self = Self(1 << 10);
    /// Arithmetic of half precision. The conversions to and from single and double
    /// precision are base instructions.
    pub const FP16: Self = Self(1 << 11);
    /// `FMLAL` and `FMLSL`.
    pub const FHM: Self = Self(1 << 12);
    /// `BFDOT`, `BFMMLA`, `BFMLAL` and `BFCVT`.
    pub const BF16: Self = Self(1 << 13);
    /// `USDOT`, `SUDOT`, `SMMLA`, `UMMLA` and `USMMLA`.
    pub const I8MM: Self = Self(1 << 14);
    /// `FRINT32` and `FRINT64`.
    pub const FRINTTS: Self = Self(1 << 15);
    /// `AESE`, `AESD`, `AESMC` and `AESIMC`.
    pub const AES: Self = Self(1 << 16);
    /// `PMULL` of 64-bit elements.
    pub const PMULL: Self = Self(1 << 17);
    /// SHA-1 and SHA-256.
    pub const SHA2: Self = Self(1 << 18);
    /// SHA-512, `EOR3`, `BCAX`, `XAR` and `RAX1`. The standard library reports both
    /// extensions as one.
    pub const SHA3: Self = Self(1 << 19);
    /// SM3 and SM4, which the standard library reports as one.
    pub const SM4: Self = Self(1 << 20);
    /// `FPCR.AH`, `FPCR.FIZ` and `FPCR.NEP`. No instruction belongs to it.
    pub const AFP: Self = Self(1 << 21);
    /// What no lowerer asks for, such as SVE, memory tags or `SB`. The table of
    /// encodings ends with Armv8.7.
    pub const OTHER: Self = Self(1 << 31);

    /// Every extension.
    pub const ALL: Self = Self(!0);

    /// Every extension without [`Self::CRC`], which the baseline contains.
    pub const OPTIONAL: Self = Self(!Self::CRC.0);

    /// What an Apple M1 lacks. It has [`Self::FLAGM2`], but [`host`] finds this
    /// extension only together with [`Self::AFP`].
    pub const NEWER_THAN_M1: Self = Self(
        Self::BF16.0 | Self::I8MM.0 | Self::SM4.0 | Self::AFP.0 | Self::FLAGM2.0 | Self::OTHER.0,
    );

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// `self` without `other`.
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// The extensions of both sets.
    pub const fn common(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

impl BitOr for Extensions {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOrAssign for Extensions {
    fn bitor_assign(&mut self, other: Self) {
        *self = *self | other;
    }
}

thread_local! {
    /// What [`without`] takes away from this thread.
    static HIDDEN: Cell<Extensions> = const { Cell::new(Extensions::NONE) };
    /// Whether [`with_all`] calls the code.
    static HAS_ALL: Cell<bool> = const { Cell::new(false) };
}

/// The extensions that native code must not use although the host may have them.
/// Another host only examines A64 code, so the environment changes nothing there.
pub fn hidden() -> Extensions {
    let by_environment = match super::baseline() {
        _ if cfg!(not(target_arch = "aarch64")) || HAS_ALL.get() => Extensions::NONE,
        None => Extensions::NONE,
        Some(Baseline::AppleM1) => Extensions::NEWER_THAN_M1,
        Some(Baseline::Sse42 | Baseline::Nehalem | Baseline::Minimum) => Extensions::OPTIONAL,
    };
    by_environment | HIDDEN.get()
}

/// The extensions that native code can use on this host. There are none on hosts of
/// another architecture.
pub fn host() -> Extensions {
    let complete = if HAS_ALL.get() {
        Extensions::ALL
    } else {
        detected()
    };
    complete.without(hidden())
}

/// Call `run` on this thread, whose assemblers then write the instructions of every
/// extension. It is for tests that compare words with those of another assembler, and
/// the code must not run.
#[doc(hidden)]
pub fn with_all<T>(run: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            HAS_ALL.set(self.0);
        }
    }
    let _restore = Restore(HAS_ALL.replace(true));
    run()
}

/// Call `run` on this thread, whose lowerers then have a host without `extensions`.
/// Native code that exists already must not run in the meantime if it needs one of
/// them for its state: with [`Extensions::AFP`], it needs another FPCR.
#[doc(hidden)]
pub fn without<T>(extensions: Extensions, run: impl FnOnce() -> T) -> T {
    struct Restore(Extensions);
    impl Drop for Restore {
        fn drop(&mut self) {
            HIDDEN.set(self.0);
        }
    }
    let _restore = Restore(HIDDEN.replace(HIDDEN.get() | extensions));
    run()
}

#[cfg(not(target_arch = "aarch64"))]
fn detected() -> Extensions {
    Extensions::NONE
}

#[cfg(target_arch = "aarch64")]
fn detected() -> Extensions {
    use std::arch::is_aarch64_feature_detected as has;
    use std::sync::OnceLock;

    static DETECTED: OnceLock<Extensions> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        let has_afp = has_alternate_floating_point();
        [
            (has!("crc"), Extensions::CRC),
            (has!("lse"), Extensions::LSE),
            (has!("lse2"), Extensions::LSE2),
            (has!("rcpc"), Extensions::RCPC),
            (has!("rcpc2"), Extensions::RCPC2),
            (has!("flagm"), Extensions::FLAGM),
            // FEAT_FlagM2 is part of Armv8.5 and FEAT_AFP of Armv8.7. The detection
            // macro has no stable name for either.
            (has_afp, Extensions::FLAGM2),
            (has!("jsconv"), Extensions::JSCVT),
            (has!("fcma"), Extensions::FCMA),
            (has!("rdm"), Extensions::RDM),
            (has!("dotprod"), Extensions::DOTPROD),
            (has!("fp16"), Extensions::FP16),
            (has!("fhm"), Extensions::FHM),
            (has!("bf16"), Extensions::BF16),
            (has!("i8mm"), Extensions::I8MM),
            (has!("frintts"), Extensions::FRINTTS),
            (has!("aes"), Extensions::AES),
            (has!("pmull"), Extensions::PMULL),
            (has!("sha2"), Extensions::SHA2),
            (has!("sha3"), Extensions::SHA3),
            (has!("sm4"), Extensions::SM4),
            (has_afp, Extensions::AFP),
        ]
        .into_iter()
        .filter(|(present, _)| *present)
        .fold(Extensions::NONE, |all, (_, extension)| all | extension)
    })
}

/// Whether the host has FEAT_AFP. `FPCR.AH` is writable at EL0 on hosts that have it
/// and reads as zero on others.
#[cfg(target_arch = "aarch64")]
fn has_alternate_floating_point() -> bool {
    let result: u64;
    // SAFETY: the sequence restores FPCR before it ends and performs no floating-point
    // operation while the probe value is active. FPCR.AH is RES0 without FEAT_AFP,
    // where the write has no effect.
    unsafe {
        core::arch::asm!(
            "mrs {saved}, fpcr",
            "orr {probe}, {saved}, #2",
            "msr fpcr, {probe}",
            "mrs {probe}, fpcr",
            "msr fpcr, {saved}",
            saved = out(reg) _,
            probe = out(reg) result,
            options(nomem, nostack, preserves_flags),
        );
    }
    result & 2 != 0
}

/// (mask, value, extension) of the instructions that are not part of Armv8.0. An
/// instruction needs all extensions of the entries that match. Arm DDI 0487, C4.1,
/// and the A64 instruction descriptions of DDI 0602 (2025-12).
const ENCODINGS: &[(u32, u32, Extensions)] = &[
    // LDADD, LDCLR, LDEOR, LDSET, LDSMAX, LDSMIN, LDUMAX, LDUMIN, then SWP.
    (0x3f20_8c00, 0x3820_0000, Extensions::LSE),
    (0x3f20_fc00, 0x3820_8000, Extensions::LSE),
    // CAS and CASP.
    (0x3fa0_7c00, 0x08a0_7c00, Extensions::LSE),
    (0xbfa0_7c00, 0x0820_7c00, Extensions::LSE),
    // LDAPR, LDAPUR and STLUR.
    (0x3fe0_fc00, 0x38a0_c000, Extensions::RCPC),
    (0x3f20_0c00, 0x1900_0000, Extensions::RCPC2),
    // CRC32.
    (0x7fe0_e000, 0x1ac0_4000, Extensions::CRC),
    // CFINV, RMIF, SETF8 and SETF16, then XAFLAG and AXFLAG.
    (0xffff_f0ff, 0xd500_401f, Extensions::FLAGM),
    (0xffe0_7c10, 0xba00_0400, Extensions::FLAGM),
    (0xffff_bc1f, 0x3a00_080d, Extensions::FLAGM),
    (0xffff_f0ff, 0xd500_403f, Extensions::FLAGM2),
    (0xffff_f0ff, 0xd500_405f, Extensions::FLAGM2),
    // FJCVTZS.
    (0xffff_fc00, 0x1e7e_0000, Extensions::JSCVT),
    // FCMLA and FCADD, by vector and by element. Those of halves also need FP16.
    (0xbf20_e400, 0x2e00_c400, Extensions::FCMA),
    (0xbf20_ec00, 0x2e00_e400, Extensions::FCMA),
    (0xbf00_9400, 0x2f00_1000, Extensions::FCMA),
    (0xbfe0_e400, 0x2e40_c400, Extensions::FP16),
    (0xbfe0_ec00, 0x2e40_e400, Extensions::FP16),
    (0xbfc0_9400, 0x2f40_1000, Extensions::FP16),
    // SQRDMLAH and SQRDMLSH, scalar, by vector and by element.
    (0xff20_f400, 0x7e00_8400, Extensions::RDM),
    (0xbf20_f400, 0x2e00_8400, Extensions::RDM),
    (0xff00_d400, 0x7f00_d000, Extensions::RDM),
    (0xbf00_d400, 0x2f00_d000, Extensions::RDM),
    // SDOT and UDOT, by vector and by element.
    (0x9fe0_fc00, 0x0e80_9400, Extensions::DOTPROD),
    (0x9fc0_f400, 0x0f80_e000, Extensions::DOTPROD),
    // SMMLA and UMMLA, USMMLA, USDOT, then USDOT and SUDOT by element.
    (0xdfe0_fc00, 0x4e80_a400, Extensions::I8MM),
    (0xffe0_fc00, 0x4e80_ac00, Extensions::I8MM),
    (0xbfe0_fc00, 0x0e80_9c00, Extensions::I8MM),
    (0xbf40_f400, 0x0f00_f000, Extensions::I8MM),
    // BFDOT, BFMMLA, BFMLALB and BFMLALT, BFDOT and BFMLAL by element, BFCVTN and
    // BFCVT.
    (0xbfe0_fc00, 0x2e40_fc00, Extensions::BF16),
    (0xffe0_fc00, 0x6e40_ec00, Extensions::BF16),
    (0xbfe0_fc00, 0x2ec0_fc00, Extensions::BF16),
    (0xbf40_f400, 0x0f40_f000, Extensions::BF16),
    (0xbfff_fc00, 0x0ea1_6800, Extensions::BF16),
    (0xffff_fc00, 0x1e63_4000, Extensions::BF16),
    // FRINT32Z, FRINT32X, FRINT64Z and FRINT64X, scalar and vector.
    (0xffbe_7c00, 0x1e28_4000, Extensions::FRINTTS),
    (0x9fbf_ec00, 0x0e21_e800, Extensions::FRINTTS),
    // FMLAL and FMLSL, FMLAL2 and FMLSL2, then all of them by element.
    (0xbf60_fc00, 0x0e20_ec00, Extensions::FHM),
    (0xbf60_fc00, 0x2e20_cc00, Extensions::FHM),
    (0xbfc0_b400, 0x0f80_0000, Extensions::FHM),
    (0xbfc0_b400, 0x2f80_8000, Extensions::FHM),
    // AESE, AESD, AESMC and AESIMC.
    (0xffff_cc00, 0x4e28_4800, Extensions::AES),
    // PMULL and PMULL2 of 64-bit elements.
    (0xbfe0_fc00, 0x0ee0_e000, Extensions::PMULL),
    // SHA-1 and SHA-256 with three and with two registers.
    (0xffe0_8c00, 0x5e00_0000, Extensions::SHA2),
    (0xffff_cc00, 0x5e28_0800, Extensions::SHA2),
    // EOR3 and BCAX, XAR, RAX1, SHA512H, SHA512H2 and SHA512SU1, SHA512SU0.
    (0xffc0_8000, 0xce00_0000, Extensions::SHA3),
    (0xffe0_0000, 0xce80_0000, Extensions::SHA3),
    (0xffe0_f000, 0xce60_8000, Extensions::SHA3),
    (0xffff_fc00, 0xcec0_8000, Extensions::SHA3),
    // SM3SS1, SM3TT, SM3PARTW and SM4EKEY, SM4E.
    (0xffe0_8000, 0xce40_0000, Extensions::SM4),
    (0xffe0_c000, 0xce40_8000, Extensions::SM4),
    (0xffe0_f000, 0xce60_c000, Extensions::SM4),
    (0xffff_fc00, 0xcec0_8400, Extensions::SM4),
    // Scalar instructions with the type of halves: conversions of fixed-point numbers,
    // everything with one or two operands, and fused operations.
    (0x7fe0_0000, 0x1ec0_0000, Extensions::FP16),
    (0x7fe0_0000, 0x1ee0_0000, Extensions::FP16),
    (0xffc0_0000, 0x1fc0_0000, Extensions::FP16),
    // Vector instructions and their scalar forms on halves: three registers, two
    // registers, pairs, across lanes, immediate, conversions of fixed-point numbers,
    // and by element.
    (0x9f60_c400, 0x0e40_0400, Extensions::FP16),
    (0xdf60_c400, 0x5e40_0400, Extensions::FP16),
    (0x9f7e_0c00, 0x0e78_0800, Extensions::FP16),
    (0xdf7e_0c00, 0x5e78_0800, Extensions::FP16),
    (0xff3e_cc00, 0x5e30_c800, Extensions::FP16),
    (0xbf3e_cc00, 0x0e30_c800, Extensions::FP16),
    (0xbff8_fc00, 0x0f00_fc00, Extensions::FP16),
    (0x9ff0_fc00, 0x0f10_e400, Extensions::FP16),
    (0x9ff0_fc00, 0x0f10_fc00, Extensions::FP16),
    (0xdff0_fc00, 0x5f10_e400, Extensions::FP16),
    (0xdff0_fc00, 0x5f10_fc00, Extensions::FP16),
    (0xbfc0_b400, 0x0f00_1000, Extensions::FP16),
    (0xffc0_b400, 0x5f00_1000, Extensions::FP16),
    (0x9fc0_f400, 0x0f00_9000, Extensions::FP16),
    (0xdfc0_f400, 0x5f00_9000, Extensions::FP16),
    // Limited ordering: LDLAR and STLLR.
    (0x3fa0_8000, 0x0880_0000, Extensions::OTHER),
    // Single-copy atomic 64-byte accesses, RCWCAS and other neighbors of SWP.
    (0x3f20_9c00, 0x3820_9000, Extensions::OTHER),
    (0x3f20_ac00, 0x3820_a000, Extensions::OTHER),
    // Memory copies, LDIAPP, STILP and the vector registers of LRCPC3.
    (0x3f20_0400, 0x1900_0400, Extensions::OTHER),
    (0x3f20_0c00, 0x1900_0800, Extensions::OTHER),
    (0x3f20_0c00, 0x1d00_0800, Extensions::OTHER),
    (0xbf9f_fc00, 0x0d01_8400, Extensions::OTHER),
    // Authenticated loads, then the pointer authentication of registers and branches.
    (0xff20_0400, 0xf820_0400, Extensions::OTHER),
    (0xffff_8000, 0xdac1_0000, Extensions::OTHER),
    (0xffe0_fc00, 0x9ac0_3000, Extensions::OTHER),
    (0xfe1f_f800, 0xd61f_0800, Extensions::OTHER),
    // Memory tagging: tags of addresses, LDG and STG, STGP.
    (0xbfc0_0000, 0x9180_0000, Extensions::OTHER),
    (0xffe0_f000, 0x9ac0_1000, Extensions::OTHER),
    (0xdfe0_fc00, 0x9ac0_0000, Extensions::OTHER),
    (0xff20_0000, 0xd920_0000, Extensions::OTHER),
    (0xfe40_0000, 0x6800_0000, Extensions::OTHER),
    // FEAT_CSSC: CTZ, CNT and ABS, then SMAX, UMAX, SMIN and UMIN.
    (0x7fff_f800, 0x5ac0_1800, Extensions::OTHER),
    (0x7fff_fc00, 0x5ac0_2000, Extensions::OTHER),
    (0x7fe0_f000, 0x1ac0_6000, Extensions::OTHER),
    (0x7fc0_0000, 0x11c0_0000, Extensions::OTHER),
    // SB.
    (0xffff_ffff, 0xd503_30ff, Extensions::OTHER),
    // SME and SVE.
    (0x9e00_0000, 0x8000_0000, Extensions::OTHER),
    (0x1e00_0000, 0x0400_0000, Extensions::OTHER),
];

/// `FCVT` from half to single and to double precision, which are base instructions.
const WIDENS_HALF: (u32, u32) = (0xffff_7c00, 0x1ee2_4000);

/// For each value of the bits from 24 on, the [`ENCODINGS`] that a word with them can
/// match, one bit for each. Most words have none.
static CANDIDATES: [u128; 256] = candidates();

const fn candidates() -> [u128; 256] {
    assert!(ENCODINGS.len() <= 128);
    let mut result = [0; 256];
    let mut entry = 0;
    while entry < ENCODINGS.len() {
        let (mask, value, _) = ENCODINGS[entry];
        let mut byte = 0;
        while byte < 256 {
            if byte as u32 & mask >> 24 == value >> 24 {
                result[byte] |= 1 << entry;
            }
            byte += 1;
        }
        entry += 1;
    }
    result
}

/// The extensions that a processor must have to execute `word`. Words that no
/// processor can execute have any result.
pub fn needed_by(word: u32) -> Extensions {
    let mut candidates = CANDIDATES[(word >> 24) as usize];
    let mut needed = Extensions::NONE;
    while candidates != 0 {
        let (mask, value, extension) = ENCODINGS[candidates.trailing_zeros() as usize];
        if word & mask == value {
            needed |= extension;
        }
        candidates &= candidates - 1;
    }
    if word & WIDENS_HALF.0 == WIDENS_HALF.1 {
        return Extensions::NONE;
    }
    needed
}

/// Finds instructions of hidden extensions in the code of an assembler, which has one
/// and calls [`Self::check`] for every instruction. Without a restriction, this is one
/// comparison.
#[derive(Clone, Copy, Debug)]
pub struct WordCheck {
    hidden: Extensions,
}

impl Default for WordCheck {
    fn default() -> Self {
        Self { hidden: hidden() }
    }
}

impl WordCheck {
    /// Let `extensions` pass, for tests that examine code for another host.
    #[doc(hidden)]
    pub fn allow(&mut self, extensions: Extensions) {
        self.hidden = self.hidden.without(extensions);
    }

    /// Panics if `word` needs an extension that native code must not use.
    #[inline]
    #[track_caller]
    pub fn check(self, word: u32) {
        if !self.hidden.is_empty() {
            self.compare(word);
        }
    }

    #[cold]
    #[track_caller]
    fn compare(self, word: u32) {
        let needed = needed_by(word).common(self.hidden);
        assert!(
            needed.is_empty(),
            "native code has {word:#010x}, which needs {needed:?} of the host"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instructions_name_their_extensions() {
        for (word, extension, name) in [
            (0xb8e1_0043_u32, Extensions::LSE, "ldaddal w1, w3, [x2]"),
            (0xf821_8043, Extensions::LSE, "swp x1, x3, [x2]"),
            (0xc8a1_7c43, Extensions::LSE, "cas x1, x3, [x2]"),
            (0x4822_7cc4, Extensions::LSE, "casp x2, x3, x4, x5, [x6]"),
            (0xf8bf_c041, Extensions::RCPC, "ldapr x1, [x2]"),
            (0xd941_0083, Extensions::RCPC2, "ldapur x3, [x4, #16]"),
            (0x9ac2_4c20, Extensions::CRC, "crc32x w0, w1, x2"),
            (0xd500_401f, Extensions::FLAGM, "cfinv"),
            (0xba02_0440, Extensions::FLAGM, "rmif x2, #4, #0"),
            (0x3a00_084d, Extensions::FLAGM, "setf8 w2"),
            (0xd500_405f, Extensions::FLAGM2, "axflag"),
            (0x1e7e_0020, Extensions::JSCVT, "fjcvtzs w0, d1"),
            (0x6e82_c420, Extensions::FCMA, "fcmla v0.4s, v1.4s, v2.4s"),
            (0x6e42_8420, Extensions::RDM, "sqrdmlah v0.8h, v1.8h, v2.8h"),
            (0x4e82_9420, Extensions::DOTPROD, "sdot, by vector"),
            (0x6f82_e020, Extensions::DOTPROD, "udot, by element"),
            (0x4e82_9c20, Extensions::I8MM, "usdot v0.4s, v1.16b, v2.16b"),
            (0x4e82_a420, Extensions::I8MM, "smmla v0.4s, v1.16b, v2.16b"),
            (0x6e42_fc20, Extensions::BF16, "bfdot v0.4s, v1.8h, v2.8h"),
            (0x1e63_4020, Extensions::BF16, "bfcvt h0, s1"),
            (0x1e68_4020, Extensions::FRINTTS, "frint32z d0, d1"),
            (0x6e61_f820, Extensions::FRINTTS, "frint64x v0.2d, v1.2d"),
            (0x4e22_ec20, Extensions::FHM, "fmlal v0.4s, v1.4h, v2.4h"),
            (0x4e28_4820, Extensions::AES, "aese v0.16b, v1.16b"),
            (0x0ee2_e020, Extensions::PMULL, "pmull v0.1q, v1.1d, v2.1d"),
            (0x5e02_4020, Extensions::SHA2, "sha256h q0, q1, v2.4s"),
            (0xce02_0c20, Extensions::SHA3, "eor3"),
            (0xce62_8020, Extensions::SHA3, "sha512h q0, q1, v2.2d"),
            (0xcec0_8420, Extensions::SM4, "sm4e v0.4s, v1.4s"),
            (0x1ee2_2820, Extensions::FP16, "fadd h0, h1, h2"),
            (0x1fc2_0c20, Extensions::FP16, "fmadd h0, h1, h2, h3"),
            (0x9ef8_0020, Extensions::FP16, "fcvtzs x0, h1"),
            (0x4e42_1420, Extensions::FP16, "fadd v0.8h, v1.8h, v2.8h"),
            (0x6ef9_f820, Extensions::FP16, "fsqrt v0.8h, v1.8h"),
            (0x4f02_1020, Extensions::FP16, "fmla v0.8h, v1.8h, v2.h[0]"),
            (0x04bf_5020, Extensions::OTHER, "addvl x0, xzr, #1"),
        ] {
            assert_eq!(needed_by(word), extension, "{word:#010x} {name}");
        }
    }

    #[test]
    fn the_candidates_leave_out_no_match() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for round in 0..500_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let random = state as u32;
            // Half of the words are instructions of one entry.
            let (mask, value, _) = ENCODINGS[(state >> 32) as usize % ENCODINGS.len()];
            let word = match round % 2 {
                0 => random,
                _ => random & !mask | value,
            };
            let expected = ENCODINGS
                .iter()
                .filter(|(mask, value, _)| word & mask == *value)
                .fold(Extensions::NONE, |all, (_, _, extension)| all | *extension);
            if word & WIDENS_HALF.0 != WIDENS_HALF.1 {
                assert_eq!(needed_by(word), expected, "{word:#010x}");
            }
        }
    }

    #[test]
    fn base_instructions_need_nothing() {
        for (word, name) in [
            (0x8b02_0020_u32, "add x0, x1, x2"),
            (0xc85f_fc41, "ldaxr x1, [x2]"),
            (0xc803_fc41, "stlxr w3, x1, [x2]"),
            (0xc8df_fc41, "ldar x1, [x2]"),
            (0xf862_7820, "ldr x0, [x1, x2, lsl #3]"),
            (0x1ee2_4020, "fcvt s0, h1"),
            (0x1ee2_c020, "fcvt d0, h1"),
            (0x1e23_c020, "fcvt h0, s1"),
            (0x4e21_7820, "fcvtl2 v0.4s, v1.8h"),
            (0x1e62_2820, "fadd d0, d1, d2"),
            (0x9eae_0020, "fmov x0, v1.d[1]"),
            (0x0e22_e020, "pmull v0.8h, v1.8b, v2.8b"),
            (0x6e42_b420, "sqrdmulh v0.8h, v1.8h, v2.8h"),
            (0x4e42_8420, "add v0.8h, v1.8h, v2.8h"),
            (0x4e42_9c20, "mul v0.8h, v1.8h, v2.8h"),
            (0x0f18_a420, "sshll v0.4s, v1.4h, #8"),
            (0xd53b_4200, "mrs x0, nzcv"),
            (0xd503_233f, "paciasp"),
            (0x4f03_f600, "fmov v0.4s, #1.0"),
        ] {
            assert_eq!(needed_by(word), Extensions::NONE, "{word:#010x} {name}");
        }
    }

    #[test]
    fn a_thread_can_hide_extensions() {
        let before = hidden();
        without(Extensions::LSE, || {
            assert!(hidden().contains(Extensions::LSE));
            without(Extensions::AFP, || {
                assert!(hidden().contains(Extensions::LSE | Extensions::AFP));
                assert!(host().common(Extensions::LSE | Extensions::AFP).is_empty());
            });
            // The base instructions pass.
            WordCheck::default().check(0x8b02_0020);
        });
        assert_eq!(hidden(), before);
    }

    #[test]
    fn a_thread_can_examine_every_extension() {
        let before = (host(), hidden());
        with_all(|| {
            assert_eq!(host(), Extensions::ALL);
            WordCheck::default().check(0xb8e1_0043);
            without(Extensions::LSE, || {
                assert_eq!(hidden(), Extensions::LSE);
                assert_eq!(host(), Extensions::ALL.without(Extensions::LSE));
            });
        });
        assert_eq!((host(), hidden()), before);
    }

    #[test]
    #[should_panic(expected = "needs")]
    fn hidden_instructions_stop_the_assembler() {
        without(Extensions::LSE, || {
            WordCheck::default().check(0xb8e1_0043);
        });
    }
}
