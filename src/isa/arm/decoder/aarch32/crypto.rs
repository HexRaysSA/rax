//! AES, SHA and 64-bit polynomial multiplication in Arm DDI0597.
use super::{Aarch32Decoder, Mnemonic};

#[derive(Clone, Copy)]
pub(crate) enum CryptoFeature {
    Aes,
    Pmull,
    Sha1,
    Sha256,
}

impl Mnemonic {
    pub(crate) fn aarch32_crypto_feature(self) -> Option<CryptoFeature> {
        Some(match self {
            Self::AESE | Self::AESD | Self::AESMC | Self::AESIMC => CryptoFeature::Aes,
            Self::SHA1C
            | Self::SHA1P
            | Self::SHA1M
            | Self::SHA1H
            | Self::SHA1SU0
            | Self::SHA1SU1 => CryptoFeature::Sha1,
            Self::SHA256H | Self::SHA256H2 | Self::SHA256SU0 | Self::SHA256SU1 => {
                CryptoFeature::Sha256
            }
            Self::VMULL_P64 => CryptoFeature::Pmull,
            _ => return None,
        })
    }
}

pub(crate) struct CryptoFields {
    pub mnemonic: Mnemonic,
    /// Encoded D register indices. For a Q operand the index is the first D register.
    pub d: u8,
    pub n: u8,
    pub m: u8,
}

impl Aarch32Decoder {
    pub(crate) fn crypto_fields(raw: u32) -> Option<Result<CryptoFields, ()>> {
        use Mnemonic::*;

        let d = (((raw >> 18) & 16) | ((raw >> 12) & 15)) as u8;
        let n = (((raw >> 3) & 16) | ((raw >> 16) & 15)) as u8;
        let m = (((raw >> 1) & 16) | (raw & 15)) as u8;
        let size = (raw >> 18) & 3;
        let (mnemonic, valid) = if raw & 0xffb3_0f10 == 0xf3b0_0300 {
            let operation = match (raw >> 6) & 3 {
                0 => AESE,
                1 => AESD,
                2 => AESMC,
                _ => AESIMC,
            };
            (operation, size == 0 && (d | m) & 1 == 0)
        } else if raw & 0xfe80_0f10 == 0xf200_0c00 {
            let operation = match ((raw >> 22) & 4) | ((raw >> 20) & 3) {
                0 => SHA1C,
                1 => SHA1P,
                2 => SHA1M,
                3 => SHA1SU0,
                4 => SHA256H,
                5 => SHA256H2,
                6 => SHA256SU1,
                _ => return Some(Err(())),
            };
            (operation, raw & (1 << 6) != 0 && (d | n | m) & 1 == 0)
        } else if raw & 0xffb3_0fd0 == 0xf3b1_02c0 {
            (SHA1H, size == 2 && (d | m) & 1 == 0)
        } else if raw & 0xffb3_0fd0 == 0xf3b2_0380 {
            (SHA1SU1, size == 2 && (d | m) & 1 == 0)
        } else if raw & 0xffb3_0fd0 == 0xf3b2_03c0 {
            (SHA256SU0, size == 2 && (d | m) & 1 == 0)
        } else if raw & 0xfeb0_0f50 == 0xf2a0_0e00 {
            (VMULL_P64, raw & (1 << 24) == 0 && d & 1 == 0)
        } else {
            return None;
        };
        Some(if valid {
            Ok(CryptoFields { mnemonic, d, n, m })
        } else {
            Err(())
        })
    }
}
