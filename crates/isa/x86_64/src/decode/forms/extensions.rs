//! Encodings that the lifter translates although this CPU can refuse them.
//!
//! The lifter knows every extension that it can express, but the CPU raises #UD
//! for those that it does not have, and #UD or #NM for vector registers that the
//! control registers do not make available. The interpreter runs such an
//! instruction, so that it raises the exception at the right place.

use rax_smir::lift::x86_64::X86LiftMode;

use super::legacy::prefix_is_reserved;
use super::vector_state::{
    Availability, Registers, evex_registers, legacy_registers, vex_registers,
};
use crate::cpu::X86_64Vcpu;

/// Extensions that an embedder can switch on, and registers that the guest can.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Extensions {
    pub(crate) apx: bool,
    pub(crate) sse4a: bool,
    /// AVX512ER, AVX512PF, AVX512_4FMAPS and AVX512_4VNNIW.
    pub(crate) xeon_phi: bool,
    pub(crate) vp2intersect: bool,
    /// Dot products of AVX10.2.
    pub(crate) media: bool,
    pub(crate) vminmax: bool,
    /// Saturating conversions of AVX10.2.
    pub(crate) saturating: bool,
    /// AMD TBM, in a mode that permits it.
    pub(crate) tbm: bool,
    /// The mode has the VEX, EVEX and XOP prefixes. The mode tag of a region
    /// tells real mode and virtual-8086 mode apart, so [`Self::key`] does not.
    pub(crate) vector_prefixes: bool,
    pub(crate) vectors: Availability,
}

/// Mandatory prefix of an instruction, encoded as in VEX.pp.
const NONE: u8 = 0;
const P66: u8 = 1;
const F3: u8 = 2;
const F2: u8 = 3;

/// Prefix fields and opcode of an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Encoding {
    Legacy {
        /// 0 for one-byte opcodes, 1 for 0F, 2 for 0F 38 and 3 for 0F 3A.
        map: u8,
        opcode: u8,
        operand_size: bool,
        repeat: Option<u8>,
        rex2: bool,
        modrm: u8,
    },
    Vex {
        map: u8,
        prefix: u8,
        opcode: u8,
    },
    Evex {
        map: u8,
        prefix: u8,
        opcode: u8,
        mask: u8,
        /// B4 is 1 or U is 0, which only a CPU with APX accepts.
        extended: bool,
    },
    X87 {
        rex2: bool,
    },
    /// XOP checks its extension when it executes.
    Xop,
    Tbm,
}

fn decode(mode: X86LiftMode, bytes: &[u8]) -> Option<Encoding> {
    let mode64 = mode == X86LiftMode::Mode64;
    let mut operand_size = false;
    let mut repeat = None;
    let mut index = 0;
    loop {
        match *bytes.get(index)? {
            0x66 => operand_size = true,
            prefix @ (0xF2 | 0xF3) => repeat = Some(prefix),
            0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x67 | 0xF0 => {}
            0x40..=0x4F if mode64 => {}
            _ => break,
        }
        index += 1;
    }
    let rest = &bytes[index..];
    // Outside 64-bit mode these bytes are LDS, LES and BOUND with a memory
    // operand.
    let is_prefix = mode64 || rest.get(1).is_some_and(|byte| byte >> 6 == 3);
    let legacy = |map, opcode, rex2, behind: &[u8]| Encoding::Legacy {
        map,
        opcode,
        operand_size,
        repeat,
        rex2,
        modrm: behind.first().copied().unwrap_or(0),
    };
    Some(match *rest {
        [0xC5, payload, opcode, ..] if is_prefix => Encoding::Vex {
            map: 1,
            prefix: payload & 3,
            opcode,
        },
        [0xC4, map, payload, opcode, ..] if is_prefix => Encoding::Vex {
            map: map & 0x1F,
            prefix: payload & 3,
            opcode,
        },
        [0x62, payload0, payload1, payload2, opcode, ..] if is_prefix => Encoding::Evex {
            map: payload0 & 7,
            prefix: payload1 & 3,
            opcode,
            mask: payload2 & 7,
            extended: payload0 & 8 != 0 || payload1 & 4 == 0,
        },
        [0xD5, 0..=0x7F, 0xD8..=0xDF, _, ..] if mode64 => Encoding::X87 { rex2: true },
        [0xD8..=0xDF, _, ..] => Encoding::X87 { rex2: false },
        [0xD5, payload, opcode, ref behind @ ..] if mode64 => {
            legacy(payload >> 7, opcode, true, behind)
        }
        [0x8F, map, _, opcode, ..]
            if matches!((map & 0x1F, opcode), (9, 0x01 | 0x02) | (10, 0x10)) =>
        {
            Encoding::Tbm
        }
        [0x8F, map, ..] if map & 0x1F >= 8 => Encoding::Xop,
        [0x0F, 0x38, opcode, ref behind @ ..] => legacy(2, opcode, false, behind),
        [0x0F, 0x3A, opcode, ref behind @ ..] => legacy(3, opcode, false, behind),
        [0x0F, opcode, ref behind @ ..] => legacy(1, opcode, false, behind),
        [opcode, ref behind @ ..] => legacy(0, opcode, false, behind),
        [] => return None,
    })
}

impl Extensions {
    #[inline]
    pub(crate) fn of(cpu: &X86_64Vcpu) -> Self {
        Self {
            apx: cpu.apx,
            sse4a: cpu.sse4a,
            xeon_phi: cpu.xeon_phi_avx512,
            vp2intersect: cpu.vp2intersect,
            media: cpu.avx10_media,
            vminmax: cpu.avx10_vminmax,
            saturating: cpu.avx10_sat_convert,
            tbm: !cpu.has_real_mode_segments() && cpu.tbm_enabled(),
            vector_prefixes: cpu.has_vector_prefixes(),
            vectors: Availability::of(cpu),
        }
    }

    /// The extensions and the unavailable registers as 12 bits of a region key.
    ///
    /// The run loop needs it in front of every region and interpreted branch. A
    /// loop over an array would become vector code that takes several times as
    /// long.
    #[inline]
    pub(crate) fn key(&self) -> u64 {
        u64::from(self.apx)
            | u64::from(self.sse4a) << 1
            | u64::from(self.xeon_phi) << 2
            | u64::from(self.vp2intersect) << 3
            | u64::from(self.media) << 4
            | u64::from(self.vminmax) << 5
            | u64::from(self.saturating) << 6
            | u64::from(self.tbm) << 7
            | u64::from(!self.vectors.mmx) << 8
            | u64::from(!self.vectors.xmm) << 9
            | u64::from(!self.vectors.ymm) << 10
            | u64::from(!self.vectors.zmm) << 11
    }

    /// Whether the CPU raises #UD or #NM for `bytes`, which the lifter
    /// translates in `mode`.
    pub(crate) fn refuse(&self, mode: X86LiftMode, bytes: &[u8]) -> bool {
        let Some(encoding) = decode(mode, bytes) else {
            return false;
        };
        self.lacks_registers(encoding) || self.lacks_instruction(encoding)
    }

    /// Whether the CPU has no instruction with the encoding `bytes`.
    pub(crate) fn has_no_instruction(&self, mode: X86LiftMode, bytes: &[u8]) -> bool {
        decode(mode, bytes).is_some_and(|encoding| self.lacks_instruction(encoding))
    }

    fn lacks_registers(&self, encoding: Encoding) -> bool {
        let registers = match encoding {
            Encoding::Legacy {
                map,
                opcode,
                operand_size,
                repeat,
                modrm,
                ..
            } => legacy_registers(map, opcode, operand_size, repeat, modrm),
            Encoding::Vex { map, opcode, .. } => vex_registers(map, opcode),
            Encoding::Evex { map, opcode, .. } => evex_registers(map, opcode),
            Encoding::Xop => Some(Registers::Ymm),
            // The x87 stack and MMX registers are the same state.
            Encoding::X87 { .. } => Some(Registers::Mmx),
            Encoding::Tbm => None,
        };
        registers.is_some_and(|registers| !self.vectors.permits(registers))
    }

    fn lacks_instruction(&self, encoding: Encoding) -> bool {
        match encoding {
            Encoding::Vex { .. } | Encoding::Evex { .. } | Encoding::Xop
                if !self.vector_prefixes =>
            {
                true
            }
            Encoding::X87 { rex2 } => rex2 && !self.apx,
            Encoding::Legacy {
                map,
                opcode,
                operand_size,
                repeat,
                rex2,
                ..
            } => {
                (rex2 && !self.apx)
                    || (map != 0 && prefix_is_reserved(map, opcode, operand_size, repeat))
                    || (map == 1 && self.refuse_two_byte(opcode, operand_size, repeat))
                    // RAO-INT.
                    || (map == 2 && opcode == 0xFC)
            }
            Encoding::Vex {
                map,
                prefix,
                opcode,
            } => match map {
                2 => Self::refuse_vex_0f38(prefix, opcode),
                3 => Self::refuse_vex_0f3a(opcode),
                _ => false,
            },
            Encoding::Evex {
                map,
                prefix,
                opcode,
                mask,
                extended,
            } => (extended && !self.apx) || self.refuse_evex(map, prefix, opcode, mask),
            Encoding::Tbm => !self.tbm,
            Encoding::Xop => false,
        }
    }

    fn refuse_two_byte(&self, opcode: u8, operand_size: bool, repeat: Option<u8>) -> bool {
        match opcode {
            // FEMMS and 3DNow!.
            0x0E | 0x0F => true,
            // MOVNTSS and MOVNTSD, EXTRQ and INSERTQ.
            0x2B if repeat.is_some() => !self.sse4a || operand_size,
            0x78 | 0x79 if operand_size || repeat.is_some() => {
                !self.sse4a || (operand_size && repeat.is_some())
            }
            _ => false,
        }
    }

    fn refuse_vex_0f38(prefix: u8, opcode: u8) -> bool {
        match opcode {
            // AVX-VNNI-INT8 and AVX-VNNI-INT16. The CPU has AVX-VNNI.
            0x50..=0x53 => prefix != P66,
            0xD2 | 0xD3 => true,
            // AVX-NE-CONVERT.
            0x72 => prefix == F3,
            0xB0 | 0xB1 => true,
            // AVX-IFMA.
            0xB4 | 0xB5 => true,
            // SHA512.
            0xCB..=0xCD => prefix == F2,
            // SM3 and SM4.
            0xDA => true,
            _ => false,
        }
    }

    fn refuse_vex_0f3a(opcode: u8) -> bool {
        // VPERMIL2PS/PD, FMA4 and SM3RNDS2.
        matches!(opcode, 0x48 | 0x49 | 0x5C..=0x5F | 0x68..=0x6F | 0x78..=0x7F | 0xDE)
    }

    fn refuse_evex(&self, map: u8, prefix: u8, opcode: u8, mask: u8) -> bool {
        match map {
            1 => match opcode {
                // Scalar conversions between integers and floating point have
                // no opmask.
                0x2A | 0x2C | 0x2D | 0x78 | 0x79 | 0x7B => matches!(prefix, F3 | F2) && mask != 0,
                // Promoted KMOV.
                0x90..=0x93 => !self.apx,
                _ => false,
            },
            2 => match opcode {
                // Promoted instructions with general registers.
                0xE0..=0xEF | 0xF2..=0xF7 => !self.apx,
                0xC6..=0xC8 | 0xCA..=0xCD if prefix == P66 => !self.xeon_phi,
                0x52 | 0x53 | 0x9A | 0x9B | 0xAA | 0xAB if prefix == F2 => !self.xeon_phi,
                0x68 if prefix == F2 => !self.vp2intersect,
                0x50 | 0x51 if prefix != P66 => !self.media,
                0xD2 | 0xD3 => !self.media,
                _ => false,
            },
            3 => match opcode {
                // VMPSADBW with an opmask belongs to AVX10.2.
                0x42 if prefix == F3 => true,
                0x52 | 0x53 => !self.vminmax,
                0xF0 => !self.apx,
                _ => false,
            },
            // The promoted forms of RAO-INT exist on no CPU.
            4 => !self.apx || opcode == 0xFC,
            5 => match opcode {
                0x68..=0x6B => prefix == P66 && !self.saturating,
                0x6C | 0x6D => matches!(prefix, NONE | P66) && !self.saturating,
                _ => false,
            },
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EVERY_REGISTER: Availability = Availability {
        mmx: true,
        xmm: true,
        ymm: true,
        zmm: true,
    };
    const NOTHING: Extensions = Extensions {
        apx: false,
        sse4a: false,
        xeon_phi: false,
        vp2intersect: false,
        media: false,
        vminmax: false,
        saturating: false,
        tbm: false,
        vector_prefixes: true,
        vectors: EVERY_REGISTER,
    };

    #[test]
    fn prefixes_lead_to_the_opcode() {
        use Encoding::*;
        let mode64 = X86LiftMode::Mode64;
        for (bytes, expected) in [
            (
                &[0x66, 0x48, 0x0F, 0x38, 0xF6, 0xC0][..],
                Legacy {
                    map: 2,
                    opcode: 0xF6,
                    operand_size: true,
                    repeat: None,
                    rex2: false,
                    modrm: 0xC0,
                },
            ),
            (
                &[0xD5, 0x90, 0x10, 0xC1],
                Legacy {
                    map: 1,
                    opcode: 0x10,
                    operand_size: false,
                    repeat: None,
                    rex2: true,
                    modrm: 0xC1,
                },
            ),
            (
                &[0xC5, 0xF9, 0x6F, 0xC1],
                Vex {
                    map: 1,
                    prefix: P66,
                    opcode: 0x6F,
                },
            ),
            (
                &[0x62, 0xF2, 0x7F, 0x09, 0x68, 0xC1],
                Evex {
                    map: 2,
                    prefix: F2,
                    opcode: 0x68,
                    mask: 1,
                    extended: false,
                },
            ),
            // BLCFILL, BEXTR with an immediate and VPHADDBW.
            (&[0x8F, 0xE9, 0x78, 0x01, 0xC8], Tbm),
            (&[0x8F, 0xEA, 0x78, 0x10, 0xC1, 0x04, 0x08, 0, 0], Tbm),
            (&[0x8F, 0xE9, 0x78, 0xC1, 0xC1], Xop),
        ] {
            assert_eq!(decode(mode64, bytes), Some(expected), "{bytes:02x?}");
        }
    }

    #[test]
    fn legacy_opcodes_share_bytes_with_prefixes_outside_long_mode() {
        let load = [0xC4, 0x03, 0x00, 0x00];
        assert!(matches!(
            decode(X86LiftMode::Mode32, &load),
            Some(Encoding::Legacy {
                map: 0,
                opcode: 0xC4,
                ..
            })
        ));
        assert!(matches!(
            decode(X86LiftMode::Mode64, &load),
            Some(Encoding::Vex { .. })
        ));
    }

    #[test]
    fn reserved_prefixes_are_undefined() {
        let mode64 = X86LiftMode::Mode64;
        // SHA1NEXTE has no prefix, PSHUFB an optional 66.
        assert!(!NOTHING.refuse(mode64, &[0x0F, 0x38, 0xC8, 0xC1]));
        assert!(NOTHING.refuse(mode64, &[0x66, 0x0F, 0x38, 0xC8, 0xC1]));
        assert!(!NOTHING.refuse(mode64, &[0x66, 0x0F, 0x38, 0x00, 0xC1]));
        assert!(NOTHING.refuse(mode64, &[0xF3, 0x0F, 0x38, 0x00, 0xC1]));
    }

    #[test]
    fn an_extension_admits_only_its_own_encodings() {
        let mode64 = X86LiftMode::Mode64;
        let vector_add = [0x62, 0xF1, 0x7C, 0x48, 0x58, 0xC1];
        let promoted_add = [0x62, 0xF4, 0x7C, 0x08, 0x01, 0xC1];
        let extract = [0x66, 0x0F, 0x79, 0xC1];
        assert!(!NOTHING.refuse(mode64, &vector_add));
        assert!(NOTHING.refuse(mode64, &promoted_add));
        assert!(NOTHING.refuse(mode64, &extract));
        let apx = Extensions {
            apx: true,
            ..NOTHING
        };
        assert!(!apx.refuse(mode64, &promoted_add));
        // AADD [rcx], eax.
        assert!(apx.refuse(mode64, &[0x62, 0xF4, 0x7C, 0x08, 0xFC, 0x01]));
        // VADDPS zmm0, zmm0, [r17], and the same with an unused X4.
        for extended in [
            [0x62, 0xF9, 0x7C, 0x48, 0x58, 0x01],
            [0x62, 0xF1, 0x78, 0x48, 0x58, 0x01],
        ] {
            assert!(NOTHING.refuse(mode64, &extended));
            assert!(!apx.refuse(mode64, &extended));
        }
        assert!(apx.refuse(mode64, &extract));
        assert_ne!(apx.key(), NOTHING.key());
        let fill = [0x8F, 0xE9, 0x78, 0x01, 0xC8];
        assert!(apx.refuse(mode64, &fill));
        let tbm = Extensions {
            tbm: true,
            ..NOTHING
        };
        assert!(!tbm.refuse(mode64, &fill));
    }

    #[test]
    fn real_mode_has_no_vector_prefixes() {
        let mode16 = X86LiftMode::Mode16;
        let real_mode = Extensions {
            vector_prefixes: false,
            ..NOTHING
        };
        for (bytes, has_prefix) in [
            // VADDPS, ANDN, KADDW and VADDPS with an EVEX prefix.
            (&[0xC5, 0xF8, 0x58, 0xC1][..], true),
            (&[0xC4, 0xE2, 0x70, 0xF2, 0xC1], true),
            (&[0xC5, 0xF4, 0x4A, 0xC1], true),
            (&[0x62, 0xF1, 0x7C, 0x48, 0x58, 0xC1], true),
            // LES and LDS, and ADDPS.
            (&[0xC4, 0x07], false),
            (&[0xC5, 0x07], false),
            (&[0x0F, 0x58, 0xC1], false),
        ] {
            assert_eq!(real_mode.refuse(mode16, bytes), has_prefix, "{bytes:02x?}");
            assert!(!NOTHING.refuse(mode16, bytes), "{bytes:02x?}");
        }
    }

    #[test]
    fn unavailable_registers_stop_only_their_instructions() {
        let mode64 = X86LiftMode::Mode64;
        let without = |change: fn(&mut Availability)| {
            let mut extensions = NOTHING;
            change(&mut extensions.vectors);
            assert_ne!(extensions.key(), NOTHING.key());
            extensions
        };
        let mmx = without(|vectors| vectors.mmx = false);
        let xmm = without(|vectors| vectors.xmm = false);
        let ymm = without(|vectors| vectors.ymm = false);
        let zmm = without(|vectors| vectors.zmm = false);
        for (bytes, refusing) in [
            // PADDB with MMX and with XMM registers.
            (&[0x0F, 0xFC, 0xC1][..], [true, false, false, false]),
            (&[0x66, 0x0F, 0xFC, 0xC1], [false, true, false, false]),
            // CVTPI2PS, and CVTPI2PD from memory.
            (&[0x0F, 0x2A, 0xC1], [true, true, false, false]),
            (&[0x66, 0x0F, 0x2A, 0x01], [false, true, false, false]),
            // FADD.
            (&[0xD8, 0xC1], [true, false, false, false]),
            // VADDPS, KADDW and VADDPS with ZMM registers.
            (&[0xC5, 0xF8, 0x58, 0xC1], [false, false, true, false]),
            (&[0xC5, 0xF4, 0x4A, 0xC1], [false, false, false, true]),
            (
                &[0x62, 0xF1, 0x7C, 0x48, 0x58, 0xC1],
                [false, false, false, true],
            ),
            // ANDN, CRC32, MOVNTI, SFENCE and ADD need none.
            (&[0xC4, 0xE2, 0x78, 0xF2, 0xC1], [false; 4]),
            (&[0xF2, 0x0F, 0x38, 0xF1, 0xC1], [false; 4]),
            (&[0x0F, 0xC3, 0x01], [false; 4]),
            (&[0x0F, 0xAE, 0xF8], [false; 4]),
            (&[0x01, 0xC1], [false; 4]),
            // LDMXCSR, which ignores the prefixes 66, F2 and F3.
            (&[0x0F, 0xAE, 0x11], [false, true, false, false]),
            (&[0x66, 0x0F, 0xAE, 0x11], [false, true, false, false]),
            (&[0xF2, 0x0F, 0xAE, 0x11], [false, true, false, false]),
            (&[0xF3, 0x0F, 0xAE, 0x11], [false, true, false, false]),
        ] {
            assert!(!NOTHING.refuse(mode64, bytes), "{bytes:02x?}");
            let refused = [mmx, xmm, ymm, zmm].map(|state| state.refuse(mode64, bytes));
            assert_eq!(refused, refusing, "{bytes:02x?}");
        }
    }
}
