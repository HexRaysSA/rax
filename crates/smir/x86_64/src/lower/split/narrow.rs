//! VEX and legacy SSE instructions that have no other native form.
//!
//! Most VEX instructions here have an EVEX instruction with the same
//! operation, so the code for EVEX instructions executes them. The host
//! executes the others with its own VEX instruction. A legacy instruction
//! keeps the bits above XMM, so its result goes through a temporary.

use super::emit::{Split, Vex, memory_operand, vex};
use super::encoding::Evex;
use crate::LowerError;
use rax_smir::ir::X86InstructionBytes;

/// Operands and opcode of an instruction with registers below 16.
#[derive(Clone, Copy, Debug)]
pub(super) struct Narrow {
    pub(super) insn: Evex,
    pub(super) legacy: bool,
}

/// VEX instruction of the host for the same operation.
#[derive(Clone, Copy, Debug)]
pub(super) struct Direct {
    insn: Vex,
    legacy: bool,
    /// Whether the instruction has a second source register. This is the
    /// destination of a legacy instruction.
    two_sources: bool,
    /// Whether a register operand in `r/m` is a general one.
    is_general: bool,
    long: bool,
    immediate: Option<u8>,
    /// Bytes of the memory operand.
    memory_bytes: u32,
    pub(super) raises_exceptions: bool,
}

impl Direct {
    pub(super) fn memory_bytes(&self) -> u32 {
        self.memory_bytes
    }
}

impl Narrow {
    /// `None` for an instruction that is neither VEX nor legacy SSE.
    pub(super) fn parse(insn: &X86InstructionBytes, mode64: bool) -> Option<Self> {
        if mode64 && let Some((rex, reg, rm)) = insn.rex_form_of_new_registers() {
            let mut narrow = Self::parse(&rex, mode64)?;
            narrow.insn.reg |= reg;
            narrow.insn.rm_general |= rm;
            return Some(narrow);
        }
        let bytes = insn.as_slice();
        let mut position = 0;
        let mut operand_size = 0;
        let mut repeat = 0;
        while let Some(&byte) = bytes.get(position) {
            match byte {
                0x66 => operand_size = 1,
                0xF3 => repeat = 2,
                0xF2 => repeat = 3,
                0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x67 => {}
                _ => break,
            }
            position += 1;
        }

        // Outside 64-bit mode, C4 and C5 are LES and LDS unless these bits form
        // a register operand.
        let prefix = &bytes[position..];
        let is_vex = |byte: u8| mode64 || byte & 0xC0 == 0xC0;
        let (extension, payload, map, legacy, rest) = match *prefix {
            // The prefix holds the extension bits and vvvv inverted.
            [0xC5, p, ..] if is_vex(p) => (!p >> 5 & 4, p & 0x7F, 1, false, &prefix[2..]),
            [0xC4, p0, p1, ..] if is_vex(p0) => (!p0 >> 5, p1, p0 & 0x1F, false, &prefix[3..]),
            _ => {
                let (rex, rest) = match *prefix {
                    [rex, ..] if mode64 && rex & 0xF0 == 0x40 => (rex & 0x0F, &prefix[1..]),
                    _ => (0, prefix),
                };
                let (map, rest) = match *rest {
                    [0x0F, 0x38, ..] => (2, &rest[2..]),
                    [0x0F, 0x3A, ..] => (3, &rest[2..]),
                    [0x0F, ..] => (1, &rest[1..]),
                    _ => return None,
                };
                let pp = if repeat != 0 { repeat } else { operand_size };
                (rex & 7, (rex & 8) << 4 | 0x78 | pp, map, true, rest)
            }
        };
        let (opcode, modrm) = match *rest {
            // VZEROUPPER and VZEROALL have no operands.
            [0x77] if !legacy => (0x77, 0xC0),
            [opcode, modrm, ..] => (opcode, modrm),
            _ => return None,
        };
        let numbers = if mode64 { 0x0F } else { 0x07 };
        let bit = |position: u8| (extension >> position & 1) << 3;
        let memory = modrm >> 6 != 3;
        let mut reg = ((modrm >> 3 & 7) | bit(2)) & numbers;
        let mut rm = ((modrm & 7) | bit(0)) & numbers;
        let (mut opcode, mut pp) = (opcode, payload & 3);
        if (map, opcode) == (1, 0x11) && !memory {
            // Moves between registers have a second encoding.
            opcode = 0x10;
            std::mem::swap(&mut reg, &mut rm);
        } else if (map, pp, opcode) == (1, 3, 0xF0) {
            // LDDQU loads like MOVDQU.
            (pp, opcode) = (2, 0x6F);
        }
        let mut immediate = *bytes.last()?;
        if !mode64 && !legacy && map == 3 && matches!(opcode, 0x4A..=0x4C) {
            // The upper half is the number of a register.
            immediate &= 0x7F;
        }
        let insn = Evex {
            map,
            pp,
            w: payload & 0x80 != 0,
            opcode,
            reg,
            rm,
            rm_general: rm,
            source: (!payload >> 3) & numbers,
            extension: modrm >> 3 & 7,
            memory,
            b: false,
            length: payload >> 2 & 1,
            zeroing: false,
            mask: 0,
            immediate,
        };
        Some(Self { insn, legacy })
    }

    /// EVEX instruction with the operation of a VEX instruction.
    pub(super) fn evex(&self) -> Option<Evex> {
        // VEX ignores W where EVEX selects the element size.
        let w = match (self.insn.map, self.insn.pp, self.insn.opcode) {
            // CVTTSS2SI, CVTTSD2SI, CVTSS2SI, CVTSD2SI have no vector result.
            (1, 2 | 3, 0x2C | 0x2D) => self.insn.w,
            // PEXTRW.
            (1, 1, 0xC5) => false,
            // MOVSS, MOVSD stores.
            (1, 2 | 3, 0x11) if self.insn.memory => self.insn.pp == 3,
            _ if self.legacy => return None,
            // VMOVUPS, VMOVUPD, VMOVAPS, VMOVAPD, VMOVNTPS, VMOVNTPD, VMOVLPS,
            // VMOVLPD, VMOVHPS, VMOVHPD, VUCOMIS, VCOMIS.
            (1, 0 | 1, 0x10..=0x13 | 0x16 | 0x17 | 0x28 | 0x29 | 0x2B | 0x2E | 0x2F) => {
                self.insn.pp == 1
            }
            // VMOVDQA, VMOVDQU, VMOVNTDQ, VMOVNTDQA.
            (1, 1 | 2, 0x6F | 0x7F) | (1, 1, 0xE7) | (2, 1, 0x2A) => false,
            // VMOVSS, VMOVSD, VCVTSI2SS, VCVTSI2SD.
            (1, 2 | 3, 0x10) => self.insn.pp == 3,
            (1, 2 | 3, 0x2A) => self.insn.w,
            // VMOVD, VMOVQ.
            (1, 1, 0x6E | 0x7E) => self.insn.w,
            (1, 2, 0x7E) | (1, 1, 0xD6) => true,
            // Shifts by an immediate.
            (1, 1, 0x71 | 0x72) => false,
            (1, 1, 0x73) => true,
            // VPINSRW, VPINSRB, VPEXTRB, VPEXTRW, VEXTRACTPS.
            (1, 1, 0xC4) | (3, 1, 0x14 | 0x15 | 0x17 | 0x20) => false,
            // VPEXTRD, VPEXTRQ, VPINSRD, VPINSRQ.
            (3, 1, 0x16 | 0x22) => self.insn.w,
            // VEXTRACTF128, VEXTRACTI128.
            (3, 1, 0x19 | 0x39) => false,
            // VAESENC to VAESDECLAST, VPCLMULQDQ.
            (2, 1, 0xDC..=0xDF) | (3, 1, 0x44) => false,
            // VCVTPH2PS, VCVTPS2PH.
            (2, 1, 0x13) | (3, 1, 0x1D) => self.insn.w,
            // VPDPBUSD, VPDPWSSD, VPDPWUSD and their relatives.
            (2, _, 0x50..=0x53 | 0xD2 | 0xD3) => self.insn.w,
            // VGF2P8MULB, VGF2P8AFFINEQB, VGF2P8AFFINEINVQB.
            (2, 1, 0xCF) | (3, 1, 0xCE | 0xCF) => self.insn.w,
            // VCVTNEPS2BF16, VPMADD52LUQ, VPMADD52HUQ.
            (2, 2, 0x72) | (2, 1, 0xB4 | 0xB5) => self.insn.w,
            _ => return None,
        };
        Some(Evex { w, ..self.insn })
    }

    /// The instruction as one VEX instruction of the host.
    pub(super) fn direct(&self) -> Option<Direct> {
        let insn = &self.insn;
        let operands = if self.legacy {
            legacy_operands(insn)
        } else {
            vex_operands(insn)
        }?;
        // W selects the element size of variable shifts and fused operations, and
        // the size of a general register. It is ignored otherwise.
        let has_w = match insn.map {
            1 => operands.is_general,
            2 => matches!(insn.opcode, 0x45..=0x47 | 0x96..=0xBF),
            _ => false,
        };
        Some(Direct {
            insn: Vex {
                w: has_w && insn.w,
                ..vex(insn.map, insn.pp, insn.opcode)
            },
            legacy: self.legacy,
            two_sources: operands.two_sources,
            is_general: operands.is_general,
            long: !self.legacy && insn.length == 1 && !operands.is_scalar,
            immediate: match (insn.map, insn.opcode) {
                // The upper bits of the predicate are reserved, and legacy
                // instructions have only the first eight predicates.
                (1, 0xC2) if self.legacy => Some(insn.immediate & 7),
                (1, 0xC2) => Some(insn.immediate & 0x1F),
                // The number of the selecting register is in the upper bits.
                (3, 0x4A..=0x4C) => Some(insn.immediate & 0xF0),
                (1, 0x70 | 0xC4 | 0xC6) | (3, _) => Some(insn.immediate),
                _ => None,
            },
            memory_bytes: operands.memory_bytes,
            raises_exceptions: operands.raises_exceptions,
        })
    }
}

/// Operands of an instruction that computes a vector.
struct Operands {
    /// Whether there is a second source register.
    two_sources: bool,
    /// Whether the last source is a general register or memory.
    is_general: bool,
    /// Whether only the lowest elements take part. The others come from the
    /// first source.
    is_scalar: bool,
    memory_bytes: u32,
    raises_exceptions: bool,
}

impl Operands {
    fn one(memory_bytes: u32) -> Self {
        Self {
            two_sources: false,
            is_general: false,
            is_scalar: false,
            memory_bytes,
            raises_exceptions: false,
        }
    }

    fn general(memory_bytes: u32) -> Self {
        Self {
            is_general: true,
            ..Self::scalar(memory_bytes)
        }
    }

    fn two(memory_bytes: u32) -> Self {
        Self {
            two_sources: true,
            ..Self::one(memory_bytes)
        }
    }

    fn scalar(memory_bytes: u32) -> Self {
        Self {
            is_scalar: true,
            ..Self::two(memory_bytes)
        }
    }

    fn with_exceptions(self) -> Self {
        Self {
            raises_exceptions: true,
            ..self
        }
    }
}

/// Operands of the legacy instructions that need the code of this module.
fn legacy_operands(insn: &Evex) -> Option<Operands> {
    let element = if insn.pp == 2 { 4 } else { 8 };
    Some(match (insn.map, insn.pp, insn.opcode) {
        // MOVSS, MOVSD. The memory form clears the rest of XMM.
        (1, 2 | 3, 0x10) if insn.memory => Operands::one(element),
        (1, 2 | 3, 0x10) => Operands::scalar(element),
        // PINSRW, CVTSI2SS, CVTSI2SD.
        (1, 1, 0xC4) => Operands::general(2),
        (1, 2 | 3, 0x2A) => Operands::general(if insn.w { 8 } else { 4 }).with_exceptions(),
        // MOVSLDUP, MOVSHDUP, MOVDDUP, PSHUFHW, PSHUFLW.
        (1, 2, 0x12 | 0x16) | (1, 2 | 3, 0x70) => Operands::one(16),
        (1, 3, 0x12) => Operands::one(8),
        // SQRT, conversions between single and double precision, ADD, MUL, SUB,
        // MIN, DIV, MAX, CMPSS, CMPSD.
        (1, 2 | 3, 0x51 | 0x58..=0x5A | 0x5C..=0x5F | 0xC2) => {
            Operands::scalar(element).with_exceptions()
        }
        (1, 0 | 1, 0x51) | (1, 1, 0x5A) => Operands::one(16).with_exceptions(),
        (1, 0, 0x5A) => Operands::one(8).with_exceptions(),
        (1, 0 | 1, 0x58 | 0x59 | 0x5C..=0x5F | 0xC2) => Operands::two(16).with_exceptions(),
        // HADD, HSUB, ADDSUB.
        (1, 1 | 3, 0x7C | 0x7D | 0xD0) => Operands::two(16).with_exceptions(),
        // CVTDQ2PS, CVTPS2DQ, CVTTPS2DQ, CVTTPD2DQ, CVTPD2DQ, CVTDQ2PD.
        (1, 0..=2, 0x5B) | (1, 1 | 3, 0xE6) => Operands::one(16).with_exceptions(),
        (1, 2, 0xE6) => Operands::one(8).with_exceptions(),
        _ => return None,
    })
}

/// Operands of a VEX instruction. The other lowerers have most of them for a host
/// with AVX2, but none for a host without AVX.
fn vex_operands(insn: &Evex) -> Option<Operands> {
    let vector = insn.vector_bytes();
    let element = if insn.pp == 2 { 4 } else { 8 };
    Some(match (insn.map, insn.pp, insn.opcode) {
        // VMOVSLDUP, VMOVSHDUP, VMOVDDUP, VPSHUFD, VPSHUFHW, VPSHUFLW.
        (1, 2, 0x12 | 0x16) | (1, 1..=3, 0x70) => Operands::one(vector),
        (1, 3, 0x12) => Operands::one(if insn.length == 1 { 32 } else { 8 }),
        // VUNPCK, VAND, VANDN, VOR, VXOR, VSHUF.
        (1, 0 | 1, 0x14 | 0x15 | 0x54..=0x57 | 0xC6) => Operands::two(vector),
        // VRSQRT, VRCP.
        (1, 0, 0x52 | 0x53) => Operands::one(vector),
        (1, 2, 0x52 | 0x53) => Operands::scalar(4),
        // VSQRT, VADD, VMUL, VCVTSS2SD, VCVTSD2SS, VSUB, VMIN, VDIV, VMAX, VCMP.
        (1, 2 | 3, 0x51 | 0x58..=0x5A | 0x5C..=0x5F | 0xC2) => {
            Operands::scalar(element).with_exceptions()
        }
        (1, 0 | 1, 0x51) => Operands::one(vector).with_exceptions(),
        (1, 0 | 1, 0x58 | 0x59 | 0x5C..=0x5F | 0xC2) => Operands::two(vector).with_exceptions(),
        // VHADD, VHSUB, VADDSUB.
        (1, 1 | 3, 0x7C | 0x7D | 0xD0) => Operands::two(vector).with_exceptions(),
        // VCVTPS2PD, VCVTPD2PS, VCVTDQ2PS, VCVTPS2DQ, VCVTTPS2DQ, VCVTTPD2DQ,
        // VCVTPD2DQ, VCVTDQ2PD.
        (1, 0, 0x5A) => Operands::one(vector / 2).with_exceptions(),
        (1, 1, 0x5A) | (1, 0..=2, 0x5B) | (1, 1 | 3, 0xE6) => {
            Operands::one(vector).with_exceptions()
        }
        (1, 2, 0xE6) => Operands::one(vector / 2),
        // Shifts by the lowest quadword of the operand.
        (1, 1, 0xD1..=0xD3 | 0xE1 | 0xE2 | 0xF1..=0xF3) => Operands::two(16),
        // Integer operations on lanes with two sources.
        (1, 1, 0x60..=0x6D | 0x74..=0x76 | 0xD4 | 0xD5 | 0xD8..=0xE0) => Operands::two(vector),
        (1, 1, 0xE3..=0xE5 | 0xE8..=0xEF | 0xF4..=0xF6 | 0xF8..=0xFE) => Operands::two(vector),

        // VPSHUFB to VPMULHRSW, VPERMILPS, VPERMILPD, VPERMPS, VPMULDQ, VPCMPEQQ,
        // VPACKUSDW, VPERMD, VPCMPGTQ, VPMIN, VPMAX, VPMULLD.
        (2, 1, 0x00..=0x0D | 0x16 | 0x28 | 0x29 | 0x2B | 0x36..=0x40) => Operands::two(vector),
        // VPSRLVD, VPSRLVQ, VPSRAVD, VPSLLVD, VPSLLVQ.
        (2, 1, 0x45 | 0x47) => Operands::two(vector),
        (2, 1, 0x46) if !insn.w => Operands::two(vector),
        // VPABS, VPHMINPOSUW, VAESIMC.
        (2, 1, 0x1C..=0x1E) => Operands::one(vector),
        (2, 1, 0x41 | 0xDB) => Operands::one(16),
        // VPMOVSX and VPMOVZX for elements of double, fourfold and eightfold size.
        (2, 1, 0x20 | 0x23 | 0x25 | 0x30 | 0x33 | 0x35) => Operands::one(vector / 2),
        (2, 1, 0x21 | 0x24 | 0x31 | 0x34) => Operands::one(vector / 4),
        (2, 1, 0x22 | 0x32) => Operands::one(vector / 8),
        // VBROADCASTSS, VBROADCASTSD, VBROADCASTF128 and VPBROADCAST.
        (2, 1, 0x18 | 0x58) => Operands::one(4),
        (2, 1, 0x19 | 0x59) => Operands::one(8),
        (2, 1, 0x1A | 0x5A) => Operands::one(16),
        (2, 1, 0x78) => Operands::one(1),
        (2, 1, 0x79) => Operands::one(2),
        // Fused operations.
        (2, 1, 0x96..=0x9F | 0xA6..=0xAF | 0xB6..=0xBF) => {
            let is_scalar = insn.opcode & 0x0F >= 9 && insn.opcode & 1 == 1;
            let operands = if is_scalar {
                Operands::scalar(insn.wide_element())
            } else {
                Operands::two(vector)
            };
            operands.with_exceptions()
        }

        // VPERMQ, VPERMPD, VPERMILPS, VPERMILPD, VAESKEYGENASSIST.
        (3, 1, 0x00 | 0x01 | 0x04 | 0x05) => Operands::one(vector),
        (3, 1, 0xDF) => Operands::one(16),
        // VPBLENDD, VPERM2F128, VBLENDPS, VBLENDPD, VPBLENDW, VPALIGNR, VMPSADBW,
        // VPERM2I128, VBLENDVPS, VBLENDVPD, VPBLENDVB.
        (3, 1, 0x02 | 0x06 | 0x0C..=0x0F | 0x42 | 0x46 | 0x4A..=0x4C) => Operands::two(vector),
        // VROUND.
        (3, 1, 0x08 | 0x09) => Operands::one(vector).with_exceptions(),
        (3, 1, 0x0A) => Operands::scalar(4).with_exceptions(),
        (3, 1, 0x0B) => Operands::scalar(8).with_exceptions(),
        // VDPPS, VDPPD.
        (3, 1, 0x40 | 0x41) => Operands::two(vector).with_exceptions(),
        // VINSERTPS, VINSERTF128, VINSERTI128.
        (3, 1, 0x21) => Operands::scalar(4),
        (3, 1, 0x18 | 0x38) => Operands::two(16),
        _ => return None,
    })
}

impl Split<'_> {
    /// Execute an instruction of the host. A memory operand is in the transfer
    /// slot.
    pub(super) fn direct(&mut self, direct: Direct) -> Result<(), LowerError> {
        let destination = self.insn.reg;
        let operand = if self.insn.memory {
            memory_operand(0)
        } else if direct.is_general {
            self.general_operand()
        } else {
            self.half(self.insn.rm, 0)
        };
        let source = match (direct.two_sources, direct.legacy) {
            (false, _) => 0,
            (true, true) => destination,
            (true, false) => self.insn.source,
        };
        let Direct {
            insn,
            long,
            immediate,
            ..
        } = direct;
        if (insn.map, insn.opcode & 0xFC) == (3, 0x48) {
            // The immediate names a register that selects the elements.
            self.reserve(self.insn.immediate >> 4);
        }
        if direct.legacy {
            let result = self.temporary()?;
            self.op(insn, false, result, source, operand, immediate);
            self.legacy_move(destination, result);
            return Ok(());
        }
        self.op(insn, long, destination, source, operand, immediate);
        self.clear_above(destination)
    }

    /// Copy XMM `source` and keep the bits of `destination` above it.
    pub(super) fn legacy_move(&mut self, destination: u8, source: u8) {
        if self.sse.is_some() {
            return self.copy_lower(destination, source);
        }
        // MOVAPS
        let rex = 0x40 | (destination >> 3) << 2 | source >> 3;
        let modrm = 0xC0 | (destination & 7) << 3 | (source & 7);
        let code = &mut self.lowerer.code;
        code.emit_bytes(&[rex, 0x0F, 0x28, modrm]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(bytes: &[u8], mode64: bool) -> Option<Narrow> {
        Narrow::parse(&X86InstructionBytes::new(bytes).unwrap(), mode64)
    }

    #[test]
    fn legacy_prefixes_and_registers() {
        // cmpnltsd xmm9, xmm10 with a redundant operand-size prefix
        let narrow = parse(&[0x66, 0xF2, 0x45, 0x0F, 0xC2, 0xCA, 0x05], true).unwrap();
        assert!(narrow.legacy);
        let insn = narrow.insn;
        assert_eq!((insn.map, insn.pp, insn.opcode), (1, 3, 0xC2));
        assert_eq!((insn.reg, insn.rm, insn.memory), (9, 10, false));
        assert_eq!(narrow.direct().unwrap().memory_bytes(), 8);
        // sha256rnds2 xmm1, [rax]
        let insn = parse(&[0x0F, 0x38, 0xCB, 0x08], true).unwrap().insn;
        assert_eq!((insn.map, insn.pp, insn.opcode), (2, 0, 0xCB));
        assert!(insn.memory);
    }

    #[test]
    fn general_registers_of_apx() {
        // cvtsi2sd xmm9, r18
        let narrow = parse(&[0xF2, 0xD5, 0x9C, 0x2A, 0xCA], true).unwrap();
        let insn = narrow.insn;
        assert!(narrow.legacy);
        assert_eq!((insn.map, insn.pp, insn.opcode), (1, 3, 0x2A));
        assert_eq!((insn.reg, insn.rm_general, insn.w), (9, 18, true));
        let direct = narrow.direct().unwrap();
        assert!(direct.is_general && direct.two_sources && direct.insn.w);
        // pextrw r17d, xmm2, 5
        let narrow = parse(&[0x66, 0xD5, 0xC0, 0xC5, 0xCA, 5], true).unwrap();
        let insn = narrow.evex().unwrap();
        assert_eq!((insn.reg, insn.rm, insn.immediate), (17, 2, 5));
        // Outside 64-bit mode, D5 is AAD.
        assert!(parse(&[0xF2, 0xD5, 0x9C, 0x2A, 0xCA], false).is_none());
    }

    #[test]
    fn vector_zero_instructions_have_no_operands() {
        for (bytes, length) in [([0xC5, 0xF8, 0x77], 0), ([0xC5, 0xFC, 0x77], 1)] {
            for mode64 in [false, true] {
                let narrow = parse(&bytes, mode64).unwrap();
                let insn = narrow.insn;
                assert!(!narrow.legacy && !insn.memory);
                assert_eq!((insn.map, insn.pp, insn.opcode), (1, 0, 0x77));
                assert_eq!(insn.length, length);
            }
        }
    }

    #[test]
    fn vex_fields() {
        // vcmpltps ymm9, ymm12, ymm10
        let narrow = parse(&[0xC4, 0x41, 0x1C, 0xC2, 0xCA, 0x01], true).unwrap();
        let insn = narrow.insn;
        assert!(!narrow.legacy);
        assert_eq!(
            (insn.reg, insn.source, insn.rm, insn.length),
            (9, 12, 10, 1)
        );
        assert_eq!(narrow.direct().unwrap().memory_bytes(), 32);
        // The two-byte prefix of the same instruction with ymm2 as operand
        let insn = parse(&[0xC5, 0x1C, 0xC2, 0xCA, 0x01], true).unwrap().insn;
        assert_eq!((insn.reg, insn.source, insn.rm, insn.length), (9, 12, 2, 1));
        // lds ecx, [edx] outside 64-bit mode
        assert!(parse(&[0xC5, 0x0A, 0xC2, 0xCA, 0x01], false).is_none());
    }

    #[test]
    fn operands_of_vex_instructions() {
        for (bytes, two_sources, long, memory_bytes) in [
            // vmovddup xmm1, [rax]; vmovddup ymm1, [rax]
            ([0xC4, 0xE1, 0x7B, 0x12, 0x08, 0], false, false, 8),
            ([0xC4, 0xE1, 0x7F, 0x12, 0x08, 0], false, true, 32),
            // vaddss xmm1, xmm2, [rax] with L = 1
            ([0xC4, 0xE1, 0x6E, 0x58, 0x08, 0], true, false, 4),
            // vpsllw ymm1, ymm2, [rax]
            ([0xC4, 0xE1, 0x6D, 0xF1, 0x08, 0], true, true, 16),
            // vpmovsxbq ymm1, [rax]
            ([0xC4, 0xE2, 0x7D, 0x22, 0x08, 0], false, true, 4),
            // vfnmsub231sd xmm1, xmm2, [rax]
            ([0xC4, 0xE2, 0xE9, 0xBF, 0x08, 0], true, false, 8),
            // vroundss xmm1, xmm2, [rax], 0
            ([0xC4, 0xE3, 0x69, 0x0A, 0x08, 0], true, false, 4),
        ] {
            let direct = parse(&bytes, true).unwrap().direct().unwrap();
            let found = (direct.two_sources, direct.long, direct.memory_bytes);
            assert_eq!(found, (two_sources, long, memory_bytes), "{bytes:02x?}");
        }
        // Only 64-bit code has a selecting register from 8.
        // vpblendvb xmm1, xmm2, xmm3, xmm12
        let blend = [0xC4, 0xE3, 0x69, 0x4C, 0xCB, 0xC5];
        for (mode64, selector) in [(true, 0xC0), (false, 0x40)] {
            let direct = parse(&blend, mode64).unwrap().direct().unwrap();
            assert_eq!(direct.immediate, Some(selector));
        }
    }

    #[test]
    fn evex_forms_are_those_of_the_assembler() {
        let fields = |insn: Evex| {
            (
                [insn.map, insn.pp, insn.opcode],
                [insn.reg, insn.source, insn.rm],
                (insn.w, insn.length),
            )
        };
        for (vex, evex) in [
            // vaesenc ymm9, ymm12, ymm10
            (
                [0xC4, 0x42, 0x1D, 0xDC, 0xCA].as_slice(),
                [0x62, 0x52, 0x1D, 0x28, 0xDC, 0xCA],
            ),
            // vmovapd ymm1, ymm2
            (
                &[0xC5, 0xFD, 0x28, 0xCA],
                [0x62, 0xF1, 0xFD, 0x28, 0x28, 0xCA],
            ),
        ] {
            let insn = parse(vex, true).unwrap().evex().unwrap();
            let evex = X86InstructionBytes::new(&evex).unwrap();
            let expected = Evex::parse(&evex, true).unwrap();
            assert_eq!(fields(insn), fields(expected), "{vex:02x?}");
        }
        // vmulps has a native form of its own.
        assert!(
            parse(&[0xC5, 0xFC, 0x59, 0xCA], true)
                .unwrap()
                .evex()
                .is_none()
        );
    }
}
