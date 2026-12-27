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
        let &[opcode, modrm, ..] = rest else {
            return None;
        };
        let numbers = if mode64 { 0x0F } else { 0x07 };
        let bit = |position: u8| (extension >> position & 1) << 3;
        let memory = modrm >> 6 != 3;
        let mut reg = ((modrm >> 3 & 7) | bit(2)) & numbers;
        let mut rm = ((modrm & 7) | bit(0)) & numbers;
        let mut opcode = opcode;
        if (map, opcode) == (1, 0x11) && !memory {
            // Moves between registers have a second encoding.
            opcode = 0x10;
            std::mem::swap(&mut reg, &mut rm);
        }
        let insn = Evex {
            lead: position,
            map,
            pp: payload & 3,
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
            immediate: *bytes.last()?,
        };
        Some(Self { insn, legacy })
    }

    /// EVEX instruction with the operation of a VEX instruction, and its bytes
    /// without the address of a memory operand.
    pub(super) fn evex(&self) -> Option<(Evex, [u8; 7])> {
        // VEX ignores W where EVEX selects the element size.
        let w = match (self.insn.map, self.insn.pp, self.insn.opcode) {
            // CVTTSS2SI, CVTTSD2SI, CVTSS2SI, CVTSD2SI have no vector result.
            (1, 2 | 3, 0x2C | 0x2D) => self.insn.w,
            // MOVSS, MOVSD stores.
            (1, 2 | 3, 0x11) if self.insn.memory => self.insn.pp == 3,
            _ if self.legacy => return None,
            // VMOVUPS, VMOVUPD between registers.
            (1, 0, 0x10 | 0x11) if !self.insn.memory => false,
            (1, 1, 0x10 | 0x11) if !self.insn.memory => true,
            // VCVTDQ2PS, VCVTPS2DQ, VCVTTPS2DQ.
            (1, 0..=2, 0x5B) => false,
            // VCVTTPD2DQ, VCVTPD2DQ, VCVTDQ2PD.
            (1, 1 | 3, 0xE6) => true,
            (1, 2, 0xE6) => false,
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
        let insn = Evex { w, ..self.insn };
        let inverted = |register: u8| u8::from(register < 8);
        let (rm, form) = if insn.memory { (0, 0) } else { (insn.rm, 0xC0) };
        let bytes = [
            0x62,
            inverted(insn.reg) << 7 | 0x50 | inverted(rm) << 5 | insn.map,
            u8::from(insn.w) << 7 | (!insn.source & 15) << 3 | 0x04 | insn.pp,
            insn.length << 5 | 0x08,
            insn.opcode,
            form | (insn.reg & 7) << 3 | (rm & 7),
            insn.immediate,
        ];
        Some((insn, bytes))
    }

    /// The instruction as one VEX instruction of the host.
    pub(super) fn direct(&self) -> Option<Direct> {
        let insn = &self.insn;
        let vector = if self.legacy { 16 } else { insn.vector_bytes() };
        let scalar = match insn.pp {
            2 => Some(4),
            3 => Some(8),
            _ => None,
        };
        let operand = scalar.unwrap_or(vector);
        let selects = matches!(insn.opcode, 0x10 | 0x12 | 0x16 | 0x70);
        let (two_sources, memory_bytes) = match (insn.map, insn.pp, insn.opcode) {
            // CMPPS, CMPPD, CMPSS, CMPSD with the 32 predicates of VEX.
            (1, _, 0xC2) => (true, operand),
            // VPSRLVD, VPSRLVQ, VPSRAVD, VPSLLVD, VPSLLVQ.
            (2, 1, 0x45..=0x47) if !self.legacy && !(insn.w && insn.opcode == 0x46) => {
                (true, vector)
            }
            _ if !self.legacy => return None,
            // MOVSS, MOVSD. The memory form clears the rest of XMM.
            (1, 2 | 3, 0x10) => (!insn.memory, operand),
            // MOVSLDUP, MOVSHDUP, MOVDDUP, PSHUFHW, PSHUFLW.
            (1, 2, 0x12 | 0x16) | (1, 2 | 3, 0x70) => (false, 16),
            (1, 3, 0x12) => (false, 8),
            // SQRT, and conversions between single and double precision.
            (1, _, 0x51) => (scalar.is_some(), operand),
            (1, 0, 0x5A) => (false, 8),
            (1, 1, 0x5A) => (false, 16),
            (1, _, 0x5A) => (true, operand),
            // ADD, MUL, SUB, MIN, DIV, MAX.
            (1, _, 0x58 | 0x59 | 0x5C..=0x5F) => (true, operand),
            // HADD, HSUB, ADDSUB.
            (1, 1 | 3, 0x7C | 0x7D | 0xD0) => (true, 16),
            // CVTDQ2PS, CVTPS2DQ, CVTTPS2DQ, CVTTPD2DQ, CVTPD2DQ, CVTDQ2PD.
            (1, 0..=2, 0x5B) | (1, 1 | 3, 0xE6) => (false, 16),
            (1, 2, 0xE6) => (false, 8),
            _ => return None,
        };
        // W selects the element size of the shifts and is ignored otherwise.
        let shifts = insn.map == 2;
        Some(Direct {
            insn: Vex {
                w: shifts && insn.w,
                ..vex(insn.map, insn.pp, insn.opcode)
            },
            legacy: self.legacy,
            two_sources,
            long: vector == 32 && scalar.is_none(),
            immediate: match insn.opcode {
                // The upper bits of the predicate are reserved, and legacy
                // instructions have only the first eight predicates.
                0xC2 if self.legacy => Some(insn.immediate & 7),
                0xC2 => Some(insn.immediate & 0x1F),
                0x70 => Some(insn.immediate),
                _ => None,
            },
            memory_bytes,
            raises_exceptions: !selects && !shifts,
        })
    }
}

impl Split<'_> {
    /// Execute an instruction of the host. A memory operand is in the transfer
    /// slot.
    pub(super) fn direct(&mut self, direct: Direct) -> Result<(), LowerError> {
        let destination = self.insn.reg;
        let operand = if self.insn.memory {
            memory_operand(0)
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
    fn legacy_move(&mut self, destination: u8, source: u8) {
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
    fn evex_forms_have_the_bytes_of_the_assembler() {
        // vaesenc ymm9, ymm12, ymm10
        let vex = parse(&[0xC4, 0x42, 0x1D, 0xDC, 0xCA], true).unwrap();
        let (_, bytes) = vex.evex().unwrap();
        assert_eq!(bytes[..6], [0x62, 0x52, 0x1D, 0x28, 0xDC, 0xCA]);
        // vcvttpd2dq xmm1, ymm2
        let vex = parse(&[0xC5, 0xFD, 0xE6, 0xCA], true).unwrap();
        let (insn, bytes) = vex.evex().unwrap();
        assert!(insn.w);
        assert_eq!(bytes[..6], [0x62, 0xF1, 0xFD, 0x28, 0xE6, 0xCA]);
        // vmulps has a native form of its own.
        assert!(
            parse(&[0xC5, 0xFC, 0x59, 0xCA], true)
                .unwrap()
                .evex()
                .is_none()
        );
    }
}
