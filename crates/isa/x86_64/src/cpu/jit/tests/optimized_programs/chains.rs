//! Loops of scalar instructions that the optimizer combines.
//!
//! The optimizer rewrites a result from the operations that computed its
//! operands: address sums, shifts, rotates, extensions, byte swaps, products
//! and quotients of constants. Few registers and boundary immediates give most
//! operands such a chain. Chains also contain partial writes, legacy high
//! bytes and instructions whose native code is the source encoding. Those need
//! their operands in the registers of the encoding, whatever the optimizer
//! knows about the values.
//!
//! `MULX` does not occur. Rosetta drops a write of RDX in front of one if RDX
//! is written again behind it.

use super::{CODE, Generator, Item, Machine, Mode, Program, compare_loops};

/// RAX, RCX, RDX and R8.
const REGISTERS: [u8; 4] = [0, 1, 2, 8];
const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
/// Boundaries of the operand sizes. A 32-bit operand masks the count.
const COUNTS: [u8; 15] = [1, 1, 2, 3, 4, 7, 8, 15, 16, 24, 31, 32, 33, 48, 63];
const FACTORS: [u8; 12] = [0, 1, 2, 3, 5, 7, 8, 9, 0x10, 0x40, 0x80, 0xFF];
const DIVISORS: [u32; 8] = [1, 2, 3, 8, 10, 0x100, 0x8000, 0x4000_0000];

/// REX.W.
const WIDE: u8 = 8;

impl Generator {
    pub(in super::super) fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len())]
    }

    /// REX.W or no size bit.
    fn size(&mut self) -> u8 {
        self.pick(&[0, WIDE])
    }

    fn immediate(&mut self) -> u8 {
        self.random.operand() as u8
    }

    /// CMP of a chain register, which defines every status flag.
    pub(in super::super) fn comparison(&mut self) -> Vec<u8> {
        let register = self.pick(self.registers);
        let size = self.size();
        let mut bytes = operation(size, &[0x83], 7, register);
        bytes.push(self.immediate());
        bytes
    }

    /// One instruction, or several that belong together. An instruction that
    /// leaves flags undefined comes with a comparison.
    fn link(&mut self) -> Vec<u8> {
        let size = self.size();
        let register = self.pick(self.registers);
        let other = self.pick(self.registers);
        match self.below(23) {
            // ROL, ROR, SHL, SHR and SAR by an immediate.
            0..=4 => {
                let shift = self.pick(&[0, 1, 4, 5, 7]);
                let count = self.pick(&COUNTS);
                let mut bytes = operation(size, &[0xC1], shift, register);
                bytes.push(count);
                if count != 1 {
                    bytes.extend(self.comparison());
                }
                bytes
            }
            // LEA of a base and a displacement.
            5 | 6 => {
                let mut bytes = operation(size, &[0x8D], register, other);
                // From a register operand to a base with a displacement byte.
                *bytes.last_mut().expect("the operand byte") ^= 0x80;
                bytes.push(self.immediate());
                bytes
            }
            // LEA of a base, a scaled index and a displacement.
            7 => {
                let index = self.pick(self.registers);
                let extensions = (register >> 3) << 2 | (index >> 3) << 1 | other >> 3;
                let scale = self.below(4) as u8;
                vec![
                    0x40 | size | extensions,
                    0x8D,
                    0x44 | (register & 7) << 3,
                    scale << 6 | (index & 7) << 3 | other & 7,
                    self.immediate(),
                ]
            }
            // MOVZX and MOVSX of a byte or word.
            8 | 9 => {
                let opcode = self.pick(&[0xB6, 0xB7, 0xBE, 0xBF]);
                operation(size, &[0x0F, opcode], register, other)
            }
            // MOVSXD.
            10 => operation(WIDE, &[0x63], register, other),
            // BSWAP.
            11 => vec![0x40 | size | register >> 3, 0x0F, 0xC8 | register & 7],
            // NOT and NEG.
            12 => {
                let form = self.pick(&[2, 3]);
                operation(size, &[0xF7], form, register)
            }
            // IMUL by a constant.
            13 => {
                let mut bytes = operation(size, &[0x6B], register, other);
                bytes.push(self.pick(&FACTORS));
                bytes.extend(self.comparison());
                bytes
            }
            14 => operation(size, &[0x89], register, other),
            // MOV of a 32-bit immediate.
            15 => {
                let mut bytes = vec![0x40 | register >> 3, 0xB8 | register & 7];
                bytes.extend((self.random.operand() as u32).to_le_bytes());
                bytes
            }
            // ADD, OR, AND, SUB and XOR of an immediate byte or a register.
            16 | 17 => {
                let form = self.pick(&[0, 1, 4, 5, 6]);
                if self.below(3) == 0 {
                    return operation(size, &[form << 3 | 1], register, other);
                }
                let mut bytes = operation(size, &[0x83], form, register);
                bytes.push(self.immediate());
                bytes
            }
            18 | 19 => self.high_byte(),
            20 => self.division(size),
            _ => self.fixed_operands(),
        }
    }

    /// An instruction with AH, CH or DH. Without a prefix, numbers from 4 on
    /// name the high bytes.
    fn high_byte(&mut self) -> Vec<u8> {
        let high = 4 + self.pick(&[RAX, RCX, RDX]);
        let low = self.pick(&[RAX, RCX, RDX]);
        let mut bytes = match self.below(10) {
            0 | 1 => return vec![0x88, 0xC0 | low << 3 | high],
            2 | 3 => return vec![0x88, 0xC0 | high << 3 | low],
            4 => return vec![0x0F, 0xB6, 0xC0 | low << 3 | high],
            // MOV of an immediate, XCHG and SETcc.
            5 => return vec![0xB0 | high, self.immediate()],
            6 => return vec![0x86, 0xC0 | low << 3 | high],
            7 => return vec![0x0F, 0x90 | self.below(16) as u8, 0xC0 | high],
            // ADD, OR, ADC, SBB, AND, SUB, XOR and CMP.
            8 => vec![(self.below(8) as u8) << 3, 0xC0 | low << 3 | high],
            // A shift by CL.
            _ => vec![0xD2, 0xC0 | self.pick(&[4, 5, 7]) << 3 | high],
        };
        bytes.extend(self.comparison());
        bytes
    }

    /// An instruction with an operand that the lowerers expect in the register
    /// of its encoding, or whose operand is not a general-purpose register.
    fn fixed_operands(&mut self) -> Vec<u8> {
        let size = self.size();
        let register = self.pick(self.registers);
        let other = self.pick(self.registers);
        let vector = self.pick(&[0, 1]);
        let modrm = |field: u8, operand: u8| 0xC0 | (field & 7) << 3 | operand & 7;
        let rex = |field: u8, operand: u8| 0x40 | size | (field >> 3) << 2 | operand >> 3;
        // The second byte of a VEX prefix has R and B inverted.
        let vex = |map: u8| 0xE0 ^ (register >> 3) << 7 ^ (other >> 3) << 5 | map;
        match self.below(8) {
            // MOVD or MOVQ to and from a vector register.
            0 => vec![0x66, rex(0, other), 0x0F, 0x6E, modrm(vector, other)],
            1 => vec![0x66, rex(0, other), 0x0F, 0x7E, modrm(vector, other)],
            // PINSRW and CVTSI2SD.
            2 => {
                let lane = self.immediate();
                vec![0x66, rex(0, other), 0x0F, 0xC4, modrm(vector, other), lane]
            }
            3 => vec![0xF2, rex(0, other), 0x0F, 0x2A, modrm(vector, other)],
            // CRC32 of a byte, dword or qword.
            4 => {
                let opcode = 0xF0 | self.below(2) as u8;
                let operands = modrm(register, other);
                vec![0xF2, rex(register, other), 0x0F, 0x38, opcode, operands]
            }
            // RORX.
            5 => {
                let count = self.pick(&COUNTS);
                let last = size << 4 | 0x7B;
                vec![0xC4, vex(3), last, 0xF0, modrm(register, other), count]
            }
            // SHLX, SARX or SHRX by RCX.
            6 => {
                let prefix = 1 + self.below(3) as u8;
                let last = size << 4 | (RCX ^ 0xF) << 3 | prefix;
                vec![0xC4, vex(2), last, 0xF7, modrm(register, other)]
            }
            // SHLD by CL.
            _ => {
                let operands = modrm(register, other);
                let mut bytes = vec![rex(register, other), 0x0F, 0xA5, operands];
                bytes.extend(self.comparison());
                bytes
            }
        }
    }

    /// RAX divided by a constant in RCX. RDX extends RAX, so that no quotient
    /// overflows.
    fn division(&mut self, size: u8) -> Vec<u8> {
        let mut bytes = vec![0xB8 | RCX];
        bytes.extend(self.pick(&DIVISORS).to_le_bytes());
        let is_signed = self.below(2) == 0;
        if is_signed {
            // CDQ or CQO.
            bytes.extend([0x40 | size, 0x99]);
        } else {
            // XOR EDX, EDX.
            bytes.extend(operation(0, &[0x31], RDX, RDX));
        }
        bytes.extend(operation(size, &[0xF7], 6 + u8::from(is_signed), RCX));
        bytes.extend(self.comparison());
        bytes
    }

    /// Links with instructions that read the flags or access memory between
    /// them.
    pub(in super::super) fn chains(&mut self) -> Vec<Item> {
        let count = 4 + self.below(22);
        (0..count)
            .map(|_| match self.below(5) {
                0 => self.item(),
                _ => Item::Instruction(self.link()),
            })
            .collect()
    }
}

/// `opcode` with a register field and a register operand.
pub(in super::super) fn operation(size: u8, opcode: &[u8], field: u8, operand: u8) -> Vec<u8> {
    let mut bytes = vec![0x40 | size | (field >> 3) << 2 | operand >> 3];
    bytes.extend(opcode);
    bytes.push(0xC0 | (field & 7) << 3 | operand & 7);
    bytes
}

/// The native code of an instruction with a high byte is its source encoding.
/// It must not stand for operations that the optimizer let read or write other
/// registers.
#[test]
fn high_byte_encodings_keep_their_registers() {
    let programs: [&[&[u8]]; 6] = [
        // SUB RDX, RDX; MOV CL, DH; LEA EDX, [RAX + RCX * 8 - 1]. CL becomes a
        // constant, and nothing reads the first write of RDX.
        &[
            &[0x48, 0x29, 0xD2],
            &[0x88, 0xF1],
            &[0x8D, 0x54, 0xC8, 0xFF],
        ],
        // OR R8, -82; MOVSX RCX, R8W; MOV CH, AL. CH is merged into R8.
        &[
            &[0x49, 0x83, 0xC8, 0xAE],
            &[0x49, 0x0F, 0xBF, 0xC8],
            &[0x88, 0xC5],
        ],
        // MOV RAX, RCX; MOV AH, DL. A plain copy has the same effect.
        &[&[0x48, 0x89, 0xC8], &[0x88, 0xD4]],
        // MOV EAX, 0x12345678; MOV AH, DL. So has a constant.
        &[&[0xB8, 0x78, 0x56, 0x34, 0x12], &[0x88, 0xD4]],
        // MOV RAX, RCX; XCHG AH, AL. The write of AL follows one of all of RAX.
        &[&[0x48, 0x89, 0xC8], &[0x86, 0xC4]],
        // MOV RCX, RDX; XCHG DH, AL; MOVZX EDX, CH. The write of DH is dead,
        // and MOVZX reads the RDX from before it.
        &[&[0x48, 0x89, 0xD1], &[0x86, 0xC6], &[0x0F, 0xB6, 0xD5]],
    ];
    let mut in_regions = 0;
    let mut wrong = Vec::new();
    for instructions in programs {
        let items: Vec<Item> = instructions
            .iter()
            .map(|bytes| Item::Instruction(bytes.to_vec()))
            .collect();
        for state in 0..32 {
            let program = Program {
                items: items.clone(),
                pc: CODE,
                state,
                iterations: 1 + state % 3,
                stops: state,
            };
            let [mut native, mut direct] = [(); 2].map(|()| Machine::new(Mode::Long));
            match program.compare(&mut native, &mut direct) {
                Ok(retired) => in_regions += retired,
                Err(message) => {
                    wrong.push(format!("{instructions:02x?} state={state}: {message}"));
                    break;
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(in_regions > 1000, "native code retired {in_regions}");
}

#[test]
fn optimized_scalar_chains_match_the_interpreter() {
    compare_loops("scalar chains", &REGISTERS, Generator::chains);
}
