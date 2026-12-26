//! Random programs of a user, in 64-bit code or in 32-bit code of compatibility
//! mode.

use std::collections::BTreeSet;

use super::{ALIAS, CODE, COUNTERS, DATA, DATA_PAGES, EXIT, STACK};
use crate::cpu::jit::tests::census::differential::Random;

/// Settings of the CPU for one program.
#[derive(Clone, Copy, Debug)]
pub(super) struct Environment {
    pub(super) smap: bool,
    pub(super) write_protect: bool,
    pub(super) protection_keys: bool,
    pub(super) global_kernel: bool,
    pub(super) apx: bool,
    pub(super) state: u64,
    /// The program is 64-bit code.
    pub(super) is_64_bit: bool,
}

impl Environment {
    fn new(random: &mut Random, is_64_bit: bool) -> Self {
        Self {
            smap: below(random, 2) == 0,
            write_protect: below(random, 4) != 0,
            protection_keys: below(random, 2) == 0,
            global_kernel: below(random, 2) == 0,
            apx: below(random, 6) == 0,
            state: random.next(),
            is_64_bit,
        }
    }
}

pub(super) fn below(random: &mut Random, count: usize) -> usize {
    ((random.next() >> 8) % count as u64) as usize
}

pub(super) fn pick<T: Copy>(random: &mut Random, choices: &[T]) -> T {
    choices[below(random, choices.len())]
}

/// Memory operand. All of its registers have the width of an address.
#[derive(Clone, Copy, Debug)]
struct Operand {
    /// Segment override, or 0.
    segment: u8,
    base: u8,
    index: Option<u8>,
    displacement: i32,
}

// Registers with a purpose in the program.
const RAX: u8 = 0;
const RDX: u8 = 2;
const RBX: u8 = 3;
const RSP: u8 = 4;
/// Random offset into the data in 32-bit code.
const EBP: u8 = 5;
const R8: u8 = 8;
/// Counter of the inner loops.
const R12: u8 = 12;
/// Random offset into the data, which changes in each pass.
const R13: u8 = 13;
/// Random number of the pass.
const R14: u8 = 14;

// 32-bit code has the counters and the random number in memory.
const PASSES: u32 = COUNTERS as u32;
const NUMBER: u32 = COUNTERS as u32 + 4;
const INNER: u32 = COUNTERS as u32 + 8;

/// Encoder of one program.
struct Code {
    is_64_bit: bool,
    bytes: Vec<u8>,
    /// Offsets of instructions in front of which flags are undefined.
    undefined: Vec<u64>,
    /// Offsets of the immediates that the program changes.
    patched: Vec<u64>,
    /// Offsets of the addresses of these immediates, their numbers and whether
    /// they are the addresses of the writable mapping.
    patches: Vec<(usize, usize, bool)>,
    /// Offsets of the displacements of calls, and the numbers of the functions.
    calls: Vec<(usize, usize)>,
}

impl Code {
    fn new(is_64_bit: bool) -> Self {
        Self {
            is_64_bit,
            bytes: Vec::new(),
            undefined: Vec::new(),
            patched: Vec::new(),
            patches: Vec::new(),
            calls: Vec::new(),
        }
    }

    fn put(&mut self, bytes: &[u8]) {
        self.bytes.extend(bytes);
    }

    fn put_u32(&mut self, value: u32) {
        self.put(&value.to_le_bytes());
    }

    /// CMP ECX, EDX behind an instruction with undefined flags.
    fn define_flags(&mut self) {
        self.undefined.push(self.bytes.len() as u64);
        self.put(&[0x39, 0xD1]);
    }

    /// Destination of a random instruction.
    fn free_register(&self, random: &mut Random) -> u8 {
        if self.is_64_bit {
            pick(random, &[0, 1, 2, 5, 6, 7, 8, 9, 10, 11, 1])
        } else {
            pick(random, &[0, 1, 2, 6, 7])
        }
    }

    fn vector_register(&self, random: &mut Random) -> u8 {
        below(random, if self.is_64_bit { 16 } else { 8 }) as u8
    }

    /// Register with a random offset into the data.
    fn offset_register(&self) -> u8 {
        if self.is_64_bit { R13 } else { EBP }
    }

    fn any_operand(&self, random: &mut Random) -> Operand {
        let operand = |base, index, displacement| Operand {
            segment: 0,
            base,
            index,
            displacement,
        };
        let offset = self.offset_register();
        match below(random, 40) {
            0..=15 => operand(RBX, Some(offset), below(random, 0x100) as i32),
            16..=27 => {
                // Around the end of a page.
                let page = 1 + below(random, DATA_PAGES as usize - 1) as i32;
                operand(RBX, None, page * 0x1000 - below(random, 0x40) as i32)
            }
            28..=36 => operand(RSP, None, below(random, 0x80) as i32 - 0x40),
            37 | 38 => Operand {
                segment: pick(random, &[0x64, 0x65]),
                ..operand(offset, None, -(below(random, 0x80) as i32))
            },
            // Whatever the register holds.
            _ => operand(if self.is_64_bit { R8 } else { RDX }, None, 0),
        }
    }

    /// ModR/M, SIB and displacement.
    fn operand(&mut self, reg: u8, operand: Operand) {
        let Operand {
            base,
            index,
            displacement,
            ..
        } = operand;
        let is_short = i8::try_from(displacement).is_ok();
        let mode = if is_short { 0x40 } else { 0x80 };
        let reg = (reg & 7) << 3;
        match index {
            Some(index) => self.put(&[mode | reg | 4, (index & 7) << 3 | base & 7]),
            None if base & 7 == 4 => self.put(&[mode | reg | 4, 0x24]),
            None => self.put(&[mode | reg | base & 7]),
        }
        if is_short {
            self.put(&[displacement as u8]);
        } else {
            self.put(&displacement.to_le_bytes());
        }
    }

    /// Instruction with a memory operand. `prefixes` are in front of REX.
    /// `is_byte` tells that `reg` is a byte register, which needs REX for some.
    /// `wide` selects 64 bits in 64-bit code.
    fn memory(
        &mut self,
        prefixes: &[u8],
        wide: bool,
        opcode: &[u8],
        (reg, is_byte): (u8, bool),
        operand: Operand,
    ) {
        if operand.segment != 0 {
            self.put(&[operand.segment]);
        }
        self.put(prefixes);
        if self.is_64_bit {
            let rex = u8::from(wide) << 3
                | (reg >> 3) << 2
                | (operand.index.unwrap_or(0) >> 3) << 1
                | operand.base >> 3;
            if rex != 0 || is_byte && (4..8).contains(&reg) {
                self.put(&[0x40 | rex]);
            }
        }
        self.put(opcode);
        self.operand(reg, operand);
    }

    /// Three-byte VEX instruction with a memory operand.
    fn vex(
        &mut self,
        (map, prefix, wide, long): (u8, u8, bool, bool),
        opcode: u8,
        (reg, second): (u8, u8),
        operand: Operand,
    ) {
        if operand.segment != 0 {
            self.put(&[operand.segment]);
        }
        let extension = |register: u8, bit: u8| if register & 8 == 0 { bit } else { 0 };
        self.put(&[
            0xC4,
            map | extension(reg, 0x80)
                | extension(operand.index.unwrap_or(0), 0x40)
                | extension(operand.base, 0x20),
            u8::from(wide) << 7 | (!second & 15) << 3 | u8::from(long) << 2 | prefix,
            opcode,
        ]);
        self.operand(reg, operand);
    }

    /// Operation on two registers of the width of an address.
    fn registers(&mut self, opcode: &[u8], reg: u8, rm: u8) {
        if self.is_64_bit {
            self.put(&[0x48 | (reg >> 3) << 2 | rm >> 3]);
        }
        self.put(opcode);
        self.put(&[0xC0 | (reg & 7) << 3 | rm & 7]);
    }

    /// Register operand of an instruction without other fields.
    fn single(&mut self, opcode: u8, register: u8) {
        if register >= 8 {
            self.put(&[0x41]);
        }
        self.put(&[opcode | register & 7]);
    }

    /// `number of the pass + addend` in EDI, and the system call `function`.
    fn system_call(&mut self, function: u8, addend: u32) {
        self.put(&[0xB8, function, 0, 0, 0]);
        if self.is_64_bit {
            // LEA EDI, [R14 + addend]; SYSCALL
            self.put(&[0x41, 0x8D, 0xBE]);
            self.put_u32(addend);
            self.put(&[0x0F, 0x05]);
        } else {
            // MOV EDI, [NUMBER]; ADD EDI, addend; INT 80h
            self.put(&[0x8B, 0x3D]);
            self.put_u32(NUMBER);
            self.put(&[0x81, 0xC7]);
            self.put_u32(addend);
            self.put(&[0xCD, 0x80]);
        }
    }

    /// CALL to the next instruction, and an addition that makes the pushed
    /// address the one behind the `len` bytes that follow. 32-bit code only.
    fn push_address_behind(&mut self, len: u8) {
        // CALL +0; ADD DWORD PTR [ESP], 4 + len
        self.put(&[0xE8, 0, 0, 0, 0, 0x83, 0x04, 0x24, 4 + len]);
    }
}

/// Instructions of a program that stay together when it shrinks. The seed gives
/// the instructions.
#[derive(Clone, Copy, Debug)]
pub(super) struct Item {
    seed: u64,
    kind: u8,
}

const KINDS: usize = 34;
/// Kinds that a part of an inner loop, a branch or a function can have.
const SIMPLE_KINDS: usize = 26;

fn aligned_operand(random: &mut Random) -> Operand {
    Operand {
        segment: 0,
        base: RBX,
        index: None,
        displacement: below(random, 0x7F0) as i32 * 16,
    }
}

/// `prefixes`, in half of all cases behind LOCK.
fn locked(random: &mut Random, prefixes: &[u8]) -> Vec<u8> {
    let mut all = if below(random, 2) == 0 {
        vec![0xF0]
    } else {
        Vec::new()
    };
    all.extend(prefixes);
    all
}

impl Item {
    fn new(random: &mut Random, kinds: usize) -> Self {
        Self {
            seed: random.next(),
            kind: below(random, kinds) as u8,
        }
    }

    fn emit(self, code: &mut Code, functions: usize) {
        let random = &mut Random(self.seed | 1);
        let mut reg = code.free_register(random);
        let other = code.free_register(random);
        let operand = code.any_operand(random);
        // Operand size: prefixes, REX.W and the low bit of the opcode.
        let sizes: [(&[u8], bool, u8, usize); 4] = [
            (&[], false, 0, 1),
            (&[0x66], false, 1, 2),
            (&[], false, 1, 4),
            (&[], true, 1, 8),
        ];
        let sizes = if code.is_64_bit {
            &sizes[..]
        } else {
            &sizes[..3]
        };
        let (prefixes, wide, sized, size) = pick(random, sizes);
        if size == 1 && !code.is_64_bit {
            // AL, CL, DL, AH, CH and DH. BH belongs to a base.
            reg = pick(random, &[0, 1, 2, 4, 5, 6]);
        }
        let immediate = &random.next().to_le_bytes()[..size.min(4)];
        let byte_reg = (reg, size == 1);
        match self.kind {
            // Arithmetic with the result in memory.
            0..=2 => {
                let operation = below(random, 8) as u8;
                let prefixes = if operation == 7 {
                    prefixes.to_vec()
                } else {
                    locked(random, prefixes)
                };
                if below(random, 3) == 0 {
                    code.memory(
                        &prefixes,
                        wide,
                        &[0x80 | sized],
                        (operation, false),
                        operand,
                    );
                    code.put(immediate);
                } else {
                    let opcode = operation << 3 | sized;
                    code.memory(&prefixes, wide, &[opcode], byte_reg, operand);
                }
                if matches!(operation, 1 | 4 | 6) {
                    code.define_flags();
                }
            }
            // Arithmetic with a memory source.
            3 | 4 => {
                let operation = below(random, 8) as u8;
                let opcode = operation << 3 | 2 | sized;
                code.memory(prefixes, wide, &[opcode], byte_reg, operand);
                if matches!(operation, 1 | 4 | 6) {
                    code.define_flags();
                }
            }
            // MOV.
            5 => code.memory(prefixes, wide, &[0x88 | sized], byte_reg, operand),
            6 => code.memory(prefixes, wide, &[0x8A | sized], byte_reg, operand),
            7 => {
                code.memory(prefixes, wide, &[0xC6 | sized], (0, false), operand);
                code.put(immediate);
            }
            // MOVZX, MOVSX and MOVSXD, which is ARPL in 32-bit code.
            8 => match below(random, 5) {
                0 => code.memory(&[], true, &[0x63], (other, false), operand),
                choice => {
                    let opcode = [0xB6, 0xB7, 0xBE, 0xBF][choice - 1];
                    let wide = below(random, 2) == 0;
                    code.memory(&[], wide, &[0x0F, opcode], (other, false), operand);
                }
            },
            // XADD, XCHG and CMPXCHG.
            9 => {
                let prefixes = locked(random, prefixes);
                code.memory(&prefixes, wide, &[0x0F, 0xC0 | sized], byte_reg, operand);
            }
            10 => code.memory(prefixes, wide, &[0x86 | sized], byte_reg, operand),
            11 => {
                let prefixes = locked(random, prefixes);
                code.memory(&prefixes, wide, &[0x0F, 0xB0 | sized], byte_reg, operand);
            }
            // INC, DEC, NOT and NEG.
            12 => {
                let (opcode, operation) =
                    pick(random, &[(0xFE, 0), (0xFE, 1), (0xF6, 2), (0xF6, 3)]);
                let prefixes = locked(random, prefixes);
                code.memory(
                    &prefixes,
                    wide,
                    &[opcode | sized],
                    (operation, false),
                    operand,
                );
            }
            // BT, BTS, BTR and BTC.
            13 => {
                let choice = below(random, 4);
                let prefixes = if size == 1 { &[] } else { prefixes };
                let prefixes = if choice == 0 {
                    prefixes.to_vec()
                } else {
                    locked(random, prefixes)
                };
                if below(random, 3) == 0 {
                    let operation = 4 + choice as u8;
                    code.memory(&prefixes, wide, &[0x0F, 0xBA], (operation, false), operand);
                    code.put(&[immediate[0]]);
                } else {
                    // Mostly an offset within 4 KiB.
                    let offset = if below(random, 16) != 0 {
                        code.offset_register()
                    } else if code.is_64_bit {
                        R14
                    } else {
                        RAX
                    };
                    let opcode = [0xA3, 0xAB, 0xB3, 0xBB][choice];
                    code.memory(&prefixes, wide, &[0x0F, opcode], (offset, false), operand);
                }
                code.define_flags();
            }
            // Runs of PUSH and POP, some of which the program leaves open.
            14 => {
                let pushes = 1 + below(random, 5);
                for _ in 0..pushes {
                    match below(random, 6) {
                        0 => {
                            code.put(&[0x68]);
                            code.put_u32(random.next() as u32);
                        }
                        1 => code.memory(&[], false, &[0xFF], (6, false), operand),
                        _ => {
                            let register = code.free_register(random);
                            code.single(0x50, register);
                        }
                    }
                }
                for _ in 0..below(random, pushes + 1) {
                    if below(random, 6) == 0 {
                        code.memory(&[], false, &[0x8F], (0, false), operand);
                    } else {
                        let register = code.free_register(random);
                        code.single(0x58, register);
                    }
                }
            }
            // String instructions.
            15 | 16 => {
                for register in [6, 7] {
                    let address = code.any_operand(random);
                    code.memory(&[], true, &[0x8D], (register, false), address);
                }
                let count = pick(random, &[0u32, 1, 3, 17, 70, 600]);
                code.put(&[0xB9]);
                code.put_u32(count);
                if below(random, 8) == 0 {
                    code.put(&[0xFD]); // STD
                }
                let repeat = pick(random, &[0u8, 0xF3, 0xF3, 0xF2]);
                if repeat != 0 {
                    code.put(&[repeat]);
                }
                code.put(prefixes);
                if wide {
                    code.put(&[0x48]);
                }
                // MOVS, CMPS, STOS, LODS and SCAS.
                let opcode = pick(random, &[0xA4u8, 0xA4, 0xA4, 0xA6, 0xAA, 0xAA, 0xAC, 0xAE]);
                code.put(&[opcode | sized, 0xFC]);
            }
            // SSE.
            17 | 18 => {
                let moves: [(&[u8], &[u8], bool); 16] = [
                    (&[], &[0x0F, 0x10], false),
                    (&[], &[0x0F, 0x11], false),
                    (&[0xF3], &[0x0F, 0x6F], false),
                    (&[0xF3], &[0x0F, 0x7F], false),
                    (&[0x66], &[0x0F, 0x6F], true),
                    (&[0x66], &[0x0F, 0x7F], true),
                    (&[0x66], &[0x0F, 0xFE], true), // PADDD
                    (&[0x66], &[0x0F, 0xEF], true), // PXOR
                    (&[0xF2], &[0x0F, 0x10], false),
                    (&[0xF2], &[0x0F, 0x11], false),
                    (&[0xF3], &[0x0F, 0x10], false),
                    (&[0x66], &[0x0F, 0xD6], false),      // MOVQ
                    (&[0x66], &[0x0F, 0x16], false),      // MOVHPD
                    (&[0x66], &[0x0F, 0x17], false),      // MOVHPD to memory
                    (&[0x66], &[0x0F, 0x38, 0x00], true), // PSHUFB
                    (&[], &[0x0F, 0x2B], true),           // MOVNTPS
                ];
                let (prefix, opcode, is_aligned) = pick(random, &moves);
                // One of 16 raises #GP.
                let operand = if is_aligned && below(random, 16) != 0 {
                    aligned_operand(random)
                } else {
                    operand
                };
                let register = code.vector_register(random);
                code.memory(prefix, false, opcode, (register, false), operand);
            }
            // AVX with 128 or 256 bits.
            19 | 20 => {
                let forms: [((u8, u8), u8, bool); 7] = [
                    ((1, 2), 0x6F, false), // VMOVDQU
                    ((1, 2), 0x7F, false),
                    ((1, 1), 0xFE, true),  // VPADDD
                    ((1, 1), 0xEF, true),  // VPXOR
                    ((2, 1), 0x40, true),  // VPMULLD
                    ((2, 1), 0x58, false), // VPBROADCASTD
                    ((1, 1), 0x74, true),  // VPCMPEQB
                ];
                let ((map, prefix), opcode, has_second) = pick(random, &forms);
                let registers = (
                    code.vector_register(random),
                    if has_second {
                        code.vector_register(random)
                    } else {
                        0
                    },
                );
                let long = below(random, 2) == 0;
                code.vex((map, prefix, false, long), opcode, registers, operand);
            }
            // x87 loads and stores in pairs.
            21 => {
                let (load, store) = pick(
                    random,
                    &[
                        ((0xDD, 0), (0xDD, 3)), // FLD m64, FSTP m64
                        ((0xD9, 0), (0xD9, 3)), // m32
                        ((0xDB, 5), (0xDB, 7)), // m80
                        ((0xDF, 5), (0xDF, 7)), // FILD m64, FISTP m64
                        ((0xDB, 0), (0xDB, 3)), // FILD m32, FISTP m32
                    ],
                );
                code.memory(&[], false, &[load.0], (load.1, false), operand);
                let target = code.any_operand(random);
                code.memory(&[], false, &[store.0], (store.1, false), target);
            }
            // BMI1 and BMI2 with a memory operand.
            22 => {
                let forms: [(u8, u8, bool); 7] = [
                    (2, 1, false), // SHLX
                    (2, 2, false), // SARX
                    (2, 3, false), // SHRX
                    (2, 3, true),  // PDEP
                    (2, 2, true),  // PEXT
                    (2, 0, false), // BEXTR
                    (3, 3, false), // RORX
                ];
                let (map, prefix, is_deposit) = pick(random, &forms);
                let opcode = match (map, is_deposit) {
                    (3, _) => 0xF0,
                    (_, true) => 0xF5,
                    _ => 0xF7,
                };
                let second = if map == 3 { 0 } else { other };
                let target = code.free_register(random);
                code.vex(
                    (map, prefix, wide, false),
                    opcode,
                    (target, second),
                    operand,
                );
                if map == 3 {
                    code.put(&[immediate[0]]);
                }
                if prefix == 0 {
                    code.define_flags();
                }
            }
            // MULX, ANDN and BLSR.
            23 => {
                let target = code.free_register(random);
                match below(random, 3) {
                    0 => code.vex((2, 3, wide, false), 0xF6, (target, other), operand),
                    1 => {
                        code.vex((2, 0, wide, false), 0xF2, (target, other), operand);
                        code.define_flags();
                    }
                    _ => {
                        code.vex((2, 0, wide, false), 0xF3, (1, target), operand);
                        code.define_flags();
                    }
                }
            }
            // Arithmetic without memory, SETcc and CMOVcc with memory.
            24 => {
                let target = code.free_register(random);
                match below(random, 4) {
                    0 => {
                        let opcode = pick(random, &[0x03u8, 0x13, 0x1B, 0x2B, 0x3B]);
                        code.registers(&[opcode], other, target);
                    }
                    1 => {
                        let condition = 0x90 | below(random, 16) as u8;
                        code.memory(&[], false, &[0x0F, condition], (0, false), operand);
                    }
                    2 => {
                        let condition = 0x40 | below(random, 16) as u8;
                        code.memory(&[], wide, &[0x0F, condition], (target, false), operand);
                    }
                    _ => {
                        let opcode = pick(random, &[0x11u8, 0x19, 0x29, 0x01]);
                        code.registers(&[opcode], other, target);
                    }
                }
            }
            // Shifts, multiplications and divisions.
            25 => {
                match below(random, 5) {
                    0 | 1 => {
                        let operation = pick(random, &[0u8, 1, 2, 3, 4, 5, 7]);
                        code.memory(prefixes, wide, &[0xC0 | sized], (operation, false), operand);
                        code.put(&[immediate[0]]);
                    }
                    2 => code.memory(prefixes, wide, &[0xD2 | sized], (4, false), operand),
                    3 => {
                        // MUL, IMUL, DIV and IDIV.
                        let operation = 4 + below(random, 4) as u8;
                        code.memory(prefixes, wide, &[0xF6 | sized], (operation, false), operand);
                    }
                    _ => code.memory(&[], wide, &[0x0F, 0xAF], (other, false), operand),
                }
                code.define_flags();
            }
            // System calls. RCX and R11 change.
            26 | 27 => {
                // Every function but EXIT.
                let function = below(random, 18) as u8;
                let function = function + u8::from(function >= EXIT);
                if function == 5 && below(random, 4) != 0 {
                    Self::patch_address(code, random);
                } else {
                    code.put(&[0x31, 0xD2]); // XOR EDX, EDX
                    code.define_flags();
                }
                code.system_call(function, random.next() as u32);
            }
            // MOV or ADD with an immediate that the program changes.
            28 => {
                code.put(&[if below(random, 2) == 0 { 0xB8 } else { 0x05 }]);
                code.patched.push(code.bytes.len() as u64);
                code.put_u32(random.next() as u32);
            }
            // Store to such an immediate.
            29 => {
                Self::patch_address(code, random);
                let opcode = 0x88 | u8::from(below(random, 2) == 0);
                if code.is_64_bit {
                    code.put(&[0x44, opcode, 0x32]); // MOV [RDX], R14D or R14B
                } else {
                    // MOV EAX, [NUMBER]; MOV [EDX], EAX or AL
                    code.put(&[0xA1]);
                    code.put_u32(NUMBER);
                    code.put(&[opcode, 0x02]);
                }
                if below(random, 4) == 0 {
                    // XOR EAX, EAX; CPUID; MOV EBX, DATA
                    code.put(&[0x31, 0xC0, 0x0F, 0xA2, 0xBB]);
                    code.put_u32(DATA as u32);
                }
            }
            // Call of a function.
            30 | 31 if functions != 0 => {
                code.put(&[0xE8]);
                code.calls
                    .push((code.bytes.len(), below(random, functions)));
                code.put(&[0; 4]);
            }
            // A branch over some instructions.
            32 | 30 | 31 => {
                code.put(&[0x0F, 0x80 | below(random, 16) as u8]);
                let field = code.bytes.len();
                code.put(&[0; 4]);
                for _ in 0..1 + below(random, 3) {
                    Item::new(random, SIMPLE_KINDS).emit(code, 0);
                }
                let distance = (code.bytes.len() - field - 4) as u32;
                code.bytes[field..field + 4].copy_from_slice(&distance.to_le_bytes());
            }
            _ if !code.is_64_bit && below(random, 2) == 0 => {
                Self::emit_32_bit_control(code, random, operand);
            }
            // Instructions that change flags, bases or segments, or that no user
            // can execute.
            _ => match below(random, 8) {
                0 => code.put(&[0x9C, 0x9D]), // PUSHF, POPF
                4 => code.put(&[0x9F, 0x9E]), // LAHF, SAHF
                5 => {
                    // XOR ECX, ECX; XOR EDX, EDX; WRPKRU with bits for the second
                    // key.
                    code.put(&[0x31, 0xC9, 0x31, 0xD2]);
                    let rights = pick(random, &[0u8, 4, 8, 12]);
                    code.put(&[0xB8, rights, 0, 0, 0]);
                    code.put(&[0x0F, 0x01, 0xEF]);
                }
                // CMPXCHG16B, or CMPXCHG8B in 32-bit code.
                6 => {
                    let prefixes = locked(random, &[]);
                    let operand = aligned_operand(random);
                    code.memory(&prefixes, true, &[0x0F, 0xC7], (1, false), operand);
                }
                7 => code.put(pick(
                    random,
                    &[
                        &[0xFA][..],         // CLI
                        &[0x0F, 0x01, 0xF8], // SWAPGS
                        &[0x0F, 0x0B],       // UD2
                        &[0x0F, 0x20, 0xD8], // MOV RAX, CR3
                    ],
                )),
                choice if code.is_64_bit => Self::emit_64_bit_control(code, random, choice),
                _ => Self::emit_32_bit_control(code, random, operand),
            },
        }
    }

    /// Accesses to the bases of FS and GS, and IRETQ.
    fn emit_64_bit_control(code: &mut Code, random: &mut Random, choice: usize) {
        match choice {
            1 => {
                // LEA RAX, [RBX + displacement]; WRGSBASE RAX or WRFSBASE RAX
                code.memory(&[], true, &[0x8D], (0, false), aligned_operand(random));
                let base = pick(random, &[0xD0, 0xD8]);
                code.put(&[0xF3, 0x48, 0x0F, 0xAE, base]);
            }
            2 => code.put(&[0xF3, 0x48, 0x0F, 0xAE, 0xC8]), // RDGSBASE RAX
            _ => {
                // MOV RAX, RSP; PUSH 2Bh; PUSH RAX; PUSHFQ; PUSH 33h;
                // LEA RCX, [RIP + 3]; PUSH RCX; IRETQ
                code.put(&[0x48, 0x89, 0xE0, 0x6A, 0x2B, 0x50, 0x9C, 0x6A, 0x33]);
                code.put(&[0x48, 0x8D, 0x0D, 3, 0, 0, 0, 0x51, 0x48, 0xCF]);
            }
        }
    }

    /// Instructions that only 32-bit code has.
    fn emit_32_bit_control(code: &mut Code, random: &mut Random, operand: Operand) {
        match below(random, 12) {
            0 => {
                // PUSHFD; PUSH 23h; address behind; IRETD
                code.put(&[0x9C, 0x6A, 0x23]);
                code.push_address_behind(1);
                code.put(&[0xCF]);
            }
            1 => {
                // PUSH 23h; address behind; RETF
                code.put(&[0x6A, 0x23]);
                code.push_address_behind(1);
                code.put(&[0xCB]);
            }
            2 => code.put(&[0x60, 0x61]), // PUSHAD, POPAD
            3 => {
                // DAA, DAS, AAA, AAS, AAM and AAD.
                let adjustments: [&[u8]; 6] =
                    [&[0x27], &[0x2F], &[0x37], &[0x3F], &[0xD4, 10], &[0xD5, 10]];
                code.put(pick(random, &adjustments));
                code.define_flags();
            }
            4 => code.memory(&[], false, &[0x62], (RAX, false), operand), // BOUND
            5 => code.put(&[0xCE]),                                       // INTO
            // PUSH 2Bh; POP ES, DS or SS
            6 => code.put(&[0x6A, 0x2B, pick(random, &[0x07, 0x1F, 0x17])]),
            // MOV EAX, 2Bh or 0; MOV FS or GS, EAX
            7 => {
                let selector = pick(random, &[0x2B, 0x2B, 0]);
                let register = pick(random, &[0xE0, 0xE8]);
                code.put(&[0xB8, selector, 0, 0, 0, 0x8E, register]);
            }
            // ENTER 10h, 0 or 1; LEAVE
            8 => {
                let level = below(random, 2) as u8;
                code.put(&[0xC8, 0x10, 0, level, 0xC9]);
            }
            9 => code.put(&[0xD6]), // SALC
            // MOV between EAX and an absolute address.
            10 => {
                code.put(&[pick(random, &[0xA1, 0xA3])]);
                code.put_u32(DATA as u32 + 0xFFC + below(random, 8) as u32);
            }
            // INC, DEC, or an exchange of a segment register.
            _ => code.put(pick(
                random,
                &[&[0x40][..], &[0x4A], &[0x06, 0x07], &[0x0E, 0x58]],
            )),
        }
    }

    /// MOV EDX, address of an immediate that [`Program::link`] selects.
    fn patch_address(code: &mut Code, random: &mut Random) {
        code.put(&[0xBA]);
        let number = below(random, 64);
        let is_alias = below(random, 2) == 0;
        code.patches.push((code.bytes.len(), number, is_alias));
        code.put(&[0; 4]);
    }
}

#[derive(Clone)]
pub(super) struct Program {
    pub(super) main: Vec<Item>,
    pub(super) functions: Vec<Vec<Item>>,
    /// Offset of the program in its first code page.
    start: u64,
    pub(super) passes: u32,
    /// Offsets of the random number in RSP and in the offset into the data.
    stack_shift: u8,
    pub(super) environment: Environment,
}

/// Machine code of a program for both address spaces.
pub(super) struct Image {
    /// Offset in the code and bytes.
    pub(super) parts: Vec<(u64, Vec<u8>)>,
    /// Linear addresses of the immediates that the program can change.
    pub(super) patched: Vec<u64>,
    pub(super) undefined: BTreeSet<u64>,
    /// Linear address of the start and of the next pass.
    pub(super) start: u64,
    pub(super) resume: u64,
}

/// Offsets of the functions from the start of the code. The last two are in
/// pages that differ between the address spaces.
const FUNCTIONS: [u64; 3] = [0x1800, 0x2480, 0x3F80];

impl Program {
    pub(super) fn new(random: &mut Random, is_64_bit: bool) -> Self {
        let items = |random: &mut Random, count: usize, kinds: usize| {
            (0..count)
                .map(|_| Item::new(random, kinds))
                .collect::<Vec<_>>()
        };
        let length = 3 + below(random, 14);
        let main = items(random, length, KINDS);
        let functions = FUNCTIONS
            .iter()
            .enumerate()
            .map(|(index, _)| {
                // The last function starts near the end of the code.
                let length = 1 + below(random, if index == 2 { 1 } else { 6 });
                let mut function = items(random, length, SIMPLE_KINDS);
                let has_immediate = index != 2 && below(random, 2) == 0;
                if has_immediate {
                    let mut item = Item::new(random, 1);
                    item.kind = 28;
                    function.push(item);
                }
                function
            })
            .collect();
        Self {
            main,
            functions,
            start: below(random, 0x900) as u64,
            passes: 200 + below(random, 300) as u32,
            stack_shift: below(random, 60) as u8,
            environment: Environment::new(random, is_64_bit),
        }
    }

    /// `prologue; L: next random numbers; main; JMP L`, with a system call at
    /// the end of the last pass, and the functions.
    pub(super) fn assemble(&self) -> Image {
        let is_64_bit = self.environment.is_64_bit;
        let mut code = Code::new(is_64_bit);
        let resume = if is_64_bit {
            self.start_64_bit_pass(&mut code)
        } else {
            self.start_32_bit_pass(&mut code)
        };
        let mut inner = None;
        for (index, item) in self.main.iter().enumerate() {
            // A part of the program is an inner loop.
            if index % 5 == 2 && self.environment.state >> index & 1 != 0 && inner.is_none() {
                Self::start_inner_loop(&mut code);
                inner = Some((code.bytes.len(), index + 2));
            }
            item.emit(&mut code, self.functions.len());
            if let Some((start, last)) = inner
                && index >= last
            {
                Self::end_inner_loop(&mut code, start);
                inner = None;
            }
        }
        if let Some((start, _)) = inner {
            Self::end_inner_loop(&mut code, start);
        }
        code.put(&[0xE9]);
        let distance = resume as i64 - (code.bytes.len() + 4) as i64;
        code.put_u32(distance as u32);

        let mut parts = vec![(self.start, code)];
        for (items, offset) in self.functions.iter().zip(FUNCTIONS) {
            let mut code = Code::new(is_64_bit);
            for item in items {
                item.emit(&mut code, 0);
            }
            code.put(&[0xC3]);
            parts.push((offset, code));
        }
        self.link(parts, resume)
    }

    /// Prologue and start of a pass. Returns the offset of the latter.
    fn start_64_bit_pass(&self, code: &mut Code) -> u64 {
        // MOV R15D, passes; MOV R14, state
        code.put(&[0x41, 0xBF]);
        code.put_u32(self.passes);
        code.put(&[0x49, 0xBE]);
        code.put(&self.environment.state.to_le_bytes());
        let resume = code.bytes.len() as u64;
        // MOV EBX, DATA; CLD; MOV RAX, factor; IMUL R14, RAX; ADD R14, 12345h
        code.put(&[0xBB]);
        code.put_u32(DATA as u32);
        code.put(&[0xFC, 0x48, 0xB8]);
        code.put(&0x5851_F42D_4C95_7F2Du64.to_le_bytes());
        code.put(&[0x4C, 0x0F, 0xAF, 0xF0]);
        code.undefined.push(code.bytes.len() as u64);
        code.put(&[0x49, 0x81, 0xC6, 0x45, 0x23, 0x01, 0x00]);
        // MOV RAX, R14; RORX RAX, RAX, shift; MOV R13D, EAX
        code.put(&[0x4C, 0x89, 0xF0]);
        code.put(&[0xC4, 0xE3, 0xFB, 0xF0, 0xC0, self.stack_shift]);
        code.put(&[0x41, 0x89, 0xC5]);
        self.set_stack_pointer(code);
        // AND R13D, 7DFFh
        code.put(&[0x41, 0x81, 0xE5]);
        code.put_u32(0x7DFF);
        code.define_flags();
        // DEC R15D; JNZ over the end; MOV EAX, EXIT; SYSCALL
        code.put(&[0x41, 0xFF, 0xCF, 0x75, 7, 0xB8, EXIT, 0, 0, 0, 0x0F, 0x05]);
        resume
    }

    /// The same in 32-bit code.
    fn start_32_bit_pass(&self, code: &mut Code) -> u64 {
        let state = self.environment.state as u32;
        // MOV DWORD PTR [address], value
        for (address, value) in [(PASSES, self.passes), (NUMBER, state)] {
            code.put(&[0xC7, 0x05]);
            code.put_u32(address);
            code.put_u32(value);
        }
        let resume = code.bytes.len() as u64;
        // MOV EBX, DATA; CLD; IMUL EAX, [NUMBER], factor; ADD EAX, 12345h
        code.put(&[0xBB]);
        code.put_u32(DATA as u32);
        code.put(&[0xFC, 0x69, 0x05]);
        code.put_u32(NUMBER);
        code.put_u32(0x4C95_7F2D);
        code.undefined.push(code.bytes.len() as u64);
        code.put(&[0x05]);
        code.put_u32(0x1_2345);
        // MOV [NUMBER], EAX; RORX EAX, EAX, shift; MOV EBP, EAX
        code.put(&[0xA3]);
        code.put_u32(NUMBER);
        code.put(&[0xC4, 0xE3, 0x7B, 0xF0, 0xC0, self.stack_shift & 31]);
        code.put(&[0x89, 0xC5]);
        self.set_stack_pointer(code);
        // AND EBP, 7DFFh
        code.put(&[0x81, 0xE5]);
        code.put_u32(0x7DFF);
        code.define_flags();
        // DEC DWORD PTR [PASSES]; JNZ over the end; MOV EAX, EXIT; INT 80h
        code.put(&[0xFF, 0x0D]);
        code.put_u32(PASSES);
        code.put(&[0x75, 7, 0xB8, EXIT, 0, 0, 0, 0xCD, 0x80]);
        resume
    }

    /// RORX ESP, EAX, 17; AND ESP, 1F8h or 1FFh; ADD ESP, STACK + F00h
    fn set_stack_pointer(&self, code: &mut Code) {
        code.put(&[0xC4, 0xE3, 0x7B, 0xF0, 0xE0, 17]);
        let stack_mask = if self.stack_shift & 3 == 0 {
            0xFF
        } else {
            0xF8
        };
        code.put(&[0x81, 0xE4, stack_mask, 1, 0, 0]);
        code.undefined.push(code.bytes.len() as u64);
        code.put(&[0x81, 0xC4]);
        code.put_u32(STACK as u32 + 0xF00);
    }

    /// Five passes of an inner loop.
    fn start_inner_loop(code: &mut Code) {
        if code.is_64_bit {
            code.put(&[0x41, 0xB8 | R12 & 7]); // MOV R12D, 5
        } else {
            code.put(&[0xC7, 0x05]); // MOV DWORD PTR [INNER], 5
            code.put_u32(INNER);
        }
        code.put_u32(5);
    }

    /// Decrement of the counter; JNZ start
    fn end_inner_loop(code: &mut Code, start: usize) {
        if code.is_64_bit {
            code.put(&[0x41, 0xFF, 0xC8 | R12 & 7]);
        } else {
            code.put(&[0xFF, 0x0D]);
            code.put_u32(INNER);
        }
        code.put(&[0x0F, 0x85]);
        let distance = start as i64 - (code.bytes.len() + 4) as i64;
        code.put_u32(distance as u32);
    }

    fn link(&self, parts: Vec<(u64, Code)>, resume: u64) -> Image {
        let mut patched = Vec::new();
        let mut undefined = BTreeSet::new();
        for (offset, code) in &parts {
            patched.extend(code.patched.iter().map(|at| CODE + offset + at));
            undefined.extend(code.undefined.iter().map(|at| CODE + offset + at));
        }
        let parts = parts
            .into_iter()
            .map(|(offset, mut code)| {
                for (field, number, is_alias) in code.patches {
                    // Without an immediate, the store changes the data.
                    let target = match patched.len() {
                        0 => DATA + 0x100,
                        count if is_alias => patched[number % count] - CODE + ALIAS,
                        count => patched[number % count],
                    };
                    code.bytes[field..field + 4].copy_from_slice(&(target as u32).to_le_bytes());
                }
                for (field, function) in code.calls {
                    let distance = FUNCTIONS[function] as i64 - (offset as i64 + field as i64 + 4);
                    code.bytes[field..field + 4].copy_from_slice(&(distance as i32).to_le_bytes());
                }
                (offset, code.bytes)
            })
            .collect();
        Image {
            parts,
            patched,
            undefined,
            start: CODE + self.start,
            resume: CODE + self.start + resume,
        }
    }
}
