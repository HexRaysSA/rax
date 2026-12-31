//! Random programs with system instructions, faults and changes of the privilege
//! level.
//!
//! The programs of [`super::stress`] end at their first exception, and the user of
//! [`super::super::random_kernel`] cannot run privileged instructions. Here the
//! program itself changes control registers, MSRs, segments, MXCSR and the
//! extended state between scalar and vector instructions, enters and leaves CPL 3,
//! calls functions and moves the stack to pages that it cannot write. Every
//! exception continues at the next part of the program. The run loop of the CPU
//! decides what runs natively, and an interrupt can arrive between two runs.
//!
//! `RAX_SUPERVISOR_SEED` and `RAX_SUPERVISOR_COUNT` replace the defaults, and
//! `RAX_SUPERVISOR_FIRST` is the number of the first program.

use rax_contracts::{VCpu, VcpuExit};
use rax_core::sync::kick::kick_bits;
use vm_memory::{Bytes, GuestAddress};

use super::super::census::differential::Random;
use super::super::census::machine::{Machine, Mode};
use super::programs::{Mixed, Scalar, hex, setting};
use super::{Pair, randomize};
use crate::cpu::X86_64Vcpu;

const SEED: u64 = 0x5AFE_2026;
const PROGRAMS: u64 = 60;
/// Instructions of a program.
const LIMIT: u64 = 6000;

const CODE: u64 = 0x10_0000;
/// The lifter reads ahead, which must not reach a page with other rights.
const CODE_SIZE: usize = 0x1000;
const PAGE_DIRECTORY: u64 = 0x3000;
const GDT: u64 = 0x5000;
const IDT: u64 = 0x6000;
const TSS: u64 = 0x7000;
/// Page table of the operand data, whose first page is at [`DATA`].
const DATA_TABLE: u64 = 0x8000;
const HANDLER_STACK: u64 = 0xB000;
const HANDLERS: u64 = 0xC000;
const HANDLER_SIZE: u64 = 0x40;
const SYSTEM_CALL: u64 = 0xE000;
/// Address at which a part of the program continues after an exception.
const RESUME: u64 = 0xF000;
/// Number of exceptions per vector.
const COUNTS: u64 = 0xF100;
/// Values for LDMXCSR.
const CONTROLS: u64 = 0xF800;
const DATA: u64 = 0x20_0000;
/// Aligned area for FXSAVE and XSAVE.
const SAVED: u64 = DATA + 0x3400;

const INTERRUPT: u8 = 0x81;
const KERNEL_CODE: u64 = 0x08;
const KERNEL_DATA: u64 = 0x10;
const USER_DATA: u64 = 0x1B;
const USER_CODE: u64 = 0x23;

const MXCSR_VALUES: [u32; 10] = [
    0x1F80,
    0x1F80,
    0x9FC0,
    0x7F80,
    0x3FBF,
    0x1F00,      // unmasked invalid operation
    0x1D80,      // unmasked division by zero
    0x0F80,      // unmasked precision
    0x0000,      // everything unmasked
    0x0001_1F80, // reserved
];

/// Machine code with the offsets that still need an address.
#[derive(Clone, Debug)]
enum Part {
    Bytes(Vec<u8>),
    /// CALL of a function. The second value selects the form.
    Call(usize, usize),
}

#[derive(Clone)]
struct Program {
    /// An exception in a part continues with the next one.
    parts: Vec<Vec<Part>>,
    functions: Vec<Vec<Part>>,
    /// The return address is popped with that many bytes.
    released: u16,
    state: u64,
}

struct Generator {
    scalar: Scalar,
    mixed: Mixed,
}

/// ModR/M byte and displacement of a memory operand at RBX, RSI or RDI.
fn memory(random: &mut Random, reg: u8) -> [u8; 2] {
    let base = random.pick(&[3u8, 6, 7]);
    [0x40 | (reg & 7) << 3 | base, random.next() as u8 & 0x7C]
}

/// ModR/M byte of a general register.
fn register(random: &mut Random, reg: u8) -> [u8; 1] {
    [0xC0 | (reg & 7) << 3 | random.pick(&[0u8, 1, 2, 5])]
}

/// ModR/M byte, SIB byte and displacement of the absolute address `address`.
fn absolute(reg: u8, address: u64) -> Vec<u8> {
    let mut bytes = vec![0x04 | (reg & 7) << 3, 0x25];
    bytes.extend((address as u32).to_le_bytes());
    bytes
}

/// MOV `register`, `value` with a sign-extended value of 32 bits.
fn load(register: u8, value: u64) -> Vec<u8> {
    let mut code = vec![0x48, 0xC7, 0xC0 | register];
    code.extend((value as u32).to_le_bytes());
    code
}

/// An address inside of the data, often at the end of a page. The pages have
/// different rights.
fn pointer(random: &mut Random) -> u64 {
    let page = random.pick(&[0u64, 0, 0, 0, 1, 2, 3, 3, 4, 5, 5]);
    let offset = random.pick(&[0u64, 0x10, 0x100, 0x3F8, 0xF80, 0xFC1, 0xFF8, 0xFFF]);
    DATA + page * 0x1000 + offset
}

fn stack(random: &mut Random) -> u64 {
    // The last three grow into a page that is not present, read-only or only for
    // the supervisor.
    random.pick(&[
        DATA + 0x10_0000,
        DATA + 0x10_0000,
        DATA + 0x10_0000,
        DATA + 0xF_F010,
        DATA + 0xF_F00B,
        DATA + 0x3018,
        DATA + 0x2010,
        DATA + 0x5020,
    ])
}

impl Generator {
    fn random(&mut self) -> &mut Random {
        &mut self.scalar.random
    }

    fn instruction(&mut self) -> Part {
        match self.random().below(20) {
            0..=7 => Part::Bytes(self.scalar.instruction()),
            8..=9 => Part::Bytes(self.mixed.instruction()),
            10..=12 => Part::Bytes(self.arithmetic()),
            _ => Part::Bytes(self.system_instruction()),
        }
    }

    /// Floating-point instructions, whose exceptions depend on MXCSR.
    fn arithmetic(&mut self) -> Vec<u8> {
        let random = self.random();
        let opcode = random.pick(&[
            0x51u8, 0x58, 0x59, 0x5C, 0x5D, 0x5E, 0x5F, 0x5A, 0x2F, 0x2E, 0x2D,
        ]);
        let prefix: &[u8] = random.pick(&[&[][..], &[0x66], &[0xF3], &[0xF2]]);
        let prefix = match opcode {
            0x2E | 0x2F => &prefix[..prefix.len().min(1)],
            _ => prefix,
        };
        let reg = random.next() as u8;
        let mut code = [prefix, &[0x0F, opcode]].concat();
        if random.one_in(3) {
            code.extend(memory(random, reg));
        } else {
            code.push(0xC0 | reg & 0x3F);
        }
        code
    }

    fn system_instruction(&mut self) -> Vec<u8> {
        let random = self.random();
        let fields = random.next() as u8;
        match random.below(48) {
            0 => vec![0x0F, 0xA2],                                   // CPUID
            1 => [&[0x0F, 0x01][..], &register(random, 4)].concat(), // SMSW
            2 => [&[0x0F, 0x01][..], &memory(random, 4)].concat(),
            3 => [&[0x0F, 0x01][..], &memory(random, fields & 1)].concat(), // SGDT, SIDT
            4 => [&[0x0F, 0x00][..], &register(random, fields & 1)].concat(), // SLDT, STR
            5 => {
                // MOV AX, selector; VERR, VERW, LAR or LSL
                let selector = random.pick(&[0u8, 8, 0x10, 0x1B, 0x23, 0x28, 0x30, 0x90]);
                let mut code = vec![0x66, 0xB8, selector, 0];
                code.extend(random.pick(&[
                    &[0x0F, 0x00, 0xE0][..],
                    &[0x0F, 0x00, 0xE8],
                    &[0x0F, 0x02, 0xC8],
                    &[0x48, 0x0F, 0x03, 0xD0],
                ]));
                code
            }
            // LAR and VERR with a selector in memory.
            6 => [&[0x0F, 0x02][..], &memory(random, fields)].concat(),
            7 => [&[0x0F, 0x00][..], &memory(random, 4 + (fields & 1))].concat(),
            // MOV from CR0, CR2, CR3, CR4 and CR8.
            8 => vec![0x0F, 0x20, random.pick(&[0xC0, 0xD0, 0xD9, 0xE2])],
            9 => vec![0x44, 0x0F, 0x20, 0xC0],
            // MOV RAX, CR3; MOV CR3, RAX
            10 => vec![0x0F, 0x20, 0xD8, 0x0F, 0x22, 0xD8],
            11 => {
                // MOV RAX, CR0; XOR RAX, TS, WP or nothing; MOV CR0, RAX
                let bits = random.pick(&[0u32, 8, 8, 0x1_0000, 0x1_0008]);
                let mut code = vec![0x0F, 0x20, 0xC0, 0x48, 0x35];
                code.extend(bits.to_le_bytes());
                code.extend([0x0F, 0x22, 0xC0]);
                code
            }
            12 => vec![0x0F, 0x06], // CLTS
            // MOV from DR0, DR6 and DR7, and to DR0.
            13 => vec![0x0F, 0x21, random.pick(&[0xC0, 0xF2, 0xF9])],
            14 => vec![0x0F, 0x23, 0xC0 | fields & 1],
            15 => {
                // MOV ECX, register; RDMSR
                let msr = random.pick(&[
                    0xC000_0080u32,
                    0xC000_0082,
                    0xC000_0100,
                    0xC000_0101,
                    0xC000_0102,
                    0x277,
                    0x1234,
                ]);
                let mut code = vec![0xB9];
                code.extend(msr.to_le_bytes());
                code.extend([0x0F, 0x32]);
                code
            }
            16 => {
                // MOV ECX, base; MOV EAX, low half; MOV EDX, high half; WRMSR
                let mut code = vec![0xB9];
                code.extend((0xC000_0100 + random.below(3) as u32).to_le_bytes());
                code.push(0xB8);
                code.extend((random.next() as u32 & 0xFFF).to_le_bytes());
                code.push(0xBA);
                code.extend(random.pick(&[0u32, 0, 0, 0x8000]).to_le_bytes());
                code.extend([0x0F, 0x30]);
                code
            }
            // RDFSBASE, RDGSBASE, WRFSBASE and WRGSBASE of RAX or RCX.
            17 | 18 => vec![0xF3, 0x48, 0x0F, 0xAE, 0xC0 | fields & 0x19],
            19 => vec![0x0F, 0x01, 0xF8],           // SWAPGS
            20 => vec![random.pick(&[0xFA, 0xFB])], // CLI, STI
            21 => {
                // PUSH flags; POPF
                let changed = [0, 1, 0x40, 0x80, 0x400, 0x4_0000, 0x3000, 0x100];
                let flags = 0x202 ^ random.pick(&changed) ^ random.pick(&changed[..7]);
                let mut code = vec![0x68];
                code.extend((flags as u32).to_le_bytes());
                code.push(0x9D);
                code
            }
            22 => {
                // MOV EAX, selector; MOV SS, DS, ES, FS or GS
                let segment = random.pick(&[2u8, 2, 3, 0, 4, 5]);
                let selector = random.pick(&[0x10, 0x1B, 0x1B, 0, 8]);
                vec![0xB8, selector, 0, 0, 0, 0x8E, 0xC0 | segment << 3]
            }
            23 => vec![0x8C, 0xC0 | (fields & 7) << 3 | 1], // MOV ECX, segment
            24 => [&[0x0F, 0x01][..], &memory(random, 7)].concat(), // INVLPG
            25..=29 => {
                let index = random.below(MXCSR_VALUES.len()) as u64;
                let operand = absolute(2, CONTROLS + index * 4);
                let opcode: &[u8] = random.pick(&[&[0x0F, 0xAE], &[0xC5, 0xF8, 0xAE]]);
                [opcode, &operand].concat()
            }
            30 => [&[0x0F, 0xAE][..], &memory(random, 3)].concat(), // STMXCSR
            31 | 32 => {
                // FXSAVE, FXRSTOR, XSAVE, XRSTOR and XSAVEOPT, mostly aligned
                let operation = random.pick(&[0u8, 1, 4, 5, 6]);
                let mut code = Vec::new();
                if operation >= 4 {
                    // MOV EAX, features; XOR EDX, EDX
                    code.extend([0xB8, random.pick(&[1, 2, 3, 7, 0xE7]), 0, 0, 0]);
                    code.extend([0x31, 0xD2]);
                }
                code.extend([0x48, 0x0F, 0xAE]);
                if random.one_in(6) {
                    code.extend(memory(random, operation));
                } else {
                    code.extend(absolute(operation, SAVED));
                }
                code
            }
            // MOV ECX, 0 or 1; XGETBV
            33 => vec![0xB9, random.pick(&[0, 1, 1]), 0, 0, 0, 0x0F, 0x01, 0xD0],
            34 => {
                // XOR ECX, ECX; XOR EDX, EDX; MOV EAX, features; XSETBV
                let features = random.pick(&[7u32, 0x2E7, 3, 5]);
                let mut code = vec![0x31, 0xC9, 0x31, 0xD2, 0xB8];
                code.extend(features.to_le_bytes());
                code.extend([0x0F, 0x01, 0xD1]);
                code
            }
            35 => vec![0xCD, 0x80],                 // INT 80h
            36 => vec![random.pick(&[0xCC, 0xF1])], // INT3, INT1
            37 => vec![0x0F, 0x0B],                 // UD2
            38 | 39 => vec![0x0F, 0x05],            // SYSCALL
            40 | 41 => {
                // LEA RCX, [behind]; MOV R11D, flags; SYSRETQ
                let mut code = vec![0x48, 0x8D, 0x0D, 9, 0, 0, 0, 0x41, 0xBB];
                code.extend(random.pick(&[0x202u32, 0x603, 0x3202]).to_le_bytes());
                code.extend([0x48, 0x0F, 0x07]);
                code
            }
            42 => {
                // PUSH 8; LEA RAX, [behind]; PUSH RAX; RETFQ
                vec![0x6A, 8, 0x48, 0x8D, 0x05, 3, 0, 0, 0, 0x50, 0x48, 0xCB]
            }
            43 => {
                // MOV RAX, RSP; PUSH SS; PUSH RAX; PUSHFQ; PUSH CS; LEA RAX,
                // [behind]; PUSH RAX; IRETQ
                let (cs, ss) = random.pick(&[(KERNEL_CODE, KERNEL_DATA), (USER_CODE, USER_DATA)]);
                let mut code = vec![0x48, 0x89, 0xE0, 0x6A, ss as u8, 0x50, 0x9C];
                code.extend([0x6A, cs as u8, 0x48, 0x8D, 0x05, 3, 0, 0, 0, 0x50]);
                code.extend([0x48, 0xCF]);
                code
            }
            44 => {
                // MOV ECX, count; REP MOVSQ, MOVSB, STOSQ or STOSB
                let count = random.pick(&[0u32, 1, 17, 64, 300]);
                let mut code = vec![0xB9];
                code.extend(count.to_le_bytes());
                code.extend(random.pick(&[
                    &[0xF3, 0x48, 0xA5][..],
                    &[0xF3, 0xA4],
                    &[0xF3, 0x48, 0xAB],
                    &[0xF3, 0xAA],
                ]));
                code
            }
            45 => {
                // MFENCE, CLFLUSH, PREFETCHW, WBINVD, CLAC and STAC
                match random.below(6) {
                    0 => vec![0x0F, 0xAE, 0xF0],
                    1 => [&[0x0F, 0xAE][..], &memory(random, 7)].concat(),
                    2 => [&[0x0F, 0x0D][..], &memory(random, 1)].concat(),
                    3 => vec![0x0F, 0x09],
                    4 => vec![0x0F, 0x01, 0xCA],
                    _ => vec![0x0F, 0x01, 0xCB],
                }
            }
            46 => vec![0xE6, 0x80], // OUT 80h, AL
            // LEA RAX, [behind]; JMP RAX
            _ => vec![0x48, 0x8D, 0x05, 2, 0, 0, 0, 0xFF, 0xE0],
        }
    }

    fn program(&mut self) -> Program {
        let count = 3 + self.random().below(5);
        let parts = (0..count)
            .map(|index| {
                let mut part = Vec::new();
                if index == 0 || self.random().one_in(3) {
                    // Go back to CPL 0.
                    part.push(Part::Bytes(vec![0x0F, 0x05]));
                }
                if index == 0 || self.random().one_in(6) {
                    let stack = stack(self.random());
                    part.push(Part::Bytes(load(4, stack)));
                }
                for register in [3, 6, 7] {
                    if index == 0 || self.random().one_in(4) {
                        let address = pointer(self.random());
                        part.push(Part::Bytes(load(register, address)));
                    }
                }
                for _ in 0..2 + self.random().below(5) {
                    let random = self.random();
                    part.push(if random.one_in(6) {
                        Part::Call(random.below(3), random.below(4))
                    } else {
                        self.instruction()
                    });
                }
                part
            })
            .collect();
        let functions = (0..3)
            .map(|index| {
                let count = 1 + self.random().below(4);
                let mut function: Vec<_> = (0..count).map(|_| self.instruction()).collect();
                if index < 2 && self.random().one_in(2) {
                    let form = self.random().below(4);
                    function.push(Part::Call(index + 1, form));
                }
                function
            })
            .collect();
        let random = self.random();
        Program {
            parts,
            functions,
            released: random.pick(&[0, 0, 0, 8]),
            state: random.next(),
        }
    }
}

impl Program {
    /// Machine code: `L: { MOV QWORD [RESUME], next part; part }; JMP L` and the
    /// functions. The second list has the addresses of all parts and functions.
    fn assemble(&self) -> (Vec<u8>, Vec<u64>) {
        let mut code = Vec::new();
        let mut calls = Vec::new();
        let mut entries = Vec::new();
        let mut put = |code: &mut Vec<u8>, part: &Part| match part {
            Part::Bytes(bytes) => code.extend(bytes),
            Part::Call(function, form) => {
                // CALL; LEA RAX, [function] with CALL RAX or with PUSH RAX and
                // CALL [RSP]; and a call with a prefix.
                let (front, back): (&[u8], &[u8]) = match form {
                    0 => (&[0xE8], &[]),
                    1 => (&[0x48, 0x8D, 0x05], &[0xFF, 0xD0]),
                    2 => (&[0x48, 0x8D, 0x05], &[0x50, 0xFF, 0x14, 0x24]),
                    _ => (&[0x2E, 0xE8], &[]),
                };
                code.extend(front);
                calls.push((code.len(), *function));
                code.extend([0; 4]);
                code.extend(back);
            }
        };
        for part in &self.parts {
            entries.push(CODE + code.len() as u64);
            code.extend([0x48, 0xC7]);
            code.extend(absolute(0, RESUME));
            let field = code.len();
            code.extend([0; 4]);
            for part in part {
                put(&mut code, part);
            }
            // A branch can lead into the middle of an instruction.
            code.extend([0x90; 8]);
            let next = CODE as u32 + code.len() as u32;
            code[field..field + 4].copy_from_slice(&next.to_le_bytes());
        }
        code.push(0xE9);
        let distance = -(code.len() as i32 + 4);
        code.extend(distance.to_le_bytes());
        let mut starts = Vec::new();
        for function in &self.functions {
            starts.push(code.len());
            entries.push(CODE + code.len() as u64);
            for part in function {
                put(&mut code, part);
            }
            code.extend([0x90; 8]);
            code.push(0xC2);
            code.extend(self.released.to_le_bytes());
        }
        for (field, function) in calls {
            let distance = starts[function] as i32 - (field as i32 + 4);
            code[field..field + 4].copy_from_slice(&distance.to_le_bytes());
        }
        assert!(code.len() < CODE_SIZE);
        (code, entries)
    }

    fn describe(&self) -> String {
        let list = |parts: &[Part]| {
            let bytes: Vec<_> = parts
                .iter()
                .map(|part| match part {
                    Part::Bytes(bytes) => bytes.clone(),
                    Part::Call(function, form) => vec![0xE8, *function as u8, *form as u8],
                })
                .collect();
            hex(&bytes)
        };
        let mut text = format!("RET {}\n", self.released);
        for (name, list_of_parts) in [("part", &self.parts), ("function", &self.functions)] {
            for (index, parts) in list_of_parts.iter().enumerate() {
                text += &format!("{name} {index}:\n{}", list(parts));
            }
        }
        text
    }
}

/// Handler of `vector`. It continues at the address in [`RESUME`], or behind the
/// instruction after an interrupt.
fn handler(vector: u8) -> Vec<u8> {
    const NO_DEVICE: u8 = 7;
    const DEBUG: u8 = 1;
    let mut code = Vec::new();
    if vector == NO_DEVICE {
        code.extend([0x0F, 0x06]); // CLTS
    }
    if vector == DEBUG {
        // AND QWORD PTR [RSP + 16], ~TF
        code.extend([0x48, 0x81, 0x64, 0x24, 0x10, 0xFF, 0xFE, 0xFF, 0xFF]);
    }
    if matches!(vector, 8 | 10..=14 | 17 | 21) {
        code.extend([0x48, 0x83, 0xC4, 0x08]); // ADD RSP, 8
    }
    // INC QWORD PTR [count]
    code.extend([0x48, 0xFF]);
    code.extend(absolute(0, COUNTS + u64::from(vector) * 8));
    if vector < 0x20 && vector != 3 {
        // PUSH RAX; MOV RAX, [RESUME]; MOV [RSP + 8], RAX; POP RAX
        code.extend([0x50, 0x48, 0x8B]);
        code.extend(absolute(0, RESUME));
        code.extend([0x48, 0x89, 0x44, 0x24, 0x08, 0x58]);
    }
    code.extend([0x48, 0xCF]); // IRETQ
    assert!(code.len() <= HANDLER_SIZE as usize);
    code
}

fn boot(machine: &mut Machine, program: &Program) {
    const ACCESSED: u64 = 1 << 5;
    const NOT_EXECUTABLE: u64 = 1 << 63;
    let memory = &machine.memory;
    let write = |address: u64, value: u64| {
        memory.write_obj(value, GuestAddress(address)).unwrap();
    };
    for (index, page) in (0..512u64).enumerate() {
        let frame = DATA + page * 0x1000;
        // Read-only, absent, normal, supervisor, the first page again, the
        // program, and not executable.
        let entry = match index {
            1 => frame | 0x5,
            2 => frame | 0x6,
            4 => frame | 0x3,
            5 => DATA | 0x7,
            6 => CODE | 0x7,
            7 => frame | 0x7 | NOT_EXECUTABLE,
            _ => frame | 0x7,
        };
        write(DATA_TABLE + page * 8, entry | ACCESSED);
    }
    write(PAGE_DIRECTORY + 8, DATA_TABLE | 0x7 | ACCESSED);
    let descriptors = [
        0,
        0x00AF_9B00_0000_FFFF,
        0x00CF_9300_0000_FFFF,
        0x00CF_F300_0000_FFFF,
        0x00AF_FB00_0000_FFFF,
        0x00CF_FB00_0000_FFFF,
        0x0000_8B00_0000_0067 | TSS << 16,
        0,
    ];
    for (index, descriptor) in descriptors.into_iter().enumerate() {
        write(GDT + index as u64 * 8, descriptor);
    }
    write(TSS + 4, HANDLER_STACK);
    write(TSS + 0x24, HANDLER_STACK);
    for vector in (0..0x20).chain([0x80, INTERRUPT]) {
        let index = u64::from(vector.min(0x20 + (vector & 1)));
        let address = HANDLERS + index * HANDLER_SIZE;
        memory
            .write_slice(&handler(vector), GuestAddress(address))
            .unwrap();
        // An interrupt gate that every privilege level can use and that has a
        // stack of its own.
        let gate = address | KERNEL_CODE << 16 | 0xEE01 << 32;
        write(IDT + u64::from(vector) * 16, gate);
    }
    // JMP RCX: a system call leads to CPL 0.
    memory
        .write_slice(&[0xFF, 0xE1], GuestAddress(SYSTEM_CALL))
        .unwrap();
    for (address, value) in (CONTROLS..).step_by(4).zip(MXCSR_VALUES) {
        memory.write_obj(value, GuestAddress(address)).unwrap();
    }
    randomize(machine, program.state);
    let memory = &machine.memory;
    memory
        .write_slice(&program.assemble().0, GuestAddress(CODE))
        .unwrap();
    let cpu = &mut machine.cpu;
    let sregs = &mut cpu.sregs;
    (sregs.gdt.base, sregs.gdt.limit) = (GDT, 0x3F);
    (sregs.idt.base, sregs.idt.limit) = (IDT, 0xFFF);
    (sregs.tr.selector, sregs.tr.base, sregs.tr.limit) = (0x30, TSS, 0x67);
    sregs.star = (KERNEL_DATA | 3) << 48 | KERNEL_CODE << 32;
    sregs.lstar = SYSTEM_CALL;
    sregs.fmask = 0x4_0700;
    // WP and AM.
    sregs.cr0 |= (program.state & 1) << 16 | (program.state & 2) << 17;
    cpu.regs.rip = CODE;
    cpu.mmu.flush_tlb();
}

/// Compile the regions at `entries` for the current mode, which otherwise takes
/// many passes of the program.
fn compile(cpu: &mut X86_64Vcpu, entries: &[u64]) {
    cpu.drain_smc();
    let rip = cpu.regs.rip;
    for &entry in entries {
        let key = cpu.jit_cache_key(entry);
        if !cpu.jit_cache.contains_key(&key) {
            cpu.regs.rip = entry;
            let region = cpu.jit_compile_hot_translation(key, true);
            cpu.jit_cache.insert(key, region);
        }
    }
    cpu.regs.rip = rip;
}

/// Retire `count` instructions, or fewer up to an exit. Returns a description of
/// it.
fn run(machine: &mut Machine, count: u64, in_batches: bool) -> String {
    let cpu = &mut machine.cpu;
    let end = cpu.insn_count + count;
    let mut attempted = 0;
    while cpu.insn_count < end {
        let budget = if in_batches { end - cpu.insn_count } else { 1 };
        match cpu.step_insns(budget, None, &mut attempted) {
            Ok(None) => {}
            Ok(Some(exit)) => {
                if matches!(exit, VcpuExit::Hlt) {
                    cpu.wake();
                }
                return format!("{exit:?} at {attempted:#x}");
            }
            Err(error) => return format!("{error:?}"),
        }
    }
    String::new()
}

/// Segments and system registers that [`Pair::differences`] does not compare.
fn system_state(machine: &Machine) -> String {
    let cpu = &machine.cpu;
    let sregs = &cpu.sregs;
    let segments = [
        &sregs.cs, &sregs.ss, &sregs.ds, &sregs.es, &sregs.fs, &sregs.gs,
    ];
    let selectors = segments.map(|segment| (segment.selector, segment.dpl));
    format!(
        "{} retired, segments {selectors:x?}, EFER {:#x}, XCR0 {:#x}, interruptible {}",
        cpu.insn_count,
        sregs.efer,
        cpu.xcr0,
        cpu.can_inject_interrupt()
    )
}

/// Entries of the page tables without their accessed and dirty bits.
fn page_tables(machine: &Machine) -> Vec<u64> {
    [0x1000..0x4000, DATA_TABLE..DATA_TABLE + 0x1000]
        .into_iter()
        .flat_map(|table| table.step_by(8))
        .map(|address| {
            let entry: u64 = machine.memory.read_obj(GuestAddress(address)).unwrap();
            entry & !0x60
        })
        .collect()
}

#[derive(Default)]
struct Outcome {
    retired: u64,
    interpreted: u64,
    /// Exceptions per vector.
    exceptions: [u64; 32],
    /// The program has changed its page tables, so that both machines may go on
    /// differently.
    is_lost: bool,
}

/// Run `program` in both machines.
fn compare(program: &Program) -> Result<Outcome, Vec<String>> {
    let mut pair = Pair::new(Mode::Long);
    pair.both(|machine| boot(machine, program));
    let tables = page_tables(&pair.direct);
    let mut entries = program.assemble().1;
    entries.push(SYSTEM_CALL);
    entries.extend((0..=0x21).map(|index| HANDLERS + index * HANDLER_SIZE));
    let mut random = Random(program.state ^ 0x51CE);
    let mut outcome = Outcome::default();
    while pair.direct.cpu.insn_count < LIMIT {
        let cpu = &mut pair.native.cpu;
        match random.below(40) {
            0 => cpu.mmu.flush_tlb(),
            1 => cpu.kick.raise(kick_bits::TLB),
            2 => cpu.kick.raise(kick_bits::TLB | kick_bits::SMC),
            _ => {}
        }
        compile(cpu, &entries);
        let longest = random.pick(&[1, 3, 40, 200, 2000]);
        let count = 1 + random.below(longest) as u64;
        let from = pair.direct.cpu.regs.rip;
        let native = run(&mut pair.native, count, true);
        let direct = run(&mut pair.direct, count, false);
        if page_tables(&pair.direct) != tables {
            outcome.is_lost = true;
            break;
        }
        let mut found = pair.differences();
        let states = [&pair.native, &pair.direct].map(system_state);
        if native != direct || states[0] != states[1] {
            found.push(format!("native {native} {}", states[0]));
            found.push(format!("interpreter {direct} {}", states[1]));
        }
        if !found.is_empty() {
            found.push(format!(
                "{count} instructions from {from:#x} up to number {}",
                pair.direct.cpu.insn_count
            ));
            return Err(found);
        }
        let goes_on = ["Hlt", "IoOut"].iter().any(|name| direct.starts_with(name));
        if !direct.is_empty() && !goes_on {
            break;
        }
        if random.one_in(4) && pair.direct.cpu.can_inject_interrupt() {
            pair.both(|machine| {
                assert!(machine.cpu.inject_interrupt(INTERRUPT).unwrap());
            });
        }
    }
    outcome.retired = pair.native.cpu.insn_count;
    outcome.interpreted = pair.native.cpu.interpreted;
    for (count, address) in outcome.exceptions.iter_mut().zip((COUNTS..).step_by(8)) {
        *count = pair.direct.memory.read_obj(GuestAddress(address)).unwrap();
    }
    Ok(outcome)
}

/// Remove instructions as long as the machines still disagree.
fn minimize(program: &Program) -> Program {
    let mut program = program.clone();
    let lists: [fn(&mut Program) -> &mut Vec<Vec<Part>>; 2] = [
        |program| &mut program.parts,
        |program| &mut program.functions,
    ];
    for list in lists {
        for part in 0..list(&mut program).len() {
            let mut index = 0;
            while index < list(&mut program)[part].len() {
                let mut shorter = program.clone();
                list(&mut shorter)[part].remove(index);
                if compare(&shorter).is_err() {
                    program = shorter;
                } else {
                    index += 1;
                }
            }
        }
    }
    program
}

#[test]
fn supervisor_programs_match_the_interpreter() {
    let seed = setting("RAX_SUPERVISOR_SEED", SEED);
    let count = setting("RAX_SUPERVISOR_COUNT", PROGRAMS);
    let first = setting("RAX_SUPERVISOR_FIRST", 0);
    let mut total = Outcome::default();
    let mut lost = 0;
    let mut mixed = Mixed::new(Mode::Long, seed);
    for index in first..first + count {
        let state = Random(seed ^ index.rotate_left(32)).next();
        mixed.restart(state);
        let mut generator = Generator {
            scalar: Scalar {
                mode: Mode::Long,
                random: Random(state),
            },
            mixed,
        };
        let program = generator.program();
        mixed = generator.mixed;
        match compare(&program) {
            Ok(outcome) => {
                total.retired += outcome.retired;
                total.interpreted += outcome.interpreted;
                for (total, count) in total.exceptions.iter_mut().zip(outcome.exceptions) {
                    *total += count;
                }
                lost += u64::from(outcome.is_lost);
            }
            Err(found) => {
                let shorter = minimize(&program);
                let differences = compare(&shorter).err();
                panic!(
                    "seed={seed} program={index} state={:#x}\n{found:#?}\n{}\n\
                     shortest program that differs:\n{}{differences:#?}\n{:02x?}",
                    program.state,
                    program.describe(),
                    shorter.describe(),
                    shorter.assemble().0,
                );
            }
        }
    }
    let share = total.interpreted * 100 / total.retired;
    let exceptions: Vec<_> = (0u64..)
        .zip(total.exceptions)
        .filter(|(_, count)| *count != 0)
        .collect();
    println!(
        "[supervisor] seed={seed} programs={count} lost={lost} retired={} interpreted={share} % \
         exceptions={exceptions:?}",
        total.retired
    );
    if count < 20 {
        // Some programs, not a sample of them.
        return;
    }
    assert!(lost <= count / 10, "{lost} programs do not count");
    let kinds = [1, 6, 7, 13, 14, 19];
    for vector in kinds {
        assert_ne!(total.exceptions[vector], 0, "no exception {vector}");
    }
}
