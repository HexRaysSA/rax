//! Random sequences of system instructions in a 64-bit kernel, in native code and
//! in the interpreter.
//!
//! A loop enters handlers with INT, SYSCALL and SYSENTER, calls 32-bit code and
//! user code, changes its own privilege level, and transfers bytes through ports.
//! STI and loads of SS in front of these instructions start an interrupt shadow.
//! Between them, it changes flags, segments and vector registers. An exception
//! starts the next pass.
//!
//! Native code runs with exact budgets, up to an address, in chains of regions and
//! up to the next interrupt window, and the interpreter follows it. The registers,
//! the memory, the number of instructions and the bytes at the ports have to
//! agree, and interrupts and NMIs arrive between the slices.
//!
//! `RAX_SEQUENCE_SEED`, `RAX_SEQUENCE_COUNT` and `RAX_SEQUENCE_FIRST` select other
//! programs.

use rax_contracts::{RetirementStop, VCpu, VcpuExit};
use rax_core::sync::kick::kick_bits;
use rax_state::x86_64::Segment;
use vm_memory::{Bytes, GuestAddress};

use super::X86_64Vcpu;
use super::batches::repeats_native_code;
use super::census::differential::{Random, differences};
use super::census::machine::{Machine, Mode};
use super::host::run_regions;
use super::random_operands::{randomize, setting};
use super::random_programs::{below, pick};
use crate::flags::bits;

const SEED: u64 = 0x5E90_2026;
const PROGRAMS: u64 = 60;
const SLICES: usize = 500;

const GDT: u64 = 0x5000;
const IDT: u64 = 0x6000;
const TSS: u64 = 0x7000;
/// Far pointers to the functions, and one that a program writes.
const NARROW_POINTER: u64 = 0x8000;
const WIDE_POINTER: u64 = 0x8010;
const LONG_POINTER: u64 = 0x8020;
const OWN_POINTER: u64 = 0x8030;
const RETURN: u64 = 0x8040;
const RETURN_STACK: u64 = 0x8048;
const COUNTER: u64 = 0x8050;
const FAULTS: u64 = 0x8058;
const EVENTS: u64 = 0x8060;
/// Two operands of LGDT and of LIDT.
const GDT_REGISTERS: u64 = 0x8080;
const IDT_REGISTERS: u64 = 0x80A0;
/// Distance from both tables to other ones, in which one entry differs.
const OTHER_TABLE: u64 = 0x800;
const HANDLERS: u64 = 0x9000;
const PROGRAM: u64 = 0x10_0000;
const NARROW_BASE: u64 = 0x10_0000;
/// 32-bit code of the kernel, 64-bit code of the kernel and 32-bit user code.
const NARROW: u64 = 0x10_2000;
const WIDE: u64 = 0x10_3000;
const USER: u64 = 0x10_4000;
const DATA: u64 = 0x20_0000;
const KERNEL_STACK: u64 = 0x30_8000;
const STACK: u64 = 0x31_0000;
const USER_STACK: u64 = 0x32_0000;
const PORT: u16 = 0x3F8;

/// The descriptors from 08h on, in the order that SYSCALL and SYSENTER need.
const DESCRIPTORS: [u64; 7] = [
    0x0040_9B10_0000_3FFF, // 32-bit code of the kernel at NARROW_BASE
    0x00AF_9B00_0000_FFFF, // 64-bit code of the kernel
    0x00CF_9300_0000_FFFF, // data of the kernel
    0x00CF_FB00_0000_FFFF, // 32-bit code of a user
    0x00CF_F300_0000_FFFF, // data of a user
    0x00AF_FB00_0000_FFFF, // 64-bit code of a user
    0x00CF_F320_0100_FFFF, // data of a user with a base
];
const NARROW_CODE: u16 = 0x08;
const KERNEL_CODE: u16 = 0x10;
const KERNEL_DATA: u16 = 0x18;
const USER_NARROW_CODE: u16 = 0x23;
const USER_DATA: u16 = 0x2B;
const USER_CODE: u16 = 0x33;
const BASED_DATA: u16 = 0x43;

const INTERRUPT: u8 = 0x40;
/// Vectors of software interrupts and their handlers. The other ones up to
/// [`END`] have no usable gate.
const GATES: [(u8, u8, &[u8]); 6] = [
    // Vector, access byte and code.
    (0x60, 0xEE, &[0x48, 0xCF]),
    // STI
    (0x61, 0xEE, &[0xFB, 0x48, 0xCF]),
    // CLI; STI; NOP
    (0x62, 0xEF, &[0xFA, 0xFB, 0x90, 0x48, 0xCF]),
    // OUTSB
    (0x63, 0xEE, &[0x6E, 0x48, 0xCF]),
    // XOR WORD [RSP + 16], IF
    (
        0x64,
        0xEE,
        &[0x66, 0x81, 0x74, 0x24, 0x10, 0, 2, 0x48, 0xCF],
    ),
    // MOV DWORD [RSP + 8], KERNEL_CODE; MOV DWORD [RSP + 32], KERNEL_DATA
    (
        RAISE,
        0xEE,
        &[
            0xC7, 0x44, 0x24, 8, 0x10, 0, 0, 0, 0xC7, 0x44, 0x24, 0x20, 0x18, 0, 0, 0, 0x48, 0xCF,
        ],
    ),
];
/// The caller continues at CPL 0.
const RAISE: u8 = 0x65;
/// A gate that only CPL 0 can use, and one that is not present.
const PRIVATE: u8 = 0x66;
const ABSENT: u8 = 0x67;
/// Return of the user code, and the end of a pass.
const LEAVE: u8 = 0x68;
const END: u8 = 0x69;
/// Size of an IDT up to the last gate, and of a GDT, in bytes.
const GATES_SIZE: usize = 16 * (END as usize + 1);
const GDT_SIZE: usize = 0x48;

/// Position-independent code and a name for messages.
type Item = (String, Vec<u8>);

#[derive(Clone, Debug)]
struct Program {
    main: Vec<Item>,
    narrow: Vec<Item>,
    wide: Vec<Item>,
    user: Vec<Item>,
    flags: u32,
    passes: u32,
    state: u64,
}

fn number(code: &mut Vec<u8>, value: u32) {
    code.extend(value.to_le_bytes());
}

/// MOV of an immediate to a register of 32 bits.
fn load(code: &mut Vec<u8>, register: u8, value: u32) {
    code.push(0xB8 | register);
    number(code, value);
}

/// A generator of code for one of the functions.
struct Writer<'a> {
    random: &'a mut Random,
    is_long: bool,
}

impl Writer<'_> {
    fn chance(&mut self, count: usize) -> bool {
        below(self.random, count) == 0
    }

    fn pick<T: Copy>(&mut self, choices: &[T]) -> T {
        pick(self.random, choices)
    }

    fn items(&mut self, count: usize) -> Vec<Item> {
        (0..count).map(|_| self.item()).collect()
    }

    fn item(&mut self) -> Item {
        let common = 14;
        let choice = below(self.random, if self.is_long { common + 17 } else { common });
        let (name, code) = match choice {
            0..=3 => ("arithmetic", self.arithmetic()),
            4 | 5 => ("interrupt flag", self.interrupt_flag()),
            6 => ("flags", self.flags()),
            7 | 8 => ("software interrupt", self.software_interrupt()),
            9 | 10 => ("port", self.port()),
            11 => ("segment", self.segment()),
            12 => ("vector", self.vector()),
            13 => ("branch", self.branch()),
            14..=16 => ("return", self.returns()),
            17 | 18 => ("system call", self.system_call()),
            19 => ("fast system call", self.fast_system_call()),
            20 => ("raise", vec![0xCD, RAISE]),
            21 | 22 => ("far call", self.far_call()),
            23 => ("user", self.user_call()),
            24 => ("control", self.control()),
            25 => ("base", self.base()),
            26 => ("extended registers", self.extended()),
            27 | 28 => ("model-specific register", self.model_register()),
            29 => ("table", self.table()),
            _ if self.chance(4) => ("own code", self.own_code()),
            _ => ("far jump", self.far_jump()),
        };
        (name.into(), code)
    }

    /// Instructions that leave no flag undefined.
    fn arithmetic(&mut self) -> Vec<u8> {
        let displacement = self.random.next() as u8 & 0x78;
        let value = self.random.next() as u8;
        let instruction: &[u8] = self.pick(&[
            &[0x05, 1, 0, 0, 0x80],
            &[0x11, 0xC8],
            &[0x29, 0xC1],
            &[0xF7, 0xD8],
            &[0xD1, 0xD0],
            &[0xFF, 0xC1],
            &[0x50, 0x59],
        ]);
        let mut code = instruction.to_vec();
        match below(self.random, 4) {
            0 => code.extend([0x83, 0x43, displacement, value]), // ADD [EBX + n], imm8
            1 => code.extend([0x8B, 0x43, displacement]),        // MOV EAX, [EBX + n]
            2 => code.extend([0x11, 0x4B, displacement]),        // ADC [EBX + n], ECX
            _ => {}
        }
        code
    }

    /// STI and CLI, which end or start an interrupt shadow.
    fn interrupt_flag(&mut self) -> Vec<u8> {
        let sequences: [&[u8]; 8] = [
            &[0xFB],
            &[0xFA],
            &[0xFB, 0x90],
            &[0xFA, 0xFB],
            &[0xFB, 0xFA],
            &[0xFA, 0xFB, 0xFB, 0x90],
            &[0xFA, 0xFB, 0xFA, 0x90],
            &[0xFA, 0x90, 0xFB],
        ];
        self.pick(&sequences).to_vec()
    }

    /// Instructions in front of another one that may start a shadow. EAX changes.
    fn shadow(&mut self, code: &mut Vec<u8>) {
        match below(self.random, 7) {
            0 | 1 => code.push(0xFB),
            2 => code.extend([0xFA, 0xFB]),
            choice @ (3 | 4) => {
                // MOV SS, EAX, and STI in front of it
                load(code, 0, KERNEL_DATA.into());
                if choice == 4 {
                    code.push(0xFB);
                }
                code.extend([0x8E, 0xD0]);
            }
            _ => {}
        }
    }

    fn image(&mut self) -> u32 {
        let image = self.pick(&[
            0x202,
            0x202,
            0x2,
            0x8D7,
            0x3246,
            0x3202,
            0x3002,
            bits::AC as u32 | 0x202,
            bits::RF as u32 | 0x202,
            bits::DF as u32 | 0x202,
            bits::ID as u32 | 0x203,
        ]);
        if self.chance(12) {
            image | self.pick(&[bits::TF, bits::NT]) as u32
        } else {
            image
        }
    }

    /// PUSHF; MOV [ESP], image; POPF
    fn flags(&mut self) -> Vec<u8> {
        let mut code = vec![0x9C, 0xC7, 0x04, 0x24];
        number(&mut code, self.image());
        code.push(0x9D);
        code
    }

    fn software_interrupt(&mut self) -> Vec<u8> {
        let mut code = Vec::new();
        self.shadow(&mut code);
        let entry: &[u8] = self.pick(&[
            &[0xCD, 0x60],
            &[0xCD, 0x60],
            &[0xCD, 0x61],
            &[0xCD, 0x62],
            &[0xCD, 0x63],
            &[0xCD, 0x64],
            &[0xCC],
            &[0xF1],
        ]);
        code.extend(entry);
        if self.chance(12) {
            code.extend([0xCD, self.pick(&[PRIVATE, ABSENT, 0xFF])]);
        }
        code
    }

    fn port(&mut self) -> Vec<u8> {
        let mut code = Vec::new();
        self.shadow(&mut code);
        load(&mut code, 2, PORT.into());
        // The shadow of these contains the transfer.
        self.shadow(&mut code);
        if self.chance(2) {
            let transfer: &[u8] = self.pick(&[
                &[0xEC],
                &[0xED],
                &[0xEE],
                &[0xEF],
                &[0x66, 0xED],
                &[0x66, 0xEF],
                &[0xE4, 0x71],
                &[0xE5, 0x71],
                &[0xE6, 0x71],
                &[0xE7, 0x71],
            ]);
            code.extend(transfer);
            return code;
        }
        if self.chance(2) {
            load(&mut code, 1, below(self.random, 4) as u32);
            code.push(self.pick(&[0xF3, 0xF3, 0xF2]));
        }
        if self.chance(3) {
            code.push(0x66);
        }
        code.push(0x6C + below(self.random, 4) as u8);
        code
    }

    fn segment(&mut self) -> Vec<u8> {
        let mut code = Vec::new();
        let selector = self.pick(&[USER_DATA, USER_DATA, KERNEL_DATA, BASED_DATA, 0]);
        load(&mut code, 0, selector.into());
        // ES, DS, FS and GS. The code needs a usable DS in 32-bit code.
        let register = if selector == 0 || selector == BASED_DATA && !self.is_long {
            self.pick(&[4, 5])
        } else {
            self.pick(&[0, 3, 4, 5])
        };
        code.extend([0x8E, 0xC0 | register << 3]);
        match below(self.random, 4) {
            0 => code.extend([0x0F, 0xA0, 0x0F, 0xA9]), // PUSH FS; POP GS
            1 => code.extend([0x64, 0x8B, 0x0D, 0, 0, 0, 0]),
            2 if !self.is_long => code.extend([0x6A, KERNEL_DATA as u8, 0x17]), // POP SS
            _ => {}
        }
        if code.ends_with(&[0x8B, 0x0D, 0, 0, 0, 0]) && !self.is_long {
            // MOV ECX, FS:[DATA]
            let end = code.len();
            code[end - 4..].copy_from_slice(&(DATA as u32).to_le_bytes());
        }
        code
    }

    fn vector(&mut self) -> Vec<u8> {
        let mut code = Vec::new();
        for _ in 0..1 + below(self.random, 3) {
            let instruction: &[u8] = self.pick(&[
                &[0x66, 0x0F, 0xFE, 0xCA],       // PADDD XMM1, XMM2
                &[0x0F, 0x58, 0xC1],             // ADDPS XMM0, XMM1
                &[0xC5, 0xF5, 0xFE, 0xCA],       // VPADDD YMM1, YMM1, YMM2
                &[0xF3, 0x0F, 0x6F, 0x43, 0x40], // MOVDQU XMM0, [EBX + 40h]
                &[0xF3, 0x0F, 0x7F, 0x43, 0x50], // MOVDQU [EBX + 50h], XMM0
                &[0xC5, 0xFE, 0x7F, 0x4B, 0x60], // VMOVDQU [EBX + 60h], YMM1
                &[0xD9, 0xE8, 0xDD, 0xD8],       // FLD1; FSTP ST
                &[0x0F, 0xFE, 0xC1],             // PADDD MM0, MM1
            ]);
            code.extend(instruction);
        }
        code
    }

    fn branch(&mut self) -> Vec<u8> {
        let mut code = Vec::new();
        load(&mut code, 1, 1 + below(self.random, 40) as u32);
        let branch: &[u8] = self.pick(&[
            &[0xE2, 0xFE],             // LOOP to itself
            &[0xE0, 0xFE],             // LOOPNE to itself
            &[0x74, 1, 0x90],          // JE
            &[0xE8, 0, 0, 0, 0, 0x58], // CALL; POP
            &[0xFF, 0xC9, 0x75, 0xFC], // DEC ECX; JNZ
            &[0x11, 0xC8, 0xE2, 0xFC], // ADC EAX, ECX; LOOP
            &[0xEB, 0x00],
        ]);
        code.extend(branch);
        code
    }

    /// `opcode` and the address of the code behind the next `len` bytes.
    fn address_behind(code: &mut Vec<u8>, opcode: &[u8], len: u32) {
        code.extend(opcode);
        number(code, len);
    }

    /// IRETQ or RETFQ to the code behind it, at the same level or an outer one.
    fn returns(&mut self) -> Vec<u8> {
        let mut code = Vec::new();
        let selector = self.pick(&[KERNEL_CODE, KERNEL_CODE, USER_CODE]);
        let is_far = self.chance(3);
        let is_outer = selector == USER_CODE;
        let mut shadow = Vec::new();
        self.shadow(&mut shadow);
        let end: &[u8] = if is_far { &[0x48, 0xCB] } else { &[0x48, 0xCF] };
        if !is_far || is_outer {
            // MOV RAX, RSP; PUSH SS; PUSH RAX
            code.extend([0x48, 0x89, 0xE0]);
            let data = if is_outer { USER_DATA } else { KERNEL_DATA };
            code.extend([0x6A, data as u8, 0x50]);
        }
        if !is_far {
            code.push(0x68);
            number(&mut code, self.image());
        }
        code.extend([0x6A, selector as u8]);
        let len = 1 + shadow.len() + end.len();
        // LEA RAX, [RIP + len]; PUSH RAX
        Self::address_behind(&mut code, &[0x48, 0x8D, 0x05], len as u32);
        code.push(0x50);
        code.extend(shadow);
        code.extend(end);
        code
    }

    fn system_call(&mut self) -> Vec<u8> {
        let mut code = Vec::new();
        // The handler tests the lowest bits.
        load(&mut code, 0, below(self.random, 4) as u32);
        match below(self.random, 4) {
            0 => code.push(0xFB),
            1 => code.extend([0xFA, 0xFB]),
            _ => {}
        }
        let has_prefix = self.chance(8);
        code.extend(if has_prefix {
            // REX2.M selects the map.
            &[0xD5, 0x80, 0x05]
        } else {
            &[0x0F, 0x05][..]
        });
        code
    }

    fn fast_system_call(&mut self) -> Vec<u8> {
        let shadow: &[u8] = self.pick(&[&[], &[0xFB]]);
        let mut code = Vec::new();
        // LEA RDX, [RIP + len]; MOV RCX, RSP
        let len = 3 + shadow.len() as u32 + 2;
        Self::address_behind(&mut code, &[0x48, 0x8D, 0x15], len);
        code.extend([0x48, 0x89, 0xE1]);
        code.extend(shadow);
        code.extend([0x0F, 0x34]);
        code
    }

    fn far_call(&mut self) -> Vec<u8> {
        let mut code = Vec::new();
        self.shadow(&mut code);
        let (pointer, is_wide) = self.pick(&[
            (NARROW_POINTER, false),
            (NARROW_POINTER, false),
            (WIDE_POINTER, false),
            (LONG_POINTER, true),
        ]);
        if is_wide {
            code.push(0x48);
        }
        code.extend([0xFF, 0x1C, 0x25]);
        number(&mut code, pointer as u32);
        code
    }

    /// IRETQ to 32-bit user code, which returns through a software interrupt.
    fn user_call(&mut self) -> Vec<u8> {
        let mut code = Vec::new();
        let mut entry = vec![0x6A, USER_DATA as u8, 0x68];
        number(&mut entry, USER_STACK as u32);
        entry.push(0x68);
        number(&mut entry, self.image());
        entry.extend([0x6A, USER_NARROW_CODE as u8, 0x68]);
        number(&mut entry, USER as u32);
        self.shadow(&mut entry);
        entry.extend([0x48, 0xCF]);
        // MOV [RETURN_STACK], RSP; LEA RAX, [RIP + len]; MOV [RETURN], RAX
        code.extend([0x48, 0x89, 0x24, 0x25]);
        number(&mut code, RETURN_STACK as u32);
        Self::address_behind(&mut code, &[0x48, 0x8D, 0x05], 8 + entry.len() as u32);
        code.extend([0x48, 0x89, 0x04, 0x25]);
        number(&mut code, RETURN as u32);
        code.extend(entry);
        code
    }

    fn control(&mut self) -> Vec<u8> {
        let mut code = Vec::new();
        for _ in 0..1 + below(self.random, 2) {
            let value = self.random.next() as u8 & 0xF;
            match below(self.random, 10) {
                0 => code.extend([0x0F, 0x06]), // CLTS
                // CLTS; MOV RAX, CR0; LEA EAX, [RAX + 8]; MOV CR0, RAX
                1 => code.extend([
                    0x0F, 0x06, 0x0F, 0x20, 0xC0, 0x8D, 0x40, 8, 0x0F, 0x22, 0xC0,
                ]),
                2 => code.extend([0x0F, 0x01, 0xE0]), // SMSW EAX
                3 => {
                    // MOV CR8, RAX; MOV RAX, CR8
                    load(&mut code, 0, value.into());
                    code.extend([0x44, 0x0F, 0x22, 0xC0, 0x44, 0x0F, 0x20, 0xC0]);
                }
                4 => code.extend([0x0F, 0x01, 0xCB]), // STAC
                5 => code.extend([0x0F, 0x01, 0xCA]), // CLAC
                6 => {
                    // WRPKRU for the keys 1 and 2; RDPKRU
                    load(&mut code, 1, 0);
                    load(&mut code, 2, 0);
                    load(&mut code, 0, u32::from(value) << 2);
                    code.extend([0x0F, 0x01, 0xEF, 0x0F, 0x01, 0xEE]);
                }
                7 => code.extend([0x0F, 0x01, 0x3B]), // INVLPG [RBX]
                8 => {
                    // MOV RAX, CR4; XOR EAX, bit; MOV CR4, RAX for PCE, PGE, UMIP and
                    // FSGSBASE
                    let bit = self.pick(&[8, 7, 11, 16]);
                    code.extend([0x0F, 0x20, 0xE0, 0x35]);
                    number(&mut code, 1 << bit);
                    code.extend([0x0F, 0x22, 0xE0]);
                }
                _ => code.extend([0x0F, 0x20, 0xD8, 0x0F, 0x22, 0xD8]), // MOV CR3
            }
        }
        code
    }

    fn base(&mut self) -> Vec<u8> {
        let mut code = Vec::new();
        let offset = self.random.next() as u32 & 0xFF8;
        load(&mut code, 0, DATA as u32 + offset);
        for _ in 0..1 + below(self.random, 3) {
            let instruction: &[u8] = self.pick(&[
                &[0x0F, 0x01, 0xF8],                   // SWAPGS
                &[0xF3, 0x48, 0x0F, 0xAE, 0xD8],       // WRGSBASE RAX
                &[0xF3, 0x48, 0x0F, 0xAE, 0xD0],       // WRFSBASE RAX
                &[0xF3, 0x48, 0x0F, 0xAE, 0xC9],       // RDGSBASE RCX
                &[0x64, 0x03, 0x04, 0x25, 8, 0, 0, 0], // ADD EAX, FS:[8]
            ]);
            code.extend(instruction);
        }
        code
    }

    /// WRMSR, and an instruction that uses one of these registers.
    fn model_register(&mut self) -> Vec<u8> {
        let mut code = Vec::new();
        let (register, value) = self.pick(&[
            (0xC000_0100, DATA + 0x100),     // IA32_FS_BASE
            (0xC000_0101, DATA + 0x200),     // IA32_GS_BASE
            (0xC000_0102, DATA + 0x300),     // IA32_KERNEL_GS_BASE
            (0xC000_0082, HANDLERS + 0x800), // IA32_LSTAR
            (0xC000_0082, HANDLERS + 0x7FC),
            (0xC000_0084, bits::IF), // IA32_FMASK
            (0xC000_0084, bits::DF),
            (0x175, KERNEL_STACK - 0x80), // IA32_SYSENTER_ESP
            (0x176, HANDLERS + 0x840),    // IA32_SYSENTER_EIP
            (0x176, HANDLERS + 0x83C),
        ]);
        load(&mut code, 1, register);
        load(&mut code, 0, value as u32);
        load(&mut code, 2, 0);
        code.extend([0x0F, 0x30]);
        match below(self.random, 6) {
            0 => code.extend([0x0F, 0x32]),       // RDMSR
            1 => code.extend([0x0F, 0x01, 0xF8]), // SWAPGS
            2 => code.extend(self.system_call()),
            3 => code.extend(self.fast_system_call()),
            4 => code.extend(self.segment()),
            _ => code.extend(self.returns()),
        }
        code
    }

    /// Another GDT or IDT, and an instruction that reads a descriptor.
    fn table(&mut self) -> Vec<u8> {
        let mut code = Vec::new();
        let (registers, modrm) = self.pick(&[(GDT_REGISTERS, 0x14), (IDT_REGISTERS, 0x1C)]);
        let image = registers + 0x10 * below(self.random, 2) as u64;
        code.extend([0x0F, 0x01, modrm, 0x25]); // LGDT or LIDT [image]
        number(&mut code, image as u32);
        match below(self.random, 5) {
            0 => code.extend([0x0F, 0x01, 0x43, 0x70]), // SGDT [RBX + 70h]
            1 => code.extend([0x31, 0xC0, 0x0F, 0x00, 0xD0]), // XOR EAX, EAX; LLDT AX
            2 => code.extend(self.far_call()),
            3 => code.extend(self.software_interrupt()),
            _ => code.extend(self.segment()),
        }
        code
    }

    /// Instructions with R16 to R31.
    fn extended(&mut self) -> Vec<u8> {
        let mut code = Vec::new();
        for _ in 0..1 + below(self.random, 3) {
            let instruction: &[u8] = self.pick(&[
                &[0xD5, 0x50, 0x01, 0xC8],             // ADD R16D, R17D
                &[0xD5, 0x4C, 0x01, 0xF8],             // ADD RAX, R31
                &[0xD5, 0x48, 0x89, 0x43, 0x70],       // MOV [RBX + 70h], R16
                &[0xD5, 0x48, 0x8B, 0x4B, 0x70],       // MOV R17, [RBX + 70h]
                &[0xD5, 0x10, 0x54, 0xD5, 0x10, 0x5D], // PUSH R20; POP R21
            ]);
            code.extend(instruction);
        }
        code
    }

    /// Store to an immediate operand of the next instruction.
    fn own_code(&mut self) -> Vec<u8> {
        // MOV [RIP + 1], AL; ADD EAX, immediate
        vec![0x88, 0x05, 1, 0, 0, 0, 0x05, 1, 2, 3, 4]
    }

    /// JMP FAR to the code behind it.
    fn far_jump(&mut self) -> Vec<u8> {
        let mut code = Vec::new();
        // LEA RAX, [RIP + len]; MOV [OWN_POINTER], EAX; JMP FAR [OWN_POINTER]
        Self::address_behind(&mut code, &[0x48, 0x8D, 0x05], 14);
        code.extend([0x89, 0x04, 0x25]);
        number(&mut code, OWN_POINTER as u32);
        code.extend([0xFF, 0x2C, 0x25]);
        number(&mut code, OWN_POINTER as u32);
        code
    }
}

impl Program {
    fn new(seed: u64) -> Self {
        let mut random = Random(seed);
        let mut items = |is_long: bool, count: usize| {
            let count = 1 + below(&mut random, count);
            let mut writer = Writer {
                random: &mut random,
                is_long,
            };
            writer.items(count)
        };
        let [main, narrow, wide, user] = [(true, 9), (false, 3), (true, 2), (false, 3)]
            .map(|(is_long, count)| items(is_long, count));
        Self {
            main,
            narrow,
            // A function that calls itself has no end.
            wide: wide
                .into_iter()
                .filter(|(name, _)| !matches!(name.as_str(), "far call" | "user"))
                .collect(),
            user,
            flags: pick(&mut random, &[0x202, 0x202, 0x3202, 0x2, 0x40202]),
            passes: pick(&mut random, &[30, 300, 1500]),
            state: random.next(),
        }
    }

    /// Code of the parts and of the handlers, and their addresses.
    fn parts(&self) -> Vec<(u64, Vec<u8>)> {
        let join = |items: &[Item], end: &[u8]| {
            let mut code: Vec<u8> = items.iter().flat_map(|(_, code)| code.clone()).collect();
            code.extend(end);
            code
        };
        vec![
            (PROGRAM, join(&self.main, &[0xCD, END])),
            (NARROW, join(&self.narrow, &[0xCB])),
            (WIDE, join(&self.wide, &[0xCB])),
            // The far CALL with REX.W enters here, with a frame of 64-bit slots.
            (WIDE + 0x800, join(&self.wide, &[0x48, 0xCB])),
            (USER, join(&self.user, &[0xCD, LEAVE])),
        ]
    }

    fn machine(&self) -> Machine {
        let mut machine = Machine::new(Mode::Long);
        randomize(&mut machine, self.state);
        for (address, code) in self.parts() {
            write(&machine, address, &code);
        }
        self.load_handlers(&machine);
        self.load_tables(&machine);
        for (address, offset, selector) in [
            (NARROW_POINTER, NARROW - NARROW_BASE, NARROW_CODE),
            (WIDE_POINTER, WIDE, KERNEL_CODE),
            (OWN_POINTER, 0, KERNEL_CODE),
        ] {
            write(&machine, address, &(offset as u32).to_le_bytes());
            write(&machine, address + 4, &selector.to_le_bytes());
        }
        write(&machine, LONG_POINTER, &(WIDE + 0x800).to_le_bytes());
        write(&machine, LONG_POINTER + 8, &KERNEL_CODE.to_le_bytes());
        write(&machine, COUNTER, &self.passes.to_le_bytes());
        write(&machine, TSS + 4, &KERNEL_STACK.to_le_bytes());
        // The I/O permission bitmap is behind the limit.
        write(&machine, TSS + 0x66, &0x68u16.to_le_bytes());
        self.set_registers(&mut machine.cpu);
        machine
    }

    /// The two descriptor tables of each kind, behind the handlers.
    fn load_tables(&self, machine: &Machine) {
        for (index, descriptor) in (1..).zip(DESCRIPTORS) {
            // The last segment has another base in the other table.
            let other = descriptor + if index == 8 { 0x100 << 16 } else { 0 };
            write(machine, GDT + 8 * index, &descriptor.to_le_bytes());
            write(machine, GDT + OTHER_TABLE + 8 * index, &other.to_le_bytes());
        }
        let mut gates = [0u8; GATES_SIZE];
        let memory = &machine.memory;
        memory.read_slice(&mut gates, GuestAddress(IDT)).unwrap();
        // INT 60h has the handler of INT 61h there.
        gates.copy_within(0x610..0x620, 0x600);
        write(machine, IDT + OTHER_TABLE, &gates);
        for (registers, table, size) in [
            (GDT_REGISTERS, GDT, GDT_SIZE),
            (IDT_REGISTERS, IDT, GATES_SIZE),
        ] {
            for other in 0..2 {
                let image = registers + 0x10 * other;
                write(machine, image, &(size as u16 - 1).to_le_bytes());
                write(
                    machine,
                    image + 2,
                    &(table + OTHER_TABLE * other).to_le_bytes(),
                );
            }
        }
    }

    fn set_registers(&self, cpu: &mut X86_64Vcpu) {
        const CR0_AM: u64 = 1 << 18;
        const CR4_PKE: u64 = 1 << 22;
        for register in 16..32 {
            cpu.set_reg(register, 0x0101_0101_0101 * u64::from(register), 8);
        }
        let sregs = &mut cpu.sregs;
        (sregs.gdt.base, sregs.gdt.limit) = (GDT, GDT_SIZE as u16 - 1);
        (sregs.idt.base, sregs.idt.limit) = (IDT, GATES_SIZE as u16 - 1);
        // Nothing reads the descriptor again.
        sregs.tr.selector = 0x48;
        (sregs.tr.base, sregs.tr.limit) = (TSS, 0x67);
        (sregs.tr.s, sregs.tr.unusable) = (false, false);
        sregs.star = 0x0023_0010 << 32;
        sregs.lstar = HANDLERS + 0x800;
        sregs.fmask = pick(&mut Random(self.state), &[bits::IF, bits::IF | bits::AC, 0]);
        sregs.sysenter_cs = KERNEL_CODE.into();
        sregs.sysenter_eip = HANDLERS + 0x840;
        sregs.sysenter_esp = KERNEL_STACK;
        sregs.cr4 |= CR4_PKE;
        if self.state >> 33 & 3 == 0 {
            sregs.cr0 |= CR0_AM;
        }
        sregs.cs = segment(KERNEL_CODE);
        sregs.ss = segment(KERNEL_DATA);
        cpu.kernel_gs_base = DATA + 0x800;
        cpu.set_apx_enabled(self.state >> 35 & 3 != 0);
        #[cfg(target_arch = "x86_64")]
        cpu.set_jit_chained_calls(self.state >> 37 & 3 != 0);
        cpu.regs.rip = HANDLERS + 7;
    }

    fn load_handlers(&self, machine: &Machine) {
        let count = |code: &mut Vec<u8>, address: u64| {
            // INC DWORD [address]
            code.extend([0xFF, 0x04, 0x25]);
            number(code, address as u32);
        };
        // An exception, and behind the count of it the end of a pass: CLTS;
        // MOV EAX, KERNEL_DATA; MOV SS, EAX; the registers; CLD
        let mut code = Vec::new();
        count(&mut code, FAULTS);
        assert_eq!(code.len(), 7);
        code.extend([0x0F, 0x06]);
        load(&mut code, 0, KERNEL_DATA.into());
        code.extend([0x8E, 0xD0]);
        for (register, value) in [(4, STACK), (3, DATA), (6, DATA + 0x100), (7, DATA + 0x400)] {
            load(&mut code, register, value as u32);
        }
        // MOV DS, EAX; PUSH flags; POPF; DEC DWORD [COUNTER]; JNZ to the program
        code.extend([0x8E, 0xD8, 0x68]);
        number(&mut code, self.flags);
        code.extend([0x9D, 0xFF, 0x0C, 0x25]);
        number(&mut code, COUNTER as u32);
        code.extend([0x0F, 0x85]);
        let next = HANDLERS + code.len() as u64 + 4;
        number(&mut code, (PROGRAM - next) as u32);
        code.push(0xF4);
        write(machine, HANDLERS, &code);

        let gate = |vector: u8, handler: u64, access: u8| {
            let selector = u64::from(KERNEL_CODE);
            let gate = handler & 0xFFFF | selector << 16 | u64::from(access) << 40;
            let address = IDT + 16 * u64::from(vector);
            write(machine, address, &gate.to_le_bytes());
            write(machine, address + 8, &[0; 8]);
        };
        for vector in 0..32 {
            gate(vector, HANDLERS, 0x8E);
        }
        gate(END, HANDLERS + 7, 0xEE);

        // MOV RSP, [RETURN_STACK]; JMP [RETURN]
        let mut code = vec![0x48, 0x8B, 0x24, 0x25];
        number(&mut code, RETURN_STACK as u32);
        code.extend([0xFF, 0x24, 0x25]);
        number(&mut code, RETURN as u32);
        write(machine, HANDLERS + 0x700, &code);
        gate(LEAVE, HANDLERS + 0x700, 0xEE);

        let mut address = HANDLERS + 0x100;
        let mut handler = |vector: u8, access: u8, leave: &[u8]| {
            let mut code = Vec::new();
            count(&mut code, EVENTS + 4 * u64::from(vector & 7));
            code.extend(leave);
            write(machine, address, &code);
            gate(vector, address, access);
            address += 0x40;
        };
        for (vector, access, leave) in GATES {
            handler(vector, access, leave);
        }
        for vector in [1, 3] {
            handler(vector, 0xEE, &[0x48, 0xCF]);
        }
        for vector in [2, INTERRUPT, PRIVATE] {
            handler(vector, 0x8E, &[0x48, 0xCF]);
        }

        // SYSCALL: TEST AL, 1; JNZ to a return at CPL 0; TEST AL, 2; JZ over STI;
        // STI; SYSRETQ; PUSH R11; POPFQ; JMP RCX
        let code = [
            0xA8, 1, 0x75, 8, 0xA8, 2, 0x74, 1, 0xFB, 0x48, 0x0F, 0x07, 0x41, 0x53, 0x9D, 0xFF,
            0xE1,
        ];
        write(machine, HANDLERS + 0x800, &code);
        // SYSENTER: STI; SYSEXITQ
        write(machine, HANDLERS + 0x840, &[0xFB, 0x48, 0x0F, 0x35]);
        // Other entries of both, which WRMSR selects: NOP; NOP; STI; NOP
        for address in [HANDLERS + 0x7FC, HANDLERS + 0x83C] {
            write(machine, address, &[0x90, 0x90, 0xFB, 0x90]);
        }
    }
}

fn write(machine: &Machine, address: u64, bytes: &[u8]) {
    let memory = &machine.memory;
    memory.write_slice(bytes, GuestAddress(address)).unwrap();
}

fn segment(selector: u16) -> Segment {
    let raw = DESCRIPTORS[usize::from(selector >> 3) - 1];
    let has = |bit: u32| raw >> bit & 1 != 0;
    Segment {
        base: 0,
        limit: u32::MAX,
        selector,
        type_: (raw >> 40 & 0xF) as u8,
        present: true,
        dpl: 0,
        db: has(54),
        s: true,
        l: has(53),
        g: true,
        avl: false,
        unusable: false,
    }
}

/// A machine and what its owner has seen of the ports.
struct Side {
    machine: Machine,
    transfers: u64,
    sum: u64,
}

impl Side {
    fn new(program: &Program) -> Self {
        Self {
            machine: program.machine(),
            transfers: 0,
            sum: 0,
        }
    }

    fn cpu(&self) -> &X86_64Vcpu {
        &self.machine.cpu
    }

    /// Number of exceptions.
    fn faults(&self) -> u64 {
        let count: u32 = self.machine.memory.read_obj(GuestAddress(FAULTS)).unwrap();
        count.into()
    }

    fn place(&self) -> (u64, u16, u64) {
        let cpu = self.cpu();
        (cpu.regs.rip, cpu.sregs.cs.selector, self.transfers)
    }

    /// Transfer the bytes of `exit`, which depend on the number of the transfer.
    fn serve(&mut self, exit: VcpuExit) -> Result<(), String> {
        let cpu = &mut self.machine.cpu;
        let count = self.transfers as u8;
        let input = |len: usize| -> Vec<u8> {
            (0..len as u8)
                .map(|byte| (count.wrapping_mul(13) ^ 0x5A).wrapping_add(byte))
                .collect()
        };
        let (port, bytes) = match exit {
            VcpuExit::Hlt => return Ok(()),
            VcpuExit::IoOut { port, data } => {
                cpu.complete_io_out().map_err(|error| error.to_string())?;
                (port, data.to_vec())
            }
            VcpuExit::IoIn { port, size } => {
                let bytes = input(size.into());
                cpu.complete_io_in(&bytes);
                (port, bytes)
            }
            VcpuExit::IoInString { port, size, count } => {
                let bytes = input(usize::from(size) * count as usize);
                cpu.complete_io_in(&bytes);
                (port, bytes)
            }
            exit => return Err(format!("unexpected exit {exit:?}")),
        };
        self.transfers += 1;
        for byte in port.to_le_bytes().into_iter().chain(bytes) {
            self.sum = self.sum.wrapping_mul(31).wrapping_add(byte.into());
        }
        Ok(())
    }

    /// Execute up to `budget` instructions, or up to an exit.
    fn run_budget(&mut self, budget: u64) -> Result<(), String> {
        let cpu = &mut self.machine.cpu;
        let before = cpu.insn_count;
        let run = cpu.run_retirement_budget_inner(budget);
        let run = run.map_err(|error| format!("{error:?}"))?;
        let retired = cpu.insn_count - before;
        assert!(retired <= budget, "{retired} instead of {budget}");
        assert_eq!(retired, run.retired, "{:?}", run.stop);
        match run.stop {
            RetirementStop::Fault(error) => Err(format!("{error:?}")),
            RetirementStop::Exit(exit) => self.serve(exit),
            RetirementStop::BudgetExhausted | RetirementStop::StateChange => Ok(()),
        }
    }
}

fn compare(native: &Side, direct: &Side) -> Vec<String> {
    const MEMORY: [(u64, usize); 6] = [
        (GDT, 0x3100),
        (PROGRAM, 0x5000),
        (DATA, 0x1000),
        (KERNEL_STACK - 0x200, 0x200),
        (STACK - 0x200, 0x200),
        (USER_STACK - 0x100, 0x100),
    ];
    let mut found = differences(&native.machine, &direct.machine, 0, &MEMORY);
    let system = |side: &Side| {
        let cpu = side.cpu();
        [
            ("retired", cpu.insn_count),
            ("transfers", side.transfers),
            ("bytes", side.sum),
            ("CS", cpu.sregs.cs.selector.into()),
            ("CR8", cpu.sregs.cr8),
            ("PKRU", cpu.pkru.into()),
            ("blocked NMIs", cpu.nmi_blocked.into()),
            ("halted", cpu.halted.into()),
        ]
    };
    for ((name, native), (_, direct)) in system(native).into_iter().zip(system(direct)) {
        if native != direct {
            found.push(format!(
                "{name}: native={native:#x} interpreter={direct:#x}"
            ));
        }
    }
    let [native, direct] = [native, direct].map(|side| &side.cpu().sregs);
    if native != direct {
        found.push(format!("system registers: {native:x?}\n{direct:x?}"));
    }
    found
}

/// Bring the interpreter to the place of native code. `stops` tells whether
/// native code had to stop in between.
fn follow(
    direct: &mut Side,
    native: &Side,
    stops: impl Fn(&X86_64Vcpu) -> bool,
) -> Result<(), String> {
    let mut attempts = 0;
    let mut is_first = true;
    let is_behind = |direct: &Side| {
        direct.cpu().insn_count < native.cpu().insn_count || direct.transfers < native.transfers
    };
    while is_behind(direct) || direct.place() != native.place() && attempts < 4 {
        if !is_behind(direct) {
            // Only the delivery of an exception does not retire.
            attempts += 1;
        } else if !is_first && stops(direct.cpu()) {
            return Err(format!(
                "native code has passed {:x?} at instruction {}",
                direct.place(),
                direct.cpu().insn_count
            ));
        }
        is_first = false;
        direct.run_budget(1)?;
    }
    Ok(())
}

/// Execute some instructions in one of the ways of the run loop.
fn run_slice(native: &mut Side, random: &mut Random) -> Result<(), String> {
    let budget = pick(random, &[1, 1, 2, 3, 7, 40, 400, 4000]);
    let cpu = &mut native.machine.cpu;
    match below(random, 8) {
        0..=2 => return native.run_budget(budget),
        3 => {
            let before = cpu.insn_count;
            let exit = cpu.step_insns(budget, None, &mut 0);
            let retired = cpu.insn_count - before;
            assert!(retired <= budget, "{retired} instead of {budget}");
            return match exit {
                Ok(Some(exit)) => native.serve(exit),
                Ok(None) => Ok(()),
                Err(error) => Err(format!("{error:?}")),
            };
        }
        _ if cpu.interrupt_inhibit => return native.run_budget(1),
        _ => {}
    }
    cpu.drain_smc();
    let key = cpu.jit_cache_key(cpu.regs.rip);
    if !cpu.jit_cache.contains_key(&key) && below(random, 2) == 0 {
        let region = cpu
            .jit_unwritten_translation(key, true)
            .or_else(|| cpu.jit_match_translation(key, true))
            .or_else(|| cpu.jit_compile_hot_translation(key, true));
        #[cfg(target_arch = "x86_64")]
        if let Some(region) = &region {
            cpu.jit_insert_continuations(region, key.1);
        }
        cpu.jit_cache.insert(key, region);
    }
    let region = cpu.jit_cache.get(&key).cloned().flatten();
    let region = region.filter(|region| cpu.jit_source_pages_accessible(region));
    let may_continue = region.and_then(|region| {
        let hops = pick(random, &[1, 2, 128]);
        run_regions(cpu, &region, hops, budget)
    });
    if let Some(exit) = cpu.jit_callout_exit.take() {
        return native.serve(exit);
    }
    if may_continue == Some(true) && !repeats_native_code() {
        return Ok(());
    }
    native.run_budget(1)
}

/// Wait for the first instruction in front of which the CPU takes an interrupt. A
/// program with IF clear has none.
fn run_to_window(native: &mut Side) -> Result<(), String> {
    const LIMIT: u64 = 20_000;
    native.machine.cpu.request_interrupt_window(true);
    let start = native.cpu().insn_count;
    let mut result = Ok(());
    while result.is_ok()
        && native.cpu().irq_window_requested
        && !native.cpu().halted
        && native.cpu().insn_count < start + LIMIT
    {
        let exit = native.machine.cpu.run();
        result = match exit {
            Ok(exit) => native.serve(exit),
            Err(error) => Err(format!("{error:?}")),
        };
    }
    native.machine.cpu.request_interrupt_window(false);
    result
}

#[derive(Default)]
struct Outcome {
    retired: u64,
    native: u64,
    faults: u64,
    transfers: u64,
    interrupts: u64,
}

fn check(program: &Program) -> Result<Outcome, Vec<String>> {
    let mut native = Side::new(program);
    let mut direct = Side::new(program);
    direct.machine.cpu.jit_disabled_by_embedder = true;
    let mut random = Random(program.state.rotate_left(17) | 1);
    let mut outcome = Outcome::default();
    for _ in 0..SLICES {
        if native.cpu().halted {
            break;
        }
        let cpu = &mut native.machine.cpu;
        match below(&mut random, 60) {
            0 => cpu.mmu.flush_tlb(),
            1 => cpu.kick.raise(kick_bits::TLB | kick_bits::SMC),
            _ => {}
        }
        let start = (native.place(), native.cpu().insn_count);
        let interpreted = native.cpu().interpreted;
        let waits = below(&mut random, 5) == 0;
        let result = if waits {
            run_to_window(&mut native)
        } else {
            run_slice(&mut native, &mut random)
        };
        let followed = follow(&mut direct, &native, |cpu| {
            waits && cpu.can_inject_interrupt()
        });
        // Both fail to deliver an exception. The attempt ends an interrupt shadow.
        let both_fail = result.is_err() && direct.run_budget(1).is_err();
        let mut found = compare(&native, &direct);
        if both_fail && found.is_empty() {
            break;
        }
        found.extend(result.err());
        found.extend(followed.err());
        if !found.is_empty() {
            found.push(format!(
                "slice from {start:x?} to {:x?}, waits={waits}",
                (native.place(), native.cpu().insn_count)
            ));
            return Err(found);
        }
        if !waits {
            // An AArch64 host runs no native code while there is a request.
            let retired = native.cpu().insn_count - start.1;
            let interpreted = native.cpu().interpreted - interpreted;
            outcome.retired += retired;
            outcome.native += retired.saturating_sub(interpreted);
        }
        let is_nmi = below(&mut random, 40) == 0 && !native.cpu().nmi_blocked;
        let is_interrupt = native.cpu().can_inject_interrupt()
            && (waits || below(&mut random, 12) == 0)
            && !native.cpu().halted;
        if is_nmi && !native.cpu().interrupt_inhibit || is_interrupt {
            outcome.interrupts += 1;
            for side in [&mut native, &mut direct] {
                let cpu = &mut side.machine.cpu;
                cpu.materialize_flags();
                let accepted = if is_interrupt {
                    cpu.inject_interrupt(INTERRUPT)
                } else {
                    cpu.inject_nmi()
                };
                assert!(accepted.unwrap());
            }
        }
    }
    outcome.faults = native.faults();
    outcome.transfers = native.transfers;
    Ok(outcome)
}

/// Remove items as long as the machines still disagree.
fn minimize(program: &Program, mut message: Vec<String>) -> (Program, Vec<String>) {
    let mut program = program.clone();
    for _ in 0..2 {
        for part in 0..4 {
            let mut index = 0;
            loop {
                let mut shorter = program.clone();
                let items = match part {
                    0 => &mut shorter.main,
                    1 => &mut shorter.narrow,
                    2 => &mut shorter.wide,
                    _ => &mut shorter.user,
                };
                if index >= items.len() {
                    break;
                }
                items.remove(index);
                if let Err(found) = check(&shorter) {
                    (program, message) = (shorter, found);
                } else {
                    index += 1;
                }
            }
        }
    }
    (program, message)
}

/// The load of a segment register changes no base but its own. SWAPGS, WRMSR and
/// WRFSBASE have changed those of FS and GS in native code before.
#[test]
fn segment_loads_keep_the_bases_of_other_segments() {
    let item = |code: &[u8]| ("bases".to_string(), code.to_vec());
    // SWAPGS; LEA RAX, [RBX + R8]; WRFSBASE RAX; ADD R8, 8
    let bases = [
        0x0F, 0x01, 0xF8, 0x4A, 0x8D, 0x04, 0x03, 0xF3, 0x48, 0x0F, 0xAE, 0xD0, 0x49, 0x83, 0xC0, 8,
    ];
    // MOV EAX, KERNEL_DATA and the load of ES, SS, DS, FS and GS; MOV ES, [RBX];
    // LFS EDX, [RBX]; LLDT AX with a selector of 0
    let load = [0xB8, KERNEL_DATA as u8, 0, 0, 0];
    let loads: [&[u8]; 8] = [
        &[0x8E, 0xC0],
        &[0x8E, 0xD0],
        &[0x8E, 0xD8],
        &[0x8E, 0xE0],
        &[0x8E, 0xE8],
        &[0x8E, 0x03],
        &[0x0F, 0xB4, 0x13],
        &[0x31, 0xC0, 0x0F, 0x00, 0xD0],
    ];
    for instruction in loads {
        // Reads through both bases follow.
        let reads = [
            0x64, 0x03, 0x34, 0x25, 8, 0, 0, 0, 0x65, 0x03, 0x34, 0x25, 8, 0, 0, 0,
        ];
        let mut program = Program::new(1);
        program.main = vec![item(&[&bases, &load[..], instruction, &reads].concat())];
        (program.flags, program.passes, program.state) = (0x202, 3000, 1 << 35 | 1 << 37);
        let mut sides = [Side::new(&program), Side::new(&program)];
        sides[1].machine.cpu.jit_disabled_by_embedder = true;
        for side in &mut sides {
            write(&side.machine, DATA, &[0; 8]);
            side.machine.cpu.regs.r8 = 0;
            while !side.cpu().halted {
                side.run_budget(100_000).unwrap();
            }
        }
        let [native, direct] = &sides;
        let found = compare(native, direct);
        assert!(found.is_empty(), "{instruction:02x?}: {found:#?}");
        assert_eq!(native.faults(), 0, "{instruction:02x?}");
        let (interpreted, retired) = (native.cpu().interpreted, native.cpu().insn_count);
        // Native code on x86-64 hosts stops behind a load of SS.
        assert!(
            interpreted < retired * 2 / 3 || repeats_native_code(),
            "{instruction:02x?}: {interpreted} of {retired}"
        );
    }
}

#[test]
fn system_instructions_in_every_order_match_the_interpreter() {
    let seed = setting("RAX_SEQUENCE_SEED", SEED);
    let count = setting("RAX_SEQUENCE_COUNT", PROGRAMS);
    let first = setting("RAX_SEQUENCE_FIRST", 0);
    let mut total = Outcome::default();
    let mut failures = Vec::new();
    for index in first..first + count {
        let program = Program::new(Random(seed ^ index.rotate_left(32)).next());
        match check(&program) {
            Ok(outcome) => {
                total.retired += outcome.retired;
                total.native += outcome.native;
                total.faults += outcome.faults;
                total.transfers += outcome.transfers;
                total.interrupts += outcome.interrupts;
            }
            Err(found) => {
                let (shorter, message) = minimize(&program, found.clone());
                failures.push(format!(
                    "program={index} {found:#?}\nshortest: {shorter:02x?}\n{message:#?}"
                ));
                if failures.len() >= 3 {
                    break;
                }
            }
        }
    }
    let Outcome {
        retired,
        native,
        faults,
        transfers,
        interrupts,
    } = total;
    println!(
        "[system-sequences] seed={seed} programs={count} retired={retired} native={native} \
         faults={faults} transfers={transfers} interrupts={interrupts}"
    );
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
    if count < 20 {
        // Some programs, not a sample of them.
        return;
    }
    assert!(
        native > retired / 4 || repeats_native_code(),
        "too little native code: {native} of {retired}"
    );
    assert!(faults > count && transfers > count && interrupts > count);
}
