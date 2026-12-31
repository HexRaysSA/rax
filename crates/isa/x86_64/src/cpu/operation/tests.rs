//! Comparison of the operations with the interpreter.

use std::sync::Arc;

use rax_state::snapshot::Segment;
use rax_state::x86_64::{Registers, SystemRegisters};
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::Operation;
use crate::cpu::{FpuState, MAX_INSN_LEN, X86_64Vcpu};

const MEMORY_SIZE: usize = 0x1_0000;
const GDT: u64 = 0x1000;
const IDT: u64 = 0x2000;
const TSS: u64 = 0x3000;
/// The registers point to this data.
const DATA: u64 = 0x4000;
const DATA_SIZE: usize = 0x2000;
const STACK: u64 = 0x7000;
const CODE: u64 = 0x8000;
/// Where the gate of each vector leads, 16 bytes apart.
const HANDLERS: u64 = 0x9000;

const CODE_SELECTOR: u16 = 0x08;
const DATA_SELECTOR: u16 = 0x10;
const TASK_SELECTOR: u16 = 0x18;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Long,
    Protected32,
    Protected16,
    Real,
    Virtual8086,
}

const MODES: [Mode; 5] = [
    Mode::Long,
    Mode::Protected32,
    Mode::Protected16,
    Mode::Real,
    Mode::Virtual8086,
];

/// Everything that an instruction can change.
#[derive(PartialEq)]
struct State {
    /// The result and all registers. The text also compares values that are
    /// not a number.
    cpu: String,
    memory: Vec<u8>,
}

struct Machine {
    mode: Mode,
    memory: Arc<GuestMemoryMmap>,
    cpu: X86_64Vcpu,
    /// Contents of the memory in front of each instruction.
    image: Vec<u8>,
    /// Value of the first register, and how far apart the others are.
    registers: (u64, u64),
}

/// Every register points to other data.
const POINTERS: (u64, u64) = (DATA, 0x100);

fn descriptor(kind: u64, attributes: u64) -> u64 {
    0xFFFF | kind << 40 | 0xF << 48 | attributes << 52
}

/// Memory with descriptor tables and an exception handler for each vector.
fn image(mode: Mode) -> Vec<u8> {
    let mut image = vec![0; MEMORY_SIZE];
    let mut write = |address: u64, bytes: &[u8]| {
        let start = address as usize;
        image[start..start + bytes.len()].copy_from_slice(bytes);
    };
    let code = match mode {
        Mode::Long => 0xA,
        Mode::Protected16 => 0x8,
        _ => 0xC,
    };
    let system = |kind: u64| 0x67 | TSS << 16 | kind << 40;
    // An available TSS and an LDT follow the code and data segments.
    let table = [
        0,
        descriptor(0x9A, code),
        descriptor(0x92, 0xC),
        system(0x89),
        0,
        system(0x82),
        0,
    ];
    for (address, entry) in (GDT..).step_by(8).zip(table) {
        write(address, &entry.to_le_bytes());
    }
    for vector in 0..256 {
        let handler = HANDLERS + vector * 16;
        let gate = handler | u64::from(CODE_SELECTOR) << 16 | 0x8E << 40;
        match mode {
            Mode::Long => write(IDT + vector * 16, &gate.to_le_bytes()),
            Mode::Real => write(IDT + vector * 4, &((handler as u32) << 12).to_le_bytes()),
            _ => write(IDT + vector * 8, &gate.to_le_bytes()),
        }
    }
    let data: Vec<u8> = (0..DATA_SIZE)
        .map(|index| (index * 37 + 11) as u8)
        .collect();
    write(DATA, &data);
    image
}

impl Machine {
    fn new(mode: Mode) -> Self {
        let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), MEMORY_SIZE)]).unwrap();
        let memory = Arc::new(memory);
        let mut cpu = X86_64Vcpu::new(0, memory.clone());
        cpu.set_apx_enabled(true);
        Self {
            mode,
            memory,
            cpu,
            image: image(mode),
            registers: POINTERS,
        }
    }

    /// Put the CPU and the memory in front of `instruction`.
    fn reset(&mut self, instruction: &[u8]) {
        self.memory
            .write_slice(&self.image, GuestAddress(0))
            .unwrap();
        self.memory
            .write_slice(instruction, GuestAddress(CODE))
            .unwrap();
        let cpu = &mut self.cpu;
        cpu.regs = Registers {
            rflags: 0x202,
            ..Registers::default()
        };
        let (first, distance) = self.registers;
        for register in 0..32 {
            cpu.set_reg(register, first + distance * u64::from(register), 8);
        }
        cpu.regs.rsp = STACK;
        cpu.regs.rip = CODE;
        cpu.clear_lazy_flags();
        cpu.fpu = FpuState::default();
        cpu.mxcsr = 0x1F80;
        cpu.xcr0 = 7;
        cpu.pkru = 0;
        cpu.tsc_aux = 5;
        cpu.insn_count = 0;
        cpu.interrupt_inhibit = false;
        cpu.sregs = system_registers(self.mode);
        if self.mode == Mode::Virtual8086 {
            cpu.regs.rflags |= 1 << 17 | 3 << 12;
        }
        // The owner of the CPU completes an input.
        cpu.io_pending = None;
        cpu.mmu.flush_tlb();
    }

    /// The operation of `instruction` and its length.
    fn decode(&self, instruction: &[u8]) -> Option<(Operation, u64)> {
        let mut window = [0; MAX_INSN_LEN];
        window[..instruction.len()].copy_from_slice(instruction);
        let entry = self.cpu.decode_ahead(CODE, &window)?;
        Operation::decode(&self.cpu, &entry)
    }

    fn state(&mut self, operation: &Operation, result: String) -> State {
        let cpu = &mut self.cpu;
        cpu.materialize_flags();
        // These values depend on the time of the host.
        match *operation {
            Operation::ReadTimeStamp { .. } | Operation::ReadPerformanceCounter => {
                (cpu.regs.rax, cpu.regs.rdx) = (0, 0);
            }
            Operation::ReadRandom { register, .. } => cpu.set_reg(register, 0, 8),
            _ => {}
        }
        let mut memory = vec![0; MEMORY_SIZE];
        self.memory
            .read_slice(&mut memory, GuestAddress(0))
            .unwrap();
        let system = [
            cpu.xcr0,
            cpu.kernel_gs_base,
            u64::from(cpu.tsc_aux),
            u64::from(cpu.mxcsr),
            u64::from(cpu.pkru),
            u64::from(cpu.interrupt_inhibit),
            cpu.insn_count,
        ];
        let registers = (&cpu.regs, &cpu.sregs, &cpu.fpu);
        State {
            cpu: format!("{result} {system:x?} {registers:x?}"),
            memory,
        }
    }

    /// Run `instruction` as an operation and through the decoder of the
    /// interpreter. Returns whether it is an operation.
    fn compare(&mut self, instruction: &[u8]) -> bool {
        self.reset(instruction);
        let Some((operation, length)) = self.decode(instruction) else {
            return false;
        };
        let result = format!("{:?}", self.cpu.step_operation(&operation, length));
        let actual = self.state(&operation, result);

        self.reset(instruction);
        let result = format!("{:?}", self.cpu.step());
        let expected = self.state(&operation, result);
        assert!(
            actual == expected,
            "{:?} {instruction:02x?} {operation:?}\n{}\nexpected\n{}",
            self.mode,
            actual.cpu,
            expected.cpu,
        );
        true
    }
}

fn system_registers(mode: Mode) -> SystemRegisters {
    let is_virtual = mode == Mode::Virtual8086;
    let data = Segment {
        limit: 0xF_FFFF,
        selector: if is_virtual { 0 } else { DATA_SELECTOR },
        type_: 3,
        present: true,
        s: true,
        dpl: if is_virtual { 3 } else { 0 },
        db: mode == Mode::Protected32,
        ..Default::default()
    };
    let mut sregs = SystemRegisters {
        cs: Segment {
            selector: if is_virtual { 0 } else { CODE_SELECTOR },
            type_: 11,
            l: mode == Mode::Long,
            ..data.clone()
        },
        ds: data.clone(),
        es: data.clone(),
        fs: Segment {
            base: 0x100,
            ..data.clone()
        },
        gs: data.clone(),
        ss: data,
        tr: Segment {
            base: TSS,
            limit: 0x67,
            selector: TASK_SELECTOR,
            type_: 11,
            present: true,
            ..Default::default()
        },
        cr0: if mode == Mode::Real { 0x32 } else { 0x33 },
        // OSFXSR, OSXMMEXCPT, FSGSBASE and OSXSAVE
        cr4: 1 << 9 | 1 << 10 | 1 << 16 | 1 << 18,
        efer: if mode == Mode::Long { 0x501 } else { 1 },
        star: 0x0008_0008 << 32,
        lstar: HANDLERS,
        sysenter_cs: CODE_SELECTOR.into(),
        sysenter_eip: HANDLERS,
        sysenter_esp: STACK,
        ..SystemRegisters::default()
    };
    (sregs.gdt.base, sregs.gdt.limit) = (GDT, 0x37);
    (sregs.idt.base, sregs.idt.limit) = (IDT, 0xFFF);
    sregs
}

const PREFIXES: [&[u8]; 8] = [
    &[],
    &[0x66],
    &[0x67],
    &[0x64],
    &[0xF2],
    &[0xF3],
    &[0x48],
    &[0x66, 0x41],
];
/// ModRM bytes of the memory operands (RBX) and disp8(RBP), and of registers.
const FORMS: [u8; 5] = [0x03, 0x45, 0xC0, 0xC1, 0xC6];

/// Everything in front of the opcodes of one map.
fn heads(mode: Mode, is_two_byte: bool) -> Vec<Vec<u8>> {
    let mut heads: Vec<_> = PREFIXES
        .iter()
        .filter(|prefix| mode == Mode::Long || !prefix.iter().any(|byte| byte & 0xF0 == 0x40))
        .map(|prefix| [prefix, &[0x0F][..usize::from(is_two_byte)]].concat())
        .collect();
    if mode == Mode::Long {
        // REX2 with W, R4, B4 and B3 selects the map with its highest bit.
        heads.push(vec![0xD5, 0x59 | u8::from(is_two_byte) << 7]);
    }
    heads
}

/// Compare the forms of each opcode of a map. Returns the opcodes that have an
/// operation.
fn compare_map(machine: &mut Machine, is_two_byte: bool) -> Vec<u8> {
    let heads = heads(machine.mode, is_two_byte);
    let machine_is_long = machine.mode == Mode::Long;
    let mut compare_opcode = |opcode: u8| {
        let mut is_operation = false;
        for head in &heads {
            for (group, form) in (0..8).flat_map(|group| FORMS.map(|form| (group, form))) {
                let start = [opcode, form | group << 3];
                let operands = [0x10, 0x00, 0x08, 0x00, 0x00, 0x00];
                is_operation |= machine.compare(&[head, &start[..], &operands].concat());
            }
        }
        is_operation
    };
    // Prefixes and the escape to the other map stand for another opcode.
    let is_prefix = |opcode| match opcode {
        0x0F | 0x26 | 0x2E | 0x36 | 0x3E | 0x64..=0x67 | 0xF0 | 0xF2 | 0xF3 => !is_two_byte,
        0x40..=0x4F | 0x62 | 0xC4 | 0xC5 | 0xD5 => !is_two_byte && machine_is_long,
        _ => false,
    };
    (0..=u8::MAX)
        .filter(|&opcode| !is_prefix(opcode) && compare_opcode(opcode))
        .collect()
}

#[test]
fn operations_have_the_results_of_the_interpreter() {
    const COMMON: [u8; 27] = [
        0x6C, 0x6D, 0x6E, 0x6F, 0x8E, 0xC8, 0xCA, 0xCB, 0xCC, 0xCD, 0xCF, 0xD8, 0xD9, 0xDA, 0xDB,
        0xDC, 0xDD, 0xDE, 0xDF, 0xE4, 0xE5, 0xE6, 0xE7, 0xEC, 0xED, 0xEE, 0xEF,
    ];
    const LEGACY: [u8; 9] = [0x07, 0x17, 0x1F, 0x62, 0x9A, 0xC4, 0xC5, 0xCE, 0xEA];
    const TWO_BYTE: [u8; 24] = [
        0x01, 0x05, 0x06, 0x07, 0x08, 0x09, 0x20, 0x21, 0x22, 0x23, 0x30, 0x31, 0x32, 0x33, 0x34,
        0x35, 0xA1, 0xA2, 0xA9, 0xAE, 0xB2, 0xB4, 0xB5, 0xC7,
    ];
    for mode in MODES {
        let mut machine = Machine::new(mode);
        let is_protected = matches!(mode, Mode::Protected32 | Mode::Protected16);

        let mut one_byte = [&COMMON[..], &[0xF1, 0xFF]].concat();
        if mode != Mode::Long {
            one_byte.extend(LEGACY);
        }
        if is_protected {
            one_byte.push(0x63);
        }
        one_byte.sort();
        assert_eq!(compare_map(&mut machine, false), one_byte, "{mode:?}");

        let mut two_byte = TWO_BYTE.to_vec();
        if is_protected || mode == Mode::Long {
            two_byte.extend([0x00, 0x02, 0x03]);
        }
        two_byte.sort();
        assert_eq!(compare_map(&mut machine, true), two_byte, "{mode:?}");

        // XGETBV, XSETBV and the waits accept only small values.
        for value in [0, 1, 7] {
            machine.registers = (value, 0);
            assert_eq!(compare_map(&mut machine, true), two_byte, "{mode:?}");
        }
        machine.registers = POINTERS;

        // INVPCID, which ignores F2.
        for prefixes in [&[0x66][..], &[0x66, 0xF2]] {
            let instruction = [prefixes, &[0x0F, 0x38, 0x82, 0x03]].concat();
            assert!(machine.compare(&instruction), "{mode:?} {prefixes:02x?}");
        }
    }
}

#[test]
fn operations_have_the_operands_of_apx() {
    let mut machine = Machine::new(Mode::Long);
    // INVPCID R17, [R19] with an EVEX prefix, and MOV CR3, R17.
    let instructions: [&[u8]; 2] = [
        &[0x62, 0xEC, 0x7E, 0x08, 0xF2, 0x0B],
        &[0xD5, 0x90, 0x22, 0xD9],
    ];
    for instruction in instructions {
        assert!(machine.compare(instruction), "{instruction:02x?}");
    }
    // Without APX they are undefined.
    machine.cpu.set_apx_enabled(false);
    for instruction in instructions {
        assert!(!machine.compare(instruction), "{instruction:02x?}");
    }
}

#[test]
fn undefined_instructions_are_no_operations() {
    let mut machine = Machine::new(Mode::Long);
    let instructions: [&[u8]; 10] = [
        // LOCK
        &[0xF0, 0x0F, 0xA2],
        // MOV to CS and to CR1
        &[0x8E, 0xC8],
        &[0x0F, 0x22, 0xC8],
        // POP ES, INTO and the far pointers of 32-bit code
        &[0x07],
        &[0xCE],
        &[0x9A, 0, 0, 0, 0, 8, 0],
        // XSUSLDTRK and SETSSBSY instead of SERIALIZE
        &[0xF2, 0x0F, 0x01, 0xE8],
        &[0xF3, 0x0F, 0x01, 0xE8],
        // PTWRITE and SENDUIPI
        &[0xF3, 0x0F, 0xAE, 0x23],
        &[0xF3, 0x0F, 0xC7, 0xF1],
    ];
    for instruction in instructions {
        assert!(!machine.compare(instruction), "{instruction:02x?}");
    }
    let mut machine = Machine::new(Mode::Real);
    // SLDT, LAR and ARPL
    for instruction in [&[0x0F, 0x00, 0xC0][..], &[0x0F, 0x02, 0xC0], &[0x63, 0xC0]] {
        assert!(!machine.compare(instruction), "{instruction:02x?}");
    }
}
