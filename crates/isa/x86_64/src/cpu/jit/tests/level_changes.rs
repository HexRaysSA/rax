//! A 64-bit program and a 64-bit kernel that take turns with SYSCALL and SYSRET
//! or IRETQ.
//!
//! Native code changes the privilege level by itself. In one pass, or in every
//! pass, the kernel does something else in front of its return: it asks for
//! flags or an address that need an exception, for other segments, or for other
//! descriptors, or it changes a register of the CPU that the return or the next
//! system call uses. All of that has to end like in the interpreter.

use rax_contracts::{RetirementStop, VCpu};

use super::batches::repeats_native_code;
use super::census::differential::{Random, differences};
use super::census::machine::Machine;
use super::mode_changes::{
    DESCRIPTORS, GDT, IDT, KERNEL, KERNEL_CODE, KERNEL_DATA, NARROW_PROGRAM_CODE, PASSES, POINTER,
    PROGRAM, PROGRAM_CODE, PROGRAM_DATA, PROGRAM_STACK, kernel_machine, run_to_halt, segment,
    write,
};
use crate::flags::bits;

/// Another entry of the kernel, which counts 1000 more.
const SECOND_ENTRY: u64 = KERNEL + 0x400;
/// Offset of SYSCALL in [`Case::program`].
const SYSCALL_OFFSET: u32 = 8;
/// Handler of all exceptions.
const HALT: u64 = KERNEL + 0x800;
/// Handlers of [`OUTER_VECTOR`] and [`INNER_VECTOR`].
const OUTER: u64 = KERNEL + 0x820;
const INNER: u64 = KERNEL + 0x840;
const OUTER_VECTOR: u8 = 0x61;
const INNER_VECTOR: u8 = 0x62;
/// Another descriptor table.
const SECOND_GDT: u64 = GDT + 0x800;
/// Operand of LGDT for it.
const SECOND_TABLE_POINTER: u64 = POINTER + 0x40;

/// Everything that the programs and the kernel write.
const MEMORY: [(u64, usize); 5] = [
    (GDT, 0x1000),
    (POINTER, 0x80),
    (PROGRAM, 0x1C00),
    (0x30_0000 - 0x100, 0x100),
    (PROGRAM_STACK - 0x100, 0x1200),
];

// Model-specific registers.
const EFER: u32 = 0xC000_0080;
const STAR: u32 = 0xC000_0081;
const LSTAR: u32 = 0xC000_0082;
const FMASK: u32 = 0xC000_0084;
const KERNEL_GS_BASE: u32 = 0xC000_0102;

/// Instruction with which the kernel returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Return {
    Sysret,
    Iretq,
}

/// Something that the kernel does in front of its return.
///
/// RCX has the address of the program and R11 its flags. RBX has its stack
/// pointer, R12 its SS and R13 its CS for IRETQ. An event can write RAX, RDX and
/// R14, too.
struct Event {
    name: &'static str,
    code: Vec<u8>,
    /// Whether SYSRET and IRETQ stay in native code if the event comes in every
    /// pass.
    is_native: [bool; 2],
}

fn event(name: &'static str, parts: &[&[u8]], is_native: [bool; 2]) -> Event {
    Event {
        name,
        code: parts.concat(),
        is_native,
    }
}

/// OR R11, `flags`
fn set_flags(flags: u64) -> Vec<u8> {
    [&[0x49, 0x81, 0xCB][..], &(flags as u32).to_le_bytes()].concat()
}

/// PUSHFQ; OR QWORD [RSP], `flags`; POPFQ
fn set_own_flags(flags: u64) -> Vec<u8> {
    let flags = (flags as u32).to_le_bytes();
    [&[0x9C, 0x48, 0x81, 0x0C, 0x24][..], &flags, &[0x9D]].concat()
}

/// WRMSR that keeps RCX.
fn write_msr(register: u32, value: u64) -> Vec<u8> {
    let [low, high] = [value as u32, (value >> 32) as u32].map(u32::to_le_bytes);
    [
        &[0x51, 0xB9][..], // PUSH RCX; MOV ECX, register
        &register.to_le_bytes(),
        &[0xB8],
        &low,
        &[0xBA],
        &high,
        &[0x0F, 0x30, 0x59], // WRMSR; POP RCX
    ]
    .concat()
}

/// MOV BYTE [`address`], `value`
fn store(address: u64, value: u8) -> Vec<u8> {
    let address = (address as u32).to_le_bytes();
    [&[0xC6, 0x04, 0x25][..], &address, &[value]].concat()
}

/// Select the SS and the CS behind IRETQ: MOV R12D, `stack`; MOV R13D, `code`.
fn set_selectors(stack: u16, code: u16) -> Vec<u8> {
    let [stack, code] = [stack, code].map(|selector| u32::from(selector).to_le_bytes());
    [&[0x41, 0xBC][..], &stack, &[0x41, 0xBD], &code].concat()
}

/// Address of byte `offset` in the descriptor of `selector`.
fn descriptor_byte(selector: u16, offset: u64) -> u64 {
    GDT + u64::from(selector & !7) + offset
}

const NATIVE: [bool; 2] = [true; 2];
const RUNTIME: [bool; 2] = [false; 2];

/// Events that change the flags or the address of the program.
fn return_events() -> Vec<Event> {
    /// MOV RAX, CR0; BTS EAX, 18; MOV CR0, RAX
    const SET_CR0_AM: [u8; 10] = [0x0F, 0x20, 0xC0, 0x0F, 0xBA, 0xE8, 18, 0x0F, 0x22, 0xC0];
    let status = bits::CF | bits::PF | bits::AF | bits::ZF | bits::SF | bits::OF;
    vec![
        event("nothing", &[], NATIVE),
        event(
            "status flags and DF",
            &[&set_flags(status | bits::DF)],
            NATIVE,
        ),
        event("RF, VM and ID", &[&set_flags(0x23_0000)], NATIVE),
        // BTR R11, 9
        event("IF is clear", &[&[0x49, 0x0F, 0xBA, 0xF3, 9]], NATIVE),
        event("a single step", &[&set_flags(bits::TF)], RUNTIME),
        event("IOPL", &[&set_flags(bits::IOPL_MASK)], RUNTIME),
        event("NT", &[&set_flags(bits::NT)], RUNTIME),
        event("AC", &[&set_flags(bits::AC)], RUNTIME),
        event(
            "an alignment check",
            &[&SET_CR0_AM, &set_flags(bits::AC)],
            RUNTIME,
        ),
        event("VIF and VIP", &[&set_flags(0x18_0000)], RUNTIME),
        event("all flags", &[&[0x49, 0x83, 0xCB, 0xFF]], RUNTIME),
        // MOV RCX, 8000_0000_0000h
        event(
            "an address that is not canonical",
            &[&[0x48, 0xB9, 0, 0, 0, 0, 0, 0x80, 0, 0]],
            RUNTIME,
        ),
        // MOV RCX, -80000000h
        event(
            "an address without a page",
            &[&[0x48, 0xC7, 0xC1, 0, 0, 0, 0x80]],
            RUNTIME,
        ),
        // BTS RBX, 47
        event(
            "a stack pointer that is not canonical",
            &[&[0x48, 0x0F, 0xBA, 0xEB, 47]],
            RUNTIME,
        ),
        event("NT in the kernel", &[&set_own_flags(bits::NT)], RUNTIME),
        event("AC in the kernel", &[&set_own_flags(bits::AC)], RUNTIME),
        event(
            "a single step in the kernel",
            &[&set_own_flags(bits::TF)],
            RUNTIME,
        ),
        // CLI; STI
        event("an interrupt shadow", &[&[0xFA, 0xFB]], NATIVE),
        // INT
        event("an interrupt", &[&[0xCD, INNER_VECTOR]], NATIVE),
    ]
}

/// Events that change something that the runtime has told native code.
fn system_events() -> Vec<Event> {
    /// MOV RAX, CR3; MOV CR3, RAX
    const RELOAD_CR3: [u8; 6] = [0x0F, 0x20, 0xD8, 0x0F, 0x22, 0xD8];
    /// MOV RAX, CR4; BTC RAX, 7; MOV CR4, RAX
    const CHANGE_CR4_PGE: [u8; 11] = [
        0x0F, 0x20, 0xE0, 0x48, 0x0F, 0xBA, 0xF8, 7, 0x0F, 0x22, 0xE0,
    ];
    /// Breakpoint 0 of DR7 on the execution of its address.
    const BREAKPOINT: [u8; 8] = [0xB8, 0x01, 0x04, 0, 0, 0x0F, 0x23, 0xF8];
    /// MOV DR0, RAX behind MOV EAX with this immediate.
    let breakpoint = [
        &[0xB8][..],
        &(PROGRAM as u32).to_le_bytes(),
        &[0x0F, 0x23, 0xC0],
        &BREAKPOINT,
    ]
    .concat();
    // LGDT [SECOND_TABLE_POINTER]
    let second_table = [
        &[0x0F, 0x01, 0x14, 0x25][..],
        &(SECOND_TABLE_POINTER as u32).to_le_bytes(),
    ]
    .concat();
    // MOV EAX, KERNEL_DATA; MOV DS, EAX; MOV ES, EAX; MOV FS, EAX
    let kernel_segments = [0xB8, 0x18, 0, 0, 0, 0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xE0];
    // MOV WORD with the bytes of INT OUTER_VECTOR.
    let interrupt = [
        &[0x66, 0xC7, 0x04, 0x25][..],
        &(PROGRAM as u32 + SYSCALL_OFFSET).to_le_bytes(),
        &[0xCD, OUTER_VECTOR],
    ]
    .concat();
    let data_page = PROGRAM_STACK as u32 + 0x1000;
    vec![
        event("STAR", &[&write_msr(STAR, 0x001B_0010 << 32)], RUNTIME),
        event("LSTAR", &[&write_msr(LSTAR, SECOND_ENTRY)], RUNTIME),
        event(
            "FMASK",
            &[&write_msr(FMASK, bits::CF | bits::DF | bits::PF | bits::AC)],
            RUNTIME,
        ),
        event("no SYSCALL", &[&write_msr(EFER, 0xD00)], RUNTIME),
        event(
            "SWAPGS",
            &[&write_msr(KERNEL_GS_BASE, 0x1234_5000), &[0x0F, 0x01, 0xF8]],
            RUNTIME,
        ),
        event("CR3", &[&RELOAD_CR3], RUNTIME),
        event("CR4.PGE", &[&CHANGE_CR4_PGE], RUNTIME),
        event("a breakpoint", &[&breakpoint], RUNTIME),
        event("LGDT", &[&second_table], RUNTIME),
        event("data segments", &[&kernel_segments], RUNTIME),
        // ADD ESI, 2 instead of ADD ESI, 1.
        event("other code", &[&store(PROGRAM + 2, 2)], RUNTIME),
        event("INT instead of SYSCALL", &[&interrupt], RUNTIME),
        event(
            "a frame in two pages",
            &[&[0x48, 0xC7, 0xC4], &(data_page + 0x10).to_le_bytes()],
            RUNTIME,
        ),
    ]
}

/// Events with other segments for IRETQ, or with other descriptors.
fn segment_events() -> Vec<Event> {
    let descriptor = |name, selector, offset, value| {
        let code = store(descriptor_byte(selector, offset), value);
        event(name, &[&code], RUNTIME)
    };
    let selectors =
        |name, stack, code, is_native| event(name, &[&set_selectors(stack, code)], [is_native; 2]);
    vec![
        selectors("CPL 0", KERNEL_DATA, KERNEL_CODE, true),
        selectors("CPL 0 without SS", 0, KERNEL_CODE, true),
        selectors("32-bit code", PROGRAM_DATA, NARROW_PROGRAM_CODE, false),
        selectors("no SS", 0, PROGRAM_CODE, false),
        selectors("RPL 0", PROGRAM_DATA, PROGRAM_CODE & !3, false),
        selectors("code in SS", NARROW_PROGRAM_CODE, PROGRAM_CODE, false),
        selectors("no descriptor", 0x103, PROGRAM_CODE, false),
        // The byte with the type, DPL and P.
        descriptor("CS has not been accessed", PROGRAM_CODE, 5, 0xFA),
        descriptor("SS has not been accessed", PROGRAM_DATA, 5, 0xF2),
        descriptor("CS is not present", PROGRAM_CODE, 5, 0x7B),
        descriptor("SS is not present", PROGRAM_DATA, 5, 0x73),
        descriptor("CS has DPL 0", PROGRAM_CODE, 5, 0x9B),
        descriptor("another limit of SS", PROGRAM_DATA, 0, 0x34),
        descriptor("another base of CS", PROGRAM_CODE, 2, 0x12),
    ]
}

/// A program at CPL 3 and its kernel.
struct Case<'a> {
    way: Return,
    event: &'a Event,
    in_every_pass: bool,
}

impl Case<'_> {
    /// ADD ESI, 1; MOV RAX, [RSP - 7]; SYSCALL; PUSHFQ; POP R10; ADD R8, R10 and
    /// a branch to the start.
    fn program() -> [u8; 18] {
        [
            0x83, 0xC6, 1, 0x48, 0x8B, 0x44, 0x24, 0xF9, 0x0F, 0x05, 0x9C, 0x41, 0x5A, 0x4D, 0x01,
            0xD0, 0xEB, 0xEE,
        ]
    }

    /// Count, halt in the last pass, and return behind the event otherwise.
    fn kernel(&self) -> Vec<u8> {
        let leave: &[u8] = match self.way {
            // MOV RSP, RBX; SYSRETQ
            Return::Sysret => &[0x48, 0x89, 0xDC, 0x48, 0x0F, 0x07],
            // PUSH R12; PUSH RBX; PUSH R11; PUSH R13; PUSH RCX; IRETQ
            Return::Iretq => &[0x41, 0x54, 0x53, 0x41, 0x53, 0x41, 0x55, 0x51, 0x48, 0xCF],
        };
        let mut skip = vec![0x75, self.event.code.len() as u8];
        if self.in_every_pass {
            skip.fill(0x90);
        }
        // MOV RBX, RSP; PUSHFQ; POP R10; ADD R9, R10; DEC EDI; JZ to the HLT;
        // CMP EDI, PASSES / 2; JNE behind the event.
        let mut code = vec![0x48, 0x89, 0xE3, 0x9C, 0x41, 0x5A, 0x4D, 0x01, 0xD1];
        code.extend_from_slice(&[0xFF, 0xCF, 0x74]);
        code.push((6 + skip.len() + self.event.code.len() + leave.len()) as u8);
        code.extend_from_slice(&[0x81, 0xFF]);
        code.extend_from_slice(&(PASSES as u32 / 2).to_le_bytes());
        code.extend_from_slice(&skip);
        code.extend_from_slice(&self.event.code);
        code.extend_from_slice(leave);
        code.push(0xF4);
        assert!(code.len() < 0x100);
        code
    }

    fn machine(&self) -> Machine {
        let mut machine = kernel_machine();
        write(&machine, PROGRAM, &Self::program());
        write(&machine, KERNEL, &self.kernel());
        write_handlers(&machine);
        let cpu = &mut machine.cpu;
        cpu.sregs.fmask = bits::IF | bits::DF | bits::AC;
        cpu.sregs.cs = segment(PROGRAM_CODE);
        cpu.sregs.ss = segment(PROGRAM_DATA);
        // All accesses of the program are in one page.
        cpu.regs.rsp = PROGRAM_STACK - 0x20;
        (cpu.regs.r12, cpu.regs.r13) = (PROGRAM_DATA.into(), PROGRAM_CODE.into());
        machine
    }

    fn name(&self) -> String {
        let Self {
            way,
            event,
            in_every_pass,
        } = self;
        let when = if *in_every_pass { "every" } else { "one" };
        format!("{way:?} with {} in {when} pass", event.name)
    }

    fn is_native(&self) -> bool {
        self.in_every_pass && self.event.is_native[self.way as usize]
    }
}

/// The handlers of the kernel and a second descriptor table.
fn write_handlers(machine: &Machine) {
    // ADD ESI, 1000; JMP KERNEL
    let distance = (KERNEL.wrapping_sub(SECOND_ENTRY + 11) as u32).to_le_bytes();
    let second = [&[0x81, 0xC6, 0xE8, 0x03, 0, 0, 0xE9][..], &distance].concat();
    write(machine, SECOND_ENTRY, &second);
    write(machine, HALT, &[0xF4]);
    // ADD ESI, 100; INT INNER_VECTOR; DEC EDI; JZ to the HLT; IRETQ; HLT
    let outer = [
        0x83,
        0xC6,
        100,
        0xCD,
        INNER_VECTOR,
        0xFF,
        0xCF,
        0x74,
        2,
        0x48,
        0xCF,
        0xF4,
    ];
    write(machine, OUTER, &outer);
    // ADD ESI, 10; IRETQ
    write(machine, INNER, &[0x83, 0xC6, 10, 0x48, 0xCF]);
    let gates = (0..32)
        .map(|vector| (vector, HALT))
        .chain([(OUTER_VECTOR, OUTER), (INNER_VECTOR, INNER)]);
    for (vector, handler) in gates {
        let gate = handler & 0xFFFF
            | u64::from(KERNEL_CODE) << 16
            | 0xEE << 40
            | (handler >> 16 & 0xFFFF) << 48;
        let address = IDT + 16 * u64::from(vector);
        write(machine, address, &gate.to_le_bytes());
        write(machine, address + 8, &(handler >> 32).to_le_bytes());
    }
    for (index, mut descriptor) in (1..).zip(DESCRIPTORS) {
        // The limits tell which table was used.
        descriptor ^= 0xF;
        write(machine, SECOND_GDT + 8 * index, &descriptor.to_le_bytes());
    }
    write(machine, SECOND_TABLE_POINTER, &0x37_u16.to_le_bytes());
    write(machine, SECOND_TABLE_POINTER + 2, &SECOND_GDT.to_le_bytes());
}

/// Call `check` with every event, once and in every pass.
fn for_every_case(mut check: impl FnMut(&Case<'_>)) {
    let common: Vec<Event> = return_events().into_iter().chain(system_events()).collect();
    let segments = segment_events();
    let returns = common
        .iter()
        .map(|event| (Return::Sysret, event))
        .chain(common.iter().map(|event| (Return::Iretq, event)))
        .chain(segments.iter().map(|event| (Return::Iretq, event)));
    for (way, event) in returns {
        for in_every_pass in [false, true] {
            check(&Case {
                way,
                event,
                in_every_pass,
            });
        }
    }
}

/// Changes of the privilege level that native code has left to the runtime since
/// the creation of the CPU.
pub(super) fn runtime_changes(machine: &Machine) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        machine.cpu.jit_chain.level_changes
    }
    #[cfg(target_arch = "aarch64")]
    {
        machine.cpu.jit_host.level_changes
    }
}

fn assert_same(name: &str, native: &mut Machine, direct: &mut Machine) {
    for machine in [&mut *native, &mut *direct] {
        machine.cpu.materialize_flags();
    }
    let mut found = differences(native, direct, 0, &MEMORY);
    let counts = [&*native, &*direct].map(|machine| machine.cpu.insn_count);
    if counts[0] != counts[1] {
        found.push(format!("retired {counts:?}"));
    }
    if native.cpu.sregs != direct.cpu.sregs {
        let [native, direct] = [&*native, &*direct].map(|machine| &machine.cpu.sregs);
        found.push(format!("native={native:#?} interpreter={direct:#?}"));
    }
    assert!(found.is_empty(), "{name}: {found:#?}");
}

/// Execute one instruction in the interpreter, or deliver its exception.
fn step(machine: &mut Machine) {
    machine.cpu.jit_disabled_by_embedder = true;
    let run = machine.cpu.run_retirement_budget_inner(1).unwrap();
    assert!(!matches!(run.stop, RetirementStop::Fault(_)), "{run:?}");
}

fn interpret(machine: &mut Machine) {
    while !machine.cpu.halted {
        step(machine);
    }
}

/// Start the program of a halted machine from the state of `fresh`.
fn restart(machine: &mut Machine, fresh: &Machine) {
    let cpu = &mut machine.cpu;
    cpu.regs = fresh.cpu.regs.clone();
    cpu.sregs = fresh.cpu.sregs.clone();
    cpu.halted = false;
}

#[test]
fn unusual_returns_end_like_in_the_interpreter() {
    /// The regions of the first passes, and their first exits.
    const FEW: u64 = 40;
    for_every_case(|case| {
        let name = case.name();
        let (mut native, mut direct) = (case.machine(), case.machine());
        run_to_halt(&name, &mut native);
        interpret(&mut direct);
        assert_same(&name, &mut native, &mut direct);
        if case.is_native() {
            assert_eq!(native.cpu.regs.rdi, 0, "{name}");
            let changes = runtime_changes(&native);
            assert!(changes < FEW || repeats_native_code(), "{name}: {changes}");
        }
    });
}

/// A batch ends at any instruction, also behind a change of the level that native
/// code has made.
#[test]
fn slices_with_unusual_returns_end_like_in_the_interpreter() {
    for_every_case(|case| {
        assert_slices_agree(&case.name(), &mut case.machine(), &mut case.machine());
    });
}

/// Run `native` until it halts, in batches of different lengths, and compare it
/// with the interpreter behind each of them.
fn assert_slices_agree(name: &str, native: &mut Machine, direct: &mut Machine) {
    const COUNTS: [u64; 12] = [1, 2, 3, 5, 7, 11, 19, 20, 21, 22, 40, 1500];
    for count in COUNTS.into_iter().cycle() {
        native.cpu.step_insns(count, None, &mut 0).unwrap();
        let mut attempts = 0;
        while direct.cpu.insn_count < native.cpu.insn_count
            || direct.cpu.regs.rip != native.cpu.regs.rip && attempts < 4
        {
            // Only the delivery of an exception does not retire.
            attempts += u32::from(direct.cpu.insn_count == native.cpu.insn_count);
            step(direct);
        }
        assert_same(name, native, direct);
        if native.cpu.halted {
            break;
        }
    }
    assert!(direct.cpu.halted, "{name}");
}

/// Instructions with vector, opmask, MMX, x87 and APX registers. The operands in
/// memory are below the stack pointer.
const EXTENDED_INSTRUCTIONS: [&[u8]; 29] = [
    &[0x62, 0xF1, 0x75, 0x49, 0xFE, 0xCA], // vpaddd zmm1{k1}, zmm1, zmm2
    &[0x62, 0xB1, 0xED, 0x48, 0xD4, 0xD1], // vpaddq zmm2, zmm2, zmm17
    &[0x62, 0xE1, 0x75, 0xC2, 0xFA, 0xC9], // vpsubd zmm17{k2}{z}, zmm17, zmm1
    &[0x62, 0xE3, 0x6D, 0x48, 0x25, 0xD1, 0x96], // vpternlogd zmm18, zmm2, zmm1, 96h
    &[0x62, 0xA1, 0x5D, 0x20, 0xFE, 0xE1], // vpaddd ymm20, ymm20, ymm17
    &[0x62, 0xF3, 0x75, 0x48, 0x1F, 0xCA, 0x01], // vpcmpltd k1, zmm1, zmm2
    &[0xC5, 0xF8, 0x44, 0xD1],             // knotw k2, k1
    &[0xC4, 0xE1, 0xE4, 0x4A, 0xD9],       // kaddq k3, k3, k1
    &[0xC4, 0x61, 0xFB, 0x93, 0xD3],       // kmovq r10, k3
    &[0x0F, 0xFE, 0xC1],                   // paddd mm0, mm1
    &[0x0F, 0xEF, 0xC8],                   // pxor mm1, mm0
    &[0xF3, 0x0F, 0xD6, 0xD8],             // movq2dq xmm3, mm0
    &[0x66, 0x0F, 0xFE, 0xCB],             // paddd xmm1, xmm3
    &[0xC5, 0xE5, 0xFE, 0xD9],             // vpaddd ymm3, ymm3, ymm1
    &[0xC5, 0xE9, 0xFE, 0xD1],             // vpaddd xmm2, xmm2, xmm1
    &[0xC5, 0xD9, 0xEF, 0xE3],             // vpxor xmm4, xmm4, xmm3
    // vmovdqu64 zmm19, [rsp - 67h]
    &[
        0x62, 0xE1, 0xFE, 0x48, 0x6F, 0x9C, 0x24, 0x99, 0xFF, 0xFF, 0xFF,
    ],
    // vmovdqu64 [rsp - 67h]{k1}, zmm1
    &[
        0x62, 0xF1, 0xFE, 0x49, 0x7F, 0x8C, 0x24, 0x99, 0xFF, 0xFF, 0xFF,
    ],
    &[0xF3, 0x0F, 0x7F, 0x5C, 0x24, 0xB9], // movdqu [rsp - 47h], xmm3
    &[0xD9, 0xE8],                         // fld1
    &[0xDE, 0xC1],                         // faddp
    &[0xDD, 0x44, 0x24, 0xD9],             // fld qword [rsp - 27h]
    &[0xDD, 0x5C, 0x24, 0xE1],             // fstp qword [rsp - 1fh]
    &[0x0F, 0xAE, 0x5C, 0x24, 0xF1],       // stmxcsr [rsp - 0fh]
    &[0x0F, 0x77],                         // emms
    &[0xC5, 0xF8, 0x77],                   // vzeroupper
    &[0x0F, 0x58, 0xEB],                   // addps xmm5, xmm3
    &[0x0F, 0x5E, 0xEB],                   // divps xmm5, xmm3
    &[0xD5, 0x58, 0x01, 0xC8],             // add r16, r17
];

/// Up to five random instructions.
fn extended_code(random: &mut Random) -> Vec<u8> {
    let count = random.next() % 6;
    let mut code = Vec::new();
    for _ in 0..count {
        let index = random.next() % EXTENDED_INSTRUCTIONS.len() as u64;
        code.extend_from_slice(EXTENDED_INSTRUCTIONS[index as usize]);
    }
    code
}

/// Fill the vector, opmask and MMX registers.
fn fill_registers(machine: &mut Machine, seed: u64) {
    let mut random = Random(seed);
    let regs = &mut machine.cpu.regs;
    let words = regs.xmm.as_flattened_mut().iter_mut();
    let words = words.chain(regs.ymm_high.as_flattened_mut());
    let words = words.chain(regs.zmm_high.as_flattened_mut());
    let words = words.chain(regs.zmm_ext.as_flattened_mut());
    for word in words.chain(&mut regs.k).chain(&mut regs.mm) {
        *word = random.next();
    }
}

/// The program and its kernel share all registers. Native code of either level can
/// have them in the host when it changes the level.
#[test]
fn extended_registers_pass_through_changes_of_the_level() {
    const PROGRAMS: u64 = 60;
    const SEED: u64 = 0x6C65_7665_6C73;
    let mut random = Random(SEED);
    for number in 0..PROGRAMS {
        let [front, behind, kernel] = std::array::from_fn(|_| extended_code(&mut random));
        // ADD ESI, 1; front; SYSCALL; behind; JMP to the start
        let mut program = [
            &[0x83, 0xC6, 1][..],
            &front,
            &[0x0F, 0x05],
            &behind,
            &[0xE9],
        ]
        .concat();
        let distance = (program.len() as u32 + 4).wrapping_neg();
        program.extend_from_slice(&distance.to_le_bytes());
        let event = event("extended registers", &[&kernel], NATIVE);
        for way in [Return::Sysret, Return::Iretq] {
            let case = Case {
                way,
                event: &event,
                in_every_pass: true,
            };
            let build = || {
                let mut machine = case.machine();
                write(&machine, PROGRAM, &program);
                fill_registers(&mut machine, number);
                machine
            };
            let name = format!(
                "program {number} of {SEED:#x} with {way:?}: {front:02x?} and {behind:02x?} \
                 around the system call, {kernel:02x?} in the kernel"
            );
            let (mut native, mut direct) = (build(), build());
            run_to_halt(&name, &mut native);
            interpret(&mut direct);
            assert_same(&name, &mut native, &mut direct);
            let changes = runtime_changes(&native);
            assert!(
                changes < PASSES / 2 || repeats_native_code(),
                "{name}: {changes}"
            );
            if number % 4 == 0 {
                assert_slices_agree(&name, &mut build(), &mut build());
            }
        }
    }
}

/// An interrupt from the program leaves a null selector in SS. The interrupt in
/// its handler returns to such a kernel.
#[test]
fn nested_interrupts_return_in_native_code() {
    const FEW: u64 = 8;
    let build = || {
        let mut machine = kernel_machine();
        write_handlers(&machine);
        // ADD ESI, 1; INT OUTER_VECTOR; JMP to the start
        let program = [0x83, 0xC6, 1, 0xCD, OUTER_VECTOR, 0xEB, 0xF9];
        write(&machine, PROGRAM, &program);
        let cpu = &mut machine.cpu;
        cpu.sregs.cs = segment(PROGRAM_CODE);
        cpu.sregs.ss = segment(PROGRAM_DATA);
        cpu.regs.rsp = PROGRAM_STACK;
        machine
    };
    let (mut native, mut direct) = (build(), build());
    run_to_halt("first run", &mut native);
    interpret(&mut direct);
    assert_eq!(native.cpu.regs.rsi, PASSES * 111);
    assert_same("first run", &mut native, &mut direct);

    let changes = runtime_changes(&native);
    for machine in [&mut native, &mut direct] {
        restart(machine, &build());
    }
    run_to_halt("second run", &mut native);
    interpret(&mut direct);
    assert_same("second run", &mut native, &mut direct);
    let changes = runtime_changes(&native) - changes;
    assert!(changes < FEW || repeats_native_code(), "{changes}");
}
