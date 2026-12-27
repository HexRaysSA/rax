//! System instructions and far transfers that native code has to refuse, because
//! the privilege level is wrong or an operand has no canonical address.
//!
//! The region stops in front of the instruction with the results of those before
//! it. Its helper saves and restores the vector registers, so each instruction
//! follows one that changes them.

use vm_memory::{Bytes, GuestAddress};

use super::census::differential::differences;
use super::census::machine::{Machine, Mode};
use super::host::run_alone;
use super::random_operands::randomize;

const CODE: u64 = 0x10_0000;
const CR4_UMIP_TSD: u64 = 1 << 11 | 1 << 2;
const NOT_CANONICAL: u64 = 1 << 63;

/// SSE, AVX, MMX and x87 instructions.
const FIRST: [(&str, &[u8]); 4] = [
    ("ADDPS", &[0x0F, 0x58, 0xC1]),
    ("VMULPS", &[0xC5, 0xF4, 0x59, 0xCA]),
    ("PADDD", &[0x0F, 0xFE, 0xC1]),
    ("FLD1", &[0xD9, 0xE8]),
];

/// Every one faults at CPL 3. R8 and RSP are not canonical, and RBX is the address
/// of the data. HLT is missing, because the emulator permits it at every level.
const REFUSED: [(&str, &[u8]); 52] = [
    ("RDMSR", &[0x0F, 0x32]),
    ("WRMSR", &[0x0F, 0x30]),
    ("LGDT", &[0x0F, 0x01, 0x13]),
    ("LIDT", &[0x0F, 0x01, 0x1B]),
    ("SGDT", &[0x0F, 0x01, 0x03]),
    ("SIDT", &[0x0F, 0x01, 0x0B]),
    ("LLDT AX", &[0x0F, 0x00, 0xD0]),
    ("LLDT [RBX]", &[0x0F, 0x00, 0x13]),
    ("LTR AX", &[0x0F, 0x00, 0xD8]),
    ("SLDT EAX", &[0x0F, 0x00, 0xC0]),
    ("STR [RBX]", &[0x0F, 0x00, 0x0B]),
    ("SMSW EAX", &[0x0F, 0x01, 0xE0]),
    ("LMSW AX", &[0x0F, 0x01, 0xF0]),
    ("INVLPG", &[0x0F, 0x01, 0x3B]),
    ("INVPCID", &[0x66, 0x0F, 0x38, 0x82, 0x03]),
    ("CLTS", &[0x0F, 0x06]),
    ("CLI", &[0xFA]),
    ("STI", &[0xFB]),
    ("IN AL, DX", &[0xEC]),
    ("OUT DX, EAX", &[0xEF]),
    ("INSB", &[0x6C]),
    ("RDTSC", &[0x0F, 0x31]),
    ("RDTSCP", &[0x0F, 0x01, 0xF9]),
    ("RDPMC", &[0x0F, 0x33]),
    ("MOV RAX, CR0", &[0x0F, 0x20, 0xC0]),
    ("MOV CR3, RAX", &[0x0F, 0x22, 0xD8]),
    ("MOV RAX, CR8", &[0x44, 0x0F, 0x20, 0xC0]),
    ("MOV CR8, RAX", &[0x44, 0x0F, 0x22, 0xC0]),
    ("MOV RAX, DR0", &[0x0F, 0x21, 0xC0]),
    ("MOV DR0, RAX", &[0x0F, 0x23, 0xC0]),
    ("SWAPGS", &[0x0F, 0x01, 0xF8]),
    ("WBINVD", &[0x0F, 0x09]),
    ("INVD", &[0x0F, 0x08]),
    ("XSETBV", &[0x0F, 0x01, 0xD1]),
    ("SYSEXIT", &[0x0F, 0x35]),
    ("MOV DS, EAX", &[0x8E, 0xD8]),
    ("MOV FS, [R8]", &[0x41, 0x8E, 0x20]),
    ("LFS EAX, [R8]", &[0x41, 0x0F, 0xB4, 0x00]),
    ("LSS EAX, [R8]", &[0x41, 0x0F, 0xB2, 0x00]),
    ("POP GS", &[0x0F, 0xA9]),
    ("VERR [R8]", &[0x41, 0x0F, 0x00, 0x20]),
    ("LAR EAX, [R8]", &[0x41, 0x0F, 0x02, 0x00]),
    ("LSL EAX, [R8]", &[0x41, 0x0F, 0x03, 0x00]),
    ("WRFSBASE R8", &[0xF3, 0x49, 0x0F, 0xAE, 0xD0]),
    ("CLFLUSH [R8]", &[0x41, 0x0F, 0xAE, 0x38]),
    ("STMXCSR [R8]", &[0x41, 0x0F, 0xAE, 0x18]),
    ("FXSAVE [R8]", &[0x41, 0x0F, 0xAE, 0x00]),
    ("PUSHFQ", &[0x9C]),
    ("POPFQ", &[0x9D]),
    ("ENTER", &[0xC8, 0x10, 0x00, 0x00]),
    ("RETFQ", &[0x48, 0xCB]),
    ("JMP FAR [R8]", &[0x41, 0xFF, 0x28]),
];

fn machine(code: &[u8], state: u64) -> Machine {
    let mut machine = Machine::new(Mode::Long);
    randomize(&mut machine, state);
    let memory = &machine.memory;
    memory.write_slice(code, GuestAddress(CODE)).unwrap();
    let data = machine.mode.data();
    let cpu = &mut machine.cpu;
    let regs = &mut cpu.regs;
    (regs.rip, regs.rbx, regs.rsp) = (CODE, data, NOT_CANONICAL);
    (regs.r8, regs.rax, regs.rcx, regs.rdx) = (NOT_CANONICAL, 0xFFF8, 0x174, 0);
    let sregs = &mut cpu.sregs;
    sregs.cr4 |= CR4_UMIP_TSD;
    for segment in [&mut sregs.cs, &mut sregs.ss] {
        segment.selector |= 3;
        segment.dpl = 3;
    }
    machine
}

#[test]
fn a_refused_instruction_keeps_the_results_before_it() {
    let mut failures = Vec::new();
    let mut contained = 0;
    for (first, start) in FIRST {
        for (state, (name, instruction)) in (0..).zip(REFUSED) {
            let code = [start, instruction].concat();
            let [mut native, mut direct] = [(); 2].map(|()| machine(&code, state));
            let refused = CODE + start.len() as u64;

            let region = native.cpu.jit_compile_region_with_edge_exits(true);
            let region = region.unwrap().expect("the first instruction is native");
            contained += usize::from(region.end_rip > refused);
            run_alone(&mut native.cpu, &region, 1);
            native.cpu.materialize_flags();
            assert_eq!(native.cpu.regs.rip, refused, "{first}; {name}");
            assert_eq!(native.cpu.insn_count, 1, "{first}; {name}");

            direct.cpu.step().unwrap();
            let found = differences(&native, &direct, 0, &[]);
            if !found.is_empty() {
                failures.push(format!("{first}; {name}: {found:?}"));
            }
            // The machine has no IDT, so the interpreter reports the fault.
            let result = direct.cpu.step();
            assert!(result.is_err(), "{name}: {result:?}");
            assert_eq!(direct.cpu.insn_count, 1, "{name}");
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let cases = FIRST.len() * REFUSED.len();
    assert!(
        contained > cases / 2,
        "native code contains the instruction in {contained} of {cases} cases"
    );
}
