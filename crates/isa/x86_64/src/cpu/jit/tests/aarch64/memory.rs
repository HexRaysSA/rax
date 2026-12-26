//! Faulting, crossing and self-modifying accesses of native code.

use std::sync::atomic::Ordering;

use vm_memory::{Bytes, GuestAddress, GuestMemory};

use super::super::census::differential::{Random, fill_x87_stack, prepare};
use super::super::census::machine::{Machine, Mode};
use super::super::hot_loops::attach_fifo;
use super::{HLT, Pair, execute, run_region};
use crate::cpu::X86_64Vcpu;

const CODE: u64 = 0x10_0000;
/// Page directory of the machine in long mode. One entry maps 2 MiB.
const PAGE_DIRECTORY: u64 = 0x3000;
/// Page directory entry for 2 MiB at physical address 0 that all code can write
/// to. Its accessed and dirty bits are set.
pub(super) const LARGE_PAGE: u64 = 0xE7;
/// The last address range of the page directory and its entry, which the machine
/// leaves empty.
pub(super) const ALIAS: u64 = 511 * 0x20_0000;
pub(super) const ALIAS_ENTRY: u64 = PAGE_DIRECTORY + 511 * 8;
const CR0_WP: u64 = 1 << 16;
const CR0_AM: u64 = 1 << 18;
const AC: u64 = 1 << 18;

/// Address behind the last mapped byte.
fn end_of_memory(machine: &Machine) -> u64 {
    machine.memory.last_addr().0 + 1
}

/// Instructions with a memory operand at [RBX], or at RSP, RSI and RDI.
const ACCESSES: &[(&str, &[u8])] = &[
    ("mov eax, [rbx]", &[0x8B, 0x03]),
    ("mov rax, [rbx]", &[0x48, 0x8B, 0x03]),
    ("movsx eax, word [rbx]", &[0x0F, 0xBF, 0x03]),
    ("mov ax, [rbx]", &[0x66, 0x8B, 0x03]),
    ("mov [rbx], al", &[0x88, 0x03]),
    ("mov [rbx], ax", &[0x66, 0x89, 0x03]),
    ("mov [rbx], rax", &[0x48, 0x89, 0x03]),
    ("mov dword [rbx], 1", &[0xC7, 0x03, 1, 0, 0, 0]),
    ("add [rbx], rax", &[0x48, 0x01, 0x03]),
    ("adc byte [rbx], 1", &[0x80, 0x13, 1]),
    ("neg qword [rbx]", &[0x48, 0xF7, 0x1B]),
    ("shl qword [rbx], 3", &[0x48, 0xC1, 0x23, 3]),
    ("rol byte [rbx], 1", &[0xD0, 0x03]),
    ("rcr word [rbx], cl", &[0x66, 0xD3, 0x1B]),
    ("sar dword [rbx], 7", &[0xC1, 0x3B, 7]),
    ("shld [rbx], rax, 3", &[0x48, 0x0F, 0xA4, 0x03, 3]),
    ("shrd [rbx], eax, cl", &[0x0F, 0xAD, 0x03]),
    ("inc word [rbx]", &[0x66, 0xFF, 0x03]),
    ("not qword [rbx]", &[0x48, 0xF7, 0x13]),
    ("bts qword [rbx], 5", &[0x48, 0x0F, 0xBA, 0x2B, 5]),
    ("btr [rbx], ecx", &[0x0F, 0xB3, 0x0B]),
    ("sete [rbx]", &[0x0F, 0x94, 0x03]),
    ("xchg [rbx], rax", &[0x48, 0x87, 0x03]),
    ("lock add [rbx], rax", &[0xF0, 0x48, 0x01, 0x03]),
    ("lock dec dword [rbx]", &[0xF0, 0xFF, 0x0B]),
    ("lock xadd [rbx], rax", &[0xF0, 0x48, 0x0F, 0xC1, 0x03]),
    ("cmpxchg [rbx], rcx", &[0x48, 0x0F, 0xB1, 0x0B]),
    ("lock cmpxchg [rbx], rcx", &[0xF0, 0x48, 0x0F, 0xB1, 0x0B]),
    ("lock cmpxchg8b [rbx]", &[0xF0, 0x0F, 0xC7, 0x0B]),
    ("push qword [rbx]", &[0xFF, 0x33]),
    ("pop qword [rbx]", &[0x8F, 0x03]),
    ("push rax", &[0x50]),
    ("pop rax", &[0x58]),
    ("enter 24, 0", &[0xC8, 24, 0, 0]),
    ("leave", &[0xC9]),
    ("pushfq", &[0x9C]),
    ("popfq", &[0x9D]),
    ("call next", &[0xE8, 0, 0, 0, 0]),
    ("mul qword [rbx]", &[0x48, 0xF7, 0x23]),
    ("div qword [rbx]", &[0x48, 0xF7, 0x33]),
    ("cmp [rbx], rax", &[0x48, 0x39, 0x03]),
    ("movups xmm1, [rbx]", &[0x0F, 0x10, 0x0B]),
    ("movups [rbx], xmm1", &[0x0F, 0x11, 0x0B]),
    ("paddd xmm1, [rbx]", &[0x66, 0x0F, 0xFE, 0x0B]),
    ("movq [rbx], xmm1", &[0x66, 0x0F, 0xD6, 0x0B]),
    (
        "crc32 eax, qword [rbx]",
        &[0xF2, 0x48, 0x0F, 0x38, 0xF1, 0x03],
    ),
    ("movsq", &[0x48, 0xA5]),
    ("rep movsb", &[0xF3, 0xA4]),
    ("rep stosq", &[0xF3, 0x48, 0xAB]),
    ("repe cmpsb", &[0xF3, 0xA6]),
    ("repne scasw", &[0x66, 0xF2, 0xAF]),
    ("mov rax, [rbx + 8]", &[0x48, 0x8B, 0x43, 8]),
    ("mov byte [rbx + 8], 5Ah", &[0xC6, 0x43, 8, 0x5A]),
    (
        "mov word [rbx + 8], 1234h",
        &[0x66, 0xC7, 0x43, 8, 0x34, 0x12],
    ),
    (
        "mov qword [rbx + 8], -2",
        &[0x48, 0xC7, 0x43, 8, 0xFE, 0xFF, 0xFF, 0xFF],
    ),
    (
        "or dword [rbx + rcx * 4 + 8], 100h",
        &[0x81, 0x4C, 0x8B, 8, 0, 1, 0, 0],
    ),
];

/// Every access at each distance from the end of a mapping, in the middle of
/// other instructions.
fn compare_accesses(pair: &mut Pair, end: u64, configure: impl Fn(&mut Machine), label: &str) {
    let mut random = Random(0x5EED);
    for (index, (name, access)) in ACCESSES.iter().enumerate() {
        // ADD EAX, 1; the access; ADD ECX, 1. The arithmetic checks that
        // registers and flags are exact in front of a fault.
        let mut code = vec![0x83, 0xC0, 0x01];
        code.extend_from_slice(access);
        code.extend_from_slice(&[0x83, 0xC1, 0x01]);
        let pc = CODE + 0x20 * index as u64;
        for distance in [0u64, 1, 2, 3, 4, 7, 8, 12, 15, 16, 40] {
            let state = random.next() & 0xFF;
            pair.load(pc, &code);
            pair.both(|machine| {
                prepare(machine, pc, state);
                let regs = &mut machine.cpu.regs;
                let address = end.wrapping_sub(distance);
                (regs.rbx, regs.rdi) = (address, address);
                regs.rsi = address.wrapping_sub(0x100);
                (regs.rsp, regs.rbp) = (address, address);
                regs.rcx &= 0x1F;
                configure(machine);
            });
            let label = format!("{label}: {name} {distance} bytes in front of the end");
            pair.assert_agrees(50, &label);
        }
    }
}

/// Stores of several parts at [RBX], and their size.
const WIDE_STORES: &[(&str, &[u8], u64)] = &[
    ("fnstenv [rbx]", &[0xD9, 0x33], 28),
    ("fnstenv [rbx], 16-bit", &[0x66, 0xD9, 0x33], 14),
    ("fnsave [rbx]", &[0xDD, 0x33], 108),
    ("fnsave [rbx], 16-bit", &[0x66, 0xDD, 0x33], 94),
    ("fstp tbyte [rbx]", &[0xDB, 0x3B], 10),
    ("fbstp [rbx]", &[0xDF, 0x33], 10),
    ("fstp qword [rbx]", &[0xDD, 0x1B], 8),
    ("fistp qword [rbx]", &[0xDF, 0x3B], 8),
    ("fisttp qword [rbx]", &[0xDD, 0x0B], 8),
    ("movq [rbx], mm1", &[0x0F, 0x7F, 0x0B], 8),
    ("movups [rbx], xmm1", &[0x0F, 0x11, 0x0B], 16),
    ("vmovups [rbx], ymm1", &[0xC5, 0xFC, 0x11, 0x0B], 32),
    (
        "vmovups [rbx], zmm1",
        &[0x62, 0xF1, 0x7C, 0x48, 0x11, 0x0B],
        64,
    ),
];

/// A store that ends behind a mapping leaves the mapped part alone.
#[test]
fn stores_of_several_parts_fault_before_they_store() {
    let mut pair = Pair::new(Mode::Long);
    let end = end_of_memory(&pair.native);
    let mut random = Random(0xF6);
    for (index, &(name, store, size)) in WIDE_STORES.iter().enumerate() {
        let pc = CODE + 0x20 * index as u64;
        for distance in 0..=size {
            let state = random.next() & 0xFF;
            let seed = random.next();
            // MOV [RSI], AL puts the last mapped page into the TLB for stores.
            pair.load(pc, &[&[0x88, 0x06], store].concat());
            pair.both(|machine| {
                prepare(machine, pc, state);
                fill_x87_stack(&mut machine.cpu, &mut Random(seed));
                let regs = &mut machine.cpu.regs;
                (regs.rax, regs.rbx, regs.rsi) = (0xA5, end - distance, end - 0x1000);
                let mapped = GuestAddress(end - 0x1000);
                machine.memory.write_slice(&[0xA5; 0x1000], mapped).unwrap();
            });
            let label = format!("{name} {distance} bytes in front of the end");
            let stop = pair.assert_agrees(50, &label);
            let mut page = [0; 0x1000];
            let memory = &pair.native.memory;
            let mapped = GuestAddress(end - 0x1000);
            memory.read_slice(&mut page, mapped).unwrap();
            if distance == size {
                assert_eq!(stop.reason, "end", "{label}");
            } else {
                assert_ne!(stop.reason, "end", "{label}");
                assert_eq!(page, [0xA5; 0x1000], "{label}");
            }
        }
    }
}

#[test]
fn accesses_at_the_end_of_memory_fault_precisely() {
    let mut pair = Pair::new(Mode::Long);
    let end = end_of_memory(&pair.native);
    compare_accesses(&mut pair, end, |_| {}, "absent page");
}

/// The last page is absent. Its number has a one in every bit, as the tag of an
/// invalid entry could have.
#[test]
fn accesses_at_the_end_of_the_address_space_fault_precisely() {
    let mut pair = Pair::new(Mode::Long);
    compare_accesses(&mut pair, 0, |_| {}, "last page");
}

#[test]
fn accesses_at_a_read_only_page_fault_precisely() {
    let mut pair = Pair::new(Mode::Long);
    pair.both(|machine| {
        // The second 2 MiB, which hold the data, lose write permission.
        let entry = GuestAddress(PAGE_DIRECTORY + 8);
        machine.memory.write_obj(0x20_0085u64, entry).unwrap();
    });
    let protect = |machine: &mut Machine| {
        machine.cpu.sregs.cr0 |= CR0_WP;
        machine.cpu.mmu.flush_tlb();
    };
    // Code and data of the lower 2 MiB stay writable.
    compare_accesses(&mut pair, 0x20_0010, protect, "read-only page");
}

#[test]
fn alignment_checks_fault_precisely() {
    let mut pair = Pair::new(Mode::Long);
    let check = |machine: &mut Machine| {
        let cpu = &mut machine.cpu;
        cpu.sregs.cr0 |= CR0_AM;
        cpu.sregs.cs.selector |= 3;
        cpu.sregs.ss.selector |= 3;
        cpu.regs.rflags |= AC;
    };
    compare_accesses(&mut pair, 0x20_1000, check, "alignment check");
}

/// The word of a bit string has a 32-bit linear address outside 64-bit mode.
/// `linear::tests` has the same rule for the interpreter alone.
#[test]
fn bit_strings_wrap_at_4gib() {
    const BASE: u64 = 0xFFFF_FFF0;
    const WORD: u64 = 0x20_1010;
    const BIT: u64 = 2;
    let old = 0x1122_3344u32;
    let mut pair = Pair::new(Mode::Protected32);
    let mut pc = CODE;
    // The opcode and the new value.
    for (opcode, new) in [
        (0xA3, old),
        (0xAB, old | 1 << BIT),
        (0xB3, old & !(1 << BIT)),
        (0xBB, old ^ 1 << BIT),
    ] {
        for lock in [&[][..], &[0xF0]] {
            if opcode == 0xA3 && !lock.is_empty() {
                continue;
            }
            // The bit test of [EBX] with ECX; INC EDX, which keeps CF.
            let code = [lock, &[0x0F, opcode, 0x0B, 0x42]].concat();
            pair.load(pc, &code);
            pair.both(|machine| {
                machine.memory.write_obj(old, GuestAddress(WORD)).unwrap();
                machine.cpu.regs.rbx = BASE;
                machine.cpu.regs.rcx = (WORD + (1 << 32) - BASE) * 8 + BIT;
            });
            let label = format!("{lock:02x?} 0f {opcode:02x} 0b");
            let native = &mut pair.native;
            assert!(run_region(&mut native.cpu, 100), "{label}: not native");
            assert_eq!(native.cpu.regs.rip, pc + code.len() as u64, "{label}");
            assert_eq!(native.cpu.regs.rflags & 1, 1, "{label}: CF");
            let result: u32 = native.memory.read_obj(GuestAddress(WORD)).unwrap();
            assert_eq!(result, new, "{label}");
            execute(&mut pair.direct, 10, false);
            let found = pair.differences();
            assert!(found.is_empty(), "{label}: {found:#?}");
            pc += 0x20;
        }
    }
}

/// A store to the running region takes effect at the next instruction.
#[test]
fn stores_to_the_running_region_change_it() {
    // L: MOV BYTE [RIP + 1], 0xC8; INC EAX; DEC ECX; JNZ L. The store turns INC
    // EAX into DEC EAX.
    const CODE_BYTES: [u8; 13] = [
        0xC6, 0x05, 0x01, 0x00, 0x00, 0x00, 0xC8, 0xFF, 0xC0, 0xFF, 0xC9, 0x75, 0xF3,
    ];
    let mut pair = Pair::new(Mode::Long);
    pair.load(CODE, &CODE_BYTES);
    pair.both(|machine| (machine.cpu.regs.rax, machine.cpu.regs.rcx) = (100, 5));
    pair.assert_agrees(1000, "store to the next instruction");
    assert_eq!(pair.native.cpu.regs.rax, 95);
}

/// The data page of a loop becomes a code page while its translation is in the
/// write TLB of the loop.
#[test]
fn stores_to_a_page_with_new_code_are_noticed() {
    // MOV [RBX], AL; INC RBX; DEC ECX; JNZ -9.
    const WRITER: [u8; 9] = [0x88, 0x03, 0x48, 0xFF, 0xC3, 0xFF, 0xC9, 0x75, 0xF7];
    let target = CODE + 0x5000;
    let mut pair = Pair::new(Mode::Long);
    for round in 0u8..4 {
        pair.load(CODE, &WRITER);
        pair.both(|machine| {
            let regs = &mut machine.cpu.regs;
            // The target gets NOPs or STCs.
            regs.rax = if round & 1 == 0 { 0x90 } else { 0xF9 };
            (regs.rbx, regs.rcx) = (target, 16);
        });
        pair.assert_agrees(1000, "writer");
        pair.both(|machine| {
            machine.reset_cpu();
            machine.cpu.regs.rip = target;
            let end = GuestAddress(target + 16);
            machine.memory.write_obj(HLT, end).unwrap();
        });
        let stop = pair.assert_agrees(1000, "written code");
        assert_eq!(stop.retired, 16);
        assert_eq!(pair.native.cpu.regs.rflags & 1, u64::from(round & 1));
    }
}

/// Instructions that store at least the low byte of RAX to [RBX] or [RDI].
const STORES: &[(&str, &[u8])] = &[
    ("mov [rbx], al", &[0x88, 0x03]),
    ("mov [rbx], ax", &[0x66, 0x89, 0x03]),
    ("mov [rbx], eax", &[0x89, 0x03]),
    ("mov [rbx], rax", &[0x48, 0x89, 0x03]),
    ("add [rbx], al", &[0x00, 0x03]),
    ("not qword [rbx]", &[0x48, 0xF7, 0x13]),
    ("xchg [rbx], rax", &[0x48, 0x87, 0x03]),
    ("lock add [rbx], rax", &[0xF0, 0x48, 0x01, 0x03]),
    ("lock xadd [rbx], rax", &[0xF0, 0x48, 0x0F, 0xC1, 0x03]),
    ("stosq", &[0x48, 0xAB]),
    ("rep stosb", &[0xF3, 0xAA]),
    ("rep movsb", &[0xF3, 0xA4]),
    ("push rax", &[0x50]),
    ("movq [rbx], xmm1", &[0x66, 0x0F, 0xD6, 0x0B]),
    ("movups [rbx], xmm1", &[0x0F, 0x11, 0x0B]),
];

/// A processor writes to an instruction that another one has translated. The
/// directory of code pages has to report every way to store it.
#[test]
fn stores_change_the_native_code_of_other_processors() {
    // MOV RAX, imm64; MOV RCX, imm64; HLT
    let mut victim = vec![0x48, 0xB8];
    victim.extend([0; 8]);
    victim.extend([0x48, 0xB9]);
    victim.extend([0; 8]);
    victim.push(HLT);
    let target = CODE + 0x5000;
    for (name, store) in STORES {
        for populated in [false, true] {
            let mut writer = Machine::new(Mode::Long);
            let memory = writer.memory.clone();
            memory.write_slice(&victim, GuestAddress(target)).unwrap();
            let mut other = X86_64Vcpu::new(1, memory.clone());
            other.sregs = writer.cpu.sregs.clone();
            let mut read = || {
                other.regs.rip = target;
                assert!(run_region(&mut other, 100), "{name}");
                (other.regs.rax, other.regs.rip)
            };
            let code = [*store, &[HLT]].concat();
            let mut write = |value: u64| {
                writer.reset_cpu();
                let source = GuestAddress(writer.mode.data());
                memory.write_obj(value, source).unwrap();
                memory.write_slice(&code, GuestAddress(CODE)).unwrap();
                let regs = &mut writer.cpu.regs;
                let immediate = target + 2;
                (regs.rip, regs.rax, regs.rcx) = (CODE, value, 8);
                (regs.rbx, regs.rdi, regs.rsi) = (immediate, immediate, source.0);
                regs.rsp = immediate + 8;
                // MOVUPS repeats the opcode behind the immediate operand.
                regs.xmm[1] = [value, 0xB948];
                assert!(run_region(&mut writer.cpu, 100), "{name}");
                assert_eq!(writer.cpu.regs.rip, CODE + store.len() as u64, "{name}");
            };
            if populated {
                write(0x11);
            }
            read();
            for value in [0x22, 0x47] {
                write(value);
                let expected: u64 = memory.read_obj(GuestAddress(target + 2)).unwrap();
                assert_eq!(
                    read(),
                    (expected, target + 20),
                    "{name}, translation of the page known: {populated}"
                );
            }
        }
    }
}

/// The page with an instruction is also mapped at another address, and a store
/// goes there.
#[test]
fn stores_through_another_mapping_change_the_code() {
    // MOV RAX, imm64; HLT
    const VICTIM: [u8; 11] = [0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0, HLT];
    let target = CODE + 0x5000;
    for native in [false, true] {
        for (name, store) in STORES {
            let mut machine = Machine::new(Mode::Long);
            let memory = machine.memory.clone();
            memory
                .write_obj(LARGE_PAGE, GuestAddress(ALIAS_ENTRY))
                .unwrap();
            memory.write_slice(&VICTIM, GuestAddress(target)).unwrap();
            let code = [*store, &[HLT]].concat();
            memory.write_slice(&code, GuestAddress(CODE)).unwrap();
            for value in [0, 0x22, 0x47] {
                let source = GuestAddress(machine.mode.data());
                memory.write_obj(value, source).unwrap();
                machine.reset_cpu();
                let regs = &mut machine.cpu.regs;
                let immediate = ALIAS + target + 2;
                (regs.rip, regs.rax, regs.rcx) = (CODE, value, 8);
                (regs.rbx, regs.rdi, regs.rsi) = (immediate, immediate, source.0);
                regs.rsp = immediate + 8;
                // MOVUPS repeats the HLT behind the immediate operand.
                regs.xmm[1] = [value, u64::from(HLT)];
                execute(&mut machine, 100, native);
                let expected: u64 = memory.read_obj(GuestAddress(target + 2)).unwrap();
                machine.cpu.regs.rip = target;
                execute(&mut machine, 100, native);
                assert_eq!(machine.cpu.regs.rax, expected, "{name}, native {native}");
            }
        }
    }
}

/// REP MOVS and REP STOS write through another mapping to code that follows them
/// in the same region or in a function, as compilers do that never map a page
/// writable and executable. The next pass executes the new code.
#[test]
fn strings_through_another_mapping_change_the_code_behind_them() {
    const PASSES: u64 = 8;
    const FUNCTION: u64 = CODE + 0x5000;
    /// The program enters with the count in R10D, the destination in R9 and a
    /// template of the code in R13.
    struct Copy {
        name: &'static str,
        /// Up to the repeated string.
        code: &'static [u8],
        /// Adds the result of the written code to R11.
        sum: &'static [u8],
        /// R11 behind all passes.
        expected: u64,
    }
    const COPIES: [Copy; 2] = [
        Copy {
            name: "rep movsb",
            // INC R8D; MOV [R13 + 1], R8D; MOV RSI, R13; MOV RDI, R9;
            // MOV ECX, R10D; REP MOVSB. The template is MOV EDX, imm32.
            code: &[
                0x41, 0xFF, 0xC0, 0x45, 0x89, 0x45, 0x01, 0x4C, 0x89, 0xEE, 0x4C, 0x89, 0xCF, 0x44,
                0x89, 0xD1, 0xF3, 0xA4,
            ],
            // ADD R11, RDX
            sum: &[0x49, 0x01, 0xD3],
            expected: PASSES * (PASSES + 1) / 2,
        },
        Copy {
            name: "rep stosb",
            // INC R8D; MOV EAX, R8D; AND AL, 1; ADD AL, F8h; MOV RDI, R9;
            // MOV ECX, R10D; REP STOSB. It writes STC or CLC.
            code: &[
                0x41, 0xFF, 0xC0, 0x44, 0x89, 0xC0, 0x24, 0x01, 0x04, 0xF8, 0x4C, 0x89, 0xCF, 0x44,
                0x89, 0xD1, 0xF3, 0xAA,
            ],
            // ADC R11, 0
            sum: &[0x49, 0x83, 0xD3, 0x00],
            expected: PASSES / 2,
        },
    ];
    for copy in COPIES {
        for count in [5, 63, 64, 200] {
            for in_function in [false, true] {
                // The harness writes code without a report, so every program
                // gets its own machines.
                let mut pair = Pair::new(Mode::Long);
                let mut template = vec![0xBA, 0, 0, 0, 0];
                template.resize(count, 0x90);
                let mut code = copy.code.to_vec();
                let mut target = CODE + code.len() as u64;
                if in_function {
                    // CALL FUNCTION; the function ends with RET.
                    let distance = FUNCTION - (target + 5);
                    code.push(0xE8);
                    code.extend(&distance.to_le_bytes()[..4]);
                    target = FUNCTION;
                    pair.load(FUNCTION, &[&template[..], &[0xC3]].concat());
                } else {
                    code.extend(&template);
                }
                code.extend(copy.sum);
                // DEC R12D; JNZ CODE; HLT
                code.extend([0x41, 0xFF, 0xCC, 0x0F, 0x85]);
                code.extend(&(-(code.len() as i32 + 4)).to_le_bytes());
                pair.load(CODE, &code);
                pair.both(|machine| {
                    machine.reset_cpu();
                    let entry = GuestAddress(ALIAS_ENTRY);
                    machine.memory.write_obj(LARGE_PAGE, entry).unwrap();
                    let source = machine.mode.data();
                    let bytes = GuestAddress(source);
                    machine.memory.write_slice(&template, bytes).unwrap();
                    let regs = &mut machine.cpu.regs;
                    regs.rip = CODE;
                    (regs.r8, regs.r9, regs.r10) = (0, ALIAS + target, count as u64);
                    (regs.r11, regs.r12, regs.r13) = (0, PASSES, source);
                });
                let label = format!("{count} x {}, in a function: {in_function}", copy.name);
                let stop = pair.assert_agrees(10_000, &label);
                assert_eq!(stop.reason, "end", "{label}");
                assert_eq!(pair.native.cpu.regs.r11, copy.expected, "{label}");
            }
        }
    }
}

/// The guest maps another page at the address of the running code and reloads
/// CR3 without INVLPG. The rest of the code comes from the new page.
#[test]
fn code_follows_its_mapping() {
    const FRAMES: [u64; 2] = [0, 0x20_0000];
    const OFFSET: u64 = CODE + 0x5000;
    for native in [false, true] {
        let mut machine = Machine::new(Mode::Long);
        let memory = machine.memory.clone();
        for (frame, value) in FRAMES.into_iter().zip(1u8..) {
            // MOV [RBX], RAX; MOV CR3, RCX; MOV EDX, value; HLT
            let store = [0x48, 0x89, 0x03, 0x0F, 0x22, 0xD9];
            let code = [&store[..], &[0xBA, value, 0, 0, 0, HLT]].concat();
            memory
                .write_slice(&code, GuestAddress(frame + OFFSET))
                .unwrap();
        }
        memory
            .write_obj(LARGE_PAGE, GuestAddress(ALIAS_ENTRY))
            .unwrap();
        for round in 1..=5 {
            let next = round & 1;
            machine.reset_cpu();
            let cpu = &mut machine.cpu;
            cpu.regs.rip = ALIAS + OFFSET;
            cpu.regs.rbx = ALIAS_ENTRY;
            cpu.regs.rax = FRAMES[next] | LARGE_PAGE;
            cpu.regs.rcx = cpu.sregs.cr3;
            let stop = execute(&mut machine, 100, native);
            assert_eq!(stop.retired, 4, "round {round}, native {native}");
            let value = machine.cpu.regs.rdx;
            assert_eq!(value, 1 + next as u64, "round {round}, native {native}");
        }
    }
}

/// An instruction reads a device register and then faults at its other operand.
/// Delivering the fault must not read the register again.
#[test]
fn faulting_instructions_read_devices_once() {
    const DEVICE: u64 = 0x38_0000;
    let mut pair = Pair::new(Mode::Long);
    let end = end_of_memory(&pair.native);
    let native = attach_fifo(&mut pair.native, DEVICE);
    let direct = attach_fifo(&mut pair.direct, DEVICE);
    let programs: [(&str, &[u8], u32); 4] = [
        ("mov eax, [rsi]", &[0x8B, 0x06], 1),
        ("movsb", &[0xA4], 1),
        ("rep movsb", &[0xF3, 0xA4], 5),
        ("push qword [rsi]", &[0xFF, 0x36], 1),
    ];
    for (index, (name, access, expected)) in programs.into_iter().enumerate() {
        // INC EAX; the access; INC EDX.
        let code = [&[0xFF, 0xC0], access, &[0xFF, 0xC2]].concat();
        pair.load(CODE + 0x40 * index as u64, &code);
        pair.both(|machine| {
            let regs = &mut machine.cpu.regs;
            regs.rsi = DEVICE;
            regs.rcx = 10;
            // REP MOVSB stores four bytes in front of the fault.
            regs.rdi = if expected == 1 { end } else { end - 4 };
            regs.rsp = end + 0x100;
        });
        native.store(0, Ordering::Relaxed);
        direct.store(0, Ordering::Relaxed);
        pair.assert_agrees(50, name);
        let counts = [&native, &direct].map(|reads| reads.load(Ordering::Relaxed));
        assert_eq!(counts, [expected; 2], "{name}");
    }
}

/// String instructions with every prefix, direction, address size and count.
fn compare_strings(mode: Mode) {
    const OPCODES: [u8; 10] = [0xA4, 0xA5, 0xA6, 0xA7, 0xAA, 0xAB, 0xAC, 0xAD, 0xAE, 0xAF];
    const COUNTS: [u64; 7] = [0, 1, 2, 63, 64, 65, 300];
    let code = if mode == Mode::Real16 { 0x4000 } else { CODE };
    let mut pair = Pair::new(mode);
    let mut pc = code;
    let mut random = Random(0x57E1);
    let sizes: &[&[u8]] = match mode {
        Mode::Long => &[&[], &[0x66], &[0x48]],
        _ => &[&[], &[0x66]],
    };
    for opcode in OPCODES {
        for repeat in [&[][..], &[0xF2], &[0xF3]] {
            for size in sizes {
                for address in [&[][..], &[0x67]] {
                    for direction in [0xFC, 0xFD] {
                        let mut bytes = vec![direction];
                        bytes.extend(address);
                        // 0x66 precedes and REX follows the repeat prefix.
                        let (before, after) = match size {
                            [0x48] => (&[][..], *size),
                            _ => (*size, &[][..]),
                        };
                        bytes.extend([before, repeat, after].concat());
                        bytes.push(opcode);
                        let state = random.next() & 0xFE;
                        if pc + 0x20 > 2 * code {
                            pair = Pair::new(mode);
                            pc = code;
                        }
                        for count in COUNTS {
                            pair.load(pc, &bytes);
                            pair.both(|machine| {
                                prepare(machine, pc, state);
                                let (data, high) = (mode.data(), !0xFFFF_FFFF);
                                let regs = &mut machine.cpu.regs;
                                regs.rcx = count;
                                // The operands overlap by one element.
                                (regs.rsi, regs.rdi) = (data + 0x800, data + 0x808);
                                if mode == Mode::Long && !address.is_empty() {
                                    regs.rcx |= high;
                                    regs.rsi |= high;
                                }
                            });
                            let label = format!("{} {bytes:02x?} count={count}", mode.name());
                            let stop = pair.assert_agrees(50, &label);
                            assert_eq!((stop.reason.as_str(), stop.retired), ("end", 2), "{label}");
                        }
                        pc += 0x20;
                    }
                }
            }
        }
    }
}

#[test]
fn string_instructions_match_the_interpreter() {
    for mode in [Mode::Long, Mode::Protected32, Mode::Real16] {
        compare_strings(mode);
    }
}
