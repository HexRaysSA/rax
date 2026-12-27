//! A 32-bit program at CPL 3 and a kernel at CPL 0 that take turns within one
//! chain of regions. The rights of a page and the alignment checks depend on the
//! CPL, so native code of one level must not use what the other one has found.

use vm_memory::{Bytes, GuestAddress};

use super::census::machine::{Machine, Mode};
use super::virtual_8086::{
    GDT, HANDLER_SIZE, HANDLERS, IDT, MONITOR_DATA, MONITOR_STACK, PAGE_FAULT, PAGE_FAULTS,
    interrupt_gate, protect_the_monitor, run_to_the_end,
};
use crate::flags::bits::AC;
use crate::privilege::CR0_AM;

const TSS: u64 = 0x1_0000;
const ALIGNMENT_CHECK: usize = 17;
const KERNEL_CALL: usize = 0x30;
const VECTORS: usize = KERNEL_CALL + 1;

/// Counter of the kernel for alignment checks, in the page of its stack.
const ALIGNMENT_CHECKS: u64 = PAGE_FAULTS + 4;
/// Data of the kernel, in a page that the program cannot access.
const KERNEL_DATA: u64 = 0x3_1000;
/// Unaligned counter of the kernel for its calls.
const KERNEL_CALLS: u64 = KERNEL_DATA + 0x11;

/// Pages of the program.
const CODE: u64 = 0x4_0000;
const DATA: u64 = 0x5_0000;
const STACK: u64 = 0x6_0000;
const USER_CODE: u16 = 0x23;
const USER_DATA: u16 = 0x2B;

const PASSES: u64 = 2000;

/// `opcode` and a ModRM byte with an absolute address.
fn absolute(opcode: &[u8], address: u64) -> Vec<u8> {
    [opcode, &(address as u32).to_le_bytes()].concat()
}

/// Every pass toggles EFLAGS.AC. The accesses that can fault have six bytes, so
/// that the kernel can skip them.
fn program() -> Vec<u8> {
    let mut code = [
        absolute(&[0x89, 0x0D], DATA), // MOV [DATA], ECX
        vec![0xCD, KERNEL_CALL as u8],
        absolute(&[0x89, 0x0D], KERNEL_DATA), // MOV [KERNEL_DATA], ECX
        vec![0x9C],                           // PUSHFD
        // XOR DWORD [ESP], AC
        [&[0x81, 0x34, 0x24][..], &(AC as u32).to_le_bytes()].concat(),
        vec![0x9D],                        // POPFD
        absolute(&[0x89, 0x0D], DATA + 5), // MOV [DATA + 5], ECX
        vec![0xCD, KERNEL_CALL as u8],
        absolute(&[0x03, 0x1D], DATA + 5), // ADD EBX, [DATA + 5]
        vec![0x49],                        // DEC ECX
    ]
    .concat();
    let next = code.len() + 6;
    code.extend([0x0F, 0x85]); // JNZ to the start
    code.extend((-(next as i32)).to_le_bytes());
    code.extend([0x0F, 0x0B]); // UD2
    code
}

fn machine() -> Machine {
    let mut machine = Machine::new(Mode::Protected32);
    let write = |address: u64, bytes: &[u8]| {
        machine
            .memory
            .write_slice(bytes, GuestAddress(address))
            .unwrap();
    };

    let descriptors = [
        0_u64,
        0x00CF_9B00_0000_FFFF,
        0x00CF_9300_0000_FFFF,
        0,
        0x00CF_FB00_0000_FFFF,
        0x00CF_F300_0000_FFFF,
    ];
    write(GDT, descriptors.map(u64::to_le_bytes).as_flattened());
    // ADD ESP, 4; ADD DWORD [ESP], 6; INC DWORD [counter]; IRETD
    let skip_and_count = |counter| {
        let mut code = vec![0x83, 0xC4, 0x04, 0x83, 0x04, 0x24, 0x06];
        code.extend(absolute(&[0xFF, 0x05], counter));
        code.push(0xCF);
        code
    };
    for vector in 0..VECTORS {
        let handler = HANDLERS + vector as u64 * HANDLER_SIZE;
        let gate = interrupt_gate(handler).to_le_bytes();
        write(IDT + 8 * vector as u64, &gate);
        let code = match vector {
            PAGE_FAULT => skip_and_count(PAGE_FAULTS),
            ALIGNMENT_CHECK => skip_and_count(ALIGNMENT_CHECKS),
            // INC DWORD [KERNEL_CALLS]; IRETD
            KERNEL_CALL => [absolute(&[0xFF, 0x05], KERNEL_CALLS), vec![0xCF]].concat(),
            // HLT
            _ => vec![0xF4],
        };
        write(handler, &code);
    }
    write(TSS + 4, &MONITOR_STACK.to_le_bytes());
    write(TSS + 8, &MONITOR_DATA.to_le_bytes());
    for counter in [PAGE_FAULTS, ALIGNMENT_CHECKS, KERNEL_CALLS] {
        write(counter, &[0; 4]);
    }
    write(CODE, &program());

    protect_the_monitor(&mut machine);
    let cpu = &mut machine.cpu;
    let sregs = &mut cpu.sregs;
    sregs.cr0 |= CR0_AM;
    (sregs.gdt.base, sregs.gdt.limit) = (GDT, 8 * 6 - 1);
    (sregs.idt.base, sregs.idt.limit) = (IDT, 8 * VECTORS as u16 - 1);
    // The task register needs a selector, but nothing reads its descriptor.
    (sregs.tr.base, sregs.tr.limit, sregs.tr.selector) = (TSS, 0x67, 0x18);
    sregs.cs.selector = USER_CODE;
    sregs.cs.dpl = 3;
    for segment in [
        &mut sregs.ss,
        &mut sregs.ds,
        &mut sregs.es,
        &mut sregs.fs,
        &mut sregs.gs,
    ] {
        segment.selector = USER_DATA;
        segment.dpl = 3;
    }
    cpu.regs.rip = CODE;
    cpu.regs.rsp = STACK;
    cpu.regs.rbx = 0;
    cpu.regs.rcx = PASSES;
    machine
}

#[test]
fn every_level_has_its_own_rights_and_alignment_checks() {
    let machine = run_to_the_end(machine, "CPL 3 and 0");
    let read = |address| -> u64 {
        let value: u32 = machine.memory.read_obj(GuestAddress(address)).unwrap();
        value.into()
    };
    // The kernel accesses its page and its unaligned counter in every call.
    assert_eq!(read(KERNEL_CALLS), 2 * PASSES);
    assert_eq!(read(PAGE_FAULTS), PASSES);
    // AC is set in every second pass, which has two unaligned accesses.
    assert_eq!(read(ALIGNMENT_CHECKS), PASSES);
    // The other passes add ECX: the sum of the odd numbers up to PASSES.
    assert_eq!(machine.cpu.regs.rbx, (PASSES / 2).pow(2));
}
