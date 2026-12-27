//! Hardware task switches. The expected values follow the Intel SDM 086 Vol. 3A,
//! 9.2 to 9.4 and 9.6, with the field offsets of figures 9-2 and 9-10.

use super::tests::{
    CALLER_STACK, CODE, GDT, GP, HANDLERS, IDT, KERNEL_CODE, KERNEL_DATA, Machine, NP, TASK, TS,
    TSS, UD, USER_CODE, USER_DATA, far_pointer, gate,
};
use crate::flags::bits::{CF, IF, NT, VM};
use rax_state::snapshot::Segment;

/// Selector and TSS of the second task.
const NEXT_TASK: u16 = 0x48;
const NEXT_TSS: u64 = 0x4000;
const NEXT_CODE: u64 = 0x1_4000;
const NEXT_STACK: u64 = 0x2_8000;

const AVAILABLE_32: u64 = 0x89;
const AVAILABLE_16: u64 = 0x81;
const BUSY: u8 = 0x2;
const CR0_TS: u64 = 1 << 3;
const DR6_BT: u64 = 1 << 15;
const DEBUG: u64 = 1;

fn tss_descriptor(limit: u64, access: u64) -> u64 {
    limit | NEXT_TSS << 16 | access << 40
}

/// Type of the TSS descriptor `selector` in the GDT.
fn descriptor_type(machine: &Machine, selector: u16) -> u8 {
    machine.read_u16(GDT + u64::from(selector & !7) + 5) as u8 & 0xF
}

/// Add a second task, whose TSS has the 32-bit format, the flags `rflags` and
/// flat segments of level 0.
fn with_next_task(level: u8, rflags: u64) -> Machine {
    let mut machine = Machine::new(level);
    let descriptor = tss_descriptor(0x67, AVAILABLE_32 | u64::from(level) << 5);
    machine.write_u64(GDT + u64::from(NEXT_TASK), descriptor);
    machine.cpu.sregs.gdt.limit = NEXT_TASK + 7;

    machine.write_u32(NEXT_TSS + 0x20, NEXT_CODE as u32);
    machine.write_u32(NEXT_TSS + 0x24, rflags as u32);
    for index in 0..8 {
        machine.write_u32(
            NEXT_TSS + 0x28 + 4 * index,
            0x1111_1111 * (index as u32 + 1),
        );
    }
    machine.write_u32(NEXT_TSS + 0x38, NEXT_STACK as u32);
    for offset in [0x48, 0x50, 0x54, 0x58, 0x5C] {
        machine.write_u32(NEXT_TSS + offset, u32::from(KERNEL_DATA));
    }
    machine.write_u32(NEXT_TSS + 0x4C, u32::from(KERNEL_CODE));
    machine
}

/// Give every general register of the first task its own value.
fn set_registers(machine: &mut Machine) {
    for index in [0, 1, 2, 3, 5, 6, 7] {
        let value = 0xA0A0_A000 | u64::from(index);
        machine.cpu.set_reg(index, value, 4);
    }
}

#[test]
fn a_jump_saves_the_old_task_and_loads_the_new_one() {
    let mut machine = with_next_task(0, 2 | CF);
    set_registers(&mut machine);
    machine.cpu.regs.rflags = 2 | IF;
    machine.cpu.sregs.dr7 = 0x7FF;
    machine.write_u16(NEXT_TSS, 0x5555);
    machine.step(&far_pointer(0xEA, NEXT_TASK, 0xDEAD_BEEF));

    // The offset of the far pointer has no meaning.
    let cpu = &machine.cpu;
    assert_eq!(cpu.regs.rip, NEXT_CODE);
    assert_eq!(cpu.regs.rflags, 2 | CF);
    for index in [0, 1, 2, 3, 5, 6, 7] {
        let value = 0x1111_1111 * (u64::from(index) + 1);
        assert_eq!(cpu.get_reg(index, 4), value, "register {index}");
    }
    assert_eq!(cpu.regs.rsp, NEXT_STACK);
    assert_eq!(cpu.sregs.cs.selector, KERNEL_CODE);
    assert_eq!(cpu.sregs.ss.selector, KERNEL_DATA);
    assert_eq!(cpu.sregs.tr.selector, NEXT_TASK);
    assert_eq!(cpu.sregs.tr.base, NEXT_TSS);
    assert_ne!(cpu.sregs.cr0 & CR0_TS, 0);
    // The switch clears L0 to L3 and LE.
    assert_eq!(cpu.sregs.dr7, 0x7FF & !0x155);

    assert_eq!(machine.read_u32(TSS + 0x20), CODE as u32 + 7);
    assert_eq!(machine.read_u32(TSS + 0x24), (2 | IF) as u32);
    for index in [0_u32, 1, 2, 3, 5, 6, 7] {
        let saved = machine.read_u32(TSS + 0x28 + 4 * u64::from(index));
        assert_eq!(saved, 0xA0A0_A000 | index, "register {index}");
    }
    assert_eq!(machine.read_u32(TSS + 0x38), CALLER_STACK as u32);
    assert_eq!(machine.read_u16(TSS + 0x4C), KERNEL_CODE);
    assert_eq!(machine.read_u16(TSS + 0x5C), KERNEL_DATA);

    assert_eq!(descriptor_type(&machine, TASK) & BUSY, 0);
    assert_ne!(descriptor_type(&machine, NEXT_TASK) & BUSY, 0);
    assert_eq!(
        machine.read_u16(NEXT_TSS),
        0x5555,
        "only a nested task has a link"
    );
}

#[test]
fn a_call_nests_a_task_until_its_interrupt_return() {
    let mut machine = with_next_task(3, 2);
    machine.step(&far_pointer(0x9A, NEXT_TASK, 0));
    assert_eq!(machine.cpu.regs.rip, NEXT_CODE);
    assert_eq!(machine.cpu.cpl(), 0);
    assert_eq!(machine.cpu.regs.rflags, 2 | NT);
    assert_eq!(machine.read_u16(NEXT_TSS), TASK);
    assert_ne!(descriptor_type(&machine, TASK) & BUSY, 0);
    assert_ne!(descriptor_type(&machine, NEXT_TASK) & BUSY, 0);

    machine.step(&[0xCF]);
    let cpu = &machine.cpu;
    assert_eq!(cpu.regs.rip, CODE + 7);
    assert_eq!(cpu.regs.rsp, CALLER_STACK);
    assert_eq!(cpu.regs.rflags, 2);
    assert_eq!(cpu.cpl(), 3);
    assert_eq!(cpu.sregs.cs.selector, USER_CODE);
    assert_eq!(cpu.sregs.ss.selector, USER_DATA);
    assert_eq!(cpu.sregs.tr.selector, TASK);
    assert_ne!(descriptor_type(&machine, TASK) & BUSY, 0);
    assert_eq!(descriptor_type(&machine, NEXT_TASK) & BUSY, 0);
    // The second task continues behind its IRET, without NT.
    assert_eq!(machine.read_u32(NEXT_TSS + 0x20), NEXT_CODE as u32 + 1);
    assert_eq!(machine.read_u32(NEXT_TSS + 0x24), 2);
}

/// An event through a task gate puts its error code on the new stack.
#[test]
fn a_task_gate_handles_an_exception() {
    // UD2, and MOV DS, AX with a selector behind the limit of the GDT.
    for (code, vector, error_code) in [
        (&[0x0F, 0x0B][..], UD, None),
        (&[0x8E, 0xD8], GP, Some(0x1000)),
    ] {
        let mut machine = with_next_task(3, 2);
        machine.write_u64(IDT + vector * 8, gate(NEXT_TASK, 0, 0, 0x85));
        machine.cpu.regs.rax = 0x1000;
        machine.step(code);
        let cpu = &machine.cpu;
        assert_eq!(cpu.regs.rip, NEXT_CODE, "vector {vector}");
        assert_eq!(cpu.regs.rflags, 2 | NT, "vector {vector}");
        assert_eq!(machine.read_u32(TSS + 0x20), CODE as u32);
        assert_eq!(machine.read_u16(NEXT_TSS), TASK);
        if let Some(error_code) = error_code {
            assert_eq!(cpu.regs.rsp, NEXT_STACK - 4);
            assert_eq!(machine.stack::<1>(), [error_code]);
        } else {
            assert_eq!(cpu.regs.rsp, NEXT_STACK);
        }
    }
}

/// VM in the flags of the TSS makes a task in virtual-8086 mode (Vol. 3B,
/// 22.2.5).
#[test]
fn a_task_can_run_in_virtual_8086_mode() {
    let mut machine = with_next_task(0, 2 | VM);
    machine.write_u32(NEXT_TSS + 0x20, 0x100);
    machine.write_u32(NEXT_TSS + 0x4C, 0x5000);
    machine.write_u32(NEXT_TSS + 0x54, 0x7001);
    machine.step(&far_pointer(0xEA, NEXT_TASK, 0));
    let cpu = &machine.cpu;
    assert!(cpu.in_virtual_8086_mode());
    assert_eq!(cpu.cpl(), 3);
    assert_eq!(cpu.sregs.cs.base, 0x5_0000);
    assert_eq!(cpu.sregs.ds.base, 0x7_0010);
    assert_eq!(cpu.sregs.ds.limit, 0xFFFF);
    assert_eq!(cpu.regs.rip, 0x100);
}

/// A task with the format of the 80286 has 16-bit registers and no FS, GS, CR3
/// and debug trap.
#[test]
fn a_task_can_have_the_16_bit_format() {
    let mut machine = with_next_task(0, 2);
    let descriptor = tss_descriptor(0x2B, AVAILABLE_16);
    machine.write_u64(GDT + u64::from(NEXT_TASK), descriptor);
    machine.write_u16(NEXT_TSS + 0x0E, 0x4000);
    machine.write_u16(NEXT_TSS + 0x10, (2 | CF) as u16);
    for index in 0..8_u16 {
        machine.write_u16(NEXT_TSS + 0x12 + 2 * u64::from(index), 0x1000 + index);
    }
    for (offset, selector) in [
        (0x22, KERNEL_DATA),
        (0x24, KERNEL_CODE),
        (0x26, KERNEL_DATA),
        (0x28, KERNEL_DATA),
        (0x2A, 0),
    ] {
        machine.write_u16(NEXT_TSS + offset, selector);
    }
    machine.step(&far_pointer(0xEA, NEXT_TASK, 0));
    let cpu = &machine.cpu;
    assert_eq!(cpu.regs.rip, 0x4000);
    assert_eq!(cpu.regs.rflags, 2 | CF);
    for index in 0..8 {
        let value = 0x1000 + u64::from(index);
        assert_eq!(cpu.get_reg(index, 2), value, "register {index}");
    }
    assert_eq!(cpu.sregs.ds.selector, KERNEL_DATA);
    assert!(cpu.sregs.fs.unusable && cpu.sregs.gs.unusable);
    // The 32-bit TSS of the old task has all of its registers.
    assert_eq!(machine.read_u32(TSS + 0x38), CALLER_STACK as u32);
}

/// These checks precede the switch, so that the old task has the exception.
#[test]
fn a_switch_checks_the_descriptor_before_it_starts() {
    let selector = u32::from(NEXT_TASK);
    for (name, limit, access, vector) in [
        ("busy", 0x67, AVAILABLE_32 | 2, GP),
        ("not present", 0x67, 0x09, NP),
        ("short", 0x66, AVAILABLE_32, TS),
        ("short 16-bit", 0x2A, AVAILABLE_16, TS),
    ] {
        let mut machine = with_next_task(0, 2);
        let descriptor = tss_descriptor(limit, access);
        machine.write_u64(GDT + u64::from(NEXT_TASK), descriptor);
        machine.step(&far_pointer(0xEA, NEXT_TASK, 0));
        machine.assert_fault(vector, selector, CODE, name);
        assert_eq!(machine.cpu.sregs.tr.selector, TASK, "{name}");
    }

    // A program at level 3 needs a descriptor with DPL 3.
    let mut machine = with_next_task(3, 2);
    let descriptor = tss_descriptor(0x67, AVAILABLE_32);
    machine.write_u64(GDT + u64::from(NEXT_TASK), descriptor);
    machine.step(&far_pointer(0xEA, NEXT_TASK, 0));
    machine.assert_fault(GP, selector, CODE, "DPL 0 at level 3");
}

/// A TSS descriptor is valid only in the GDT (Vol. 3A, 9.2.2): JMP and CALL raise
/// #GP for a selector with its TI flag set.
#[test]
fn a_switch_needs_a_descriptor_in_the_gdt() {
    const LDT: u64 = 0x6000;
    const LOCAL_TASK: u16 = 0x0C;
    for opcode in [0xEA, 0x9A] {
        let mut machine = with_next_task(0, 2);
        let descriptor = tss_descriptor(0x67, AVAILABLE_32);
        machine.write_u64(LDT + u64::from(LOCAL_TASK & !7), descriptor);
        machine.cpu.sregs.ldt = Segment {
            base: LDT,
            limit: 0xF,
            selector: 0x50,
            type_: 2,
            present: true,
            ..Segment::default()
        };
        machine.step(&far_pointer(opcode, LOCAL_TASK, 0));
        let context = format!("{opcode:#x}");
        machine.assert_fault(GP, u32::from(LOCAL_TASK), CODE, &context);
        assert_eq!(machine.cpu.sregs.tr.selector, TASK, "{context}");
    }
}

/// IRET with NT returns only to a busy task.
#[test]
fn a_nested_return_needs_a_busy_task() {
    let mut machine = with_next_task(0, 2);
    machine.cpu.regs.rflags |= NT;
    machine.write_u16(TSS, NEXT_TASK);
    machine.step(&[0xCF]);
    machine.assert_fault(TS, u32::from(NEXT_TASK), CODE, "available task");
}

/// Segment checks follow the switch: the exception belongs to the new task.
#[test]
fn a_segment_fault_occurs_in_the_new_task() {
    for (name, offset, selector, error_code) in [
        ("DS behind the limit of the GDT", 0x54, 0x1003, 0x1000),
        ("SS without a selector", 0x50, 0, 0),
        (
            "a data segment in CS",
            0x4C,
            KERNEL_DATA,
            u32::from(KERNEL_DATA),
        ),
        (
            "an LDT that is a data segment",
            0x60,
            KERNEL_DATA,
            u32::from(KERNEL_DATA),
        ),
    ] {
        let mut machine = with_next_task(0, 2);
        machine.write_u16(NEXT_TSS + offset, selector);
        // The handler has its own task, because the new one lacks a stack.
        machine.write_u64(IDT + TS * 8, gate(NEXT_TASK + 8, 0, 0, 0x85));
        add_handler_task(&mut machine);
        machine.step(&far_pointer(0xEA, NEXT_TASK, 0));

        assert_eq!(machine.cpu.sregs.tr.selector, NEXT_TASK + 8, "{name}");
        assert_eq!(machine.stack::<1>(), [error_code], "{name}");
        assert_eq!(machine.read_u16(HANDLER_TSS), NEXT_TASK, "{name}");
        assert_eq!(
            machine.read_u32(NEXT_TSS + 0x20),
            NEXT_CODE as u32,
            "{name}"
        );
    }
}

/// INT n through a task gate has left the old task behind when the segments of
/// the new one fail. The exception belongs to the first instruction of the new
/// task, and the old one continues behind the INT n.
#[test]
fn a_segment_fault_behind_a_task_gate_keeps_the_instruction_of_the_new_task() {
    const SOFTWARE: u64 = 0x30;
    let mut machine = with_next_task(0, 2);
    machine.write_u16(NEXT_TSS + 0x54, 0x1003);
    machine.write_u64(IDT + SOFTWARE * 8, gate(NEXT_TASK, 0, 0, 0xE5));
    machine.write_u64(IDT + TS * 8, gate(NEXT_TASK + 8, 0, 0, 0x85));
    add_handler_task(&mut machine);
    machine.step(&[0xCD, SOFTWARE as u8]);

    assert_eq!(machine.cpu.sregs.tr.selector, NEXT_TASK + 8);
    assert_eq!(machine.stack::<1>(), [0x1000]);
    assert_eq!(machine.read_u32(TSS + 0x20), CODE as u32 + 2);
    assert_eq!(machine.read_u32(NEXT_TSS + 0x20), NEXT_CODE as u32);
}

const HANDLER_TSS: u64 = 0x5000;

fn add_handler_task(machine: &mut Machine) {
    let descriptor = 0x67 | HANDLER_TSS << 16 | AVAILABLE_32 << 40;
    machine.write_u64(GDT + u64::from(NEXT_TASK) + 8, descriptor);
    machine.cpu.sregs.gdt.limit = NEXT_TASK + 15;
    machine.write_u32(HANDLER_TSS + 0x20, HANDLERS as u32 + 0x800);
    machine.write_u32(HANDLER_TSS + 0x24, 2);
    machine.write_u32(HANDLER_TSS + 0x38, 0x2_C000);
    machine.write_u16(HANDLER_TSS + 0x4C, KERNEL_CODE);
    machine.write_u16(HANDLER_TSS + 0x50, KERNEL_DATA);
}

/// The T flag of a TSS raises #DB before the first instruction of the task
/// (Vol. 3B, 19.3.1.5).
#[test]
fn the_debug_trap_flag_stops_the_new_task() {
    let mut machine = with_next_task(0, 2);
    machine.write_u16(NEXT_TSS + 0x64, 1);
    machine.step(&far_pointer(0xEA, NEXT_TASK, 0));
    assert_eq!(machine.cpu.regs.rip, HANDLERS + DEBUG * 16);
    assert_eq!(machine.stack::<1>(), [NEXT_CODE as u32]);
    assert_ne!(machine.cpu.sregs.dr6 & DR6_BT, 0);
}
