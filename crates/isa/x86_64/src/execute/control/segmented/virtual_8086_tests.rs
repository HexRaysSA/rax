//! Instructions and events of virtual-8086 mode. The expected values follow the
//! Intel SDM 086 Vol. 3B, chapter 22, and the "Virtual-8086 Mode Exceptions" of
//! each instruction in Vol. 2.

use super::tests::{
    CONFORMING_CODE, GP, HANDLERS, IDT, KERNEL_CODE, KERNEL_STACK, Machine, TSS, USER_CODE,
    USER_DATA, gate,
};
use crate::execute::system::x86_real_mode_segment;
use crate::flags::bits::{AC, CF, ID, IF, IOPL_MASK, NT, RF, TF, VIF, VIP, VM};
use rax_contracts::{VCpu, VcpuExit};
use rax_state::snapshot::Segment;

const CR4_VME: u64 = 1 << 0;
/// Selector of `Machine::virtual_8086` and the offset of its first instruction.
const CODE_SELECTOR: u32 = 0x5000;
const START: u64 = 0x100;
const STACK: u64 = 0x6_1000;
/// Offset of the I/O permission bit map in the TSS, behind the interrupt
/// redirection bit map.
const IO_MAP: u16 = 0x88;
const REDIRECTION_MAP: u64 = TSS + 0x68;

fn assert_segment(segment: &Segment, selector: u16, context: &str) {
    assert_eq!(segment.selector, selector, "{context}");
    assert_eq!(segment.base, u64::from(selector) << 4, "{context}");
    assert_eq!(segment.limit, 0xFFFF, "{context}");
    assert_eq!(segment.dpl, 3, "{context}");
}

/// Give the TSS an interrupt redirection bit map with every bit clear and an I/O
/// permission bit map for the first 256 ports.
fn add_bit_maps(machine: &mut Machine) {
    machine.write_u16(TSS + 0x66, IO_MAP);
    machine.cpu.sregs.tr.limit = u32::from(IO_MAP) + 32;
    machine.write_u16(TSS + u64::from(IO_MAP) + 32, 0xFFFF);
}

fn with_extensions(iopl: u64) -> Machine {
    let mut machine = Machine::virtual_8086(iopl);
    machine.cpu.sregs.cr4 |= CR4_VME;
    add_bit_maps(&mut machine);
    machine
}

#[test]
fn instructions_of_protected_mode_are_undefined() {
    for (name, code) in [
        ("SLDT", &[0x0F, 0x00, 0xC0][..]),
        ("STR", &[0x0F, 0x00, 0xC8]),
        ("LLDT", &[0x0F, 0x00, 0xD0]),
        ("LTR", &[0x0F, 0x00, 0xD8]),
        ("VERR", &[0x0F, 0x00, 0xE0]),
        ("VERW", &[0x0F, 0x00, 0xE8]),
        ("ARPL", &[0x63, 0xC0]),
        ("LAR", &[0x0F, 0x02, 0xC0]),
        ("LSL", &[0x0F, 0x03, 0xC0]),
        ("SYSCALL", &[0x0F, 0x05]),
        ("SYSRET", &[0x0F, 0x07]),
        ("CLAC", &[0x0F, 0x01, 0xCA]),
        ("STAC", &[0x0F, 0x01, 0xCB]),
        ("MONITOR", &[0x0F, 0x01, 0xC8]),
        ("MWAIT", &[0x0F, 0x01, 0xC9]),
        ("RDFSBASE", &[0xF3, 0x0F, 0xAE, 0xC0]),
        ("WRGSBASE", &[0xF3, 0x0F, 0xAE, 0xD8]),
        ("ANDN", &[0xC4, 0xE2, 0x78, 0xF2, 0xC0]),
        ("VZEROUPPER", &[0xC5, 0xF8, 0x77]),
        ("VMOVAPS", &[0x62, 0xF1, 0x7C, 0x48, 0x28, 0xC1]),
        ("BOUND with a register", &[0x62, 0xC0]),
    ] {
        let mut machine = Machine::virtual_8086(3);
        machine.step(code);
        machine.assert_undefined(START, name);
    }
}

#[test]
fn privileged_instructions_raise_general_protection() {
    for (name, code) in [
        ("HLT", &[0xF4][..]),
        ("CLTS", &[0x0F, 0x06]),
        ("INVD", &[0x0F, 0x08]),
        ("WBINVD", &[0x0F, 0x09]),
        ("LGDT", &[0x0F, 0x01, 0x16, 0x00, 0x02]),
        ("LIDT", &[0x0F, 0x01, 0x1E, 0x00, 0x02]),
        ("LMSW", &[0x0F, 0x01, 0xF0]),
        ("INVLPG", &[0x0F, 0x01, 0x3E, 0x00, 0x02]),
        ("XSETBV", &[0x0F, 0x01, 0xD1]),
        ("MOV from CR0", &[0x0F, 0x20, 0xC0]),
        ("MOV to CR0", &[0x0F, 0x22, 0xC0]),
        ("MOV from DR7", &[0x0F, 0x21, 0xF8]),
        ("MOV to DR7", &[0x0F, 0x23, 0xF8]),
        ("WRMSR", &[0x0F, 0x30]),
        ("RDMSR", &[0x0F, 0x32]),
        ("RDPMC", &[0x0F, 0x33]),
        ("SYSEXIT", &[0x0F, 0x35]),
    ] {
        let mut machine = Machine::virtual_8086(3);
        machine.cpu.sregs.sysenter_cs = u64::from(KERNEL_CODE);
        // OSXSAVE, which XSETBV needs.
        machine.cpu.sregs.cr4 |= 1 << 18;
        machine.step(code);
        machine.assert_fault(GP, 0, START, name);
    }
}

/// Vol. 3B, 22.2.7: only these instructions depend on IOPL.
#[test]
fn iopl_guards_the_instructions_that_change_the_interrupt_flag() {
    for (name, code) in [
        ("CLI", &[0xFA][..]),
        ("STI", &[0xFB]),
        ("PUSHF", &[0x9C]),
        ("PUSHFD", &[0x66, 0x9C]),
        ("POPF", &[0x9D]),
        ("POPFD", &[0x66, 0x9D]),
        ("INT n", &[0xCD, 0x30]),
        ("IRET", &[0xCF]),
        ("IRETD", &[0x66, 0xCF]),
    ] {
        for iopl in 0..3 {
            let mut machine = Machine::virtual_8086(iopl);
            machine.step(code);
            machine.assert_fault(GP, 0, START, &format!("{name}, IOPL {iopl}"));
        }
    }
}

#[test]
fn the_flag_instructions_work_at_iopl_3() {
    let mut machine = Machine::virtual_8086(3);
    machine.step(&[0xFA]);
    assert_eq!(machine.cpu.regs.rflags & IF, 0);
    machine.step(&[0xFB]);
    assert_ne!(machine.cpu.regs.rflags & IF, 0);

    // PUSHFD stores VM and RF as 0.
    machine.step(&[0x66, 0x9C]);
    assert_eq!(machine.cpu.regs.rsp, 0xFFC);
    let image = (2 | IF | IOPL_MASK) as u32;
    assert_eq!(machine.read_u32(STACK - 4), image);

    // POPFD changes neither VM nor IOPL.
    machine.write_u32(STACK - 4, (2 | CF) as u32);
    machine.step(&[0x66, 0x9D]);
    assert_eq!(machine.cpu.regs.rflags, 2 | CF | VM | IOPL_MASK);
}

/// Vol. 2A, IRET, "RETURN-FROM-VIRTUAL-8086-MODE": IRETD loads every flag except
/// VM, IOPL, VIF and VIP, so also RF, which POPFD clears.
#[test]
fn a_wide_interrupt_return_loads_the_resume_flag() {
    let loaded = CF | IF | NT | RF | AC | ID;
    let mut machine = Machine::virtual_8086(3);
    let image = (2 | loaded | VIF | VIP) as u32;
    machine.set_stack(&[0x40, 0x2000, image]);
    machine.step(&[0x66, 0xCF]);
    assert_segment(&machine.cpu.sregs.cs, 0x2000, "IRETD");
    assert_eq!(machine.cpu.regs.rip, 0x40);
    assert_eq!(machine.cpu.regs.rflags, 2 | VM | IOPL_MASK | loaded);
}

/// The I/O permission bit map alone decides about port I/O, for every IOPL.
#[test]
fn port_instructions_depend_on_the_permission_bit_map() {
    for iopl in [0, 3] {
        let mut machine = Machine::virtual_8086(iopl);
        // OUT 0x40, AL. A map base behind the limit means that all ports are denied.
        machine.write_u16(TSS + 0x66, 0x68);
        machine.step(&[0xE6, 0x40]);
        machine.assert_fault(GP, 0, START, "no bit map");

        let mut machine = Machine::virtual_8086(iopl);
        add_bit_maps(&mut machine);
        machine.write_u16(TSS + u64::from(IO_MAP) + 8, 1);
        machine.step(&[0xE6, 0x40]);
        machine.assert_fault(GP, 0, START, "denied port");

        let mut machine = Machine::virtual_8086(iopl);
        add_bit_maps(&mut machine);
        let cs = machine.cpu.sregs.cs.base;
        machine.write_u16(cs + START, 0x40E6);
        let exit = machine.cpu.step_with_faults().unwrap();
        assert!(
            matches!(exit, Some(VcpuExit::IoOut { port: 0x40, .. })),
            "{exit:?}"
        );
    }
}

#[test]
fn segment_loads_take_the_base_from_the_selector() {
    // MOV DS, AX.
    let mut machine = Machine::virtual_8086(0);
    machine.cpu.regs.rax = 0x1234;
    machine.step(&[0x8E, 0xD8]);
    assert_segment(&machine.cpu.sregs.ds, 0x1234, "MOV DS");

    // POP ES and POP FS.
    for (name, code) in [("POP ES", &[0x07][..]), ("POP FS", &[0x0F, 0xA1])] {
        let mut machine = Machine::virtual_8086(0);
        machine.write_u16(STACK, 0x4321);
        machine.step(code);
        let sregs = &machine.cpu.sregs;
        let segment = if code.len() == 1 {
            &sregs.es
        } else {
            &sregs.fs
        };
        assert_segment(segment, 0x4321, name);
        assert_eq!(machine.cpu.regs.rsp, 0x1002, "{name}");
    }

    // LSS SP, [0x200].
    let mut machine = Machine::virtual_8086(0);
    let data = machine.cpu.sregs.ds.base + 0x200;
    machine.write_u32(data, 0x4000_0800);
    machine.step(&[0x0F, 0xB2, 0x26, 0x00, 0x02]);
    assert_segment(&machine.cpu.sregs.ss, 0x4000, "LSS");
    assert_eq!(machine.cpu.regs.rsp, 0x0800);
}

#[test]
fn far_transfers_take_the_base_from_the_selector() {
    // JMP 0x2000:0x0010.
    let mut machine = Machine::virtual_8086(0);
    machine.step(&[0xEA, 0x10, 0x00, 0x00, 0x20]);
    assert_segment(&machine.cpu.sregs.cs, 0x2000, "JMP");
    assert_eq!(machine.cpu.regs.rip, 0x10);

    // CALL 0x2000:0x0010 and RETF.
    let mut machine = Machine::virtual_8086(0);
    machine.step(&[0x9A, 0x10, 0x00, 0x00, 0x20]);
    assert_segment(&machine.cpu.sregs.cs, 0x2000, "CALL");
    assert_eq!(machine.cpu.regs.rsp, 0xFFC);
    assert_eq!(machine.read_u32(STACK - 4), CODE_SELECTOR << 16 | 0x105);
    machine.step(&[0xCB]);
    assert_segment(&machine.cpu.sregs.cs, CODE_SELECTOR as u16, "RETF");
    assert_eq!(machine.cpu.regs.rip, 0x105);
    assert_eq!(machine.cpu.regs.rsp, 0x1000);
}

/// An exception and an external interrupt enter a handler at level 0, for every
/// IOPL.
#[test]
fn events_leave_through_the_idt() {
    for iopl in 0..4 {
        // DIV by zero.
        let mut machine = Machine::virtual_8086(iopl);
        machine.cpu.regs.rcx = 0;
        machine.step(&[0xF6, 0xF1]);
        assert_eq!(machine.cpu.regs.rip, HANDLERS);
        let [rip, cs, flags, rsp, ss, es, ds, fs, gs] = machine.stack();
        assert_eq!([rip, cs], [START as u32, CODE_SELECTOR]);
        assert_eq!(u64::from(flags), 2 | VM | IF | iopl << 12);
        assert_eq!([rsp, ss], [0x1000, 0x6000]);
        assert_eq!([es, ds, fs, gs], [0x7001, 0x7002, 0x7003, 0x7004]);

        let mut machine = Machine::virtual_8086(iopl);
        assert!(machine.cpu.inject_interrupt(0x20).unwrap());
        assert_eq!(machine.cpu.regs.rip, HANDLERS + 0x20 * 16);
        assert_eq!(machine.cpu.regs.rsp, KERNEL_STACK - 36);
        assert_eq!(machine.cpu.regs.rflags & VM, 0);
    }
}

/// Vol. 2A, INT n: a handler for virtual-8086 mode runs in a nonconforming code
/// segment at level 0.
#[test]
fn the_handler_of_an_event_needs_level_0() {
    let mut machine = Machine::virtual_8086(3);
    let raw = gate(CONFORMING_CODE, HANDLERS, 0, 0xEE);
    machine.write_u64(IDT + 0x30 * 8, raw);
    machine.step(&[0xCD, 0x30]);
    machine.assert_fault(GP, u32::from(CONFORMING_CODE), START, "conforming");
}

/// An IRET at level 3 ignores VM in the image.
#[test]
fn only_level_0_enters_the_mode() {
    let mut machine = Machine::new(3);
    let image = (2 | VM) as u32;
    let (code, stack) = (u32::from(USER_CODE), u32::from(USER_DATA));
    machine.set_stack(&[0x1_2000, code, image, 0, stack]);
    machine.step(&[0xCF]);
    assert_eq!(machine.cpu.regs.rip, 0x1_2000);
    assert_eq!(machine.cpu.regs.rflags & VM, 0);
    assert_eq!(machine.cpu.sregs.cs.selector, USER_CODE);
}

// ---------------------------------------------------------------------
// Virtual mode extensions
// ---------------------------------------------------------------------

/// Vol. 3B, table 22-2, methods 5 and 6: with a clear bit in the redirection bit
/// map, INT n enters the 8086 handler. VIF stands for IF below IOPL 3.
#[test]
fn a_redirected_interrupt_enters_the_8086_handler() {
    for (iopl, rflags, image, after) in [
        (3, IF | TF, IF | IOPL_MASK | TF, 0),
        (0, IF | VIF, IF | IOPL_MASK, IF),
        (0, IF, IOPL_MASK, IF),
        (2, VIF, IF | IOPL_MASK, 0),
    ] {
        let mut machine = with_extensions(iopl);
        machine.write_u32(0x21 * 4, 0x2000_0040);
        // A set TF would raise #DB after an instruction without its own event.
        machine.cpu.regs.rflags = 2 | VM | iopl << 12 | rflags;
        machine.step(&[0xCD, 0x21]);

        let context = format!("IOPL {iopl}, flags {rflags:#x}");
        let cpu = &machine.cpu;
        assert_segment(&cpu.sregs.cs, 0x2000, &context);
        assert_eq!(cpu.regs.rip, 0x40, "{context}");
        assert_eq!(cpu.regs.rsp, 0xFFA, "{context}");
        assert_eq!(cpu.regs.rflags, 2 | VM | iopl << 12 | after, "{context}");
        assert_eq!(machine.read_u16(STACK - 6), 0x102, "{context}");
        assert_eq!(machine.read_u16(STACK - 4), 0x5000, "{context}");
        let pushed = u64::from(machine.read_u16(STACK - 2));
        assert_eq!(pushed, 2 | image, "{context}");
    }
}

/// Table 22-2, methods 2 and 4: with a set bit, the interrupt goes to protected
/// mode at IOPL 3 and raises #GP(0) at the others.
#[test]
fn a_set_redirection_bit_sends_the_interrupt_to_protected_mode() {
    for iopl in 0..4 {
        let mut machine = with_extensions(iopl);
        machine.write_u16(REDIRECTION_MAP + (0x30 >> 3), 1);
        machine.step(&[0xCD, 0x30]);
        if iopl == 3 {
            assert_eq!(machine.cpu.regs.rip, HANDLERS + 0x30 * 16);
            assert_eq!(machine.stack::<1>(), [0x102]);
        } else {
            machine.assert_fault(GP, 0, START, &format!("IOPL {iopl}"));
        }
    }
}

#[test]
fn the_flag_instructions_use_the_virtual_interrupt_flag() {
    for iopl in 0..3 {
        let base = 2 | VM | IF | iopl << 12;
        let mut machine = with_extensions(iopl);
        // STI, PUSHF, CLI, POPF.
        machine.step(&[0xFB]);
        assert_eq!(machine.cpu.regs.rflags, base | VIF);
        machine.step(&[0x9C]);
        let image = u64::from(machine.read_u16(STACK - 2));
        assert_eq!(image, 2 | IF | IOPL_MASK);
        machine.step(&[0xFA]);
        assert_eq!(machine.cpu.regs.rflags, base);
        machine.step(&[0x9D]);
        assert_eq!(machine.cpu.regs.rflags, base | VIF);

        // The forms with 32-bit operands have no virtual interrupt flag.
        for code in [[0x66, 0x9C], [0x66, 0x9D]] {
            let mut machine = with_extensions(iopl);
            machine.step(&code);
            machine.assert_fault(GP, 0, START, &format!("{code:02x?}"));
        }
        // A pending interrupt lets the monitor see that the program enables it.
        let mut machine = with_extensions(iopl);
        machine.cpu.regs.rflags |= VIP;
        machine.step(&[0xFB]);
        machine.assert_fault(GP, 0, START, "STI with VIP");
    }
}

/// Vol. 3B, 22.3.3.5: the IRET of a handler that INT n has entered below IOPL 3
/// takes VIF from the position of IF.
#[test]
fn an_8086_handler_returns_with_the_virtual_interrupt_flag() {
    let mut machine = with_extensions(0);
    machine.write_u32(0x21 * 4, 0x2000_0040);
    machine.cpu.regs.rflags |= VIF | CF;
    let before = machine.cpu.regs.rflags;
    machine.step(&[0xCD, 0x21]);
    machine.step(&[0xCF]);
    assert_segment(&machine.cpu.sregs.cs, CODE_SELECTOR as u16, "IRET");
    assert_eq!(machine.cpu.regs.rip, 0x102);
    assert_eq!(machine.cpu.regs.rsp, 0x1000);
    assert_eq!(machine.cpu.regs.rflags, before);
}

// ---------------------------------------------------------------------
// Paging
// ---------------------------------------------------------------------

/// The mode runs at level 3, so that a supervisor page raises #PF with U = 1.
#[test]
fn accesses_have_the_rights_of_a_user() {
    const DIRECTORY: u32 = 0x10_0000;
    const TABLE: u32 = 0x10_1000;
    const PRESENT_WRITABLE: u32 = 0b011;
    const USER: u32 = 0b100;
    const PAGE_FAULT: u64 = 14;
    const SUPERVISOR_PAGE: u32 = 0x7_1000;

    // MOV AL, [0] and MOV [0], AL.
    for (code, error_code) in [([0xA0, 0, 0], 0b101), ([0xA2, 0, 0], 0b111)] {
        let mut machine = Machine::virtual_8086(0);
        let entry = TABLE | PRESENT_WRITABLE | USER;
        machine.write_u32(u64::from(DIRECTORY), entry);
        for page in 0..0x100 {
            let address = page << 12;
            let user = if address == SUPERVISOR_PAGE { 0 } else { USER };
            let entry = address | PRESENT_WRITABLE | user;
            machine.write_u32(u64::from(TABLE + page * 4), entry);
        }
        let sregs = &mut machine.cpu.sregs;
        sregs.cr3 = u64::from(DIRECTORY);
        sregs.cr0 |= 1 << 31;
        sregs.ds = x86_real_mode_segment((SUPERVISOR_PAGE >> 4) as u16, true);

        machine.step(&code);
        let context = format!("{code:02x?}");
        machine.assert_fault(PAGE_FAULT, error_code, START, &context);
        assert_eq!(machine.cpu.sregs.cr2, u64::from(SUPERVISOR_PAGE));
    }
}
