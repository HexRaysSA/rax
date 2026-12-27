//! Far transfers and near branch checks outside 64-bit mode. The expected values
//! follow the operations of the Intel SDM 086 Vol. 2 (CALL, INT n, IRET, JMP and
//! RET) and Vol. 3B, chapter 22.

use super::stack::data_segment;
use crate::cpu::X86_64Vcpu;
use crate::execute::system::x86_real_mode_segment;
use crate::flags::bits::{IF, IOPL_MASK, VM};
use rax_state::snapshot::Segment;
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

pub(super) const GDT: u64 = 0x1000;
pub(super) const IDT: u64 = 0x2000;
pub(super) const TSS: u64 = 0x3000;
pub(super) const CODE: u64 = 0x1_0000;
const GATE_TARGET: u64 = 0x1_1000;
pub(super) const CALLER_STACK: u64 = 0x1_8000;
pub(super) const KERNEL_STACK: u64 = 0x2_0000;
pub(super) const HANDLERS: u64 = 0x3_0000;
const VECTORS: u64 = 0x31;

pub(super) const KERNEL_CODE: u16 = 0x08;
pub(super) const KERNEL_DATA: u16 = 0x10;
pub(super) const USER_CODE: u16 = 0x1B;
pub(super) const USER_DATA: u16 = 0x23;
pub(super) const CONFORMING_CODE: u16 = 0x28;
/// The current task.
pub(super) const TASK: u16 = 0x30;
const CALL_GATE: u16 = 0x3B;
const ABSENT_CODE: u16 = 0x40;

pub(super) const UD: u64 = 6;
pub(super) const TS: u64 = 10;
pub(super) const NP: u64 = 11;
pub(super) const GP: u64 = 13;

/// A flat segment descriptor with 32-bit operands.
fn flat(access: u64) -> u64 {
    0x00CF_0000_0000_FFFF | access << 40
}

pub(super) fn gate(selector: u16, offset: u64, parameters: u64, access: u64) -> u64 {
    (offset & 0xFFFF)
        | u64::from(selector) << 16
        | parameters << 32
        | access << 40
        | (offset >> 16) << 48
}

pub(super) struct Machine {
    pub(super) memory: Arc<GuestMemoryMmap>,
    pub(super) cpu: X86_64Vcpu,
}

impl Machine {
    /// Protected mode without paging at the privilege `level`, which is 0 or 3.
    pub(super) fn new(level: u8) -> Self {
        let memory =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x20_0000)]).unwrap());
        let descriptors = [
            0,
            flat(0x9B),
            flat(0x93),
            flat(0xFB),
            flat(0xF3),
            flat(0x9F),
            0x67 | TSS << 16 | 0x8B << 40,
            gate(KERNEL_CODE, GATE_TARGET, 2, 0xEC),
            flat(0x1B),
        ];
        for (index, raw) in descriptors.into_iter().enumerate() {
            let address = GDT + 8 * index as u64;
            memory.write_obj(raw, GuestAddress(address)).unwrap();
        }
        for vector in 0..VECTORS {
            let raw = gate(KERNEL_CODE, HANDLERS + vector * 16, 0, 0xEE);
            memory
                .write_obj(raw, GuestAddress(IDT + vector * 8))
                .unwrap();
        }
        memory
            .write_obj(KERNEL_STACK as u32, GuestAddress(TSS + 4))
            .unwrap();
        memory
            .write_obj(u32::from(KERNEL_DATA), GuestAddress(TSS + 8))
            .unwrap();

        let mut cpu = X86_64Vcpu::new(0, memory.clone());
        let (code, data) = if level == 0 {
            (KERNEL_CODE, KERNEL_DATA)
        } else {
            (USER_CODE, USER_DATA)
        };
        let segment =
            |selector: u16| data_segment(selector, descriptors[usize::from(selector >> 3)]);
        cpu.sregs.cr0 = 0x11;
        cpu.sregs.cs = segment(code);
        cpu.sregs.ss = segment(data);
        cpu.sregs.ds = segment(data);
        cpu.sregs.es = segment(data);
        cpu.sregs.fs = segment(data);
        cpu.sregs.gs = segment(data);
        cpu.sregs.gdt.base = GDT;
        cpu.sregs.gdt.limit = (descriptors.len() * 8 - 1) as u16;
        cpu.sregs.idt.base = IDT;
        cpu.sregs.idt.limit = (VECTORS * 8 - 1) as u16;
        cpu.sregs.tr = Segment {
            base: TSS,
            limit: 0x67,
            selector: TASK,
            type_: 0xB,
            present: true,
            ..Segment::default()
        };
        cpu.regs.rip = CODE;
        cpu.regs.rsp = CALLER_STACK;
        cpu.regs.rflags = 2;
        Self { memory, cpu }
    }

    /// A task in virtual-8086 mode at 0x5000:0x0100 with the stack 0x6000:0x1000.
    pub(super) fn virtual_8086(iopl: u64) -> Self {
        let mut machine = Self::new(3);
        let cpu = &mut machine.cpu;
        cpu.sregs.cs = x86_real_mode_segment(0x5000, true);
        cpu.sregs.ss = x86_real_mode_segment(0x6000, true);
        cpu.sregs.es = x86_real_mode_segment(0x7001, true);
        cpu.sregs.ds = x86_real_mode_segment(0x7002, true);
        cpu.sregs.fs = x86_real_mode_segment(0x7003, true);
        cpu.sregs.gs = x86_real_mode_segment(0x7004, true);
        cpu.regs.rip = 0x100;
        cpu.regs.rsp = 0x1000;
        cpu.regs.rflags = 2 | VM | IF | iopl << 12;
        machine
    }

    /// Write `code` at CS:EIP and execute one instruction with its exception.
    pub(super) fn step(&mut self, code: &[u8]) {
        let address = self.cpu.sregs.cs.base + self.cpu.regs.rip;
        self.memory
            .write_slice(code, GuestAddress(address))
            .unwrap();
        let exit = self.cpu.step_with_faults().unwrap();
        assert!(exit.is_none(), "{code:02x?}: {exit:?}");
    }

    pub(super) fn set_stack(&mut self, values: &[u32]) {
        let base = self.cpu.sregs.ss.base + self.cpu.regs.rsp;
        for (index, &value) in values.iter().enumerate() {
            let address = GuestAddress(base + 4 * index as u64);
            self.memory.write_obj(value, address).unwrap();
        }
    }

    /// The first `N` doublewords of the stack.
    pub(super) fn stack<const N: usize>(&self) -> [u32; N] {
        let base = self.cpu.sregs.ss.base + self.cpu.regs.rsp;
        std::array::from_fn(|index| {
            let address = GuestAddress(base + 4 * index as u64);
            self.memory.read_obj(address).unwrap()
        })
    }

    /// Check for the handler of `vector`, whose frame has `error_code` and the
    /// address of the instruction that raised the exception.
    pub(super) fn assert_fault(&self, vector: u64, error_code: u32, rip: u64, context: &str) {
        assert_eq!(self.cpu.regs.rip, HANDLERS + vector * 16, "{context}");
        let [code, return_address] = self.stack();
        assert_eq!(code, error_code, "{context}");
        assert_eq!(u64::from(return_address), rip, "{context}");
    }

    /// Like [`Self::assert_fault`], for #UD, which has no error code.
    pub(super) fn assert_undefined(&self, rip: u64, context: &str) {
        assert_eq!(self.cpu.regs.rip, HANDLERS + UD * 16, "{context}");
        let [return_address] = self.stack();
        assert_eq!(u64::from(return_address), rip, "{context}");
    }

    pub(super) fn read_u16(&self, address: u64) -> u16 {
        self.memory.read_obj(GuestAddress(address)).unwrap()
    }

    pub(super) fn read_u32(&self, address: u64) -> u32 {
        self.memory.read_obj(GuestAddress(address)).unwrap()
    }

    pub(super) fn write_u16(&self, address: u64, value: u16) {
        self.memory.write_obj(value, GuestAddress(address)).unwrap();
    }

    pub(super) fn write_u32(&self, address: u64, value: u32) {
        self.memory.write_obj(value, GuestAddress(address)).unwrap();
    }

    pub(super) fn write_u64(&self, address: u64, value: u64) {
        self.memory.write_obj(value, GuestAddress(address)).unwrap();
    }
}

pub(super) fn far_pointer(opcode: u8, selector: u16, offset: u64) -> Vec<u8> {
    let mut code = vec![opcode];
    code.extend((offset as u32).to_le_bytes());
    code.extend(selector.to_le_bytes());
    code
}

#[test]
fn a_far_jump_keeps_the_privilege_level() {
    for (level, selector, loaded) in [
        (3, USER_CODE, USER_CODE),
        (3, CONFORMING_CODE, CONFORMING_CODE | 3),
        (0, KERNEL_CODE, KERNEL_CODE),
    ] {
        let mut machine = Machine::new(level);
        machine.step(&far_pointer(0xEA, selector, 0x1_2345));
        assert_eq!(machine.cpu.regs.rip, 0x1_2345, "{selector:#x}");
        assert_eq!(machine.cpu.sregs.cs.selector, loaded, "{selector:#x}");
        assert_eq!(machine.cpu.cpl(), level, "{selector:#x}");
    }
}

#[test]
fn a_far_jump_checks_its_descriptor() {
    for (level, selector, vector, error_code) in [
        (3, KERNEL_CODE, GP, 0x08),
        (3, USER_DATA, GP, 0x20),
        (3, 0, GP, 0),
        (3, 0x103, GP, 0x100),
        // The code segment of the gate needs the level 3 for a JMP.
        (3, CALL_GATE, GP, 0x08),
        (0, ABSENT_CODE, NP, 0x40),
    ] {
        let mut machine = Machine::new(level);
        machine.step(&far_pointer(0xEA, selector, 0x1_2345));
        machine.assert_fault(vector, error_code, CODE, &format!("{selector:#x}"));
    }
}

#[test]
fn a_call_gate_copies_the_parameters_to_the_inner_stack() {
    let mut machine = Machine::new(3);
    machine.set_stack(&[0x1111, 0x2222]);
    machine.step(&far_pointer(0x9A, CALL_GATE, 0xDEAD_BEEF));

    assert_eq!(machine.cpu.regs.rip, GATE_TARGET);
    assert_eq!(machine.cpu.sregs.cs.selector, KERNEL_CODE);
    assert_eq!(machine.cpu.sregs.ss.selector, KERNEL_DATA);
    assert_eq!(machine.cpu.cpl(), 0);
    assert_eq!(machine.cpu.regs.rsp, KERNEL_STACK - 24);
    let expected = [
        CODE as u32 + 7,
        u32::from(USER_CODE),
        0x1111,
        0x2222,
        CALLER_STACK as u32,
        u32::from(USER_DATA),
    ];
    assert_eq!(machine.stack::<6>(), expected);
}

#[test]
fn an_interrupt_return_enters_virtual_8086_mode() {
    let mut machine = Machine::new(0);
    let image = (VM | IF | 2) as u32;
    machine.set_stack(&[
        0x100, 0x5003, image, 0x1000, 0x6000, 0x7001, 0x7002, 0x7003, 0x7004,
    ]);
    machine.step(&[0xCF]);

    let cpu = &machine.cpu;
    assert!(cpu.in_virtual_8086_mode());
    assert_eq!(cpu.cpl(), 3);
    assert_eq!(cpu.regs.rip, 0x100);
    assert_eq!(cpu.regs.rsp, 0x1000);
    assert_eq!(cpu.regs.rflags, u64::from(image));
    let segments = [
        (&cpu.sregs.cs, 0x5003),
        (&cpu.sregs.ss, 0x6000),
        (&cpu.sregs.es, 0x7001),
        (&cpu.sregs.ds, 0x7002),
        (&cpu.sregs.fs, 0x7003),
        (&cpu.sregs.gs, 0x7004),
    ];
    for (segment, selector) in segments {
        assert_eq!(segment.selector, selector);
        assert_eq!(segment.base, u64::from(selector) << 4);
        assert_eq!(segment.limit, 0xFFFF);
    }
}

#[test]
fn an_interrupt_leaves_virtual_8086_mode_with_its_segments() {
    let mut machine = Machine::virtual_8086(3);
    machine.step(&[0xCD, 0x30]);

    let cpu = &machine.cpu;
    assert_eq!(cpu.regs.rip, HANDLERS + 0x30 * 16);
    assert!(!cpu.in_virtual_8086_mode());
    assert_eq!(cpu.cpl(), 0);
    assert_eq!(cpu.regs.rsp, KERNEL_STACK - 36);
    for segment in [&cpu.sregs.es, &cpu.sregs.ds, &cpu.sregs.fs, &cpu.sregs.gs] {
        assert_eq!(segment.selector, 0);
        assert!(segment.unusable);
    }
    let image = (2 | VM | IF | IOPL_MASK) as u32;
    let expected = [
        0x102, 0x5000, image, 0x1000, 0x6000, 0x7001, 0x7002, 0x7003, 0x7004,
    ];
    assert_eq!(machine.stack::<9>(), expected);
}

#[test]
fn virtual_8086_mode_needs_iopl_3_for_int_and_iret() {
    for code in [&[0xCD, 0x30][..], &[0xCF]] {
        for iopl in 0..3 {
            let mut machine = Machine::virtual_8086(iopl);
            machine.step(code);
            machine.assert_fault(GP, 0, 0x100, &format!("{code:02x?}, IOPL {iopl}"));
        }
    }
}

/// The branch raises #GP(0) and leaves ESP and ECX as they were.
#[test]
fn a_near_branch_checks_the_code_limit_before_it_changes_a_register() {
    for code in [
        // JMP, CALL and JZ rel32, RET, RET 8 and LOOP rel8.
        &[0xE9, 0, 0, 1, 0][..],
        &[0xE8, 0, 0, 1, 0],
        &[0x0F, 0x84, 0, 0, 1, 0],
        &[0xC3],
        &[0xC2, 8, 0],
        &[0xE2, 0x7F],
    ] {
        let mut machine = Machine::new(3);
        machine.cpu.sregs.cs.limit = CODE as u32 + 0x3F;
        machine.cpu.regs.rflags |= crate::flags::bits::ZF;
        machine.cpu.regs.rcx = 5;
        machine.set_stack(&[0x2_0000]);
        machine.step(code);

        machine.assert_fault(GP, 0, CODE, &format!("{code:02x?}"));
        let [_, _, _, _, rsp] = machine.stack();
        assert_eq!(u64::from(rsp), CALLER_STACK, "{code:02x?}");
        assert_eq!(machine.cpu.regs.rcx, 5, "{code:02x?}");
    }
}
