//! Instructions of a user in 32-bit code that the kernel has to see as an
//! exception: far transfers to a wrong segment, INT n through a gate of the kernel
//! and an instruction of more than 15 bytes.
//!
//! The expected vectors and error codes are from the Intel SDM 086: Vol. 2A,
//! CALL, INT n and IRET, Vol. 2B, JMP and RET, and Vol. 3A, Tables 7-4 and 7-5.

use std::sync::Arc;

use rax_contracts::VCpu;
use rax_state::x86_64::Segment;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::X86_64Vcpu;

const GDT: u64 = 0x1000;
const IDT: u64 = 0x2000;
const TSS: u64 = 0x3000;
/// One HLT for each vector.
const HANDLERS: u64 = 0x4000;
const KERNEL_STACK: u64 = 0x6000;
const USER_STACK: u64 = 0x7F00;
const USER_CODE: u64 = 0x9000;
const FAR_POINTER: u64 = 0xA000;
const PAGE_TABLES: u64 = 0x1_0000;
const MEMORY: usize = 0x20_0000;

const KERNEL_CODE: u16 = 0x08;
const USER_SELECTOR: u16 = 0x1B;
const USER_DATA: u16 = 0x23;
const FLAGS: u64 = 0x202;

/// Exception that arrives in the kernel, and the frame on its stack.
#[derive(Debug, PartialEq)]
struct Arrival {
    vector: u64,
    error_code: u64,
    rip: u64,
    cs: u64,
    flags: u64,
    rsp: u64,
    ss: u64,
}

/// CPU at the start of `code` in a 32-bit segment of a user. The kernel is 64-bit
/// code with `is_long`, or 32-bit code without paging.
fn user(code: &[u8], stack: &[u32], far_pointer: &[u8], is_long: bool) -> X86_64Vcpu {
    let memory =
        Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), MEMORY)]).unwrap());
    let write = |value: u64, address: u64| memory.write_obj(value, GuestAddress(address)).unwrap();
    let kernel_code = if is_long {
        0x00AF_9B00_0000_FFFF
    } else {
        0x00CF_9B00_0000_FFFF
    };
    let descriptors = [
        0,
        kernel_code,
        0x00CF_9300_0000_FFFF,
        0x00CF_FB00_0000_FFFF,
        0x00CF_F300_0000_FFFF,
    ];
    for (index, descriptor) in descriptors.into_iter().enumerate() {
        write(descriptor, GDT + 8 * index as u64);
    }
    let gate_size = if is_long { 16 } else { 8 };
    for vector in 0..32 {
        // Gates of the kernel, which INT n of a user cannot use.
        let gate = (HANDLERS + vector) | u64::from(KERNEL_CODE) << 16 | 0x8E00 << 32;
        write(gate, IDT + gate_size * vector);
    }
    memory
        .write_slice(&[0xF4; 32], GuestAddress(HANDLERS))
        .unwrap();
    // The word behind ESP0 is SS0. A 64-bit TSS has RSP0 in both.
    let kernel_stack_segment = if is_long { 0 } else { 0x10 << 32 };
    write(KERNEL_STACK | kernel_stack_segment, TSS + 4);
    for (index, table) in [
        PAGE_TABLES + 0x1000 + 7,
        PAGE_TABLES + 0x2000 + 7,
        0x87, // the first 2 MiB
    ]
    .into_iter()
    .enumerate()
    {
        write(table, PAGE_TABLES + 0x1000 * index as u64);
    }
    memory.write_slice(code, GuestAddress(USER_CODE)).unwrap();
    memory
        .write_slice(far_pointer, GuestAddress(FAR_POINTER))
        .unwrap();
    for (index, word) in stack.iter().enumerate() {
        memory
            .write_obj(*word, GuestAddress(USER_STACK + 4 * index as u64))
            .unwrap();
    }

    let mut cpu = X86_64Vcpu::new(0, memory);
    let sregs = &mut cpu.sregs;
    if is_long {
        (sregs.cr0, sregs.cr3) = (0x8000_0001, PAGE_TABLES);
        (sregs.cr4, sregs.efer) = (0x20, 0x500);
    } else {
        (sregs.cr0, sregs.cr4, sregs.efer) = (1, 0, 0);
    }
    (sregs.gdt.base, sregs.gdt.limit) = (GDT, 0x27);
    (sregs.idt.base, sregs.idt.limit) = (IDT, 0x1FF);
    (sregs.ldt.base, sregs.ldt.limit) = (0, 0);
    sregs.tr = Segment {
        base: TSS,
        limit: 0x67,
        selector: 0x28,
        type_: 11,
        present: true,
        ..Segment::default()
    };
    let segment = |selector, type_| Segment {
        base: 0,
        limit: u32::MAX,
        selector,
        type_,
        present: true,
        dpl: 3,
        db: true,
        s: true,
        g: true,
        ..Segment::default()
    };
    sregs.cs = segment(USER_SELECTOR, 11);
    let data = segment(USER_DATA, 3);
    (sregs.ds, sregs.es, sregs.ss) = (data.clone(), data.clone(), data);
    (cpu.regs.rip, cpu.regs.rsp) = (USER_CODE, USER_STACK);
    cpu.regs.rflags = FLAGS;
    cpu
}

/// Run up to the HLT of a handler.
fn arrival(mut cpu: X86_64Vcpu, is_long: bool) -> Result<Arrival, String> {
    cpu.run().map_err(|error| format!("{error:?}"))?;
    if !cpu.halted || cpu.sregs.cs.selector != KERNEL_CODE {
        return Err(format!("ends at {:#x}", cpu.regs.rip));
    }
    let width = if is_long { 8 } else { 4 };
    let mut frame = [0; 6];
    for (index, word) in frame.iter_mut().enumerate() {
        let address = cpu.regs.rsp + width * index as u64;
        *word = cpu.mmu.read_u64(address, &cpu.sregs).unwrap();
        if !is_long {
            *word &= 0xFFFF_FFFF;
        }
    }
    let [error_code, rip, cs, flags, rsp, ss] = frame;
    Ok(Arrival {
        vector: cpu.regs.rip - 1 - HANDLERS,
        error_code,
        rip,
        cs,
        flags: flags & !0x1_0000, // RF is set for a fault.
        rsp,
        ss,
    })
}

fn general_protection(error_code: u64) -> Arrival {
    Arrival {
        vector: 13,
        error_code,
        rip: USER_CODE,
        cs: USER_SELECTOR.into(),
        flags: FLAGS,
        rsp: USER_STACK,
        ss: USER_DATA.into(),
    }
}

#[test]
fn far_transfers_to_a_wrong_segment_raise_gp() {
    // The selector and the error code: two null selectors, one of a missing LDT,
    // one behind the end of the GDT, and the code of the kernel.
    const SELECTORS: [(u16, u64); 6] = [
        (0, 0),
        (3, 0),
        (0x0F, 0x0C),
        (0x2B, 0x28),
        (KERNEL_CODE, 0x08),
        (KERNEL_CODE | 3, 0x08),
    ];
    let mut failures = Vec::new();
    for is_long in [false, true] {
        for (selector, error_code) in SELECTORS {
            let [low, high] = selector.to_le_bytes();
            let pointer = [0x00, 0x90, 0x00, 0x00, low, high];
            let immediate = |opcode: u8| [&[opcode][..], &pointer].concat();
            let return_frame = [USER_CODE as u32, selector.into(), FLAGS as u32];
            let far_return = [USER_CODE as u32, selector.into(), USER_STACK as u32];
            for (name, code, stack) in [
                ("CALL ptr16:32", immediate(0x9A), &[0; 3]),
                ("CALL m16:32", vec![0xFF, 0x1D, 0, 0xA0, 0, 0], &[0; 3]),
                ("JMP ptr16:32", immediate(0xEA), &[0; 3]),
                ("JMP m16:32", vec![0xFF, 0x2D, 0, 0xA0, 0, 0], &[0; 3]),
                ("RETF", vec![0xCB], &far_return),
                ("RETF imm16", vec![0xCA, 8, 0], &far_return),
                ("IRETD", vec![0xCF], &return_frame),
            ] {
                if name.starts_with("JMP") && selector & !3 == KERNEL_CODE {
                    // JMP keeps the privilege of the user in the segment of the
                    // kernel instead of the exception.
                    continue;
                }
                let cpu = user(&code, stack, &pointer, is_long);
                let found = arrival(cpu, is_long);
                if found != Ok(general_protection(error_code)) {
                    failures.push(format!(
                        "{name} to {selector:#x}, 64-bit kernel {is_long}: {found:x?}"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// INT n is benign with every vector, so that the exception of its gate does not
/// become a double or a triple fault.
#[test]
fn an_interrupt_instruction_cannot_cause_a_double_fault() {
    for is_long in [false, true] {
        for vector in [0, 8, 10, 13, 14, 21] {
            let cpu = user(&[0xCD, vector], &[], &[], is_long);
            assert_eq!(
                arrival(cpu, is_long),
                Ok(general_protection(u64::from(vector) << 3 | 2)),
                "INT {vector}, 64-bit kernel {is_long}"
            );
        }
    }
}

#[test]
fn an_instruction_of_more_than_15_bytes_raises_gp() {
    for is_long in [false, true] {
        for code in [
            [&[0x66; 15][..], &[0x90]].concat(),
            // ADD word [EBX+10h], 1 has five bytes behind the prefixes.
            [&[0x3E; 11][..], &[0x66, 0x81, 0x43, 0x10, 1, 0]].concat(),
            // LOCK ADD byte [EBX], 1
            [&[0x3E; 13][..], &[0xF0, 0x80, 0x03, 1]].concat(),
        ] {
            let cpu = user(&code, &[], &[], is_long);
            assert_eq!(
                arrival(cpu, is_long),
                Ok(general_protection(0)),
                "{code:02x?}, 64-bit kernel {is_long}"
            );
        }
        // 15 bytes are not too many. CLI of a user faults behind them.
        let code = [&[0x66; 14][..], &[0x90, 0xFA]].concat();
        let expected = Arrival {
            rip: USER_CODE + 15,
            ..general_protection(0)
        };
        let cpu = user(&code, &[], &[], is_long);
        assert_eq!(arrival(cpu, is_long), Ok(expected));
    }
}
