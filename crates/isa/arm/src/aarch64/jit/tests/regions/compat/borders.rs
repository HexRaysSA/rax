//! What the CPU does for a program in AArch32 state and what native code of an AArch32
//! CPU knows nothing about: breakpoints, allocation tags, the end of the address space and
//! the calls of the kernel.

use std::collections::BTreeMap;

use super::*;
use crate::aarch64::jit::tests::regions::tags::{GRANULE, Route, TOP_BYTE_IGNORED, add_tags};
use rax_model_arm::common::cpu::CpuExit;

/// `sub x20, x20, #1; cbz x20, .+8; eret`, whose end is behind the last instruction.
const COUNT_AND_RETURN: [u32; 3] = [0xd100_0694, 0xb400_0054, ERET];

fn bytes_of(program: &[u32]) -> Vec<u8> {
    program.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// A CPU whose kernel returns to the A32 `program` at [`TARGET`].
fn kernel_with(cpu: &mut AArch64Cpu, handler: &[u32], program: &[u32]) {
    write_handler(cpu, FROM_LOWER, handler);
    write_program(cpu, TARGET, &bytes_of(program));
    cpu.sysregs.el1.elr = TARGET;
    cpu.sysregs.el1.spsr = A32;
}

/// The kernel sets a breakpoint and takes it away at the breakpoint exception. The
/// program calls it to have the breakpoint again.
#[test]
fn a_breakpoint_of_the_kernel_stops_a_32_bit_program() {
    const TOGGLE: [u32; 3] = [
        0xd530_0249, // mrs x9, mdscr_el1
        0xd271_0129, // eor x9, x9, #0x8000: MDE
        0xd510_0249, // msr mdscr_el1, x9
    ];
    let handler = [&TOGGLE[..], &COUNT_AND_RETURN].concat();
    let program = [
        0xe280_0001, // add r0, r0, #1
        0xe281_1001, // add r1, r1, #1
        0xe282_2001, // add r2, r2, #1
        0xef00_0000, // svc #0
        0xeaff_fffa, // b .-16
    ];
    let stop = VECTORS + FROM_LOWER + 4 * handler.len() as u64;
    let setup = Setup::at(1);
    let budgets = [400, 1, 2, 3, 7];
    let cpu = compare_calls("breakpoint", setup, &[ERET], stop, &budgets, |cpu| {
        kernel_with(cpu, &handler, &program);
        cpu.sysregs.dbgbvr[0] = TARGET + 8;
        // Enabled for EL0 and all bytes of the instruction.
        cpu.sysregs.dbgbcr[0] = 0xf << 5 | 2 << 1 | 1;
        cpu.sysregs.mdscr_el1 = 1 << 15;
        for register in 0..3 {
            cpu.set_x(register, 0);
        }
    });
    // Every other exception is a call, behind which nothing has executed.
    let calls = [0, 1, 2].map(|register| cpu.get_x(register));
    assert_eq!(calls, [ROUNDS / 2; 3]);
    let stats = cpu.jit.stats.as_ref().unwrap();
    assert!(stats.compat.native_instructions > 0, "{:?}", stats.compat);
}

/// The breakpoint of a debugger ends the call in front of its instruction.
#[test]
fn a_breakpoint_of_a_debugger_stops_a_32_bit_program() {
    let program = [
        0xe280_0001, // add r0, r0, #1
        0xe281_1001, // add r1, r1, #1
        0xeaff_fffc, // b .-8
    ];
    let mut cpu = Setup::at(1).cpu(&[ERET], true);
    kernel_with(&mut cpu, &[ERET], &program);
    cpu.jit_configure_compat(1, false);
    cpu.set_x(1, 0);
    while cpu.instruction_count() < 1000 {
        cpu.step_system_accelerated(300).0.unwrap();
    }
    assert!(cpu.jit.stats.as_ref().unwrap().compat.native_instructions > 900);
    cpu.breakpoints.insert(TARGET + 4);
    loop {
        let before = (cpu.get_x(0), cpu.get_x(1));
        let (outcome, attempts) = cpu.step_system_accelerated(300);
        if cpu.get_pc() == TARGET + 4 {
            assert!(outcome.is_err() || outcome != Ok(CpuExit::Continue) || attempts < 300);
            break;
        }
        assert!(
            before.0 + 1 >= cpu.get_x(0),
            "it has gone past the breakpoint"
        );
    }
    assert_eq!(cpu.get_x(0), cpu.get_x(1) + 1);
    cpu.breakpoints.clear();
    let native = |cpu: &AArch64Cpu| cpu.jit.stats.as_ref().unwrap().compat.native_instructions;
    let before = native(&cpu);
    cpu.step_system_accelerated(300).0.unwrap();
    assert!(native(&cpu) > before + 200, "native code again");
}

/// A program at EL0 has no SPSR, and the kernel can trap the reads of others.
#[test]
fn a_refused_read_of_a_status_register_ends_the_stay() {
    for (name, word, class) in [
        ("mrs r2, spsr", 0xe14f_2000, 0x00),
        ("vmrs r2, fpscr", 0xeef1_2a10, 0x07),
        ("mrrc p15, 1, r2, r3, c14", 0xec53_2f1e, 0x04),
    ] {
        // The handler returns behind the instruction.
        let skip = [
            0xd538_4029, // mrs x9, elr_el1
            0x9100_1129, // add x9, x9, #4
            0xd518_4029, // msr elr_el1, x9
        ];
        let handler = [&skip[..], &COUNT_AND_RETURN].concat();
        let program = [
            0xe280_0001, // add r0, r0, #1
            word,
            0xe281_1001, // add r1, r1, #1
            0xeaff_fffb, // b .-12
        ];
        let stop = VECTORS + FROM_LOWER + 4 * handler.len() as u64;
        let budgets = [400, 2, 3, 7];
        let cpu = compare_calls(name, Setup::at(1), &[ERET], stop, &budgets, |cpu| {
            kernel_with(cpu, &handler, &program);
            cpu.jit_configure_compat(1, false);
            cpu.sysregs.el1.cpacr = 0;
            cpu.sysregs.cntkctl_el1 = 0;
            cpu.set_x(0, 0);
        });
        assert_eq!(exception_class(&cpu), class, "{name}");
        assert_eq!(
            [0, 1].map(|index| cpu.get_x(index)),
            [ROUNDS, ROUNDS - 1],
            "{name}"
        );
    }
}

/// Accesses in AArch32 state are unchecked, and an address has no place for a tag.
#[test]
fn a_32_bit_program_compares_no_tags() {
    let program = [
        0xe591_2000, // ldr r2, [r1]
        0xe080_0002, // add r0, r0, r2
        0xe581_0010, // str r0, [r1, #16]
        0xe1c1_42d0, // ldrd r4, r5, [r1, #32]
        0xe191_2f9f, // ldrex r2, [r1]
        0xe181_3f92, // strex r3, r2, [r1]
        0xe891_00c0, // ldm r1, {r6, r7}
        0xef00_0000, // svc #0
        0xeaff_fff6, // b .-32
    ];
    let stop = VECTORS + FROM_LOWER + 4 * COUNT_AND_RETURN.len() as u64;
    let page = USER_DATA / GRANULE..(USER_DATA + 0x1000) / GRANULE;
    for route in Route::ALL {
        let context = format!("{route:?}");
        let budgets = [400, 2, 3, 7];
        let cpu = compare_calls(&context, Setup::at(1), &[ERET], stop, &budgets, |cpu| {
            let tags: BTreeMap<u64, u8> = page
                .clone()
                .map(|granule| (granule, (granule % 15 + 1) as u8))
                .collect();
            add_tags(cpu, tags, true, route);
            cpu.sysregs.el1.tcr |= TOP_BYTE_IGNORED;
            cpu.update_mmu_config();
            kernel_with(cpu, &COUNT_AND_RETURN, &program);
            cpu.jit_configure_compat(1, false);
            cpu.set_x(1, USER_DATA + 0x140);
        });
        let calls = exception_class(&cpu);
        assert_eq!(calls, 0x11, "{context}: another exception than the call");
        assert_eq!(cpu.get_x(3) as u32, 0, "{context}: STREX has failed");
    }
}

/// The two halves of a T32 instruction can be in different pages. The kernel maps the second
/// one at the abort and takes it away at the call.
#[test]
fn a_t32_instruction_faults_at_the_page_of_its_second_half() {
    const SECOND_PAGE: u64 = TARGET + 0x1000;
    const START: u64 = TARGET + 0xff0;
    const INSTRUCTION: u64 = TARGET + 0xffe;
    /// Where EL1 sees the level 3 table.
    const TABLE: u64 = UNMAPPED;
    const NOT_EXECUTABLE: u64 = 1 << 54;
    /// An abort of an instruction at EL0 with IL.
    const INSTRUCTION_ABORT: u64 = 0x20 << 26 | 1 << 25;
    let handler = [
        0xf940_02a9, // ldr x9, [x21]
        0xca16_0129, // eor x9, x9, x22
        0xf900_02a9, // str x9, [x21]
        0xd503_3b9f, // dsb ish
        0xd508_871f, // tlbi vmalle1
        0xd503_3b9f, // dsb ish
        0xd503_3fdf, // isb
    ];
    let handler = [&handler[..], &COUNT_AND_RETURN].concat();
    // START: adds r1, #1; svc #0; b.n INSTRUCTION; four NOP;
    // INSTRUCTION: add.w r0, r0, #1; b.n START
    let program = [
        0x3101_u16, 0xdf00, 0xe003, 0xbf00, 0xbf00, 0xbf00, 0xbf00, 0xf100, 0x0001, 0xe7f5,
    ];
    let program = program.map(u16::to_le_bytes).concat();
    let stop = VECTORS + FROM_LOWER + 4 * handler.len() as u64;
    let descriptor = (PHYSICAL + SECOND_PAGE) | PAGE | READ_WRITE;
    for (name, before, change, status) in [
        ("unmapped", 0, descriptor, 0b00_0111),
        (
            "not executable",
            descriptor | NOT_EXECUTABLE,
            NOT_EXECUTABLE,
            0b00_1111,
        ),
    ] {
        let budgets = [400, 1, 2, 3, 7];
        let cpu = compare_calls(name, Setup::at(1), &[ERET], stop, &budgets, |cpu| {
            write_handler(cpu, FROM_LOWER, &handler);
            write_program(cpu, START, &program);
            let memory = cpu.memory.as_mut();
            map_page(memory, TABLE, LEVEL3_TABLE | PAGE | KERNEL_READ_WRITE);
            map_page(memory, SECOND_PAGE, before);
            cpu.sysregs.el1.elr = INSTRUCTION;
            cpu.sysregs.el1.spsr = T32;
            cpu.jit_configure_compat(1, false);
            for (register, value) in [
                (1, 0),
                // The last exception is an abort.
                (20, ROUNDS - 1),
                (21, TABLE + (SECOND_PAGE >> 12) * 8),
                (22, change),
            ] {
                cpu.set_x(register, value);
            }
        });
        let el1 = &cpu.sysregs.el1;
        assert_eq!(el1.esr, INSTRUCTION_ABORT | status, "{name}");
        assert_eq!([el1.far, el1.elr], [SECOND_PAGE, INSTRUCTION], "{name}");
        assert_eq!(el1.spsr, T32, "{name}");
        let completed = [0, 1].map(|register| cpu.get_x(register));
        assert_eq!(completed, [ROUNDS / 2 - 1; 2], "{name}");
        let compat = cpu.jit.stats.as_ref().unwrap().compat;
        assert!(compat.native_instructions > 0, "{name}: {compat:?}");
    }
}

/// The kernel gets the low 16 bits of the number in a call and the length of the instruction.
#[test]
fn a_call_reports_its_number_and_its_length() {
    const CALL: u64 = 0x11 << 26;
    const IS_32_BITS: u64 = 1 << 25;
    let stop = VECTORS + FROM_LOWER + 4 * COUNT_AND_RETURN.len() as u64;
    for (name, program, state, syndrome) in [
        (
            "add r0, r0, #1; svc #0x123456; b .-8",
            [0xe280_0001_u32, 0xef12_3456, 0xeaff_fffc],
            A32,
            CALL | IS_32_BITS | 0x3456,
        ),
        // The IL bit is clear behind an instruction of two bytes.
        (
            "add.w r0, r0, #1; svc #0xfe; b.n .-6",
            [0x0001_f100, 0xe7fb_dffe, 0xbf00_bf00],
            T32,
            CALL | 0xfe,
        ),
    ] {
        let budgets = [400, 1, 2, 3, 7];
        let cpu = compare_calls(name, Setup::at(1), &[ERET], stop, &budgets, |cpu| {
            kernel_with(cpu, &COUNT_AND_RETURN, &program);
            cpu.sysregs.el1.spsr = state;
            cpu.jit_configure_compat(1, false);
            cpu.set_x(0, 0);
        });
        assert_eq!(cpu.sysregs.el1.esr, syndrome, "{name}");
        assert_eq!(cpu.get_x(0), ROUNDS, "{name}");
        let compat = cpu.jit.stats.as_ref().unwrap().compat;
        assert!(compat.native_instructions > 0, "{name}: {compat:?}");
    }
}

/// A transfer that faults in its second page leaves the base register as it was before, so
/// that the kernel can map the page and return to the instruction.
#[test]
fn a_transfer_that_faults_halfway_keeps_its_base() {
    /// The page before it is that of the stack, which nothing here uses.
    const SECOND_PAGE: u64 = OTHER_DATA;
    /// A translation fault of level 3 at EL0 with IL.
    const DATA_ABORT: u64 = 0x24 << 26 | 1 << 25 | 0b00_0111;
    const IS_STORE: u64 = 1 << 6;
    for (name, word, base, is_store) in [
        ("ldm r1, {r0-r3}", 0xe891_000f_u32, SECOND_PAGE - 8, false),
        ("ldm r1!, {r0, r2, r3}", 0xe8b1_000d, SECOND_PAGE - 4, false),
        ("ldmdb r1, {r0-r3}", 0xe911_000f, SECOND_PAGE + 4, false),
        ("ldrd r0, r1, [r1]", 0xe1c1_00d0, SECOND_PAGE - 4, false),
        ("ldr r1, [r1]", 0xe591_1000, SECOND_PAGE - 2, false),
        ("ldr r0, [r1], #4", 0xe491_0004, SECOND_PAGE - 1, false),
        ("vldm r1!, {d0-d3}", 0xecb1_0b08, SECOND_PAGE - 12, false),
        ("vld1.8 {d0-d3}, [r1]!", 0xf421_020d, SECOND_PAGE - 9, false),
        ("stm r1!, {r0, r2, r3}", 0xe8a1_000d, SECOND_PAGE - 4, true),
        ("stmdb r1!, {r0-r3}", 0xe921_000f, SECOND_PAGE + 4, true),
        ("strd r2, r3, [r1], #8", 0xe0c1_20f8, SECOND_PAGE - 4, true),
        ("vstm r1!, {d0-d3}", 0xeca1_0b08, SECOND_PAGE - 12, true),
    ] {
        let program = [
            0xe280_0001, // add r0, r0, #1
            word,
            0xef00_0000, // svc #0
        ];
        // The first exception is the call behind an access that succeeds. The program then
        // gets the other base, and the second exception is the abort.
        let handler = [
            0xb500_0054, // cbnz x20, .+8
            0x1400_0000, // b .
            0xaa1f_03f4, // mov x20, xzr
            0xaa15_03e1, // mov x1, x21
            0xd518_4036, // msr elr_el1, x22
            ERET,
        ];
        let stop = VECTORS + FROM_LOWER + 4;
        let cpu = compare_calls(name, Setup::at(1), &[ERET], stop, &[400, 3], |cpu| {
            kernel_with(cpu, &handler, &program);
            map_page(cpu.memory.as_mut(), SECOND_PAGE, 0);
            cpu.jit_configure_compat(1, false);
            for (register, value) in [(1, USER_DATA + 0x100), (21, base), (22, TARGET)] {
                cpu.set_x(register, value);
            }
        });
        let el1 = &cpu.sysregs.el1;
        let syndrome = DATA_ABORT | if is_store { IS_STORE } else { 0 };
        assert_eq!(el1.esr, syndrome, "{name}: {:#x}", el1.esr);
        assert_eq!([el1.far, el1.elr], [SECOND_PAGE, TARGET + 4], "{name}");
        assert_eq!(cpu.get_x(1), base, "{name}: base");
    }
}

/// The byte behind the last address is the first one.
#[test]
fn an_access_across_the_end_of_the_address_space_goes_on_at_its_start() {
    const LAST_PAGE: u64 = 0xffff_f000;
    let program = [
        0xe591_2000, // ldr r2, [r1]
        0xe080_0002, // add r0, r0, r2
        0xe581_0000, // str r0, [r1]
        0xe1d1_30b1, // ldrh r3, [r1, #1]
        0xe020_0003, // eor r0, r0, r3
        0xf421_078f, // vld1.32 {d0}, [r1]
        0xef00_0000, // svc #0
        0xeaff_fff7, // b .-28
    ];
    let stop = VECTORS + FROM_LOWER + 4 * COUNT_AND_RETURN.len() as u64;
    for (offset, first_page, class) in [
        (0xffe, READ_WRITE, 0x11),
        // LDRH does not leave the page.
        (0xffd, READ_WRITE, 0x11),
        // The first byte that no program may write is at address 0.
        (0xffe, READ_ONLY, 0x24),
        (0xffe, KERNEL_READ_WRITE, 0x24),
    ] {
        let context = format!("offset {offset:#x}, first page {first_page:#x}");
        let budgets = [400, 2, 3, 7];
        let cpu = compare_calls(&context, Setup::at(1), &[ERET], stop, &budgets, |cpu| {
            const LEVEL2: u64 = 0x6_8000;
            const LEVEL3: u64 = 0x6_9000;
            let descriptor = |page: u64| (PHYSICAL + page) | PAGE;
            for (address, value) in [
                (0x2_0000 + 3 * 8, LEVEL2 | 0b11),
                (LEVEL2 + 511 * 8, LEVEL3 | 0b11),
                (LEVEL3 + 511 * 8, descriptor(USER_DATA) | READ_WRITE),
            ] {
                cpu.memory.write_u64(address, value).unwrap();
            }
            map_page(cpu.memory.as_mut(), 0, descriptor(CODE) | first_page);
            kernel_with(cpu, &COUNT_AND_RETURN, &program);
            // The kernel starts with the return of its handler, because page 0 is
            // the data of the program.
            cpu.set_pc(stop - 4);
            cpu.jit_configure_compat(1, false);
            cpu.set_x(1, LAST_PAGE + offset);
        });
        assert_eq!(exception_class(&cpu), class, "{context}");
        if class == 0x24 {
            assert_eq!(cpu.sysregs.el1.far, 0, "{context}");
        }
    }
}
