//! Comparison of native regions with the interpreter on the S3C64xx board.

use std::sync::{Arc, Mutex};

use rax_contracts::{RetirementStop, VCpu, VcpuExit};
use rax_core::guest::Aarch32Isa;
use rax_isa_arm::aarch32::system::cp15::Sctlr;

use super::super::native_pair::{
    ACROSS_PAGES, DRIVER, POLLING, Pair, USER_ACCESSES, measure_transfers,
};
use super::super::transfers;
use super::{Armv6Vcpu, POWEROFF_BASE, POWEROFF_MAGIC, ProcessorMode, S3C_RAM_BASE, S3cUart};

const RAM_SIZE: usize = 0x10000;
/// First-level table of the translated programs, above their code.
const TABLE: u32 = S3C_RAM_BASE + 0x4000;
/// A section that domain 0 may read and write in all modes.
const SECTION: u32 = 0xc02;

/// Exception vectors at 0 and a program that reads the timer counter in a
/// loop while timer 4 interrupts it, and that raises an SVC, a data abort
/// and an undefined instruction after each loop.
const INTERRUPTED: [u32; 69] = [
    0xea00_0014, // b main
    0xea00_0005, // b undef
    0xea00_0006, // b svc
    0xea00_0007, // b pabt
    0xea00_0007, // b dabt
    0xe320_f000, // nop
    0xea00_0007, // b irq
    0xe320_f000, // nop
    // undef:
    0xe28a_a001, // add r10, r10, #1
    0xe1b0_f00e, // movs pc, lr
    // svc:
    0xe28a_ac01, // add r10, r10, #0x100
    0xe1b0_f00e, // movs pc, lr
    // pabt:
    0xe25e_f004, // subs pc, lr, #4
    // dabt:
    0xe28a_a801, // add r10, r10, #0x10000
    0xe25e_f004, // subs pc, lr, #4
    // irq:
    0xe24e_e004, // sub lr, lr, #4
    0xe92d_4003, // push {r0, r1, lr}
    0xe59f_00b4, // ldr r0, =PWM
    0xe590_1044, // ldr r1, [r0, #0x44]
    0xe580_1044, // str r1, [r0, #0x44]
    0xe28b_b001, // add r11, r11, #1
    0xe8fd_8003, // ldm sp!, {r0, r1, pc}^
    // main:
    0xf102_0012, // cps #0x12
    0xe59f_d0a0, // ldr sp, =0xe000
    0xf102_0013, // cps #0x13
    0xe59f_d09c, // ldr sp, =0xf000
    0xe59f_0090, // ldr r0, =PWM
    0xe59f_1098, // ldr r1, =777
    0xe580_103c, // str r1, [r0, #0x3c]
    0xe3a0_1602, // mov r1, #0x200000
    0xe580_1008, // str r1, [r0, #0x08]
    0xe3a0_160d, // mov r1, #0xd00000
    0xe580_1008, // str r1, [r0, #0x08]
    0xe3a0_1010, // mov r1, #0x10
    0xe580_1044, // str r1, [r0, #0x44]
    0xe59f_207c, // ldr r2, =VIC0
    0xe3a0_1201, // mov r1, #0x10000000
    0xe582_1010, // str r1, [r2, #0x10]
    0xf108_0080, // cpsie i
    0xe3a0_7a0a, // mov r7, #0xa000
    0xe3a0_4a01, // mov r4, #0x1000
    // loop:
    0xe590_3040, // ldr r3, [r0, #0x40]
    0xe023_93e9, // eor r9, r3, r9, ror #7
    0xe085_5189, // add r5, r5, r9, lsl #3
    0xe92d_0228, // push {r3, r5, r9}
    0xe205_60fc, // and r6, r5, #0xfc
    0xe787_5006, // str r5, [r7, r6]
    0xe1d7_80b6, // ldrh r8, [r7, #6]
    0xe655_5f98, // uadd8 r5, r5, r8
    0xe8bd_000e, // pop {r1, r2, r3}
    0xe092_2001, // adds r2, r2, r1
    0xe0a9_9003, // adc r9, r9, r3
    0xeb00_0008, // bl leaf
    0xe254_4001, // subs r4, r4, #1
    0x1aff_fff1, // bne loop
    0xef00_0000, // svc #0
    0xe3a0_1102, // mov r1, #0x80000000
    0xe591_1000, // ldr r1, [r1]
    0xe7f0_00f0, // udf #0
    0xee15_cf10, // mrc p15, 0, r12, c5, c0, 0
    0xe3a0_4040, // mov r4, #0x40
    0xeaff_ffea, // b loop
    // leaf:
    0xe029_9004, // eor r9, r9, r4
    0xe12f_ff1e, // bx lr
    // Literals:
    0x7f00_6000,
    0x0000_e000,
    0x0000_f000,
    0x0000_0309,
    0x7120_0000,
];

/// Two boards of an ARMv6K CPU that start `words` at the beginning of RAM.
fn boards(words: &[u32]) -> Pair<Armv6Vcpu> {
    let pair = Pair::new(S3C_RAM_BASE, RAM_SIZE, |memory| {
        let mut board = Armv6Vcpu::new(0, memory);
        board.configure_fp_profile(Aarch32Isa::V6K);
        board.cpu.regs[15] = S3C_RAM_BASE;
        board
    });
    pair.store_words(S3C_RAM_BASE, words);
    pair
}

/// Maps the RAM at 0 and at its physical address, and the devices, and turns
/// translation on.
fn translate(pair: &mut Pair<Armv6Vcpu>) {
    for (address, base) in [
        (0, S3C_RAM_BASE),
        (S3C_RAM_BASE, S3C_RAM_BASE),
        (0x7120_0000, 0x7120_0000),
        (0x7f00_0000, 0x7f00_0000),
    ] {
        pair.store_words(TABLE + (address >> 20) * 4, &[base | SECTION]);
    }
    pair.each(|cpu| {
        cpu.cpu.cp15.ttbr0 = u64::from(TABLE);
        cpu.cpu.cp15.dacr = 1;
        cpu.cpu.cp15.sctlr = Sctlr::from_bits(cpu.cpu.cp15.sctlr.bits() | 1);
    });
}

/// A kernel that switches to another process in each round, as Linux does:
/// the kernel has global mappings, and each process its own table, ASID and
/// memory.
#[test]
fn address_spaces_share_what_is_known_about_the_kernel() {
    const ROUNDS: u32 = 200;
    const PROCESS_TABLES: [u32; 2] = [S3C_RAM_BASE + 0x4000, S3C_RAM_BASE + 0x8000];
    const PAGE_TABLES: u32 = S3C_RAM_BASE + 0xc000;
    const PROCESS_PAGES: u32 = S3C_RAM_BASE + 0xd000;
    /// A small page that all modes may read and write, with the nG bit.
    const PRIVATE_PAGE: u32 = 0x832;
    let words = [
        0xee0d_1f30, // loop: mcr p15, 0, r1, c13, c0, 1 (CONTEXTIDR)
        0xee02_5f10, // mcr p15, 0, r5, c2, c0, 0 (TTBR0)
        0xee07_0f95, // mcr p15, 0, r0, c7, c5, 4 (ISB)
        0xe598_3000, // ldr r3, [r8]
        0xe283_3001, // add r3, r3, #1
        0xe588_3000, // str r3, [r8]
        0xe599_4000, // ldr r4, [r9]
        0xe084_4003, // add r4, r4, r3
        0xe589_4000, // str r4, [r9]
        0xeb00_0005, // bl first
        0xeb00_0006, // bl second
        0xe025_5006, // eor r5, r5, r6
        0xe281_1001, // add r1, r1, #1
        0xe257_7001, // subs r7, r7, #1
        0x1aff_fff0, // bne loop
        0xeaff_fffe, // stop: b stop
        0xe02a_a004, // first: eor r10, r10, r4
        0xe12f_ff1e, // bx lr
        0xe08a_a1aa, // second: add r10, r10, r10, lsr #3
        0xe12f_ff1e, // bx lr
    ];
    let mut pair = boards(&words);
    for (number, table) in (0..).zip(PROCESS_TABLES) {
        let page_table = PAGE_TABLES + 0x400 * number;
        pair.store_words(table + 0xc00 * 4, &[S3C_RAM_BASE | SECTION]);
        pair.store_words(table + 4, &[page_table | 1]);
        let page = PROCESS_PAGES + 0x1000 * number;
        pair.store_words(page_table, &[page | PRIVATE_PAGE]);
    }
    pair.each(|cpu| {
        cpu.cpu.regs[1] = 0x101;
        cpu.cpu.regs[5] = PROCESS_TABLES[0];
        cpu.cpu.regs[6] = PROCESS_TABLES[0] ^ PROCESS_TABLES[1];
        cpu.cpu.regs[7] = ROUNDS;
        cpu.cpu.regs[8] = 0x0010_0000;
        cpu.cpu.regs[9] = 0xc000_3000;
        cpu.cpu.regs[15] = 0xc000_0000;
        cpu.cpu.cp15.ttbr0 = u64::from(PROCESS_TABLES[0]);
        cpu.cpu.cp15.dacr = 1;
        cpu.cpu.cp15.sctlr = Sctlr::from_bits(cpu.cpu.cp15.sctlr.bits() | 1);
    });
    pair.run_total(u64::from(ROUNDS) * 19, 1000);
    assert_eq!(pair.native.cpu.regs[7], 0);
    pair.assert_native_share(80);
    let stats = pair.native.native.stats();
    // Each round is in a new address space, which has to translate the page of
    // its process for the load and the store.
    let process_fills = u64::from(2 * ROUNDS);
    assert!(stats.fills <= process_fills + 40, "{stats:?}");
    assert!(stats.finds < 40, "{stats:?}");
}

#[test]
fn a_loop_runs_natively_in_every_budget() {
    let words = [
        0xe250_0001, // loop: subs r0, r0, #1
        0x1281_1001, // addne r1, r1, #1
        0x1aff_fffc, // bne loop
        0xeaff_fffb, // b loop
    ];
    for quantum in [2, 3, 31, 32, 33, 1000, 100_000] {
        let mut pair = boards(&words);
        pair.each(|cpu| cpu.cpu.regs[0] = 100);
        pair.run_total(20_000, quantum);
        if quantum > 64 {
            pair.assert_mostly_native();
        }
    }
}

#[test]
fn timer_interrupts_and_counter_reads_keep_their_instruction() {
    for quantum in [97, 1000, 50_000] {
        let mut pair = boards(&INTERRUPTED);
        translate(&mut pair);
        pair.each(|cpu| cpu.cpu.regs[15] = 0);
        pair.run_total(90_000, quantum);
        let cpu = &pair.native.cpu;
        assert!(cpu.regs[11] > 100, "{} interrupts", cpu.regs[11]);
        assert!(cpu.regs[10] > 0x20202, "exceptions {:#x}", cpu.regs[10]);
        // Section translation fault with domain 0.
        assert_eq!(cpu.cp15.dfsr & 0xff, 5);
        if quantum > 64 {
            pair.assert_mostly_native();
        }
    }
}

#[test]
fn runs_end_in_front_of_stops() {
    for (quantum, is_in_loop) in [(97, true), (5000, true), (97, false), (5000, false)] {
        let mut pair = boards(&INTERRUPTED);
        translate(&mut pair);
        pair.each(|cpu| cpu.cpu.regs[15] = 0);
        pair.check_stops(&INTERRUPTED, quantum, is_in_loop);
        if quantum > 97 && !is_in_loop {
            pair.assert_mostly_native();
        }
    }
}

#[test]
fn interrupts_wait_for_the_end_of_a_critical_section() {
    let mut words = INTERRUPTED;
    let start = words.iter().position(|&word| word == 0xe590_3040).unwrap();
    words[start + 1] = 0xe10f_8000; // mrs r8, cpsr
    words[start + 2] = 0xf10c_0080; // cpsid i
    words[start + 6] = 0xe121_f008; // msr cpsr_c, r8
    words[start + 7] = 0xf108_0080; // cpsie i
    for quantum in [97, 1000, 50_000] {
        let mut pair = boards(&words);
        translate(&mut pair);
        pair.each(|cpu| cpu.cpu.regs[15] = 0);
        pair.run_total(90_000, quantum);
        let interrupts = pair.native.cpu.regs[11];
        assert!(interrupts > 100, "{interrupts} interrupts");
        if quantum > 1000 {
            pair.assert_native_share(80);
        }
    }
}

#[test]
fn a_run_stops_where_the_interrupt_is_taken() {
    let words = [
        0xe280_0001, // loop: add r0, r0, #1
        0xeaff_fffd, // b loop
    ];
    let mut pair = boards(&words);
    pair.run(1000);
    pair.each(|cpu| {
        cpu.cpu.cpsr.i = false;
        let mut inner = cpu.bridge.inner.borrow_mut();
        inner.pwm.write(0x3c, 501); // TCNTB4
        inner.pwm.write(0x08, 1 << 21); // Copy it to the counter of timer 4.
        inner.pwm.write(0x08, 1 << 20); // Start timer 4.
        inner.pwm.write(0x44, 1 << 4); // Enable its interrupt.
        inner.vic0.write(0x10, 1 << 28); // Enable its line.
    });
    let (retired, stop) = pair.run(1000);
    assert_eq!((retired, stop.as_str()), (501, "StateChange"));
    assert_eq!(pair.native.cpu.cpsr.mode, ProcessorMode::Irq as u8);
    assert!(pair.native.cpu.cpsr.a && pair.native.cpu.cpsr.i);
    assert_eq!(pair.native.cpu.regs[15], 0x18);
}

#[test]
fn stores_to_running_code_take_effect() {
    let words = [
        0xe3a0_2000, // mov r2, #0
        0xe3a0_00c8, // mov r0, #200
        0xe282_2001, // loop: add r2, r2, #1
        0xe250_0001, // subs r0, r0, #1
        0x1aff_fffc, // bne loop
        0xe59f_1014, // ldr r1, changed
        0xe24f_3018, // adr r3, loop
        0xe583_1000, // str r1, [r3]
        0xe3a0_00c8, // mov r0, #200
        0xe352_0e19, // cmp r2, #400
        0x3aff_fff6, // blo loop
        0xeaff_fffe, // stop: b stop
        0xe282_2003, // changed: add r2, r2, #3
    ];
    let mut pair = boards(&words);
    pair.run_total(2000, 1000);
    assert_eq!(pair.native.cpu.regs[2], 200 + 3 * 200);
    pair.assert_mostly_native();

    // A device or the VM changes the code while the CPU does not run.
    pair.store_words(S3C_RAM_BASE + 11 * 4, &[0xe282_2005, 0xeaff_fffd]);
    pair.run_total(1000, 1000);
    assert_eq!(pair.native.cpu.regs[2], 800 + 5 * 500);
}

#[test]
fn a_poll_of_the_console_reads_each_byte_once() {
    let words = [
        0xe591_2010, // loop: ldr r2, [r1, #0x10]
        0xe312_0001, // tst r2, #1
        0x1591_3024, // ldrne r3, [r1, #0x24]
        0x1084_4003, // addne r4, r4, r3
        0xe280_0001, // add r0, r0, #1
        0xeaff_fff9, // b loop
    ];
    let mut pair = boards(&words);
    pair.each(|cpu| {
        cpu.attach_s3c_uart(Arc::new(Mutex::new(S3cUart::new())));
        cpu.cpu.regs[1] = super::UART0_BASE;
    });
    pair.run_total(1000, 1000);
    pair.each(|cpu| {
        let uart = cpu.uart.get().unwrap();
        uart.lock().unwrap().queue_input(&[3, 5, 7]);
    });
    pair.run_total(1000, 1000);
    assert_eq!(pair.native.cpu.regs[4], 15);
    pair.assert_mostly_native();
}

#[test]
fn big_endian_data_accesses_match() {
    let words = [
        0xe3a0_0040, // mov r0, #64
        0xe281_a010, // add r10, r1, #16
        0xe322_fc02, // loop: msr cpsr_x, #0x200 (E = 1)
        0xe591_2000, // ldr r2, [r1]
        0xe1d1_30b4, // ldrh r3, [r1, #4]
        0xe1c1_40d8, // ldrd r4, r5, [r1, #8]
        0xe082_2003, // add r2, r2, r3
        0xe581_2004, // str r2, [r1, #4]
        0xe1c1_20b2, // strh r2, [r1, #2]
        0xe19a_6f9f, // ldrex r6, [r10]
        0xe286_6001, // add r6, r6, #1
        0xe18a_7f96, // strex r7, r6, [r10]
        0xe322_f000, // msr cpsr_x, #0 (E = 0)
        0xe591_8000, // ldr r8, [r1]
        0xe028_91e9, // eor r9, r8, r9, ror #3
        0xe250_0001, // subs r0, r0, #1
        0x1aff_fff0, // bne loop
        0xeaff_fffe, // stop: b stop
    ];
    let mut pair = boards(&words);
    let data: Vec<u8> = (1..=16).collect();
    pair.store(S3C_RAM_BASE + 0x2000, &data);
    pair.each(|cpu| cpu.cpu.regs[1] = S3C_RAM_BASE + 0x2000);
    pair.run_total(2000, 1000);
    assert_eq!(pair.native.cpu.regs[4], 0x090a_0b0c);
    assert_eq!(pair.native.cpu.regs[6], 64);
    assert!(pair.native.bounded_native_test_count() > 0);
}

#[test]
fn device_accesses_run_without_the_interpreter() {
    const PWM: u32 = 0x7f00_6000;
    const NOWHERE: u32 = 0x3000_0000;
    let mut pair = boards(&DRIVER);
    translate(&mut pair);
    pair.each(|cpu| {
        let mut inner = cpu.bridge.inner.borrow_mut();
        inner.pwm.write(0x3c, 0x9_8765); // TCNTB4
        inner.pwm.write(0x08, 1 << 21); // Copy it to the counter of timer 4.
        inner.pwm.write(0x08, 1 << 22 | 1 << 20); // Start it, periodic.
    });
    // The counter of timer 4, and the reload value of timer 0.
    pair.check_device_accesses(PWM + 0x40, PWM + 0x0c, NOWHERE);
}

#[test]
fn transfers_run_without_the_interpreter() {
    let build = |words: &[u32]| {
        let mut pair = boards(words);
        translate(&mut pair);
        pair
    };
    let registers = transfers::Registers {
        counter: 0x7f00_6040,
        // The period of a timer that does not run. The interrupt controller of
        // the board has no registers for vectors.
        stored: 0x7f00_6018,
        vector: 0x7f00_6018,
    };
    transfers::check(build, registers, true);
}

#[test]
#[ignore = "measurement"]
fn measure_driver_loops() {
    const TIMER: u32 = 0x7f00_6040;
    const UART_STATUS: u32 = super::UART0_BASE + 0x10;
    const NOWHERE: u32 = 0x3000_0000;
    /// The period of a timer that does not run.
    const PERIOD: u32 = 0x7f00_6018;
    let build = |words: &[u32]| {
        let mut pair = boards(words);
        translate(&mut pair);
        pair.each(|cpu| cpu.attach_s3c_uart(Arc::new(Mutex::new(S3cUart::new()))));
        pair
    };
    for (name, first) in [("s3c64xx polling", TIMER), ("s3c64xx faults", NOWHERE)] {
        build(&POLLING).measure_polling(name, first, UART_STATUS);
    }
    measure_transfers("s3c64xx", build, [TIMER, PERIOD, UART_STATUS]);
}

#[test]
fn unprivileged_accesses_of_the_kernel_have_the_permissions_of_user_mode() {
    let mut pair = boards(&USER_ACCESSES);
    translate(&mut pair);
    pair.check_user_accesses(TABLE, [0x32, 0x12, 0x22]);
}

#[test]
fn accesses_across_pages_use_both_translations() {
    let mut pair = boards(&ACROSS_PAGES);
    translate(&mut pair);
    pair.check_accesses_across_pages(TABLE);
}

#[test]
fn thumb_1_calls_are_two_instructions() {
    let halfwords: [u16; 11] = [
        0x2040, // movs r0, #64
        0x1809, // loop: adds r1, r1, r0
        0xf000, 0xf803, // bl leaf
        0x1e40, // subs r0, r0, #1
        0xd1fa, // bne loop
        0xe7fe, // stop: b stop
        0xb501, // leaf: push {r0, lr}
        0x4672, // mov r2, lr
        0x00cb, // lsls r3, r1, #3
        0xbd01, // pop {r0, pc}
    ];
    let code: Vec<u8> = halfwords
        .iter()
        .flat_map(|halfword| halfword.to_le_bytes())
        .collect();
    let mut pair = boards(&[]);
    pair.store(S3C_RAM_BASE, &code);
    pair.each(|cpu| {
        cpu.cpu.cpsr.t = true;
        cpu.cpu.regs[13] = S3C_RAM_BASE + 0x3000;
    });
    // Up to the first instruction of the leaf.
    assert_eq!(pair.run(4).0, 4);
    assert_eq!(pair.native.cpu.regs[15], S3C_RAM_BASE + 0xe);
    pair.run_total(2000, 1000);
    assert_eq!(pair.native.cpu.regs[1], 64 * 65 / 2);
    assert_eq!(pair.native.cpu.regs[2], S3C_RAM_BASE + 9);
    pair.assert_mostly_native();
}

#[test]
fn waiting_and_power_off_leave_the_run_at_their_instruction() {
    let words = [
        0xe3a0_0000, // mov r0, #0
        0xe280_0001, // loop: add r0, r0, #1
        0xe350_0064, // cmp r0, #100
        0x1aff_fffc, // bne loop
        0xe320_f003, // wfi
        0xe280_0001, // add r0, r0, #1
        0xe582_1000, // str r1, [r2]
        0xe280_0001, // add r0, r0, #1
    ];
    let mut pair = boards(&words);
    pair.each(|cpu| {
        cpu.cpu.regs[1] = POWEROFF_MAGIC;
        cpu.cpu.regs[2] = POWEROFF_BASE;
    });
    assert_eq!(pair.run(1000), (302, "Exit(Hlt)".into()));
    assert_eq!(pair.run(1000), (0, "Exit(Hlt)".into()));
    pair.each(|cpu| cpu.wake());
    assert_eq!(pair.run(1000), (2, "Exit(Shutdown)".into()));
    assert_eq!(pair.native.cpu.regs[0], 101);
    let stopped = pair.native.run_retirement_budget(1000).unwrap();
    assert_eq!(stopped.retired, 0);
    assert!(matches!(
        stopped.stop,
        RetirementStop::Exit(VcpuExit::Shutdown)
    ));
}

#[test]
fn a_new_cpu_state_drops_translations_and_changed_code() {
    let words = [
        0xe280_0001, // loop: add r0, r0, #1
        0xeaff_fffd, // b loop
    ];
    let mut pair = boards(&words);
    pair.run_total(1000, 1000);
    let state = pair.native.get_state().unwrap();
    // A restored snapshot replaces RAM without a report.
    pair.store_silently(S3C_RAM_BASE, &0xe280_0002u32.to_le_bytes());
    pair.each(|cpu| cpu.set_state(&state).unwrap());
    pair.run_total(1000, 1000);
    assert_eq!(pair.native.cpu.regs[0], 500 + 2 * 500);
    pair.assert_mostly_native();
}

#[test]
fn diagnostics_interpret_each_instruction() {
    let words = [
        0xe280_0001, // loop: add r0, r0, #1
        0xeaff_fffd, // b loop
    ];
    for prepare in [
        (|cpu| cpu.trace_pcs = vec![S3C_RAM_BASE]) as fn(&mut Armv6Vcpu),
        |cpu| cpu.bridge.inner.borrow_mut().watch_va = Some(0x1000),
        |cpu| cpu.set_coordinated_jit(false),
    ] {
        let mut pair = boards(&words);
        pair.each(prepare);
        assert_eq!(pair.run(1000).0, 1000);
        assert_eq!(pair.native.bounded_native_test_count(), 0);
        assert_eq!(pair.native.cpu.regs[0], 500);
    }
}
