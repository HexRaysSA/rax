//! Comparison of native regions with the interpreter on the S5L8900 board.

use rax_isa_arm::aarch32::system::cp15::{Cpacr, Sctlr};

use super::super::native_pair::{
    ACROSS_PAGES, DRIVER, POLLING, Pair, USER_ACCESSES, measure_transfers,
};
use super::super::transfers;
use super::time::{ElapsedClock, ElapsedImage};
use super::*;

const RAM_SIZE: usize = 0x10000;
/// First-level table of the translated programs, above their code.
const TABLE: u32 = 0x4000;
/// A section that domain 0 may read and write in all modes.
const SECTION: u32 = 0xc02;
/// The entry of [`INTERRUPTED`], above its vectors and their handlers.
const MAIN: u32 = 0x6c;

/// Exception vectors at 0 and a program that reads the microsecond counter in
/// a loop while the system timer and the display interrupt it, and that
/// raises an SVC, a data abort and an undefined instruction after each loop.
const INTERRUPTED: [u32; 71] = [
    0xea00_0019, // b main
    0xea00_0005, // b undef
    0xea00_0006, // b svc
    0xea00_0007, // b pabt
    0xea00_000b, // b dabt
    0xe320_f000, // nop
    ARM_LDR_PC_PC_0X18,
    ARM_LDR_PC_PC_0X18,
    // undef:
    0xe28a_a001, // add r10, r10, #1
    0xe1b0_f00e, // movs pc, lr
    // svc:
    0xe28a_ac01, // add r10, r10, #0x100
    0xe1b0_f00e, // movs pc, lr
    // pabt:
    0xe25e_f004, // subs pc, lr, #4
    0xe320_f000, // nop
    0x0000_004c, // The address of irq.
    0x0000_0040, // The address of fiq.
    // fiq:
    0xe25e_f004, // subs pc, lr, #4
    // dabt:
    0xe28a_a801, // add r10, r10, #0x10000
    0xe25e_f004, // subs pc, lr, #4
    // irq:
    0xe24e_e004, // sub lr, lr, #4
    0xe92d_4001, // push {r0, lr}
    0xe59f_00a8, // ldr r0, =TIMER1_BASE
    0xe580_00f8, // str r0, [r0, #0xf8]
    0xe59f_00a4, // ldr r0, =LCD_BASE
    0xe580_0018, // str r0, [r0, #0x18]
    0xe28b_b001, // add r11, r11, #1
    0xe8fd_8001, // ldm sp!, {r0, pc}^
    // main:
    0xf102_0012, // cps #0x12
    0xe59f_d094, // ldr sp, =0xe000
    0xf102_0013, // cps #0x13
    0xe59f_d090, // ldr sp, =0xf000
    0xe59f_0080, // ldr r0, =TIMER1_BASE
    0xe59f_108c, // ldr r1, =1230
    0xe580_10a8, // str r1, [r0, #0xa8]
    0xe3a0_1001, // mov r1, #1
    0xe580_10a4, // str r1, [r0, #0xa4]
    0xe59f_2080, // ldr r2, =VIC0_BASE
    0xe3a0_1d82, // mov r1, #0x2080
    0xe582_1010, // str r1, [r2, #0x10]
    0xf108_0080, // cpsie i
    0xe3a0_7a0a, // mov r7, #0xa000
    0xe3a0_4a01, // mov r4, #0x1000
    // loop:
    0xe590_3084, // ldr r3, [r0, #0x84]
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
    TIMER1_BASE,
    LCD_BASE,
    0x0000_e000,
    0x0000_f000,
    0x0000_04ce,
    VIC0_BASE,
];

/// Two boards of an ARMv6K CPU with `ram_size` bytes of RAM at `ram_base`.
pub(super) fn boards_at(ram_base: u32, ram_size: usize, words: &[u32]) -> Pair<S5L8900Vcpu> {
    let pair = Pair::new(ram_base, ram_size, |memory| {
        let mut board = S5L8900Vcpu::new(0, memory);
        board.configure_fp_profile(Aarch32Isa::V6K);
        board.cpu.regs[15] = ram_base;
        board.det_timer = 3;
        board.timer_irq_interval = 500;
        board
    });
    pair.store_words(ram_base, words);
    pair.ignoring_records(|board| {
        // Times of the host.
        let clock = || ElapsedClock::suspended(ElapsedImage::zero()).unwrap();
        board.boot_clock = clock();
        board.heartbeat_clock = clock();
        // The diagnostics' view of the interpreted instructions.
        board.pc_ring = [0; 512];
        board.pc_ring_idx = 0;
        board.zero_slide = 0;
        let mut inner = board.bridge.inner.borrow_mut();
        inner.cur_pc = 0;
        inner.cur_insn = 0;
    })
}

fn boards(words: &[u32]) -> Pair<S5L8900Vcpu> {
    boards_at(0, RAM_SIZE, words)
}

/// Maps the sections at `sections` to the RAM at 0, and the devices to their
/// physical addresses, and turns translation on.
fn translate(pair: &mut Pair<S5L8900Vcpu>, sections: &[u32]) {
    for &address in sections {
        pair.store_words(TABLE + (address >> 20) * 4, &[SECTION]);
    }
    for device in [TIMER1_BASE, LCD_BASE, VIC0_BASE] {
        pair.store_words(TABLE + (device >> 20) * 4, &[device | SECTION]);
    }
    pair.each(|board| {
        board.cpu.cp15.ttbr0 = u64::from(TABLE);
        board.cpu.cp15.dacr = 1;
        board.cpu.cp15.sctlr = Sctlr::from_bits(board.cpu.cp15.sctlr.bits() | 1);
    });
}

#[test]
fn a_loop_runs_natively_in_every_budget() {
    let words = [
        0xe250_0001, // loop: subs r0, r0, #1
        0x1281_1001, // addne r1, r1, #1
        0x1aff_fffc, // bne loop
        0xeaff_fffb, // b loop
    ];
    for quantum in [2, 3, 31, 1000, 100_000] {
        let mut pair = boards(&words);
        pair.each(|board| board.cpu.regs[0] = 100);
        pair.run_total(10_000, quantum);
        if quantum > 64 {
            pair.assert_mostly_native();
        }
    }
}

#[test]
fn exclusive_accesses_and_swaps_match_in_every_budget() {
    let words = [
        0xe198_0f9f, // loop: ldrex r0, [r8]
        0xe280_0001, // add r0, r0, #1
        0xe188_1f90, // strex r1, r0, [r8]
        0xe198_0f9f, // ldrex r0, [r8]
        0xe588_0004, // str r0, [r8, #4]
        0xe588_0000, // str r0, [r8]
        0xe188_1f90, // strex r1, r0, [r8]
        0xe085_5001, // add r5, r5, r1
        0xe198_0f9f, // ldrex r0, [r8]
        0xe58a_0000, // str r0, [r10]
        0xf57f_f01f, // clrex
        0xe10a_3090, // swp r3, r0, [r10]
        0xeaff_fff2, // b loop
    ];
    for quantum in [2, 3, 31, 1000, 100_000] {
        let mut pair = boards(&words);
        pair.each(|board| {
            board.cpu.regs[8] = 0x1000;
            board.cpu.regs[10] = 0x2000;
        });
        pair.run_total(10_000, quantum);
        if quantum > 64 {
            pair.assert_mostly_native();
        }
    }
}

#[test]
fn device_accesses_run_without_the_interpreter() {
    const NOWHERE: u32 = 0x3000_0000;
    let mut pair = boards(&DRIVER);
    translate(&mut pair, &[0]);
    // The microsecond counter, and the address of an interrupt handler.
    pair.check_device_accesses(TIMER1_BASE + 0x84, VIC0_BASE + 0x100, NOWHERE);
}

#[test]
fn transfers_run_without_the_interpreter() {
    let build = |words: &[u32]| {
        let mut pair = boards(words);
        translate(&mut pair, &[0]);
        pair
    };
    let registers = transfers::Registers {
        counter: TIMER1_BASE + 0x84,
        // The vectors of interrupts that are disabled.
        stored: VIC0_BASE + 0x120,
        vector: VIC0_BASE + 0x100,
    };
    transfers::check(build, registers, true);
}

#[test]
#[ignore = "measurement"]
fn measure_driver_loops() {
    const COUNTER: u32 = TIMER1_BASE + 0x84;
    const NOWHERE: u32 = 0x3000_0000;
    /// The vector of an interrupt that is disabled.
    const VECTOR: u32 = VIC0_BASE + 0x120;
    let build = |words: &[u32]| {
        let mut pair = boards(words);
        translate(&mut pair, &[0]);
        pair
    };
    for (name, first) in [("s5l8900 polling", COUNTER), ("s5l8900 faults", NOWHERE)] {
        build(&POLLING).measure_polling(name, first, VIC0_BASE);
    }
    measure_transfers("s5l8900", build, [COUNTER, VECTOR, VIC0_BASE]);
}

#[test]
fn unprivileged_accesses_of_the_kernel_have_the_permissions_of_user_mode() {
    let mut pair = boards(&USER_ACCESSES);
    translate(&mut pair, &[0]);
    pair.check_user_accesses(TABLE, [0x32, 0x12, 0x22]);
}

#[test]
fn accesses_across_pages_use_both_translations() {
    let mut pair = boards(&ACROSS_PAGES);
    translate(&mut pair, &[0]);
    pair.check_accesses_across_pages(TABLE);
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
        0xed91_1b02, // vldr d1, [r1, #8]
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
        0x1aff_ffef, // bne loop
        0xeaff_fffe, // stop: b stop
    ];
    for quantum in [2, 31, 1000] {
        let mut pair = boards(&words);
        let data: Vec<u8> = (1..=16).collect();
        pair.store(0x2000, &data);
        pair.each(|board| {
            board.cpu.vfp.fpexc = 1 << 30;
            board.cpu.cp15.cpacr = Cpacr::from_bits(0xf0_0000);
            board.cpu.regs[1] = 0x2000;
        });
        pair.run_total(2000, quantum);
        let cpu = &pair.native.cpu;
        assert_eq!(cpu.regs[4], 0x090a_0b0c);
        assert_eq!(cpu.vfp.dregs[1], 0x090a_0b0c_0d0e_0f10);
        assert_eq!(cpu.regs[6], 64);
        if quantum > 64 {
            pair.assert_ran_natively();
        }
    }
}

#[test]
fn timer_and_display_interrupts_keep_their_instruction() {
    for (is_translated, quantum) in [(false, 97), (false, 1000), (true, 97), (true, 50_000)] {
        let mut pair = boards(&INTERRUPTED);
        if is_translated {
            translate(&mut pair, &[0]);
        }
        pair.each(|board| {
            board.cpu.regs[15] = MAIN;
            board.lcd_irq = true;
            board.lcd_irq_armed = true;
            board.bridge.inner.borrow_mut().lcd.tick(170_000);
        });
        pair.run_total(90_000, quantum);
        let board = &pair.native;
        let interrupts = board.cpu.regs[11];
        // The timer interrupts at most every 500 instructions.
        assert!(interrupts > 50, "{interrupts} interrupts");
        assert_eq!(board.lcd_irq_budget, u32::MAX - 1);
        let exceptions = board.cpu.regs[10];
        assert!(exceptions >= 0x10101, "exceptions {exceptions:#x}");
        if quantum > 97 {
            pair.assert_mostly_native();
        }
    }
}

#[test]
fn runs_end_in_front_of_stops() {
    for (quantum, is_in_loop) in [(97, true), (5000, true), (97, false), (5000, false)] {
        let mut pair = boards(&INTERRUPTED);
        pair.each(|board| {
            board.cpu.regs[15] = MAIN;
            board.lcd_irq = true;
            board.lcd_irq_armed = true;
            board.bridge.inner.borrow_mut().lcd.tick(170_000);
        });
        pair.check_stops(&INTERRUPTED, quantum, is_in_loop);
        if quantum > 97 && !is_in_loop {
            pair.assert_mostly_native();
        }
    }
}

#[test]
fn interrupts_wait_for_the_end_of_a_critical_section() {
    let mut words = INTERRUPTED;
    let start = words.iter().position(|&word| word == 0xe590_3084).unwrap();
    words[start + 1] = 0xe10f_8000; // mrs r8, cpsr
    words[start + 2] = 0xf10c_0080; // cpsid i
    words[start + 6] = 0xe121_f008; // msr cpsr_c, r8
    words[start + 7] = 0xf108_0080; // cpsie i
    for quantum in [97, 1000, 50_000] {
        let mut pair = boards(&words);
        pair.each(|board| {
            board.cpu.regs[15] = MAIN;
            board.lcd_irq = true;
            board.lcd_irq_armed = true;
            board.bridge.inner.borrow_mut().lcd.tick(170_000);
        });
        pair.run_total(90_000, quantum);
        let interrupts = pair.native.cpu.regs[11];
        assert!(interrupts > 50, "{interrupts} interrupts");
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
        0,
        0,
        0,
        0,
        ARM_LDR_PC_PC_0X18,
        0xe320_f000,
        0,
        0,
        0,
        0,
        0,
        0,
        0x0000_0200,
    ];
    let mut pair = boards(&words);
    pair.each(|board| {
        board.det_timer = 2;
        board.timer_mul = 3;
        board.timer_irq_interval = 10;
    });
    pair.run(1000);
    pair.each(|board| {
        board.cpu.cpsr.i = false;
        let mut inner = board.bridge.inner.borrow_mut();
        inner.timer.write(0xa8, 6000); // An interval of 600 us.
        inner.timer.write(0xa4, 1); // Start the timer.
        inner.vic0.write(0x10, 1 << TIMER1_IRQ);
    });
    // The first step sets the deadline to 1500 + 600 us, which the count of
    // 3 us per 2 instructions reaches in the step after 1399 instructions.
    let (retired, stop) = pair.run(1000);
    assert_eq!((retired, stop.as_str()), (399, "StateChange"));
    assert_eq!(pair.native.cpu.cpsr.mode, ProcessorMode::Irq as u8);
    assert!(pair.native.cpu.cpsr.a && pair.native.cpu.cpsr.i);
    assert_eq!(pair.native.cpu.regs[15], 0x18);
    pair.assert_mostly_native();
}

#[test]
fn the_search_for_a_root_device_starts_the_display_on_time() {
    let words = [
        0xe280_0001, // loop: add r0, r0, #1
        0xeaff_fffd, // b loop
    ];
    // The table covers the address of the kernel's root device.
    let mut pair = boards(&words);
    let entry = TABLE + (KERNEL_ROOTDEV_GLOBAL >> 20) * 4;
    pair.store_words(entry, &[SECTION]);
    translate(&mut pair, &[0]);
    pair.each(|board| {
        board.lcd_irq = true;
        board.lcd_irq_arm_after_rootdev = true;
        board.insn_count = 0xff00;
    });
    pair.run_total(0x80, 0x80);
    assert!(!pair.native.lcd_irq_armed);
    // The read in the step at 0x10000 instructions finds no RAM there.
    pair.run_total(0x100, 0x100);
    assert!(!pair.native.lcd_irq_armed);

    // The address now belongs to the code.
    let offset = KERNEL_ROOTDEV_GLOBAL & 0xf_ffff;
    let mut pair = boards_at(0, 0x80000, &words);
    pair.store_words(offset, &[1]);
    pair.store_words(entry, &[SECTION]);
    translate(&mut pair, &[0]);
    pair.each(|board| {
        board.lcd_irq = true;
        board.lcd_irq_arm_after_rootdev = true;
        board.insn_count = 0xff00;
    });
    pair.run_total(0x100, 1000);
    assert!(!pair.native.lcd_irq_armed);
    pair.run_total(0x1000, 1000);
    assert!(pair.native.lcd_irq_armed);
    pair.assert_ran_natively();
}

#[test]
fn hooked_kernel_addresses_keep_their_effect() {
    const FIRST: u32 = 0xC046_3AC8;
    const LAST: u32 = 0xC046_3FB0;
    const OFFSET_MASK: u32 = 0xf_ffff;
    let mut pair = boards_at(0, 0x80000, &[]);
    let start = [
        0xe281_1001, // add r1, r1, #1 (starts the initialization)
        0xe320_f000, // nop
        0xea00_0136, // b LAST
    ];
    let end = [
        0xe282_2001, // add r2, r2, #1 (ends the initialization)
        0xe320_f000, // nop
        0xeaff_fec2, // b FIRST
    ];
    pair.store_words(FIRST & OFFSET_MASK, &start);
    pair.store_words(LAST & OFFSET_MASK, &end);
    translate(&mut pair, &[0, FIRST]);
    pair.each(|board| board.cpu.regs[15] = FIRST);
    let mut has_been_active = [false; 2];
    for _ in 0..200 {
        pair.run(17);
        has_been_active[usize::from(pair.native.wmr_init_active)] = true;
    }
    assert_eq!(has_been_active, [true; 2]);
    assert!(pair.native.bridge.inner.borrow().kernel_started);
    assert!(pair.native.kernel_entry_logged);
    pair.assert_ran_natively();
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
    pair.store_words(11 * 4, &[0xe282_2005, 0xeaff_fffd]);
    pair.run_total(1000, 1000);
    assert_eq!(pair.native.cpu.regs[2], 800 + 5 * 500);
}

/// The program has the DMA controller copy another function over the one that
/// it has called natively, and calls it after the synchronization of ARMv6.
#[test]
fn a_dma_transfer_replaces_running_code() {
    const FUNCTIONS: u32 = 0x3000;
    /// Two words, with both addresses counting up.
    const CONTROL: u32 = 1 << 27 | 1 << 26 | 2 << 21 | 2 << 18 | 2;
    let words = [
        0xe3a0_4438, // mov r4, #0x38000000
        0xe384_4602, // orr r4, r4, #0x200000, the address of DMAC0
        0xe3a0_5a02, // mov r5, #0x2000
        0xe206_7001, // next: and r7, r6, #1
        0xe3a0_8a03, // mov r8, #0x3000
        0xe088_8207, // add r8, r8, r7, lsl #4
        0xe584_8100, // str r8, [r4, #0x100]
        0xe584_5104, // str r5, [r4, #0x104]
        0xe59f_0034, // ldr r0, control
        0xe584_010c, // str r0, [r4, #0x10c]
        0xe3a0_0001, // mov r0, #1
        0xe584_0110, // str r0, [r4, #0x110]
        0xee07_0f15, // mcr p15, 0, r0, c7, c5, 0
        0xee07_0f95, // mcr p15, 0, r0, c7, c5, 4
        0xe3a0_9064, // mov r9, #100
        0xe12f_ff35, // call: blx r5
        0xe08a_a000, // add r10, r10, r0
        0xe259_9001, // subs r9, r9, #1
        0x1aff_fffb, // bne call
        0xe286_6001, // add r6, r6, #1
        0xeaff_ffed, // b next
        0xe320_f000, // nop
        0xe320_f000, // nop
        CONTROL,
    ];
    // From `next` to the calls, the loop with its function, and the end.
    const ROUND: u64 = 12 + 100 * (4 + 2) + 2;
    for quantum in [31, 1000, 100_000] {
        let mut pair = boards(&words);
        // mov r0, #1; bx lr, and the same with 3
        pair.store_words(FUNCTIONS, &[0xe3a0_0001, 0xe12f_ff1e]);
        pair.store_words(FUNCTIONS + 0x10, &[0xe3a0_0003, 0xe12f_ff1e]);
        pair.run_total(3 + 40 * ROUND, quantum);
        assert_eq!(pair.native.cpu.regs[6], 40, "budgets of {quantum}");
        assert_eq!(pair.native.cpu.regs[10], 20 * 100 * (1 + 3));
        if quantum > 64 {
            pair.assert_mostly_native();
        }
    }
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
    pair.each(|board| {
        board.attach_s3c_uart(Arc::new(Mutex::new(S3cUart::new())));
        board.cpu.regs[1] = UART0_BASE;
    });
    pair.run_total(1000, 1000);
    pair.each(|board| {
        let uart = board.uart.get().unwrap();
        uart.lock().unwrap().queue_input(&[3, 5, 7]);
    });
    pair.run_total(1000, 1000);
    assert_eq!(pair.native.cpu.regs[4], 15);
    pair.assert_mostly_native();
}

#[test]
fn the_nor_array_is_native_except_for_commands() {
    let words = [
        0xe1d1_30b0, // loop: ldrh r3, [r1]
        0xe082_2003, // add r2, r2, r3
        0xe1a0_e00f, // mov lr, pc
        0xe1a0_f009, // mov pc, r9
        0xe310_000f, // tst r0, #15
        0x1a00_0008, // bne next
        0xe1c6_50b0, // strh r5, [r6]
        0xe1c8_70b0, // strh r7, [r8]
        0xe1c6_a0b0, // strh r10, [r6] (identification)
        0xe1d1_30b0, // ldrh r3, [r1]
        0xe08b_b003, // add r11, r11, r3
        0xe1c1_c0b0, // strh r12, [r1] (array)
        0xe1d1_30b0, // ldrh r3, [r1]
        0xe082_2003, // add r2, r2, r3
        0xe1a0_0000, // nop
        0xe250_0001, // next: subs r0, r0, #1
        0x1aff_ffee, // bne loop
        0xeaff_fffe, // stop: b stop
    ];
    let leaf = [
        0xe284_4001, // add r4, r4, #1
        0xe1a0_f00e, // mov pc, lr
    ];
    let ram = NOR_BASE + NOR_SIZE;
    let mut pair = boards_at(NOR_BASE, NOR_SIZE as usize + RAM_SIZE, &[0x1234]);
    pair.store_words(NOR_BASE + 0x1000, &leaf);
    pair.store_words(ram, &words);
    pair.each(|board| {
        let regs = &mut board.cpu.regs;
        regs[0] = 160;
        regs[1] = NOR_BASE;
        (regs[5], regs[6]) = (0xaa, NOR_BASE + 0xaaa);
        (regs[7], regs[8]) = (0x55, NOR_BASE + 0x554);
        regs[9] = NOR_BASE + 0x1000;
        (regs[10], regs[12]) = (0x90, 0xf0);
        regs[15] = ram;
    });
    pair.run_total(2000, 1000);
    let regs = &pair.native.cpu.regs;
    assert_eq!(regs[2], 170 * 0x1234);
    assert_eq!(regs[4], 160);
    // The manufacturer of the flash.
    assert_eq!(regs[11], 10 * 0xbf);
    pair.assert_native_share(80);
}

#[test]
fn a_waiting_cpu_wakes_at_the_timer_interrupt() {
    let words = [
        0xe280_0001, // loop: add r0, r0, #1
        0xe350_0064, // cmp r0, #100
        0x1aff_fffc, // bne loop
        0xee07_0f90, // mcr p15, 0, r0, c7, c0, 4 (wait for interrupt)
        0xe280_0001, // add r0, r0, #1
        0xeaff_fffe, // stop: b stop
    ];
    let mut pair = boards(&words);
    pair.each(|board| {
        let mut inner = board.bridge.inner.borrow_mut();
        inner.timer.write(0xa4, 1);
        inner.vic0.write(0x10, 1 << TIMER1_IRQ);
        // The interrupt stays masked in the CPU, which it wakes nevertheless.
        board.timer_irq_interval = 5000;
    });
    assert_eq!(pair.run(1000), (301, "Exit(Hlt)".into()));
    let mut idle_runs = 0;
    while pair.run(1000).0 == 0 {
        idle_runs += 1;
        assert!(idle_runs < 100);
    }
    assert!(idle_runs > 0);
    assert_eq!(pair.native.cpu.regs[0], 101);
    pair.assert_mostly_native();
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
    pair.store_silently(0, &0xe280_0002u32.to_le_bytes());
    pair.each(|board| board.set_state(&state).unwrap());
    pair.run_total(1000, 1000);
    assert_eq!(pair.native.cpu.regs[0], 500 + 2 * 500);
    pair.assert_mostly_native();
}

#[test]
fn diagnostics_and_the_host_clock_interpret_each_instruction() {
    let words = [
        0xe280_0001, // loop: add r0, r0, #1
        0xeaff_fffd, // b loop
    ];
    for prepare in [
        (|board| board.trace_pcs = vec![0]) as fn(&mut S5L8900Vcpu),
        |board| board.wmr_trace_remaining = 1,
        |board| {
            board.pc_sample_interval = 100;
            board.pc_sample_remaining = 1;
        },
        |board| board.set_coordinated_jit(false),
    ] {
        let mut pair = boards(&words);
        pair.each(prepare);
        assert_eq!(pair.run(1000).0, 1000);
        assert_eq!(pair.native_instructions(), 0);
        assert_eq!(pair.native.cpu.regs[0], 500);
    }

    // Two boards read different times from the host's clock.
    let mut board = boards(&words).native;
    board.det_timer = 0;
    assert_eq!(board.run_retirement_budget(1000).unwrap().retired, 1000);
    assert_eq!(board.bounded_native_test_count(), 0);
}
