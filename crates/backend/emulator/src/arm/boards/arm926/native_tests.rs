//! Comparison of native regions with the interpreter on the ARM926 boards.

use std::sync::{Arc, Mutex};

use rax_core::timing::ClockMode;
use rax_devices::bus::{MmioBus, MmioDevice, MmioRange};
use rax_isa_arm::aarch32::jit::RegionJit;
use rax_isa_arm::aarch32::system::cp15::Sctlr;
use rax_isa_arm::aarch32::system::dcc::Dcc;

use super::super::native::NativeBoard;
use super::super::native_pair::{
    DRIVER, POLLING, Pair, UNDEFINED, USER_ACCESSES, measure_transfers,
};
use super::super::transfers;
use super::platform::{Arm926Platform, DmaMemory, Lines};
use super::*;

const RAM_SIZE: usize = 0x10000;
/// First-level table of the translated programs, above their code.
const TABLE: u32 = 0x4000;
/// A section of domain 0 that all modes may read and write.
const SECTION: u32 = 0xc12;
/// The same for domain 1.
const SECTION_OF_DOMAIN_1: u32 = SECTION | (1 << 5);

/// Exception vectors at 0 and a program that reads the timer counter in a
/// loop while the timer interrupts it, and that raises an SVC, a data abort
/// and an undefined instruction after each loop. The loop also reads words
/// at unaligned addresses, which ARMv5 rotates.
const INTERRUPTED: [u32; 66] = [
    0xea00_0013, // b main
    0xea00_0005, // b undef
    0xea00_0006, // b svc
    0xea00_0007, // b pabt
    0xea00_0007, // b dabt
    0xe1a0_0000, // nop
    0xea00_0007, // b irq
    0xe1a0_0000, // nop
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
    0xe59f_00a8, // ldr r0, =TIMER01
    0xe580_000c, // str r0, [r0, #0xc]
    0xe28b_b001, // add r11, r11, #1
    0xe8fd_8003, // ldm sp!, {r0, r1, pc}^
    // main:
    0xe321_f0d2, // msr cpsr_c, #0xd2
    0xe59f_d098, // ldr sp, =0xe000
    0xe321_f0d3, // msr cpsr_c, #0xd3
    0xe59f_d094, // ldr sp, =0xf000
    0xe59f_0088, // ldr r0, =TIMER01
    0xe59f_1090, // ldr r1, =777
    0xe580_1000, // str r1, [r0]
    0xe3a0_10e2, // mov r1, #0xe2
    0xe580_1008, // str r1, [r0, #8]
    0xe59f_2084, // ldr r2, =VIC
    0xe3a0_1010, // mov r1, #0x10
    0xe582_1010, // str r1, [r2, #0x10]
    0xe321_f053, // msr cpsr_c, #0x53
    0xe3a0_7a0a, // mov r7, #0xa000
    0xe3a0_4a01, // mov r4, #0x1000
    // loop:
    0xe590_3004, // ldr r3, [r0, #4]
    0xe023_93e9, // eor r9, r3, r9, ror #7
    0xe085_5189, // add r5, r5, r9, lsl #3
    0xe92d_0228, // push {r3, r5, r9}
    0xe205_60ff, // and r6, r5, #0xff
    0xe797_8006, // ldr r8, [r7, r6]
    0xe787_5006, // str r5, [r7, r6]
    0xe108_5055, // qadd r5, r5, r8
    0xe105_5988, // smlabb r5, r8, r9, r5
    0xe107_8095, // swp r8, r5, [r7]
    0xe8bd_000e, // pop {r1, r2, r3}
    0xe092_2001, // adds r2, r2, r1
    0xe0a9_9003, // adc r9, r9, r3
    0xeb00_0008, // bl leaf
    0xe254_4001, // subs r4, r4, #1
    0x1aff_ffef, // bne loop
    0xef00_0000, // svc #0
    0xe3a0_1102, // mov r1, #0x80000000
    0xe591_1000, // ldr r1, [r1]
    0xe7f0_00f0, // udf #0
    0xee15_cf10, // mrc p15, 0, r12, c5, c0, 0
    0xe3a0_4040, // mov r4, #0x40
    0xeaff_ffe8, // b loop
    // leaf:
    0xe029_9004, // eor r9, r9, r4
    0xe12f_ff1e, // bx lr
    // Literals:
    0x101e_2000,
    0x0000_e000,
    0x0000_f000,
    0x0000_0309,
    0x1014_0000,
];

/// Two boards of the same kind that start `words` at `entry` in RAM.
fn boards(kind: Arm32BoardKind, entry: u32, words: &[u32]) -> Pair<Arm926BoardVcpu> {
    let pair = Pair::new(0, RAM_SIZE, |memory| {
        let mut board = Arm926BoardVcpu::new(0, kind, memory, false);
        board.cpu.regs[15] = entry;
        board
    });
    pair.store_words(entry, words);
    pair
}

fn versatile(words: &[u32]) -> Pair<Arm926BoardVcpu> {
    boards(Arm32BoardKind::VersatilePb, 0, words)
}

/// Maps each virtual section of `sections` with its descriptor and turns
/// translation on, with access to domain 0.
fn translate(pair: &mut Pair<Arm926BoardVcpu>, sections: &[(u32, u32)]) {
    for (address, descriptor) in sections {
        pair.store_words(TABLE + (address >> 20) * 4, &[*descriptor]);
    }
    pair.each(|board| {
        let cp15 = &mut board.cpu.cp15;
        cp15.ttbr0 = u64::from(TABLE);
        cp15.dacr = 1;
        cp15.sctlr = Sctlr::from_bits(cp15.sctlr.bits() | 1);
    });
}

#[test]
fn timer_interrupts_and_counter_reads_keep_their_instruction() {
    for quantum in [97, 1000, 50_000] {
        let mut pair = versatile(&INTERRUPTED);
        let devices = 0x1010_0000;
        translate(&mut pair, &[(0, SECTION), (devices, devices | SECTION)]);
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
#[ignore = "measurement"]
fn measure_driver_loops() {
    const TIMER: u32 = 0x101e_2004;
    const UART_FLAGS: u32 = 0x101f_1018;
    const NOWHERE: u32 = 0x3000_0000;
    versatile(&POLLING).measure_polling("arm926 polling", TIMER, UART_FLAGS);
    versatile(&POLLING).measure_polling("arm926 faults", NOWHERE, UART_FLAGS);
    versatile(&UNDEFINED).measure_polling("arm926 undefined", 0, 0);
    // The value of the counter, and the length of its next period.
    measure_transfers("arm926", versatile, [TIMER, TIMER + 0x14, UART_FLAGS]);
}

#[test]
fn device_accesses_run_without_the_interpreter() {
    const TIMER: u32 = 0x101e_2000;
    const NOWHERE: u32 = 0x3000_0000;
    for is_translated in [false, true] {
        let mut pair = versatile(&DRIVER);
        if is_translated {
            let devices = 0x1010_0000;
            translate(&mut pair, &[(0, SECTION), (devices, devices | SECTION)]);
        }
        pair.each(|board| {
            board.sync_bridge_from_cpu();
            board.bridge.write_word(TIMER, 0x9_8765).unwrap();
            // Periodic, with 32 bits.
            board.bridge.write_word(TIMER + 8, 0xc2).unwrap();
        });
        // The value of the counter, and the length of its next period.
        pair.check_device_accesses(TIMER + 4, TIMER + 0x18, NOWHERE);
    }
}

#[test]
fn transfers_run_without_the_interpreter() {
    let registers = transfers::Registers {
        counter: 0x101e_2004,
        // The vectors of interrupts that are disabled.
        stored: 0x1014_0120,
        vector: 0x1014_0100,
    };
    transfers::check(versatile, registers, false);
    let translated = |words: &[u32]| {
        let mut pair = versatile(words);
        let devices = 0x1010_0000;
        translate(&mut pair, &[(0, SECTION), (devices, devices | SECTION)]);
        pair
    };
    transfers::check(translated, registers, false);
}

#[test]
fn unprivileged_accesses_of_the_kernel_have_the_permissions_of_user_mode() {
    let mut pair = versatile(&USER_ACCESSES);
    translate(&mut pair, &[(0, SECTION)]);
    // Each quarter of a small page has its own permissions.
    pair.check_user_accesses(TABLE, [0xff2, 0x552, 0xaa2]);
}

/// Kernels emulate the instructions of coprocessors that a board lacks.
#[test]
fn undefined_instructions_continue_in_their_handler() {
    for quantum in [1, 7, 1000] {
        let mut pair = versatile(&UNDEFINED);
        pair.each(|board| board.cpu.regs[6] = 300);
        pair.run_total(1800, quantum);
        assert_eq!(pair.native.cpu.regs[6], 0);
        if quantum > 64 && RegionJit::supported() {
            let stats = pair.native.native.stats();
            assert!(stats.exceptions > 280, "{stats:?}");
            assert!(stats.interpreted_instructions < 20, "{stats:?}");
        }
    }
}

#[test]
fn trial_runs_leave_the_board_as_it_was() {
    let mut pair = versatile(&INTERRUPTED);
    let devices = 0x1010_0000;
    translate(&mut pair, &[(0, SECTION), (devices, devices | SECTION)]);
    pair.native.native().verify();
    pair.run_total(90_000, 50_000);
    pair.assert_mostly_native();
    let native = pair.native_instructions();
    let verified = pair.native.native().verified_instructions();
    if RegionJit::supported() {
        assert!(verified * 2 > native, "{verified} of {native} compared");
    }
}

/// A kernel stores to a page and removes its translation before it ends the
/// one in the TLB. The page has no address then, but the store is right.
#[test]
fn trial_runs_allow_stores_to_pages_that_are_unmapped_later() {
    const PAGE: u32 = 0x0010_3000;
    let mut pair = versatile(&[
        0xe588_7000, // loop: str r7, [r8]
        0xe589_a000, // str r10, [r9]
        0xee08_0f17, // mcr p15, 0, r0, c8, c7, 0
        0xe589_b000, // str r11, [r9]
        0xe257_7001, // subs r7, r7, #1
        0x1aff_fff9, // bne loop
        0xeaff_fffe, // b .
    ]);
    translate(&mut pair, &[(0, SECTION), (PAGE, SECTION)]);
    pair.each(|board| {
        let descriptor = TABLE + (PAGE >> 20) * 4;
        board.cpu.regs[7..12].copy_from_slice(&[200, PAGE, descriptor, 0, SECTION]);
    });
    pair.native.native().verify();
    pair.run_total(1200, 100);
    assert_eq!(pair.native.cpu.regs[7], 0);
    if RegionJit::supported() {
        assert!(pair.native.native().verified_instructions() > 0);
    }
}

#[test]
fn runs_end_in_front_of_stops() {
    for (quantum, is_in_loop) in [(97, true), (5000, true), (97, false), (5000, false)] {
        let mut pair = versatile(&INTERRUPTED);
        let devices = 0x1010_0000;
        translate(&mut pair, &[(0, SECTION), (devices, devices | SECTION)]);
        pair.check_stops(&INTERRUPTED, quantum, is_in_loop);
        if quantum > 97 && !is_in_loop {
            pair.assert_mostly_native();
        }
    }
}

#[test]
fn interrupts_wait_for_the_end_of_a_critical_section() {
    let mut words = INTERRUPTED;
    let start = words.iter().position(|&word| word == 0xe590_3004).unwrap();
    words[start + 1] = 0xe10f_8000; // mrs r8, cpsr
    words[start + 2] = 0xe388_9080; // orr r9, r8, #0x80
    words[start + 4] = 0xe121_f009; // msr cpsr_c, r9
    words[start + 5] = 0xe025_5009; // eor r5, r5, r9
    words[start + 9] = 0xe121_f008; // msr cpsr_c, r8
    for quantum in [97, 1000, 50_000] {
        let mut pair = versatile(&words);
        let devices = 0x1010_0000;
        translate(&mut pair, &[(0, SECTION), (devices, devices | SECTION)]);
        pair.run_total(90_000, quantum);
        let interrupts = pair.native.cpu.regs[11];
        assert!(interrupts > 100, "{interrupts} interrupts");
        if quantum > 1000 {
            pair.assert_native_share(80);
        }
    }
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
    let mut pair = versatile(&words);
    pair.run_total(2000, 1000);
    assert_eq!(pair.native.cpu.regs[2], 200 + 3 * 200);
    pair.assert_mostly_native();

    // A device or the VM changes the code while the CPU does not run.
    pair.store_words(11 * 4, &[0xe282_2005, 0xeaff_fffd]);
    pair.run_total(1000, 1000);
    assert_eq!(pair.native.cpu.regs[2], 800 + 5 * 500);
}

#[test]
fn an_enabled_dtcm_hides_ram() {
    let words = [
        0xe3a0_0040, // mov r0, #64
        0xe591_3000, // loop: ldr r3, [r1]
        0xe082_2003, // add r2, r2, r3
        0xe581_2004, // str r2, [r1, #4]
        0xe250_0001, // subs r0, r0, #1
        0x1aff_fffa, // bne loop
        0xee09_4f11, // mcr p15, 0, r4, c9, c1, 0 (enable the DTCM)
        0xe3a0_0040, // mov r0, #64
        0xe355_0001, // cmp r5, #1
        0xe581_5000, // str r5, [r1]
        0xe285_5001, // add r5, r5, #1
        0x3aff_fff4, // blo loop
        0xe1a0_4001, // mov r4, r1
        0xee09_4f11, // mcr p15, 0, r4, c9, c1, 0 (disable the DTCM)
        0xe355_0004, // cmp r5, #4
        0x1aff_fff0, // bne loop
        0xeaff_fffe, // stop: b stop
    ];
    let mut pair = versatile(&words);
    pair.store_words(0x8000, &[7]);
    pair.each(|board| {
        board.cpu.regs[1] = 0x8000;
        board.cpu.regs[4] = 0x8001;
    });
    pair.run_total(2000, 1000);
    let cpu = &pair.native.cpu;
    // RAM, the empty TCM, RAM as before, and RAM after the third store.
    assert_eq!(cpu.regs[2], 64 * (7 + 7 + 2));
    assert_eq!(cpu.regs[3], 2);
    pair.assert_native_share(90);
}

#[test]
fn an_enabled_itcm_hides_code_in_ram() {
    let words = [
        0xe3a0_0040, // mov r0, #64
        0xe1a0_e00f, // loop: mov lr, pc
        0xe1a0_f001, // mov pc, r1
        0xe250_0001, // subs r0, r0, #1
        0x1aff_fffb, // bne loop
        0xe3a0_0040, // mov r0, #64
        0xe355_0001, // cmp r5, #1
        0xee09_4f31, // mcr p15, 0, r4, c9, c1, 1 (enable the ITCM)
        0xe581_6000, // str r6, [r1]
        0xe581_7004, // str r7, [r1, #4]
        0xe3a0_5001, // mov r5, #1
        0x3aff_fff4, // blo loop
        0xeaff_fffe, // stop: b stop
    ];
    let leaf = [
        0xe282_2001, // add r2, r2, #1
        0xe1a0_f00e, // mov pc, lr
    ];
    let mut pair = versatile(&words);
    pair.store_words(0x8000, &leaf);
    pair.each(|board| {
        board.cpu.regs[1] = 0x8000;
        board.cpu.regs[4] = 0x8001;
        board.cpu.regs[6] = 0xe282_2010; // add r2, r2, #16
        board.cpu.regs[7] = 0xe1a0_f00e; // mov pc, lr
    });
    pair.run_total(2000, 1000);
    assert_eq!(pair.native.cpu.regs[2], 64 + 64 * 16);
    pair.assert_native_share(90);
}

/// The sum of an immediate over `count` iterations of a loop that adds one to
/// it after those with a multiple of 32 iterations left.
fn sum_of_changing_immediate(count: u32) -> u32 {
    let mut immediate = 1;
    let mut sum = 0;
    for left in (1..=count).rev() {
        sum += immediate;
        immediate += u32::from(left % 32 == 0);
    }
    sum
}

#[test]
fn code_in_the_itcm_uses_the_dtcm_and_changes_itself() {
    // Neither of the TCMs has RAM behind it.
    const ITCM: u32 = 0x0020_0000;
    const DTCM: u32 = 0x0030_0000;
    let words: [u32; 12] = [
        0xe491_3004, // loop: ldr r3, [r1], #4
        0xe022_23e3, // eor r2, r2, r3, ror #7
        0xe581_2000, // str r2, [r1]
        0xe3c1_1c01, // bic r1, r1, #0x100
        0xe284_4001, // changed: add r4, r4, #1
        0xe310_001f, // tst r0, #31
        0x0598_6010, // ldreq r6, [r8, #16]
        0x0286_6001, // addeq r6, r6, #1
        0x0588_6010, // streq r6, [r8, #16]
        0xe250_0001, // subs r0, r0, #1
        0x1aff_fff4, // bne loop
        0xeaff_fffe, // stop: b stop
    ];
    let mut pair = versatile(&[]);
    pair.each(|board| {
        let tcm = &mut board.cpu.tcm;
        tcm.itcm.write_region_reg(ITCM | 1);
        tcm.dtcm.write_region_reg(DTCM | 1);
        for (address, word) in (ITCM..).step_by(4).zip(words) {
            assert!(tcm.try_write_data(address, &word.to_le_bytes()));
        }
        assert!(tcm.try_write_data(DTCM, &0x1234_5678u32.to_le_bytes()));
        let regs = &mut board.cpu.regs;
        (regs[0], regs[1], regs[8], regs[15]) = (300, DTCM, ITCM, ITCM);
    });
    pair.run_total(4000, 1000);
    assert_eq!(pair.native.cpu.regs[4], sum_of_changing_immediate(300));
    let tcm = &pair.native.cpu.tcm;
    assert!(*tcm == pair.interpreted.cpu.tcm);
    let mut changed = [0; 4];
    assert!(tcm.try_fetch(ITCM + 16, &mut changed));
    assert_eq!(u32::from_le_bytes(changed), 0xe284_4001 + 300 / 32);
    pair.assert_native_share(80);
}

#[test]
fn a_dtcm_over_the_itcm_hides_it_from_data_accesses() {
    let words = [
        0xe591_3000, // loop: ldr r3, [r1]
        0xe082_2003, // add r2, r2, r3
        0xe581_2000, // str r2, [r1]
        0xe250_0001, // subs r0, r0, #1
        0x1aff_fffa, // bne loop
        0xeaff_fffe, // stop: b stop
    ];
    let mut pair = versatile(&words);
    pair.each(|board| {
        let tcm = &mut board.cpu.tcm;
        tcm.itcm.write_region_reg(1);
        for (address, word) in (0..).step_by(4).zip(words) {
            assert!(tcm.try_write_data(address, &word.to_le_bytes()));
        }
        tcm.dtcm.write_region_reg(1);
        assert!(tcm.try_write_data(0, &1u32.to_le_bytes()));
        // The data are at the address of the code.
        board.cpu.regs[0] = 20;
    });
    pair.run_total(1000, 1000);
    assert_eq!(pair.native.cpu.regs[2], 1 << 19);
    pair.assert_native_share(80);
}

#[test]
fn code_in_the_boot_rom_changes_itself() {
    const ROM: u32 = 0x2400_0000;
    let words: [u32; 12] = [
        0xe59f_3024, // loop: ldr r3, constant
        0xe082_2003, // add r2, r2, r3
        0xe581_2000, // str r2, [r1]
        0xe284_4001, // changed: add r4, r4, #1
        0xe598_500c, // ldr r5, [r8, #12]
        0xe310_001f, // tst r0, #31
        0x0285_5001, // addeq r5, r5, #1
        0x0588_500c, // streq r5, [r8, #12]
        0xe250_0001, // subs r0, r0, #1
        0x1aff_fff5, // bne loop
        0xeaff_fffe, // stop: b stop
        0x0102_0304, // constant
    ];
    let rom: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    for entry in [ROM, 0] {
        let mut pair = boards(Arm32BoardKind::IntegratorCp, 0x1000, &[]);
        pair.each(|board| {
            // The alias at 0 hides RAM.
            board.load_integrator_boot_rom(&rom, entry == 0);
            let regs = &mut board.cpu.regs;
            (regs[0], regs[1], regs[8], regs[15]) = (300, 0x8000_2000, ROM, entry);
        });
        pair.run_total(4000, 1000);
        let regs = &pair.native.cpu.regs;
        assert_eq!(regs[2], 300u32.wrapping_mul(0x0102_0304));
        assert_eq!(regs[4], sum_of_changing_immediate(300));
        pair.assert_native_share(80);
        // A new image takes effect without a write of the CPU.
        let mut changed = rom.clone();
        changed[44..48].copy_from_slice(&5u32.to_le_bytes());
        pair.each(|board| {
            board.load_integrator_boot_rom(&changed, false);
            let regs = &mut board.cpu.regs;
            (regs[0], regs[2], regs[15]) = (10, 0, ROM);
        });
        pair.run_total(200, 200);
        assert_eq!(pair.native.cpu.regs[2], 50);
    }
}

#[test]
fn the_integrator_remap_exchanges_rom_and_ram() {
    let words = [
        0xe3a0_0040, // mov r0, #64
        0xe591_3000, // loop: ldr r3, [r1]
        0xe082_21e3, // add r2, r2, r3, ror #3
        0xe581_2004, // str r2, [r1, #4]
        0xe250_0001, // subs r0, r0, #1
        0x1aff_fffa, // bne loop
        0xe3a0_0040, // mov r0, #64
        0xe594_500c, // ldr r5, [r4, #0xc]
        0xe225_5004, // eor r5, r5, #4 (CM_CTRL.REMAP)
        0xe584_500c, // str r5, [r4, #0xc]
        0xe256_6001, // subs r6, r6, #1
        0x1aff_fff4, // bne loop
        0xeaff_fffe, // stop: b stop
    ];
    let mut pair = boards(Arm32BoardKind::IntegratorCp, 0x1000, &words);
    pair.store_words(0, &[0x1234_5678]);
    let rom = 0x8765_4321u32.to_le_bytes();
    pair.each(|board| {
        board.load_integrator_boot_rom(&rom, false);
        board.cpu.regs[4] = 0x1000_0000;
        board.cpu.regs[6] = 7;
        // The alias of RAM that the remap does not move.
        board.cpu.regs[15] = 0x8000_1000;
    });
    pair.run_total(4000, 1000);
    let cpu = &pair.native.cpu;
    let expected = 0x1234_5678u32
        .rotate_right(3)
        .wrapping_mul(64 * 4)
        .wrapping_add(0x8765_4321u32.rotate_right(3).wrapping_mul(64 * 3));
    assert_eq!(cpu.regs[2], expected);
    pair.assert_mostly_native();
}

#[test]
fn big_endian_data_accesses_match() {
    let words = [
        0xee11_af10, // mrc p15, 0, r10, c1, c0, 0
        0xe3a0_0040, // mov r0, #64
        0xe22a_a080, // loop: eor r10, r10, #0x80 (SCTLR.B)
        0xee01_af10, // mcr p15, 0, r10, c1, c0, 0
        0xe591_2000, // ldr r2, [r1]
        0xe1d1_30b4, // ldrh r3, [r1, #4]
        0xe1c1_40d8, // ldrd r4, r5, [r1, #8]
        0xe082_2003, // add r2, r2, r3
        0xe581_2004, // str r2, [r1, #4]
        0xe1c1_20b2, // strh r2, [r1, #2]
        0xe101_6092, // swp r6, r2, [r1]
        0xe089_92e6, // add r9, r9, r6, ror #5
        0xe029_9005, // eor r9, r9, r5
        0xe250_0001, // subs r0, r0, #1
        0x1aff_fff2, // bne loop
        0xeaff_fffe, // stop: b stop
    ];
    let mut pair = versatile(&words);
    let data: Vec<u8> = (1..=16).collect();
    pair.store(0x2000, &data);
    pair.each(|board| board.cpu.regs[1] = 0x2000);
    // The 63 iterations before the last one end with little-endian data.
    pair.run_total(2 + 13, 1000);
    assert_eq!(pair.native.cpu.regs[4], 0x090a_0b0c);
    pair.run_total(2000, 1000);
    assert_eq!(pair.native.cpu.regs[4], 0x0c0b_0a09);
    assert!(pair.native_instructions() > 0);
}

#[test]
fn the_b_bit_selects_the_order_of_the_halves_of_a_double() {
    let words = [
        0xed91_1b00, // loop: vldr d1, [r1]
        0xec81_4b04, // vstm r1, {d4, d5}
        0xed81_1b04, // vstr d1, [r1, #16]
        0xec91_4b04, // vldm r1, {d4, d5}
        0xe250_0001, // subs r0, r0, #1
        0x1aff_fff9, // bne loop
        0xeaff_fffe, // stop: b stop
    ];
    for is_big_endian in [false, true] {
        let mut pair = versatile(&words);
        let data: Vec<u8> = (1..=24).collect();
        pair.store(0x2000, &data);
        pair.each(|board| {
            let cp15 = &mut board.cpu.cp15;
            let control = cp15.sctlr.bits() | u32::from(is_big_endian) << 7;
            cp15.sctlr = Sctlr::from_bits(control);
            board.cpu.vfp.fpexc = 1 << 30;
            board.cpu.vfp.dregs[4] = 0x0102_0304_0506_0708;
            board.cpu.regs[0] = 1;
            board.cpu.regs[1] = 0x2000;
        });
        pair.run_total(6, 6);
        let expected = if is_big_endian {
            0x0102_0304_0506_0708
        } else {
            0x0807_0605_0403_0201
        };
        assert_eq!(pair.native.cpu.vfp.dregs[1], expected);
        pair.each(|board| {
            board.cpu.regs[0] = 100;
            board.cpu.regs[15] = 0;
        });
        pair.run_total(1000, 1000);
        pair.assert_mostly_native();
    }
}

#[test]
fn a_closed_domain_faults_at_the_next_access() {
    let words = [
        0xea00_0006, // b main
        0xeaff_fffe, // b .
        0xeaff_fffe, // b .
        0xeaff_fffe, // b .
        0xeaff_ffff, // b dabt
        // dabt:
        0xee03_8f10, // mcr p15, 0, r8, c3, c0, 0
        0xe287_7001, // add r7, r7, #1
        0xe25e_f008, // subs pc, lr, #8
        // main:
        0xe3a0_0040, // mov r0, #64
        0xe491_3004, // loop: ldr r3, [r1], #4
        0xe581_3100, // str r3, [r1, #0x100]
        0xe082_2003, // add r2, r2, r3
        0xe3c1_1080, // bic r1, r1, #0x80
        0xe250_0001, // subs r0, r0, #1
        0x1aff_fff9, // bne loop
        0xe3a0_0040, // mov r0, #64
        0xee03_9f10, // mcr p15, 0, r9, c3, c0, 0
        0xeaff_fff6, // b loop
    ];
    let mut pair = versatile(&words);
    let alias = 0x0010_0000;
    translate(&mut pair, &[(0, SECTION), (alias, SECTION_OF_DOMAIN_1)]);
    let data: Vec<u32> = (0..64u32)
        .map(|word| word.wrapping_mul(0x0123_4567))
        .collect();
    pair.store_words(0x8000, &data);
    pair.each(|board| {
        board.cpu.regs[1] = alias + 0x8000;
        board.cpu.regs[8] = 0b0101;
        board.cpu.regs[9] = 0b0001;
    });
    pair.run_total(10_000, 1000);
    let cpu = &pair.native.cpu;
    assert!(cpu.regs[7] > 20, "{} aborts", cpu.regs[7]);
    // Section domain fault with domain 1.
    assert_eq!(cpu.cp15.dfsr & 0xff, 0x19);
    pair.assert_mostly_native();
}

#[test]
fn waiting_and_power_off_leave_the_run_at_their_instruction() {
    let words = [
        0xe3a0_0000, // mov r0, #0
        0xe280_0001, // loop: add r0, r0, #1
        0xe350_0064, // cmp r0, #100
        0x1aff_fffc, // bne loop
        0xee07_0f90, // mcr p15, 0, r0, c7, c0, 4 (wait for an interrupt)
        0xe280_0001, // add r0, r0, #1
        0xe582_1000, // str r1, [r2]
        0xe280_0001, // add r0, r0, #1
    ];
    let mut pair = versatile(&words);
    pair.each(|board| {
        board.cpu.regs[1] = ARM926_POWEROFF_MAGIC;
        board.cpu.regs[2] = ARM926_POWEROFF_BASE;
    });
    let (retired, _) = pair.run(1000);
    assert_eq!(retired, 302);
    assert!(pair.native.cpu.is_halted);
    assert_eq!(pair.run(1000).0, 0);
    pair.each(|board| board.wake());
    assert_eq!(pair.run(1000), (2, "Exit(Shutdown)".into()));
    assert_eq!(pair.native.cpu.regs[0], 101);
    assert_eq!(pair.run(1000), (0, "Exit(Shutdown)".into()));
}

#[test]
fn diagnostics_interpret_each_instruction() {
    let words = [
        0xe280_0001, // loop: add r0, r0, #1
        0xeaff_fffd, // b loop
    ];
    for prepare in [
        (|board| board.bridge.trace_pc.set(Some(0))) as fn(&mut Arm926BoardVcpu),
        |board| board.set_coordinated_jit(false),
    ] {
        let mut pair = versatile(&words);
        pair.each(prepare);
        assert_eq!(pair.run(1000).0, 1000);
        assert_eq!(pair.native.bounded_native_test_count(), 0);
        assert_eq!(pair.native.cpu.regs[0], 500);
    }
}

/// An external device with a timer that interrupts every `PERIOD` ns until
/// the guest writes to its register, and a debugger that answers each word.
#[derive(Clone, Default)]
struct Timer(Arc<Mutex<TimerState>>);

#[derive(Default)]
struct TimerState {
    now: u64,
    deadline: u64,
    is_pending: bool,
}

const PERIOD: u64 = 333;
const TIMER_BASE: u32 = 0x1000_0000;

impl MmioDevice for Timer {
    fn read(&mut self, _address: u64, data: &mut [u8]) {
        let now = self.0.lock().unwrap().now.to_le_bytes();
        data.copy_from_slice(&now[..data.len()]);
    }

    fn write(&mut self, _address: u64, _data: &[u8]) {
        self.0.lock().unwrap().is_pending = false;
    }
}

impl Arm926Platform for Timer {
    fn tick(&mut self, now_ns: u64, dcc: &mut Dcc) -> Result<Lines> {
        if let Some(word) = dcc.take_tx() {
            dcc.offer_rx(word.rotate_left(3) ^ 0x55);
        }
        let mut timer = self.0.lock().unwrap();
        timer.now = now_ns;
        while timer.deadline <= now_ns {
            timer.is_pending = true;
            timer.deadline += PERIOD;
        }
        Ok(Lines {
            irq: timer.is_pending,
            ..Lines::default()
        })
    }

    fn deadline_ns(&self) -> Option<u64> {
        Some(self.0.lock().unwrap().deadline)
    }

    fn save(&self) -> Result<Vec<u8>> {
        let timer = self.0.lock().unwrap();
        Ok([timer.now, timer.deadline, u64::from(timer.is_pending)]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect())
    }
}

struct TimerFactory;

impl PlatformFactory for TimerFactory {
    fn identity(&self) -> &str {
        "native-timer-1"
    }

    fn create(
        &self,
        _ram: DmaMemory,
        bus: &mut MmioBus,
        _saved: Option<&[u8]>,
    ) -> Result<Box<dyn Arm926Platform>> {
        let timer = Timer::default();
        timer.0.lock().unwrap().deadline = PERIOD;
        let range = MmioRange {
            base: u64::from(TIMER_BASE),
            len: 0x1000,
        };
        bus.register(range, Box::new(timer.clone()))?;
        Ok(Box::new(timer))
    }
}

/// An external device that copies the function at an address to `FUNCTION`
/// when the guest writes the address to its register.
struct Copier(DmaMemory);

const COPIER_BASE: u32 = 0x1000_0000;
const FUNCTION: u32 = 0x2000;

impl MmioDevice for Copier {
    fn read(&mut self, _address: u64, data: &mut [u8]) {
        data.fill(0);
    }

    fn write(&mut self, _address: u64, data: &[u8]) {
        let source = u32::from_le_bytes(data.try_into().unwrap());
        let mut function = [0; 8];
        self.0.read(source, &mut function).unwrap();
        self.0.write(FUNCTION, &function).unwrap();
    }
}

struct NoInterrupts;

impl Arm926Platform for NoInterrupts {
    fn tick(&mut self, _now_ns: u64, _dcc: &mut Dcc) -> Result<Lines> {
        Ok(Lines::default())
    }

    fn save(&self) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }
}

struct CopierFactory;

impl PlatformFactory for CopierFactory {
    fn identity(&self) -> &str {
        "native-copier-1"
    }

    fn create(
        &self,
        ram: DmaMemory,
        bus: &mut MmioBus,
        _saved: Option<&[u8]>,
    ) -> Result<Box<dyn Arm926Platform>> {
        let range = MmioRange {
            base: u64::from(COPIER_BASE),
            len: 0x1000,
        };
        bus.register(range, Box::new(Copier(ram)))?;
        Ok(Box::new(NoInterrupts))
    }
}

/// The program has a device copy another function over the one that it has
/// called natively, and calls it after an invalidation of the ICache.
#[test]
fn a_transfer_of_an_external_platform_replaces_running_code() {
    const FUNCTIONS: u32 = 0x3000;
    let words = [
        0xe206_7001, // next: and r7, r6, #1
        0xe3a0_8a03, // mov r8, #0x3000
        0xe088_8207, // add r8, r8, r7, lsl #4
        0xe581_8000, // str r8, [r1]
        0xee07_0f15, // mcr p15, 0, r0, c7, c5, 0
        0xe3a0_9064, // mov r9, #100
        0xe12f_ff35, // call: blx r5
        0xe08a_a000, // add r10, r10, r0
        0xe259_9001, // subs r9, r9, #1
        0x1aff_fffb, // bne call
        0xe286_6001, // add r6, r6, #1
        0xeaff_fff3, // b next
    ];
    // From `next` to the calls, the loop with its function, and the end.
    const ROUND: u64 = 6 + 100 * (4 + 2) + 2;
    for quantum in [31, 1000, 100_000] {
        let mut pair = Pair::new(0, RAM_SIZE, |memory| {
            let clock = Arc::new(TimingContext::with_mode(ClockMode::Retired));
            let mut board =
                Arm926BoardVcpu::with_platform(memory, Arc::new(CopierFactory), clock).unwrap();
            board.bridge.trace_pc.set(None);
            board.cpu.regs[1] = COPIER_BASE;
            board.cpu.regs[5] = FUNCTION;
            board
        });
        pair.store_words(0, &words);
        // mov r0, #1; bx lr, and the same with 3
        pair.store_words(FUNCTIONS, &[0xe3a0_0001, 0xe12f_ff1e]);
        pair.store_words(FUNCTIONS + 0x10, &[0xe3a0_0003, 0xe12f_ff1e]);
        pair.run_total(40 * ROUND, quantum);
        assert_eq!(pair.native.cpu.regs[6], 40, "budgets of {quantum}");
        assert_eq!(pair.native.cpu.regs[10], 20 * 100 * (1 + 3));
        if quantum > 64 {
            pair.assert_mostly_native();
        }
    }
}

#[test]
fn an_external_platform_sees_each_deadline_at_its_instruction() {
    let words = [
        0xea00_0007, // b main
        0xeaff_fffe, // b .
        0xeaff_fffe, // b .
        0xeaff_fffe, // b .
        0xeaff_fffe, // b .
        0xeaff_fffe, // b .
        0xe28b_b001, // add r11, r11, #1 (the IRQ handler)
        0xe581_b000, // str r11, [r1]
        0xe25e_f004, // subs pc, lr, #4
        // main:
        0xe321_f053, // msr cpsr_c, #0x53
        0xe5b2_3040, // loop: ldr r3, [r2, #0x40]!
        0xe3c2_2c01, // bic r2, r2, #0x100
        0xe023_40e4, // eor r4, r3, r4, ror #1
        0xe582_4004, // str r4, [r2, #4]
        0xe591_7000, // ldr r7, [r1]
        0xe085_5007, // add r5, r5, r7
        0xee01_5e10, // mcr p14, 0, r5, c1, c0, 0
        0xee11_6e10, // mrc p14, 0, r6, c1, c0, 0
        0xe086_53e5, // add r5, r6, r5, ror #7
        0xe195_81a4, // orrs r8, r5, r4, lsr #3
        0xe0a9_9008, // adc r9, r9, r8
        0xe02a_a009, // eor r10, r10, r9
        0xeaff_fff2, // b loop
    ];
    for quantum in [101, 1000, 20_000] {
        let mut pair = Pair::new(0, RAM_SIZE, |memory| {
            let clock = Arc::new(TimingContext::with_mode(ClockMode::Retired));
            let mut board =
                Arm926BoardVcpu::with_platform(memory, Arc::new(TimerFactory), clock).unwrap();
            board.bridge.trace_pc.set(None);
            board.cpu.regs[1] = TIMER_BASE;
            board.cpu.regs[2] = 0x8000;
            board
        });
        pair.store_words(0, &words);
        let mut retired = 0;
        while retired < 60_000 {
            retired += pair
                .run_with(|board| {
                    let clock = board.clock.clone().unwrap();
                    let _current = clock.enter();
                    board.run_retirement_budget(quantum)
                })
                .0;
        }
        let nanos = pair.native.clock.as_ref().unwrap().elapsed_nanos();
        assert_eq!(nanos, retired / 3);
        let interrupts = u64::from(pair.native.cpu.regs[11]);
        assert!(
            interrupts + 1 >= nanos / PERIOD,
            "{interrupts} in {nanos} ns"
        );
        if quantum > 200 {
            pair.assert_mostly_native();
        }
    }
}
