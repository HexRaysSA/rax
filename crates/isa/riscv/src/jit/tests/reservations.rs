//! LR and SC pairs that run without the runtime, and every way to leave them.

use rax_model_riscv::{Isa, RiscVConfig, RiscVExit, Xlen, cause};

use super::super::helpers;
use super::asm::*;
use super::regions::compare;
use super::walker::{Random, seed_or};
use super::{CODE, DATA, config};
use crate::cpu::RiscVCpu;
use crate::jit::verify_enabled;

const SEED: u64 = 0x5eed_0007;

/// LR or SC of 4 (`2`) or 8 bytes (`3`) with ordering bits `aq` and `rl`.
fn reserved(funct5: u32, width: u32, order: u32, rd: u32, rs1: u32, rs2: u32) -> u32 {
    (funct5 << 27) | (order << 25) | (rs2 << 20) | (rs1 << 15) | (width << 12) | (rd << 7) | 0x2f
}

fn lr(width: u32, order: u32, rd: u32, rs1: u32) -> u32 {
    reserved(0b00010, width, order, rd, rs1, 0)
}

fn sc(width: u32, order: u32, rd: u32, rs1: u32, rs2: u32) -> u32 {
    reserved(0b00011, width, order, rd, rs1, rs2)
}

/// Swaps `x12` into the word at `x10` while it equals `x11`, as compilers
/// expand a compare and exchange, `x5` times.
fn exchange_loop(width: u32, order: u32) -> [u32; 10] {
    [
        lr(width, order & 2, 13, 10),
        bne(13, 11, 12),
        sc(width, order & 1, 14, 10, 12),
        bne(14, 0, -12),
        // Exchange the roles of the two values.
        addi(15, 11, 0),
        addi(11, 12, 0),
        addi(12, 15, 0),
        addi(5, 5, -1),
        bne(5, 0, -32),
        ECALL,
    ]
}

fn prepare_exchange(count: u64, expected: u64) -> impl Fn(&mut RiscVCpu) {
    move |cpu| {
        cpu.write_memory(DATA, &0x8000_0001u64.to_le_bytes())
            .unwrap();
        cpu.set_x(5, count);
        cpu.set_x(10, DATA);
        cpu.set_x(11, expected);
        cpu.set_x(12, 0x7fff_0002);
    }
}

#[test]
fn a_compare_and_exchange_stays_in_native_code() {
    for (width, expected) in [(2, 0xffff_ffff_8000_0001), (3, 0x8000_0001)] {
        let program = exchange_loop(width, 0);
        let calls = |count| {
            let before = helpers::calls();
            let prepare = prepare_exchange(count, expected);
            let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, u64::MAX, prepare);
            assert_eq!(exit, RiscVExit::Ecall);
            assert_eq!(cpu.instret(), count * 9);
            helpers::calls() - before
        };
        // The first pass fills the TLB. More passes need no further calls.
        let (many, few) = (calls(1000), calls(10));
        assert!(
            many == few || verify_enabled(),
            "width {width}: {many} and {few} calls"
        );
    }
}

#[test]
fn a_budget_can_end_between_the_pair() {
    for config in [RiscVConfig::rv64gc(), config(Xlen::Rv32, Isa::rv64gc())] {
        let widths: &[u32] = if config.xlen == Xlen::Rv64 {
            &[2, 3]
        } else {
            &[2]
        };
        for &width in widths {
            for order in 0..4 {
                let program = exchange_loop(width, order);
                // The second value never matches, so the loop leaves the pair.
                for expected in [0xffff_ffff_8000_0001, 0x8000_0001, 5] {
                    for budget in 0..40 {
                        compare(config, &program, budget, prepare_exchange(4, expected));
                    }
                }
            }
        }
    }
}

/// An access between LR and SC, and an SC for another address or size, find the
/// reservation that direct execution has.
#[test]
fn a_pair_with_an_access_in_between_matches_direct_execution() {
    let between: [(&str, Vec<u32>); 9] = [
        ("load", vec![lw(7, 10, 0)]),
        ("store to the word", vec![sw(5, 10, 0)]),
        ("store to the page", vec![sw(5, 10, 64)]),
        ("another LR", vec![lr(2, 0, 7, 16)]),
        ("another address", vec![addi(17, 16, 0)]),
        ("the other size", vec![sc(3, 0, 7, 10, 12)]),
        ("counter", vec![csrr(7, 0xc02)]),
        ("vector store", vec![vsetvli(0, 0, 0), 0x0205_0427]),
        ("division", vec![0x0253_43b3]), // div x7, x6, x5
    ];
    for (name, instructions) in between {
        let mut program = vec![addi(17, 10, 0), lr(2, 0, 13, 10)];
        program.extend(instructions);
        program.extend([sc(2, 0, 14, 17, 12), add(18, 18, 14), addi(12, 12, 1)]);
        program.push(addi(5, 5, -1));
        program.push(bne(5, 0, -4 * program.len() as i32));
        program.push(ECALL);
        for budget in (0..60).chain([u64::MAX]) {
            println!("{name}, budget {budget}");
            compare(RiscVConfig::rv64gc(), &program, budget, |cpu| {
                prepare_exchange(20, 0)(cpu);
                cpu.set_x(6, 1000);
                cpu.set_x(16, DATA + 0x100);
            });
        }
    }
}

/// The interpreter executes an SC that changes compiled code. It has to find
/// the reservation, or the loop never ends.
#[test]
fn a_pair_can_change_compiled_code() {
    let program = [
        lr(2, 0, 13, 10),
        addi(13, 13, 0),
        sc(2, 0, 14, 10, 12),
        bne(14, 0, -12),
        addi(5, 5, -1),
        bne(5, 0, -20),
        // Replaced by `addi x6, x6, 2`.
        addi(6, 6, 1),
        ECALL,
    ];
    let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, 10_000, |cpu| {
        cpu.set_x(5, 30);
        cpu.set_x(10, CODE + 24);
        cpu.set_x(12, u64::from(addi(6, 6, 2)));
    });
    assert_eq!((exit, cpu.x(6)), (RiscVExit::Ecall, 2));
}

#[test]
fn faults_of_the_pair_match_direct_execution() {
    let program = [
        lr(2, 0, 13, 10),
        sc(2, 0, 14, 11, 12),
        addi(5, 5, -1),
        bne(5, 0, -12),
        ECALL,
    ];
    // Unmapped and misaligned addresses, for either instruction.
    for (load, store, expected) in [
        (DATA, DATA, None),
        (DATA + 2, DATA, Some(cause::LOAD_MISALIGNED)),
        (DATA, DATA + 1, Some(cause::STORE_MISALIGNED)),
        (0x10_0000, DATA, Some(cause::LOAD_ACCESS_FAULT)),
        (DATA, 0x10_0000, Some(cause::STORE_ACCESS_FAULT)),
    ] {
        let (_, exit) = compare(RiscVConfig::rv64gc(), &program, 1000, |cpu| {
            cpu.set_x(5, 30);
            cpu.set_x(10, load);
            cpu.set_x(11, store);
        });
        match (exit, expected) {
            (RiscVExit::Trap(trap), Some(cause)) => assert_eq!(trap.cause, cause),
            (RiscVExit::Ecall, None) => {}
            other => panic!("{other:?}"),
        }
    }
}

/// Kernels end a reservation with an SC when they return from a trap. Nearly
/// always there is none, and the SC fails without the runtime.
#[test]
fn a_store_conditional_fails_in_native_code_without_a_reservation() {
    for width in [2, 3] {
        for order in 0..4 {
            let program = [
                sc(width, order, 14, 10, 12),
                add(18, 18, 14),
                addi(5, 5, -1),
                bne(5, 0, -12),
                ECALL,
            ];
            let calls = |count| {
                let before = helpers::calls();
                let prepare = prepare_exchange(count, 0);
                let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, u64::MAX, prepare);
                assert_eq!((exit, cpu.x(18)), (RiscVExit::Ecall, count));
                helpers::calls() - before
            };
            // The first pass fills the TLB.
            let (many, few) = (calls(1000), calls(10));
            assert!(
                many == few || verify_enabled(),
                "width {width}, order {order}: {many} and {few} calls"
            );
        }
    }
}

#[test]
fn faults_of_a_store_conditional_do_not_need_a_reservation() {
    let program = [
        // Finds the translation of the page.
        sc(2, 0, 14, 10, 12),
        sc(3, 0, 14, 11, 12),
        addi(5, 5, -1),
        bne(5, 0, -12),
        ECALL,
    ];
    for (address, expected) in [
        (DATA + 4, cause::STORE_MISALIGNED),
        (DATA + 0xffc, cause::STORE_MISALIGNED),
        (0x10_0000, cause::STORE_ACCESS_FAULT),
    ] {
        let (_, exit) = compare(RiscVConfig::rv64gc(), &program, 1000, |cpu| {
            cpu.set_x(5, 30);
            cpu.set_x(10, DATA);
            cpu.set_x(11, address);
        });
        let RiscVExit::Trap(trap) = exit else {
            panic!("{exit:?} at {address:#x}");
        };
        assert_eq!((trap.cause, trap.tval), (expected, address));
    }
}

/// Random straight programs of LR, SC, ordinary accesses and register
/// operations on a few addresses, inside a loop.
#[test]
fn random_reservations_match_direct_execution() {
    let seed = seed_or(SEED);
    let mut random = Random::new(seed);
    for case in 0..400 {
        let mut program = Vec::new();
        for _ in 0..2 + random.below(14) {
            let base = 10 + random.below(3) as u32;
            let value = 13 + random.below(4) as u32;
            let width = 2 + random.below(2) as u32;
            let order = random.below(4) as u32;
            program.push(match random.below(12) {
                0..=2 => lr(width, order, value, base),
                3..=6 => sc(width, order, value, base, 13 + random.below(4) as u32),
                7 => sw(value, base, 0),
                8 => ld(value, base, 0),
                9 => addi(value, value, 1),
                10 => reserved(0, width, order, value, base, value),
                // Skips the next instruction, or the one before the counter.
                _ => bne(value, 0, 8),
            });
        }
        program.push(NOP);
        program.push(addi(5, 5, -1));
        program.push(bne(5, 0, -4 * program.len() as i32));
        program.push(ECALL);
        let addresses = [0, 1, 2].map(|_| DATA + 8 * random.below(3));
        for budget in [random.below(40), random.below(400), u64::MAX] {
            println!("seed {seed:#x} case {case} budget {budget}: {program:08x?}");
            compare(RiscVConfig::rv64gc(), &program, budget, |cpu| {
                cpu.set_x(5, 20);
                for (register, &address) in (10..).zip(&addresses) {
                    cpu.set_x(register, address);
                }
            });
        }
    }
}
