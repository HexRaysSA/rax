//! Compiled code that several harts use. Every test has a code address of its
//! own, because the tests run in one process.

use rax_model_riscv::{Csr, FlatMemory, RiscVConfig, RiscVExit};

use super::asm::*;
use crate::cpu::RiscVCpu;

const SIZE: usize = 0x2000;

/// A loop that adds `step` to x6 `x5` times.
fn sum(step: i32) -> Vec<u32> {
    vec![addi(6, 6, step), addi(5, 5, -1), bne(5, 0, -8), ECALL]
}

fn hart(config: RiscVConfig, base: u64, program: &[u32]) -> RiscVCpu {
    let mut cpu = RiscVCpu::new(config, Box::new(FlatMemory::new(base, SIZE)));
    cpu.write_memory(base, &assemble(program)).unwrap();
    cpu.set_pc(base);
    cpu.set_x(5, 100);
    cpu
}

/// Run to the environment call. Returns x6 and how many regions the hart
/// compiled and how many it has.
fn run(cpu: &mut RiscVCpu) -> (u64, u64, usize) {
    assert_eq!(cpu.run_user_jit(1_000_000), RiscVExit::Ecall);
    let stats = cpu.jit_stats();
    assert!(stats.native_executions != 0, "{stats:?}");
    (cpu.x(6), stats.compilations, stats.cache_entries)
}

#[test]
fn harts_with_the_same_code_compile_it_once() {
    const BASE: u64 = 0x7100_0000;
    let config = RiscVConfig::rv64gc();
    let mut first = hart(config, BASE, &sum(3));
    let (result, compiled, entries) = run(&mut first);
    assert_eq!(result, 300);
    assert!(compiled == entries as u64 && entries != 0);

    let mut second = hart(config, BASE, &sum(3));
    assert_eq!(run(&mut second), (300, 0, entries));
    drop((first, second));
    assert_eq!(run(&mut hart(config, BASE, &sum(3))), (300, 0, entries));
}

#[test]
fn other_instructions_or_extensions_have_their_own_code() {
    const BASE: u64 = 0x7200_0000;
    let config = RiscVConfig::rv64gc();
    assert_eq!(run(&mut hart(config, BASE, &sum(3))).0, 300);
    let (result, compiled, _) = run(&mut hart(config, BASE, &sum(4)));
    assert!(result == 400 && compiled != 0);

    let mut without_c = config;
    without_c.isa.c = false;
    let (result, compiled, _) = run(&mut hart(without_c, BASE, &sum(3)));
    assert!(result == 300 && compiled != 0);
    // Both programs are still known.
    for step in [3, 4] {
        let (result, compiled, _) = run(&mut hart(config, BASE, &sum(step)));
        assert_eq!((result, compiled), (100 * step as u64, 0));
    }
}

#[test]
fn a_hart_returns_to_code_that_it_replaced() {
    const BASE: u64 = 0x7300_0000;
    let mut cpu = hart(RiscVConfig::rv64gc(), BASE, &sum(1));
    let mut compiled = 0;
    for round in 0..6u64 {
        let step = 1 + (round % 2) as i32;
        cpu.write_memory(BASE, &addi(6, 6, step).to_le_bytes())
            .unwrap();
        cpu.set_pc(BASE);
        cpu.set_x(5, 100);
        cpu.set_x(6, 0);
        let result = run(&mut cpu);
        assert_eq!(result.0, 100 * step as u64, "round {round}");
        if round == 1 {
            compiled = result.1;
        }
    }
    assert_eq!(cpu.jit_stats().compilations, compiled);
}

#[test]
fn scalar_code_is_shared_whatever_vtype_is() {
    const BASE: u64 = 0x7400_0000;
    let mut config = RiscVConfig::rv64gc();
    config.isa.v = true;
    let mut first = hart(config, BASE, &sum(5));
    first.set_vl_vtype(4, 0xd0);
    let (result, _, entries) = run(&mut first);
    assert_eq!(result, 500);
    let mut second = hart(config, BASE, &sum(5));
    second.set_vl_vtype(2, 0xd8);
    assert_eq!(run(&mut second), (500, 0, entries));
    assert_eq!(second.csr_read(Csr::Vtype as u16), Ok(0xd8));
}

#[test]
fn a_stop_keeps_the_code_of_other_harts_out() {
    const BASE: u64 = 0x7500_0000;
    let config = RiscVConfig::rv64gc();
    let options = crate::cpu::SliceOptions::default();
    let mut first = hart(config, BASE, &sum(7));
    assert_eq!(run(&mut first).0, 700);

    let mut second = hart(config, BASE, &sum(7));
    second.set_native_stops(&[BASE + 4]);
    let mut stopped = 0;
    while second.pc() != BASE + 12 {
        let pc = second.pc();
        let slice = second.run_native_slice(1000, &options);
        if slice.consumed != 0 {
            assert_eq!(second.pc(), BASE + 4);
        }
        if second.pc() == BASE + 4 {
            stopped += 1;
        }
        if slice.consumed == 0 {
            assert_eq!(second.pc(), pc);
            assert_eq!(second.step(), RiscVExit::Continue);
        }
    }
    assert!(stopped >= 100);
    assert_eq!(second.x(6), 700);
}
