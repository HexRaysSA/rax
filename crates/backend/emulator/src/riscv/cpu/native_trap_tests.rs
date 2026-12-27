//! Environment calls, page faults, address fences and time reads of machines
//! that stay in native code.

use std::sync::Arc;

use rax_contracts::{RetirementStop, VCpu, VcpuExit};
use rax_core::timing::{ClockMode, TimingContext};
use rax_isa_riscv::cpu::{Priv, cause};
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::RiscVVcpu;
use super::native_machine_tests::{
    ALIAS, HANDLER, MCOUNTEREN, MTVEC, PAGE_TABLE, PROGRAM, RAM, RAM_LEN, SATP, TIME, hart,
    machine, run_to_shutdown,
};
use crate::riscv::platform::{FINISHER_BASE, Platform};
use crate::riscv::test_asm::{
    EBREAK, ECALL, SRET, add, addi, blt, bne, csrr, csrrw, csrw, jump, lw, sd, sfence_vma, srli,
    sub, sw, write_words,
};

const SSCRATCH: u32 = 0x140;
const SEPC: u32 = 0x141;
const SCAUSE: u32 = 0x142;
const STVAL: u32 = 0x143;
const STVEC: u16 = 0x105;
const MEDELEG: u16 = 0x302;

/// Machine handler that powers the machine off.
const POWER_OFF: u64 = RAM + 0x2800;
/// User addresses whose pages are mapped when they are first accessed.
const DEMAND: u64 = 0xc000_0000;
const PAGES: u64 = 40;
const CALLS_PER_PAGE: i32 = 40;
/// The kernel changes between these frames at every call.
const FRAMES: [u64; 2] = [RAM + 0x9000, RAM + 0xa000];

/// A process that makes a system call after each update of a page. The kernel
/// maps pages when they fault, and gives the page another frame at every call.
fn system(timing: Arc<TimingContext>) -> (Arc<GuestMemoryMmap>, RiscVVcpu) {
    let (memory, platform) = machine(1, timing);
    let table = |level: u64| PAGE_TABLE + level * 0x1000;
    let entry = |address: u64, value: u64| {
        memory
            .write_slice(&value.to_le_bytes(), GuestAddress(address))
            .unwrap();
    };
    // V, R, W, X, U, A and D for the program, the same without X for its data.
    entry(table(0) + (ALIAS >> 30) * 8, RAM >> 12 << 10 | 0xdf);
    entry(table(0) + (DEMAND >> 30) * 8, table(1) >> 12 << 10 | 1);
    entry(table(1), table(2) >> 12 << 10 | 1);
    let leaves = FRAMES.map(|frame| frame >> 12 << 10 | 0xd7);

    let program = [
        lw(7, 5, 0),
        add(8, 8, 7),
        addi(7, 7, 1),
        sw(7, 5),
        ECALL,
        addi(6, 6, -1),
        bne(6, 0, -24),
        add(5, 5, 9),
        addi(6, 0, CALLS_PER_PAGE),
        addi(11, 11, -1),
        bne(11, 0, -40),
        EBREAK,
    ];
    write_words(&memory, PROGRAM, &program);
    let kernel = [
        csrrw(31, SSCRATCH, 31),
        csrr(30, SCAUSE),
        addi(29, 0, cause::ECALL_U as i32),
        bne(30, 29, 60),
        csrr(30, SEPC),
        addi(30, 30, 4),
        csrw(SEPC, 30),
        sub(29, 5, 28),
        srli(29, 29, 9),
        add(29, 29, 27),
        sd(22, 29),
        sfence_vma(5, 0),
        add(21, 22, 0),
        add(22, 26, 0),
        add(26, 21, 0),
        addi(10, 10, 1),
        csrrw(31, SSCRATCH, 31),
        SRET,
        // A page fault
        csrr(30, STVAL),
        sub(29, 30, 28),
        srli(29, 29, 9),
        add(29, 29, 27),
        sd(26, 29),
        sfence_vma(30, 0),
        addi(25, 25, 1),
        csrrw(31, SSCRATCH, 31),
        SRET,
    ];
    write_words(&memory, HANDLER, &kernel);
    write_words(&memory, POWER_OFF, &[sw(24, 23), jump(0)]);

    let mut hart = hart(0, &memory, &platform);
    let delegated =
        1 << cause::ECALL_U | 1 << cause::LOAD_PAGE_FAULT | 1 << cause::STORE_PAGE_FAULT;
    for (csr, value) in [
        (MEDELEG, delegated),
        (MTVEC, POWER_OFF),
        (STVEC, HANDLER),
        (SATP, 8 << 60 | PAGE_TABLE >> 12),
    ] {
        hart.cpu.csr_write(csr, value).unwrap();
    }
    hart.cpu.set_privilege(Priv::User);
    hart.cpu.set_pc(PROGRAM - RAM + ALIAS);
    for (register, value) in [
        (5, DEMAND),
        (6, CALLS_PER_PAGE as u64),
        (9, 0x1000),
        (11, PAGES),
        (22, leaves[1]),
        (23, FINISHER_BASE),
        (24, 0x5555),
        (26, leaves[0]),
        (27, table(2)),
        (28, DEMAND),
        (31, 0x1234),
    ] {
        hart.cpu.set_x(register, value);
    }
    (memory, hart)
}

fn ram(memory: &GuestMemoryMmap) -> Vec<u8> {
    let mut bytes = vec![0; RAM_LEN];
    memory.read_slice(&mut bytes, GuestAddress(RAM)).unwrap();
    bytes
}

fn check_result(hart: &RiscVVcpu) {
    let calls = PAGES * CALLS_PER_PAGE as u64;
    assert_eq!((hart.cpu.x(10), hart.cpu.x(25)), (calls, PAGES));
    // Both frames count half of the updates.
    assert_eq!(hart.cpu.x(8), (0..calls).map(|call| call / 2).sum::<u64>());
}

#[test]
fn system_calls_and_page_faults_stay_in_native_code() {
    let [direct, native] = [false, true].map(|native| {
        let timing = Arc::new(TimingContext::with_mode(ClockMode::Retired));
        let (memory, mut hart) = system(timing);
        hart.set_jit_enabled(native);
        let hart = run_to_shutdown(hart);
        check_result(&hart);
        (hart.save_context().unwrap(), ram(&memory), hart)
    });
    assert_eq!(native.2.instruction_count(), direct.2.instruction_count());
    assert!(native.0 == direct.0, "the harts differ");
    assert!(native.1 == direct.1, "the memories differ");
    // Every fault enters native code again.
    let entries = native.2.jit_stats().native_executions;
    assert!(
        entries < 4 * PAGES || runs_regions_alone(),
        "{entries} entries"
    );
}

/// `RAX_JIT_VERIFY` compares each region with the interpreter, so native code
/// ends after every one.
fn runs_regions_alone() -> bool {
    std::env::var_os("RAX_JIT_VERIFY").is_some()
}

#[test]
fn traps_end_retirement_budgets_as_single_steps_do() {
    let run = |native: bool| {
        let timing = Arc::new(TimingContext::with_mode(ClockMode::Retired));
        let (memory, mut hart) = system(Arc::clone(&timing));
        hart.set_jit_enabled(native);
        let _guard = timing.enter();
        let mut runs = Vec::new();
        for index in 0u64.. {
            let run = hart.run_retirement_budget(1 + index * 37 % 90).unwrap();
            let finished = matches!(run.stop, RetirementStop::Exit(VcpuExit::Shutdown));
            runs.push((
                run.retired,
                format!("{:?}", run.stop),
                hart.save_context().unwrap(),
            ));
            if finished {
                break;
            }
        }
        check_result(&hart);
        (runs, ram(&memory))
    };
    let (direct, native) = (run(false), run(true));
    assert_eq!(native.0.len(), direct.0.len());
    for (index, (native, direct)) in native.0.iter().zip(&direct.0).enumerate() {
        assert_eq!((native.0, &native.1), (direct.0, &direct.1), "run {index}");
        assert!(native.2 == direct.2, "run {index}");
    }
    assert!(native.1 == direct.1, "the memories differ");
}

/// Read the time in a loop that ends when it goes backwards or after `reads`.
fn read_time(mode: ClockMode, reads: u64) -> RiscVVcpu {
    let timing = Arc::new(TimingContext::with_mode(mode));
    let (memory, platform): (_, Arc<Platform>) = machine(1, timing);
    let program = [
        csrr(9, TIME),
        blt(9, 8, 16),
        add(8, 9, 0),
        addi(5, 5, -1),
        bne(5, 0, -16),
        sw(24, 23),
        jump(0),
    ];
    write_words(&memory, PROGRAM, &program);
    let mut hart = hart(0, &memory, &platform);
    hart.set_jit_enabled(true);
    hart.cpu.csr_write(MCOUNTEREN, 7).unwrap();
    hart.cpu.set_privilege(Priv::Supervisor);
    hart.cpu.set_pc(PROGRAM);
    hart.cpu.set_x(5, reads);
    hart.cpu.set_x(23, FINISHER_BASE);
    hart.cpu.set_x(24, 0x5555);
    run_to_shutdown(hart)
}

#[test]
fn native_code_reads_the_host_clock() {
    const READS: u64 = 100_000;
    let hart = read_time(ClockMode::Wall, READS);
    assert_eq!(hart.cpu.x(5), 0, "the time went backwards");
    assert_ne!(hart.cpu.x(8), 0);
    let stats = hart.jit_stats();
    // The end of a slice and requests of the host end native code.
    assert!(
        stats.native_executions < READS / 100 || runs_regions_alone(),
        "{stats:?}"
    );
    assert!(stats.interpreter_fallbacks < READS / 100, "{stats:?}");

    // `run` does not advance a retirement clock.
    let hart = read_time(ClockMode::Retired, READS);
    assert_eq!((hart.cpu.x(5), hart.cpu.x(8)), (0, 0));
}
