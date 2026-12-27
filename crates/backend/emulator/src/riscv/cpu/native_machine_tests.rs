//! Native execution of machine harts with Sv39, timers, devices, other harts and
//! checkpoints.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use rax_contracts::{VCpu, VcpuExit};
use rax_core::timing::{ClockMode, RETIREMENT_FREQUENCY_HZ, TimingContext};
use rax_isa_riscv::RiscVConfig;
use rax_isa_riscv::cpu::Priv;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::RiscVVcpu;
use crate::riscv::platform::{BASE as CLINT, FINISHER_BASE, FREQUENCY_HZ, Platform};
use crate::riscv::test_asm::{
    ECALL, FENCE, MRET, SFENCE_VMA, add, addi, amoadd_w, amoswap_w, andi, bge, blt, bne, csrr,
    jalr, jump, ld, lr_w, lw, sc_w, sd, sw, write_words,
};

pub(super) const RAM: u64 = 0x8000_0000;
pub(super) const RAM_LEN: usize = 0x2_0000;
pub(super) const PROGRAM: u64 = RAM + 0x1000;
pub(super) const HANDLER: u64 = RAM + 0x2000;
const OTHER_PROGRAM: u64 = RAM + 0x3000;
const DATA: u64 = RAM + 0x8000;
pub(super) const PAGE_TABLE: u64 = RAM + 0x1_0000;
/// Supervisor alias of [`RAM`].
pub(super) const ALIAS: u64 = 0x4000_0000;

const MSTATUS: u16 = 0x300;
const MIE: u16 = 0x304;
pub(super) const MTVEC: u16 = 0x305;
pub(super) const MCOUNTEREN: u16 = 0x306;
const MCAUSE: u32 = 0x342;
pub(super) const SATP: u16 = 0x180;
pub(super) const TIME: u32 = 0xc01;
const MSTATUS_MIE: u64 = 1 << 3;
const MSIE: u64 = 1 << 3;
const MTIE: u64 = 1 << 7;

/// RAM with a page table that maps it at its own address and at [`ALIAS`] for
/// supervisor mode.
pub(super) fn machine(
    harts: u8,
    timing: Arc<TimingContext>,
) -> (Arc<GuestMemoryMmap>, Arc<Platform>) {
    let ranges = [(GuestAddress(RAM), RAM_LEN)];
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&ranges).unwrap());
    // A 1 GiB leaf with every permission, A and D.
    let leaf = RAM >> 12 << 10 | 0xcf;
    for address in [RAM, ALIAS] {
        let entry = GuestAddress(PAGE_TABLE + (address >> 30) * 8);
        memory.write_slice(&leaf.to_le_bytes(), entry).unwrap();
    }
    let end = RAM + RAM_LEN as u64;
    let platform = Arc::new(Platform::new(harts, end, timing, true).unwrap());
    (memory, platform)
}

pub(super) fn hart(id: u32, memory: &Arc<GuestMemoryMmap>, platform: &Arc<Platform>) -> RiscVVcpu {
    let (memory, platform) = (Arc::clone(memory), Arc::clone(platform));
    RiscVVcpu::new_in_platform(id, memory, RiscVConfig::rv64gc(), platform).unwrap()
}

fn enter_supervisor(hart: &mut RiscVVcpu, pc: u64) {
    hart.cpu
        .csr_write(SATP, 8 << 60 | PAGE_TABLE >> 12)
        .unwrap();
    hart.cpu.set_privilege(Priv::Supervisor);
    hart.cpu.set_pc(pc);
}

/// What an observer of the machine sees after one budget.
#[derive(Debug, PartialEq, Eq)]
struct Observation {
    retired: u64,
    stop: String,
    context: Vec<u8>,
    memory: Vec<u8>,
}

const TIMER_TICKS: u64 = 3;
const RUNS: u64 = 240;

/// Run a supervisor loop that a machine timer interrupts, for budgets of many
/// sizes. `native` selects the execution of each run. A change replaces the
/// hart by one that restores its checkpoint. Returns the last hart too.
fn run_interrupted_loop(native: impl Fn(u64) -> bool) -> (Vec<Observation>, RiscVVcpu) {
    let timing = Arc::new(TimingContext::with_mode(ClockMode::Retired));
    let (memory, platform) = machine(1, Arc::clone(&timing));
    let compare = CLINT + 0x4000;
    platform.write(compare, &TIMER_TICKS.to_le_bytes()).unwrap();
    let program = [
        lw(7, 13, 0),
        addi(7, 7, 1),
        sw(7, 13),
        add(6, 6, 7),
        addi(5, 5, 1),
        andi(8, 5, 63),
        bne(8, 0, -24),
        SFENCE_VMA,
        csrr(9, TIME),
        add(10, 10, 9),
        jump(-40),
    ];
    write_words(&memory, PROGRAM, &program);
    let handler = [
        csrr(31, MCAUSE),
        bge(31, 0, 28),
        ld(30, 29, 0),
        add(30, 30, 28),
        sd(30, 29),
        addi(27, 27, 1),
        add(26, 26, 5),
        MRET,
        // An exception ends the test.
        addi(25, 0, 1),
        jump(0),
    ];
    write_words(&memory, HANDLER, &handler);

    let mut current = hart(0, &memory, &platform);
    current.cpu.csr_write(MTVEC, HANDLER).unwrap();
    current.cpu.csr_write(MIE, MTIE).unwrap();
    current.cpu.csr_write(MCOUNTEREN, 7).unwrap();
    enter_supervisor(&mut current, PROGRAM);
    current.cpu.set_x(13, DATA - RAM + ALIAS);
    current.cpu.set_x(28, TIMER_TICKS);
    current.cpu.set_x(29, compare);
    current.set_jit_enabled(native(0));

    let _guard = timing.enter();
    let mut observations = Vec::new();
    for index in 0..RUNS {
        if index != 0 && native(index) != native(index - 1) {
            let context = current.save_context().unwrap();
            current = hart(0, &memory, &platform);
            current.restore_context(&context).unwrap();
            current.set_jit_enabled(native(index));
        }
        // Budgets below, near and above the distance between two interrupts.
        let budget = 1 + index * index * 37 % 2500;
        let run = current.run_retirement_budget(budget).unwrap();
        let mut bytes = vec![0; RAM_LEN];
        memory.read_slice(&mut bytes, GuestAddress(RAM)).unwrap();
        observations.push(Observation {
            retired: run.retired,
            stop: format!("{:?}", run.stop),
            context: current.save_context().unwrap(),
            memory: bytes,
        });
    }
    (observations, current)
}

#[test]
fn a_timer_interrupts_translated_native_code_at_the_same_instruction() {
    let (direct, direct_hart) = run_interrupted_loop(|_| false);
    let (native, native_hart) = run_interrupted_loop(|_| true);
    for (index, (native, direct)) in native.iter().zip(&direct).enumerate() {
        assert_eq!(native.retired, direct.retired, "run {index}");
        assert_eq!(native.stop, direct.stop, "run {index}");
        assert!(native.context == direct.context, "run {index}");
        assert!(native.memory == direct.memory, "run {index}");
    }
    assert_eq!(native_hart.cpu.x(25), 0, "no exception");
    let retired = direct_hart.instruction_count();
    let period = TIMER_TICKS * RETIREMENT_FREQUENCY_HZ / FREQUENCY_HZ;
    let interrupts = native_hart.cpu.x(27);
    // The last interrupt can be pending, or in its handler.
    assert!((retired / period).abs_diff(interrupts) <= 1, "{interrupts}");
    let stats = native_hart.jit_stats();
    // Bursts end at budgets, interrupts, the device store and the time read.
    let limit = 2 * RUNS + 4 * interrupts + 2 * retired / 200;
    assert!(stats.native_executions < limit, "{stats:?}, limit {limit}");
}

#[test]
fn a_checkpoint_moves_between_native_and_direct_execution() {
    let (direct, _) = run_interrupted_loop(|_| false);
    let (mixed, _) = run_interrupted_loop(|index| index / 7 % 2 == 0);
    for (index, (mixed, direct)) in mixed.iter().zip(&direct).enumerate() {
        assert!(mixed == direct, "run {index}");
    }
}

/// A lone hart stores to the word that it reserved, through the same or another
/// mapping, while native code has a store pointer to the page. The interpreter
/// executes some of the LRs, because a budget ends there.
#[test]
fn a_store_of_the_same_hart_ends_its_reservation() {
    const COUNT: u64 = 400;
    let program = [
        sw(5, 14),
        // Never taken. Bursts end before the blocks that exceed their budget.
        blt(5, 0, 20),
        lr_w(7, 13),
        blt(5, 0, 12),
        sw(5, 14),
        sc_w(8, 13, 7),
        add(6, 6, 8),
        addi(5, 5, -1),
        bne(5, 0, -32),
        jump(0),
    ];
    for (pointer, longest) in [DATA, DATA - RAM + ALIAS]
        .into_iter()
        .flat_map(|pointer| [(pointer, 1000), (pointer, 13), (pointer, 7)])
    {
        let failures = [false, true].map(|native| {
            let timing = Arc::new(TimingContext::with_mode(ClockMode::Retired));
            let (memory, platform) = machine(1, Arc::clone(&timing));
            write_words(&memory, PROGRAM, &program);
            let mut hart = hart(0, &memory, &platform);
            hart.set_jit_enabled(native);
            enter_supervisor(&mut hart, PROGRAM);
            hart.cpu.set_x(5, COUNT);
            hart.cpu.set_x(13, DATA);
            hart.cpu.set_x(14, pointer);
            let _guard = timing.enter();
            let mut budget = 0;
            while hart.cpu.x(5) != 0 {
                budget = budget % longest + 1;
                let run = hart.run_retirement_budget(budget).unwrap();
                assert_eq!(run.retired, budget);
            }
            assert_eq!(hart.jit_stats().native_executions != 0, native);
            hart.cpu.x(6)
        });
        assert_eq!(failures, [COUNT; 2], "{pointer:#x}, budgets to {longest}");
    }
}

/// The stores follow the LR in a loop that translates their address once. Every
/// other round executes the SC directly after its LR, so native code keeps the
/// reservation open until it reaches the loop.
#[test]
fn stores_of_a_loop_end_the_reservation_before_it() {
    const COUNT: u64 = 400;
    let program = [
        andi(9, 5, 1),
        lr_w(7, 13),
        bne(9, 0, 12),
        sc_w(8, 13, 7),
        jump(28),
        addi(15, 14, 0),
        addi(16, 0, 4),
        sw(5, 15),
        addi(16, 16, -1),
        bne(16, 0, -8),
        sc_w(8, 13, 7),
        add(6, 6, 8),
        addi(5, 5, -1),
        bne(5, 0, -52),
        jump(0),
    ];
    // Another word of the page does not belong to the reservation.
    for (pointer, expected) in [
        (DATA, COUNT / 2),
        (DATA - RAM + ALIAS, COUNT / 2),
        (DATA + 0x100, 0),
    ] {
        let failures = [false, true].map(|native| {
            let timing = Arc::new(TimingContext::with_mode(ClockMode::Retired));
            let (memory, platform) = machine(1, Arc::clone(&timing));
            write_words(&memory, PROGRAM, &program);
            let mut hart = hart(0, &memory, &platform);
            hart.set_jit_enabled(native);
            enter_supervisor(&mut hart, PROGRAM);
            hart.cpu.set_x(5, COUNT);
            hart.cpu.set_x(13, DATA);
            hart.cpu.set_x(14, pointer);
            let _guard = timing.enter();
            while hart.cpu.x(5) != 0 {
                hart.run_retirement_budget(1000).unwrap();
            }
            assert_eq!(hart.jit_stats().native_executions != 0, native);
            hart.cpu.x(6)
        });
        assert_eq!(failures, [expected; 2], "{pointer:#x}");
    }
}

/// Run `hart` until the machine powers off.
pub(super) fn run_to_shutdown(mut hart: RiscVVcpu) -> RiscVVcpu {
    for _ in 0..200_000 {
        match hart.run().unwrap() {
            VcpuExit::Shutdown => return hart,
            VcpuExit::Hlt => {}
            exit => panic!("{exit:?} at {:#x}", hart.current_pc()),
        }
    }
    panic!("the machine does not power off");
}

/// One hart reads a page through a translation that this thread replaces and
/// fences remotely. Returns the last published round and the older value that
/// the hart read after it, if any.
fn read_during_remote_fences(native: bool) -> Option<(u64, u64)> {
    const CHECKS: usize = 60;
    /// Index of the instructions that report a stale value.
    const FAILURE: usize = 4 * CHECKS + 3;
    const FENCE_READS: u32 = 0x0220_000f; // fence r, r
    /// Supervisor address of the page that every round maps anew.
    const PROBE: u64 = 0xc000_0000;
    let rounds: u32 = if native { 1200 } else { 200 };
    let frames = [RAM + 0x9000, RAM + 0xa000];
    let (published, progress, stale) = (DATA, DATA + 0x100, DATA + 0x200);
    let timing = Arc::new(TimingContext::with_mode(ClockMode::Wall));
    let (memory, platform) = machine(2, timing);
    let store = |address, value: u32| {
        memory
            .store(value, GuestAddress(address), Ordering::SeqCst)
            .unwrap();
    };
    let load = |address| -> u32 {
        memory
            .load(GuestAddress(address), Ordering::SeqCst)
            .unwrap()
    };
    let write_entry = |address, entry: u64| {
        memory
            .store(entry, GuestAddress(address), Ordering::SeqCst)
            .unwrap();
    };
    let table = |level: u64| PAGE_TABLE + level * 0x1000;
    let leaf = |frame: u64| frame >> 12 << 10 | 0xcf;
    write_entry(table(0) + (PROBE >> 30) * 8, table(1) >> 12 << 10 | 1);
    write_entry(table(1), table(2) >> 12 << 10 | 1);
    write_entry(table(2), leaf(frames[0]));

    // The page holds at least the round that was published before it is read.
    let distance = |from: usize, to: usize| 4 * (to as i32 - from as i32);
    let checks = (0..CHECKS).flat_map(|check| {
        [
            lw(7, 13, 0),
            FENCE_READS,
            lw(8, 14, 0),
            blt(8, 7, distance(4 * check + 3, FAILURE)),
        ]
    });
    let mut program: Vec<u32> = checks.collect();
    program.extend([
        addi(5, 5, 1),
        sw(5, 15),
        jump(distance(FAILURE - 1, 0)),
        // FAILURE
        addi(9, 0, 1),
        sw(9, 16),
        jump(0),
    ]);
    write_words(&memory, PROGRAM, &program);

    // This thread acts for the first hart, which makes the memory a shared one.
    let _initiator = hart(0, &memory, &platform);
    let mut target = hart(1, &memory, &platform);
    target.set_jit_enabled(native);
    enter_supervisor(&mut target, PROGRAM);
    target.cpu.set_x(13, published);
    target.cpu.set_x(14, PROBE);
    target.cpu.set_x(15, progress);
    target.cpu.set_x(16, stale);
    let worker = std::thread::spawn(move || run_to_shutdown(target));

    for round in 1..=rounds {
        // Let the target use the current translation.
        let before = load(progress);
        while load(progress).wrapping_sub(before) < 2 && load(stale) == 0 {
            assert!(!worker.is_finished(), "the target stopped in round {round}");
            std::thread::yield_now();
        }
        let frame = frames[round as usize % 2];
        store(frame, round);
        write_entry(table(2), leaf(frame));
        assert_eq!(platform.sbi_remote_fence(0b10, 0, false, true), 0);
        store(published, round);
    }
    let stale_read = load(stale) != 0;
    platform
        .write(FINISHER_BASE, &0x5555u32.to_le_bytes())
        .unwrap();
    let target = worker.join().unwrap();
    assert_eq!(target.jit_stats().native_executions != 0, native);
    stale_read.then(|| (target.cpu.x(7), target.cpu.x(8)))
}

#[test]
fn a_remote_fence_returns_after_the_last_use_of_an_old_translation() {
    for native in [false, true] {
        assert_eq!(read_during_remote_fences(native), None, "native {native}");
    }
}

#[test]
fn harts_that_fence_each_other_do_not_wait_for_ever() {
    const FENCES: u64 = 2000;
    const RFENCE: u64 = 0x5246_4e43;
    let finished = DATA;
    let timing = Arc::new(TimingContext::with_mode(ClockMode::Wall));
    let (memory, platform) = machine(2, timing);
    let program = [
        addi(10, 0, 0),
        addi(11, 0, -1), // every hart
        ECALL,
        add(6, 6, 10),
        addi(5, 5, -1),
        bne(5, 0, -20),
        amoadd_w(0, 13, 14),
        jump(0),
    ];
    write_words(&memory, PROGRAM, &program);
    let workers = [0, 1].map(|id| {
        let mut hart = hart(id, &memory, &platform);
        hart.set_jit_enabled(true);
        enter_supervisor(&mut hart, PROGRAM);
        hart.cpu.set_x(5, FENCES);
        hart.cpu.set_x(13, finished);
        hart.cpu.set_x(14, 1);
        // remote_sfence_vma on one hart and remote_fence_i on the other
        hart.cpu.set_x(16, u64::from(id));
        hart.cpu.set_x(17, RFENCE);
        std::thread::spawn(move || run_to_shutdown(hart))
    });
    let count = || -> u32 { memory.read_obj(GuestAddress(finished)).unwrap() };
    while count() != 2 && workers.iter().all(|worker| !worker.is_finished()) {
        std::thread::yield_now();
    }
    platform
        .write(FINISHER_BASE, &0x5555u32.to_le_bytes())
        .unwrap();
    for hart in workers.map(|worker| worker.join().unwrap()) {
        assert_eq!((hart.cpu.x(5), hart.cpu.x(6)), (0, 0));
    }
}

/// One hart replaces an instruction that the other one executes all the time
/// through another mapping. `FENCE.I` behind a load of the announcement has to
/// make it visible, and the old instruction must not come back after that.
#[test]
fn a_hart_sees_the_code_of_another_one_after_its_fence_i() {
    const ROUNDS: u64 = 1200;
    const FENCE_I: u32 = 0x0000_100f;
    const FUNCTION: u64 = HANDLER;
    let (announced, acknowledged, failed) = (DATA, DATA + 0x100, DATA + 0x200);
    // Round n makes the function return n.
    let writer = [
        add(12, 12, 14),
        sw(12, 15),
        FENCE,
        sw(5, 13),
        lw(7, 16, 0),
        blt(7, 5, -4),
        addi(5, 5, 1),
        bne(5, 18, -28),
        sw(19, 20),
        jump(0),
    ];
    let reader = [
        jalr(1, 15),
        blt(6, 9, 40), // failure
        lw(7, 13, 0),
        bge(9, 7, -12),
        FENCE,
        FENCE_I,
        jalr(1, 15),
        bne(6, 7, 16), // failure
        addi(9, 7, 0),
        sw(9, 16),
        jump(-40),
        // Failure
        addi(8, 0, 1),
        sw(8, 17),
        jump(0),
    ];
    for native in [[true, true], [false, true], [true, false]] {
        let timing = Arc::new(TimingContext::with_mode(ClockMode::Wall));
        let (memory, platform) = machine(2, timing);
        write_words(&memory, PROGRAM, &writer);
        write_words(&memory, OTHER_PROGRAM, &reader);
        write_words(&memory, FUNCTION, &[addi(6, 0, 0), jalr(0, 1)]);
        let mut harts = [0, 1].map(|id| hart(id, &memory, &platform));
        for (hart, is_native) in harts.iter_mut().zip(native) {
            hart.set_jit_enabled(is_native);
            hart.cpu.set_x(13, announced);
            hart.cpu.set_x(16, acknowledged);
        }
        let [writer, reader] = &mut harts;
        writer.cpu.set_pc(PROGRAM);
        for (register, value) in [
            (5, 1),
            (12, u64::from(addi(6, 0, 0))),
            (14, 1 << 20),
            (15, FUNCTION),
            (18, ROUNDS + 1),
            (19, 0x5555),
            (20, FINISHER_BASE),
        ] {
            writer.cpu.set_x(register, value);
        }
        reader.cpu.set_x(15, FUNCTION - RAM + ALIAS);
        reader.cpu.set_x(17, failed);
        enter_supervisor(reader, OTHER_PROGRAM);

        let workers = harts.map(|hart| std::thread::spawn(move || run_to_shutdown(hart)));
        let word = |address| -> u32 {
            memory
                .load(GuestAddress(address), Ordering::SeqCst)
                .unwrap()
        };
        while word(failed) == 0 && workers.iter().all(|worker| !worker.is_finished()) {
            std::thread::yield_now();
        }
        platform
            .write(FINISHER_BASE, &0x5555u32.to_le_bytes())
            .unwrap();
        let [writer, reader] = workers.map(|worker| worker.join().unwrap());
        assert_eq!(
            (word(failed), u64::from(word(acknowledged)), reader.cpu.x(9)),
            (0, ROUNDS, ROUNDS),
            "native {native:?}: the function returned {} in round {}",
            reader.cpu.x(6),
            reader.cpu.x(7),
        );
        for (hart, is_native) in [&writer, &reader].into_iter().zip(native) {
            assert_eq!(hart.jit_stats().native_executions != 0, is_native);
        }
    }
}

/// Harts take a lock with an atomic exchange and release it with an ordinary
/// store. The page of the lock-protected counter also has a reserved word, and
/// every hart writes a page of its own.
#[test]
fn native_harts_mix_ordinary_stores_with_atomics_and_reservations() {
    const HARTS: u8 = 3;
    const ROUNDS: u64 = 3000;
    let (lock, protected, reserved) = (DATA, DATA + 0x1000, DATA + 0x1100);
    let (finished, private) = (DATA + 0x2000, DATA + 0x3000);
    let timing = Arc::new(TimingContext::with_mode(ClockMode::Wall));
    let (memory, platform) = machine(HARTS, timing);
    let program = [
        amoswap_w(5, 13, 14),
        bne(5, 0, -4),
        FENCE,
        lw(7, 16, 0),
        addi(7, 7, 1),
        sw(7, 16),
        FENCE,
        sw(0, 13),
        lr_w(8, 18),
        addi(8, 8, 1),
        sc_w(9, 18, 8),
        bne(9, 0, -12),
        lw(8, 17, 0),
        addi(8, 8, 1),
        sw(8, 17),
        addi(12, 12, -1),
        bne(12, 0, -64),
        amoadd_w(0, 19, 14),
        jump(0),
    ];
    write_words(&memory, PROGRAM, &program);
    let private_page = |id: u8| private + u64::from(id) * 0x1000;
    let workers: Vec<_> = (0..HARTS)
        .map(|id| {
            let mut hart = hart(u32::from(id), &memory, &platform);
            hart.set_jit_enabled(true);
            hart.cpu.set_pc(PROGRAM);
            hart.cpu.set_x(12, ROUNDS);
            hart.cpu.set_x(13, lock);
            hart.cpu.set_x(14, 1);
            hart.cpu.set_x(16, protected);
            hart.cpu.set_x(17, private_page(id));
            hart.cpu.set_x(18, reserved);
            hart.cpu.set_x(19, finished);
            hart
        })
        .collect();
    let workers: Vec<_> = workers
        .into_iter()
        .map(|hart| std::thread::spawn(move || run_to_shutdown(hart)))
        .collect();
    let word = |address| -> u32 {
        memory
            .load(GuestAddress(address), Ordering::SeqCst)
            .unwrap()
    };
    while word(finished) != u32::from(HARTS) && workers.iter().all(|worker| !worker.is_finished()) {
        std::thread::yield_now();
    }
    platform
        .write(FINISHER_BASE, &0x5555u32.to_le_bytes())
        .unwrap();
    for worker in workers {
        let hart = worker.join().unwrap();
        assert!(hart.jit_stats().native_executions != 0);
    }
    let total = u32::from(HARTS) * ROUNDS as u32;
    assert_eq!((word(protected), word(reserved)), (total, total));
    for id in 0..HARTS {
        assert_eq!(word(private_page(id)), ROUNDS as u32, "hart {id}");
    }
}

#[test]
fn native_harts_share_atomics_and_interrupt_each_other() {
    const ROUNDS: u64 = 300;
    let timing = Arc::new(TimingContext::with_mode(ClockMode::Wall));
    let (memory, platform) = machine(2, timing);
    let software = CLINT + 4;
    let (counter, acknowledged) = (DATA, DATA + 0x100);
    // Interrupts the other hart and counts until it has answered.
    let first = [
        sw(14, 15),
        lr_w(7, 13),
        addi(7, 7, 1),
        sc_w(8, 13, 7),
        bne(8, 0, -12),
        addi(6, 6, 1),
        lw(9, 16, 0),
        blt(9, 5, -24),
        addi(5, 5, 1),
        bne(5, 18, -36),
        sw(19, 20),
        jump(0),
    ];
    write_words(&memory, PROGRAM, &first);
    // Counts for ever in supervisor mode.
    let second = [
        lr_w(7, 13),
        addi(7, 7, 1),
        sc_w(8, 13, 7),
        bne(8, 0, -12),
        addi(6, 6, 1),
        jump(-20),
    ];
    write_words(&memory, OTHER_PROGRAM, &second);
    let handler = [sw(0, 15), addi(30, 0, 1), amoadd_w(0, 16, 30), MRET];
    write_words(&memory, HANDLER, &handler);

    let mut harts = [0, 1].map(|id| hart(id, &memory, &platform));
    for hart in &mut harts {
        hart.set_jit_enabled(true);
        hart.cpu.csr_write(MTVEC, HANDLER).unwrap();
        hart.cpu.set_x(13, counter);
        hart.cpu.set_x(15, software);
        hart.cpu.set_x(16, acknowledged);
    }
    let [sender, receiver] = &mut harts;
    sender.cpu.set_pc(PROGRAM);
    sender.cpu.set_x(5, 1);
    sender.cpu.set_x(14, 1);
    sender.cpu.set_x(18, ROUNDS + 1);
    sender.cpu.set_x(19, 0x5555);
    sender.cpu.set_x(20, FINISHER_BASE);
    receiver.cpu.csr_write(MSTATUS, MSTATUS_MIE).unwrap();
    receiver.cpu.csr_write(MIE, MSIE).unwrap();
    receiver.cpu.set_x(13, counter - RAM + ALIAS);
    enter_supervisor(receiver, OTHER_PROGRAM);

    let workers = harts.map(|hart| std::thread::spawn(move || run_to_shutdown(hart)));
    let harts = workers.map(|worker| worker.join().unwrap());
    let word = |address| u64::from(memory.read_obj::<u32>(GuestAddress(address)).unwrap());
    assert_eq!(word(acknowledged), ROUNDS);
    // The receiver can have stopped between its store and its own count.
    let counted = harts[0].cpu.x(6) + harts[1].cpu.x(6);
    let shared = word(counter);
    assert!(
        shared == counted || shared == counted + 1,
        "{shared}, {counted}"
    );
    for hart in &harts {
        assert!(hart.jit_stats().native_executions != 0);
    }
}
