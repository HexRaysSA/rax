//! Two vCPUs on their own threads that share translations, code and exclusive
//! monitors while both run native code.
use super::*;
use crate::arm::aarch64::Aarch64Vcpu;
use rax_contracts::{RetirementStop, VCpu};
use rax_state::snapshot::CpuState;
use std::time::{Duration, Instant};
use vm_memory::Bytes;

const RAM_BYTES: u64 = 0x4_0000;
pub(super) const CODE: [u64; 2] = [0x1000, 0x2000];
/// The page that both CPUs access.
pub(super) const SHARED: u64 = 0x3000;
const TABLES: [u64; 3] = [0x1_0000, 0x1_1000, 0x1_2000];
/// A virtual page that the tests map to one of `FRAMES`.
pub(super) const WINDOW: u64 = 0x10_0000;
pub(super) const FRAMES: [u64; 2] = [0x3_0000, 0x3_1000];

/// Normal memory for EL1, valid, with the access flag.
pub(super) const PAGE: u64 = 0b11 | (1 << 10) | (3 << 8);
/// EL1h with all interrupts masked.
const EL1H: u64 = 0x3c5;

pub(super) const DSB_ISH: u32 = 0xd503_3b9f;
pub(super) const ISB: u32 = 0xd503_3fdf;
pub(super) const TLBI_VMALLE1IS: u32 = 0xd508_831f;

/// Longest wait for progress of the other thread.
pub(super) const LIMIT: Duration = Duration::from_secs(60);

pub(super) fn write_words(memory: &GuestMemoryMmap, address: u64, words: &[u32]) {
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    memory.write_slice(&bytes, GuestAddress(address)).unwrap();
}

pub(super) fn read(memory: &GuestMemoryMmap, address: u64) -> u64 {
    memory
        .load(GuestAddress(address), Ordering::Acquire)
        .unwrap()
}

pub(super) fn set_registers(cpu: &mut Aarch64Vcpu, registers: &[(usize, u64)]) {
    let CpuState::Aarch64(mut state) = cpu.get_state().unwrap() else {
        panic!("not an AArch64 state");
    };
    for &(index, value) in registers {
        state.regs.x[index] = value;
    }
    cpu.set_state(&CpuState::Aarch64(state)).unwrap();
}

/// Runs `cpu` for `instructions`, also past the requests of the other CPU.
pub(super) fn run(cpu: &mut Aarch64Vcpu, instructions: u64) {
    let mut remaining = instructions;
    while remaining != 0 {
        let result = cpu.run_retirement_budget(remaining).unwrap();
        assert!(
            matches!(
                result.stop,
                RetirementStop::BudgetExhausted | RetirementStop::StateChange
            ),
            "{result:?}"
        );
        remaining -= result.retired;
    }
}

/// Two CPUs of a cluster that run `programs` with the MMU on. The pages of the
/// RAM map to themselves and `WINDOW` maps to the first frame.
pub(super) fn machines(programs: [&[u32]; 2]) -> ([Aarch64Vcpu; 2], Arc<GuestMemoryMmap>) {
    const ENABLE_MMU: [u32; 8] = [
        0xd518_200a, // msr ttbr0_el1, x10
        0xd518_204b, // msr tcr_el1, x11
        0xd518_a20c, // msr mair_el1, x12
        ISB,
        0xd538_100d, // mrs x13, sctlr_el1
        0xb240_01ad, // orr x13, x13, #1
        0xd518_100d, // msr sctlr_el1, x13
        ISB,
    ];
    let memory =
        Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), RAM_BYTES as usize)]).unwrap());
    let mut write = |address, value: u64| {
        memory.write_obj(value, GuestAddress(address)).unwrap();
    };
    write(TABLES[0], TABLES[1] | 0b11);
    write(TABLES[1], TABLES[2] | 0b11);
    for page in (0..RAM_BYTES).step_by(0x1000) {
        write(descriptor_address(page), page | PAGE);
    }
    write(descriptor_address(WINDOW), FRAMES[0] | PAGE);

    let cluster = Arc::new(ArmCluster::new(2, RAM_BYTES).unwrap());
    let cpus = [0, 1].map(|id| {
        let entry = CODE[id];
        write_words(&memory, entry, &ENABLE_MMU);
        write_words(&memory, entry + 32, programs[id]);
        let mut cpu =
            Aarch64Vcpu::new_in_cluster(id as u32, Arc::clone(&memory), Arc::clone(&cluster))
                .unwrap();
        if id != 0 {
            let started = cluster.request_on(id as u64, entry, 0, EL1H).unwrap();
            assert_eq!(started, 0, "CPU_ON");
            cluster.pending_requests().unwrap();
            cpu.start_aarch64_cpu(entry, 0, EL1H).unwrap();
            cluster.complete_start(id as u32).unwrap();
        }
        // 39-bit addresses with 4 KiB pages below, nothing above.
        let tcr = 25 | (25 << 16) | (1 << 23) | (0b0101 << 8) | (3 << 12);
        set_registers(&mut cpu, &[(10, TABLES[0]), (11, tcr), (12, 0xff)]);
        cpu.set_current_pc(entry).unwrap();
        run(&mut cpu, ENABLE_MMU.len() as u64);
        cpu
    });
    (cpus, memory)
}

/// Address of the level 3 descriptor of `page`.
pub(super) fn descriptor_address(page: u64) -> u64 {
    TABLES[2] + (page >> 12) * 8
}

/// Runs `cpu` until `stop` or a failed assertion of the other thread.
pub(super) fn run_until_stopped(mut cpu: Aarch64Vcpu, stop: &AtomicBool) -> Aarch64Vcpu {
    while !stop.load(Ordering::Relaxed) {
        run(&mut cpu, 20_000);
    }
    cpu
}

/// Sets a flag when it is dropped, also by a failed assertion.
pub(super) struct Stop<'a>(pub(super) &'a AtomicBool);

impl Drop for Stop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

#[track_caller]
pub(super) fn wait_until(context: &str, mut condition: impl FnMut() -> bool) {
    let start = Instant::now();
    while !condition() {
        assert!(start.elapsed() < LIMIT, "{context}: no progress");
        std::hint::spin_loop();
    }
}

#[test]
fn no_store_reaches_a_page_after_the_dsb_that_unmaps_it() {
    let remap = [
        0xf900_00a4, // str x4, [x5]
        DSB_ISH,
        TLBI_VMALLE1IS,
        DSB_ISH,
        ISB,
    ];
    let store = [
        0xf900_0020, // str x0, [x1]
        0x9100_0400, // add x0, x0, #1
        0x17ff_fffe, // b .-8
    ];
    let ([mut own, mut other], memory) = machines([&remap, &store]);
    set_registers(&mut other, &[(0, 1), (1, WINDOW)]);
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let _stop = Stop(&stop);
        let runner = scope.spawn(|| run_until_stopped(other, &stop));
        for round in 0..500 {
            let [old, new] = [round % 2, 1 - round % 2].map(|index| FRAMES[index]);
            let before = read(&memory, old);
            wait_until("stores before", || read(&memory, old) != before);
            set_registers(
                &mut own,
                &[(4, new | PAGE), (5, descriptor_address(WINDOW))],
            );
            own.set_current_pc(CODE[0] + 32).unwrap();
            run(&mut own, remap.len() as u64);
            let last = read(&memory, old);
            for _ in 0..500 {
                assert_eq!(read(&memory, old), last, "round {round}: late store");
                std::hint::spin_loop();
            }
        }
        drop(_stop);
        let other = runner.join().unwrap();
        assert!(other.cpu.bounded_native_runs() > 0, "native stores");
    });
}

#[test]
fn no_old_instruction_runs_after_the_dsb_that_removes_it() {
    let patch = [
        0xb900_00a4, // str w4, [x5]
        0xd50b_7b25, // dc cvau, x5
        DSB_ISH,
        0xd50b_7525, // ic ivau, x5
        DSB_ISH,
        ISB,
    ];
    // The patch replaces the store itself. A CPU may still store a register
    // that an old instruction wrote before the DSB.
    let store = [
        0xf900_002a, // str x10, [x1]
        0x17ff_ffff, // b .-4
    ];
    let ([mut own, mut other], memory) = machines([&patch, &store]);
    let values: [_; 8] = std::array::from_fn(|index| (10 + index, 10 + index as u64));
    set_registers(&mut other, &values);
    set_registers(&mut other, &[(1, SHARED)]);
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let _stop = Stop(&stop);
        let runner = scope.spawn(|| run_until_stopped(other, &stop));
        for round in 1..300 {
            let (register, value) = values[round % values.len()];
            let instruction = 0xf900_0020 | register as u64; // str x<register>, [x1]
            set_registers(&mut own, &[(4, instruction), (5, CODE[1] + 32)]);
            own.set_current_pc(CODE[0] + 32).unwrap();
            run(&mut own, patch.len() as u64);
            memory
                .store(u64::MAX, GuestAddress(SHARED), Ordering::Release)
                .unwrap();
            let mut stored = u64::MAX;
            wait_until("new instruction", || {
                stored = read(&memory, SHARED);
                stored != u64::MAX
            });
            for _ in 0..500 {
                assert_eq!(stored, value, "round {round}: an old instruction");
                std::hint::spin_loop();
                stored = read(&memory, SHARED);
            }
        }
        drop(_stop);
        let other = runner.join().unwrap();
        assert!(other.cpu.bounded_native_runs() > 0, "native stores");
    });
}

#[test]
fn a_store_exclusive_never_overwrites_a_store_of_another_cpu() {
    const INCREMENTS: u64 = 40_000;
    // Increments the upper half of a doubleword X0 times.
    let increment = [
        0xc85f_7c22, // ldxr x2, [x1]
        0x8b03_0042, // add x2, x2, x3
        0xc804_7c22, // stxr w4, x2, [x1]
        0x35ff_ffa4, // cbnz w4, .-12
        0xd100_0400, // sub x0, x0, #1
        0xb5ff_ff60, // cbnz x0, .-20
        0x1400_0000, // b .
    ];
    // Stores to the lower half and stops when one of its stores is lost.
    let store = [
        0xb900_002a, // str w10, [x1]
        0xb940_002b, // ldr w11, [x1]
        0x6b0a_017f, // cmp w11, w10
        0x5400_0061, // b.ne .+12
        0x1100_054a, // add w10, w10, #1
        0x17ff_fffb, // b .-20
        0x1400_0000, // b .
    ];
    let ([mut own, mut other], memory) = machines([&increment, &store]);
    set_registers(&mut own, &[(0, INCREMENTS), (1, SHARED), (3, 1 << 32)]);
    set_registers(&mut other, &[(1, SHARED), (10, 1)]);
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let _stop = Stop(&stop);
        let runner = scope.spawn(|| run_until_stopped(other, &stop));
        // The other CPU caches the page before it is observed.
        wait_until("stores", || read(&memory, SHARED) as u32 > 100_000);
        let start = Instant::now();
        while own.current_pc() != CODE[0] + 32 + 24 {
            assert!(start.elapsed() < LIMIT, "no end of the increments");
            run(&mut own, 10_000);
        }
        drop(_stop);
        let other = runner.join().unwrap();
        assert_ne!(other.current_pc(), CODE[1] + 32 + 24, "a store was lost");
        assert!(other.cpu.bounded_native_runs() > 0, "native stores");
    });
    assert_eq!(read(&memory, SHARED) >> 32, INCREMENTS, "increments");
}

#[test]
fn a_store_exclusive_fails_after_another_cpu_stored_an_equal_value() {
    const ROUNDS: u64 = 5_000;
    /// Counts the stores of the other CPU.
    const COUNTER: u64 = SHARED + 0x1000;
    // Loads, waits for a store that began after the load, and stops if the
    // store-exclusive succeeds.
    let own_program = [
        0xc85f_fc22, // ldaxr x2, [x1]
        0xc8df_fca6, // ldar x6, [x5]
        0xc8df_fca7, // ldar x7, [x5]
        0xcb06_00e7, // sub x7, x7, x6
        0xf100_08ff, // cmp x7, #2
        0x54ff_ffa3, // b.lo .-12
        0xc804_7c22, // stxr w4, x2, [x1]
        0x3400_0064, // cbz w4, .+12
        0xd100_0400, // sub x0, x0, #1
        0xb5ff_fee0, // cbnz x0, .-36
        0x1400_0000, // b .
    ];
    // Stores another value and the old one again.
    let other_program = [
        0xf900_002b, // str x11, [x1]
        0xf900_002a, // str x10, [x1]
        0x9100_058c, // add x12, x12, #1
        0xc89f_fcac, // stlr x12, [x5]
        0x17ff_fffc, // b .-16
    ];
    let ([mut own, mut other], memory) = machines([&own_program, &other_program]);
    set_registers(&mut own, &[(0, ROUNDS), (1, SHARED), (5, COUNTER)]);
    set_registers(&mut other, &[(1, SHARED), (5, COUNTER), (11, 1)]);
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let _stop = Stop(&stop);
        let runner = scope.spawn(|| run_until_stopped(other, &stop));
        wait_until("stores", || read(&memory, COUNTER) > 10_000);
        let start = Instant::now();
        while own.current_pc() != CODE[0] + 32 + 40 {
            assert!(start.elapsed() < LIMIT, "no end of the rounds");
            run(&mut own, 10_000);
        }
        drop(_stop);
        assert_eq!(own.cpu.get_x(0), 0, "a store-exclusive succeeded");
        assert!(own.cpu.bounded_native_runs() > 0, "native exclusives");
        let other = runner.join().unwrap();
        assert!(other.cpu.bounded_native_runs() > 0, "native stores");
    });
}

/// Two CPUs take elements from a list and put them back. Each exclusive pair has another
/// access in between, so a monitor that only compares values would not notice that the
/// other CPU has taken the first element and put it back in front of another one. Both
/// CPUs would then own the same element.
#[test]
fn an_element_of_a_list_has_one_owner() {
    const ROUNDS: u64 = 40_000;
    const ELEMENTS: u64 = 4;
    const END: u64 = 4 * 18;
    let program = [
        0xc85f_fc22, // take: ldaxr x2, [x1]
        0xb4ff_ffe2, // cbz x2, take
        0xf940_0043, // ldr x3, [x2]
        0xc804_7c23, // stxr w4, x3, [x1]
        0x35ff_ff84, // cbnz w4, take
        0xf940_0446, // ldr x6, [x2, #8]
        0xb500_01a6, // cbnz x6, shared
        0xf900_0447, // str x7, [x2, #8]
        0xf940_0446, // ldr x6, [x2, #8]
        0xeb07_00df, // cmp x6, x7
        0x5400_0121, // b.ne shared
        0xf900_045f, // str xzr, [x2, #8]
        0xc85f_7c23, // put: ldxr x3, [x1]
        0xf900_0043, // str x3, [x2]
        0xc804_fc22, // stlxr w4, x2, [x1]
        0x35ff_ffa4, // cbnz w4, put
        0xd100_0400, // sub x0, x0, #1
        0xb5ff_fde0, // cbnz x0, take
        0x1400_0000, // b .
        0x1400_0000, // shared: b .
    ];
    for (name, elements) in [
        ("other pages", SHARED + 0x1000),
        ("the same page", SHARED + 0x100),
    ] {
        let (cpus, memory) = machines([&program, &program]);
        for index in 0..ELEMENTS {
            let element = elements + 64 * index;
            let next = if index == 0 { 0 } else { element - 64 };
            memory.write_obj([next, 0], GuestAddress(element)).unwrap();
        }
        let first = elements + 64 * (ELEMENTS - 1);
        memory.write_obj(first, GuestAddress(SHARED)).unwrap();
        std::thread::scope(|scope| {
            for (id, mut cpu) in cpus.into_iter().enumerate() {
                let registers = [(0, ROUNDS), (1, SHARED), (7, 1 + id as u64)];
                set_registers(&mut cpu, &registers);
                scope.spawn(move || {
                    let code = CODE[id] + 32;
                    let start = Instant::now();
                    while cpu.current_pc() < code + END {
                        assert!(start.elapsed() < LIMIT, "{name}, CPU {id}: no end");
                        run(&mut cpu, 10_000);
                    }
                    let pc = cpu.current_pc() - code;
                    assert_eq!(
                        pc,
                        END,
                        "{name}, CPU {id}: two owners of {:#x}",
                        cpu.cpu.get_x(2)
                    );
                    assert!(
                        cpu.cpu.bounded_native_runs() > 0,
                        "{name}, CPU {id}: native"
                    );
                });
            }
        });
        let mut element = read(&memory, SHARED);
        for _ in 0..ELEMENTS {
            assert_ne!(element, 0, "{name}: an element is lost");
            element = read(&memory, element);
        }
        assert_eq!(element, 0, "{name}: end of the list");
    }
}

#[test]
fn atomic_additions_of_two_cpus_are_all_counted() {
    const ADDITIONS: u64 = 40_000;
    // Both CPUs add with LDADD and with an exclusive pair to the same page.
    let program = [
        0xf823_003f, // stadd x3, [x1]
        0x9100_2026, // add x6, x1, #8
        0xc85f_7cc2, // ldxr x2, [x6]
        0x8b03_0042, // add x2, x2, x3
        0xc804_7cc2, // stxr w4, x2, [x6]
        0x35ff_ffa4, // cbnz w4, .-12
        0xd100_0400, // sub x0, x0, #1
        0xb5ff_ff20, // cbnz x0, .-28
        0x1400_0000, // b .
    ];
    let (cpus, memory) = machines([&program, &program]);
    std::thread::scope(|scope| {
        for (id, mut cpu) in cpus.into_iter().enumerate() {
            set_registers(&mut cpu, &[(0, ADDITIONS), (1, SHARED), (3, 1)]);
            scope.spawn(move || {
                let start = Instant::now();
                while cpu.current_pc() != CODE[id] + 32 + 32 {
                    assert!(start.elapsed() < LIMIT, "CPU {id}: no end");
                    run(&mut cpu, 10_000);
                }
                assert!(cpu.cpu.bounded_native_runs() > 0, "CPU {id}: native");
            });
        }
    });
    assert_eq!(read(&memory, SHARED), 2 * ADDITIONS, "LDADD");
    assert_eq!(read(&memory, SHARED + 8), 2 * ADDITIONS, "exclusive pair");
}

/// Both halves of a pair change in one access. A CPU that replaces only one of
/// them, or that reads them at different times, loses an addition of the other
/// CPU.
#[test]
fn atomic_additions_of_two_cpus_to_pairs_are_all_counted() {
    const ADDITIONS: u64 = 40_000;
    let program = [
        0x887f_0c22, // ldxp w2, w3, [x1]
        0x1100_0442, // add w2, w2, #1
        0x1100_0463, // add w3, w3, #1
        0x8824_0c22, // stxp w4, w2, w3, [x1]
        0x35ff_ff84, // cbnz w4, .-16
        0x2940_2d2a, // ldp w10, w11, [x9]
        0x1100_054c, // add w12, w10, #1
        0x1100_056d, // add w13, w11, #1
        0x2a0a_03ee, // mov w14, w10
        0x2a0b_03ef, // mov w15, w11
        0x086a_fd2c, // caspal w10, w11, w12, w13, [x9]
        0xeb0e_015f, // cmp x10, x14
        0xfa4f_0160, // ccmp x11, x15, #0, eq
        0x54ff_ff21, // b.ne .-28
        0xc87f_8e02, // ldaxp x2, x3, [x16]
        0x9100_0442, // add x2, x2, #1
        0x9100_0463, // add x3, x3, #1
        0xc824_8e02, // stlxp w4, x2, x3, [x16]
        0x35ff_ff84, // cbnz w4, .-16
        0xa940_2e2a, // ldp x10, x11, [x17]
        0x9100_054c, // add x12, x10, #1
        0x9100_056d, // add x13, x11, #1
        0xaa0a_03ee, // mov x14, x10
        0xaa0b_03ef, // mov x15, x11
        0x482a_7e2c, // casp x10, x11, x12, x13, [x17]
        0xeb0e_015f, // cmp x10, x14
        0xfa4f_0160, // ccmp x11, x15, #0, eq
        0x54ff_ff21, // b.ne .-28
        0xf100_0400, // subs x0, x0, #1
        0x54ff_fc61, // b.ne .-116
        0x1400_0000, // b .
    ];
    let end = 4 * (program.len() as u64 - 1);
    let (cpus, memory) = machines([&program, &program]);
    std::thread::scope(|scope| {
        for (id, mut cpu) in cpus.into_iter().enumerate() {
            let addresses = [(1, 0), (9, 8), (16, 16), (17, 32)];
            let addresses = addresses.map(|(register, offset)| (register, SHARED + offset));
            set_registers(&mut cpu, &[(0, ADDITIONS)]);
            set_registers(&mut cpu, &addresses);
            scope.spawn(move || {
                let start = Instant::now();
                while cpu.current_pc() != CODE[id] + 32 + end {
                    assert!(start.elapsed() < LIMIT, "CPU {id}: no end");
                    run(&mut cpu, 10_000);
                }
                assert!(cpu.cpu.bounded_native_runs() > 0, "CPU {id}: native");
            });
        }
    });
    let words = 2 * ADDITIONS << 32 | 2 * ADDITIONS;
    assert_eq!(read(&memory, SHARED), words, "exclusive pair of words");
    assert_eq!(read(&memory, SHARED + 8), words, "CASP of words");
    for (offset, name) in [(16, "exclusive pair of doublewords"), (32, "CASP")] {
        for half in [0, 8] {
            let sum = read(&memory, SHARED + offset + half);
            assert_eq!(sum, 2 * ADDITIONS, "{name}, byte {half}");
        }
    }
}

#[test]
fn cpus_that_wait_for_each_other_all_continue() {
    const ROUNDS: u64 = 10_000;
    let program = [
        0xf900_0020, // str x0, [x1]
        TLBI_VMALLE1IS,
        DSB_ISH,
        0xf940_0022, // ldr x2, [x1]
        0xd100_0400, // sub x0, x0, #1
        0xb5ff_ff60, // cbnz x0, .-20
        0x1400_0000, // b .
    ];
    let (cpus, _) = machines([&program, &program]);
    std::thread::scope(|scope| {
        for (id, mut cpu) in cpus.into_iter().enumerate() {
            set_registers(&mut cpu, &[(0, ROUNDS), (1, SHARED + 64 * id as u64)]);
            scope.spawn(move || {
                let start = Instant::now();
                while cpu.current_pc() != CODE[id] + 32 + 24 {
                    assert!(start.elapsed() < LIMIT, "CPU {id}: no end");
                    run(&mut cpu, 1000);
                }
                assert!(cpu.cpu.bounded_native_runs() > 0, "CPU {id}: native");
            });
        }
    });
}
