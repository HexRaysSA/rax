//! Accesses of controllers and of the UART in native code.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use rax_contracts::{RetirementStop, VCpu, VcpuExit};
use rax_core::timing::{ClockMode, TimingContext, record_retirement};
use rax_devices::interrupt::plic::UART_SOURCE;
use rax_devices::serial::uart16550::Serial16550;

use super::RiscVVcpu;
use super::native_machine_tests::{HANDLER, MTVEC, PROGRAM, hart, machine};
use crate::riscv::platform::{BASE as CLINT, FINISHER_BASE, PLIC_BASE, Platform, UART_BASE};
use crate::riscv::test_asm::{
    MRET, add, addi, andi, blt, bne, csrr, csrw, jump, lbu, ld, lw, sb, sd, sw, write_words,
};

const MTIMECMP: u64 = CLINT + 0x4000;
const MTIME: u64 = CLINT + 0xbff8;
/// The pending bits of the PLIC.
const PENDING: u64 = PLIC_BASE + 0x1000;
/// Interrupts of the PLIC that reach machine mode of hart 0.
const ENABLED: u64 = PLIC_BASE + 0x2000;
const CLAIM: u64 = PLIC_BASE + 0x20_0004;

const MSTATUS: u16 = 0x300;
const MIE: u16 = 0x304;
const MEPC: u32 = 0x341;
const MCAUSE: u32 = 0x342;
const MIP: u32 = 0x344;
const MSTATUS_MIE: u64 = 1 << 3;
/// Machine software, timer and external interrupts.
const ALL_INTERRUPTS: u64 = 1 << 3 | 1 << 7 | 1 << 11;

/// A loop that polls one register, whose address is in X14.
struct Driver {
    name: &'static str,
    register: u64,
    code: [u32; 5],
}

const fn polling(name: &'static str, register: u64, load: u32) -> Driver {
    Driver {
        name,
        register,
        code: [
            load,
            andi(8, 7, 0x60),
            add(10, 10, 7),
            bne(8, 0, -12),
            jump(-16),
        ],
    }
}

/// Reads two registers of 32 bits with one instruction.
const fn vector(name: &'static str, register: u64) -> Driver {
    Driver {
        name,
        register,
        code: [
            0xc101_7057, // vsetivli x0, 2, e32, m1, ta, ma
            0x0207_6407, // vle32.v v8, (x14)
            0x4280_23d7, // vmv.x.s x7, v8
            add(10, 10, 7),
            jump(-16),
        ],
    }
}

static DRIVERS: [Driver; 5] = [
    polling("clock", MTIME, ld(7, 14, 0)),
    polling("uart", UART_BASE, lbu(7, 14, 5)),
    polling("plic", PENDING, lw(7, 14, 0)),
    vector("clock words", MTIME),
    vector("plic words", PENDING),
];

/// How a test runs a hart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Call {
    /// The clock advances with every instruction.
    Budget,
    /// The clock stands still, and the caller publishes the retirement.
    Steps,
}

impl Call {
    fn run(self, hart: &mut RiscVVcpu, budget: u64) {
        match self {
            Self::Budget => {
                let run = hart.run_retirement_budget(budget).unwrap();
                assert_eq!(run.retired, budget);
            }
            Self::Steps => {
                let mut attempted = 0;
                let exit = hart.continue_insns(budget, None, &mut attempted);
                assert!(exit.unwrap().is_none());
                record_retirement(budget);
            }
        }
    }
}

/// Instructions that the hart has fetched and decoded for the interpreter.
fn interpreted(hart: &RiscVVcpu) -> u64 {
    let stats = hart.jit_stats();
    stats.interpreter_fallbacks - stats.runtime_instructions
}

/// A machine with a UART whose hart starts at [`PROGRAM`].
fn new_hart(
    timing: &Arc<TimingContext>,
    program: &[u32],
    native: bool,
) -> (RiscVVcpu, Arc<Platform>) {
    let (memory, platform) = machine(1, Arc::clone(timing));
    let serial = Arc::new(Mutex::new(Serial16550::new_mmio(UART_BASE)));
    platform.bind_serial(serial).unwrap();
    write_words(&memory, PROGRAM, program);
    let mut hart = hart(0, &memory, &platform);
    hart.cpu.set_pc(PROGRAM);
    hart.set_jit_enabled(native);
    (hart, platform)
}

fn polling_hart(timing: &Arc<TimingContext>, driver: &Driver, native: bool) -> RiscVVcpu {
    let (mut hart, _) = new_hart(timing, &driver.code, native);
    hart.cpu.set_x(14, driver.register);
    hart
}

fn drivers_and_calls() -> impl Iterator<Item = (&'static Driver, Call)> {
    let calls = [Call::Budget, Call::Steps];
    DRIVERS
        .iter()
        .flat_map(move |driver| calls.map(|call| (driver, call)))
}

/// The interpreter does not execute an instruction of a driver after the code is
/// compiled, and the clock has the value of each instruction.
#[test]
fn drivers_run_without_the_interpreter() {
    const RUNS: u64 = 40;
    for (driver, call) in drivers_and_calls() {
        let what = format!("{}, {call:?}", driver.name);
        let [native, direct] = [true, false].map(|native| {
            let timing = Arc::new(TimingContext::with_mode(ClockMode::Retired));
            let mut hart = polling_hart(&timing, driver, native);
            let _guard = timing.enter();
            call.run(&mut hart, 5000);
            let mut most = 0;
            let results: Vec<_> = (0..RUNS)
                .map(|index| {
                    let budget = 20 + index * index * 37 % 2500;
                    let before = interpreted(&hart);
                    call.run(&mut hart, budget);
                    most = most.max(interpreted(&hart) - before);
                    (hart.cpu.pc(), hart.cpu.x(7), hart.cpu.x(10))
                })
                .collect();
            (results, most)
        });
        assert_eq!(native.0, direct.0, "{what}");
        if std::env::var_os("RAX_JIT_VERIFY").is_none() {
            // A budget can start in the middle of a block and end before the
            // end of one.
            assert!(native.1 <= 10, "{what}: {} of a budget", native.1);
        }
    }
}

/// Polls the clock, the UART and the pending interrupts, prints, and raises a
/// software interrupt.
const CONSOLE: [u32; 13] = [
    lbu(7, 14, 5),
    add(10, 10, 7),
    ld(9, 16, 0),
    add(11, 11, 9),
    csrr(6, MIP),
    add(12, 12, 6),
    addi(5, 5, 1),
    andi(8, 5, 15),
    bne(8, 0, -32),
    sw(21, 17),
    add(20, 20, 27),
    sb(5, 14),
    jump(-48),
];

/// Counts the interrupts and what the devices say about them.
const CONSOLE_HANDLER: [u32; 26] = [
    csrr(31, MCAUSE),
    andi(30, 31, 15),
    addi(29, 30, -3),
    bne(29, 0, 16),
    // The software interrupt.
    sw(0, 17),
    addi(27, 27, 1),
    MRET,
    // The timer.
    addi(29, 30, -7),
    bne(29, 0, 28),
    ld(29, 18, 0),
    add(29, 29, 19),
    sd(29, 18),
    addi(26, 26, 1),
    MRET,
    0,
    // The UART: claim, read, complete.
    addi(29, 30, -11),
    bne(29, 0, 36),
    lw(29, 15, 0),
    lbu(28, 14, 0),
    add(25, 25, 28),
    csrr(6, MIP),
    add(24, 24, 6),
    add(23, 23, 29),
    sw(29, 15),
    MRET,
    0,
];

/// What the host sees of one step, and the state of the hart behind it.
type Observation = (String, Vec<u8>);

/// Run [`CONSOLE`] for many budgets, with input from the host between them.
fn run_console(native: bool, period: u64) -> (Vec<Observation>, RiscVVcpu) {
    const RUNS: u64 = 300;
    let timing = Arc::new(TimingContext::with_mode(ClockMode::Retired));
    let (mut hart, platform) = new_hart(&timing, &CONSOLE, native);
    write_words(&hart.physical_memory, HANDLER, &CONSOLE_HANDLER);
    let priority = PLIC_BASE + 4 * u64::from(UART_SOURCE);
    platform.write(priority, &1u32.to_le_bytes()).unwrap();
    let enabled = 1u32 << UART_SOURCE;
    platform.write(ENABLED, &enabled.to_le_bytes()).unwrap();
    platform.write_uart(UART_BASE + 1, &[1]).unwrap();
    platform.write(MTIMECMP, &period.to_le_bytes()).unwrap();
    for (register, value) in [
        (14, UART_BASE),
        (15, CLAIM),
        (16, MTIME),
        (17, CLINT),
        (18, MTIMECMP),
        (19, period),
        (21, 1),
    ] {
        hart.cpu.set_x(register, value);
    }
    hart.cpu.csr_write(MTVEC, HANDLER).unwrap();
    hart.cpu.csr_write(MIE, ALL_INTERRUPTS).unwrap();
    hart.cpu.csr_write(MSTATUS, MSTATUS_MIE).unwrap();

    let _guard = timing.enter();
    let mut observations = Vec::new();
    for index in 0..RUNS {
        if index % 3 == 0 {
            let input = [index as u8, 0x55];
            let length = 1 + index as usize / 3 % 2;
            platform.queue_uart_input(&input[..length]).unwrap();
        }
        let mut rest = 1 + index * index * 37 % 700;
        while rest != 0 {
            let run = hart.run_retirement_budget(rest).unwrap();
            rest -= run.retired;
            if matches!(run.stop, RetirementStop::Exit(VcpuExit::MmioWrite { .. })) {
                hart.complete_io_out().unwrap();
            }
            let step = format!("run {index}: {} instructions, {:?}", run.retired, run.stop);
            observations.push((step, hart.save_context().unwrap()));
        }
    }
    (observations, hart)
}

/// Every interrupt is taken, and every event reported, at the instruction where
/// direct execution does it. The timer is programmed often and rarely.
#[test]
fn interrupts_and_events_of_devices_come_at_the_same_instruction() {
    for period in [1, 5] {
        let (native, native_hart) = run_console(true, period);
        let (direct, _) = run_console(false, period);
        for (native, direct) in native.iter().zip(&direct) {
            assert_eq!(native.0, direct.0, "period {period}");
            assert!(native.1 == direct.1, "period {period}: {}", native.0);
        }
        assert_eq!(native.len(), direct.len());
        let cpu = &native_hart.cpu;
        for (register, what) in [(25, "input"), (26, "timer"), (27, "software")] {
            assert!(cpu.x(register) > 50, "{what}, period {period}");
        }
    }
}

/// The caller learns which instruction produced an event of a device.
#[test]
fn an_event_names_the_store_in_native_code() {
    let program = [
        addi(5, 5, 1),
        andi(8, 5, 127),
        bne(8, 0, -8),
        sb(5, 14),
        jump(-16),
    ];
    for native in [true, false] {
        let timing = Arc::new(TimingContext::with_mode(ClockMode::Wall));
        let (mut hart, _) = new_hart(&timing, &program, native);
        hart.cpu.set_x(14, UART_BASE);
        for count in 1..50u64 {
            let mut attempted = 0;
            let exit = hart.step_insns(100_000, None, &mut attempted).unwrap();
            let expected = VcpuExit::MmioWrite {
                addr: UART_BASE,
                data: vec![(count * 128) as u8],
            };
            assert_eq!(format!("{exit:?}"), format!("{:?}", Some(expected)));
            assert_eq!(attempted, PROGRAM + 12, "native {native}");
            assert_eq!(hart.cpu.pc(), PROGRAM + 16, "native {native}");
            assert_eq!(hart.cpu.x(5), count * 128, "native {native}");
            hart.complete_io_out().unwrap();
        }
    }
}

/// A vector store prints with its first elements and faults at the next one. The
/// caller learns of the output before the hart executes the handler.
#[test]
fn a_store_that_prints_and_faults_ends_in_front_of_the_handler() {
    const STORE: u64 = PROGRAM + 16;
    let program = [
        addi(5, 5, 1),
        andi(8, 5, 63),
        bne(8, 0, -8),
        0xc101_f057, // vsetivli x0, 3, e32, m1, ta, ma
        0x0207_6427, // vse32.v v8, (x14)
        jump(-20),
    ];
    let handler = [
        csrr(31, MEPC),
        addi(31, 31, 4),
        csrw(MEPC, 31),
        addi(6, 6, 1),
        MRET,
    ];
    let [native, direct] = [true, false].map(|native| {
        let timing = Arc::new(TimingContext::with_mode(ClockMode::Wall));
        let (mut hart, _) = new_hart(&timing, &program, native);
        write_words(&hart.physical_memory, HANDLER, &handler);
        hart.cpu.csr_write(MTVEC, HANDLER).unwrap();
        hart.cpu.set_x(14, UART_BASE);
        let mut observations = Vec::new();
        for _ in 0..100 {
            let mut attempted = 0;
            let exit = hart.step_insns(100_000, None, &mut attempted).unwrap();
            hart.complete_io_out().unwrap();
            let registers = [hart.cpu.pc(), hart.cpu.x(5), hart.cpu.x(6)];
            observations.push((format!("{exit:?}"), attempted, registers));
        }
        observations
    });
    assert_eq!(native, direct);
    for (index, (_, attempted, [pc, loops, faults])) in (0..).zip(direct.iter().step_by(2)) {
        assert_eq!((*attempted, *pc), (STORE, HANDLER));
        assert_eq!((*loops, *faults), (64 * (index + 1), index));
    }
}

/// The finisher ends the machine, and an access with a width that the PLIC does
/// not have is a fault with the exact PC and counters.
#[test]
fn a_device_ends_the_machine_or_refuses_an_access() {
    let program = [
        ld(9, 16, 0),
        addi(5, 5, 1),
        andi(8, 5, 63),
        bne(8, 0, -12),
        lbu(7, 21, 0),
        add(10, 10, 7),
        blt(5, 24, -24),
        sw(22, 20),
        addi(23, 23, 1),
        jump(0),
    ];
    let handler = [
        csrr(31, MEPC),
        addi(31, 31, 4),
        csrr(30, MCAUSE),
        add(28, 28, 30),
        csrw(MEPC, 31),
        MRET,
    ];
    let [native, direct] = [true, false].map(|native| {
        let timing = Arc::new(TimingContext::with_mode(ClockMode::Retired));
        let (mut hart, _) = new_hart(&timing, &program, native);
        write_words(&hart.physical_memory, HANDLER, &handler);
        for (register, value) in [
            (16, MTIME),
            (20, FINISHER_BASE),
            (21, PENDING),
            (22, 0x5555),
            (24, 2000),
        ] {
            hart.cpu.set_x(register, value);
        }
        hart.cpu.csr_write(MTVEC, HANDLER).unwrap();
        let _guard = timing.enter();
        let mut observations = Vec::new();
        for _ in 0..1000 {
            let run = hart.run_retirement_budget(999).unwrap();
            let context = hart.save_context().unwrap();
            observations.push((run.retired, format!("{:?}", run.stop), context));
            if matches!(run.stop, RetirementStop::Exit(_)) {
                break;
            }
        }
        assert_eq!(hart.cpu.x(23), 0, "native {native}");
        // Every one is a load access fault.
        assert_eq!(hart.cpu.x(28), 5 * (hart.cpu.x(5) / 64), "native {native}");
        observations
    });
    for (index, (native, direct)) in native.iter().zip(&direct).enumerate() {
        assert_eq!((native.0, &native.1), (direct.0, &direct.1), "run {index}");
        assert!(native.2 == direct.2, "run {index}");
    }
    assert_eq!(native.len(), direct.len());
    let shutdown = format!("{:?}", RetirementStop::Exit(VcpuExit::Shutdown));
    assert_eq!(native.last().unwrap().1, shutdown);
}

/// Prints the time of the instructions of drivers. Needs a build with
/// optimization.
#[test]
#[ignore = "measures speed"]
fn measure_driver_loops() {
    const INSTRUCTIONS: u64 = 1_000_000;
    for (driver, call) in drivers_and_calls() {
        let times = [true, false].map(|native| {
            let timing = Arc::new(TimingContext::with_mode(ClockMode::Retired));
            let mut hart = polling_hart(&timing, driver, native);
            let _guard = timing.enter();
            let mut times: Vec<f64> = (0..5)
                .map(|_| {
                    let started = Instant::now();
                    call.run(&mut hart, INSTRUCTIONS);
                    started.elapsed().as_secs_f64() * 1e9 / INSTRUCTIONS as f64
                })
                .collect();
            times.sort_by(f64::total_cmp);
            times[2]
        });
        println!(
            "[speed] guest=riscv64 host={} driver={}, {call:?}: native {:.1} ns, interpreted \
             {:.1} ns per instruction",
            std::env::consts::ARCH,
            driver.name,
            times[0],
            times[1],
        );
    }
}
