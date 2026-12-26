//! The same loop for the processors of every architecture, in engines and in
//! virtual machines, with all conditions that end a run.
use super::*;
use crate::hook::rax_hook_del;
use crate::run::{RAX_STOP_STOPPED, RAX_STOP_TIMEOUT, rax_emu_stop};
use crate::vm::rax_vm_stop;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Instructions of a round.
const LENGTH: u64 = 3;
/// More rounds than any run completes.
const ENDLESS: u64 = 0x7fff_ffff;

/// A loop that adds an immediate to a register in each round.
struct Loop {
    guests: &'static [Guest],
    /// The registers with the remaining rounds and with the sum.
    rounds: i32,
    sum: i32,
    /// The loop, which starts with the addition of 1. Each instruction begins
    /// a word.
    program: &'static [u32; LENGTH as usize],
    /// Instructions between the loop and the end of the program.
    padding: u64,
    /// The addition of 2.
    replacement: u32,
}

const LOOPS: &[Loop] = &[
    Loop {
        guests: x86::GUESTS,
        rounds: 0x0100,
        sum: 0x0102,
        // loop: add rdx, 1; sub rax, 1; jne loop; nop
        program: &[0x01c2_8348, 0x01e8_8348, 0x9066_f675],
        padding: 1,
        replacement: 0x02c2_8348,
    },
    Loop {
        guests: arm::GUESTS,
        rounds: 0x0100,
        sum: 0x0101,
        // loop: add r1, r1, #1; subs r0, r0, #1; bne loop
        program: &[0xe281_1001, 0xe250_0001, 0x1aff_fffc],
        padding: 0,
        replacement: 0xe281_1002,
    },
    Loop {
        guests: cortex_m::GUESTS,
        rounds: 0x0100,
        sum: 0x0101,
        // loop: add.w r1, r1, #1; subs.w r0, r0, #1; bne.w loop
        program: &[0x0101_f101, 0x0001_f1b0, 0xaffa_f47f],
        padding: 0,
        replacement: 0x0102_f101,
    },
    Loop {
        guests: arm64::GUESTS,
        rounds: 0x0100,
        sum: 0x0101,
        // loop: add x1, x1, #1; subs x0, x0, #1; b.ne loop
        program: &[0x9100_0421, 0xf100_0400, 0x54ff_ffc1],
        padding: 0,
        replacement: 0x9100_0821,
    },
    Loop {
        guests: riscv::GUESTS,
        rounds: 0x010a,
        sum: 0x010b,
        // loop: addi a1, a1, 1; addi a0, a0, -1; bnez a0, loop
        program: &[0x0015_8593, 0xfff5_0513, 0xfe05_1ce3],
        padding: 0,
        replacement: 0x0025_8593,
    },
    Loop {
        guests: hexagon::GUESTS,
        rounds: 0x0100,
        sum: 0x0101,
        // loop: { r1 = add(r1,#1) }; { r0 = add(r0,#-1) };
        // { p0 = cmp.eq(r0,#0); if (!p0.new) jump loop }
        program: &[0xb001_c021, 0xbfe0_ffe0, 0x1070_e0fc],
        padding: 0,
        replacement: 0xb001_c041,
    },
];

impl Loop {
    /// Check that a processor executed `count` instructions of the endless
    /// loop.
    fn check(&self, label: &str, count: u64, pc: u64, rounds: u64, sum: u64) {
        assert_eq!(pc, CODE + 4 * (count % LENGTH), "{label}");
        assert_eq!(sum, count.div_ceil(LENGTH), "{label}");
        let subtractions = (count + 1) / LENGTH;
        assert_eq!(rounds, ENDLESS - subtractions, "{label}");
    }
}

/// An engine with the loop.
struct Single {
    handle: *mut Engine,
    guest: &'static Guest,
    program: &'static Loop,
}

impl Drop for Single {
    fn drop(&mut self) {
        rax_engine_close(self.handle);
    }
}

impl Single {
    fn all() -> impl Iterator<Item = Self> {
        LOOPS.iter().flat_map(|program| {
            program.guests.iter().map(move |guest| {
                let mut handle = ptr::null_mut();
                let status = rax_engine_open(guest.arch as i32, guest.mode, &mut handle);
                assert_eq!(status, RaxStatus::Ok, "{guest:?}");
                let single = Self {
                    handle,
                    guest,
                    program,
                };
                let mut words = program.program.to_vec();
                words.push(guest.end);
                let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
                // SAFETY: the engine is open, and only this thread uses it.
                unsafe { write(handle, CODE, &bytes) };
                single
            })
        })
    }

    fn register(&self, register: i32) -> u64 {
        // SAFETY: the engine is open, and only this thread uses it.
        unsafe { rd_u64(self.handle, register) }
    }

    /// Run from the start of the loop with these many rounds.
    fn run(&self, rounds: u64, until: u64, timeout: u64, count: u64) -> ExitInfo {
        let registers = [(self.program.rounds, rounds), (self.program.sum, 0)];
        for (register, value) in registers {
            let status = rax_reg_write_u64(self.handle, register, value);
            assert_eq!(status, RaxStatus::Ok);
        }
        let status = rax_emu_start(self.handle, CODE, until, timeout, count);
        assert_eq!(status, RaxStatus::Ok, "{:?}", self.guest);
        let mut exit = ExitInfo::none();
        assert_eq!(rax_emu_last_exit(self.handle, &mut exit), RaxStatus::Ok);
        exit
    }

    fn check(&self, exit: &ExitInfo, reason: i32) {
        assert_eq!(exit.reason, reason, "{:?}", self.guest);
        self.program.check(
            &format!("{:?}", self.guest),
            exit.value,
            exit.address,
            self.register(self.program.rounds),
            self.register(self.program.sum),
        );
        assert_eq!(self.register(self.guest.pc()), exit.address);
    }
}

#[test]
fn every_engine_ends_after_an_exact_count_and_at_an_address() {
    const ROUNDS: u64 = 60_000;
    for engine in Single::all() {
        let Guest { end: _, reason, .. } = *engine.guest;
        for count in [1, 2, 63, 64, 65, 1000, 99_998, 99_999, 100_000] {
            let exit = engine.run(ENDLESS, RAX_NO_ADDR, 0, count);
            engine.check(&exit, RAX_STOP_COUNT);
            assert_eq!(exit.value, count);
        }
        // The address of the second instruction is reached at once, and the
        // one behind the loop after all rounds.
        let exit = engine.run(ENDLESS, CODE + 4, 0, 0);
        engine.check(&exit, RAX_STOP_UNTIL);
        assert_eq!(exit.value, 1);
        let end = CODE + 4 * LENGTH;
        let exit = engine.run(ROUNDS, end, 0, 0);
        let executed = LENGTH * ROUNDS + engine.program.padding;
        assert_eq!(
            (exit.reason, exit.address, exit.value),
            (RAX_STOP_UNTIL, end, executed),
            "{:?}",
            engine.guest
        );
        assert_eq!(engine.register(engine.program.sum), ROUNDS);
        // The instruction that ends the program.
        let exit = engine.run(ROUNDS, RAX_NO_ADDR, 0, 0);
        assert_eq!(exit.reason, reason, "{:?}", engine.guest);
        let ending = exit.value - executed;
        assert!(ending <= 1, "{:?}: {ending}", engine.guest);
        assert_eq!(engine.register(engine.program.sum), ROUNDS);
    }
}

/// What a code hook at the second instruction of a loop saw.
struct Watcher {
    sum: i32,
    arrivals: u64,
    /// The arrival at which the hook ends the run.
    last: u64,
}

extern "C" fn arrive(engine: *mut Engine, address: u64, _: u32, user: *mut c_void) {
    // SAFETY: the test passes a watcher that nothing else uses during the run.
    let watcher = unsafe { &mut *user.cast::<Watcher>() };
    watcher.arrivals += 1;
    assert_eq!(address, CODE + 4);
    // SAFETY: the engine is open, and only this thread uses it.
    let sum = unsafe { rd_u64(engine, watcher.sum) };
    // The addition of this round has executed. The hook reverts every other
    // one.
    assert_eq!(sum, watcher.arrivals / 2 + 1);
    if watcher.arrivals % 2 == 0 {
        let status = rax_reg_write_u64(engine, watcher.sum, sum - 1);
        assert_eq!(status, RaxStatus::Ok);
    }
    if watcher.arrivals == watcher.last {
        assert_eq!(rax_emu_stop(engine), RaxStatus::Ok);
    }
}

#[test]
fn a_code_hook_sees_every_arrival_at_its_address() {
    const ROUNDS: u64 = 1000;
    const HOOKED: u64 = CODE + 4;
    const END: u64 = CODE + 4 * LENGTH;
    for engine in Single::all() {
        let label = format!("{:?}", engine.guest);
        let mut watcher = Watcher {
            sum: engine.program.sum,
            arrivals: 0,
            last: u64::MAX,
        };
        let watcher: *mut Watcher = &mut watcher;
        let run = |until, count, last| {
            // SAFETY: only this thread uses the watcher, and no run is active.
            unsafe {
                (*watcher).arrivals = 0;
                (*watcher).last = last;
            }
            let exit = engine.run(ROUNDS, until, 0, count);
            // SAFETY: as above.
            (exit, unsafe { (*watcher).arrivals })
        };
        let hook = |address| {
            let (user, mut id) = (watcher.cast(), 0);
            let callback = Some(arrive as _);
            let status =
                rax_hook_add_code(engine.handle, address, address, callback, user, &mut id);
            assert_eq!(status, RaxStatus::Ok);
            id
        };
        let id = hook(HOOKED);

        for (count, arrivals) in [(1, 0), (2, 1), (1000, 333), (1001, 334)] {
            let (exit, seen) = run(RAX_NO_ADDR, count, u64::MAX);
            assert_eq!(
                (exit.reason, exit.value),
                (RAX_STOP_COUNT, count),
                "{label}"
            );
            assert_eq!(seen, arrivals, "{label} {count}");
        }
        // The run ends in front of the hook, in front of another address and
        // from the hook.
        let (exit, seen) = run(HOOKED, 0, u64::MAX);
        assert_eq!((exit.reason, seen), (RAX_STOP_UNTIL, 0), "{label}");
        let (exit, seen) = run(END, 0, u64::MAX);
        assert_eq!((exit.reason, seen), (RAX_STOP_UNTIL, ROUNDS), "{label}");
        assert_eq!(engine.register(engine.program.sum), ROUNDS / 2, "{label}");
        let (exit, seen) = run(RAX_NO_ADDR, 0, 700);
        assert_eq!((exit.reason, seen), (RAX_STOP_STOPPED, 700), "{label}");
        assert_eq!(exit.address, HOOKED, "{label}");
        let (exit, seen) = run(RAX_NO_ADDR, 0, u64::MAX);
        assert_eq!(
            (exit.reason, seen),
            (engine.guest.reason, ROUNDS),
            "{label}"
        );

        // Addresses beyond 32 bits are other addresses.
        let status = rax_hook_del(engine.handle, id);
        assert_eq!(status, RaxStatus::Ok);
        hook(HOOKED | 1 << 32);
        let (exit, seen) = run(RAX_NO_ADDR, 1000, u64::MAX);
        assert_eq!((exit.reason, seen), (RAX_STOP_COUNT, 0), "{label}");
    }
}

/// The additions of a loop, whose hook writes the other one at each arrival.
struct Patcher {
    additions: [u32; 2],
    arrivals: usize,
}

extern "C" fn patch(engine: *mut Engine, _: u64, _: u32, user: *mut c_void) {
    // SAFETY: the test passes a patcher that nothing else uses during the run.
    let patcher = unsafe { &mut *user.cast::<Patcher>() };
    patcher.arrivals += 1;
    let addition = patcher.additions[patcher.arrivals % 2];
    // SAFETY: the engine is open, and only this thread uses it.
    unsafe { write(engine, CODE, &addition.to_le_bytes()) };
}

/// The host replaces an instruction during a run, from a hook, and between
/// runs. The next round executes the new one without a barrier.
#[test]
fn every_engine_executes_code_that_its_host_replaced() {
    const ROUNDS: u64 = 5_000;
    for engine in Single::all() {
        let label = format!("{:?}", engine.guest);
        let additions = [engine.program.program[0], engine.program.replacement];
        let mut patcher = Patcher {
            additions,
            arrivals: 0,
        };
        let (user, mut id) = ((&raw mut patcher).cast(), 0);
        let status = rax_hook_add_code(
            engine.handle,
            CODE + 4,
            CODE + 4,
            Some(patch as _),
            user,
            &mut id,
        );
        assert_eq!(status, RaxStatus::Ok);
        let exit = engine.run(ROUNDS, RAX_NO_ADDR, 0, 0);
        assert_eq!(exit.reason, engine.guest.reason, "{label}");
        // Rounds with the two additions take turns.
        let sum = engine.register(engine.program.sum);
        assert_eq!(sum, ROUNDS + ROUNDS / 2, "{label}");
        assert_eq!(rax_hook_del(engine.handle, id), RaxStatus::Ok);

        for (addition, count) in additions.into_iter().zip(1..).cycle().take(6) {
            // SAFETY: the engine is open, and only this thread uses it.
            unsafe { write(engine.handle, CODE, &addition.to_le_bytes()) };
            let exit = engine.run(ROUNDS, RAX_NO_ADDR, 0, 0);
            assert_eq!(exit.reason, engine.guest.reason, "{label}");
            let sum = engine.register(engine.program.sum);
            assert_eq!(sum, count * ROUNDS, "{label}");
        }
    }
}

/// Has another thread call `stop` until `run` returns. A single call is not
/// enough on a busy host, because a run ignores requests from before its start.
fn run_until_stopped<T>(
    delay: Duration,
    stop: impl Fn() -> RaxStatus + Send,
    run: impl FnOnce() -> T,
) -> T {
    struct End<'a>(&'a AtomicBool);
    impl Drop for End<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let has_ended = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let has_ended = &has_ended;
        scope.spawn(move || {
            while !has_ended.load(Ordering::Acquire) {
                std::thread::sleep(delay);
                assert_eq!(stop(), RaxStatus::Ok);
            }
        });
        let _end = End(has_ended);
        run()
    })
}

#[test]
fn every_engine_ends_at_a_timeout_and_a_stop_request() {
    const DELAY: Duration = Duration::from_millis(20);
    for engine in Single::all() {
        let exit = engine.run(ENDLESS, RAX_NO_ADDR, DELAY.as_micros() as u64, 0);
        engine.check(&exit, RAX_STOP_TIMEOUT);
        assert_ne!(exit.value, 0);
        let address = engine.handle as usize;
        let exit = run_until_stopped(
            DELAY,
            move || rax_emu_stop(address as *mut Engine),
            || engine.run(ENDLESS, RAX_NO_ADDR, TIMEOUT, 0),
        );
        engine.check(&exit, RAX_STOP_STOPPED);
        assert_ne!(exit.value, 0);
    }
}

fn machines() -> impl Iterator<Item = (Vm, &'static Loop)> {
    LOOPS.iter().flat_map(|program| {
        Setup::all(program.guests).map(move |setup| {
            let vm = Vm::open(setup);
            vm.load(CODE, program.program);
            (vm, program)
        })
    })
}

/// Checks the states of all vCPUs in the endless loop. Returns whether one of
/// them executed an instruction. A busy host may give no time to their threads
/// before a timeout or a stop request.
fn check(vm: &Vm, program: &Loop, reason: i32) -> bool {
    for id in 0..VCPUS {
        let label = format!("{:?} vCPU {id}", vm.setup);
        let exit = vm.exit(id);
        assert_eq!(exit.reason, reason, "{label}");
        let [rounds, sum] = [program.rounds, program.sum].map(|register| vm.register(id, register));
        program.check(&label, exit.value, exit.address, rounds, sum);
        assert_eq!(vm.register(id, vm.setup.guest.pc()), exit.address);
    }
    (0..VCPUS).any(|id| vm.exit(id).value != 0)
}

fn restart(vm: &Vm, program: &Loop) {
    let pc = vm.setup.guest.pc();
    for id in 0..VCPUS {
        let registers = [(pc, CODE), (program.rounds, ENDLESS), (program.sum, 0)];
        vm.set(id, &registers);
    }
}

#[test]
fn every_vm_ends_at_counts_timeouts_and_stop_requests() {
    /// Times until the end of a run. The next one is for a host that gave no
    /// time to any vCPU.
    const DELAYS: [Duration; 3] = [
        Duration::from_millis(20),
        Duration::from_millis(500),
        Duration::from_secs(5),
    ];
    for (vm, program) in machines() {
        for count in [1, 63, 64, 65, 1000, 99_998, 99_999] {
            restart(&vm, program);
            assert_eq!(rax_vm_run(vm.handle, count, TIMEOUT), RaxStatus::Ok);
            check(&vm, program, RAX_STOP_COUNT);
            assert_eq!(vm.exit(0).value, count);
        }
        let has_run = DELAYS.into_iter().any(|delay| {
            restart(&vm, program);
            let status = rax_vm_run(vm.handle, 0, delay.as_micros() as u64);
            assert_eq!(status, RaxStatus::Ok);
            check(&vm, program, RAX_STOP_TIMEOUT)
        });
        assert!(has_run, "{:?} with a timeout", vm.setup);
        let address = vm.handle as usize;
        let has_run = DELAYS.into_iter().any(|delay| {
            restart(&vm, program);
            let status = run_until_stopped(
                delay,
                move || rax_vm_stop(address as *mut RaxVm),
                || rax_vm_run(vm.handle, 0, TIMEOUT),
            );
            assert_eq!(status, RaxStatus::Ok);
            check(&vm, program, RAX_STOP_STOPPED)
        });
        assert!(has_run, "{:?} with a stop request", vm.setup);
    }
}

/// The embedder replaces the addition between two runs. Nothing in the program
/// synchronizes the instruction stream. The registers are set only once,
/// because setting them can drop native code.
#[test]
fn every_vm_runs_code_that_its_embedder_replaced() {
    const ROUNDS: u64 = 20_000;
    for (vm, program) in machines() {
        let setup = vm.setup;
        for id in 0..VCPUS {
            vm.set(
                id,
                &[(setup.guest.pc(), CODE), (program.rounds, 3 * ROUNDS)],
            );
        }
        for (addition, expected) in [
            (program.program[0], [2 * ROUNDS, ROUNDS]),
            (program.replacement, [ROUNDS, 3 * ROUNDS]),
            (program.program[0], [0, 4 * ROUNDS]),
        ] {
            vm.write(CODE, &[addition]);
            let count = ROUNDS * LENGTH;
            assert_eq!(rax_vm_run(vm.handle, count, TIMEOUT), RaxStatus::Ok);
            for id in 0..VCPUS {
                let results =
                    [program.rounds, program.sum].map(|register| vm.register(id, register));
                assert_eq!(results, expected, "{setup:?} vCPU {id}");
            }
        }
    }
}
