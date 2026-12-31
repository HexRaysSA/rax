//! [`VCpu::step_insns`] does what as many calls of [`VCpu::step_insn`] do.

use rax_contracts::{RetirementRun, StopRanges, VCpu, budget};
use vm_memory::Bytes;

use super::super::user_tests::{Pages, R, W, X};
use super::*;

const CODE: u64 = 0x1000;
const DATA: u64 = 0x2000;
const VECTORS: u64 = 0x3000;
/// The vector of a synchronous exception taken from EL1 with SP_EL1.
const SYNCHRONOUS: u64 = VECTORS + 0x200;
const RAM: usize = 0x8000;
/// An address without memory.
const NOWHERE: u64 = 0x9_0000;

const ERET: u32 = 0xd69f_03e0;
const WFI: u32 = 0xd503_207f;
const WFE: u32 = 0xd503_205f;
const CLREX: u32 = 0xd503_3f5f;
const DMB: u32 = 0xd503_3bbf;
const MRS_COUNTER: u32 = 0xd53b_e040; // mrs x0, cntvct_el0
const COUNT_PASS: u32 = 0x9100_056b; // add x11, x11, #1

/// Which kind of embedder the vCPU has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Of a processor at EL1.
    System,
    /// Of a process.
    User,
}

struct Machine {
    vcpu: Aarch64Vcpu,
    memory: Arc<GuestMemoryMmap>,
    pages: Arc<Pages>,
    /// Whether a batch says that the embedder has changed nothing.
    continues: bool,
}

impl Machine {
    fn new(kind: Kind, program: &[u32], is_native: bool) -> Self {
        let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), RAM)]).unwrap());
        let pages = Arc::new(Pages::default());
        pages.map(CODE, R | X);
        pages.map(DATA, R | W);
        let mut vcpu = match kind {
            Kind::System => Aarch64Vcpu::new_micro(0, memory.clone()),
            Kind::User => Aarch64Vcpu::new_user(0, memory.clone(), pages.clone()),
        };
        vcpu.cpu.set_jit_enabled(is_native);
        let mut machine = Self {
            vcpu,
            memory,
            pages,
            continues: false,
        };
        machine.write_words(CODE, program);
        machine.write_words(SYNCHRONOUS, &[ERET]);
        let CpuState::Aarch64(mut state) = machine.vcpu.get_state().unwrap() else {
            panic!("expected AArch64 state");
        };
        state.regs.pc = CODE;
        state.regs.x = std::array::from_fn(|index| 0x0123_4567_89ab_cdef << index);
        state.regs.x[10] = DATA;
        state.regs.x[11] = 0;
        state.regs.x[12] = NOWHERE;
        state.regs.v = std::array::from_fn(|index| [index as u64 + 1, 0x3ff0_0000_0000_0000]);
        if kind == Kind::System {
            state.regs.pstate = 5 | (15 << 6);
            state.sregs.vbar_el1 = VECTORS;
            let registers = &mut state.sregs.execution.as_mut().unwrap().sysregs;
            registers.el1.vbar = VECTORS;
            registers.el1.cpacr = 3 << 20;
        }
        machine.vcpu.set_state(&CpuState::Aarch64(state)).unwrap();
        machine
    }

    fn write_words(&mut self, address: u64, words: &[u32]) {
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.memory
            .write_slice(&bytes, GuestAddress(address))
            .unwrap();
    }

    fn ram(&self) -> Vec<u8> {
        let mut bytes = vec![0; RAM];
        self.memory.read_slice(&mut bytes, GuestAddress(0)).unwrap();
        bytes
    }

    /// What `step_insns` is defined to do: the outcome, and the address of the
    /// instruction behind an exit or error.
    fn single_steps(&mut self, budget: u64, until: Option<u64>) -> (String, Option<u64>) {
        for step in 0..budget {
            let pc = self.vcpu.current_pc();
            if until == Some(pc) || step != 0 && self.vcpu.stop_ranges.contains(pc) {
                break;
            }
            let result = self.vcpu.step_insn();
            if !matches!(result, Ok(None)) {
                return (format!("{result:?}"), Some(pc));
            }
        }
        ("Ok(None)".into(), None)
    }

    fn batch(&mut self, budget: u64, until: Option<u64>) -> (String, Option<u64>) {
        let mut attempted = 0;
        let result = if self.continues {
            self.vcpu.continue_insns(budget, until, &mut attempted)
        } else {
            self.vcpu.step_insns(budget, until, &mut attempted)
        };
        let has_ended = !matches!(result, Ok(None));
        (format!("{result:?}"), has_ended.then_some(attempted))
    }
}

/// Run the same instructions in both machines, and compare everything.
fn compare(batched: &mut Machine, stepped: &mut Machine, budget: u64, until: Option<u64>) {
    let start = stepped.vcpu.current_pc();
    let ranges = &stepped.vcpu.stop_ranges;
    let what = format!("budget {budget} until {until:x?} from {start:#x} stops {ranges:x?}");
    let actual = batched.batch(budget, until);
    let expected = stepped.single_steps(budget, until);
    assert_eq!(actual, expected, "{what}");
    assert_eq!(
        batched.vcpu.take_user_trap(),
        stepped.vcpu.take_user_trap(),
        "{what}: {expected:x?}"
    );
    let state = |machine: &Machine| format!("{:#x?}", machine.vcpu.get_state().unwrap());
    let (actual_state, expected_state) = (state(batched), state(stepped));
    let differences: Vec<_> = actual_state
        .lines()
        .zip(expected_state.lines())
        .enumerate()
        .filter(|(_, (actual, expected))| actual != expected)
        .map(|(line, (actual, expected))| (line, actual.trim(), expected.trim()))
        .collect();
    assert!(
        differences.is_empty(),
        "{what}: {expected:x?}\nlines with registers that differ: {differences:?}"
    );
    assert_eq!(
        batched.vcpu.instruction_count(),
        stepped.vcpu.instruction_count(),
        "{what}: {expected:x?}"
    );
    let (outcome, address) = expected;
    for machine in [batched, stepped] {
        if outcome.starts_with("Err") {
            // The embedder skips the instruction.
            machine.vcpu.set_current_pc(address.unwrap() + 4).unwrap();
        } else if outcome.contains("Hlt") {
            machine.vcpu.wake();
        }
    }
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, limit: u64) -> u32 {
        ((self.next() >> 32) % limit) as u32
    }
}

/// An instruction that completes without an event.
fn ordinary(random: &mut Random) -> u32 {
    // The programs calculate in the registers 0 to 7.
    let (rd, rn, rm) = (random.below(8), random.below(8) << 5, random.below(8) << 16);
    let base = 10 << 5;
    // A store next to the location of the exclusive accesses may end the
    // reservation or not, so the others are at least 64 bytes away.
    let doubleword = (8 + random.below(32)) << 10;
    let byte = (64 + random.below(256)) << 10;
    let pair = (8 + random.below(16)) << 15;
    match random.below(20) {
        0 => 0x9100_0000 | random.below(4096) << 10 | rn | rd, // add x, x, #imm
        1 => 0xeb00_0000 | rm | rn | rd,                       // subs x, x, x
        2 => 0x2b00_0000 | rm | rn | rd,                       // adds w, w, w
        3 => 0xca00_0000 | rm | random.below(64) << 10 | rn | rd, // eor x, x, x, lsl
        4 => 0x9b00_0000 | rm | random.below(8) << 10 | rn | rd, // madd x, x, x, x
        5 => 0x9a80_0000 | rm | random.below(14) << 12 | rn | rd, // csel
        6 => 0xf940_0000 | doubleword | base | rd,             // ldr x, [x10, #imm]
        7 => 0xf900_0000 | doubleword | base | rd,             // str x, [x10, #imm]
        8 => 0x3940_0000 | byte | base | rd,                   // ldrb
        9 => 0x3900_0000 | byte | base | rd,                   // strb
        10 => 0xa940_0000 | pair | 6 << 10 | base | random.below(6), // ldp
        11 => 0xa900_0000 | pair | 7 << 10 | base | rd,        // stp
        12 => 0xc85f_7c00 | base | rd,                         // ldxr x, [x10]
        13 => 0xc800_7c00 | 13 << 16 | base | rd,              // stxr w13, x, [x10]
        14 => 0x1e60_2800 | rm | rn | rd,                      // fadd d, d, d
        15 => 0x9e62_0000 | rn | rd,                           // scvtf d, x
        16 => 0x9e66_0000 | rn | rd,                           // fmov x, d
        17 => 0x4ea0_8400 | rm | rn | rd,                      // add v.4s
        18 => 0x3dc0_0000 | (4 + random.below(16)) << 10 | base | rd, // ldr q, [x10, #imm]
        _ => [CLREX, DMB, MRS_COUNTER][random.below(3) as usize],
    }
}

/// An instruction that the embedder notices.
fn event(random: &mut Random, kind: Kind) -> u32 {
    let nowhere = 12 << 5;
    let events = [
        0xd400_0001 | random.below(0x1_0000) << 5, // svc
        0xd420_0000 | random.below(0x1_0000) << 5, // brk
        0xf940_0000 | nowhere | random.below(8),   // ldr x, [x12]
        0xf900_0000 | nowhere | random.below(8),   // str x, [x12]
        random.below(0x1_0000),                    // udf
        WFI,
        WFE,
        // A firmware call: hvc #1 is none of the interface.
        0xd400_0002 | u32::from(kind == Kind::System) << 5,
    ];
    events[random.below(events.len() as u64) as usize]
}

/// An endless loop. Its events happen in some of the passes, and its branches
/// skip a few instructions.
fn program(random: &mut Random, kind: Kind) -> Vec<u32> {
    let length = 12 + random.below(40);
    let mut words = vec![COUNT_PASS];
    while (words.len() as u32) < length {
        let choice = random.below(24);
        let rt = random.below(8);
        match choice {
            // tbz x11, #bit, +8
            0 | 1 => {
                words.push(0x3600_0000 | (4 + random.below(6)) << 19 | 2 << 5 | 11);
                words.push(event(random, kind));
            }
            // b.cond / cbz x, +8 or +12
            2 => words.push(0x5400_0040 | random.below(14)),
            3 => words.push(0xb400_0060 | rt),
            // adr x9, +8; br x9
            4 => words.extend([0x1000_0049, 0xd61f_0120]),
            _ => words.push(ordinary(random)),
        }
    }
    // The last branch may skip up to two instructions.
    words.extend([DMB, DMB]);
    let distance = -(words.len() as i32);
    words.push(0x1400_0000 | distance as u32 & 0x03ff_ffff);
    words
}

/// Runs with a budget end in front of stops. The other machine runs each
/// instruction with a budget of its own.
#[test]
fn random_budgets_end_in_front_of_stops() {
    let mut random = Random(0x5eed_a64b_a7c4_0002);
    let (mut native_runs, mut reached) = (0, 0);
    for _ in 0..40 {
        // A loop with a system call, whose handler returns at once.
        let mut words = vec![COUNT_PASS];
        words.extend((0..10 + random.below(30)).map(|_| ordinary(&mut random)));
        words.push(0xd400_0001);
        words.push(0x1400_0000 | -(words.len() as i32) as u32 & 0x03ff_ffff);
        let mut native = Machine::new(Kind::System, &words, true);
        let mut stepped = Machine::new(Kind::System, &words, false);
        for _ in 0..30 {
            let ranges = (0..1 + random.below(3)).map(|_| {
                let index = u64::from(random.below(words.len() as u64 + 40));
                let first = match index {
                    0 => SYNCHRONOUS,
                    _ => CODE + 4 * (index - 1),
                };
                (first, first + u64::from(random.below(9)))
            });
            let stops = Arc::new(StopRanges::new(ranges));
            for _ in 0..4 {
                let budget = [1, 9, 63, 1000, 5000][random.below(5) as usize];
                let pc = stepped.vcpu.current_pc();
                let what = format!("budget {budget} from {pc:#x} stops {stops:x?}");
                let run = native.vcpu.run_retirement_budget_until(budget, &stops);
                let run = run.unwrap();
                let expected = budget::run_until(&mut stepped.vcpu, budget, &stops);
                let expected = expected.unwrap();
                assert_eq!(run.retired, expected.retired, "{what}");
                let stop = |run: &RetirementRun| format!("{:?}", run.stop);
                assert_eq!(stop(&run), stop(&expected), "{what}");
                let state = |machine: &Machine| format!("{:x?}", machine.vcpu.get_state().unwrap());
                assert!(state(&native) == state(&stepped), "{what}: other state");
                let counts = [&native, &stepped].map(|machine| machine.vcpu.instruction_count());
                assert_eq!(counts[0], counts[1], "{what}");
                reached += u32::from(stops.contains(native.vcpu.current_pc()));
            }
        }
        assert!(native.ram() == stepped.ram());
        native_runs += u32::from(native.vcpu.bounded_native_test_count() != 0);
    }
    assert!(reached > 500, "{reached} runs ended at a stop");
    assert!(native_runs > 30, "{native_runs} programs had native code");
}

#[test]
fn random_batches_agree_with_single_steps() {
    let mut random = Random(0x5eed_a64b_a7c4_0001);
    let mut native_runs = 0;
    let mut stops = 0;
    for kind in [Kind::System, Kind::User] {
        for number in 0..90 {
            let words = program(&mut random, kind);
            let mut batched = Machine::new(kind, &words, true);
            let mut stepped = Machine::new(kind, &words, false);
            let mut left = 12_000;
            while left > 0 {
                // The last third of the programs has other stops from time to
                // time, some of them at the exception vector.
                if number >= 60 && random.below(8) == 0 {
                    let ranges = (0..random.below(4)).map(|_| {
                        let index = u64::from(random.below(words.len() as u64 + 1));
                        let first = match index {
                            0 => SYNCHRONOUS,
                            _ => CODE + 4 * (index - 1),
                        };
                        (first, first + u64::from(random.below(9)))
                    });
                    let ranges = Arc::new(StopRanges::new(ranges));
                    for machine in [&mut batched, &mut stepped] {
                        assert!(machine.vcpu.set_stop_ranges(&ranges));
                    }
                }
                let budget = [1, 9, 20, 63, 100, 1000, 5000][random.below(7) as usize];
                batched.continues = random.below(2) == 0;
                let until = (random.below(3) == 0)
                    .then(|| CODE + 4 * u64::from(random.below(words.len() as u64)));
                compare(&mut batched, &mut stepped, budget, until);
                let pc = stepped.vcpu.current_pc();
                stops += u32::from(stepped.vcpu.stop_ranges.contains(pc));
                if until == Some(pc) {
                    // The next batch starts behind the stop address.
                    compare(&mut batched, &mut stepped, 1, None);
                }
                left -= budget as i64;
            }
            assert!(batched.ram() == stepped.ram(), "{words:08x?}");
            native_runs += batched.vcpu.cpu.bounded_native_runs();
            assert_eq!(stepped.vcpu.cpu.bounded_native_runs(), 0);
        }
    }
    assert!(native_runs > 2000, "{native_runs} native runs");
    assert!(stops > 100, "{stops} stops");
}

const STORE_LOOP: [u32; 4] = [
    0x9100_0400, // add x0, x0, #1
    0xf900_0140, // str x0, [x10]
    0xf940_0541, // ldr x1, [x10, #8]
    0x17ff_fffd, // b .-12
];

/// Whether native code returns after each pass of a loop, which the interpreter
/// repeats.
fn is_verifying() -> bool {
    std::env::var_os("RAX_JIT_VERIFY").is_some()
}

/// Short batches are native if there is nothing to compare first.
#[test]
fn a_short_batch_goes_on_with_the_native_code_of_the_last_one() {
    for kind in [Kind::System, Kind::User] {
        let mut batched = Machine::new(kind, &STORE_LOOP, true);
        let mut stepped = Machine::new(kind, &STORE_LOOP, false);
        compare(&mut batched, &mut stepped, 1000, None);
        for (continues, budget, is_native) in
            [(false, 12, false), (true, 12, true), (false, 24, true)]
        {
            batched.continues = continues;
            let before = batched.vcpu.cpu.bounded_native_runs();
            for _ in 0..50 {
                compare(&mut batched, &mut stepped, budget, None);
            }
            // A native batch enters native code once or twice, or for each pass of
            // the loop. Single steps of a process never do, and those of a machine
            // do for all instructions without memory.
            let runs = batched.vcpu.cpu.bounded_native_runs() - before;
            let passes = budget / STORE_LOOP.len() as u64;
            let expected = match is_verifying() {
                true => 50 * passes..=50 * passes,
                false => 50..=100,
            };
            assert_eq!(
                expected.contains(&runs),
                is_native,
                "{kind:?} budget {budget} continues {continues}: {runs}"
            );
        }
        // The change before a batch without native code is not forgotten.
        for machine in [&mut batched, &mut stepped] {
            machine.write_words(CODE, &[0x9100_1c00]); // add x0, x0, #7
        }
        batched.continues = false;
        compare(&mut batched, &mut stepped, 4, None);
        batched.continues = true;
        compare(&mut batched, &mut stepped, 1000, None);
    }
}

/// An embedder writes registers in front of each guest function that it calls.
#[test]
fn other_values_of_general_registers_keep_the_native_code() {
    for kind in [Kind::System, Kind::User] {
        let mut batched = Machine::new(kind, &STORE_LOOP, true);
        let mut stepped = Machine::new(kind, &STORE_LOOP, false);
        compare(&mut batched, &mut stepped, 1000, None);
        for round in 0..12 {
            let runs = batched.vcpu.cpu.bounded_native_runs();
            assert_ne!(runs, 0, "{kind:?} round {round}");
            let changes_flags = round % 4 == 3;
            for machine in [&mut batched, &mut stepped] {
                let CpuState::Aarch64(mut state) = machine.vcpu.get_state().unwrap() else {
                    panic!("expected AArch64 state");
                };
                state.regs.x[0] = round;
                state.regs.pc = CODE;
                state.regs.pstate ^= u64::from(changes_flags) << 30;
                machine
                    .vcpu
                    .update_state(&CpuState::Aarch64(state))
                    .unwrap();
            }
            // The count begins again with the next code.
            let is_kept = batched.vcpu.cpu.bounded_native_runs() == runs;
            assert_eq!(is_kept, !changes_flags, "{kind:?} round {round}");
            compare(&mut batched, &mut stepped, 1000, None);
        }
    }
}

#[test]
fn the_embedder_can_change_code_between_batches() {
    for kind in [Kind::System, Kind::User] {
        let mut batched = Machine::new(kind, &STORE_LOOP, true);
        let mut stepped = Machine::new(kind, &STORE_LOOP, false);
        for increment in 1..=8 {
            for machine in [&mut batched, &mut stepped] {
                machine.write_words(CODE, &[0x9100_0000 | increment << 10]);
            }
            compare(&mut batched, &mut stepped, 1001, None);
        }
        assert!(batched.vcpu.cpu.bounded_native_runs() >= 8);
    }
}

#[test]
fn native_code_obeys_permissions_that_change_between_batches() {
    let mut batched = Machine::new(Kind::User, &STORE_LOOP, true);
    let mut stepped = Machine::new(Kind::User, &STORE_LOOP, false);
    for permissions in [R | W, R, R | W, W, R | W, 0, R | W] {
        for machine in [&batched, &stepped] {
            machine.pages.map(DATA, permissions);
        }
        for _ in 0..3 {
            compare(&mut batched, &mut stepped, 1000, None);
        }
    }
    let runs = batched.vcpu.cpu.bounded_native_runs();
    for machine in [&batched, &stepped] {
        machine.pages.map(CODE, R);
    }
    compare(&mut batched, &mut stepped, 1000, None);
    assert_eq!(batched.vcpu.cpu.bounded_native_runs(), runs);
    assert!(runs > 8, "{runs}");
}

#[test]
fn only_a_store_ends_a_reservation_of_native_code_between_batches() {
    // A pass of the loop in native code ends with the reservation.
    let words = [
        0x9100_0400, // add x0, x0, #1
        0xc80d_7d40, // stxr w13, x0, [x10]
        0x8b0d_01ce, // add x14, x14, x13
        0xc85f_7d40, // ldxr x0, [x10]
        0x17ff_fffc, // b .-16
    ];
    for kind in [Kind::System, Kind::User] {
        let mut batched = Machine::new(kind, &words, true);
        let mut stepped = Machine::new(kind, &words, false);
        for round in 0u64..40 {
            // Some of the batches end between the two exclusive accesses.
            compare(&mut batched, &mut stepped, 1000 + round, None);
            if round % 3 == 0 {
                // The reservation lasts longer than the batch.
                continue;
            }
            for machine in [&batched, &stepped] {
                // The value that is there already ends a reservation as well.
                let mut bytes = (round << 32).to_le_bytes();
                if round % 3 == 1 {
                    let address = GuestAddress(DATA);
                    machine.memory.read_slice(&mut bytes, address).unwrap();
                }
                rax_memory::reservations::write(&machine.memory, DATA, &bytes).unwrap();
            }
        }
        let CpuState::Aarch64(state) = batched.vcpu.get_state().unwrap() else {
            panic!("expected AArch64 state");
        };
        let failures = state.regs.x[14].wrapping_sub(0x0123_4567_89ab_cdef << 14);
        assert!((10..=40).contains(&failures), "{failures}");
        assert!(batched.vcpu.cpu.bounded_native_runs() >= 40);
    }
}

/// The other thread sees in guest memory how many passes of the loop are done.
#[test]
fn a_request_of_another_thread_ends_a_batch() {
    use rax_core::sync::kick_bits;
    use std::sync::mpsc::{TryRecvError, channel};

    /// Passes of the loop in front of the request.
    const PASSES: u64 = 25_000;
    /// More instructions than a CPU executes while a test waits.
    const LIMIT: u64 = 1 << 40;

    for kind in [Kind::System, Kind::User] {
        let mut machine = Machine::new(kind, &STORE_LOOP, true);
        let kick = machine.vcpu.kick_handle().unwrap();
        let memory = machine.memory.clone();
        let CpuState::Aarch64(state) = machine.vcpu.get_state().unwrap() else {
            panic!("expected AArch64 state");
        };
        let last_store = state.regs.x[0] + PASSES;
        let count = std::thread::scope(|scope| {
            // The end of the channel tells the other thread that the batch is over,
            // also after a panic.
            let (running, batch) = channel::<()>();
            let kick = &kick;
            scope.spawn(move || {
                while batch.try_recv() == Err(TryRecvError::Empty) {
                    let mut bytes = [0; 8];
                    memory.read_slice(&mut bytes, GuestAddress(DATA)).unwrap();
                    if u64::from_le_bytes(bytes) >= last_store {
                        kick.raise(kick_bits::STOP);
                        break;
                    }
                    std::thread::yield_now();
                }
            });
            let outcome = machine.batch(LIMIT, None).0;
            drop(running);
            assert_eq!(outcome, "Ok(None)");
            machine.vcpu.instruction_count()
        });
        // The last pass of the loop may be incomplete.
        let least = (PASSES - 1) * STORE_LOOP.len() as u64 + 2;
        assert!((least..LIMIT).contains(&count), "{count}");
        // The request stays until somebody takes it, and does not prevent the
        // next batch from making progress.
        machine.batch(100, None);
        assert!(machine.vcpu.instruction_count() > count);
        kick.take(kick_bits::STOP);
        assert_eq!(machine.batch(1000, None).0, "Ok(None)");
    }
}
