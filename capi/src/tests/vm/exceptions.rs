//! Exceptions that handlers of the guest take during a run. A run in parts of
//! any length executes the same instructions as one run.
//!
//! Every exception of a RISC-V or Hexagon vCPU ends the run, so these guests are
//! not among the programs.
use super::*;

/// A loop that causes one or more exceptions in each round. The handlers count
/// them.
struct Program {
    guest: &'static Guest,
    program: &'static [u32],
    /// Addresses and words of the tables and handlers.
    handlers: &'static [(u64, u32)],
    /// Registers and their initial values.
    registers: &'static [(i32, u64)],
    /// The stack pointer, if exceptions use the stack.
    stack: Option<i32>,
    /// The registers with the rounds and with the exceptions.
    sums: [i32; 2],
    /// Exceptions of a round.
    exceptions: u64,
}

const R0: i32 = 0x0100;
/// More rounds than any run completes.
const ENDLESS: u64 = 1 << 30;
const HANDLERS: u64 = 0x800;

const PROGRAMS: &[Program] = &[
    Program {
        guest: &arm::GUESTS[0],
        // loop: svc #1; udf #0; add r1, r1, #1; subs r0, r0, #1; bne loop
        program: &[
            0xef00_0001,
            0xe7f0_00f0,
            0xe281_1001,
            0xe250_0001,
            0x1aff_fffa,
        ],
        // The vectors of undefined instructions and of calls branch to
        // add r2, r2, #1; movs pc, lr
        handlers: &[
            (4, 0xea00_01fd),
            (8, 0xea00_01fc),
            (HANDLERS, 0xe282_2001),
            (HANDLERS + 4, 0xe1b0_f00e),
        ],
        registers: &[(R0, ENDLESS)],
        stack: None,
        sums: [R0 + 1, R0 + 2],
        exceptions: 2,
    },
    Program {
        guest: &arm64::GUESTS[0],
        // msr vbar_el1, x5; loop: svc #1; add x1, x1, #1; subs x0, x0, #1;
        // b.ne loop
        program: &[
            0xd518_c005,
            0xd400_0021,
            0x9100_0421,
            0xf100_0400,
            0x54ff_ffa1,
        ],
        // add x2, x2, #1; eret
        handlers: &[
            (HANDLERS + 0x200, 0x9100_0442),
            (HANDLERS + 0x204, 0xd69f_03e0),
        ],
        registers: &[(R0, ENDLESS), (R0 + 5, HANDLERS)],
        stack: None,
        sums: [R0 + 1, R0 + 2],
        exceptions: 1,
    },
    Program {
        guest: &cortex_m::GUESTS[0],
        // loop: svc #1; adds r1, #1; subs.w r0, r0, #1; bne.w loop
        program: &[0x3101_df01, 0x0001_f1b0, 0xaffa_f47f],
        // The vector of SVCall; adds r4, #1; bx lr
        handlers: &[(0x2c, HANDLERS as u32 | 1), (HANDLERS, 0x4770_3401)],
        registers: &[(R0, ENDLESS)],
        stack: Some(0x0010),
        sums: [R0 + 1, R0 + 4],
        exceptions: 1,
    },
    Program {
        guest: &x86::GUESTS[0],
        // lidt [rsi]; lgdt [rdi]; nop; nop; loop: ud2; int 0x40; inc rdx;
        // dec rax; jne loop
        program: &[
            0x0f1e_010f,
            0x9090_1701,
            0x40cd_0b0f,
            0x48c2_ff48,
            0xf475_c8ff,
        ],
        handlers: &[
            // add qword [rsp], 2; count: inc rcx; iretq
            (HANDLERS, 0x2404_8348),
            (HANDLERS + 4, 0xc1ff_4802),
            (HANDLERS + 8, 0x9090_cf48),
            // The gates of invalid opcodes and of interrupt 0x40 at 0x2000.
            (0x2060, 0x0008_0800),
            (0x2064, 0x0000_8e00),
            (0x2400, 0x0008_0805),
            (0x2404, 0x0000_8e00),
            // The segments of code and data at 0x3000.
            (0x3008, 0x0000_ffff),
            (0x300c, 0x00af_9b00),
            (0x3010, 0x0000_ffff),
            (0x3014, 0x00cf_9300),
            // The operands of LIDT and LGDT.
            (0x3100, 0x2000_0fff),
            (0x3110, 0x3000_0017),
        ],
        registers: &[
            (R0, ENDLESS),
            (R0 + 1, 0),
            (R0 + 2, 0),
            (R0 + 6, 0x3100),
            (R0 + 7, 0x3110),
        ],
        stack: Some(R0 + 4),
        sums: [R0 + 2, R0 + 1],
        exceptions: 2,
    },
];

/// The lengths of the parts of a run of `total` instructions, which repeat
/// those in `parts`.
fn lengths(total: u64, parts: &[u64]) -> impl Iterator<Item = u64> + '_ {
    let mut left = total;
    parts.iter().cycle().map_while(move |&part| {
        let length = part.min(left);
        left -= length;
        (length != 0).then_some(length)
    })
}

impl Program {
    /// The address, the rounds and the exceptions of each vCPU after `total`
    /// instructions.
    fn run(&self, setup: Setup, total: u64, parts: &[u64]) -> Vec<[u64; 3]> {
        let vm = Vm::open(setup);
        vm.load(CODE, self.program);
        for &(address, word) in self.handlers {
            vm.write(address, &[word]);
        }
        for id in 0..VCPUS {
            vm.set(id, self.registers);
            if let Some(stack) = self.stack {
                vm.set(id, &[(stack, 0x8000 + 0x1000 * u64::from(id))]);
            }
            vm.set(id, &[(setup.guest.pc(), CODE)]);
        }
        for length in lengths(total, parts) {
            vm.advance(length);
        }
        let results = [setup.guest.pc(), self.sums[0], self.sums[1]];
        (0..VCPUS)
            .map(|id| results.map(|register| vm.register(id, register)))
            .collect()
    }
}

/// The handler of invalid opcodes starts with one and has a stack of its own, so
/// the processor enters it again and again without completing an instruction.
#[test]
fn endless_exceptions_use_the_budget_of_a_run() {
    const COUNT: u64 = 100_000;
    // lidt [rsi]; lgdt [rdi]; ltr ax; ud2
    const PROGRAM: &[u32] = &[0x0f1e_010f, 0x000f_1701, 0x000b_0fd8];
    const WORDS: &[(u64, u32)] = &[
        // ud2
        (HANDLERS, 0x0000_0b0f),
        // The gate of invalid opcodes uses the first interrupt stack.
        (0x2060, 0x0008_0800),
        (0x2064, 0x0000_8e01),
        // The segments of code and data. Those of the tasks follow.
        (0x3008, 0x0000_ffff),
        (0x300c, 0x00af_9b00),
        (0x3010, 0x0000_ffff),
        (0x3014, 0x00cf_9300),
        // The operands of LIDT and LGDT.
        (0x3100, 0x2000_0fff),
        (0x3110, 0x3000_00ff),
    ];
    // Bytes of the frame of an exception.
    const FRAME: u64 = 40;
    let stack = |id: u32| 0x7000 + 0x100 * id;
    for setup in Setup::all(&x86::GUESTS[..1]) {
        let vm = Vm::open(setup);
        vm.write(CODE, PROGRAM);
        for &(address, word) in WORDS {
            vm.write(address, &[word]);
        }
        for id in 0..VCPUS {
            // The descriptor of the task of this processor, which becomes busy,
            // and the first interrupt stack.
            let selector = 0x18 + 0x10 * id;
            let task = 0x4000 + 0x100 * id;
            vm.write(
                0x3000 + u64::from(selector),
                &[task << 16 | 0x67, 0x8900, 0, 0],
            );
            vm.write(u64::from(task) + 0x24, &[stack(id), 0]);
            let registers = [
                (R0, u64::from(selector)),
                (R0 + 4, 0x8000),
                (R0 + 6, 0x3100),
                (R0 + 7, 0x3110),
                (setup.guest.pc(), CODE),
            ];
            vm.set(id, &registers);
        }
        // Every budget is exact, whatever part of it native code uses.
        for budget in (1..=70).chain([COUNT]) {
            vm.advance(budget);
        }
        for id in 0..VCPUS {
            assert_eq!(vm.register(id, setup.guest.pc()), HANDLERS, "{setup:?}");
            let pointer = vm.register(id, R0 + 4);
            assert_eq!(pointer, u64::from(stack(id)) - FRAME, "{setup:?}");
        }
    }
}

#[test]
fn parts_of_a_run_with_exceptions_add_up() {
    const TOTAL: u64 = 5_003;
    let mut differences = Vec::new();
    for program in PROGRAMS {
        for setup in Setup::all(std::slice::from_ref(program.guest)) {
            let expected = program.run(setup, TOTAL, &[1]);
            for &[_, rounds, exceptions] in &expected {
                let last = exceptions.checked_sub(rounds * program.exceptions);
                let is_complete = last.is_some_and(|last| last <= program.exceptions);
                assert!(rounds > 400 && is_complete, "{setup:?} {expected:x?}");
            }
            for parts in [&[TOTAL][..], &[64], &[65], &[1_000], &[63, 200, 1]] {
                let results = program.run(setup, TOTAL, parts);
                if results != expected {
                    differences.push(format!("{setup:?} {parts:?}: {results:?}, {expected:?}"));
                }
            }
        }
    }
    assert!(differences.is_empty(), "{differences:#?}");
}
