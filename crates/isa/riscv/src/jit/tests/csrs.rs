//! Privileged CSRs that generated code accesses in the hart itself.

use rax_model_riscv::{Isa, Priv, RiscVConfig, RiscVExit, Trap, Xlen, cause};
use rax_smir::optimize::OptLevel;

use super::super::runtime::NativeOutcome;
use super::super::{SliceOptions, SliceTime, helpers};
use super::asm::*;
use super::regions::compare;
use super::walker::{Random, seed_or};
use super::{CODE, config, cpu_with_code};
use crate::cpu::RiscVCpu;
use crate::exception::IMPLEMENTED_INTERRUPT_MASK;
use crate::jit::verify_enabled;

const SEED: u64 = 0x5eed_0008;

const SSTATUS: u32 = 0x100;
const SIE: u32 = 0x104;
const SSCRATCH: u32 = 0x140;
const SEPC: u32 = 0x141;
const MSTATUS: u32 = 0x300;
const MIE: u32 = 0x304;
const STVEC: u32 = 0x105;
const SCOUNTEREN: u32 = 0x106;
const SIP: u32 = 0x144;
const MEDELEG: u32 = 0x302;
const MIDELEG: u32 = 0x303;
const MTVEC: u32 = 0x305;
const MCOUNTEREN: u32 = 0x306;
const MIP: u32 = 0x344;
/// CSRs with native accesses, of which 0x180 has only reads. The last four are
/// read-only.
const NATIVE: [u32; 28] = [
    SSTATUS, SIE, STVEC, SCOUNTEREN, SSCRATCH, SEPC, 0x142, 0x143, SIP, 0x180, MSTATUS, 0x301,
    MEDELEG, MIDELEG, MIE, MTVEC, MCOUNTEREN, 0x340, 0x341, 0x342, 0x343, MIP, 0x34a, 0x34b, 0xf11,
    0xf12, 0xf13, 0xf14,
];
const STATUS_SIE: u64 = 1 << 1;
const STATUS_MIE: u64 = 1 << 3;
const STATUS_SUM: u64 = 1 << 18;
const SUPERVISOR_TIMER: u64 = 1 << cause::INT_S_TIMER;

/// A CSR instruction with the given function code: 1 to 3 with a register and
/// 5 to 7 with an immediate operand.
fn access(function: u32, csr: u32, rd: u32, source: u32) -> u32 {
    (csr << 20) | (source << 15) | (function << 12) | (rd << 7) | 0x73
}

/// The status values that programs write, and random ones.
fn status(random: &mut Random) -> u64 {
    let fields = random.next()
        & (STATUS_SIE | STATUS_MIE | 1 << 5 | 1 << 7 | 1 << 8 | 0b11 << 9 | 0b11 << 13);
    match random.below(8) {
        0 => random.next(),
        1 => fields | STATUS_SUM,
        2 => fields | 0b11 << 11,
        4 => fields | random.next() & (0b11 << 11 | 0b111 << 20),
        3 => 0b11 << 15 | fields,
        _ => fields,
    }
}

fn prepare(random: &mut Random, cpu: &mut RiscVCpu) {
    let word = cpu.xmask();
    cpu.set_privilege([Priv::Machine, Priv::Supervisor][random.below(2) as usize]);
    if random.one_in(16) {
        cpu.set_privilege(Priv::User);
    }
    for register in 1..32 {
        let value = match random.below(4) {
            0 => 1 << random.below(64),
            1 => random.next(),
            _ => status(random),
        };
        cpu.set_x(register, value & word);
        cpu.set_f(register, 1.5f64.to_bits());
    }
    // Interrupts that are not enabled stay pending without being taken.
    let interrupts = |random: &mut Random| random.next() & IMPLEMENTED_INTERRUPT_MASK;
    cpu.csr_write(MIDELEG as u16, interrupts(random)).unwrap();
    if random.one_in(2) {
        cpu.set_interrupt_pending(interrupts(random), true);
    }
    if random.one_in(2) {
        cpu.csr_write(MIP as u16, interrupts(random)).unwrap();
    }
    cpu.csr_write(MIE as u16, interrupts(random)).unwrap();
    // A trap continues in the handler at 0, which has no instructions.
    for csr in [SSTATUS, SSCRATCH, SEPC, 0x142, 0x143, MSTATUS, 0x341, 0x342] {
        cpu.csr_write(csr as u16, status(random) & word).unwrap();
    }
    for csr in [SCOUNTEREN, MEDELEG, MCOUNTEREN] {
        cpu.csr_write(csr as u16, random.next() & word).unwrap();
    }
    if random.one_in(4) {
        // Handlers in every mode that a program can write.
        for csr in [STVEC, MTVEC] {
            let mode = random.below(4);
            cpu.csr_write(csr as u16, (CODE + 0x800) | mode).unwrap();
        }
    }
}

#[test]
fn random_accesses_match_direct_execution() {
    let mut random = Random::new(seed_or(SEED));
    for xlen in [Xlen::Rv64, Xlen::Rv32] {
        for c in [true, false] {
            let isa = Isa { c, ..Isa::rv64gc() };
            for csr in NATIVE {
                for function in [1, 2, 3, 5, 6, 7] {
                    for round in 0..24 {
                        let operand = |random: &mut Random| random.below(32) as u32;
                        let (rd, source) = match round {
                            0 => (0, operand(&mut random)),
                            1 => (operand(&mut random), 0),
                            2 => (7, 7),
                            _ => (operand(&mut random), operand(&mut random)),
                        };
                        let program = [
                            0x0220_f0d3, // fadd.d f1, f1, f2
                            add(6, 6, 5),
                            access(function, csr, rd, source),
                            add(9, rd, 6),
                            access(function, csr, 0, source),
                            csrr(12, csr),
                            0x0220_f0d3, // fadd.d f1, f1, f2
                            addi(8, 8, -1),
                            bne(8, 0, -28),
                        ];
                        let state = random.clone();
                        random.next();
                        for budget in [3, 30] {
                            compare(config(xlen, isa), &program, budget, |cpu| {
                                prepare(&mut state.clone(), cpu);
                                cpu.set_x(8, 3);
                            });
                        }
                    }
                }
            }
        }
    }
}

/// Runs `program` in supervisor mode until its environment call. Returns the
/// calls from generated code and the hart.
fn run(program: &[u32], prepare: impl Fn(&mut RiscVCpu)) -> (u64, RiscVCpu) {
    let mut cpu = cpu_with_code(RiscVConfig::rv64gc(), &assemble(program));
    let mut calls = 0;
    // The second run finds the code compiled.
    for _ in 0..2 {
        cpu.set_pc(CODE);
        cpu.set_privilege(Priv::Supervisor);
        prepare(&mut cpu);
        let before = helpers::calls();
        assert_eq!(cpu.run_jit(1000, OptLevel::O2), RiscVExit::Ecall);
        calls = helpers::calls() - before;
    }
    (calls, cpu)
}

#[test]
fn trap_handlers_and_critical_sections_call_no_helper() {
    let program = [
        access(1, SSCRATCH, 4, 4), // csrrw tp, sscratch, tp
        csrr(5, 0x142),
        csrr(6, 0x143),
        csrr(7, SEPC),
        addi(7, 7, 4),
        csrrw(0, SEPC, 7),
        access(7, SSTATUS, 10, STATUS_SIE as u32),
        andi(10, 10, STATUS_SIE as i32),
        access(2, SSTATUS, 0, 10),
        access(3, SIE, 0, 13),
        access(2, SIE, 0, 13),
        ECALL,
    ];
    let prepare = |cpu: &mut RiscVCpu| {
        cpu.set_x(4, 0x1111);
        cpu.csr_write(SSCRATCH as u16, 0x2222).unwrap();
        cpu.csr_write(SEPC as u16, 0x4000).unwrap();
        cpu.csr_write(0x303, SUPERVISOR_TIMER).unwrap();
        cpu.set_x(13, SUPERVISOR_TIMER);
        cpu.csr_write(SSTATUS as u16, STATUS_SIE).unwrap();
    };
    let (calls, cpu) = run(&program, prepare);
    // The environment call is one.
    assert!(calls == 1 || verify_enabled(), "{calls}");
    assert_eq!(
        (cpu.x(4), cpu.csr_read(SSCRATCH as u16)),
        (0x2222, Ok(0x1111))
    );
    assert_eq!(cpu.csr_read(SEPC as u16), Ok(0x4004));
    assert_eq!(
        cpu.csr_read(SSTATUS as u16).unwrap() & STATUS_SIE,
        STATUS_SIE
    );
    assert_eq!(cpu.csr_read(SIE as u16), Ok(SUPERVISOR_TIMER));
}

/// Firmware sets up traps and forwards interrupts with these registers.
#[test]
fn machine_registers_need_no_helper() {
    let registers = [
        STVEC, SCOUNTEREN, SIP, 0x301, MEDELEG, MIDELEG, MTVEC, MCOUNTEREN, MIP, 0x34a, 0x34b,
    ];
    let mut program = vec![csrr(6, 0xf11), csrr(7, 0xf12), csrr(8, 0xf13)];
    for csr in registers {
        for function in [1, 2, 3, 5, 6, 7] {
            program.push(access(function, csr, 10, 9));
            program.push(csrr(11, csr));
            program.push(add(12, 12, 11));
        }
    }
    program.push(ECALL);
    for value in [0, 0b1, 0b10, 0b11, 0x222, 0x8000_0b03, u64::MAX] {
        let count = program.len() as u64 + 1;
        let before = helpers::calls();
        let (_, exit) = compare(RiscVConfig::rv64gc(), &program, count, |cpu| {
            cpu.set_x(9, value);
            // A pending interrupt that is not enabled stays pending.
            cpu.set_interrupt_pending(IMPLEMENTED_INTERRUPT_MASK, true);
            cpu.csr_write(MIE as u16, 0).unwrap();
        });
        assert_eq!(exit, RiscVExit::Ecall, "{value:#x}");
        // Delegation leaves to the runtime while the hart has the external
        // interrupt, and the environment call is one more.
        let calls = helpers::calls() - before;
        assert!(calls == 6 + 1 || verify_enabled(), "{value:#x}: {calls}");
    }
}

/// Firmware selects the mode in which it continues, and takes instructions from
/// it. Only loads and stores with the privilege of that mode depend on it.
#[test]
fn the_previous_privilege_changes_without_the_runtime() {
    const PREVIOUS: u64 = 0b11 << 11;
    const TRAPS: u64 = 0b111 << 20;
    const MPRV: u64 = 1 << 17;
    let program = [
        access(3, MSTATUS, 0, 9),
        access(2, MSTATUS, 0, 10),
        csrr(5, MSTATUS),
        access(1, MSTATUS, 0, 11),
        csrr(6, MSTATUS),
        ECALL,
    ];
    let word = 0x8000_0000_0000_0000u64;
    for (set, swapped, initial, expected) in [
        (1 << 11, 0, PREVIOUS, 1),
        (PREVIOUS | TRAPS, 1 << 11 | TRAPS, 0, 1),
        // The reserved value selects user mode.
        (0b10 << 11, 0b10 << 11, 0, 3),
        (1 << 11, MPRV, 0, 2),
        (1 << 11, 0, MPRV | PREVIOUS, 4),
    ] {
        let before = helpers::calls();
        let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, 7, |cpu| {
            cpu.csr_write(MSTATUS as u16, initial).unwrap();
            cpu.set_x(9, PREVIOUS);
            cpu.set_x(10, set);
            cpu.set_x(11, swapped | 0b11 << 13);
        });
        let what = format!("{set:#x} {swapped:#x} {initial:#x}");
        assert_eq!(exit, RiscVExit::Ecall, "{what}");
        let legal = |value: u64| match value & PREVIOUS {
            0b1_0000_0000_0000 => value & !PREVIOUS,
            _ => value,
        };
        assert_eq!(cpu.x(5), legal(initial & !PREVIOUS | set), "{what}");
        assert_eq!(cpu.x(6), word | legal(swapped) | 0b11 << 13, "{what}");
        // The environment call is one of them.
        let calls = helpers::calls() - before;
        assert!(calls == expected || verify_enabled(), "{what}: {calls}");
    }
}

/// Every write that makes an enabled interrupt deliverable ends the native code
/// before the next instruction.
#[test]
fn a_register_that_makes_an_interrupt_deliverable_ends_the_region() {
    const HANDLER: u64 = CODE + 0x800;
    const SOFTWARE: u64 = 1 << cause::INT_S_SOFTWARE;
    for (csr, function, delegated, pending, privilege) in [
        // The interrupt becomes pending.
        (MIP, 2, 0, 0, Priv::Machine),
        (MIP, 1, 0, 0, Priv::Machine),
        (MIP, 6, 0, 0, Priv::Machine),
        (SIP, 2, SOFTWARE, 0, Priv::Supervisor),
        (SIP, 6, SOFTWARE, 0, Priv::Supervisor),
        // The mode that takes it changes to the current one.
        (MIDELEG, 1, SOFTWARE, SOFTWARE, Priv::Machine),
    ] {
        let source = match function {
            // x9 holds the interrupt, and x0 nothing.
            _ if csr == MIDELEG => 0,
            6 => SOFTWARE as u32,
            _ => 9,
        };
        let change = access(function, csr, 0, source);
        let program = [addi(5, 5, 1), change, addi(5, 5, 1), ECALL];
        let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, 5, |cpu| {
            cpu.write_memory(HANDLER, &assemble(&[addi(6, 6, 1), 0]))
                .unwrap();
            for vector in [STVEC, MTVEC] {
                cpu.csr_write(vector as u16, HANDLER).unwrap();
            }
            cpu.csr_write(MIDELEG as u16, delegated).unwrap();
            cpu.csr_write(MIE as u16, SOFTWARE).unwrap();
            cpu.csr_write(MIP as u16, pending).unwrap();
            cpu.csr_write(MSTATUS as u16, STATUS_SIE | STATUS_MIE)
                .unwrap();
            cpu.set_x(9, SOFTWARE);
            cpu.set_privilege(privilege);
        });
        let what = format!("{csr:#x} {function}");
        assert_eq!(exit, RiscVExit::Trap(Trap::illegal(0)), "{what}");
        assert_eq!((cpu.x(5), cpu.x(6)), (1, 1), "{what}");
    }
}

#[test]
fn a_change_of_the_translation_leaves_the_access_to_the_runtime() {
    let program = [
        csrrs(0, SSTATUS, 9),
        access(3, SSTATUS, 0, 9),
        csrr(5, SSTATUS),
        ECALL,
    ];
    const STATUS_MXR: u64 = 1 << 19;
    // SUM changes nothing without page tables. The third call is `ecall`.
    for (value, expected) in [(STATUS_MXR, 3), (STATUS_SUM, 1), (1 << 8, 1)] {
        let (calls, cpu) = run(&program, |cpu| cpu.set_x(9, value));
        assert!(
            calls == expected || verify_enabled(),
            "{value:#x}: {calls} calls"
        );
        assert_eq!(cpu.x(5) & value, 0);
    }
}

#[test]
fn an_enabled_interrupt_is_taken_after_the_access() {
    const HANDLER: u64 = CODE + 0x800;
    for (enable, csr, value) in [
        (
            access(6, SSTATUS, 0, STATUS_SIE as u32),
            SIE,
            SUPERVISOR_TIMER,
        ),
        (csrrs(0, SIE, 9), SSTATUS, STATUS_SIE),
        (csrrw(0, SIE, 9), SSTATUS, STATUS_SIE),
    ] {
        let program = [addi(5, 5, 1), enable, addi(5, 5, 1), ECALL];
        let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, 5, |cpu| {
            cpu.write_memory(HANDLER, &assemble(&[addi(6, 6, 1), 0]))
                .unwrap();
            cpu.csr_write(0x105, HANDLER).unwrap();
            cpu.csr_write(0x303, SUPERVISOR_TIMER).unwrap();
            cpu.set_interrupt_pending(SUPERVISOR_TIMER, true);
            cpu.set_x(9, SUPERVISOR_TIMER);
            cpu.csr_write(csr as u16, value).unwrap();
            cpu.set_privilege(Priv::Supervisor);
        });
        assert_eq!(exit, RiscVExit::Trap(Trap::illegal(0)), "{enable:#010x}");
        assert_eq!((cpu.x(5), cpu.x(6)), (1, 1));
        assert_eq!(cpu.csr_read(SEPC as u16), Ok(CODE + 8));
    }
}

#[test]
fn counters_are_exact_and_need_no_helper() {
    for (xlen, counters) in [
        (Xlen::Rv64, &[0xc00, 0xc01, 0xc02][..]),
        (Xlen::Rv32, &[0xc00, 0xc80, 0xc01, 0xc81, 0xc02, 0xc82][..]),
    ] {
        let mut program = Vec::new();
        for (register, &counter) in (10..).zip(counters) {
            // Every sum depends on the value of the counter in all iterations.
            program.extend([
                csrr(register, counter),
                add(register + 10, register + 10, register + 10),
                add(register + 10, register + 10, register),
            ]);
        }
        let length = program.len() as i32;
        program.extend([addi(5, 5, -1), bne(5, 0, -4 * (length + 1)), ECALL]);
        for budget in (0..60).chain([1000]) {
            let before = helpers::calls();
            let (_, exit) = compare(config(xlen, Isa::rv64gc()), &program, budget, |cpu| {
                cpu.set_x(5, 9);
                // The high halves change during the loop.
                cpu.cycle = 0xffff_ffd3;
                cpu.instret = 0x1_ffff_ffe5;
                cpu.time = 0x3_1234_5678;
            });
            let calls = helpers::calls() - before;
            let expected = u64::from(exit == RiscVExit::Ecall);
            assert!(
                calls == expected || verify_enabled(),
                "budget {budget}: {calls} calls"
            );
        }
    }
}

/// Run a loop with `trapping`, which takes a cycle but does not retire. The
/// handler and the caller read the counters without leaving native code in
/// between.
fn run_loop_with_handler(config: RiscVConfig, trapping: u32) {
    const HANDLER: u64 = CODE + 0x800;
    const STEPS: u64 = 60_000;
    let caller = [
        addi(5, 5, 1),
        trapping,
        csrr(6, 0xc02),
        csrr(7, 0xc00),
        add(8, 8, 6),
        add(8, 8, 7),
        jal(0, -24),
    ];
    let handler = [
        csrr(9, 0xc02),
        csrr(10, 0xc00),
        add(11, 11, 9),
        add(11, 11, 10),
        csrr(12, 0x341),
        addi(12, 12, 4),
        csrrw(0, 0x341, 12),
        0x3020_0073, // mret
    ];
    let start = || {
        let mut cpu = cpu_with_code(config, &assemble(&caller));
        cpu.write_memory(HANDLER, &assemble(&handler)).unwrap();
        cpu.csr_write(0x305, HANDLER).unwrap();
        cpu.csr_write(0x306, 7).unwrap();
        cpu.csr_write(0x106, 7).unwrap();
        cpu.set_privilege(Priv::User);
        cpu
    };
    let step = |cpu: &mut RiscVCpu| match cpu.step() {
        RiscVExit::Ecall => cpu.deliver_ecall_trap(),
        RiscVExit::Continue => {}
        exit => assert_eq!(exit, RiscVExit::Trap(Trap::illegal(trapping))),
    };
    let mut native = start();
    let options = SliceOptions {
        continues_in_handlers: true,
        time: SliceTime::Fixed,
        ..SliceOptions::default()
    };
    while native.cycle < STEPS {
        let run = native.run_native_slice(STEPS - native.cycle, &options);
        if run.outcome == NativeOutcome::Interpret {
            step(&mut native);
        }
    }
    let mut direct = start();
    for _ in 0..native.cycle {
        step(&mut direct);
    }
    assert_eq!(native.checkpoint_state(), direct.checkpoint_state());
    assert_eq!(native.cycle - native.instret(), native.x(5));
    let stats = native.jit_stats();
    assert!(
        stats.native_executions < 100 || verify_enabled(),
        "{trapping:#010x}: {stats:?}"
    );
}

#[test]
fn counters_exclude_environment_calls_that_the_guest_handles() {
    run_loop_with_handler(RiscVConfig::rv64gc(), ECALL);
}

/// Words that the decoder does not know, instructions that no hart has, and
/// ones that need another privilege.
#[test]
fn a_handler_of_illegal_instructions_continues_in_native_code() {
    let isa = Isa {
        q: true,
        v: true,
        xthead: true,
        ..Isa::rv64gc()
    };
    let config = config(Xlen::Rv64, isa);
    let words = [
        0xffff_ffff,
        0x0631_70d3, // fadd.q ft1, ft2, ft3
        0x0013_4007, // flq ft0, 1(t1)
        0x8231_708b, // th.vpmaqa.vv v1, v2, v3
        csrr(6, MSTATUS),
        csrrw(0, SSCRATCH, 5),
        0x3020_0073, // mret
        0x1200_0073, // sfence.vma
    ];
    for word in words {
        run_loop_with_handler(config, word);
    }
}

#[test]
fn counter_enables_restrict_lower_privileges() {
    for privilege in [Priv::Machine, Priv::Supervisor, Priv::User] {
        for enables in 0..64u64 {
            let (machine, supervisor) = (enables & 7, enables >> 3);
            let permitted = match privilege {
                Priv::Machine => 7,
                Priv::Supervisor => machine,
                Priv::User => machine & supervisor,
            };
            for counter in 0..3 {
                let read = csrr(6, 0xc00 + counter);
                for (word, is_legal) in [
                    (read, permitted >> counter & 1 != 0),
                    // `x0` as the destination needs the permission too.
                    (csrr(0, 0xc00 + counter), permitted >> counter & 1 != 0),
                    // Counters are read-only.
                    (csrrs(6, 0xc00 + counter, 7), false),
                ] {
                    let before = helpers::calls();
                    let program = [addi(5, 5, 1), word, ECALL];
                    let (_, exit) = compare(RiscVConfig::rv64gc(), &program, 2, |cpu| {
                        cpu.csr_write(0x306, machine).unwrap();
                        cpu.csr_write(0x106, supervisor).unwrap();
                        cpu.set_x(6, 0x1234);
                        cpu.set_privilege(privilege);
                    });
                    let what = format!("{word:#010x} {privilege:?} {enables:#o}");
                    assert_eq!(exit == RiscVExit::Continue, is_legal, "{what}");
                    let calls = helpers::calls() - before;
                    assert!(
                        calls == u64::from(!is_legal) || verify_enabled(),
                        "{what}: {calls} calls"
                    );
                }
            }
        }
    }
}

#[test]
fn a_missing_privilege_traps_without_a_change() {
    for (privilege, csr) in [
        (Priv::User, SSCRATCH),
        (Priv::User, SSTATUS),
        (Priv::Supervisor, MSTATUS),
        (Priv::Supervisor, 0x340),
    ] {
        let program = [addi(5, 5, 1), csrrw(6, csr, 5), ECALL];
        let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, 3, |cpu| {
            cpu.csr_write(csr as u16, 0).unwrap();
            cpu.set_x(6, 0x1234);
            cpu.set_privilege(privilege);
        });
        assert_eq!(exit, RiscVExit::Trap(Trap::illegal(program[1])));
        assert_eq!(cpu.x(6), 0x1234);
    }
}
