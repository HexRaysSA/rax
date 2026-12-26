//! Regions that contain the usual targets of their branches to a register. The
//! interpreter has recorded these targets before it compiles the region.

use super::*;

const NAMED: [(u32, &str); 4] = [
    (BLR_X6, "blr x6"),
    (0xd61f_00c0, "br x6"),
    (0xd63f_0220, "blr x17"),
    (0xd61f_0220, "br x17"),
];
const BTI_C: u32 = 0xd503_245f;
const BTI_J: u32 = 0xd503_249f;
const BTI_JC: u32 = 0xd503_24df;
/// `subs x3, x3, #1`
const SUBS_X3_1: u32 = 0xf100_0463;
/// Rounds of the loops.
const ROUNDS: u64 = 12;

/// `program` in a loop that runs `x3` times.
fn repeated(program: &[u32]) -> Vec<u32> {
    let mut words = program.to_vec();
    words.push(SUBS_X3_1);
    let distance = (words.len() as u32).wrapping_neg() & 0x7_ffff;
    words.push(0x5400_0001 | distance << 5); // b.ne <start>
    words
}

fn stop_of(program: &[u32]) -> u64 {
    CODE + 4 * program.len() as u64
}

/// A CPU at the start of `program` with the record of an interpreter that has
/// run the program after `practise`, which may give it other values.
fn trained(
    setup: Setup,
    program: &[u32],
    configure: &dyn Fn(&mut AArch64Cpu),
    practise: &dyn Fn(&mut AArch64Cpu),
) -> AArch64Cpu {
    let new_cpu = || {
        let mut cpu = setup.cpu(program, true);
        configure(&mut cpu);
        cpu
    };
    let mut first = new_cpu();
    practise(&mut first);
    while first.get_pc() != stop_of(program) && !took_exception(&first) {
        let pc = first.get_pc();
        first.jit.executed.insert(pc);
        first.step_system().unwrap();
    }
    let mut cpu = new_cpu();
    cpu.jit.executed = std::mem::take(&mut first.jit.executed);
    cpu
}

/// Compare every step of `native` with an interpreter, with steps of at most
/// `budget` instructions.
#[track_caller]
fn compare_steps(
    context: &str,
    mut native: AArch64Cpu,
    mut direct: AArch64Cpu,
    stop: u64,
    budget: u64,
) -> AArch64Cpu {
    for step in 0.. {
        if native.get_pc() == stop || took_exception(&native) {
            break;
        }
        compile_here(&mut native);
        native.jit.next_entry = NextEntry::At(native.get_pc());
        let (result, attempts) = native.step_system_accelerated(budget);
        result.unwrap();
        for _ in 0..attempts {
            direct.step_system().unwrap();
        }
        let context = format!("{context}, budget {budget}, step {step}");
        assert_same_state(&native, &direct, &context);
    }
    native
}

/// Whether the region at `CODE`, compiled at any exception level, contains
/// `address`.
fn contains(cpu: &AArch64Cpu, address: u64) -> bool {
    let regions = cpu.jit.multi_cache.iter();
    regions
        .filter(|((entry, _), _)| *entry == CODE)
        .flat_map(|(_, region)| &region.block_ranges)
        .any(|&(start, end)| (start..end).contains(&address))
}

fn write_target(cpu: &mut AArch64Cpu, code: &[u32]) {
    for (index, &word) in code.iter().enumerate() {
        let address = PHYSICAL + TARGET + 4 * index as u64;
        cpu.memory.write_u32(address, word).unwrap();
    }
}

/// CPUs without FEAT_BTI, and with it in ordinary and in guarded pages.
fn setups() -> impl Iterator<Item = Setup> {
    [0, 1].into_iter().flat_map(|el| {
        [(false, false), (true, false), (true, true)].map(|(bti, guarded)| {
            let mut setup = Setup::at(el);
            if bti {
                setup.features |= ArmFeatures::BTI;
            }
            setup.guarded = guarded;
            setup
        })
    })
}

fn describe(name: &str, setup: Setup) -> String {
    let bti = setup.features.contains(ArmFeatures::BTI);
    format!(
        "{name}, EL{}, BTI {bti}, guarded {}",
        setup.el, setup.guarded
    )
}

#[test]
fn the_usual_target_belongs_to_the_region() {
    for (branch, name) in NAMED {
        let program = repeated(&[ADD_X0_1, branch, ADD_X0_16]);
        let configure = |cpu: &mut AArch64Cpu| {
            write_target(cpu, &[BTI_JC, ADD_X0_1, RET]);
            for register in [6, 17] {
                cpu.set_x(register, TARGET);
            }
            cpu.set_x(3, ROUNDS);
            cpu.set_x(30, CODE + 8);
        };
        for setup in setups() {
            let context = describe(name, setup);
            for budget in 1..=40 {
                let native = trained(setup, &program, &configure, &|_| ());
                let mut direct = setup.cpu(&program, false);
                configure(&mut direct);
                let stop = stop_of(&program);
                let cpu = compare_steps(&context, native, direct, stop, budget);
                assert!(contains(&cpu, TARGET), "{context}: target");
                assert_eq!(cpu.get_x(0), ROUNDS * 18, "{context}");
            }

            // The return address of `br` is not known in the region.
            if branch & 1 << 21 != 0 {
                let mut cpu = trained(setup, &program, &configure, &|_| ());
                compile_here(&mut cpu);
                cpu.jit.next_entry = NextEntry::At(CODE);
                let (result, attempts) = cpu.step_system_accelerated(1000);
                result.unwrap();
                assert_eq!(attempts, ROUNDS * 8, "{context}: one region");
                assert_eq!(cpu.jit.stats.as_ref().unwrap().hops, 1, "{context}");
            }
        }
    }
}

/// The branch leads elsewhere than before the region was compiled.
#[test]
fn an_unusual_target_leaves_the_region() {
    let program = repeated(&[ADD_X0_1, BLR_X6, ADD_X0_1]);
    let configure = |cpu: &mut AArch64Cpu| {
        write_target(cpu, &[BTI_C, ADD_X0_1, RET, BTI_C, ADD_X0_16, RET]);
        cpu.set_x(3, ROUNDS);
        cpu.set_x(6, TARGET + 12);
    };
    for setup in setups() {
        let context = describe("blr x6", setup);
        for budget in 1..=40 {
            let practise = |cpu: &mut AArch64Cpu| cpu.set_x(6, TARGET);
            let native = trained(setup, &program, &configure, &practise);
            let mut direct = setup.cpu(&program, false);
            configure(&mut direct);
            let cpu = compare_steps(&context, native, direct, stop_of(&program), budget);
            assert!(contains(&cpu, TARGET), "{context}: target");
            assert!(!contains(&cpu, TARGET + 12), "{context}: other target");
            assert_eq!(cpu.get_x(0), ROUNDS * 18, "{context}");
        }
    }
}

/// `blr x30` compares its target with several addresses after it has written the
/// new link.
#[test]
fn several_targets_belong_to_the_region() {
    let program = repeated(&[
        0xf27f_007f, // tst x3, #2
        0xf240_007f, // tst x3, #1
        0x9a87_00c1, // csel x1, x6, x7, eq
        0xaa01_03fe, // mov x30, x1
        0xd63f_03c0, // blr x30
        ADD_X0_1,
    ]);
    let configure = |cpu: &mut AArch64Cpu| {
        write_target(cpu, &[BTI_JC, ADD_X0_1, RET, BTI_JC, ADD_X0_16, RET]);
        cpu.set_x(3, ROUNDS);
        cpu.set_x(6, TARGET);
        cpu.set_x(7, TARGET + 12);
    };
    for setup in setups() {
        let context = describe("blr x30", setup);
        for budget in 1..=40 {
            let native = trained(setup, &program, &configure, &|_| ());
            let mut direct = setup.cpu(&program, false);
            configure(&mut direct);
            let cpu = compare_steps(&context, native, direct, stop_of(&program), budget);
            for target in [TARGET, TARGET + 12] {
                assert!(contains(&cpu, target), "{context}: {target:#x}");
            }
            assert_eq!(cpu.get_x(0), ROUNDS / 2 * 17 + ROUNDS, "{context}");
        }
    }
}

/// An exception at the target saves the type of the branch in `SPSR_EL1`.
#[test]
fn a_fault_at_the_target_keeps_the_branch_type() {
    const FAULTING_ROUND: u64 = 5;
    for (branch, name) in NAMED {
        let program = repeated(&[ADD_X0_1, branch, ADD_X0_1]);
        let configure = |cpu: &mut AArch64Cpu| {
            // ldr x9, [x1], #8
            write_target(cpu, &[0xf840_8429, RET]);
            for register in [6, 17] {
                cpu.set_x(register, TARGET);
            }
            cpu.set_x(1, MAPPED_END - 8 * FAULTING_ROUND);
            cpu.set_x(3, ROUNDS);
            cpu.set_x(30, CODE + 8);
        };
        let practise = |cpu: &mut AArch64Cpu| cpu.set_x(1, USER_DATA);
        for setup in setups().filter(|setup| !setup.guarded) {
            let context = describe(name, setup);
            for budget in 1..=40 {
                let native = trained(setup, &program, &configure, &practise);
                let mut direct = setup.cpu(&program, false);
                configure(&mut direct);
                let cpu = compare_steps(&context, native, direct, stop_of(&program), budget);
                assert!(contains(&cpu, TARGET), "{context}: target");
                assert!(took_exception(&cpu), "{context}: exception");
                assert_eq!(cpu.sysregs.el1.elr, TARGET, "{context}: ELR");
                let branch_type = match (setup.features.contains(ArmFeatures::BTI), branch) {
                    (false, _) => 0b00,
                    (true, branch) if branch & 1 << 21 != 0 => 0b10,
                    (true, _) => 0b01,
                };
                let saved = cpu.sysregs.el1.spsr >> 10 & 0b11;
                assert_eq!(saved, branch_type, "{context}: SPSR.BTYPE");
            }
        }
    }
}

/// The page became guarded after the interpreter had recorded the target.
#[test]
fn a_target_without_a_landing_pad_stays_outside() {
    for (landing, call, valid) in [
        (NOP, true, false),
        (NOP, false, false),
        (BTI_C, true, true),
        (BTI_C, false, false),
        (BTI_J, true, false),
        (BTI_J, false, true),
    ] {
        let branch = if call { BLR_X6 } else { 0xd61f_00c0 };
        let program = [ADD_X0_1, branch, NOP];
        let configure = |cpu: &mut AArch64Cpu| {
            write_target(cpu, &[landing, ADD_X0_1, RET]);
            cpu.set_x(6, TARGET);
            cpu.set_x(30, CODE + 8);
        };
        let mut setup = Setup::at(1);
        setup.features |= ArmFeatures::BTI;
        let context = format!("landing {landing:#x}, call {call}");
        let executed = trained(setup, &program, &configure, &|_| ()).jit.executed;
        setup.guarded = true;
        let [mut native, mut direct] = [true, false].map(|jit| setup.cpu(&program, jit));
        configure(&mut native);
        configure(&mut direct);
        native.jit.executed = executed;
        let cpu = compare_steps(&context, native, direct, stop_of(&program), 256);
        assert_eq!(contains(&cpu, TARGET), valid, "{context}: target");
        assert_eq!(took_exception(&cpu), !valid, "{context}: exception");
        if !valid {
            assert_eq!(exception_class(&cpu), EC_BRANCH_TARGET, "{context}");
        }
    }
}
