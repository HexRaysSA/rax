//! What the runtime compiles for code that it has observed.

use std::collections::BTreeSet;

use rax_model_riscv::{FlatMemory, RiscVConfig, RiscVExit};
use rax_smir::abi::riscv::RV_CHAIN_SIZE;

use super::asm::*;
use super::{CODE, DATA, MEMORY_LEN, cpu_with_code};
use crate::cpu::RiscVCpu;
use crate::jit::region::{Limits, Region};
use crate::jit::runtime::CHAINED_BURST;
use crate::jit::verify_enabled;

const RA: u32 = 1;

fn hart(program: &[u32], prepare: impl Fn(&mut RiscVCpu)) -> RiscVCpu {
    let mut cpu = cpu_with_code(RiscVConfig::rv64gc(), &assemble(program));
    prepare(&mut cpu);
    cpu
}

fn assert_same(native: &RiscVCpu, direct: &RiscVCpu, budget: u64) {
    let memory = |cpu: &RiscVCpu| {
        let mut bytes = vec![0; MEMORY_LEN];
        cpu.read_memory(0, &mut bytes).unwrap();
        bytes
    };
    assert_eq!(
        native.checkpoint_state(),
        direct.checkpoint_state(),
        "budget {budget}"
    );
    assert!(memory(native) == memory(direct), "budget {budget}");
}

/// Run `program` for `budget` instructions with native code for frequently
/// reached instructions, and directly. Compare the harts and return the first.
fn compare(program: &[u32], budget: u64, prepare: impl Fn(&mut RiscVCpu)) -> RiscVCpu {
    let mut native = hart(program, &prepare);
    let mut direct = hart(program, &prepare);
    let native_exit = native.run_user_jit(budget);
    assert_eq!(native_exit, direct.run(budget), "budget {budget}");
    assert_same(&native, &direct, budget);
    native
}

/// Let the hart have reached the PC often and the instructions at `executed`.
fn make_hot(cpu: &mut RiscVCpu, executed: impl IntoIterator<Item = u64>) {
    cpu.jit.arrive(cpu.pc(), 1 << 10);
    for offset in executed {
        cpu.jit.executed.insert(CODE + offset);
    }
}

/// The region that a chained exit to `offset` enters.
pub(super) fn region_at(cpu: &mut RiscVCpu, offset: u64) -> Option<&Region> {
    let context = cpu.fetch_context();
    let region = cpu.jit.chained(CODE + offset, context)?;
    // SAFETY: Entries of the chain table refer to regions in the cache.
    Some(unsafe { &*region })
}

fn contains(region: &Region, offset: u64) -> bool {
    region.code.instructions().any(|pc| pc == CODE + offset)
}

#[test]
fn a_side_that_was_left_out_can_lie_inside_a_block() {
    // Nothing is known about the first branch, so both of its sides are
    // compiled. The one at 4 runs on into 8, which the branch at 16 was not
    // seen to reach.
    let program = [
        beq(5, 0, 12),
        addi(6, 6, 1),
        addi(6, 6, 2),
        addi(7, 7, 4),
        bne(28, 0, -8),
        ECALL,
    ];
    for budget in 0..=12 {
        for (left, right) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            compare(&program, budget, |cpu| {
                make_hot(cpu, [20]);
                cpu.set_x(5, left);
                cpu.set_x(28, right);
            });
        }
    }
}

#[test]
fn a_branch_side_that_never_ran_is_compiled_when_it_does() {
    const COLD: u64 = 24;
    let program = [
        // Branches to 24 whenever the low bit of x5 equals x6.
        andi(7, 5, 1),
        beq(7, 6, 20),
        addi(28, 28, 1),
        addi(5, 5, -1),
        bne(5, 0, -16),
        ECALL,
        addi(29, 29, 1),
        jal(0, -20),
    ];
    let run = |equal: u64| {
        compare(&program, u64::MAX, |cpu| {
            make_hot(cpu, [4, 8, 12, 16]);
            cpu.set_x(5, 1000);
            cpu.set_x(6, equal);
        })
    };

    let mut cpu = run(2);
    assert_eq!((cpu.x(28), cpu.x(29)), (1000, 0));
    let region = region_at(&mut cpu, 0).unwrap();
    assert!(contains(region, 4) && !contains(region, COLD));

    let mut cpu = run(0);
    assert_eq!((cpu.x(28), cpu.x(29)), (1000, 500));
    assert!(!contains(region_at(&mut cpu, 0).unwrap(), COLD));
    assert!(contains(region_at(&mut cpu, COLD).unwrap(), COLD));
    let stats = cpu.jit_stats();
    assert!(
        stats.native_executions < 40 || verify_enabled(),
        "{stats:?}"
    );
}

/// Offset of the procedure that [`call_loop`] calls.
const PROCEDURE: u64 = 20;

/// Calls a procedure with `length` instructions x5 times. Harts share the code
/// of equal loops, so every test has loops with another `tag`.
fn call_loop(length: usize, tag: i32) -> Vec<u32> {
    let mut program = vec![
        addi(7, 0, tag),
        jal(RA, PROCEDURE as i32 - 4),
        addi(5, 5, -1),
        bne(5, 0, -12),
        ECALL,
    ];
    program.extend((2..length).map(|n| addi(6, 6, n as i32)));
    program.extend([sd(6, 0, 0x100), jalr(0, RA, 0)]);
    program
}

/// Let the hart know the whole loop and call the procedure `count` times.
fn prepare_loop(program: &[u32], count: u64) -> impl Fn(&mut RiscVCpu) {
    let end = 4 * program.len() as u64;
    move |cpu| {
        make_hot(cpu, (0..end).step_by(4));
        cpu.set_x(5, count);
    }
}

#[test]
fn large_procedures_have_their_own_region() {
    for (length, inlined) in [(8, true), (32, true), (33, false), (100, false)] {
        let program = call_loop(length, length as i32);
        let mut cpu = compare(&program, u64::MAX, prepare_loop(&program, 1000));
        let region = region_at(&mut cpu, 0).unwrap();
        assert_eq!(contains(region, PROCEDURE), inlined, "length {length}");
        // Calls and returns of the large ones do not end native execution.
        let stats = cpu.jit_stats();
        assert!(
            stats.native_executions < 100 || verify_enabled(),
            "length {length}: {stats:?}"
        );
        assert_eq!(cpu.run_user_jit(1), RiscVExit::Ecall);
    }
}

#[test]
fn a_long_burst_ends_where_a_region_starts() {
    const BURSTS: u64 = 8;
    let program = call_loop(100, 0x300);
    let mut cpu = hart(&program, prepare_loop(&program, u64::MAX));
    // All regions of the loop are compiled and chained.
    cpu.run_user_jit(100 * CHAINED_BURST);
    let before = cpu.jit_stats();
    cpu.run_user_jit(BURSTS * CHAINED_BURST);
    let after = cpu.jit_stats();
    assert_eq!(after.compilations, before.compilations);
    // The hart interprets only from the block where the first call ended to the
    // next region.
    let interpreted = after.interpreter_fallbacks - before.interpreter_fallbacks;
    assert!(interpreted <= program.len() as u64, "{interpreted}");
    // Each burst is less than one pass of the loop longer than the limit.
    let bursts = after.native_executions - before.native_executions;
    let expected = BURSTS - 1..=BURSTS + 1;
    assert!(expected.contains(&bursts) || verify_enabled(), "{bursts}");
}

/// Call procedures at `offsets` in turn, `count` times each.
fn call_in_turn(offsets: &[u64], count: u64) -> RiscVCpu {
    let mut program: Vec<u32> = (0..offsets.len())
        .map(|n| jalr(RA, 10 + n as u32, 0))
        .collect();
    let back = -4 * (offsets.len() as i32 + 1);
    program.extend([addi(5, 5, -1), bne(5, 0, back), ECALL]);
    let hart = || {
        let memory = FlatMemory::new(0, 2 * MEMORY_LEN);
        let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(memory));
        cpu.write_memory(CODE, &assemble(&program)).unwrap();
        cpu.set_pc(CODE);
        cpu.set_x(5, count);
        for (n, offset) in offsets.iter().enumerate() {
            let procedure = [addi(6, 6, n as i32 + 1), jalr(0, RA, 0)];
            cpu.write_memory(CODE + offset, &assemble(&procedure))
                .unwrap();
            cpu.set_x(10 + n as u8, CODE + offset);
        }
        cpu
    };
    let [mut native, mut direct] = [hart(), hart()];
    assert_eq!(native.run_user_jit(u64::MAX), direct.run(u64::MAX));
    assert_same(&native, &direct, u64::MAX);
    native
}

#[test]
fn regions_that_displace_each_other_from_the_table_stay_native() {
    const COUNT: u64 = 2000;
    /// Addresses this far apart have the same entry in the table.
    const DISTANCE: u64 = 2 * RV_CHAIN_SIZE as u64;
    let offsets = [0x800, 0x800 + DISTANCE, 0x800 + 2 * DISTANCE];
    for count in [2, 3] {
        let stats = call_in_turn(&offsets[..count], COUNT).jit_stats();
        // The interpreter executes only what is not compiled yet.
        assert!(stats.interpreter_fallbacks < 500, "{count}: {stats:?}");
        // The table holds two of them, so native code finds both.
        if count == 2 {
            assert!(stats.native_executions < 200, "{stats:?}");
        }
    }
}

/// Offset of the loop of [`table_loop`]. Its first instruction leaves the
/// region that is compiled at once, so the interpreter observes the loop.
const TABLE_LOOP: u64 = 4;
/// Offset of the indirect jump.
const TABLE_JUMP: u64 = TABLE_LOOP + 24;
/// Offset of target 0. The others follow every 8 bytes.
const TARGETS: u64 = TABLE_LOOP + 40;
/// Address of the table of targets.
const TABLE: u64 = DATA + 0x400;

/// A loop with `x5` passes that jumps to, or with `calls` calls, the address in
/// element `x5 % entries` of the table. Target `n` adds `n + 1` to x6. The
/// access to a constant address gives the loop a second copy for accesses that
/// stay in their page. Harts share the code of equal loops, so every test has
/// another `tag`.
fn table_loop(entries: i32, targets: i32, calls: bool, tag: i32) -> Vec<u32> {
    let mut program = vec![
        jalr(0, 10, 0),
        // The loop.
        addi(28, 0, tag),
        ld(29, 9, 0),
        andi(7, 5, entries - 1),
        slli(7, 7, 3),
        add(7, 7, 9),
        ld(7, 7, 0),
        jalr(if calls { RA } else { 0 }, 7, 0),
        addi(5, 5, -1),
        bne(5, 0, -32),
        ECALL,
    ];
    assert_eq!(program.len() as u64 * 4, TARGETS);
    for n in 0..targets {
        program.push(addi(6, 6, n + 1));
        program.push(if calls {
            jalr(0, RA, 0)
        } else {
            jal(0, (TABLE_JUMP + 4) as i32 - (TARGETS as i32 + 8 * n + 4))
        });
    }
    program
}

/// Let element `n` of the table be the target `targets(n)`.
fn write_table(cpu: &mut RiscVCpu, targets: impl IntoIterator<Item = u64>) {
    for (n, target) in targets.into_iter().enumerate() {
        let address = CODE + TARGETS + 8 * target;
        cpu.write_memory(TABLE + 8 * n as u64, &address.to_le_bytes())
            .unwrap();
    }
}

fn prepare_table(cpu: &mut RiscVCpu, targets: impl IntoIterator<Item = u64>) {
    cpu.set_x(9, TABLE);
    cpu.set_x(10, CODE + TABLE_LOOP);
    write_table(cpu, targets);
}

/// The first `count` of [`TARGETS`] that the region of the loop contains.
fn contained_targets(cpu: &mut RiscVCpu, count: u64) -> Vec<u64> {
    let region = region_at(cpu, TABLE_LOOP).unwrap();
    (0..count)
        .filter(|n| contains(region, TARGETS + 8 * n))
        .collect()
}

#[test]
fn usual_targets_of_an_indirect_jump_are_part_of_the_region() {
    for calls in [false, true] {
        for entries in [1, 2, 4] {
            let program = table_loop(entries, 4, calls, entries);
            let prepare = |cpu: &mut RiscVCpu| {
                prepare_table(cpu, 0..entries as u64);
                cpu.set_x(5, 2000);
            };
            let mut cpu = compare(&program, u64::MAX, prepare);
            let expected: Vec<_> = (0..entries as u64).collect();
            assert_eq!(contained_targets(&mut cpu, 4), expected, "calls {calls}");
            let stats = cpu.jit_stats();
            assert!(
                stats.native_executions < 40 || verify_enabled(),
                "{entries} entries: {stats:?}"
            );
            // Every number of instructions before and after the compilation.
            for budget in (0..60).chain(240..320) {
                compare(&program, budget, prepare);
            }
        }
    }
}

#[test]
fn a_jump_with_many_targets_leaves_the_region() {
    for calls in [false, true] {
        let program = table_loop(32, 32, calls, 0x100);
        let mut cpu = compare(&program, u64::MAX, |cpu| {
            prepare_table(cpu, 0..32);
            cpu.set_x(5, 20_000);
        });
        let contained = contained_targets(&mut cpu, 32);
        assert!(contained.is_empty(), "calls {calls}: {contained:?}");
        // All the regions are chained.
        let stats = cpu.jit_stats();
        assert!(
            stats.native_executions < 1200 || verify_enabled(),
            "calls {calls}: {stats:?}"
        );
    }
}

#[test]
fn both_copies_of_a_loop_report_the_targets_that_leave_it() {
    for calls in [false, true] {
        let program = table_loop(1, 2, calls, 0x300);
        let mut native = hart(&program, |cpu| {
            prepare_table(cpu, [0]);
            cpu.set_x(5, u64::MAX);
        });
        native.run_user_jit(1000);
        assert_eq!(contained_targets(&mut native, 2), [0], "calls {calls}");
        write_table(&mut native, [1]);
        // The interpreter does not reach the jump again, so only native code
        // can observe its new target.
        native.run_user_jit(1 << 12);
        let targets = native.jit.executed.jump_targets(CODE + TABLE_JUMP);
        let expected = [TARGETS, TARGETS + 8].map(|offset| CODE + offset);
        assert!(
            targets == expected || verify_enabled(),
            "calls {calls}: {targets:x?}"
        );
    }
}

#[test]
fn a_jump_that_changes_its_targets_is_compiled_again() {
    for calls in [false, true] {
        let program = table_loop(1, 3, calls, 0x200);
        let prepare = |cpu: &mut RiscVCpu| {
            prepare_table(cpu, [2]);
            cpu.set_x(5, u64::MAX);
        };
        let mut native = hart(&program, prepare);
        let mut direct = hart(&program, prepare);
        native.run_user_jit(1000);
        direct.run(1000);
        assert_same(&native, &direct, 1000);
        assert_eq!(contained_targets(&mut native, 3), [2], "calls {calls}");

        // The region stays while it is not hot, with every target exact.
        for cpu in [&mut native, &mut direct] {
            write_table(cpu, [1]);
        }
        for budget in 0..40 {
            native.run_user_jit(budget);
            direct.run(budget);
            assert_same(&native, &direct, budget);
        }
        // The hart now stays in the region of the new target or of the code after
        // the call. Every return from native code is one observation.
        let entries = [TARGETS + 8, TABLE_JUMP + 4];
        let is_final = |cpu: &mut RiscVCpu| {
            entries.iter().any(|&entry| {
                region_at(cpu, entry).is_some_and(|region| {
                    region.is_complete()
                        && contains(region, TABLE_JUMP)
                        && contains(region, TARGETS + 8)
                })
            })
        };
        assert!(!is_final(&mut native), "calls {calls}");
        for _ in 0..2 * Region::HOT_SAMPLES {
            native.run_user_jit(1 << 14);
            direct.run(1 << 14);
        }
        assert_same(&native, &direct, 1 << 14);
        assert!(is_final(&mut native), "calls {calls}");
        // A region starts at most once at each of the instructions where a call
        // of `run_user_jit` can end, and is compiled at most twice there.
        for _ in 0..16 * Region::HOT_SAMPLES {
            native.run_user_jit(1 << 14);
        }
        let compilations = native.jit_stats().compilations;
        let limit = 2 * program.len() as u64;
        assert!(compilations <= limit, "calls {calls}: {compilations}");
    }
}

#[test]
fn a_hot_region_is_compiled_again_with_its_procedures() {
    const WARM: u64 = 5000;
    for budget in (0..200).step_by(7) {
        let program = call_loop(40, 1000 + budget as i32);
        let prepare = prepare_loop(&program, u64::MAX);
        let mut native = hart(&program, &prepare);
        native.run_user_jit(WARM);
        let context = native.fetch_context();
        // The hart enters the loop here and, after a return, at 8.
        let starts: Vec<_> = [0, 8]
            .into_iter()
            .filter(|offset| native.jit.chained(CODE + offset, context).is_some())
            .collect();
        for &start in &starts {
            assert!(!contains(region_at(&mut native, start).unwrap(), PROCEDURE));
            let region = native.jit.chained(CODE + start, context).unwrap();
            for _ in 0..Region::HOT_SAMPLES {
                // SAFETY: The cache owns the region, and a sample keeps it.
                native.sample_region(unsafe { &*region }, u64::MAX / 2, false);
            }
            assert!(region_at(&mut native, start).is_none());
        }
        native.run_user_jit(budget);
        let mut direct = hart(&program, &prepare);
        direct.run(WARM + budget);
        assert_same(&native, &direct, budget);

        native.run_user_jit(WARM);
        let replaced = starts.iter().any(|&start| {
            let region = region_at(&mut native, start);
            region.is_some_and(|region| contains(region, PROCEDURE))
        });
        assert!(replaced, "budget {budget}, entries {starts:?}");
    }
}

/// The budget ends in every block of the loop. A region that started there
/// would have the loop with two entries.
#[test]
fn regions_start_at_the_head_of_a_loop() {
    const BLOCKS: usize = 8;
    let mut program = vec![jalr(0, 10, 0)];
    for n in 0..BLOCKS {
        // The branch leaves the loop.
        let distance = 4 * (3 * (BLOCKS - n) as i32 + 1);
        program.extend([addi(6, 6, n as i32), addi(7, 6, 0x111), beq(5, 0, distance)]);
    }
    program.extend([addi(5, 5, -1), jal(0, -4 * (3 * BLOCKS as i32 + 1)), ECALL]);
    let prepare = |cpu: &mut RiscVCpu| {
        cpu.set_x(5, u64::MAX);
        cpu.set_x(10, CODE + 4);
    };
    let mut native = hart(&program, prepare);
    let mut direct = hart(&program, prepare);
    for budget in 0..4000 {
        native.run_user_jit(100 + budget % 26);
        direct.run(100 + budget % 26);
    }
    assert_same(&native, &direct, 0);
    for block in 0..BLOCKS as u64 {
        let region = region_at(&mut native, 4 + 12 * block);
        assert_eq!(region.is_some(), block == 0, "block {block}");
    }
    let stats = native.jit_stats();
    assert!(stats.compilations <= 3, "{stats:?}");
}

/// Calls of [`wait_and_call`].
const CALLS: usize = 4;

/// Repeats a loop with `passes` passes, and then parts of `PART` instructions
/// that each end with a call. All of it is larger than [`Limits::REGION`] but
/// not than a joined region.
fn wait_and_call(passes: i32) -> Vec<u32> {
    const PART: usize = 100;
    const PROCEDURE: usize = 36;
    let calls = 3 + CALLS * PART;
    let mut program = vec![addi(28, 0, passes), addi(28, 28, -1), bne(28, 0, -4)];
    for n in 0..CALLS {
        program.extend((1..PART).map(|step| addi(7, 7, step as i32)));
        let procedure = calls + 3 + n * PROCEDURE;
        program.push(jal(RA, 4 * (procedure - program.len()) as i32));
    }
    program.extend([addi(5, 5, -1), bne(5, 0, -4 * (calls as i32 + 1)), ECALL]);
    for n in 0..CALLS {
        program.extend((1..PROCEDURE).map(|step| addi(6, 6, (n + step) as i32)));
        program.push(jalr(0, RA, 0));
    }
    assert!((Limits::REGION.instructions..Limits::JOINED_INSTRUCTIONS).contains(&program.len()));
    program
}

#[test]
fn only_a_hot_region_that_is_left_often_becomes_larger() {
    for (passes, joined) in [(1, true), (2000, false)] {
        let program = wait_and_call(passes);
        let mut native = hart(&program, prepare_loop(&program, u64::MAX));
        // Every burst is one observation. The code after each call is a region
        // of its own at first.
        let budget = 2 * CALLS as u64 * u64::from(Region::HOT_SAMPLES) * CHAINED_BURST;
        native.run_user_jit(budget);
        let mut largest = None;
        for offset in (0..4 * program.len() as u64).step_by(4) {
            let region = region_at(&mut native, offset);
            if let Some(region) = region.filter(|region| region.is_complete()) {
                let distinct: BTreeSet<_> = region.code.instructions().collect();
                largest = largest.max(Some(distinct.len()));
            }
        }
        // A verified region runs alone, so none is left often.
        let is_joined = largest.is_some_and(|size| size > Limits::REGION.instructions);
        assert!(
            is_joined == joined || verify_enabled(),
            "{passes} passes: {largest:?}"
        );
        assert!(largest.is_some(), "{passes} passes");
        let mut direct = hart(&program, prepare_loop(&program, u64::MAX));
        direct.run(budget);
        assert_same(&native, &direct, budget);
    }
}
