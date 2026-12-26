//! What a region contains: code that already has a large region of its own is
//! branched to and not copied, except where a loop would be cut in two.

use super::*;
use crate::aarch64::jit::graph::LARGEST_COPY;

/// `bl` from `CODE + 4` to `TARGET`
const BL_TARGET: u32 = 0x9400_0000 | ((TARGET - CODE - 4) / 4) as u32;
/// `b` from `CODE + 4` to `TARGET`
const B_TARGET: u32 = BL_TARGET & !(1 << 31);

/// Compiles the code at `pc` and returns whether the region contains `address`.
#[track_caller]
fn region_contains(cpu: &mut AArch64Cpu, pc: u64, address: u64) -> bool {
    cpu.set_pc(pc);
    compile_here(cpu);
    let region = &cpu.jit.multi_cache[&(pc, cpu.jit_mode_tag())];
    let mut ranges = region.block_ranges.iter();
    ranges.any(|&(start, end)| (start..end).contains(&address))
}

/// Writes `length` instructions at `TARGET` that add to `x0` and return.
fn write_callee(cpu: &mut AArch64Cpu, length: u64) {
    for index in 0..length {
        let word = if index == length - 1 { RET } else { ADD_X0_1 };
        cpu.memory
            .write_u32(PHYSICAL + TARGET + 4 * index, word)
            .unwrap();
    }
}

#[test]
fn code_with_a_large_region_is_not_copied_into_its_callers() {
    // The caller returns to `CODE + 8`, where both programs end.
    for (name, branch) in [("bl", BL_TARGET), ("b", B_TARGET)] {
        let program = [ADD_X0_1, branch];
        for (length, copied) in [(LARGEST_COPY, true), (LARGEST_COPY + 1, false)] {
            let context = format!("{name}, {length} instructions");
            let configure = |cpu: &mut AArch64Cpu| {
                write_callee(cpu, length);
                cpu.set_x(30, CODE + 8);
            };

            // Without a region of its own the callee belongs to the caller.
            let mut cpu = Setup::at(1).cpu(&program, true);
            configure(&mut cpu);
            assert!(region_contains(&mut cpu, CODE, TARGET), "{context}: alone");

            let mut cpu = Setup::at(1).cpu(&program, true);
            configure(&mut cpu);
            assert!(region_contains(&mut cpu, TARGET, TARGET), "{context}");
            let contained = region_contains(&mut cpu, CODE, TARGET);
            assert_eq!(contained, copied, "{context}: after its callee");

            let cpu = compare(&context, Setup::at(1), &program, |cpu| {
                configure(cpu);
                if !cpu.execution.disabled {
                    region_contains(cpu, TARGET, TARGET);
                    cpu.set_pc(CODE);
                }
            });
            assert_eq!(cpu.get_x(0), length, "{context}: result");
            assert_eq!(native_instructions(&cpu), length + 2, "{context}: native");
        }
    }
}

/// A part of `format_decode` in the Linux kernel, for which there was no native
/// code.
#[test]
fn accesses_through_a_selected_copy_of_a_pointer_have_a_region() {
    let program = [
        0xaa00_03ec, // mov x12, x0
        0x3840_1d8d, // ldrb w13, [x12, #1]!
        0x6b0d_017f, // cmp w11, w13
        0x1a8a_012a, // csel w10, w9, w10, eq
        0x9a80_0180, // csel x0, x12, x0, eq
        0x3840_1c09, // ldrb w9, [x0, #1]!
    ];
    for equal in [0, 1] {
        let context = format!("equal {equal}");
        let cpu = compare(&context, Setup::at(1), &program, |cpu| {
            cpu.set_x(0, OTHER_DATA + 8);
            cpu.set_x(9, 0x1234);
            cpu.set_x(10, 0x5678);
            cpu.set_x(11, 0x77 ^ equal);
            let string = PHYSICAL + OTHER_DATA + 8;
            cpu.memory.write_u32(string, 0x7700).unwrap();
        });
        assert_eq!(native_instructions(&cpu), 6, "{context}: native");
    }
}

/// The head of a loop often has a region from the first time through it. The
/// region of the code that branches back to it contains the complete loop.
#[test]
fn a_loop_stays_in_one_region() {
    let length = LARGEST_COPY as usize + 8;
    let mut program = vec![ADD_X0_1; length];
    program.push(0xf100_0463); // subs x3, x3, #1
    let distance = program.len() as u32;
    program.push(0x5400_0001 | (distance.wrapping_neg() & 0x7_ffff) << 5); // b.ne CODE
    let latch = CODE + 4 * length as u64;

    let mut cpu = Setup::at(1).cpu(&program, true);
    assert!(region_contains(&mut cpu, CODE, latch), "head");
    assert!(region_contains(&mut cpu, latch, CODE), "latch");

    let cpu = compare("loop", Setup::at(1), &program, |cpu| cpu.set_x(3, 20));
    assert_eq!(cpu.get_x(0), 20 * length as u64, "result");
}

/// A region that starts with code that the interpreter has executed contains
/// only the paths that were taken. The others get a region when they are hot.
#[test]
fn a_region_leaves_out_the_paths_that_were_not_taken() {
    let program = [
        0xb400_0083, // cbz x3, CODE + 0x10
        0x9400_0000 | ((TARGET - CODE - 4) / 4) as u32,
        ADD_X0_1,
        0x1400_0003, // b CODE + 0x18
        ADD_X0_16,   // CODE + 0x10
        ADD_X0_16,
        NOP,
    ];
    let stop = CODE + 4 * program.len() as u64;
    let taken = [CODE, CODE + 4, TARGET, CODE + 8, CODE + 0xc];
    let not_taken = [CODE + 0x10, CODE + 0x14];
    let run = |cpu: &mut AArch64Cpu, selector: u64| {
        cpu.set_pc(CODE);
        cpu.set_x(0, 0);
        cpu.set_x(3, selector);
        cpu.jit.next_entry = NextEntry::At(CODE);
        while cpu.get_pc() != stop {
            cpu.step_system_accelerated(256).0.unwrap();
            assert!(!took_exception(cpu));
        }
        cpu.get_x(0)
    };
    let has_region = |cpu: &AArch64Cpu, pc: u64| {
        let mode = cpu.jit_mode_tag();
        cpu.jit.multi_cache.contains_key(&(pc, mode))
    };
    let contents = |cpu: &mut AArch64Cpu, pcs: &[u64]| -> Vec<bool> {
        pcs.iter()
            .map(|&pc| region_contains(cpu, CODE, pc))
            .collect()
    };

    let mut cpu = Setup::at(1).cpu(&program, true);
    while !has_region(&cpu, CODE) {
        assert_eq!(run(&mut cpu, 1), 2);
    }
    assert_eq!(contents(&mut cpu, &taken), [true; 5]);
    assert_eq!(contents(&mut cpu, &not_taken), [false; 2]);
    while !has_region(&cpu, CODE + 0x10) {
        assert_eq!(run(&mut cpu, 0), 32);
    }
    let native = native_instructions(&cpu);
    assert_eq!(run(&mut cpu, 0), 32);
    assert_eq!(run(&mut cpu, 1), 2);
    assert_eq!(native_instructions(&cpu) - native, 4 + 7);

    // Nothing is known about code that was not interpreted.
    let mut cpu = Setup::at(1).cpu(&program, true);
    assert_eq!(contents(&mut cpu, &taken), [true; 5]);
    assert_eq!(contents(&mut cpu, &not_taken), [true; 2]);
}
