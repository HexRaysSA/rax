//! [`VCpu::run`] with native regions against the interpreter.

use super::*;
use crate::aarch32::jit::{RegionJit, RegionStats};
use rax_core::guest::Aarch32Isa;

pub(super) const RAM_SIZE: usize = 0x2_0000;
pub(super) const FIRST_LEVEL: u32 = 0x4000;
pub(super) const SECOND_LEVEL: u32 = 0x8000;
/// A small page with AP[2:0] = 0b011: read and write in every mode.
pub(super) const SMALL_PAGE: u32 = 0x32;
/// AP[2:0] = 0b111: read only in every mode.
pub(super) const READ_ONLY_PAGE: u32 = 0x232;

pub(super) fn memory(program: &[u32]) -> Arc<GuestMemoryMmap> {
    let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), RAM_SIZE)]).unwrap());
    write_words(&mem, CODE as u32, program);
    mem
}

pub(super) fn write_words(mem: &GuestMemoryMmap, address: u32, words: &[u32]) {
    for (word, address) in words.iter().zip((address..).step_by(4)) {
        mem.write_slice(&word.to_le_bytes(), GuestAddress(u64::from(address)))
            .unwrap();
    }
}

/// Tables that map all RAM pages to themselves, with 1 MiB of address space.
pub(super) fn write_tables(mem: &GuestMemoryMmap) {
    write_words(mem, FIRST_LEVEL, &[SECOND_LEVEL | 0b01]);
    let pages: Vec<u32> = (0..RAM_SIZE as u32)
        .step_by(0x1000)
        .map(|page| page | SMALL_PAGE)
        .collect();
    write_words(mem, SECOND_LEVEL, &pages);
}

/// The result of a run with everything the guest can observe.
#[derive(Debug, PartialEq)]
struct Outcome {
    exit: String,
    context: Vec<u8>,
    instructions: u64,
    memory: Vec<u8>,
}

/// Runs the same program natively and in the interpreter.
pub(super) fn compare(
    isa: Option<Aarch32Isa>,
    program: &[u32],
    prepare: impl Fn(&GuestMemoryMmap, &mut Aarch32CpuState),
) -> (Aarch32Vcpu, Arc<GuestMemoryMmap>) {
    let run = |native: bool, verify: bool| {
        let mem = memory(program);
        let mut vcpu = Aarch32Vcpu::new(0, mem.clone());
        if let Some(isa) = isa {
            vcpu.configure_isa(isa);
        }
        vcpu.set_jit_enabled(native);
        if verify {
            vcpu.native.verify();
        }
        let mut st = state(&vcpu);
        st.regs.pc = CODE as u32;
        prepare(&mem, &mut st);
        vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
        let exit = format!("{:?}", vcpu.run());
        let mut bytes = vec![0; RAM_SIZE];
        mem.read_slice(&mut bytes, GuestAddress(0)).unwrap();
        let outcome = Outcome {
            exit,
            context: vcpu.save_context().unwrap(),
            instructions: vcpu.instruction_count(),
            memory: bytes,
        };
        (outcome, vcpu, mem)
    };
    let (expected, interpreted, _) = run(false, false);
    let (verified, _, _) = run(true, true);
    assert!(verified == expected, "the trial runs changed something");
    let (actual, vcpu, mem) = run(true, false);
    assert_eq!(actual.exit, expected.exit);
    assert_eq!(actual.instructions, expected.instructions);
    let registers = |vcpu: &Aarch32Vcpu| format!("{:x?}", state(vcpu).regs);
    assert_eq!(registers(&vcpu), registers(&interpreted));
    assert!(actual.context == expected.context, "the CPU state differs");
    assert!(actual.memory == expected.memory, "the memory differs");
    (vcpu, mem)
}

pub(super) fn assert_mostly_native(vcpu: &Aarch32Vcpu) {
    let native = vcpu.jit_hits();
    let all = vcpu.instruction_count();
    if RegionJit::supported() {
        assert!(native * 10 > all * 9, "{native} of {all} ran natively");
    }
}

#[test]
fn translated_loops_follow_a_remapped_page() {
    let program = [
        0xee02_0f10, // mcr p15, 0, r0, c2, c0, 0
        0xee03_1f10, // mcr p15, 0, r1, c3, c0, 0
        0xee01_2f10, // mcr p15, 0, r2, c1, c0, 0
        0xe3a0_4801, // mov r4, #0x10000
        0xe3a0_5a12, // mov r5, #0x12000
        0xe3a0_6b01, // mov r6, #0x400
        0xe494_7004, // ldr r7, [r4], #4
        0xe087_7006, // add r7, r7, r6
        0xe485_7004, // str r7, [r5], #4
        0xe545_6001, // strb r6, [r5, #-1]
        0xe256_6001, // subs r6, r6, #1
        0x1aff_fff9, // bne to the ldr
        0xe589_a000, // str r10, [r9]
        0xee08_0f17, // mcr p15, 0, r0, c8, c7, 0
        0xe3a0_5a12, // mov r5, #0x12000
        0xe3a0_6c01, // mov r6, #0x100
        0xe595_7000, // ldr r7, [r5]
        0xe287_7003, // add r7, r7, #3
        0xe485_7004, // str r7, [r5], #4
        0xe256_6001, // subs r6, r6, #1
        0x1aff_fffa, // bne to the ldr
        WFI,
    ];
    let (vcpu, mem) = compare(None, &program, |mem, st| {
        write_tables(mem);
        write_words(mem, 0x1_6000, &[7; 0x100]);
        st.regs.r[0] = FIRST_LEVEL;
        st.regs.r[1] = 1;
        st.regs.r[2] = st.sregs.sctlr | 1;
        st.regs.r[9] = SECOND_LEVEL + 0x12 * 4;
        st.regs.r[10] = 0x1_6000 | SMALL_PAGE;
    });
    assert_mostly_native(&vcpu);
    let word: u32 = mem.read_obj(GuestAddress(0x1_60fc)).unwrap();
    assert_eq!(word, 10, "the loop after the change writes the new page");
}

#[test]
fn trial_runs_check_most_native_instructions() {
    let program = [
        0xe490_2004, // ldr r2, [r0], #4
        0xe082_2003, // add r2, r2, r3
        0xe481_2004, // str r2, [r1], #4
        0xe254_4001, // subs r4, r4, #1
        0x1aff_fffa, // bne to the ldr
        WFI,
    ];
    let mem = memory(&program);
    let mut vcpu = Aarch32Vcpu::new(0, mem);
    vcpu.set_jit_enabled(true);
    vcpu.native.verify();
    let mut st = state(&vcpu);
    st.regs.pc = CODE as u32;
    st.regs.r[..5].copy_from_slice(&[0x1_0000, 0x1_8000, 0, 5, 1000]);
    vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
    assert!(matches!(vcpu.run(), Ok(VcpuExit::Hlt)));
    assert_eq!(vcpu.instruction_count(), 5001);
    if RegionJit::supported() {
        let verified = vcpu.native.stats().verified_instructions;
        assert!(verified > 4900, "{verified} instructions compared");
    }
}

#[test]
fn trial_runs_see_a_store_at_the_other_address_of_its_page() {
    let program = [
        0xe580_4000, // str r4, [r0]
        0xe591_2000, // ldr r2, [r1]
        0xe083_3002, // add r3, r3, r2
        0xe581_3000, // str r3, [r1]
        0xe254_4001, // subs r4, r4, #1
        0x1aff_fff9, // bne to the first str
        WFI,
    ];
    let (vcpu, _) = compare(None, &program, |mem, st| {
        write_tables(mem);
        write_words(mem, SECOND_LEVEL + 0x13 * 4, &[0x1_2000 | SMALL_PAGE]);
        st.sregs.ttbr0 = FIRST_LEVEL;
        st.sregs.dacr = 1;
        st.sregs.sctlr |= 1;
        st.regs.r[..5].copy_from_slice(&[0x1_2000, 0x1_3000, 0, 0, 1000]);
    });
    assert_eq!(state(&vcpu).regs.r[3], 1000 * 1001 / 2);
}

#[test]
fn faults_in_a_hot_loop_are_precise() {
    let program = [
        0xee02_0f10, // mcr p15, 0, r0, c2, c0, 0
        0xee03_1f10, // mcr p15, 0, r1, c3, c0, 0
        0xee01_2f10, // mcr p15, 0, r2, c1, c0, 0
        0xe8a5_000f, // stm r5!, {r0, r1, r2, r3}
        0xe283_3001, // add r3, r3, #1
        0xeaff_fffc, // b to the stm
    ];
    for (descriptor, first, last) in [
        (0, 0x1_2000, 0x1_4000),
        (READ_ONLY_PAGE | 0x1_4000, 0x1_2008, 0x1_3ff8),
    ] {
        let (vcpu, _) = compare(None, &program, |mem, st| {
            write_tables(mem);
            write_words(mem, SECOND_LEVEL + 0x14 * 4, &[descriptor]);
            st.regs.r[0] = FIRST_LEVEL;
            st.regs.r[1] = 1;
            st.regs.r[2] = st.sregs.sctlr | 1;
            st.regs.r[5] = first;
        });
        assert_eq!(vcpu.current_pc(), CODE + 12);
        assert_eq!(state(&vcpu).regs.r[5], last);
        if RegionJit::supported() {
            assert!(vcpu.jit_hits() > 1000);
        }
    }
}

#[test]
fn user_code_and_its_supervisor_calls_match() {
    let program = [
        SVC_0,       // svc #0
        0xe081_100c, // add r1, r1, r12
        0xe250_0001, // subs r0, r0, #1
        0x1aff_fffb, // bne to the svc
        WFI,
    ];
    let handler = [
        0xe28c_c001, // add r12, r12, #1
        0xe1b0_f00e, // movs pc, lr
    ];
    let (vcpu, _) = compare(None, &program, |mem, st| {
        write_words(mem, 8, &handler);
        st.regs.cpsr = USER_MODE;
        st.regs.r[0] = 1000;
    });
    assert_eq!(state(&vcpu).regs.r[1], 1000 * 1001 / 2);
}

#[test]
fn guest_and_embedder_changes_of_code_take_effect() {
    let program = [
        0xe593_1000, // ldr r1, [r3]
        0xe281_1001, // add r1, r1, #1
        0xe583_1000, // str r1, [r3]
        0xee07_0f15, // mcr p15, 0, r0, c7, c5, 0
        0xf57f_f06f, // isb
        0xe12f_ff33, // blx r3
        0xe256_6001, // subs r6, r6, #1
        0x1aff_fff7, // bne to the ldr
        WFI,
        0xe280_0001, // add r0, r0, #1
        0xe12f_ff1e, // bx lr
    ];
    let function = CODE as u32 + 9 * 4;
    let (mut vcpu, mem) = compare(None, &program, |_, st| {
        st.regs.r[3] = function;
        st.regs.r[6] = 64;
    });
    let sum: u32 = (2..=65).sum();
    assert_eq!(state(&vcpu).regs.r[0], sum);

    // The embedder writes guest memory directly.
    write_words(&mem, CODE as u32, &[0xe3a0_1001, NOP, NOP]); // mov r1, #1
    write_words(&mem, function, &[0xe080_0001]); // add r0, r0, r1
    let mut st = state(&vcpu);
    st.regs.pc = CODE as u32;
    st.regs.r[6] = 100;
    vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
    vcpu.wake();
    assert!(matches!(vcpu.run(), Ok(VcpuExit::Hlt)));
    assert_eq!(state(&vcpu).regs.r[0], sum + 100);
}

/// Short batches are native if there is nothing to compare first.
#[test]
fn a_short_batch_goes_on_with_the_native_code_of_the_last_one() {
    if !RegionJit::supported() {
        return;
    }
    let mem = memory(&[
        0xe280_0001, // add r0, r0, #1
        0xe280_1001, // add r1, r0, #1
        0xe280_2001, // add r2, r0, #1
        0xeaff_fffb, // b to the start
    ]);
    let mut vcpu = Aarch32Vcpu::new(0, mem.clone());
    vcpu.set_jit_enabled(true);
    let mut st = state(&vcpu);
    st.regs.pc = CODE as u32;
    st.regs.r[0] = 0;
    vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
    let mut expected = 0;
    // Returns how many instructions were native. Each pass adds `increment`.
    let mut run = |continues: bool, budget: u64, increment: u32| {
        let before = vcpu.native.stats().native_instructions;
        let mut attempted = 0;
        let result = if continues {
            vcpu.continue_insns(budget, None, &mut attempted)
        } else {
            vcpu.step_insns(budget, None, &mut attempted)
        };
        assert!(matches!(result, Ok(None)));
        expected += budget as u32 / 4 * increment;
        assert_eq!(state(&vcpu).regs.r[0], expected, "{continues} {budget}");
        assert_eq!(vcpu.current_pc(), CODE);
        vcpu.native.stats().native_instructions - before
    };
    run(false, 4000, 1);
    for (continues, budget, is_native) in [(false, 12, false), (true, 12, true), (false, 24, true)]
    {
        let native: u64 = (0..50).map(|_| run(continues, budget, 1)).sum();
        assert_eq!(native != 0, is_native, "{continues} {budget}: {native}");
    }
    // The change before a batch without native code is not forgotten.
    write_words(&mem, CODE as u32, &[0xe280_0007]); // add r0, r0, #7
    run(false, 4, 7);
    run(true, 1000, 7);
}

/// Executes up to `budget` instructions with single steps, as
/// [`VCpu::step_insns`] and [`VCpu::set_stop_ranges`] describe.
fn single_steps(
    vcpu: &mut Aarch32Vcpu,
    budget: u64,
    until: Option<u64>,
    stops: &StopRanges,
) -> (String, Option<u64>) {
    for step in 0..budget {
        let pc = vcpu.current_pc();
        if until == Some(pc) || step != 0 && stops.contains(pc) {
            break;
        }
        let result = vcpu.step_insn();
        if !matches!(result, Ok(None)) {
            return (format!("{result:?}"), Some(pc));
        }
    }
    ("Ok(None)".into(), None)
}

#[test]
fn batches_stop_where_single_steps_do() {
    let program = [
        0xe3a0_6d40, // mov r6, #0x1000
        0xe494_7004, // loop: ldr r7, [r4], #4
        0xe207_70ff, // and r7, r7, #255
        0xe081_1007, // add r1, r1, r7
        0xe485_1004, // str r1, [r5], #4
        0xe315_0010, // tst r5, #16
        0x0a00_0000, // beq next
        0xe282_2001, // add r2, r2, #1
        0xe256_6001, // next: subs r6, r6, #1
        0x1aff_fff6, // bne loop
        0xe784_7007, // str r7, [r4, r7]
        WFI,
    ];
    let new_vcpu = |native: bool, end: u32| {
        let mem = memory(&program);
        let mut vcpu = Aarch32Vcpu::new(0, mem.clone());
        vcpu.set_jit_enabled(native);
        let mut st = state(&vcpu);
        st.regs.pc = CODE as u32;
        st.regs.r[4] = end - 0x4000;
        st.regs.r[5] = 0x1_0000;
        vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
        (vcpu, mem)
    };
    let next = CODE + 8 * 4;
    let skipped = CODE + 7 * 4;
    let plans: [&[(u64, Option<u64>)]; 5] = [
        &[(100_000, None)],
        &[(777, None), (12, None), (1, None), (4099, None), (0, None)],
        &[(5000, Some(CODE + 9 * 4)), (3000, None), (3, Some(next))],
        &[(9000, Some(skipped)), (9000, Some(next)), (900, None)],
        &[(20_000, Some(CODE + 11 * 4)), (900, Some(1 << 40))],
    ];
    let stops: [&[(u64, u64)]; 4] = [
        &[],
        &[(CODE + 4 * 4, CODE + 4 * 4)],
        &[(CODE + 4, CODE + 2 * 4), (next, CODE + 10 * 4)],
        &[(skipped, skipped), (0, CODE - 1)],
    ];
    let cases = stops
        .into_iter()
        .flat_map(|ranges| plans.into_iter().map(move |plan| (ranges, plan)));
    // The program ends with a wait, or with the first load above RAM.
    for end in [0x1_0000, RAM_SIZE as u32 + 0x800] {
        for (ranges, plan) in cases.clone() {
            let ranges = Arc::new(StopRanges::new(ranges.iter().copied()));
            let (mut batched, batched_mem) = new_vcpu(true, end);
            let (mut stepped, stepped_mem) = new_vcpu(false, end);
            assert!(batched.set_stop_ranges(&ranges));
            // Stops within the loop make the batches short.
            let batches = if ranges.is_empty() { 60 } else { 3000 };
            for (batch, &(budget, until)) in plan.iter().cycle().take(batches).enumerate() {
                if until.is_some_and(|until| until == stepped.current_pc()) {
                    assert!(matches!(batched.step_insn(), Ok(None)));
                    assert!(matches!(stepped.step_insn(), Ok(None)));
                }
                let mut attempted = 0;
                // Nothing changes between these batches, but it may stay unsaid.
                let actual = if batch % 3 != 0 {
                    batched.continue_insns(budget, until, &mut attempted)
                } else {
                    batched.step_insns(budget, until, &mut attempted)
                };
                let (expected, failed) = single_steps(&mut stepped, budget, until, &ranges);
                let step = format!("end {end:#x} budget {budget} until {until:x?} {ranges:x?}");
                assert_eq!(format!("{actual:?}"), expected, "{step}");
                assert_eq!(batched.current_pc(), stepped.current_pc(), "{step}");
                assert_eq!(
                    batched.instruction_count(),
                    stepped.instruction_count(),
                    "{step}"
                );
                let registers = |vcpu: &Aarch32Vcpu| format!("{:x?}", state(vcpu).regs);
                assert_eq!(registers(&batched), registers(&stepped), "{step}");
                if let Some(pc) = failed {
                    assert_eq!(attempted, pc, "{step}");
                    break;
                }
            }
            let bytes = |mem: &GuestMemoryMmap| {
                let mut bytes = vec![0; RAM_SIZE];
                mem.read_slice(&mut bytes, GuestAddress(0)).unwrap();
                bytes
            };
            assert!(bytes(&batched_mem) == bytes(&stepped_mem));
            if RegionJit::supported() {
                // Each new address to stop at removes the code there, which
                // has to become hot again.
                let least = if ranges.is_empty() { 1000 } else { 20 };
                let stats = batched.native.stats();
                let is_native = stats.native_instructions > least;
                assert!(is_native, "{ranges:x?} {plan:x?}: {stats:?}");
            }
        }
    }
}

#[test]
fn a_tightly_coupled_memory_hides_the_ram_behind_it() {
    let program = [
        0xee09_1f11, // mcr p15, 0, r1, c9, c1, 0
        0xee0d_2f10, // mcr p15, 0, r2, c13, c0, 0
        0xe494_7004, // ldr r7, [r4], #4
        0xe087_7006, // add r7, r7, r6
        0xe485_7004, // str r7, [r5], #4
        0xe515_8004, // ldr r8, [r5, #-4]
        0xe089_9008, // add r9, r9, r8
        0xe256_6001, // subs r6, r6, #1
        0x1aff_fff8, // bne to the first ldr
        0xee07_0f90, // mcr p15, 0, r0, c7, c0, 4 (wait for interrupt)
    ];
    let (_, mem) = compare(Some(Aarch32Isa::V5TEJ), &program, |mem, st| {
        write_words(mem, 0x1_0000, &[0x55; 0x400]);
        // A 32 KiB DTCM at 0x10000 and FCSE process 0.
        st.regs.r[1] = 0x1_0001;
        st.regs.r[4] = 0x1_0ff0;
        st.regs.r[5] = 0x1_7f00;
        st.regs.r[6] = 0x200;
    });
    let hidden: u32 = mem.read_obj(GuestAddress(0x1_7f00)).unwrap();
    assert_eq!(hidden, 0, "stores inside the TCM do not reach RAM");
    let behind: u32 = mem.read_obj(GuestAddress(0x1_8000)).unwrap();
    assert_ne!(behind, 0, "stores after its end do");
}

#[test]
fn a_store_at_another_address_ends_a_native_reservation() {
    const ITERATIONS: u32 = 500;
    let program = [
        0xee02_0f10, // mcr p15, 0, r0, c2, c0, 0
        0xee03_1f10, // mcr p15, 0, r1, c3, c0, 0
        0xee01_2f10, // mcr p15, 0, r2, c1, c0, 0
        0xe198_0f9f, // loop: ldrex r0, [r8]
        0xe589_0000, // str r0, [r9]
        0xe188_1f90, // strex r1, r0, [r8]
        0xe085_5001, // add r5, r5, r1
        0xe198_0f9f, // ldrex r0, [r8]
        0xe58a_0000, // str r0, [r10]
        0xe280_0001, // add r0, r0, #1
        0xe188_1f90, // strex r1, r0, [r8]
        0xe086_6001, // add r6, r6, r1
        0xe1b8_2f9f, // ldrexd r2, r3, [r8]
        0xf57f_f01f, // clrex
        0xe1a8_1f92, // strexd r1, r2, r3, [r8]
        0xe087_7001, // add r7, r7, r1
        0xe10a_4090, // swp r4, r0, [r10]
        0xe25c_c001, // subs r12, r12, #1
        0x1aff_ffef, // bne loop
        WFI,
    ];
    let (vcpu, mem) = compare(None, &program, |mem, st| {
        write_tables(mem);
        // The page at 0x13000 is the RAM at 0x12000.
        write_words(mem, SECOND_LEVEL + 0x13 * 4, &[0x1_2000 | SMALL_PAGE]);
        st.regs.r[0] = FIRST_LEVEL;
        st.regs.r[1] = 1;
        st.regs.r[2] = st.sregs.sctlr | 1;
        st.regs.r[8] = 0x1_2000;
        st.regs.r[9] = 0x1_3000;
        st.regs.r[10] = 0x1_4000;
        st.regs.r[12] = ITERATIONS;
    });
    let registers = state(&vcpu).regs.r;
    // Only the store to the other page leaves the reservation.
    assert_eq!(registers[5..8], [ITERATIONS, 0, ITERATIONS]);
    let word: u32 = mem.read_obj(GuestAddress(0x1_2000)).unwrap();
    assert_eq!(word, ITERATIONS);
}

#[test]
fn exclusive_increments_of_two_cpus_are_not_lost() {
    const INCREMENTS: u32 = 20_000;
    let program = [
        0xe192_1f9f, // ldrex r1, [r2]
        0xe281_1001, // add r1, r1, #1
        0xe182_3f91, // strex r3, r1, [r2]
        0xe353_0000, // cmp r3, #0
        0x1aff_fffa, // bne to the ldrex
        0xe250_0001, // subs r0, r0, #1
        0x1aff_fff8, // bne to the ldrex
        WFI,
    ];
    let mem = memory(&program);
    let cpus: Vec<Aarch32Vcpu> = (0..2)
        .map(|id| {
            let mut vcpu = Aarch32Vcpu::new(id, mem.clone());
            let mut st = state(&vcpu);
            st.regs.pc = CODE as u32;
            st.regs.r[0] = INCREMENTS;
            st.regs.r[2] = DATA as u32;
            vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
            vcpu
        })
        .collect();
    std::thread::scope(|scope| {
        for mut vcpu in cpus {
            scope.spawn(move || assert!(matches!(vcpu.run(), Ok(VcpuExit::Hlt))));
        }
    });
    let count: u32 = mem.read_obj(GuestAddress(DATA)).unwrap();
    assert_eq!(count, 2 * INCREMENTS);
}

/// The CPUs increment the same word and doubleword, one with operations of the
/// host. The others access memory before each exclusive store, so the runtime
/// executes their exclusive accesses, and one stores beside the reserved bytes.
#[test]
fn exclusive_increments_in_the_runtime_and_in_native_code_are_not_lost() {
    const INCREMENTS: u32 = 5_000;
    const WORD: u32 = DATA as u32;
    const DOUBLEWORD: u32 = WORD + 8;
    const SCRATCH: u32 = 0x3000;
    const STORES: [u32; 2] = [
        0xe583_1000, // str r1, [r3]
        0xe583_6004, // str r6, [r3, #4]
    ];
    const MOVES: [u32; 2] = [
        0xe1a0_0001, // mov r0, r1
        0xe1a0_0006, // mov r0, r6
    ];
    let program = |[first, second]: [u32; 2]| {
        [
            0xe192_1f9f, // ldrex r1, [r2]
            first,
            0xe281_1001, // add r1, r1, #1
            0xe182_4f91, // strex r4, r1, [r2]
            0xe354_0000, // cmp r4, #0
            0x1aff_fff9, // bne to the ldrex
            0xe1b8_6f9f, // ldrexd r6, r7, [r8]
            second,
            0xe296_6001, // adds r6, r6, #1
            0xe2a7_7001, // adc r7, r7, #1
            0xe1a8_4f96, // strexd r4, r6, r7, [r8]
            0xe354_0000, // cmp r4, #0
            0x1aff_fff8, // bne to the ldrexd
            0xe255_5001, // subs r5, r5, #1
            0x1aff_fff0, // bne to the ldrex
            WFI,
        ]
    };
    let mem = memory(&[]);
    let settings = [
        (MOVES, SCRATCH),
        (STORES, SCRATCH + 0x10),
        (STORES, WORD + 0x800),
    ];
    let mut cpus: Vec<Aarch32Vcpu> = (0..)
        .zip(settings)
        .map(|(id, (body, scratch))| {
            let pc = 0x1_0000 + id * 0x1000;
            write_words(&mem, pc, &program(body));
            let mut vcpu = Aarch32Vcpu::new(id, mem.clone());
            let mut st = state(&vcpu);
            st.regs.pc = pc;
            st.regs.r[2] = WORD;
            st.regs.r[3] = scratch;
            st.regs.r[5] = INCREMENTS;
            st.regs.r[8] = DOUBLEWORD;
            vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
            vcpu
        })
        .collect();
    std::thread::scope(|scope| {
        for vcpu in &mut cpus {
            scope.spawn(move || assert!(matches!(vcpu.run(), Ok(VcpuExit::Hlt))));
        }
    });
    let total = cpus.len() as u32 * INCREMENTS;
    let counts: [u32; 4] = mem.read_obj(GuestAddress(DATA)).unwrap();
    assert_eq!(counts, [total, 0, total, total]);
    if RegionJit::supported() {
        for vcpu in &cpus[1..] {
            let stats = vcpu.native.stats();
            // Two loads and two stores in each pass after the first ones. With
            // `RAX_JIT_VERIFY`, the interpreter runs them.
            let calls = stats.system + stats.callouts;
            assert!(calls > 3 * u64::from(INCREMENTS), "{stats:?}");
        }
    }
}

/// Counts in the word at r2 up to r0.
const COUNT: [u32; 6] = [
    0xe592_1000, // ldr r1, [r2]
    0xe281_1001, // add r1, r1, #1
    0xe582_1000, // str r1, [r2]
    0xe151_0000, // cmp r1, r0
    0x1aff_fffa, // bne to the ldr
    WFI,
];

#[test]
fn stores_to_shared_memory_are_native_and_end_reservations() {
    const ROUNDS: u32 = 20_000;
    let mem = memory(&COUNT);
    let mut vcpu = Aarch32Vcpu::new(0, mem.clone());
    let other = MemoryDomain::for_memory(&mem).register();
    for round in 1..=3u32 {
        // Both addresses are in the page of the stores.
        let is_apart = round == 2;
        let address = if is_apart { DATA + 0x800 } else { DATA };
        other.read_exclusive(&mem, address, 4).unwrap();
        let before = vcpu.native.stats();
        let mut st = state(&vcpu);
        st.regs.pc = CODE as u32;
        st.regs.r[0] = round * ROUNDS;
        st.regs.r[2] = DATA as u32;
        vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
        vcpu.wake();
        assert!(matches!(vcpu.run(), Ok(VcpuExit::Hlt)));
        let count: u32 = mem.read_obj(GuestAddress(DATA)).unwrap();
        assert_eq!(count, round * ROUNDS);
        let is_stored = other.write_exclusive(&mem, address, &[0; 4]).unwrap();
        assert_eq!(is_stored, is_apart, "round {round}");
        // Stores to a page with a reservation are reported while it lasts.
        if RegionJit::supported() && !is_apart {
            let calls = |stats: RegionStats| stats.callouts + stats.system;
            let calls = calls(vcpu.native.stats()) - calls(before);
            assert!(calls < 1000, "{calls} calls in round {round}");
        }
    }
}

#[test]
fn a_cpu_with_translations_in_shared_memory_follows_the_tables() {
    let program = [
        0xe592_1000, // ldr r1, [r2]
        0xe281_1001, // add r1, r1, #1
        0xe582_1000, // str r1, [r2]
        0xe593_4000, // ldr r4, [r3]
        0xe354_0000, // cmp r4, #0
        0x0aff_fff9, // beq to the first ldr
        WFI,
    ];
    let mem = memory(&program);
    write_tables(&mem);
    write_words(&mem, 0x1_6000, &[1]);
    let mut vcpu = Aarch32Vcpu::new(0, mem.clone());
    let other = MemoryDomain::for_memory(&mem).register();
    let enable = [
        0xee01_2f10, // mcr p15, 0, r2, c1, c0, 0
        0xe3a0_2a10, // mov r2, #0x10000
        WFI,
    ];
    write_words(&mem, 0x1_0000, &enable);
    let mut st = state(&vcpu);
    st.sregs.ttbr0 = FIRST_LEVEL;
    st.sregs.dacr = 1;
    st.regs.pc = 0x1_0000;
    st.regs.r[2] = st.sregs.sctlr | 1;
    st.regs.r[3] = 0x1_2000;
    vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
    // The MMU is off when this batch starts, and all of it is executed.
    let mut attempted = 0;
    assert!(matches!(
        vcpu.step_insns(100, None, &mut attempted),
        Ok(Some(VcpuExit::Hlt))
    ));
    assert_eq!(attempted, 0x1_0008);
    let mut st = state(&vcpu);
    st.regs.pc = CODE as u32;
    st.regs.r[2] = DATA as u32;
    vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
    vcpu.wake();

    std::thread::scope(|scope| {
        let cpu = scope.spawn(|| vcpu.step_insns(50_000_000, None, &mut attempted));
        while mem.read_obj::<u32>(GuestAddress(DATA)).unwrap() < 1000 && !cpu.is_finished() {
            std::thread::yield_now();
        }
        let descriptor: u32 = 0x1_6000 | SMALL_PAGE;
        let entry = u64::from(SECOND_LEVEL + 0x12 * 4);
        other.write(&mem, entry, &descriptor.to_le_bytes()).unwrap();
        other.end_translations();
        let result = cpu.join().unwrap();
        assert!(matches!(result, Ok(Some(VcpuExit::Hlt))), "{result:?}");
    });
    assert_mostly_native(&vcpu);
}

/// One CPU maps a page to one of two pages in turn, after it has written the
/// round into the new one, as data and as the operand of an instruction.
/// The other CPU must not see an older round than the last one completed.
#[test]
fn a_tlb_invalidation_of_one_cpu_reaches_the_other() {
    const ROUNDS: u32 = 2000;
    const MAPPED: u32 = 0x1_3000;
    const PAGES: [u32; 2] = [0x1_6000, 0x1_7000];
    const COMPLETED: u32 = 0x1_2000;
    const WRITER: [u32; 19] = [
        0xe588_0000, // loop: str r0, [r8]
        0xe180_2007, // orr r2, r0, r7
        0xe588_2010, // str r2, [r8, #16]
        0xf57f_f04f, // dsb
        0xee07_0f11, // mcr p15, 0, r0, c7, c1, 0 (ICIALLUIS)
        0xf57f_f04f, // dsb
        0xe188_3005, // orr r3, r8, r5
        0xe58a_3000, // str r3, [r10]
        0xf57f_f04f, // dsb
        0xee08_bf33, // mcr p15, 0, r11, c8, c3, 1 (TLBIMVAIS)
        0xf57f_f04f, // dsb
        0xe58c_0000, // str r0, [r12]
        0xe1a0_3008, // mov r3, r8
        0xe1a0_8009, // mov r8, r9
        0xe1a0_9003, // mov r9, r3
        0xe280_0001, // add r0, r0, #1
        0xe150_0006, // cmp r0, r6
        0x9aff_ffed, // bls loop
        WFI,
    ];
    const READER: [u32; 12] = [
        0xe59c_1000, // loop: ldr r1, [r12]
        0xf57f_f05f, // dmb
        0xf57f_f06f, // isb
        0xe59b_2000, // ldr r2, [r11]
        0xe152_0001, // cmp r2, r1
        0x3284_4001, // addlo r4, r4, #1
        0xe12f_ff33, // blx r3
        0xe150_0001, // cmp r0, r1
        0x3284_4001, // addlo r4, r4, #1
        0xe151_0006, // cmp r1, r6
        0x3aff_fff4, // blo loop
        WFI,
    ];
    const MOVW_R0: u32 = 0xe300_0000;
    const BX_LR: u32 = 0xe12f_ff1e;

    let mem = memory(&WRITER);
    write_words(&mem, DATA as u32, &READER);
    write_tables(&mem);
    for page in PAGES {
        write_words(&mem, page + 16, &[MOVW_R0, BX_LR]);
    }
    let entry = SECOND_LEVEL + (MAPPED >> 12) * 4;
    write_words(&mem, entry, &[PAGES[1] | SMALL_PAGE]);

    let mut writer = Aarch32Vcpu::new(0, mem.clone());
    let mut reader = Aarch32Vcpu::new(1, mem.clone());
    for (vcpu, pc) in [(&mut writer, CODE), (&mut reader, DATA)] {
        let mut st = state(vcpu);
        st.sregs.ttbr0 = FIRST_LEVEL;
        st.sregs.dacr = 1;
        st.sregs.sctlr |= 1;
        st.regs.pc = pc as u32;
        st.regs.r[0] = 1;
        st.regs.r[3] = MAPPED + 16;
        st.regs.r[5] = SMALL_PAGE;
        st.regs.r[6] = ROUNDS;
        st.regs.r[7] = MOVW_R0;
        st.regs.r[8] = PAGES[0];
        st.regs.r[9] = PAGES[1];
        st.regs.r[10] = entry;
        st.regs.r[11] = MAPPED;
        st.regs.r[12] = COMPLETED;
        vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
    }
    std::thread::scope(|scope| {
        for vcpu in [&mut writer, &mut reader] {
            scope.spawn(move || assert!(matches!(vcpu.run(), Ok(VcpuExit::Hlt))));
        }
    });
    let completed: u32 = mem.read_obj(GuestAddress(u64::from(COMPLETED))).unwrap();
    assert_eq!(completed, ROUNDS);
    assert_eq!(state(&reader).regs.r[4], 0, "the reader used old pages");
    if RegionJit::supported() {
        let native = reader.jit_hits();
        let all = reader.instruction_count();
        assert!(native * 4 > all, "{native} of {all} ran natively");
    }
}
