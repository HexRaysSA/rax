//! Regions that branch to each other in native code: what they keep, and what
//! makes them return to the runtime.
//!
//! Every program also runs in the interpreter and has to end in the same state.

use super::*;
use rax_core::sync::kick::{VcpuKick, kick_bits};
use rax_model_arm::common::cpu::CpuExit;
use rax_model_arm::common::memory::{MemResult, MmioHandler};
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::abi::aarch64::jump_table::A64_JUMP_TABLE_SIZE;

const RET_X7: u32 = 0xd65f_00e0;
const BR_X6: u32 = 0xd61f_00c0;
const ADD_X0_X0: u32 = 0x8b00_0000;
const SUBS_X3_1: u32 = 0xf100_0463;
const DSB_ISH: u32 = 0xd503_3b9f;
const ISB: u32 = 0xd503_3fdf;
const TLBI_VMALLE1IS: u32 = 0xd508_831f;
const BTI_C: u32 = 0xd503_245f;
const BTI_J: u32 = 0xd503_249f;

/// Rounds of the loops, enough for every region to be entered and linked.
const ROUNDS: u64 = 60;
/// The round, counted down in `x3`, in which a program changes something.
const CHANGE: u64 = 20;
/// `cmp x3, #CHANGE`
const CMP_X3_CHANGE: u32 = 0xf100_007f | (CHANGE as u32) << 10;

/// `b.ne` from instruction `from` to instruction `to` of a program.
fn b_ne(from: usize, to: usize) -> u32 {
    let distance = to as i32 - from as i32;
    0x5400_0001 | (distance as u32 & 0x7_ffff) << 5
}

/// `program` in a loop that runs `ROUNDS` times.
fn repeated(program: &[u32]) -> Vec<u32> {
    let mut repeated = program.to_vec();
    repeated.push(SUBS_X3_1);
    repeated.push(b_ne(repeated.len(), 0));
    repeated
}

fn write_code(cpu: &mut AArch64Cpu, page: u64, code: &[u32]) {
    for (index, &word) in code.iter().enumerate() {
        let address = PHYSICAL + page + 4 * index as u64;
        cpu.memory.write_u32(address, word).unwrap();
    }
}

fn hops(cpu: &AArch64Cpu) -> u64 {
    cpu.jit.stats.as_ref().unwrap().hops
}

/// Runs `program` again on a CPU that has compiled all of it. Returns how often
/// the runtime entered a region.
#[track_caller]
fn hops_when_warm(cpu: &mut AArch64Cpu, program: &[u32], context: &str) -> u64 {
    let before = hops(cpu);
    let stop = CODE + 4 * program.len() as u64;
    cpu.set_x(3, ROUNDS);
    cpu.set_pc(CODE);
    run_until(cpu, stop, context);
    hops(cpu) - before
}

#[test]
fn calls_and_returns_between_regions_stay_in_native_code() {
    for (name, body, callee) in [
        ("blr, ret", vec![ADD_X0_1, BLR_X6], vec![ADD_X0_1, RET]),
        // The callee returns to an address that the region cannot predict.
        (
            "br, ret x7",
            vec![ADD_X0_1, BR_X6, ADD_X0_1],
            vec![ADD_X0_1, RET_X7],
        ),
        // Regions with FP state use the other trampoline and the other table.
        (
            "blr, ret with FP",
            vec![0x4ee1_8421, BLR_X6], // add v1.2d, v1.2d, v1.2d
            vec![0x6e21_1c42, RET],    // eor v2.16b, v2.16b, v1.16b
        ),
    ] {
        let program = repeated(&body);
        for el in [0, 1] {
            let context = format!("{name}, EL{el}");
            let mut cpu = compare(&context, Setup::at(el), &program, |cpu| {
                write_code(cpu, TARGET, &callee);
                cpu.set_x(3, ROUNDS);
                cpu.set_x(6, TARGET);
                cpu.set_x(7, CODE + 8);
            });
            assert!(!took_exception(&cpu), "{context}: exception");
            let hops = hops_when_warm(&mut cpu, &program, &context);
            // The budget of a step ends the native code a few times.
            assert!(hops < ROUNDS / 6, "{context}: {hops} hops");
        }
    }
}

/// `add v1.2d, v1.2d, v1.2d`
const ADD_V1: u32 = 0x4ee1_8421;

/// The runtime provides the FP and SIMD state when it enters the first region
/// that needs it. The regions without such instructions follow it there.
#[test]
fn regions_with_and_without_fp_state_branch_to_each_other() {
    for (name, body, callee) in [
        ("FP callee", ADD_X0_1, ADD_V1),
        ("FP caller", ADD_V1, ADD_X0_1),
    ] {
        let program = repeated(&[body, BLR_X6]);
        let mut cpu = compare(name, Setup::at(1), &program, |cpu| {
            write_code(cpu, TARGET, &[callee, RET]);
            cpu.v[1] = 1;
            cpu.set_x(3, ROUNDS);
            cpu.set_x(6, TARGET);
        });
        let hops = hops_when_warm(&mut cpu, &program, name);
        assert!(hops < ROUNDS / 6, "{name}: {hops} hops");
    }
}

/// Without FP instructions of its own, a region may hold the FP and SIMD state
/// of the one before it when it calls the runtime.
#[test]
fn a_callback_in_a_region_without_fp_state_keeps_that_of_its_caller() {
    let caller = repeated(&[
        ADD_V1,
        0x6e7f_dfff, // fmul v31.2d, v31.2d, v31.2d
        BLR_X6,
        0x4eff_8463, // add v3.2d, v3.2d, v31.2d
    ]);
    // Both accesses cross a page, which the inline translation never permits.
    let callee = [
        0xf940_0029, // ldr x9, [x1]
        0x8b09_0000, // add x0, x0, x9
        0xf900_0020, // str x0, [x1]
        RET,
    ];
    for el in [0, 1] {
        let context = format!("EL{el}");
        let mut cpu = compare(&context, Setup::at(el), &caller, |cpu| {
            write_code(cpu, TARGET, &callee);
            map_page(cpu.memory.as_mut(), KERNEL_DATA, {
                (PHYSICAL + KERNEL_DATA) | PAGE | READ_WRITE
            });
            for index in 0..32_u32 {
                let lane = (1.0 + f64::from(index) / 64.0).to_bits();
                cpu.set_simd(index as u8, u128::from(lane) << 64 | u128::from(!lane));
            }
            cpu.set_x(1, KERNEL_DATA - 4);
            cpu.set_x(3, ROUNDS);
            cpu.set_x(6, TARGET);
        });
        assert!(!took_exception(&cpu), "{context}: exception");
        // FPCR has no other value, and FPSR.IXC is set by the caller only.
        assert_ne!(cpu.fpsr & 1 << 4, 0, "{context}: FPSR");
        let region = &cpu.jit.multi_cache[&(TARGET, cpu.jit_mode_tag())];
        assert!(!region.uses_fp, "{context}: the callee has no FP state");
        let hops = hops_when_warm(&mut cpu, &caller, &context);
        assert!(hops < ROUNDS / 6, "{context}: {hops} hops");
    }
}

/// The registers that a region takes for itself are those it does not name, and
/// the region before it may have changed them.
#[test]
fn every_number_of_free_registers_keeps_all_guest_registers() {
    const LOADS: [u32; 5] = [
        0xf940_07e0, // ldr x0, [sp, #8]
        0xf900_0be0, // str x0, [sp, #16]
        0xa940_7fe0, // ldp x0, xzr, [sp]
        0xf841_0fe0, // ldr x0, [sp, #16]!
        0xf81f_0fe0, // str x0, [sp, #-16]!
    ];
    // The loop counter, the address of the callee and that of its caller.
    const RESERVED: [u32; 3] = [3, 6, 30];
    for named in 0..=31_u32 {
        let mut body = vec![BLR_X6];
        for register in (0..named).filter(|register| !RESERVED.contains(register)) {
            // add x<register>, x<register>, #register + 1
            body.push(0x9100_0000 | (register + 1) << 10 | register << 5 | register);
        }
        // The callee names few registers, so it takes others than its caller.
        let mut callee = vec![
            0xaa1e_03e4, // mov x4, x30
            0xca04_0000, // eor x0, x0, x4
        ];
        for (index, load) in LOADS.into_iter().enumerate() {
            let target = 7 * index as u32 % named.max(1);
            callee.push(if RESERVED.contains(&target) {
                load
            } else {
                load | target
            });
        }
        callee.push(RET);

        let program = repeated(&body);
        let context = format!("{named} named registers");
        let cpu = compare(&context, Setup::at(1), &program, |cpu| {
            write_code(cpu, TARGET, &callee);
            cpu.set_x(3, ROUNDS);
            cpu.set_x(6, TARGET);
        });
        assert!(!took_exception(&cpu), "{context}: exception");
        assert!(native_instructions(&cpu) > 0, "{context}: native");
    }
}

/// Stops after every number of instructions up to a few rounds.
#[test]
fn linked_regions_retire_exactly_what_the_budget_allows() {
    let program = repeated(&[ADD_X0_1, BLR_X6, ADD_X0_X0]);
    stop_for_budgets("calls", &program, 1..=80);
}

/// Native code asks after every slice whether it may go on. A budget that ends
/// with a slice, or close to its end, is used up as any other.
#[test]
fn budgets_of_several_slices_end_at_the_same_instruction() {
    let slice = Aarch64GuestRegs::RETIREMENT_SLICE;
    let budgets = || (1..=3).flat_map(|slices| slices * slice - 4..=slices * slice + 4);
    stop_for_budgets("loop", &repeated(&[ADD_X0_1]), budgets());
    stop_for_budgets("calls", &repeated(&[ADD_X0_1, BLR_X6]), budgets());
}

/// The branch at the end of a loop can continue it or end it, and the region may
/// have no register that the program does not name.
#[test]
fn every_form_of_a_loop_stops_where_the_budget_ends() {
    const SUB_X3_1: u32 = 0xd100_0463;
    let all_registers: Vec<u32> = (0..31)
        .filter(|&register| register != 3)
        .map(|register| 0x9100_0400 | register << 5 | register) // add xN, xN, #1
        .chain([SUB_X3_1, 0xb5ff_fc23]) // cbnz x3, .-124
        .collect();
    let loops: [(&str, &[u32]); 7] = [
        ("b.ne", &[ADD_X0_1, SUBS_X3_1, b_ne(2, 0)]),
        ("cbnz", &[ADD_X0_1, SUB_X3_1, 0xb5ff_ffc3]), // cbnz x3, .-8
        // tbz x0, #5, .-4
        ("tbz", &[ADD_X0_1, 0x362f_ffe0]),
        // tbnz x3, #63, .+12
        ("tbnz", &[SUB_X3_1, 0xb7f8_0063, ADD_X0_1, 0x17ff_fffd]),
        // b.eq .+12 and b .-12
        ("b.eq", &[SUBS_X3_1, 0x5400_0060, ADD_X0_1, 0x17ff_fffd]),
        // cbz x3, .+8 and b .-12
        ("cbz", &[ADD_X0_1, SUB_X3_1, 0xb400_0043, 0x17ff_fffd]),
        ("all registers", &all_registers),
    ];
    for (name, program) in loops {
        stop_for_budgets(name, program, 1..=3 * program.len() as u64 + 4);
    }
}

/// Run `program` with each of `budgets` and compare the state at each return to the
/// dispatcher. The program ends in the second run, or after `ROUNDS`.
fn stop_for_budgets(name: &str, program: &[u32], budgets: impl IntoIterator<Item = u64>) {
    let stop = CODE + 4 * program.len() as u64;
    for budget in budgets {
        let new_cpu = |jit| {
            let mut cpu = Setup::at(1).cpu(program, jit);
            cpu.set_x(0, 0);
            cpu.set_x(3, ROUNDS.max(budget / 2));
            cpu.set_x(6, TARGET);
            cpu
        };
        let [mut native, mut direct] = [true, false].map(new_cpu);
        for step in 0.. {
            let context = format!("{name}, budget {budget}, step {step}");
            if native.get_pc() == stop {
                break;
            }
            compile_here(&mut native);
            native.jit.next_entry = NextEntry::At(native.get_pc());
            let before = native.instruction_count();
            let (result, attempts) = native.step_system_accelerated(budget);
            result.unwrap();
            assert!(attempts <= budget, "{context}: {attempts} attempts");
            let retired = native.instruction_count() - before;
            assert_eq!(retired, attempts, "{context}: retired");
            for _ in 0..retired {
                direct.step_system().unwrap();
            }
            let state = |cpu: &AArch64Cpu| (cpu.get_pc(), cpu.x, cpu.pstate_bits());
            assert_eq!(state(&native), state(&direct), "{context}");
        }
    }
}

#[test]
fn a_request_from_another_thread_stops_linked_regions() {
    // Without the request, the loop runs for the whole budget.
    let program = repeated(&[ADD_X0_1, BLR_X6]);
    let mut cpu = Setup::at(0).cpu(&program, true);
    cpu.set_x(3, 3 * ROUNDS);
    cpu.set_x(6, TARGET);
    run_until(&mut cpu, CODE + 4 * program.len() as u64, "warm-up");

    cpu.set_x(3, u64::MAX);
    cpu.set_pc(CODE);
    let kick = Arc::clone(cpu.kick());
    let requester = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(20));
        kick.raise(kick_bits::STOP);
    });
    let started = std::time::Instant::now();
    let budget = 1 << 40;
    let retired = cpu.run_user_jit_burst(budget, true).unwrap().0;
    requester.join().unwrap();
    // Native code would need minutes for the budget.
    assert!(retired < budget, "{retired} retired");
    assert!(started.elapsed().as_secs() < 30, "{:?}", started.elapsed());
}

/// RAM that requests the return of native code when a callback writes to it.
#[derive(Debug)]
struct RequestingMemory {
    ram: Box<dyn ArmMemory>,
    kick: Arc<VcpuKick>,
}

impl ArmMemory for RequestingMemory {
    fn read(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        self.ram.read(address, bytes)
    }

    fn write(&mut self, address: u64, bytes: &[u8]) -> MemResult<()> {
        self.kick.raise(kick_bits::STOP);
        self.ram.write(address, bytes)
    }

    fn mark_exclusive(&mut self, address: u64, size: u8) {
        self.ram.mark_exclusive(address, size);
    }

    fn check_exclusive(&mut self, address: u64, size: u8) -> bool {
        self.ram.check_exclusive(address, size)
    }

    fn clear_exclusive(&mut self) {
        self.ram.clear_exclusive();
    }

    fn requires_alignment(&self) -> bool {
        self.ram.requires_alignment()
    }

    fn jit_ram_snapshot(&self, address: u64, bytes: &mut [u8]) -> bool {
        self.ram.jit_ram_snapshot(address, bytes)
    }

    fn jit_ram_page_host_ptr(&self, page: u64, write: bool) -> Option<*mut u8> {
        self.ram.jit_ram_page_host_ptr(page, write)
    }

    fn register_mmio(&mut self, base: u64, size: u64, handler: Box<dyn MmioHandler>) {
        self.ram.register_mmio(base, size, handler);
    }

    fn unregister_mmio(&mut self, base: u64) {
        self.ram.unregister_mmio(base);
    }
}

/// Such a request is seen at the end of the pass, not of the slice.
#[test]
fn a_request_during_a_callback_stops_the_loop_at_its_next_edge() {
    let program = repeated(&[
        0xf900_0020, // str x0, [x1]
        ADD_X0_1,
    ]);
    let mut cpu = Setup::at(1).cpu(&program, true);
    map_page(cpu.memory.as_mut(), KERNEL_DATA, {
        (PHYSICAL + KERNEL_DATA) | PAGE | READ_WRITE
    });
    // An access that crosses a page takes the callback.
    cpu.set_x(1, KERNEL_DATA - 4);
    cpu.set_x(3, u64::MAX);
    compile_here(&mut cpu);
    cpu.jit.next_entry = NextEntry::At(CODE);
    let ram = std::mem::replace(&mut cpu.memory, Box::new(FlatMemory::new(0, 0)));
    let kick = Arc::clone(cpu.kick());
    cpu.memory = Box::new(RequestingMemory { ram, kick });

    let budget = 4 * Aarch64GuestRegs::RETIREMENT_SLICE;
    let (result, attempts) = cpu.step_system_accelerated(budget);
    result.unwrap();
    assert_eq!(attempts, program.len() as u64, "{:?}", cpu.jit.stats);
    assert_eq!(native_instructions(&cpu), attempts);
}

#[test]
fn a_store_to_the_code_of_a_linked_region_takes_effect() {
    let program = repeated(&[
        CMP_X3_CHANGE,
        0x9a87_0101, // csel x1, x8, x7, eq
        0xb900_0029, // str w9, [x1]
        DSB_ISH,
        0xd50b_7521, // ic ivau, x1
        DSB_ISH,
        ISB,
        BLR_X6,
    ]);
    let cpu = compare("patched callee", Setup::at(1), &program, |cpu| {
        cpu.set_x(3, ROUNDS);
        cpu.set_x(6, TARGET);
        cpu.set_x(7, USER_DATA);
        cpu.set_x(8, ALIAS);
        cpu.set_x(9, ADD_X0_16.into());
    });
    let patched = CHANGE * 16;
    assert_eq!(cpu.get_x(0), ROUNDS - CHANGE + patched);
}

#[test]
fn a_changed_mapping_of_a_linked_region_takes_effect() {
    // The program maps the page of the callee to other code.
    let program = repeated(&[
        CMP_X3_CHANGE,
        0x9a87_0101, // csel x1, x8, x7, eq
        0xf900_0029, // str x9, [x1]
        DSB_ISH,
        TLBI_VMALLE1IS,
        DSB_ISH,
        ISB,
        BLR_X6,
    ]);
    let cpu = compare("remapped callee", Setup::at(1), &program, |cpu| {
        write_code(cpu, OTHER_DATA, &[ADD_X0_16, RET]);
        let tables = LEVEL3_TABLE | PAGE | KERNEL_READ_WRITE;
        map_page(cpu.memory.as_mut(), UNMAPPED, tables);
        cpu.set_x(3, ROUNDS);
        cpu.set_x(6, TARGET);
        cpu.set_x(7, USER_DATA);
        cpu.set_x(8, UNMAPPED + (TARGET >> 12) * 8);
        cpu.set_x(9, (PHYSICAL + OTHER_DATA) | PAGE | READ_ONLY);
    });
    let remapped = CHANGE * 16;
    assert_eq!(cpu.get_x(0), ROUNDS - CHANGE + remapped);
}

#[test]
fn every_translation_table_has_its_own_linked_regions() {
    // Another set of tables in which only the callee differs.
    const TABLES: u64 = 0x6_0000;
    // The program swaps the two table addresses in every round.
    let program = repeated(&[
        0xd518_2009, // msr ttbr0_el1, x9
        ISB,
        BLR_X6,
        0xaa09_03e2, // mov x2, x9
        0xaa0a_03e9, // mov x9, x10
        0xaa02_03ea, // mov x10, x2
    ]);
    let cpu = compare("two address spaces", Setup::at(1), &program, |cpu| {
        write_code(cpu, OTHER_DATA, &[ADD_X0_16, RET]);
        for level in 0..3 {
            let table = TABLES + 0x1000 * level;
            let next = (table + 0x1000) | 0b11;
            cpu.memory.write_u64(table, next).unwrap();
        }
        let level3 = TABLES + 0x3000;
        for page in 0..MAPPED_END >> 12 {
            let descriptor = cpu.memory.read_u64(LEVEL3_TABLE + page * 8).unwrap();
            let descriptor = if page == TARGET >> 12 {
                (PHYSICAL + OTHER_DATA) | PAGE | READ_ONLY
            } else {
                descriptor
            };
            cpu.memory.write_u64(level3 + page * 8, descriptor).unwrap();
        }
        cpu.set_x(3, ROUNDS);
        cpu.set_x(6, TARGET);
        cpu.set_x(9, TABLES);
        cpu.set_x(10, cpu.sysregs.el1.ttbr0);
    });
    assert!(!took_exception(&cpu), "exception");
    assert_eq!(cpu.get_x(0), ROUNDS / 2 * 17);
}

#[test]
fn a_linked_region_checks_the_stack_pointer() {
    for (change, name) in [(true, "misaligned"), (false, "aligned")] {
        for el in [0, 1] {
            let context = format!("{name}, EL{el}");
            let program = repeated(&[
                CMP_X3_CHANGE,
                0x9a87_0101, // csel x1, x8, x7, eq
                0x8b21_63ff, // add sp, sp, x1
                BLR_X6,
            ]);
            let cpu = compare(&context, Setup::at(el), &program, |cpu| {
                write_code(cpu, TARGET, &[ADD_X0_1, LOAD_SP_8, RET]);
                cpu.set_x(3, ROUNDS);
                cpu.set_x(6, TARGET);
                cpu.set_x(7, 0);
                cpu.set_x(8, if change { 8 } else { 16 });
            });
            assert_eq!(took_exception(&cpu), change, "{context}: exception");
            if change {
                assert_eq!(exception_class(&cpu), EC_SP_ALIGNMENT, "{context}");
                assert_eq!(cpu.sysregs.el1.elr, TARGET + 4, "{context}: ELR");
                assert_eq!(cpu.get_x(3), CHANGE, "{context}: round");
            }
        }
    }
}

#[test]
fn a_link_exists_for_the_branch_type_that_was_checked() {
    // The region at the callee is linked before the program branches to it in
    // another way.
    for (branch, pad, valid) in [
        (BLR_X6, BTI_C, true),
        (BR_X6, BTI_C, false),
        (BLR_X6, BTI_J, false),
        (BR_X6, BTI_J, true),
    ] {
        let context = format!("{branch:#x} to {pad:#x}");
        let mut setup = Setup::at(1);
        setup.features |= ArmFeatures::BTI;
        setup.guarded = true;
        // Rounds up to the change use the branch that fits the landing pad.
        let fitting = if pad == BTI_C { BLR_X6 } else { BR_X6 };
        let program = repeated(&[
            CMP_X3_CHANGE,
            0x5400_0040, // b.eq .+8
            fitting,
            branch,
        ]);
        let cpu = compare(&context, setup, &program, |cpu| {
            write_code(cpu, TARGET, &[pad, ADD_X0_1, RET_X7]);
            cpu.set_x(3, ROUNDS);
            cpu.set_x(6, TARGET);
            cpu.set_x(7, CODE + 16);
        });
        let faults = took_exception(&cpu);
        // `BR` from a guarded page and `BLR` leave different branch types.
        assert_eq!(faults, !valid, "{context}: exception");
        if faults {
            assert_eq!(exception_class(&cpu), EC_BRANCH_TARGET, "{context}");
            assert_eq!(cpu.sysregs.el1.elr, TARGET, "{context}: ELR");
            assert_eq!(cpu.get_x(3), CHANGE, "{context}: round");
        }
    }
}

#[test]
fn regions_that_share_a_table_entry_replace_each_other() {
    // The table covers 64 KiB of code.
    const SECOND: u64 = TARGET + 4 * A64_JUMP_TABLE_SIZE as u64;
    let program = repeated(&[
        BLR_X6,
        0xaa06_03e2, // mov x2, x6
        0xaa07_03e6, // mov x6, x7
        0xaa02_03e7, // mov x7, x2
    ]);
    let cpu = compare("colliding regions", Setup::at(0), &program, |cpu| {
        write_code(cpu, OTHER_DATA, &[ADD_X0_16, RET]);
        let code = (PHYSICAL + OTHER_DATA) | PAGE | READ_ONLY;
        map_page(cpu.memory.as_mut(), SECOND, code);
        cpu.set_x(3, ROUNDS);
        cpu.set_x(6, TARGET);
        cpu.set_x(7, SECOND);
    });
    assert!(!took_exception(&cpu), "exception");
    assert_eq!(cpu.get_x(0), ROUNDS / 2 * 17);
}

#[test]
fn a_fault_in_a_linked_region_counts_the_instructions_before_it() {
    let program = repeated(&[
        CMP_X3_CHANGE,
        0x9a87_0101, // csel x1, x8, x7, eq
        BLR_X6,
    ]);
    for (address, faults) in [(UNMAPPED, true), (KERNEL_DATA, false)] {
        let context = format!("load from {address:#x}");
        let cpu = compare(&context, Setup::at(1), &program, |cpu| {
            // ldr x9, [x1]
            write_code(cpu, TARGET, &[ADD_X0_1, 0xf940_0029, ADD_X0_1, RET]);
            cpu.set_x(3, ROUNDS);
            cpu.set_x(6, TARGET);
            cpu.set_x(7, USER_DATA);
            cpu.set_x(8, address);
        });
        assert_eq!(took_exception(&cpu), faults, "{context}: exception");
        if faults {
            assert_eq!(cpu.sysregs.el1.elr, TARGET + 4, "{context}: ELR");
            assert_eq!(cpu.sysregs.el1.far, address, "{context}: FAR");
        }
    }
}

#[test]
fn a_fault_at_the_start_of_a_linked_region_keeps_the_branch_type() {
    // The callee loads from `x1`, and once more from `x1 + x2` unless `x2` is 0.
    let callee = [
        0xf940_0029, // ldr x9, [x1]
        0x8b02_0021, // add x1, x1, x2
        0xb5ff_ffc2, // cbnz x2, .-8
        RET,
    ];
    for (branch, name, branch_type) in [
        (BLR_X6, "blr x6", 0b10),
        (BR_X6, "br x6", 0b01),
        (0xd65f_00c0, "ret x6", 0b00),
    ] {
        // Only the first instruction after the branch sees its type.
        for (pass, seen) in [(1, branch_type), (2, 0)] {
            let context = format!("{name}, fault in pass {pass}");
            let mut setup = Setup::at(1);
            setup.features |= ArmFeatures::BTI;
            let program = repeated(&[
                CMP_X3_CHANGE,
                0x9a87_0101, // csel x1, x8, x7, eq
                0x9a9f_0142, // csel x2, x10, xzr, eq
                branch,
            ]);
            let cpu = compare(&context, setup, &program, |cpu| {
                write_code(cpu, TARGET, &callee);
                cpu.set_x(3, ROUNDS);
                cpu.set_x(6, TARGET);
                cpu.set_x(7, USER_DATA);
                cpu.set_x(8, if pass == 1 { UNMAPPED } else { USER_DATA });
                cpu.set_x(10, if pass == 1 { 0 } else { UNMAPPED - USER_DATA });
                cpu.set_x(30, CODE + 16);
            });
            assert!(took_exception(&cpu), "{context}: exception");
            assert_eq!(cpu.sysregs.el1.elr, TARGET, "{context}: ELR");
            assert_eq!(cpu.get_x(3), CHANGE, "{context}: round");
            let saved_type = cpu.sysregs.el1.spsr >> 10 & 0b11;
            assert_eq!(saved_type, seen, "{context}: SPSR.BTYPE");
        }
    }
}

#[test]
fn a_breakpoint_stops_code_that_was_linked() {
    let program = repeated(&[ADD_X0_1, BLR_X6]);
    let mut cpu = Setup::at(1).cpu(&program, true);
    cpu.set_x(3, ROUNDS);
    cpu.set_x(6, TARGET);
    run_until(&mut cpu, CODE + 4 * program.len() as u64, "warm-up");

    cpu.set_breakpoint(TARGET + 4).unwrap();
    cpu.set_x(3, ROUNDS);
    cpu.set_pc(CODE);
    for _ in 0..8 {
        cpu.jit.next_entry = NextEntry::At(cpu.get_pc());
        let exit = cpu.step_system_accelerated(256).0.unwrap();
        if matches!(exit, CpuExit::Breakpoint(_)) {
            assert_eq!(cpu.get_pc(), TARGET + 4);
            assert_eq!(cpu.get_x(3), ROUNDS, "the first call");
            return;
        }
    }
    panic!("no breakpoint, PC = {:#x}", cpu.get_pc());
}
