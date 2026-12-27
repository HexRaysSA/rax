//! Where native code starts, and where it stops or continues at instructions
//! with special needs.

use super::*;
use crate::aarch64::jit::entry::HOT_ARRIVALS;
use rax_model_arm::common::cpu::CpuExit;

const LOAD_X9: u32 = 0xf940_0029; // ldr x9, [x1]
const LDTR_X5: u32 = 0xf840_0825; // ldtr x5, [x1]
const MRS_SP_EL0: u32 = 0xd538_4108; // mrs x8, sp_el0
const BACK_16: u32 = 0x54ff_ff81; // b.ne .-16

/// Runs until the PC is `stop`, compiling only what becomes hot.
#[track_caller]
fn run_hot(cpu: &mut AArch64Cpu, stop: u64, context: &str) {
    cpu.jit.next_entry = NextEntry::At(cpu.get_pc());
    for _ in 0..20_000 {
        if cpu.get_pc() == stop {
            return;
        }
        assert!(!took_exception(cpu), "{context}: exception");
        cpu.step_system_accelerated(256).0.unwrap();
    }
    panic!("{context}: no end, PC = {:#x}", cpu.get_pc());
}

#[test]
fn a_system_instruction_does_not_end_native_code() {
    for (word, name) in [
        (MRS_SP_EL0, "mrs x8, sp_el0"),
        (0xd53b_e048, "mrs x8, cntvct_el0"),
        (0xd518_d088, "msr tpidr_el1, x8"),
        (0xd503_42df, "msr daifset, #2"),
        (0xd503_3fdf, "isb"),
    ] {
        let program = [
            ADD_X0_1,
            word,
            ADD_X0_1,
            0xf100_0463, // subs x3, x3, #1
            BACK_16,
        ];
        let stop = CODE + 4 * program.len() as u64;
        let mut cpu = Setup::at(1).cpu(&program, true);
        cpu.set_x(3, 200);
        run_hot(&mut cpu, stop, name);

        // Everything is compiled now. At most `word` is interpreted.
        let before = (cpu.instruction_count(), native_instructions(&cpu));
        cpu.set_x(3, 100);
        cpu.set_pc(CODE);
        run_hot(&mut cpu, stop, name);
        assert_eq!(cpu.instruction_count() - before.0, 500, "{name}: retired");
        let native = native_instructions(&cpu) - before.1;
        let expected = if cfg!(target_arch = "aarch64") {
            500..=500
        } else {
            400..=500
        };
        assert!(expected.contains(&native), "{name}: {native} native");
        assert_eq!(cpu.get_x(0), 600, "{name}: result");
    }
}

#[test]
fn a_fault_in_native_code_counts_as_an_attempt() {
    let mut cpu = Setup::at(1).cpu(&[ADD_X0_1, LOAD_X9, ADD_X0_1], true);
    cpu.set_x(1, UNMAPPED);
    compile_here(&mut cpu);
    cpu.jit.next_entry = NextEntry::At(CODE);
    let counter = cpu.sysregs.cntpct_el0;
    let (result, attempts) = cpu.step_system_accelerated(256);
    result.unwrap();
    assert_eq!(attempts, 2, "one instruction retired and one faulted");
    assert_eq!(cpu.instruction_count(), 1);
    let ticks = 2 * AArch64Cpu::TIMER_TICKS_PER_INSN;
    assert_eq!(cpu.sysregs.cntpct_el0, counter + ticks);
    assert!(took_exception(&cpu));
    assert_eq!(cpu.sysregs.el1.elr, CODE + 4);
    assert_eq!(cpu.jit.next_entry, NextEntry::At(cpu.get_pc()));
}

#[test]
fn an_access_that_native_code_gives_up_on_is_interpreted_once() {
    use rax_core::sync::kick_bits;

    let mut cpu = Setup::at(1).cpu(&[ADD_X0_1, LOAD_X9, ADD_X0_1], true);
    cpu.set_x(1, UNMAPPED);
    compile_here(&mut cpu);
    cpu.jit.next_entry = NextEntry::At(CODE);
    // Another thread wants this one to leave native code.
    cpu.kick().raise(kick_bits::STOP);
    let (result, attempts) = cpu.step_system_accelerated(256);
    result.unwrap();
    assert_eq!(attempts, 1, "only the first instruction retired");
    assert_eq!(cpu.get_pc(), CODE + 4);
    assert_eq!(cpu.jit.next_entry, NextEntry::After(CODE + 4));
    cpu.kick().take(kick_bits::STOP);

    // The page appears before the interpreter runs the access.
    let descriptor = (PHYSICAL + USER_DATA) | PAGE | READ_WRITE;
    map_page(cpu.memory.as_mut(), UNMAPPED, descriptor);
    let native = native_instructions(&cpu);
    let (result, attempts) = cpu.step_system_accelerated(256);
    result.unwrap();
    assert_eq!(attempts, 1);
    assert_eq!(native_instructions(&cpu), native, "interpreted");
    assert_eq!(cpu.jit.next_entry, NextEntry::At(CODE + 8));
    let value = cpu.memory.read_u64(PHYSICAL + USER_DATA).unwrap();
    assert_eq!(cpu.get_x(9), value);
}

#[test]
fn a_fault_inside_a_region_counts_as_an_attempt() {
    // The unprivileged load runs in the interpreter without ending the region.
    let mut cpu = Setup::at(1).cpu(&[ADD_X0_1, LDTR_X5, ADD_X0_1], true);
    cpu.set_x(1, KERNEL_DATA);
    compile_here(&mut cpu);
    cpu.jit.next_entry = NextEntry::At(CODE);
    let counter = cpu.sysregs.cntpct_el0;
    let (result, attempts) = cpu.step_system_accelerated(256);
    result.unwrap();
    assert!(took_exception(&cpu));
    assert_eq!(cpu.sysregs.el1.elr, CODE + 4);
    assert_eq!(attempts, 2, "one instruction retired and one faulted");
    assert_eq!(cpu.instruction_count(), 1);
    let ticks = 2 * AArch64Cpu::TIMER_TICKS_PER_INSN;
    assert_eq!(cpu.sysregs.cntpct_el0, counter + ticks);
    assert_eq!(cpu.jit.next_entry, NextEntry::At(cpu.get_pc()));
}

#[test]
fn a_breakpoint_inside_a_region_stops_there() {
    let mut cpu = Setup::at(1).cpu(&[ADD_X0_1, ADD_X0_1, ADD_X0_1], true);
    compile_here(&mut cpu);
    cpu.set_breakpoint(CODE + 4).unwrap();
    cpu.jit.next_entry = NextEntry::At(CODE);
    cpu.step_system_accelerated(256).0.unwrap();
    assert_eq!(cpu.get_pc(), CODE + 4);
    let stop = cpu.step_system_accelerated(256).0.unwrap();
    assert!(matches!(stop, CpuExit::Breakpoint(_)), "{stop:?}");
    assert_eq!(cpu.run_user_jit_burst(256, true).map(|burst| burst.0), None);
    assert_eq!((cpu.get_pc(), cpu.get_x(0)), (CODE + 4, 1));
}

#[test]
fn an_address_without_a_region_is_compiled_after_its_code_changed() {
    for (maintain, name) in [(true, "cache maintenance"), (false, "a translation change")] {
        let mut cpu = Setup::at(1).cpu(&[BRK, ADD_X0_1], true);
        let mode = cpu.jit_mode_tag();
        assert!(cpu.jit_promote_head(mode).is_none(), "{name}");
        assert!(cpu.jit.ineligible.contains_key(&(CODE, mode)), "{name}");
        if maintain {
            // Maintenance only matters to a page with compiled code.
            cpu.set_pc(CODE + 4);
            compile_here(&mut cpu);
        }
        cpu.memory.write_u32(PHYSICAL + CODE, ADD_X0_1).unwrap();
        if maintain {
            cpu.jit_maintain_code(Some(CODE));
            cpu.jit_drain_smc();
        } else {
            cpu.invalidate_cached_translations();
        }
        for _ in 0..HOT_ARRIVALS {
            cpu.set_pc(CODE);
            cpu.jit.next_entry = NextEntry::At(CODE);
            cpu.step_system_accelerated(256).0.unwrap();
        }
        assert!(cpu.jit.multi_cache.contains_key(&(CODE, mode)), "{name}");
        assert!(!cpu.jit.ineligible.contains_key(&(CODE, mode)), "{name}");
    }
}

#[test]
fn an_indirect_branch_removes_the_tag_of_its_target() {
    const TCR_TBI0: u64 = 1 << 37;
    const TAG: u64 = 0x5a << 56;
    let program = [BLR_X6, ADD_X0_1];
    for el in [0, 1] {
        let context = format!("EL{el}");
        let cpu = compare(&context, Setup::at(el), &program, |cpu| {
            cpu.sysregs.el1.tcr |= TCR_TBI0;
            cpu.update_mmu_config();
            for (index, word) in [
                0x1000_0009, // adr x9, .
                0xd65f_00e0, // ret x7
            ]
            .into_iter()
            .enumerate()
            {
                let address = PHYSICAL + TARGET + 4 * index as u64;
                cpu.memory.write_u32(address, word).unwrap();
            }
            cpu.set_x(6, TARGET | TAG);
            cpu.set_x(7, (CODE + 4) | TAG);
        });
        assert!(!took_exception(&cpu), "{context}: exception");
        assert_eq!(cpu.get_x(9), TARGET, "{context}: the callee's own address");
        assert_eq!(native_instructions(&cpu), 4, "{context}: native");
    }
}

#[test]
fn a_call_through_the_link_register_reads_it_first() {
    // mov x30, x6; blr x30
    let program = [0xaa06_03fe, 0xd63f_03c0, ADD_X0_1];
    let cpu = compare("blr x30", Setup::at(1), &program, |cpu| {
        cpu.set_x(6, TARGET);
    });
    assert!(!took_exception(&cpu), "exception");
    assert_eq!(cpu.get_x(0), 2, "the callee and the caller each add one");
    assert_eq!(native_instructions(&cpu), 5, "native");
}

#[test]
fn only_lower_half_code_depends_on_ttbr0() {
    let mut cpu = Setup::at(1).cpu(&[ADD_X0_1], true);
    for (pc, depends) in [(CODE, true), (0xffff_8000_8001_0000, false)] {
        cpu.set_pc(pc);
        let [first, second] = [0x1_0000, 0x6_0000].map(|table| {
            cpu.sysregs.el1.ttbr0 = table;
            cpu.update_mmu_config();
            cpu.jit_mode_tag()
        });
        assert_eq!(first != second, depends, "PC = {pc:#x}");
    }
}
