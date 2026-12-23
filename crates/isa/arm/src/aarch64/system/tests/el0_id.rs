//! Architectural EL0 identification register faults.

use super::*;
use rax_model_arm::common::cpu::{ArmCpu, ArmError, CpuExit};

fn mrs(crm: u8, op2: u8, rt: u8) -> u32 {
    0xd538_0000 | (u32::from(crm) << 8) | (u32::from(op2) << 5) | u32::from(rt)
}

fn direct(word: u32, el: u8) -> AArch64Cpu {
    let mut config = AArch64Config::v8_2();
    config.initial_el = el;
    config.gic_config = None;
    let mut cpu = AArch64Cpu::new(config, Box::new(FlatMemory::new(0, 4096)));
    cpu.write_memory(0, &word.to_le_bytes()).unwrap();
    cpu.set_x(0, 0x1122_3344_5566_7788);
    cpu
}

#[test]
fn architectural_el0_id_reads_preserve_the_complete_fault_frontier() {
    for word in [mrs(0, 0, 0), mrs(0, 5, 0), mrs(3, 0, 0), mrs(4, 0, 0)] {
        let mut cpu = direct(word, 0);
        let before = rax_core::codec::serialize(&CoreCheckpoint::capture(&cpu).unwrap()).unwrap();
        assert!(
            matches!(cpu.step(), Err(ArmError::InvalidExceptionLevel(0))),
            "{word:#010x}"
        );
        let after = rax_core::codec::serialize(&CoreCheckpoint::capture(&cpu).unwrap()).unwrap();
        assert_eq!(before, after, "{word:#010x} changed its fault frontier");
        let mut privileged = direct(word, 1);
        assert_eq!(privileged.step().unwrap(), CpuExit::Continue);
        assert_eq!(
            (privileged.get_pc(), privileged.instruction_count()),
            (4, 1)
        );
        assert_ne!(privileged.get_x(0), 0x1122_3344_5566_7788);
    }
}

#[test]
fn architectural_id_writes_reject_before_modifying_private_register_storage() {
    for (crm, op2) in [
        (0, 0),
        (0, 5),
        (0, 6),
        (1, 0),
        (2, 0),
        (3, 0),
        (4, 0),
        (5, 0),
        (6, 0),
        (7, 0),
    ] {
        let word = mrs(crm, op2, 0) & !(1 << 21);
        let mut cpu = direct(word, 1);
        let before = rax_core::codec::serialize(&CoreCheckpoint::capture(&cpu).unwrap()).unwrap();
        assert!(matches!(cpu.step(), Err(ArmError::UndefinedInstruction(raw)) if raw == word));
        let after = rax_core::codec::serialize(&CoreCheckpoint::capture(&cpu).unwrap()).unwrap();
        assert_eq!(before, after, "{word:#010x} changed read-only ID state");
    }
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
#[test]
fn native_id_admission_cannot_bypass_the_architectural_fault() {
    use crate::aarch64::jit::A64_JIT_HOT_THRESHOLD;

    for word in [
        mrs(0, 0, 0),
        mrs(0, 5, 0),
        mrs(3, 0, 0),
        mrs(4, 0, 0),
        0xd518_0000,
    ] {
        let mut cpu = direct(word, 0);
        assert!(
            cpu.jit_compile_region().is_none(),
            "ID access must stay outside legacy native regions"
        );
        cpu.jit.hot.insert(0, A64_JIT_HOT_THRESHOLD - 1);
        assert!(matches!(
            cpu.step_system_with_fault_exit(),
            Err(ArmError::InvalidExceptionLevel(0) | ArmError::UndefinedInstruction(_))
        ));
        assert_eq!(
            (cpu.pc, cpu.insn_count, cpu.jit.bounded_runs, cpu.get_x(0)),
            (0, 0, 0, 0x1122_3344_5566_7788)
        );
    }
}
