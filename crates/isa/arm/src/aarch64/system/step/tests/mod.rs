//! Explicit lowering tests retain their cache across an interpreted step.
use super::*;
use crate::aarch64::cpu::AArch64Config;
use rax_model_arm::common::cpu::ArmCpu;
use rax_model_arm::common::memory::FlatMemory;

mod fp_access;

#[test]
fn a_branch_between_instructions_is_a_pc_alignment_fault() {
    let mut cpu = AArch64Cpu::new(
        AArch64Config::default(),
        Box::new(FlatMemory::new(0, 0x4000)),
    );
    cpu.write_memory(0x1000, &0xd61f_0000_u32.to_le_bytes()) // br x0
        .unwrap();
    cpu.set_pc(0x1000);
    cpu.current_el = 1;
    cpu.sp_sel = true;
    cpu.sysregs.el1.vbar = 0x2000;
    cpu.set_x(0, 0x1802);
    for _ in 0..2 {
        assert_eq!(cpu.step_system(), Ok(CpuExit::Continue));
    }
    let el1 = &cpu.sysregs.el1;
    assert_eq!([el1.esr, el1.far, el1.elr], [0x8a00_0000, 0x1802, 0x1802]);
    assert_eq!((cpu.pc, cpu.instruction_count()), (0x2200, 1));
}

#[test]
fn interpreted_step_preserves_test_region_for_explicit_native_execution() {
    const ENTRY: u64 = 0x1000;
    let mut cpu = AArch64Cpu::new(
        AArch64Config::default(),
        Box::new(FlatMemory::new(0, 0x4000)),
    );
    let code = [
        0x91000400u32,
        0x91000421,
        0xf13ffc1f,
        0x54ffffa3,
        0xd4200000,
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect::<Vec<_>>();
    cpu.write_memory(ENTRY, &code).unwrap();
    cpu.set_pc(ENTRY);
    cpu.current_el = 1;
    cpu.sp_sel = true;
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    let (key, region, disabled) = {
        let region = std::sync::Arc::new(cpu.jit_compile_region().expect("runnable loop region"));
        let key = (ENTRY, cpu.jit_mode_tag());
        cpu.jit.cache.insert(key, Some(region.clone()));
        assert!(cpu.jit_lookup(ENTRY).is_some());
        (key, region, cpu.execution.disabled)
    };
    assert!(matches!(
        cpu.step_system_interpreted(true).unwrap(),
        CpuExit::Continue
    ));
    assert_eq!(
        (
            cpu.get_pc(),
            cpu.get_x(0),
            cpu.get_x(1),
            cpu.instruction_count()
        ),
        (ENTRY + 4, 1, 0, 1)
    );
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    {
        assert_eq!(cpu.execution.disabled, disabled);
        let cached = cpu.jit.cache.get(&key).unwrap().as_ref().unwrap();
        assert!(std::sync::Arc::ptr_eq(cached, &region));
        cpu.set_pc(ENTRY);
        cpu.set_x(0, 0);
        cpu.set_x(1, 0);
        assert!(cpu.jit_lookup(ENTRY).is_some());
        assert!(cpu.jit_run_region(&region));
        assert_eq!(
            (cpu.get_pc(), cpu.get_x(0), cpu.get_x(1)),
            (ENTRY + 16, 4095, 4095)
        );
    }
}
