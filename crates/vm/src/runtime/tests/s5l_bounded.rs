//! Actual S5L factory and production coordinator retirement boundaries.
use super::*;
use crate::config::{CliConfig, MemorySize};
use rax_core::registers::aarch32;
use std::path::PathBuf;
use vm_memory::{Bytes, GuestAddress};
const CODE: u32 = 0x1000;
fn child(label: &str) -> bool {
    if std::env::var("RAX_S5L_BOUNDED_PROBE").as_deref() == Ok(label) {
        return true;
    }
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("RAX_S5L_") || name == "RAX_TRACE_PC" {
            cmd.env_remove(name);
        }
    }
    let out = cmd
        .args([
            &format!("runtime::tests::s5l_bounded::{label}"),
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("RAX_MACHINE", "s5l8900")
        .env("RAX_S5L_BOUNDED_PROBE", label)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "child {:?}\n{}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("1 passed; 0 failed"));
    false
}
struct Fixture {
    path: PathBuf,
    vm: Vmm,
}
impl Fixture {
    fn new(count: u8, words: &[u32]) -> Self {
        let path =
            std::env::temp_dir().join(format!("rax-s5l-quantum-{}-{count}", std::process::id()));
        std::fs::write(&path, [0; 64]).unwrap();
        let cfg = VmConfig::from_sources(
            CliConfig {
                arch: Some(ArchKind::Armv7a),
                backend: Some(BackendKind::Emulator),
                kernel: Some(path.clone()),
                memory: Some(MemorySize(128 << 20)),
                vcpus: Some(count),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let mut vm = Vmm::new_resume(cfg).unwrap();
        let bytes: Vec<_> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
        vm.guest_mem
            .memory()
            .write_slice(&bytes, GuestAddress(u64::from(CODE)))
            .unwrap();
        for cpu in &mut vm.vcpus {
            let mut state = cpu.get_state().unwrap();
            let CpuState::Aarch32(s) = &mut state else {
                panic!()
            };
            s.regs.pc = CODE;
            cpu.set_state(&state).unwrap();
        }
        Self { path, vm }
    }
}
/// Whether this build runs the code of the board natively.
fn has_native_code() -> bool {
    cfg!(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    )) && std::env::var_os("RAX_NO_JIT").is_none()
}
/// Instructions in a turn of one of `count` CPUs with a wall clock. The turn of
/// a lone CPU is longer only where the board runs in batches of native code.
fn turn_length(count: u8) -> u64 {
    if count == 1 && has_native_code() {
        coordinator::LONE_CPU_TURN
    } else {
        crate::vcpu::DEFAULT_RETIREMENT_QUANTUM
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}
#[test]
fn every_s5l_factory_cpu_contributes_its_completed_wfi_work() {
    if !child("every_s5l_factory_cpu_contributes_its_completed_wfi_work") {
        return;
    }
    for count in [1, 2, 4] {
        let mut f = Fixture::new(count, &[0xe3a0_002a, 0xe320_f003]);
        // Prepared online contexts qualify selection, not unsupported S5L AP startup.
        f.vm.coordinator.online.fill(true);
        for index in 0..usize::from(count) {
            let turn = f.vm.execute_turn().unwrap().unwrap();
            assert_eq!(turn.cpu_index, index);
            assert!(matches!(turn.exit, VcpuExit::Hlt));
            assert_eq!(
                f.vm.coordinator.retired,
                2 * (index as u64 + 1),
                "S5L completed work was not accounted by the actual coordinator"
            );
            assert_eq!(f.vm.vcpus[index].instruction_count(), 2);
        }
    }
}
#[test]
fn s5l_tight_loop_yields_after_the_exact_coordinator_quantum() {
    if !child("s5l_tight_loop_yields_after_the_exact_coordinator_quantum") {
        return;
    }
    for count in [1, 2, 4] {
        let mut f = Fixture::new(count, &[0xeaff_fffe]); // B to the same instruction.
        // This board has no secondary-startup protocol; make the test precondition explicit.
        f.vm.coordinator.online.fill(true);
        for index in 0..usize::from(count) {
            assert!(
                f.vm.execute_turn().unwrap().is_none(),
                "a host batch boundary was fabricated as a guest HLT"
            );
            let turn = turn_length(count);
            assert_eq!(f.vm.coordinator.retired, turn * (index as u64 + 1));
            assert_eq!(f.vm.vcpus[index].instruction_count(), turn);
            let native = f.vm.vcpus[index].bounded_native_test_count();
            if has_native_code() {
                assert!(native > turn - 100, "{native} of {turn} ran natively");
            } else {
                assert_eq!(native, 0);
            }
        }
    }
}

#[test]
fn an_s5l_cpu_describes_the_instructions_that_it_attempts() {
    if !child("an_s5l_cpu_describes_the_instructions_that_it_attempts") {
        return;
    }
    // add r1, pc, #1; bx r1; in Thumb state: movs r0, #3; b .
    let mut f = Fixture::new(1, &[0xe28f_1001, 0xe12f_ff11, 0xe7fe_2003]);
    let address = u64::from(CODE);
    let expected = [
        (address, 0, vec![0x01, 0x10, 0x8f, 0xe2]),
        (address + 4, 0, vec![0x11, 0xff, 0x2f, 0xe1]),
        (address + 8, 1, vec![0x03, 0x20]),
        (address + 10, 1, vec![0xfe, 0xe7]),
        (address + 10, 1, vec![0xfe, 0xe7]),
    ];
    let cpu = &mut *f.vm.vcpus[0];
    assert_eq!(fixture::attempts(cpu, 5), expected);
    assert_eq!(cpu.instruction_count(), 6);
    let registers = fixture::cells(cpu, aarch32::CELLS);
    assert_eq!(registers[..2], [3, address + 9]);
    // Supervisor mode, Thumb state, interrupts disabled.
    let status = registers[usize::from(aarch32::CPSR)];
    assert_eq!(status & 0xff, 0xf3);
}

#[test]
fn cold_s5l_keeps_secondary_contexts_offline_without_a_start_request() {
    if !child("cold_s5l_keeps_secondary_contexts_offline_without_a_start_request") {
        return;
    }
    for count in [1, 2, 4] {
        let mut f = Fixture::new(count, &[0xeaff_fffe]);
        assert_eq!(
            f.vm.coordinator.online,
            (0..count).map(|id| id == 0).collect::<Vec<_>>()
        );
        assert!(f.vm.execute_turn().unwrap().is_none());
        let turn = turn_length(count);
        assert_eq!(f.vm.coordinator.retired, turn);
        assert_eq!(f.vm.vcpus[0].instruction_count(), turn);
        for cpu in &f.vm.vcpus[1..] {
            assert_eq!(cpu.instruction_count(), 0);
        }
    }
}
