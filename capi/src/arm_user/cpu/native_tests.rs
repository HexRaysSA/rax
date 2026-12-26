//! Batches of instructions of the user-mode core and its native code.
use super::*;
use crate::{RAX_PROT_ALL, RAX_PROT_READ};

const CODE: u64 = 0x1000;
const DATA: u64 = 0x2000;
const READ_ONLY: u64 = 0x3000;

/// loop: str r0, [r1, r2]; ldr r3, [r1, r2]; add r4, r4, r3;
/// add r2, r2, #4; and r2, r2, #0x3fc; subs r0, r0, #1; bne loop; svc #5
const LOOP: [u32; 8] = [
    0xe781_0002,
    0xe791_3002,
    0xe084_4003,
    0xe282_2004,
    0xe202_2fff,
    0xe250_0001,
    0x1aff_fff8,
    0xef00_0005,
];
const LOOP_LENGTH: u64 = 7;

fn vcpu(iterations: u32, data: u64) -> ArmUserVcpu {
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
    let code: Vec<u8> = LOOP.iter().flat_map(|word| word.to_le_bytes()).collect();
    memory.write_slice(&code, GuestAddress(CODE)).unwrap();
    let regions = vec![
        (0, READ_ONLY, RAX_PROT_ALL),
        (READ_ONLY, 0x1000, RAX_PROT_READ),
    ];
    let translation = Arc::new(RegionTranslation::new(regions, memory.clone()));
    let mut vcpu = ArmUserVcpu::new(memory, translation, false);
    vcpu.cpu.set_pc(CODE);
    let core = vcpu.cpu.core_mut();
    core.regs[0] = iterations;
    core.regs[1] = data as u32;
    vcpu
}

/// Whether this build and process run native code.
fn is_native(vcpu: &ArmUserVcpu) -> bool {
    vcpu.cpu.jit() && std::env::var_os("RAX_NO_JIT").is_none()
}

#[test]
fn a_batch_runs_native_code_and_counts_every_instruction() {
    let mut vcpu = vcpu(1000, DATA);
    let mut attempted = 0;
    // The batch ends inside the loop.
    assert!(matches!(
        vcpu.step_insns(701, None, &mut attempted),
        Ok(None)
    ));
    assert_eq!(vcpu.instruction_count(), 701);
    assert_eq!(vcpu.current_pc(), CODE + 4);
    // It ends in front of `until`, or at once if that is the next one.
    let until = CODE + 6 * 4;
    for _ in 0..2 {
        assert!(matches!(
            vcpu.step_insns(10_000, Some(until), &mut attempted),
            Ok(None)
        ));
        assert_eq!(vcpu.instruction_count(), 706);
        assert_eq!(vcpu.current_pc(), until);
    }
    // The system call completes.
    assert!(matches!(
        vcpu.step_insns(1 << 20, None, &mut attempted),
        Ok(Some(VcpuExit::SystemCall))
    ));
    assert_eq!(attempted, CODE + LOOP_LENGTH * 4);
    assert_eq!(vcpu.instruction_count(), 1000 * LOOP_LENGTH + 1);
    assert!(matches!(
        vcpu.trap,
        Some(UserTrap::Syscall { pc, len: 4, .. }) if pc == CODE + 7 * 4
    ));
    assert_eq!(vcpu.cpu.core().regs[4], 1000 * 1001 / 2);
    assert_eq!(vcpu.cpu.jit_native_executions() > 0, is_native(&vcpu));
}

#[test]
fn a_store_without_permission_stops_a_batch_at_itself() {
    let mut vcpu = vcpu(1000, DATA);
    let mut attempted = 0;
    assert!(matches!(
        vcpu.step_insns(70 * LOOP_LENGTH, None, &mut attempted),
        Ok(None)
    ));
    vcpu.cpu.core_mut().regs[1] = READ_ONLY as u32;
    let offset = vcpu.cpu.core().regs[2];
    let error = vcpu.step_insns(1000, None, &mut attempted).unwrap_err();
    let Error::GuestAccess(fault) = error else {
        panic!("{error:?}");
    };
    assert_eq!(fault.address, READ_ONLY + u64::from(offset));
    assert_eq!(fault.kind, MemoryFaultKind::Permission);
    assert_eq!((attempted, vcpu.current_pc()), (CODE, CODE));
    assert_eq!(vcpu.instruction_count(), 70 * LOOP_LENGTH);
}

#[test]
fn the_recorder_sees_exclusive_accesses_that_complete() {
    let mut vcpu = vcpu(9, DATA);
    // ldrex r3, [r1]; strex r5, r0, [r1]; strex r5, r0, [r1]; svc #0
    let words = [0xe191_3f9fu32, 0xe181_5f90, 0xe181_5f90, 0xef00_0000];
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let memory = vcpu.cpu.space().mem.clone();
    memory.write_slice(&code, GuestAddress(CODE)).unwrap();
    memory.write_obj(7u32, GuestAddress(DATA)).unwrap();
    vcpu.set_mem_recording(true);
    let mut attempted = 0;
    assert!(matches!(
        vcpu.step_insns(4, None, &mut attempted),
        Ok(Some(VcpuExit::SystemCall))
    ));
    // The second store has no reservation.
    assert_eq!(vcpu.cpu.core().regs[5], 1);
    let mut records = Vec::new();
    vcpu.drain_mem_records(&mut records);
    let accesses: Vec<_> = records
        .iter()
        .filter(|record| record.access != MemAccess::Exec)
        .map(|record| (record.access, record.addr, record.size, record.value))
        .collect();
    assert_eq!(
        accesses,
        [
            (MemAccess::Read, DATA, 4, 7),
            (MemAccess::Write, DATA, 4, 9)
        ]
    );
}

#[test]
fn the_recorder_sees_every_access_of_a_batch() {
    let mut vcpu = vcpu(200, DATA);
    let mut attempted = 0;
    assert!(matches!(
        vcpu.step_insns(100 * LOOP_LENGTH, None, &mut attempted),
        Ok(None)
    ));
    vcpu.set_mem_recording(true);
    assert!(matches!(
        vcpu.step_insns(100 * LOOP_LENGTH, None, &mut attempted),
        Ok(None)
    ));
    let mut records = Vec::new();
    vcpu.drain_mem_records(&mut records);
    for access in [MemAccess::Read, MemAccess::Write] {
        let count = records
            .iter()
            .filter(|record| record.access == access)
            .count();
        assert_eq!(count, 100, "{access:?}");
    }
}
