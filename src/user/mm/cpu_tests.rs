use super::{AddressSpace, Mapping, PAGE_SIZE, Perms, SpaceConfig};

const BASE: u64 = 0x1_0000;
const RW: Perms = Perms::READ.union(Perms::WRITE);

fn space() -> AddressSpace {
    AddressSpace::new(SpaceConfig {
        va_limit: 1 << 32,
        arena_bytes: 64 * PAGE_SIZE,
        reserved_phys: Vec::new(),
    })
    .unwrap()
}

#[test]
fn private_copy_cpu_stores_after_cached_reads_acquire_charge_in_x86_and_aarch64() {
    use crate::isa::arm::common::cpu::ArmCpu;
    use crate::user::cpu::aarch64::{A64Exit, A64UserCpu};
    use crate::user::cpu::x86_64::{RESERVED_PHYS, X86Exit, X86UserCpu};
    const CODE: u64 = 0x4_0000;
    for compat in [false, true] {
        let space = AddressSpace::new(SpaceConfig {
            va_limit: 1 << 32,
            arena_bytes: 64 * PAGE_SIZE,
            reserved_phys: RESERVED_PHYS.to_vec(),
        })
        .unwrap();
        space.map(BASE, PAGE_SIZE, Mapping::anonymous(RW)).unwrap();
        space.track_private_copies(BASE, PAGE_SIZE).unwrap();
        space
            .map(
                CODE,
                PAGE_SIZE,
                Mapping::anonymous(Perms::READ | Perms::EXEC),
            )
            .unwrap();
        // mov eax,[ebx/rbx]; mov [ebx/rbx],eax; int3 -- identical-value store.
        space
            .write_raw(CODE, &[0x8B, 0x03, 0x89, 0x03, 0xCC])
            .unwrap();
        let mut cpu = X86UserCpu::new(&space);
        cpu.set_compat(compat);
        cpu.vcpu_mut().user_regs_mut().rip = CODE;
        cpu.vcpu_mut().user_regs_mut().rbx = BASE;
        assert!(matches!(cpu.run(), X86Exit::Event(event) if event.vector == 3));
        assert_eq!(space.acquired_private_bytes(BASE, PAGE_SIZE), PAGE_SIZE);
    }
    let space = space();
    space.map(BASE, PAGE_SIZE, Mapping::anonymous(RW)).unwrap();
    space.track_private_copies(BASE, PAGE_SIZE).unwrap();
    space
        .map(
            CODE,
            PAGE_SIZE,
            Mapping::anonymous(Perms::READ | Perms::EXEC),
        )
        .unwrap();
    // ldr x0,[x1]; str x0,[x1]; svc #0.
    let code: Vec<u8> = [0xF940_0020u32, 0xF900_0020, 0xD400_0001]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    space.write_raw(CODE, &code).unwrap();
    let mut cpu = A64UserCpu::new(&space);
    cpu.core_mut().set_pc(CODE);
    cpu.core_mut().set_x(1, BASE);
    assert!(matches!(cpu.run(10), A64Exit::Svc { .. }));
    assert_eq!(space.acquired_private_bytes(BASE, PAGE_SIZE), PAGE_SIZE);
}

#[cfg(windows)]
#[test]
fn failed_rollback_blocks_checked_access_and_every_cpu_entry() {
    use crate::user::cpu::{
        aarch64::{A64Exit, A64UserCpu},
        arm::{A32Exit, A32UserCpu},
        riscv64::{RvExit, RvUserCpu},
        x86_64::{X86Exit, X86UserCpu},
    };
    let space = AddressSpace::new(SpaceConfig {
        va_limit: 1 << 32,
        arena_bytes: 2 * super::EXTENT,
        reserved_phys: Vec::new(),
    })
    .unwrap();
    // CPU creation can cache the host RAM pointer before quarantine.
    let mut x86 = X86UserCpu::new(&space);
    let mut a64 = A64UserCpu::new(&space);
    let mut rv = RvUserCpu::new(&space, Default::default());
    let mut a32 = A32UserCpu::new(&space);
    space.fail_windows_rollback();
    assert!(matches!(x86.run(), X86Exit::Internal(_)));
    assert!(matches!(x86.step(), X86Exit::Internal(_)));
    assert!(matches!(a64.run(1), A64Exit::Internal(_)));
    assert!(matches!(rv.run(1), RvExit::Internal(_)));
    assert!(matches!(a32.run(1), A32Exit::Internal(_)));
    assert!(matches!(a32.step_instruction(), Some(A32Exit::Internal(_))));
}
