use super::{arm, riscv64, x86_64};
use crate::aarch32::A32UserCpu;
use crate::aarch64::A64UserCpu;
use crate::riscv64::RvUserCpu;
use crate::x86_64::{RESERVED_PHYS, X86UserCpu};
use rax_user_core::mm::{AddressSpace, SpaceConfig};

fn check_packet<C>(
    mut cpu: C,
    pack: fn(&C) -> Vec<u8>,
    unpack: fn(&mut C, &[u8]) -> bool,
    size: usize,
    pc_offset: usize,
    pc_width: usize,
) {
    let original = pack(&cpu);
    assert_eq!(original.len(), size);

    let mut packet = original.clone();
    let pc = 0x1234_5678_u64.to_le_bytes();
    packet[pc_offset..pc_offset + pc_width].copy_from_slice(&pc[..pc_width]);

    assert!(!unpack(&mut cpu, &packet[..size - 1]));
    assert_eq!(pack(&cpu), original);

    assert!(unpack(&mut cpu, &packet));
    assert_eq!(pack(&cpu), packet);
}

#[test]
fn register_packets_preserve_pc_offsets_and_reject_short_writes() {
    let space = AddressSpace::new(SpaceConfig {
        va_limit: 1 << 32,
        arena_bytes: 64 << 20,
        reserved_phys: RESERVED_PHYS.to_vec(),
    })
    .unwrap();

    check_packet(
        X86UserCpu::new(&space),
        x86_64::pack_x86_user,
        x86_64::unpack_x86_user,
        164,
        16 * 8,
        8,
    );
    check_packet(
        A64UserCpu::new(&space),
        arm::pack_a64_user,
        arm::unpack_a64_user,
        268,
        32 * 8,
        8,
    );
    check_packet(
        A32UserCpu::new(&space),
        arm::pack_a32_user,
        arm::unpack_a32_user,
        68,
        15 * 4,
        4,
    );
    check_packet(
        RvUserCpu::new(&space, Default::default()),
        riscv64::pack_rv64_user,
        riscv64::unpack_rv64_user,
        264,
        32 * 8,
        8,
    );
}
