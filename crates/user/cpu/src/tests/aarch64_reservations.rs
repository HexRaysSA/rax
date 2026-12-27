//! Observable exclusive rights across real user CPU/address-space adapters.
use super::*;
use crate::aarch64::UserArmMemory;
use rax_model_arm::common::cpu::AccessType;
use rax_model_arm::common::memory::{ArmMemory, MemoryError};

fn thread(space: &AddressSpace, pc: u64) -> A64UserCpu {
    let mut cpu = A64UserCpu::new(space);
    cpu.core_mut().set_pc(pc);
    cpu.core_mut().set_x(1, DATA);
    cpu
}

fn shared_space() -> AddressSpace {
    space(&words(&[A64_LDXR_X0_X1, A64_STXR_W2_X0_X1, A64_STR_X0_X1]))
}

#[test]
fn identical_and_aba_peer_stores_revoke_the_other_threads_rights() {
    for values in [&[0u64][..], &[99u64, 0][..]] {
        let shared = shared_space();
        let mut a = thread(&shared, CODE);
        let mut b = thread(&shared, CODE + 8);
        assert_eq!(a.run(1), A64Exit::Yield);
        a.core_mut().set_x(0, 123);
        for &value in values {
            b.core_mut().set_pc(CODE + 8);
            b.core_mut().set_x(0, value);
            assert_eq!(b.run(1), A64Exit::Yield);
        }
        assert_eq!(a.run(1), A64Exit::Yield);
        assert_eq!(a.core().get_x(2), 1, "values={values:?}");
        let mut bytes = [0; 8];
        shared.read(DATA, &mut bytes).unwrap();
        assert_eq!(bytes, [0; 8]);
    }
}

/// Two host threads, as in a parallel process. The value that the load read is
/// back when the store runs, so comparing values cannot notice the other thread.
#[test]
fn stores_of_a_parallel_thread_revoke_the_reservation_of_native_code() {
    use rax_core::time::{Duration, Instant};
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Address of the number of completed changes, in another granule.
    const CHANGES: u64 = DATA + 0x800;
    const ROUNDS: u64 = 64;
    const BATCHES: usize = 2000;
    /// Rounds in which the location changed between the load and the store.
    const ENOUGH: u64 = 500;
    let program = [
        0xc85f_fc20, // ldaxr x0, [x1]
        0xf940_00c4, // ldr x4, [x6]
        0xd281_f407, // mov x7, #4000
        0x9b08_7d08, // mul x8, x8, x8
        0x9b08_7d08,
        0x9b08_7d08,
        0x9b08_7d08,
        0x9b08_7d08,
        0x9b08_7d08,
        0x9b08_7d08,
        0x9b08_7d08,
        0xf100_04e7, // subs x7, x7, #1
        0x54ff_fee1, // b.ne .-36
        0xf940_00c5, // ldr x5, [x6]
        0xc802_fc20, // stlxr w2, x0, [x1]
        0xcb04_00a5, // sub x5, x5, x4
        // The second change after the first `ldr` began after the `ldaxr`.
        0xf100_08bf, // cmp x5, #2
        0x5400_0083, // b.lo .+16
        0x9100_056b, // add x11, x11, #1
        0x3500_0042, // cbnz w2, .+8
        0x9100_058c, // add x12, x12, #1
        0xf100_054a, // subs x10, x10, #1
        0x54ff_fd41, // b.ne .-88
        A64_SVC_0,
    ];
    let shared = space(&words(&program));
    let mut cpu = thread(&shared, CODE);
    cpu.core_mut().set_x(6, CHANGES);
    cpu.core_mut().set_x(8, 3);
    // Every guest thread has a CPU before it starts. Native code of an x86-64 host
    // compares only the value while there is no second one.
    let _peer = thread(&shared, CODE);
    let stopped = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let _participant = shared.ebr_domain().register();
            let mut changes = 0u64;
            while !stopped.load(Ordering::Relaxed) {
                shared.write(DATA, &7u64.to_le_bytes()).unwrap();
                shared.write(DATA, &0u64.to_le_bytes()).unwrap();
                changes += 1;
                shared.write(CHANGES, &changes.to_le_bytes()).unwrap();
                let start = Instant::now();
                while start.elapsed() < Duration::from_micros(5) {
                    std::hint::spin_loop();
                }
            }
        });
        let _participant = shared.ebr_domain().register();
        for _ in 0..BATCHES {
            cpu.core_mut().set_pc(CODE);
            cpu.core_mut().set_x(10, ROUNDS);
            while cpu.run(1 << 20) == A64Exit::Yield {}
            if cpu.core().get_x(11) >= ENOUGH {
                break;
            }
        }
        stopped.store(true, Ordering::Relaxed);
    });
    let [observed, stored] = [11, 12].map(|register| cpu.core().get_x(register));
    assert_ne!(observed, 0, "the other thread never ran during a round");
    assert_eq!(stored, 0, "stores after one of {observed} changes");
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    assert_ne!(cpu.core().bounded_native_runs(), 0, "native code");
}

#[test]
fn a_tracked_address_space_writer_revokes_a_guest_reservation() {
    let shared = shared_space();
    let mut cpu = thread(&shared, CODE);
    assert_eq!(cpu.run(1), A64Exit::Yield);
    shared.write(DATA, &[0; 8]).unwrap();
    assert_eq!(cpu.run(1), A64Exit::Yield);
    assert_eq!(cpu.core().get_x(2), 1);
}

#[test]
fn a_successful_conditional_write_excludes_the_second_thread() {
    let shared = shared_space();
    let mut a = thread(&shared, CODE);
    let mut b = thread(&shared, CODE);
    for cpu in [&mut a, &mut b] {
        assert_eq!(cpu.run(1), A64Exit::Yield);
    }
    a.core_mut().set_x(0, 111);
    b.core_mut().set_x(0, 222);
    assert_eq!(a.run(1), A64Exit::Yield);
    assert_eq!(a.core().get_x(2), 0);
    assert_eq!(b.run(1), A64Exit::Yield);
    assert_eq!(b.core().get_x(2), 1);
    let mut bytes = [0; 8];
    shared.read(DATA, &mut bytes).unwrap();
    assert_eq!(u64::from_le_bytes(bytes), 111);
}

#[test]
fn the_next_reservation_granule_remains_independent() {
    for (offset, failed) in [(64, 0), (63, 1)] {
        let shared = shared_space();
        let mut cpu = thread(&shared, CODE);
        assert_eq!(cpu.run(1), A64Exit::Yield);
        shared.write(DATA + offset, &[0]).unwrap();
        assert_eq!(cpu.run(1), A64Exit::Yield);
        assert_eq!(cpu.core().get_x(2), failed, "offset={offset}");
    }
}

#[test]
fn equal_virtual_addresses_in_distinct_spaces_do_not_share_rights() {
    let first = shared_space();
    let second = shared_space();
    let mut a = thread(&first, CODE);
    let mut b = thread(&second, CODE + 8);
    assert_eq!(a.run(1), A64Exit::Yield);
    assert_eq!(b.run(1), A64Exit::Yield);
    assert_eq!(a.run(1), A64Exit::Yield);
    assert_eq!(a.core().get_x(2), 0);
}

#[test]
fn store_exclusive_rechecks_write_permissions_before_ram_mutation() {
    let shared = shared_space();
    let mut memory = UserArmMemory::new(shared.clone());
    assert_eq!(memory.read_exclusive(RODATA, 8).unwrap(), [0; 8]);
    assert!(matches!(
        memory.write_exclusive(RODATA, &[1; 8]),
        Err(MemoryError::Permission {
            access: AccessType::Write,
            ..
        })
    ));
    let mut bytes = [0; 8];
    shared.read(RODATA, &mut bytes).unwrap();
    assert_eq!(bytes, [0; 8]);
}

/// `RAX_JIT_VERIFY` repeats a run of native code only while no other thread can
/// see its stores.
#[test]
fn memory_has_concurrent_writers_while_another_thread_exists() {
    let shared = shared_space();
    let memory = UserArmMemory::new(shared.clone());
    let _other_process = thread(&shared_space(), CODE);
    assert!(!memory.has_concurrent_writers());
    let peer = thread(&shared, CODE);
    assert!(memory.has_concurrent_writers());
    drop(peer);
    assert!(!memory.has_concurrent_writers());
}
