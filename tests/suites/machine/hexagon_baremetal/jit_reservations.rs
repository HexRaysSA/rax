//! Exercise actual LL/SC native entry, including competition with direct
//! execution. V69 §5.12 defines the success predicate and reserved width.
use super::*;

const LEVELS: [OptLevel; 3] = [OptLevel::O0, OptLevel::O1, OptLevel::O2];

fn issue(cpu: &mut HexagonVcpu, level: OptLevel) {
    let before = cpu.jit_stats();
    assert!(cpu.step_jit(level).unwrap().is_none());
    let after = cpu.jit_stats();
    let enabled = std::env::var_os("RAX_NO_JIT").is_none();
    assert_eq!(
        after.native_packets - before.native_packets,
        u64::from(enabled),
        "{level:?} {after:?}"
    );
    if enabled {
        assert_eq!(after.fallbacks, before.fallbacks);
    }
}

#[test]
fn competing_native_and_direct_store_conditionals_publish_one_complete_value() {
    for endian in [Endianness::Little, Endianness::Big] {
        for level in LEVELS {
            for (ll, sc) in [(LL_W, SC_W), (LL_D, SC_D)] {
                for (other_native, other_data) in [(false, B), (true, B), (true, INITIAL)] {
                    let (mut a, mut b, memory) = prepare(ll, sc, other_data, endian);
                    issue(&mut a, level);
                    if other_native {
                        issue(&mut b, level);
                    } else {
                        step(&mut b);
                    }
                    assert_eq!(regs(&a).r[4], INITIAL as u32);
                    if ll == LL_D {
                        assert_eq!(regs(&a).r[5], (INITIAL >> 32) as u32);
                    }
                    let start = std::sync::Barrier::new(2);
                    std::thread::scope(|scope| {
                        scope.spawn(|| {
                            start.wait();
                            issue(&mut a, level);
                        });
                        start.wait();
                        if other_native {
                            issue(&mut b, level);
                        } else {
                            step(&mut b);
                        }
                    });
                    let value = match (regs(&a).p[0], regs(&b).p[0]) {
                        (0xff, 0) => A,
                        (0, 0xff) => other_data,
                        flags => panic!("{level:?} {endian:?} predicates {flags:?}"),
                    };
                    assert_eq!(data(&memory, ll, endian), masked(ll, value));
                    assert_eq!(a.instruction_count(), 2);
                    assert_eq!(b.instruction_count(), 2);
                }
            }
        }
    }
}

#[test]
fn failed_conditionals_skip_address_probes_consume_the_right_and_leave_bytes_intact() {
    for level in LEVELS {
        for (ll, sc, wrong_size) in [(LL_W, SC_W, SC_D), (LL_D, SC_D, SC_W)] {
            // Different size, different aligned page offset, or an unaligned
            // and unmapped address. A nonmatching SC performs no access.
            for (word, other) in [
                (wrong_size, DATA as u32),
                (sc + 0x50000, 0x4008),
                (sc + 0x50000, 0x4001),
            ] {
                let (mut a, _, memory) = prepare(ll, word, B, Endianness::Little);
                let mut initial = seed(A);
                initial.r[6] = other;
                a.set_state(&CpuState::hexagon(initial)).unwrap();
                memory
                    .write_slice(&sc.to_le_bytes(), GuestAddress(0x1008))
                    .unwrap();
                issue(&mut a, level);
                issue(&mut a, level);
                assert_eq!(regs(&a).p[0], 0);
                issue(&mut a, level);
                assert_eq!(regs(&a).p[0], 0);
                assert_eq!(data(&memory, LL_D, Endianness::Little), INITIAL);
            }
        }
    }
}

#[test]
fn native_reservations_survive_faults_and_observe_same_value_interference() {
    for level in LEVELS {
        for (ll, sc) in [(LL_W, SC_W), (LL_D, SC_D)] {
            for conflict in [false, true] {
                let (mut a, mut b, memory) = prepare(ll, 0x9206_c004, INITIAL, Endianness::Little);
                let mut initial = seed(A);
                initial.r[6] = 0x4000;
                a.set_state(&CpuState::hexagon(initial)).unwrap();
                issue(&mut a, level);
                assert!(a.step_jit(level).is_err());
                assert_eq!(a.current_pc(), 0x1004);
                assert_eq!(a.instruction_count(), 1);
                if conflict {
                    memory
                        .write_slice(&WORD.to_le_bytes(), GuestAddress(0x1020))
                        .unwrap();
                    b.set_current_pc(0x1020).unwrap();
                    issue(&mut b, level);
                }
                // The ALU writes R2 in the same packet as the SC. Its
                // source still comes from the state before that write.
                memory
                    .write_slice(&0x7800_40e2u32.to_le_bytes(), GuestAddress(0x1004))
                    .unwrap();
                memory
                    .write_slice(&sc.to_le_bytes(), GuestAddress(0x1008))
                    .unwrap();
                issue(&mut a, level);
                assert_eq!(regs(&a).r[2], 7);
                assert_eq!(regs(&a).p[0], if conflict { 0 } else { 0xff });
                assert_eq!(
                    data(&memory, ll, Endianness::Little),
                    masked(ll, if conflict { INITIAL } else { A })
                );
            }
        }
    }
}

#[test]
fn duplicate_load_result_cannot_replace_the_live_reservation() {
    // Compose the two words by hand. LLVM rejects the overlapping
    // destinations. The raw packet faults only if both writers fire.
    use rax::vm::vcpu::VcpuExit;
    for level in LEVELS {
        for (ll, sc) in [(LL_W, SC_W), (LL_D, SC_D)] {
            for active in [false, true] {
                let (mut cpu, _, memory) = prepare(ll, 0x7e20_40e4, B, Endianness::Little);
                let mut initial = seed(A);
                initial.p[1] = u8::from(active);
                initial.r[6] = DATA as u32 + 8;
                cpu.set_state(&CpuState::hexagon(initial)).unwrap();
                // { if (p1) r4=#7; r4 (or r5:4) = memX_locked(r6) }
                memory
                    .write_slice(&(ll + 0x50000).to_le_bytes(), GuestAddress(0x1008))
                    .unwrap();
                issue(&mut cpu, level);
                let before = regs(&cpu);
                if active {
                    assert!(matches!(
                        cpu.step_jit(level).unwrap(),
                        Some(VcpuExit::Exception(0x1d))
                    ));
                    assert_eq!(regs(&cpu).r, before.r);
                    assert_eq!(cpu.current_pc(), 0x1004);
                } else {
                    issue(&mut cpu, level);
                    assert_eq!(cpu.current_pc(), 0x100c);
                }
                // Retry a failed packet with a matching SC, or execute
                // the same SC after a successful LL of a different line.
                memory
                    .write_slice(&sc.to_le_bytes(), GuestAddress(cpu.current_pc()))
                    .unwrap();
                issue(&mut cpu, level);
                assert_eq!(regs(&cpu).p[0], if active { 0xff } else { 0 });
                assert_eq!(
                    data(&memory, ll, Endianness::Little),
                    masked(ll, if active { A } else { INITIAL })
                );
            }
        }
    }
}
