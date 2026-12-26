//! Hot native execution through real 2/4-CPU scheduling and file restoration.
use super::*;
use crate::vcpu::DEFAULT_RETIREMENT_QUANTUM;

fn source(count: u8) -> Fixture {
    source_with_clock(count, ClockMode::Retired)
}

fn source_with_clock(count: u8, clock: ClockMode) -> Fixture {
    let mut source = Fixture::with_clock(count, clock);
    for id in 1..count {
        assert_eq!(
            source
                .cluster()
                .request_on(u64::from(id), CODE, u64::from(id), 0x3c5)
                .unwrap(),
            0
        );
    }
    source.vm.route_interprocessor_requests().unwrap();
    for (index, word) in [0x9100_0529u32, 0x17ff_ffff].iter().enumerate() {
        // ADD X9,X9,#1; B CODE
        source
            .vm
            .guest_mem
            .memory()
            .write_slice(&word.to_le_bytes(), GuestAddress(CODE + index as u64 * 4))
            .unwrap();
    }
    source
}

fn assert_progress(vm: &Vmm, count: u8, rounds: u64, hot: bool) {
    assert_eq!(vm.coordinator.cursor, 0);
    assert_eq!(
        vm.coordinator.retired,
        u64::from(count) * rounds * DEFAULT_RETIREMENT_QUANTUM
    );
    for cpu in &vm.vcpus {
        assert_eq!(cpu.instruction_count(), rounds * DEFAULT_RETIREMENT_QUANTUM);
        let CpuState::Aarch64(state) = cpu.get_state().unwrap() else {
            panic!()
        };
        assert_eq!(state.regs.pc, CODE);
        assert_eq!(state.regs.x[9], rounds * DEFAULT_RETIREMENT_QUANTUM / 2);
        if hot {
            assert!(cpu.bounded_native_test_count() > 0);
        }
    }
}

/// Run a turn on every CPU and check what each iteration of the loop added.
#[cfg(feature = "debug")]
fn run_loops(vm: &mut Vmm, added_per_loop: u64, case: &str) {
    let counters = |vm: &Vmm| {
        let mut counters = Vec::new();
        for cpu in &vm.vcpus {
            let CpuState::Aarch64(state) = cpu.get_state().unwrap() else {
                panic!()
            };
            assert_eq!(state.regs.pc, CODE, "{case}");
            counters.push((state.regs.x[9], cpu.instruction_count()));
        }
        counters
    };
    let before = counters(vm);
    for _ in &before {
        assert!(vm.execute_turn().unwrap().is_none(), "{case}");
    }
    for ((sum, retired), (new_sum, new_retired)) in before.into_iter().zip(counters(vm)) {
        let loops = (new_retired - retired) / 2;
        assert!(loops > 0, "{case}");
        assert_eq!(new_sum - sum, added_per_loop * loops, "{case}");
    }
}

#[cfg(feature = "debug")]
#[test]
fn a_debugger_write_replaces_hot_code_on_every_cpu() {
    // The two clocks use different native tiers. Only the one for the retired
    // clock compares the code before each entry.
    for (clock, count) in [
        (ClockMode::Wall, 1),
        (ClockMode::Wall, 2),
        (ClockMode::Retired, 1),
        (ClockMode::Retired, 2),
    ] {
        let case = format!("{clock:?}, {count} CPUs");
        let mut source = source_with_clock(count, clock);
        run_loops(&mut source.vm, 1, &case);
        for cpu in &source.vm.vcpus {
            assert!(cpu.bounded_native_test_count() > 0, "{case}");
        }

        // ADD X9,X9,#2
        let word = 0x9100_0929u32.to_le_bytes();
        assert!(source.vm.write_debug_memory(CODE, &word).unwrap());
        run_loops(&mut source.vm, 2, &case);
    }
}

/// A longer turn interprets less at its end. Other CPUs, a retired clock and
/// scheduled checkpoints need short turns.
#[test]
fn only_a_lone_cpu_with_a_wall_clock_gets_a_long_turn() {
    for (clock, count, turn) in [
        (ClockMode::Wall, 1, coordinator::LONE_CPU_TURN),
        (ClockMode::Wall, 2, DEFAULT_RETIREMENT_QUANTUM),
        (ClockMode::Retired, 1, DEFAULT_RETIREMENT_QUANTUM),
    ] {
        let mut source = source_with_clock(count, clock);
        for turns in 1..=3 {
            assert!(source.vm.execute_turn().unwrap().is_none());
            let retired = source.vm.coordinator.retired;
            assert_eq!(retired, turns * turn, "{clock:?}, {count} CPUs");
        }
    }
}

#[test]
fn native_two_and_four_cpu_file_continuations_preserve_fairness_counters_and_hot_execution() {
    for count in [2, 4] {
        let mut source = source(count);
        for _ in 0..count {
            assert!(source.vm.execute_turn().unwrap().is_none());
        }
        assert_progress(&source.vm, count, 1, true);
        let saved = source.vm.take_snapshot_bundle(0).unwrap();
        let path = source.kernel.with_extension("bounded-native.rxc");
        saved.save(&path).unwrap();
        let loaded = crate::snapshot::SnapshotBundle::load(&path).unwrap();
        let mut target = Fixture::with_clock(count, ClockMode::Retired);
        target.vm.restore_snapshot_bundle(&loaded).unwrap();
        assert_progress(&target.vm, count, 1, false);
        for cpu in &target.vm.vcpus {
            assert_eq!(cpu.bounded_native_test_count(), 0);
        }
        for _ in 0..count {
            assert!(target.vm.execute_turn().unwrap().is_none());
        }
        assert_progress(&target.vm, count, 2, true);
        for _ in 0..count {
            assert!(source.vm.execute_turn().unwrap().is_none());
        }
        assert_eq!(
            format!("{:?}", target.vm.capture_cpu_states().unwrap()),
            format!("{:?}", source.vm.capture_cpu_states().unwrap())
        );
        assert_eq!(target.vm.coordinator, source.vm.coordinator);
        std::fs::remove_file(path).unwrap();
    }
}
