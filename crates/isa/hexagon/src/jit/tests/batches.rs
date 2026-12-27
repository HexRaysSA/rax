//! `VCpu::step_insns` against as many calls of `VCpu::step_insn`.
use super::programs::*;
use super::runs::{Engine, Machine, Mode, Program, load_system, share};
use super::*;
use crate::hvm::mmu::AddressSpace;
use rax_core::sync::kick_bits;

/// What one call does. The address belongs to the packet of an exit or error.
type Stop = Option<(String, u64)>;

/// The definition of `step_insns`.
fn steps(cpu: &mut HexagonVcpu, budget: u64, until: Option<u64>) -> Stop {
    for step in 0..budget {
        let pc = cpu.current_pc();
        if until == Some(pc) || step != 0 && cpu.stop_ranges.contains(pc) {
            break;
        }
        match cpu.step_insn() {
            Ok(None) => {}
            result => return Some((format!("{result:?}"), pc)),
        }
    }
    None
}

fn batch(cpu: &mut HexagonVcpu, budget: u64, until: Option<u64>) -> Stop {
    let mut attempted = 0;
    match cpu.step_insns(budget, until, &mut attempted) {
        Ok(None) => None,
        result => Some((format!("{result:?}"), attempted)),
    }
}

/// Answer the read that the CPU waits for.
fn complete(machine: &mut Machine, value: u32) {
    if let Some(size) = machine.cpu.pending_mmio.as_ref().map(|read| read.size) {
        let bytes = value.to_le_bytes();
        machine.cpu.complete_io_in(&bytes[..usize::from(size)]);
    }
}

#[test]
fn random_batches_equal_single_steps() {
    let user = |code| Program::new(HexagonIsa::V68, code);
    let virtual_machine = |handler, map, code| Program {
        mode: Mode::Virtual(handler, map),
        ..user(code)
    };
    let table = AddressSpace::Table(0x8000);
    for (name, program, native) in [
        ("flow", user(FLOW), 90),
        ("calls", user(CALLS), 90),
        ("vectors", user(VECTOR_FILTER), 90),
        ("patch", user(PATCH), 1),
        ("device", user(DEVICE), 40),
        // The first iterations end with an access that is not aligned.
        (
            "fault",
            Program {
                ram: 0x20_0000,
                ..user(END_OF_RAM)
            },
            0,
        ),
        ("pages", virtual_machine(PAGER, table, PAGED_USER), 40),
        (
            "timer",
            virtual_machine(TICK, AddressSpace::Bootstrap, INTERRUPTED),
            90,
        ),
        (
            "system calls",
            virtual_machine(SERVICE, table, SYSTEM_CALLS),
            80,
        ),
        (
            "monitor",
            Program {
                mode: Mode::Monitor(MONITOR_EVENTS),
                ..user(MONITOR)
            },
            50,
        ),
    ] {
        let mut single = program.start(Engine::Interpreter);
        let mut batches = [Engine::Regions, Engine::Verified, Engine::Interpreter]
            .map(|engine| program.start(engine));
        for machine in std::iter::once(&mut single).chain(&mut batches) {
            match name {
                "pages" => load(&machine.ram, 0x8000, &[0xfe5, 0x9000]),
                "system calls" => load_system(&machine.ram),
                _ => {}
            }
        }
        let mut random = Random(0x51ab_93c7_0d2e_4f68);
        let mut visited = vec![u64::from(CODE)];
        let mut stopped = 0;
        let mut in_front_of_ranges = 0;
        for turn in 0..96 {
            // The last third of the turns has other stops from time to time.
            if turn >= 64 && turn % 4 == 0 {
                let ranges = Arc::new(StopRanges::new((0..random.below(3)).map(|_| {
                    let first = visited[random.below(visited.len() as u64) as usize];
                    (first, first + 4 * random.below(3))
                })));
                for machine in std::iter::once(&mut single).chain(&mut batches) {
                    assert!(machine.cpu.set_stop_ranges(&ranges));
                }
            }
            let budget = match turn % 5 {
                0 => random.below(4),
                1 => random.below(130),
                _ => random.below(2500),
            };
            // Most addresses are the start of a packet of the program.
            let known = visited[random.below(visited.len() as u64) as usize];
            let until = match random.below(8) {
                0..3 => None,
                3 => Some(known + 4),
                4 => Some(known | 1 << 32),
                _ => Some(known),
            };
            let value = random.next() as u32;
            let expected = steps(&mut single.cpu, budget, until);
            let pc = single.cpu.current_pc();
            stopped += u32::from(until == Some(pc));
            in_front_of_ranges += u32::from(single.cpu.stop_ranges.contains(pc));
            let ranges = &single.cpu.stop_ranges;
            let label =
                format!("{name}: turn {turn}, budget {budget}, stops {until:x?} and {ranges:x?}");
            for (index, machine) in batches.iter_mut().enumerate() {
                let result = batch(&mut machine.cpu, budget, until);
                assert_eq!(result, expected, "{label}, machine {index}");
                assert_eq!(machine.state(), single.state(), "{label}, machine {index}");
                if turn % 8 == 7 {
                    assert!(
                        machine.memory(program.ram) == single.memory(program.ram),
                        "{label}, machine {index}"
                    );
                }
                complete(machine, value);
            }
            complete(&mut single, value);
            for _ in 0..3 {
                visited.push(single.cpu.current_pc());
                let last = visited.len() as u64;
                visited.swap_remove(random.below(last) as usize);
                visited.push(single.cpu.current_pc());
            }
        }
        assert!(stopped > 10, "{name}: {stopped} stops at the address");
        assert!(in_front_of_ranges > 4, "{name}: {in_front_of_ranges} stops");
        let [regions, verified, _] = &batches;
        let stats = regions.cpu.jit_stats();
        assert!(share(regions) >= native, "{name}: {stats:?}");
        let verified = verified.cpu.jit_stats().verified_packets;
        assert!(verified != 0 || native == 0, "{name}");
    }
}

#[test]
fn a_batch_runs_code_that_its_caller_replaced() {
    let program = Program::new(HexagonIsa::V68, DOT_PRODUCT);
    let mut code = DOT_PRODUCT.to_vec();
    let mut single = program.start(Engine::Interpreter);
    let mut regions = program.start(Engine::Regions);
    for turn in 0..40 {
        // { r6 += mpyi(r4,r5) } becomes { r6 -= mpyi(r4,r5) } and back.
        code[13] = 0xef04_4506 ^ (turn & 1) << 23;
        for machine in [&mut single, &mut regions] {
            load(&machine.ram, CODE, &code);
        }
        assert_eq!(steps(&mut single.cpu, 997, None), None);
        assert_eq!(batch(&mut regions.cpu, 997, None), None);
        assert_eq!(regions.state(), single.state(), "turn {turn}");
    }
    let stats = regions.cpu.jit_stats();
    assert!(share(&regions) > 90, "{stats:?}");
}

#[test]
fn most_packets_of_short_batches_run_in_regions() {
    let program = Program::new(HexagonIsa::V68, DOT_PRODUCT);
    let mut single = program.start(Engine::Interpreter);
    let mut regions = program.start(Engine::Regions);
    for budget in [1000, 5, 12, 30] {
        let before = regions.cpu.jit_stats().region_packets;
        for _ in 0..100 {
            assert_eq!(steps(&mut single.cpu, budget, None), None);
            assert_eq!(batch(&mut regions.cpu, budget, None), None);
        }
        assert_eq!(regions.state(), single.state(), "{budget} packets");
        let native = regions.cpu.jit_stats().region_packets - before;
        assert!(native > 60 * budget, "{native} for {budget} packets");
    }
}

/// A region with the stop address goes away, and the ones that follow it do
/// not pass the address. Other runs are free to do so again.
#[test]
fn a_stop_address_ends_every_iteration_of_a_native_loop() {
    // { r1 = add(r1,#1) }  { r0 = add(r0,#1) }  { r2 = xor(r0,r1) }  { jump CODE }
    let code = [0xb001_c021, 0xb000_c020, 0xf160_c102, 0x59ff_fffa];
    let mut machine = Program::new(HexagonIsa::V68, &code).start(Engine::Regions);
    let cpu = &mut machine.cpu;
    let mut expected = 0;
    for iteration in 0..400 {
        let stop = u64::from(CODE) + 4 * (iteration / 20 % 4);
        // The first call goes to the address, the others around the loop.
        expected += (stop.wrapping_sub(cpu.current_pc()) / 4) % 4;
        assert_eq!(batch(cpu, 1 << 20, Some(stop)), None);
        assert_eq!(cpu.current_pc(), stop);
        assert_eq!(cpu.instruction_count(), expected, "{iteration}");
        assert_eq!(batch(cpu, 1, None), None);
        assert_eq!(batch(cpu, 1 << 20, Some(stop)), None);
        expected += 4;
        assert_eq!(cpu.current_pc(), stop);
        assert_eq!(cpu.instruction_count(), expected, "{iteration}");
    }
    let before = cpu.jit_stats();
    let packets = cpu.instruction_count();
    assert_eq!(batch(cpu, 100_000, None), None);
    assert_eq!(cpu.instruction_count() - packets, 100_000);
    let stats = cpu.jit_stats();
    assert!(stats.region_packets - before.region_packets > 99_000);
    assert!(before.region_packets > 0, "{before:?}");
}

#[test]
fn a_request_of_another_thread_ends_a_batch() {
    const BUDGET: u64 = 1 << 20;
    for engine in [Engine::Regions, Engine::Interpreter] {
        let mut machine = Program::new(HexagonIsa::V68, CALLS).start(engine);
        let cpu = &mut machine.cpu;
        let kick = cpu.kick_handle();
        let mut run = |bits, budget| {
            let before = cpu.instruction_count();
            kick.clear(!0);
            kick.raise(bits);
            assert_eq!(batch(cpu, budget, None), None);
            cpu.instruction_count() - before
        };
        // The vCPU itself handles what these announce.
        assert_eq!(run(kick_bits::RUN_NOTIFICATIONS, 50_000), 50_000);
        // A pending request does not keep the vCPU from any progress.
        let packets = run(kick_bits::STOP, BUDGET);
        assert!((1..BUDGET / 16).contains(&packets), "{packets} packets");
    }
}
