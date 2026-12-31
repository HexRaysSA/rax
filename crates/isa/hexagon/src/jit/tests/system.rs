//! System instructions with code in regions, against the interpreter.
use super::census::NATIVE_SYSTEM;
use super::runs::{Engine, Machine, Mode, Program};
use super::services::{
    Instruction, instructions, prepare, prepare_monitor, prepare_registers, service, snapshot,
};
use super::*;
use crate::HexagonCore;
use crate::decode::TlbCommand;
use crate::hvm::mmu::AddressSpace;
use crate::hvm::trap_word;
use rax_contracts::VcpuExit;
use rax_core::error::Result;
use rax_devices_hexagon::subsystem::BASE;
use std::collections::{BTreeMap, BTreeSet};

/// Registers of the interrupt controller of the board and of a timer frame.
const CONTROLLER: u64 = BASE + 0x1_0000;
const FRAMES: u64 = BASE + 0x2_1000;
/// Bits of SSR, CCR and SYSCFG.
const UM: u32 = 1 << 16;
const EX: u32 = 1 << 17;
const IE: u32 = 1 << 18;
const GIE: u32 = 1 << 4;
const LOCKS: [TlbCommand; 2] = [TlbCommand::AcquireTlb, TlbCommand::AcquireK0];
const UNLOCKS: [TlbCommand; 2] = [TlbCommand::ReleaseTlb, TlbCommand::ReleaseK0];

/// Give the Monitor more chances to run than `prepare`, and lines, masks and
/// locks to its instructions.
fn open_monitor(cpu: &mut HexagonVcpu, core: &HexagonCore, random: &mut Random) {
    let ssr = cpu.hardware().expect("Monitor").read(6);
    if random.below(2) == 0 {
        // The controller and the timers of the board.
        let mut hw = core.hardware(0).expect("thread of a core");
        for index in (0..18).chain(19..=20).chain(21..56) {
            hw.write(index, cpu.hardware().expect("Monitor").read(index));
        }
        for index in 0..4 {
            hw.write_guest(index, random.word());
        }
        cpu.hardware = Some(hw);
        board(cpu, random);
    }
    open_lines(cpu, ssr, random);
}

/// The part that all threads of a core have in common. The bits of `ssr` that
/// have no choice here stay.
fn open_lines(cpu: &mut HexagonVcpu, ssr: u32, random: &mut Random) {
    let hw = cpu.hardware.as_deref_mut().expect("Monitor");
    let thread = hw.read(8) as u8; // HTID
    let mode = [0, 0, EX, UM | EX, UM][random.below(5) as usize];
    let ie = random.below(2) as u32 * IE;
    hw.write(6, ssr & !(UM | EX | IE) | mode | ie);
    let gie = u32::from(random.below(4) != 0) * GIE;
    hw.write(18, random.below(2) as u32 * 0x40 | gie);
    // A guest handles its traps itself in some cases.
    hw.write(7, random.next() as u32 & random.next() as u32);
    hw.write(25, u32::from(random.below(4) == 0) << 8);
    // In half of the states, only the instruction can make a line due.
    let is_masked = random.below(2) == 0;
    let mut lines = || random.next() as u32 & random.next() as u32 & random.next() as u32;
    let (masked, disabled, pending) = (lines() | lines(), lines(), lines() & 0xffff);
    let masked = if is_masked { masked | pending } else { masked };
    hw.write_thread(10, thread, masked);
    hw.write_thread(2, thread, lines() << 16);
    hw.update_interrupt(true, disabled);
    hw.update_interrupt(false, hw.read(20) & 0xffff | pending);
    for command in LOCKS {
        // Another thread can have the lock.
        if random.below(4) == 0
            && !hw.lock_busy(command)
            && let Some(change) = hw.request_tlb(command, 0, 0).change
        {
            hw.publish_tlb(change);
        }
    }
    let entries = random.below(4);
    for _ in 0..entries {
        let entry = 0xc000_0000_0000_0000 | random.next() & 0x07ff_ffff_ffff_ffff;
        let reply = hw.request_tlb(TlbCommand::Write, random.below(4) as u32, entry);
        if let Some(change) = reply.change {
            hw.publish_tlb(change);
        }
    }
    // The registers of the CPU are those of the vector context, also if a
    // program cannot use them yet.
    hw.seed_vectors(hw.vector_index(), &cpu.regs);
    hw.project_clocks(&mut cpu.regs.c);
}

/// Requests in all states, and a timer that expires soon. The first revisions
/// do not have these devices.
fn board(cpu: &mut HexagonVcpu, random: &mut Random) {
    let hw = cpu.hardware.as_deref_mut().expect("Monitor");
    if hw.devices.is_none() {
        return;
    }
    for quarter in 0..4 {
        // Each request belongs to one of the groups.
        let routes = random.next() as u32 & 0x3333_3333 | 0x8888_8888;
        hw.write_device(CONTROLLER + 0x600 + 0x80 * quarter, routes);
    }
    hw.write_device(CONTROLLER + 0x280, random.next() as u32);
    hw.write_device(CONTROLLER + 0x100, random.next() as u32);
    if random.below(2) == 0 {
        hw.write_device(CONTROLLER + 0x480, random.next() as u32);
    }
    let ticks = 1 + random.below(3) as u32;
    hw.write_device(BASE + 0x40, 0x3f);
    hw.write_device(FRAMES + 0x28, ticks);
    hw.write_device(FRAMES + 0x2c, random.below(4) as u32);
}

/// The packet at which each region ends.
const BREAK: u32 = 0x6c20_c000; // { brkpt }

/// A second instruction for the packet of a transfer.
const ADDITION: u32 = 0xf31b_dc1a; // { r26 = add(r27,r28) }

/// Call `run` until it has executed `count` packets. It gets the number of
/// those that are left, like `step_regions`.
fn repeat(
    count: u64,
    mut run: impl FnMut(u64) -> Result<(u64, Option<VcpuExit>)>,
) -> Result<(u64, Option<VcpuExit>)> {
    let mut steps = 0;
    loop {
        let (executed, exit) = run(count - steps)?;
        steps += executed;
        if exit.is_some() || steps >= count {
            return Ok((steps, exit));
        }
    }
}

/// An instruction and its name, with a number if it is a service of the virtual
/// machine.
type Choice = (u32, (&'static str, u8));

/// How often each instruction ran in native code, and how often the vCPU had to
/// execute it.
type Executed = BTreeMap<(&'static str, u8), [u32; 2]>;

/// The code for one of the instructions.
struct Code {
    words: Vec<u32>,
    packets: u64,
    /// Whether another packet is behind it.
    is_followed: bool,
}

impl Code {
    /// A packet of one instruction, or of one with `ADDITION`. Native code for
    /// traps and returns is not at the start of a region, so these get the
    /// addition as a packet in front of them.
    fn new((word, (name, _)): Choice, random: &mut Random) -> Self {
        let mut words = vec![word];
        let mut packets = 1;
        let is_transfer = name.contains("tfr") || name.contains("swap");
        if is_transfer && word & 31 != 26 && random.below(4) == 0 {
            words = vec![word & !0x8000, ADDITION];
        } else if name.contains("trap") || name.contains("rte") {
            words = vec![ADDITION, word];
            packets = 2;
        }
        // The next packet shows an interrupt that has become due.
        let is_followed = random.below(3) == 0;
        if is_followed {
            words.push(ADDITION);
            packets += 1;
        }
        words.push(BREAK);
        Self {
            words,
            packets,
            is_followed,
        }
    }

    /// Execute the code in a region of the first machine and in the
    /// interpreter of the other one. Returns whether all of it was native.
    fn compare(&self, fast: &mut Machine, exact: &mut Machine, label: &str) -> bool {
        let cpu = &mut fast.cpu;
        let native = cpu.jit_stats().region_packets;
        cpu.begin_regions();
        let result = repeat(self.packets, |left| cpu.step_regions(left));
        let native = cpu.jit_stats().region_packets - native;
        let expected = repeat(self.packets, |_| {
            exact.cpu.step_counted().map(|exit| (1, exit))
        });
        assert_eq!(format!("{result:?}"), format!("{expected:?}"), "{label}");
        assert_eq!(snapshot(fast), snapshot(exact), "{label}");
        let vectors = |machine: &Machine| (machine.cpu.regs.v, machine.cpu.regs.q);
        assert!(vectors(fast) == vectors(exact), "{label}");
        native == self.packets
    }

    fn note(&self, executed: &mut Executed, name: (&'static str, u8), is_native: bool) {
        if !self.is_followed {
            let counts = executed.entry(name).or_insert([0; 2]);
            counts[usize::from(!is_native)] += 1;
        }
    }
}

/// Execute the instructions that `choose` returns in a region and in the
/// interpreter from many states.
fn sweep(
    isa: HexagonIsa,
    mode: Mode,
    turns: usize,
    mut random: Random,
    mut choose: impl FnMut(&mut Random) -> Choice,
) -> Executed {
    let core = HexagonCore::new(isa, 1).unwrap();
    let program = Program {
        mode,
        ..Program::new(isa, &[])
    };
    let mut machines = [Engine::Regions, Engine::Interpreter].map(|engine| program.start(engine));
    machines[0].cpu.jit.region_threshold = 1;
    let mut executed = BTreeMap::new();
    for turn in 0..turns {
        let choice = choose(&mut random);
        let code = Code::new(choice, &mut random);
        let words = &code.words;
        let seed = random.next();
        for machine in &mut machines {
            load(&machine.ram, CODE, words);
            prepare(machine, seed);
            machine.cpu.halted = false;
            if machine.cpu.hardware.is_some() {
                open_monitor(&mut machine.cpu, &core, &mut Random(!seed));
            }
        }
        let name = choice.1;
        let label = format!("{isa:?}, turn {turn}, {words:08x?}, {name:?}");
        let [fast, exact] = &mut machines;
        let is_native = code.compare(fast, exact, &label);
        code.note(&mut executed, name, is_native);
    }
    executed
}

/// The same with the threads of a core. They share many registers, the lines
/// and the translation buffer, and take locks from each other.
fn sweep_threads(
    isa: HexagonIsa,
    count: u8,
    turns: usize,
    mut random: Random,
    mut choose: impl FnMut(&mut Random) -> Choice,
) -> Executed {
    // MMUEN and ICEN. The code has no translation, and it changes in every turn.
    const FETCH: u32 = 0b11;
    let mut cores = [Engine::Regions, Engine::Interpreter].map(|engine| {
        let core = HexagonCore::new(isa, count).unwrap();
        let ram = memory();
        let thread = |id| {
            let mut cpu = core.vcpu(id, Arc::clone(&ram), Endianness::Little).unwrap();
            cpu.jit.enabled = engine != Engine::Interpreter;
            cpu.jit.verify = false;
            cpu.jit.region_threshold = 1;
            Machine {
                ram: Arc::clone(&ram),
                cpu,
                events: Vec::new(),
            }
        };
        (0..count.into()).map(thread).collect::<Vec<_>>()
    });
    let mut executed = BTreeMap::new();
    for turn in 0..turns {
        let choice = choose(&mut random);
        let code = Code::new(choice, &mut random);
        let words = &code.words;
        let id = random.below(count.into()) as usize;
        let seed = random.next();
        for threads in &mut cores {
            let random = &mut Random(seed);
            for thread in threads.iter_mut() {
                let is_free = random.below(3) != 0;
                let free = |cpu: &mut HexagonVcpu, (): &mut ()| {
                    let hw = cpu.hardware.as_deref_mut().expect("Monitor");
                    for command in UNLOCKS.into_iter().filter(|_| is_free) {
                        if let Some(change) = hw.request_tlb(command, 0, 0).change {
                            hw.publish_tlb(change);
                        }
                    }
                };
                thread.cpu.hold_core(free).unwrap();
            }
            let Machine { ram, cpu, .. } = &mut threads[id];
            load(ram, CODE, words);
            assert!(cpu.start_hardware_thread());
            prepare_registers(cpu, random);
            cpu.hold_core(|cpu, (): &mut ()| {
                let config = cpu.hardware().expect("Monitor").read(18);
                prepare_monitor(cpu, random);
                if random.below(4) == 0 {
                    board(cpu, random);
                }
                let ssr = cpu.hardware().expect("Monitor").read(6);
                open_lines(cpu, ssr, random);
                if random.below(4) == 0 {
                    // The owner of a lock keeps it.
                    let hw = cpu.hardware.as_deref_mut().expect("Monitor");
                    hw.write(18, config & !FETCH);
                }
            })
            .unwrap();
        }
        let name = choice.1;
        let label = format!("{isa:?}, turn {turn}, {words:08x?}, {name:?} in thread {id}");
        let [fast, exact] = &mut cores;
        let is_native = code.compare(&mut fast[id], &mut exact[id], &label);
        for (a, b) in fast.iter().zip(exact) {
            assert_eq!(a.cpu.monitor.get(), b.cpu.monitor.get(), "{label}");
        }
        code.note(&mut executed, name, is_native);
    }
    executed
}

/// One of these instructions with other operands.
fn vary(table: &[Instruction], random: &mut Random) -> Choice {
    let instruction = &table[random.below(table.len() as u64) as usize];
    (instruction.vary(random), (instruction.name, 0))
}

/// Instructions of [`NATIVE_SYSTEM`], and all traps and returns.
fn native_instructions() -> impl Fn(&mut Random) -> Choice {
    let mut table = instructions();
    table.retain(|instruction| NATIVE_SYSTEM.contains(&instruction.name));
    move |random| {
        if random.below(4) == 0 {
            return service(random);
        }
        vary(&table, random)
    }
}

/// Every instruction of [`NATIVE_SYSTEM`] ran in native code in at least
/// `least` states, and left its packet to the vCPU in as many other ones.
fn expect_native_instructions(counts: Executed, least: u32) {
    let mut executed: BTreeMap<_, [u32; 2]> = BTreeMap::new();
    for ((name, _), counts) in counts {
        let all = executed.entry(name).or_default();
        *all = [all[0] + counts[0], all[1] + counts[1]];
    }
    let natives: BTreeSet<_> = (executed.iter())
        .filter(|(_, counts)| counts[0] != 0)
        .map(|(&name, _)| name)
        .collect();
    let mut expected: BTreeSet<_> = NATIVE_SYSTEM.into_iter().collect();
    // `service` has other names for the traps.
    expected.remove("J2_rte");
    expected.remove("J2_trap1");
    expected.extend(["rte", "trap0", "trap1", "trap1 of a register"]);
    assert_eq!(natives, expected);
    for (name, counts) in &executed {
        if expected.contains(name) {
            // Nobody without the privilege can execute them, and the vCPU
            // handles a trap of a handler.
            let is_enough = counts.iter().all(|&count| count >= least);
            assert!(is_enough, "{name:?}: {counts:?}");
        }
    }
}

const SEED: u64 = 0x4cf5_ad43_2745_937f;

#[test]
fn system_instructions_of_a_monitor_equal_the_interpreter() {
    let choose = native_instructions();
    let mode = Mode::Monitor(&[]);
    let executed = sweep(HexagonIsa::V68, mode, 8_000, Random(SEED), choose);
    expect_native_instructions(executed, 6);
}

#[test]
fn system_instructions_of_threads_equal_the_interpreter() {
    let choose = native_instructions();
    let executed = sweep_threads(HexagonIsa::V68, 3, 4_000, Random(!SEED), choose);
    expect_native_instructions(executed, 2);
}

/// `RAX_HEXAGON_SEED` holds the seed and the number of hundreds of states for
/// each revision. The table also has the instructions that regions leave to
/// the vCPU.
#[test]
#[ignore = "takes a seed"]
fn system_instructions_with_another_seed_equal_the_interpreter() {
    let (mut seed, count) = chosen_seed();
    let table = instructions();
    let choose = |random: &mut Random| match random.below(4) {
        0 => service(random),
        _ => vary(&table, random),
    };
    let turns = 100 * count as usize;
    for isa in [
        HexagonIsa::V5,
        HexagonIsa::V60,
        HexagonIsa::V62,
        HexagonIsa::V65,
        HexagonIsa::V66,
        HexagonIsa::V68,
        HexagonIsa::V69,
    ] {
        seed = seed.rotate_left(17) ^ SEED;
        for mode in [
            Mode::User,
            Mode::Virtual(&[], AddressSpace::Bootstrap),
            Mode::Monitor(&[]),
        ] {
            sweep(isa, mode, turns, Random(seed), choose);
        }
        for threads in [2, HexagonCore::maximum_threads(isa)] {
            sweep_threads(isa, threads, turns, Random(!seed), choose);
        }
    }
}

#[test]
fn traps_and_services_of_a_virtual_machine_equal_the_interpreter() {
    const GUEST: [&str; 4] = ["G4_tfrgrcr", "G4_tfrgpcp", "G4_tfrgcrr", "G4_tfrgcpp"];
    const SERVICES: [u8; 8] = [0, 1, 3, 4, 14, 20, 21, 22];
    let mut table = instructions();
    table.retain(|instruction| GUEST.contains(&instruction.name));
    let mode = Mode::Virtual(&[], AddressSpace::Bootstrap);
    let choose = |random: &mut Random| match random.below(4) {
        0 => vary(&table, random),
        1 => service(random),
        _ => {
            let number = SERVICES[random.below(8) as usize];
            (trap_word(0, number), ("trap1", number))
        }
    };
    let executed = sweep(HexagonIsa::V68, mode, 8_000, Random(SEED), choose);
    let natives: BTreeSet<_> = (executed.iter())
        .filter(|(_, counts)| counts[0] != 0)
        .map(|(name, _)| *name)
        .collect();
    let expected = (GUEST.into_iter().map(|name| (name, 0)))
        .chain(SERVICES.map(|number| ("trap1", number)))
        .chain([("trap0", 0)])
        .collect();
    assert_eq!(natives, expected);
    for name in &expected {
        let counts = executed[name];
        assert!(counts[0] > 5 && counts[1] > 5, "{name:?}: {counts:?}");
    }
}
