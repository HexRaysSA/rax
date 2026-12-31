//! Instructions that the vCPU executes without a packet transaction, against
//! the transaction.
use super::census::SYSTEM;
use super::programs::{ATOMICS, LOCAL_MEMORY, LOCKED};
use super::runs::{Engine, Machine, Mode, Program, compare_with, share};
use super::*;
use crate::cpu::Service;
use crate::decode;
use crate::hardware::Event;
use crate::hvm::mmu::AddressSpace;
use crate::hvm::{Hvm, trap_word};
use crate::{HexagonCore, HexagonHardware};
use rax_core::error::MemoryAccessKind;
use std::collections::BTreeSet;

const RTE: u32 = 0x57e0_c000;
/// The bit that makes a `trap1` of a `trap0`.
const SERVICE_BIT: u32 = 0x0080_0000;
const HANDLERS: u32 = 0x1800;
/// COMPARE and CONTROL of the timer of a virtual machine.
const TIMER: u32 = 0xab00_0000;

/// One of the services, with a kind that names it.
pub(super) fn service(random: &mut Random) -> (u32, (&'static str, u8)) {
    let number = random.below(32) as u8;
    match random.below(16) {
        0 | 1 => (RTE, ("rte", 0)),
        2 | 3 => {
            let number = random.next() as u8;
            (trap_word(0, number) & !SERVICE_BIT, ("trap0", 0))
        }
        4..=6 => {
            let register = 1 + random.below(31) as u8;
            (trap_word(register, number), ("trap1 of a register", number))
        }
        _ => (trap_word(0, number), ("trap1", number)),
    }
}

/// Give a CPU the state that `seed` stands for.
pub(super) fn prepare(machine: &mut Machine, seed: u64) {
    let random = &mut Random(seed);
    let cpu = &mut machine.cpu;
    prepare_registers(cpu, random);
    if cpu.hvm.is_some() {
        cpu.hvm = Some(virtual_machine(random, &machine.ram, cpu.endian));
    } else if cpu.hardware.is_some() {
        cpu.hardware = Some(Box::new(HexagonHardware::new(cpu._isa)));
        prepare_monitor(cpu, random);
    }
}

pub(super) fn prepare_registers(cpu: &mut HexagonVcpu, random: &mut Random) {
    let mut regs = registers(random, false);
    if random.below(2) == 0 {
        // An operation of vmintop and its line, or an address of code.
        (regs.r[0], regs.r[1]) = (random.below(12) as u32 * 4 / 3, random.below(33) as u32);
    }
    // The enables of the FP traps and of PKTCOUNT in all modes.
    regs.c[8] |= random.next() as u32 & 0x3e00_1c00;
    for index in [14, 15, 18, 19] {
        regs.c[index] = random.word();
    }
    cpu.regs = regs;
    cpu.set_user_packet_count_access([None, Some(true), Some(false)][random.below(3) as usize])
        .unwrap();
    match random.below(4) {
        0 => cpu.monitor.clear(),
        1 => cpu.monitor.mark(DATA.into(), 8),
        half => cpu.monitor.mark(u64::from(DATA) + 4 * (half - 2), 4),
    }
}

fn virtual_machine(random: &mut Random, ram: &GuestMemoryMmap, endian: Endianness) -> Hvm {
    let mut vm = Hvm::new(endian);
    // An identity page for both modes.
    load_as(ram, 0x8000, &[0xfe5], endian);
    vm.map = AddressSpace::Table(0x8000);
    let mut r = [0; 32];
    if random.below(8) != 0 {
        r[0] = HANDLERS;
        vm.service(0, 2, &mut r, |_, _| false).unwrap();
    }
    r[0] = random.below(2) as u32;
    vm.service(0, 3, &mut r, |_, _| false).unwrap();
    for line in 0..32 {
        r[..3].copy_from_slice(&[1 + random.below(4) as u32, line, 0]);
        vm.service(0, 5, &mut r, |_, _| false).unwrap();
        if random.below(16) == 0 {
            vm.post_interrupt(line as u8);
        }
    }
    (r[0], r[1]) = (random.word(), random.word());
    vm.service(0, 15, &mut r, |_, _| false).unwrap();
    vm.events.record = std::array::from_fn(|_| random.word());
    let ticks = 1 + random.below(3) as u32;
    vm.time.timer.write(TIMER, ticks.to_le_bytes());
    let control = random.below(4) as u32;
    vm.time.timer.write(TIMER + 8, control.to_le_bytes());
    vm.user = random.below(4) == 0;
    vm
}

pub(super) fn prepare_monitor(cpu: &mut HexagonVcpu, random: &mut Random) {
    let hw = cpu.hardware.as_deref_mut().expect("Monitor");
    for index in [0, 1, 3, 4, 5, 7, 16, 20, 21, 22, 30, 31] {
        hw.write(index, random.word());
    }
    // SSR without EX in most cases, and SYSCFG.PCYCLEEN without an MMU.
    let nested = u32::from(random.below(8) == 0) << 17;
    hw.write(6, random.word() & !(1 << 17) | nested);
    hw.write(18, random.below(2) as u32 * 0x40);
    for index in 0..4 {
        hw.write_guest(index, random.word());
    }
    if hw.hvx_enabled() {
        // The packet that enables a vector context copies it.
        hw.seed_vectors(hw.vector_index(), &cpu.regs);
    }
    // Regions start with the counters of the hardware.
    hw.project_clocks(&mut cpu.regs.c);
}

/// All state that one of the instructions can change.
pub(super) fn snapshot(machine: &Machine) -> impl PartialEq + std::fmt::Debug + use<> {
    let cpu = &machine.cpu;
    let state = (cpu.regs.r, cpu.regs.c, cpu.regs.p, cpu.instruction_count());
    let system = (cpu.hvm.clone(), cpu.hardware().cloned());
    let mut data = vec![0; 0x500];
    let ram = &machine.ram;
    ram.read_slice(&mut data, GuestAddress(DATA.into()))
        .unwrap();
    let memory = (data, cpu.monitor.get(), cpu.dma);
    (state, system, memory, cpu.fp_traps(), cpu.halted)
}

/// Execute the word at the PC like behind a region, without a transaction.
/// Returns the result of the step and whether the packet has retired. None if
/// the vCPU would not call the function.
fn execute(
    cpu: &mut HexagonVcpu,
    word: u32,
    label: &str,
) -> Option<(Result<Option<VcpuExit>>, bool)> {
    if !cpu.regions_allowed() || cpu.event_due() {
        return None;
    }
    let service = Service::of(word, cpu._isa);
    let service = service.unwrap_or_else(|| panic!("no function: {label}"));
    let packets = cpu.instruction_count();
    let result = cpu.execute_service(service);
    Some((result, cpu.instruction_count() != packets))
}

/// Execute the word at the PC of equal machines: without a transaction, with
/// one, and like `RAX_JIT_VERIFY` in both ways. Returns whether the packet has
/// retired, or None if it needs the transaction.
fn compare(machines: &mut [Machine; 3], word: u32, label: &str) -> Option<bool> {
    let [fast, exact, verified] = machines;
    let vectors = |machine: &Machine| (machine.cpu.regs.v, machine.cpu.regs.q);
    let (result, retired) = execute(&mut fast.cpu, word, label)?;
    let outcome = format!("{:?}", exact.cpu.step_counted());
    let expected = snapshot(exact);
    let service = Service::of(word, verified.cpu._isa).expect("service");
    let count = verified.cpu.jit_stats().verified_callouts;
    let verified_result = verified.cpu.verify_service(service);
    assert_eq!(verified.cpu.jit_stats().verified_callouts, count + 1);
    for (machine, result) in [(fast, result), (verified, verified_result)] {
        assert_eq!(format!("{result:?}"), outcome, "{label}");
        assert_eq!(snapshot(machine), expected, "{label}");
        assert!(vectors(machine) == vectors(exact), "{label}");
    }
    Some(retired)
}

#[test]
fn services_without_a_transaction_have_the_results_of_one() {
    let mut random = Random(0x6c62_272e_07bb_0142);
    for mode in [
        Mode::Virtual(&[], AddressSpace::Bootstrap),
        Mode::Monitor(&[]),
    ] {
        let mut called = Calls::default();
        let program = Program {
            mode,
            ..Program::new(HexagonIsa::V68, &[])
        };
        let mut machines = [(); 3].map(|()| program.start(Engine::Interpreter));
        for turn in 0..60_000 {
            let (word, kind) = service(&mut random);
            let seed = random.next();
            for machine in &mut machines {
                load(&machine.ram, CODE, &[word]);
                prepare(machine, seed);
            }
            let label = format!("turn {turn}, {word:#010x}, {kind:?}");
            called.note(kind, compare(&mut machines, word, &label));
        }
        let mut kinds = BTreeSet::from([("rte", 0), ("trap0", 0)]);
        for number in 0..32 {
            kinds.insert(("trap1", number));
            kinds.insert(("trap1 of a register", number));
        }
        if matches!(mode, Mode::Monitor(_)) {
            // A trap in a handler is an exception, and `rte` in User mode.
            assert_eq!(called.retired, kinds);
            assert_eq!(called.refused, kinds);
        } else {
            // The numbers of the services that the machine has. Its user mode
            // only has `trap0`.
            let known = (0..=22).filter(|n| !matches!(n, 6..=9 | 12));
            let retired = known.map(|n| ("trap1", n)).chain([("trap0", 0)]);
            assert_eq!(called.retired, retired.collect());
            kinds.remove(&("trap0", 0));
            assert_eq!(called.refused, kinds);
        }
    }
}

/// The instructions that a test has executed without a transaction.
struct Calls<K> {
    /// Those that retired in at least one of the states.
    retired: BTreeSet<K>,
    /// Those that raised an exception, failed or waited instead.
    refused: BTreeSet<K>,
}

impl<K> Default for Calls<K> {
    fn default() -> Self {
        Self {
            retired: BTreeSet::new(),
            refused: BTreeSet::new(),
        }
    }
}

impl<K: Ord> Calls<K> {
    /// `retired` is what [`compare`] returns.
    fn note(&mut self, name: K, retired: Option<bool>) {
        match retired {
            Some(true) => self.retired.insert(name),
            Some(false) => self.refused.insert(name),
            None => false,
        };
    }
}

/// Instructions of user programs, which the generated opcode tables contain.
const USER: [(&str, u32); 2] = [("Y2_icinva", 0x56c2_c000), ("Y2_isync", 0x57c0_c002)];

/// Entries of [`SYSTEM`] that a user program can execute.
const OPEN: [&str; 7] = [
    "Y4_trace",
    "Y6_dmlink",
    "Y6_dmpause",
    "Y6_dmpoll",
    "Y6_dmresume",
    "Y6_dmstart",
    "Y6_dmwait",
];

/// An instruction that is alone in its packet.
pub(super) struct Instruction {
    pub(super) name: &'static str,
    word: u32,
    /// Bits of the operands. The others select another instruction, or an
    /// encoding that the decoder does not accept.
    operands: u32,
}

/// An instruction without the numbers of its operands.
fn shape(word: u32) -> String {
    let insn = decode::decode(word, None, HexagonIsa::V68).insn;
    format!("{insn:?}").replace(|c: char| c.is_ascii_digit(), "")
}

impl Instruction {
    fn new((name, word): (&'static str, u32)) -> Self {
        const FIELDS: u32 = 0x001f_3f1f;
        let operands = (0..32)
            .map(|bit| 1 << bit)
            .filter(|bit| FIELDS & bit != 0 && shape(word ^ bit) == shape(word))
            .sum();
        Self {
            name,
            word,
            operands,
        }
    }

    /// The word with random operands.
    pub(super) fn vary(&self, random: &mut Random) -> u32 {
        let other = self.word ^ (random.next() as u32 & self.operands);
        if shape(other) == shape(self.word) && Service::of(other, HexagonIsa::V68).is_some() {
            other
        } else {
            self.word
        }
    }
}

/// All instructions with a function except for those of [`service`]. The
/// debugger gets a breakpoint from the transaction.
pub(super) fn instructions() -> Vec<Instruction> {
    (SYSTEM.iter())
        .map(|(name, word, _)| (*name, *word))
        .chain(USER)
        .filter(|(name, _)| !matches!(*name, "J2_trap1" | "J2_rte" | "Y2_break"))
        .map(Instruction::new)
        .collect()
}

/// Registers that get addresses of data. The Monitor uses them as physical
/// ones.
fn data_addresses(random: &mut Random) -> [(usize, u32); 4] {
    std::array::from_fn(|_| {
        let address = DATA + random.below(0x100) as u32 * 4;
        (random.below(32) as usize, address)
    })
}

#[test]
fn system_instructions_without_a_transaction_have_the_results_of_one() {
    let mut random = Random(0x1b87_3593_cc9e_2d51);
    let table = instructions();
    for mode in [
        Mode::User,
        Mode::Virtual(&[], AddressSpace::Bootstrap),
        Mode::Monitor(&[]),
    ] {
        let mut called = Calls::default();
        let program = Program {
            mode,
            ..Program::new(HexagonIsa::V68, &[])
        };
        let mut machines = [(); 3].map(|()| program.start(Engine::Interpreter));
        for turn in 0..40_000 {
            let instruction = &table[turn % table.len()];
            let word = instruction.vary(&mut random);
            let seed = random.next();
            let addresses = data_addresses(&mut random);
            for machine in &mut machines {
                load(&machine.ram, CODE, &[word]);
                prepare(machine, seed);
                machine.cpu.halted = false;
                if turn % 8 == 0 {
                    machine.cpu.dma = Default::default();
                }
                for (register, address) in addresses {
                    machine.cpu.regs.r[register] = address;
                }
                // Not longer than what the snapshot compares.
                machine.cpu.regs.c[6] &= 0x3f;
                machine.cpu.regs.c[7] &= 0x3f;
            }
            let label = format!("turn {turn}, {word:#010x}, {}", instruction.name);
            called.note(instruction.name, compare(&mut machines, word, &label));
        }
        let system = table.iter().map(|instruction| instruction.name);
        let expected: BTreeSet<_> = match mode {
            // A core without local memory has no memcpy.
            Mode::Monitor(_) => system.clone().filter(|name| *name != "L6_memcpy").collect(),
            // The others need the privilege of a Monitor.
            Mode::User | Mode::Virtual(..) => {
                let guest = matches!(mode, Mode::Virtual(..));
                let user = USER.iter().map(|(name, _)| *name);
                user.chain(OPEN)
                    .chain(
                        system
                            .clone()
                            .filter(|name| guest && name.starts_with("G4_")),
                    )
                    .collect()
            }
        };
        assert_eq!(called.retired, expected);
        let all: BTreeSet<_> = system.collect();
        assert_eq!(&called.retired | &called.refused, all);
    }
}

/// Threads of a core share many registers and the translation buffer, take
/// locks from each other, and start and stop their peers.
#[test]
fn threads_of_a_core_need_no_transaction_for_a_system_instruction() {
    const THREADS: u32 = 3;
    // MMUEN and ICEN. The code has no translation, and it changes in every
    // turn.
    const FETCH: u32 = 0b11;
    let mut random = Random(0x3ad8_025f_a4c1_6e97);
    let table = instructions();
    let mut cores = [(); 2].map(|()| {
        let core = HexagonCore::new(HexagonIsa::V68, THREADS as u8).unwrap();
        let ram = memory();
        [0, 1, 2].map(|id: u32| Machine {
            ram: Arc::clone(&ram),
            cpu: core.vcpu(id, Arc::clone(&ram), Endianness::Little).unwrap(),
            events: Vec::new(),
        })
    });
    let mut called = Calls::default();
    let mut waits = 0;
    for turn in 0..30_000 {
        let (word, name) = if random.below(8) == 0 {
            let (word, (name, _)) = service(&mut random);
            (word, name)
        } else {
            let instruction = &table[turn % table.len()];
            (instruction.vary(&mut random), instruction.name)
        };
        let id = random.below(THREADS.into()) as usize;
        let seed = random.next();
        let addresses = data_addresses(&mut random);
        for threads in &mut cores {
            let Machine { ram, cpu, .. } = &mut threads[id];
            load(ram, CODE, &[word]);
            let random = &mut Random(seed);
            assert!(cpu.start_hardware_thread());
            prepare_registers(cpu, random);
            for (register, address) in addresses {
                cpu.regs.r[register] = address;
            }
            if turn % 8 == 0 {
                cpu.dma = Default::default();
            }
            cpu.hold_core(|cpu, (): &mut ()| {
                let config = cpu.hardware().expect("Monitor thread").read(18);
                prepare_monitor(cpu, random);
                if random.below(2) == 0 {
                    // The owner of a lock keeps it.
                    let hw = cpu.hardware.as_deref_mut().expect("Monitor thread");
                    hw.write(18, config & !FETCH);
                }
            })
            .unwrap();
        }
        let label = format!("turn {turn}, {word:#010x}, {name} in thread {id}");
        let [fast, exact] = &mut cores;
        let (retired, result) = (fast[id].cpu)
            .hold_core(|cpu, (): &mut ()| match execute(cpu, word, &label) {
                Some((result, retired)) => (Some(retired), result),
                None => (None, cpu.step_counted()),
            })
            .unwrap();
        let expected = (exact[id].cpu)
            .hold_core(|cpu, (): &mut ()| cpu.step_counted())
            .unwrap();
        assert_eq!(format!("{result:?}"), format!("{expected:?}"), "{label}");
        assert_eq!(snapshot(&fast[id]), snapshot(&exact[id]), "{label}");
        let vectors = |machine: &Machine| (machine.cpu.regs.v, machine.cpu.regs.q);
        assert!(vectors(&fast[id]) == vectors(&exact[id]), "{label}");
        // A store ends the reservations of the peers.
        for (a, b) in fast.iter().zip(exact) {
            assert_eq!(a.cpu.monitor.get(), b.cpu.monitor.get(), "{label}");
        }
        called.note(name, retired);
        // For a lock that a peer has.
        waits += u32::from(retired == Some(false) && matches!(result, Ok(Some(VcpuExit::Hlt))));
    }
    let services = ["rte", "trap0", "trap1", "trap1 of a register"];
    let expected: BTreeSet<_> = (table.iter())
        .map(|instruction| instruction.name)
        .filter(|name| *name != "L6_memcpy")
        .chain(services)
        .collect();
    assert_eq!(called.retired, expected);
    assert!(called.refused.contains("L6_memcpy"));
    assert!(waits > 10, "{waits}");
}

/// Copies from RAM to the local memory of the core, behind [`LOCAL_MEMORY`].
///
/// ```text
/// { r2 = ##0x20000 ; r3 = ##0x30000 }
/// { r6 = #127 }
/// { m0 = r6 }
/// loop:
/// { memcpy(r2,r3,m0) }
/// { v1 = vmem(r2+#0) }
/// { r12 = add(r12,#1) ; v2.w = vadd(v2.w,v1.w) }
/// { memw(r3+#4) = r12 }
/// { jump loop }
/// ```
const COPIES: &[u32] = &[
    0x00004800, 0x78004002, 0x00004c00, 0x7800c003, 0x7800cfe6, 0x6226c006, 0x9202c340, 0x2802c001,
    0xb00c402c, 0x1c41c202, 0xa183cc01, 0x59fffff6,
];

#[test]
fn copies_to_local_memory_need_no_transaction() {
    let code = [LOCAL_MEMORY, COPIES].concat();
    let program = Program {
        mode: Mode::Monitor(&[]),
        ..Program::new(HexagonIsa::V68, &code)
    };
    let (interpreter, regions) = compare_with(&program, 24, |_, _: &mut Machine| {});
    assert_eq!(interpreter.events, [""; 0]);
    let copies = interpreter.registers().r[12];
    let stats = regions.cpu.jit_stats();
    assert!(copies > 100, "{copies}");
    assert!(stats.short_callouts + 32 > copies.into(), "{stats:?}");
}

#[test]
fn locked_accesses_without_a_transaction_have_the_results_of_one() {
    let mut random = Random(0x9ae1_6a3b_2f90_404f);
    for (mode, endian) in [
        (Mode::User, Endianness::Little),
        (Mode::User, Endianness::Big),
        (
            Mode::Virtual(&[], AddressSpace::Bootstrap),
            Endianness::Little,
        ),
        (Mode::Virtual(&[], AddressSpace::Bootstrap), Endianness::Big),
        (Mode::Monitor(&[]), Endianness::Little),
    ] {
        // Width of the access and the result of a store.
        let mut executed = BTreeSet::new();
        let mut faults = BTreeSet::new();
        let program = Program {
            mode,
            endian,
            ..Program::new(HexagonIsa::V68, &[])
        };
        let mut machines = [(); 3].map(|()| program.start(Engine::Interpreter));
        for turn in 0..20_000 {
            let (base, data, double) = (
                random.below(32) as u32,
                random.below(16) as u32 * 2,
                random.below(2) as u32,
            );
            let predicate = random.below(4) as u32;
            let store = random.below(2) != 0;
            let word = if store {
                // memw_locked(Rs,Pd) = Rt, memd_locked(Rs,Pd) = Rtt
                0xa0a0_c000 | double << 22 | base << 16 | data << 8 | predicate
            } else {
                // Rd = memw_locked(Rs), Rdd = memd_locked(Rs)
                0x9200_c000 | base << 16 | double << 12 | data
            };
            let seed = random.next();
            // One is not aligned, and one is not RAM.
            let address = [0, 4, 8, 2, 0x100_0000][random.below(5) as usize] + DATA;
            for machine in &mut machines {
                load_as(&machine.ram, CODE, &[word], endian);
                load_as(&machine.ram, DATA, &[seed as u32, 1, 2, 3], endian);
                prepare(machine, seed);
                machine.cpu.regs.r[base as usize] = address;
            }
            let label = format!("turn {turn}, {word:#010x} at {address:#x}, {endian:?}");
            match compare(&mut machines, word, &label) {
                Some(true) => {
                    let result = machines[0].cpu.regs.p[predicate as usize];
                    executed.insert((double, store.then_some(result)));
                }
                Some(false) => {
                    faults.insert((double, address % 4));
                }
                None => {}
            }
        }
        let results = [None, Some(0), Some(0xff)];
        let expected = [0, 1].map(|double| results.map(|result| (double, result)));
        assert_eq!(executed, expected.concat().into_iter().collect());
        // A misaligned access and one to a device.
        assert_eq!(faults, BTreeSet::from([(0, 0), (0, 2), (1, 0), (1, 2)]));
    }
}

/// Two instructions in one word can have all bits of one of these instructions
/// except for the ones that end the packet.
#[test]
fn pairs_of_instructions_are_none_of_them() {
    const LOOKALIKES: [(u32, &str); 8] = [
        (0x5400_0004, "r0 = sxth(r0) ; r4 = memw(r0+#0)"),
        (0x57e0_0001, "r0 = and(r22,#255) ; r1 = memw(r0+#0)"),
        (0x5480_0104, "r0 = sxth(r16) ; r4 = memw(r0+#4)"),
        (0x5481_0004, "r1 = sxth(r16) ; r4 = memw(r0+#0)"),
        (0x9205_0001, "r5 = memub(r0+#2) ; memw(r0+#0) = r1"),
        (0x9204_1002, "r4 = memub(r0+#2) ; memb(r0+#0) = r2"),
        (0xa0a1_0102, "memw(r18+#0) = r1 ; memw(r0+#4) = r2"),
        (0xa0e4_0110, "memw(r22+#0) = r4 ; memw(r1+#4) = r0"),
    ];
    let isa = HexagonIsa::V68;
    for (word, text) in LOOKALIKES {
        assert!(decode::decode_duplex(word, isa).is_some(), "{text}");
        assert!(Service::of(word, isa).is_none(), "{{ {text} }}");
        let alone = word | 0b11 << 14;
        assert!(Service::of(alone, isa).is_some(), "{alone:#010x}");
    }
}

/// The second store of the pair is one to a device, so the vCPU executes it.
///
/// ```text
/// { r0 = ##0xf0000000 ; r18 = ##0x20000 }
/// loop:
/// { r1 = add(r1,#1) }
/// { memw(r18+#0) = r1 ; memw(r0+#4) = r2 }
/// { r2 = memw(r18+#0) ; r3 = p2 }
/// { r4 = add(r4,r2) ; r5 = xor(r5,r3) }
/// { jump loop }
/// ```
#[test]
fn a_pair_of_stores_is_not_a_store_conditional() {
    const PAIR: [u32; 11] = [
        0x0f00_4000,
        0x7800_4000,
        0x0000_4800,
        0x7800_c012,
        0xb001_c021,
        0xa0a1_0102,
        0x8942_4003,
        0x9192_c002,
        0xf304_4204,
        0xf165_c305,
        0x59ff_fff4,
    ];
    let (interpreter, regions) = compare_with(
        &Program::new(HexagonIsa::V68, &PAIR),
        12,
        |_, _: &mut Machine| {},
    );
    let r = interpreter.registers().r;
    assert!(r[1] > 1000 && r[1].abs_diff(r[2]) < 2, "{r:?}");
    assert!(interpreter.events.len() > 1000);
    assert_eq!(regions.cpu.jit_stats().short_callouts, 0);
}

/// The end of a loop jumps to an address between two words of a Monitor. That
/// is an exception, no matter which instruction the bytes in front of the
/// address belong to.
///
/// ```text
/// { r1 = add(r1,#1) ; nop }:endloop0
/// { jump CODE }
/// { r2 = memw_locked(r0) }                        // or another instruction
/// { jump CODE }
/// ```
#[test]
fn an_instruction_between_two_words_does_not_execute() {
    const VECTORS_AT: u32 = 0x1800;
    for service in [
        0x9200_c002, // { r2 = memw_locked(r0) }
        0xa0a0_c100, // { memw_locked(r0,p0) = r1 }
        0x5400_c004, // { trap0(#1) }
        RTE,
        0x7f00_c000, // { nop }
    ] {
        let code = [0xb001_8021, 0x7f00_c000, 0x59ff_fffc, service, 0x59ff_fff8];
        let program = Program {
            mode: Mode::Monitor(&[0x5800_c000; 32]),
            ..Program::new(HexagonIsa::V68, &code)
        };
        let (interpreter, regions) = compare_with(&program, 32, |slice, machine| {
            let regs = &mut machine.cpu.regs;
            regs.set_pc(CODE);
            regs.r[0] = DATA;
            regs.c[0] = CODE + 12 + [1, 2, 3, 0][slice % 4];
            regs.c[1] = 1000;
            let hw = machine.cpu.hardware.as_deref_mut().expect("Monitor");
            hw.write(6, 0); // SSR
            hw.write(3, CODE); // ELR
            hw.write(16, VECTORS_AT); // EVB
        });
        assert_eq!(interpreter.events, [""; 0]);
        assert_ne!(regions.cpu.jit_stats().region_packets, 0);
    }
}

/// The exception of a misaligned fetch leaves the whole address in ELR, but
/// a write of ELR clears its low bits. A region that ends in front of its
/// packet with the write must not change the register.
///
/// ```text
/// { r1 = add(r1,#1) }
/// { p0 = tstbit(r1,#1) ; if (!p0.new) jump:t CODE }
/// { r3 = elr }
/// { elr = r2 }
/// { r2 = add(r2,#1) }
/// { jump CODE }
/// ```
#[test]
fn a_region_only_writes_elr_with_its_packet() {
    const WRITES: [u32; 7] = [
        0xb001_c021,
        0x8501_4100,
        0x5cff_f8fe,
        0x6e83_c003,
        0x6702_c003,
        0xb002_c022,
        0x59ff_fff4,
    ];
    let program = Program {
        mode: Mode::Monitor(&[]),
        ..Program::new(HexagonIsa::V68, &WRITES)
    };
    let mut machines =
        [Engine::Interpreter, Engine::Regions, Engine::Verified].map(|it| program.start(it));
    for slice in 0..64 {
        let packets = 1 + slice % 9;
        let address = CODE + 1 + slice as u32 % 3;
        for machine in &mut machines {
            let hw = machine.cpu.hardware.as_deref_mut().expect("Monitor");
            hw.enter_event(Event::alignment(MemoryAccessKind::Fetch, address), address);
            hw.write(6, 0); // SSR
            let regs = &mut machine.cpu.regs;
            regs.set_pc(CODE);
            (regs.r[1], regs.r[2]) = (0, DATA + 3);
            assert!(machine.advance(packets));
        }
        // The sixth packet writes it.
        let expected = if packets < 6 { address } else { DATA };
        for machine in &machines {
            let elr = machine.cpu.hardware().expect("Monitor").read(3);
            assert_eq!(elr, expected, "{packets} packets");
            let equal = machine.state() == machines[0].state();
            assert!(equal, "registers after {packets} packets");
        }
    }
    assert_ne!(machines[1].cpu.jit_stats().region_packets, 0);
}

/// An access with two matching entries of the translation buffer completes
/// and raises an exception behind its packet.
///
/// ```text
/// { r2 = memw_locked(r0) }
/// { r1 = add(r1,#1) }
/// { memw_locked(r0,p0) = r1 }
/// { jump CODE }
/// ```
#[test]
fn locked_accesses_with_two_translations_raise_an_exception() {
    const ACCESSES: [u32; 4] = [0x9200_c002, 0xb001_c021, 0xa0a0_c100, 0x59ff_fffa];
    /// Exception of several matches, with its code in SSR.
    const MULTIPLE: u32 = 0x44;
    let program = Program {
        mode: Mode::Monitor(&[0x5800_c000; 32]),
        ..Program::new(HexagonIsa::V68, &ACCESSES)
    };
    // 4 KiB with all permissions at its own address.
    let entry = |address: u32| {
        let page = u64::from(address >> 12);
        1 << 63 | page << 32 | 0xf7 << 24 | page << 1 | 1
    };
    let once = [entry(CODE), entry(DATA)];
    let twice = [entry(CODE), entry(DATA), entry(DATA)];
    let mut machines =
        [Engine::Interpreter, Engine::Regions, Engine::Verified].map(|it| program.start(it));
    for slice in 0..48 {
        // The entries, the first packet if it is another one, the number of
        // packets and the packet in front of the exception.
        let (entries, start, packets, last) = match slice % 4 {
            0 => (&once[..], Some(CODE), 40, None),
            1 => (&twice[..], Some(CODE), 3, Some(CODE)),
            2 => (&once[..], Some(CODE), 2, None),
            _ => (&twice[..], None, 3, Some(CODE + 8)),
        };
        for machine in &mut machines {
            let hw = machine.cpu.hardware.as_deref_mut().expect("Monitor");
            streams::configure(hw, entries, 1);
            hw.write(6, 0); // SSR
            let regs = &mut machine.cpu.regs;
            regs.r[0] = DATA;
            if let Some(pc) = start {
                regs.set_pc(pc);
            }
            assert!(machine.advance(packets));
            let [ssr, elr] = [6, 3].map(|r| machine.cpu.hardware().expect("Monitor").read(r));
            let raised = (ssr & 0xff == MULTIPLE).then(|| elr - 4);
            assert_eq!(raised, last, "slice {slice}");
        }
        for machine in &machines {
            let equal = machine.state() == machines[0].state()
                && machine.cpu.hardware() == machines[0].cpu.hardware()
                && machine.memory(program.ram) == machines[0].memory(program.ram);
            assert!(equal, "slice {slice}");
        }
    }
    let stats = machines[1].cpu.jit_stats();
    assert_ne!(stats.region_packets, 0, "{stats:?}");
}

/// An atomic addition after every 26 other packets.
///
/// ```text
/// { r20 = ##0x20000 }
/// again:
/// { loop0(1f,#13) ; r21 = add(r21,#1) }
/// 1:
/// { r3 = add(r3,r21) }
/// { r4 = xor(r4,r3) ; nop }:endloop0
/// 2:
/// { r2 = memw_locked(r20) }
/// { r2 = add(r2,#1) }
/// { memw_locked(r20,p0) = r2 }
/// { if (!p0) jump:nt 2b }
/// { jump again }
/// ```
pub(super) const ADDITIONS: &[u32] = &[
    0x00004800, 0x7800c014, 0x69004071, 0xb015c035, 0xf303d503, 0xf1648304, 0x7f00c000, 0x9214c002,
    0xb002c022, 0xa0b4c200, 0x5cffe0fa, 0x59ffffee,
];

/// Regions leave locked accesses to the vCPU while other processors can see
/// them.
#[test]
fn programs_with_locked_accesses_and_shared_memory_agree() {
    for code in [ADDITIONS, LOCKED, ATOMICS] {
        let mut peers = Vec::new();
        let program = Program::new(HexagonIsa::V68, code);
        let (interpreter, regions) = compare_with(&program, 24, |slice, machine| {
            if slice == 0 {
                let ram = Arc::clone(&machine.ram);
                peers.push(HexagonVcpu::new(1, ram, program.isa, program.endian));
            }
        });
        assert_eq!(interpreter.events, [""; 0]);
        let stats = regions.cpu.jit_stats();
        assert!(stats.short_callouts > 100, "{stats:?}");
        // The other programs store to the page that they reserve. The vCPU has
        // to compare such a store with the reservation.
        if code == ADDITIONS {
            assert!(share(&regions) > 90, "{stats:?}");
            // The others are packets in front of the end of a slice.
            let others = stats.region_callouts - stats.short_callouts;
            assert!(others <= 24 * 8, "{stats:?}");
        }
    }
}

/// Another processor can post an interrupt between the test for events and the
/// call of a function. The packet then retires in front of the interrupt.
#[test]
fn an_interrupt_behind_the_test_for_events_waits_for_the_next_packet() {
    const ISYNC: u32 = 0x57c0_c002;
    const LINE: u32 = 3;
    let program = Program {
        mode: Mode::Virtual(&[], AddressSpace::Bootstrap),
        ..Program::new(HexagonIsa::V68, &[ISYNC, ISYNC])
    };
    let mut machine = program.start(Engine::Interpreter);
    let cpu = &mut machine.cpu;
    let vm = cpu.hvm.as_mut().expect("virtual processor");
    // vmsetvec, vmintop(locen), vmsetie and vmintop(post).
    for (number, arguments) in [
        (2, [HANDLERS, 0]),
        (5, [3, LINE]),
        (3, [1, 0]),
        (5, [9, LINE]),
    ] {
        let mut r = [0; 32];
        r[..2].copy_from_slice(&arguments);
        let done = vm.service(0, number, &mut r, |_, _| false);
        assert!(done.is_ok(), "{done:?}");
    }
    assert!(cpu.event_due());
    let service = Service::of(ISYNC, HexagonIsa::V68).expect("function");
    let result = cpu.execute_service(service);
    assert!(matches!(result, Ok(None)), "{result:?}");
    assert_eq!((cpu.regs.pc(), cpu.instruction_count()), (CODE + 4, 1));
    // The interrupt arrives instead of the second packet.
    let _ = cpu.step_counted();
    assert_eq!(cpu.regs.pc() & !0x1f, HANDLERS);
}

/// Packets with other instructions, with several, behind an extender, and
/// with an instruction of a later revision.
#[test]
fn other_packets_need_the_transaction() {
    let service = Some(trap_word(0, 14));
    let of = |words, isa| Service::of_packet(&words, isa);
    for words in [
        [Some(0x7f00_c000), None, None, None],
        [Some(0x0000_4000), service, None, None],
        [Some(0x7f00_4000), service, None, None],
        [None; 4],
    ] {
        assert!(of(words, HexagonIsa::V68).is_none(), "{words:x?}");
    }
    assert!(of([service, None, None, None], HexagonIsa::V68).is_some());
    let dmpause = [Some(0xa800_c063), None, None, None];
    assert!(of(dmpause, HexagonIsa::V67).is_none());
    assert!(of(dmpause, HexagonIsa::V68).is_some());
}
