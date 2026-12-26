//! Instructions that the vCPU executes without a packet transaction, against
//! the transaction.
use super::programs::{ATOMICS, LOCKED};
use super::runs::{Engine, Machine, Mode, Program, compare_with, share};
use super::*;
use crate::HexagonHardware;
use crate::decode;
use crate::hardware::Event;
use crate::hvm::mmu::AddressSpace;
use crate::hvm::{Hvm, trap_word};
use rax_core::error::MemoryAccessKind;
use std::collections::BTreeSet;

const RTE: u32 = 0x57e0_c000;
/// The bit that makes a `trap1` of a `trap0`.
const SERVICE_BIT: u32 = 0x0080_0000;
const HANDLERS: u32 = 0x1800;
/// COMPARE and CONTROL of the timer of a virtual machine.
const TIMER: u32 = 0xab00_0000;

/// One of the services, with a kind that names it.
fn service(random: &mut Random) -> (u32, (&'static str, u8)) {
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
fn prepare(machine: &mut Machine, seed: u64) {
    let random = &mut Random(seed);
    let cpu = &mut machine.cpu;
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
    if cpu.hvm.is_some() {
        cpu.hvm = Some(virtual_machine(random, &machine.ram, cpu.endian));
    } else if cpu.hardware.is_some() {
        let mut hw = monitor_board(random, cpu._isa);
        if hw.hvx_enabled() {
            // The packet that enables a vector context copies it.
            hw.seed_vectors(hw.vector_index(), &cpu.regs);
        }
        cpu.hardware = Some(Box::new(hw));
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

fn monitor_board(random: &mut Random, isa: HexagonIsa) -> HexagonHardware {
    let mut hw = HexagonHardware::new(isa);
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
    hw
}

/// All state that one of the instructions can change.
fn snapshot(machine: &Machine) -> impl PartialEq + std::fmt::Debug + use<> {
    let cpu = &machine.cpu;
    let state = (cpu.regs.r, cpu.regs.c, cpu.regs.p, cpu.instruction_count());
    let system = (cpu.hvm.clone(), cpu.hardware().cloned());
    let mut data = [0; 16];
    let ram = &machine.ram;
    ram.read_slice(&mut data, GuestAddress(DATA.into()))
        .unwrap();
    let memory = (data, cpu.monitor.get());
    (state, system, memory, cpu.fp_traps(), cpu.halted)
}

/// Execute the word at the PC of two equal machines, in one of them with the
/// transaction. False if both need it.
fn compare(machines: &mut [Machine; 2], word: u32, label: &str) -> bool {
    let [fast, exact] = machines;
    // Without them, the vCPU does not call the function.
    if !fast.cpu.regions_allowed() {
        return false;
    }
    let vectors = (fast.cpu.regs.v, fast.cpu.regs.q);
    let before = snapshot(fast);
    let executed = fast.cpu.execute_alone(&[Some(word), None, None, None]);
    if executed {
        assert!(exact.cpu.step_counted().unwrap().is_none(), "{label}");
        assert_eq!(snapshot(fast), snapshot(exact), "{label}");
        assert!(vectors == (fast.cpu.regs.v, fast.cpu.regs.q), "{label}");
    } else {
        assert_eq!(snapshot(fast), before, "{label}");
    }
    executed
}

#[test]
fn services_without_a_transaction_have_the_results_of_one() {
    let mut random = Random(0x6c62_272e_07bb_0142);
    for mode in [
        Mode::Virtual(&[], AddressSpace::Bootstrap),
        Mode::Monitor(&[]),
    ] {
        let mut executed = BTreeSet::new();
        let program = Program {
            mode,
            ..Program::new(HexagonIsa::V68, &[])
        };
        let mut machines = [(); 2].map(|()| program.start(Engine::Interpreter));
        for turn in 0..60_000 {
            let (word, kind) = service(&mut random);
            let seed = random.next();
            for machine in &mut machines {
                load(&machine.ram, CODE, &[word]);
                prepare(machine, seed);
            }
            let label = format!("turn {turn}, {word:#010x}, {kind:?}");
            if compare(&mut machines, word, &label) {
                executed.insert(kind);
            }
        }
        let mut expected = BTreeSet::from([("trap0", 0)]);
        if matches!(mode, Mode::Monitor(_)) {
            expected.insert(("rte", 0));
            for number in 0..32 {
                expected.insert(("trap1", number));
                expected.insert(("trap1 of a register", number));
            }
        } else {
            expected.extend([0, 1, 2, 3, 4, 5, 11, 14, 15, 17, 20, 21, 22].map(|n| ("trap1", n)));
        }
        assert_eq!(executed, expected);
    }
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
        // Width of the access and its result, which is one for a load.
        let mut executed = BTreeSet::new();
        let program = Program {
            mode,
            endian,
            ..Program::new(HexagonIsa::V68, &[])
        };
        let mut machines = [(); 2].map(|()| program.start(Engine::Interpreter));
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
            if compare(&mut machines, word, &label) {
                let result = machines[0].cpu.regs.p[predicate as usize];
                executed.insert((double, store.then_some(result)));
            }
        }
        let results = [None, Some(0), Some(0xff)];
        let expected = [0, 1].map(|double| results.map(|result| (double, result)));
        assert_eq!(executed, expected.concat().into_iter().collect());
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
    let mut random = Random(0x3956_c25b_f348_b538);
    for (name, mode) in [
        ("a user program", Mode::User),
        (
            "a virtual machine",
            Mode::Virtual(&[], AddressSpace::Bootstrap),
        ),
        ("a Monitor", Mode::Monitor(&[])),
    ] {
        let program = Program {
            mode,
            ..Program::new(HexagonIsa::V68, &[])
        };
        let mut machine = program.start(Engine::Interpreter);
        for (word, text) in LOOKALIKES {
            assert!(decode::decode_duplex(word, program.isa).is_some(), "{text}");
            for _ in 0..200 {
                prepare(&mut machine, random.next());
                machine.cpu.regs.r = [DATA; 32];
                let before = snapshot(&machine);
                let executed = machine.cpu.execute_alone(&[Some(word), None, None, None]);
                assert!(!executed, "{{ {text} }} of {name}");
                assert_eq!(snapshot(&machine), before, "{{ {text} }}");
            }
        }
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

/// Packets with other instructions, and all of these behind an extender.
#[test]
fn other_packets_need_the_transaction() {
    let program = Program {
        mode: Mode::Virtual(&[], AddressSpace::Bootstrap),
        ..Program::new(HexagonIsa::V68, &[])
    };
    let mut machine = program.start(Engine::Interpreter);
    let service = Some(trap_word(0, 14));
    for words in [
        [Some(0x7f00_c000), None, None, None],
        [Some(0x57c0_c002), None, None, None],
        [Some(0x0000_4000), service, None, None],
        [Some(0x7f00_4000), service, None, None],
        [None; 4],
    ] {
        assert!(!machine.cpu.execute_alone(&words), "{words:x?}");
    }
    assert!(machine.cpu.execute_alone(&[service, None, None, None]));
    assert_eq!(machine.cpu.instruction_count(), 1);
}
