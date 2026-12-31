//! Loads and stores without a translation, against the packet transaction.
use super::runs::{Engine, Machine, Mode, Program, compare_with};
use super::stores::jump;
use super::streams::configure;
use super::*;
use crate::hvm::mmu::AddressSpace;
use std::collections::BTreeSet;

const VECTORS: u32 = 0x1800;
const TABLES: u32 = 0x8000;
/// The first of [`PAGES`] pages, which are 4 KiB long.
const WINDOW: u32 = 0x40_0000;
const PAGES: u32 = 8;
const SLICES: usize = 160;

/// Causes of an address without the right alignment, a translation or a
/// permission, and of one that vectors or gathers cannot use.
const REFUSED: [u32; 9] = [0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x70, 0x71];

/// A packet and whether none of the exceptions of its accesses needs the
/// transaction. Behind an access that fails, an enabled second write of a
/// register would be the exception of the packet. The last instruction only
/// accesses memory with a reservation, which it has too rarely.
const PACKETS: [(&str, &[u32], bool); 40] = [
    ("{ r4 = memw(r0+#0) }", &[0x9180_c004], true),
    (
        "{ r5:4 = memd(r0+#8) ; r12 = add(r12,#1) }",
        &[0xb00c_402c, 0x91c0_c024],
        true,
    ),
    (
        "{ r4 = memub(r0+#1) ; r6 = memh(r1+#2) }",
        &[0x1104_2116],
        true,
    ),
    ("{ memh(r0++#2) = r7 }", &[0xab40_c708], true),
    (
        "{ if (p0) r4 = memw(r0+#4) ; if (!p0) memb(r1+#0) = r7 }",
        &[0x4180_4024, 0x4401_c700],
        true,
    ),
    (
        "{ memw(r0+#0) = r7 ; memd(r1+#0) = r9:8 }",
        &[0xa180_4700, 0xa1c1_c800],
        true,
    ),
    (
        "{ r4 = memw(r0+#0) ; jumpr r2 }",
        &[0x5282_4000, 0x9180_c004],
        true,
    ),
    (
        "{ memw(r0+#0) = r7 ; r4 = memw(r1+#0) }",
        &[0x8014_0007],
        true,
    ),
    (
        "{ if (p0) memh(r0+#2) = r7 ; r5:4 = memd(r0+#0) }",
        &[0x4040_4708, 0x91c0_c004],
        true,
    ),
    (
        "{ memd(r1+#0) = r9:8 ; if (p1) r4 = memub(r1+#5) }",
        &[0xa1c1_4800, 0x4121_c8a4],
        true,
    ),
    ("{ r5:4 = membh(r0+#0) }", &[0x90e0_c004], true),
    ("{ allocframe(#8) }", &[0xa09d_c001], true),
    ("{ deallocframe }", &[0x901e_c01e], true),
    (
        "{ r4 = memw(r0+#0) ; r5 = sfadd(r5,r6) }",
        &[0xeb05_4605, 0x9180_c004],
        true,
    ),
    ("{ memw(r0+#4) += r7 }", &[0x3e40_c087], true),
    (
        "{ r4 = memw(r1+#0) ; memw(r0+#4) += r7 }",
        &[0x9181_4004, 0x3e40_c087],
        true,
    ),
    ("{ r4 = memw_locked(r0) }", &[0x9200_c004], true),
    ("{ r5:4 = memd_locked(r0) }", &[0x9200_d004], true),
    ("{ r5:4 = memd_aq(r0) }", &[0x9200_d804], true),
    ("{ memw_rl(r0):at = r7 }", &[0xa0a0_c708], true),
    ("{ memd_rl(r0):at = r9:8 }", &[0xa0e0_c808], true),
    ("{ dczeroa(r0) }", &[0xa0c0_c000], true),
    (
        "{ r5:4 = memubh(r1+#2) ; r7:6 = membh(r0+#0) }",
        &[0x90a1_4004, 0x90e0_c006],
        true,
    ),
    (
        "{ memw(r1+#0) = r7 ; memb(r0+#1) = #3 }",
        &[0xa181_4700, 0x3c00_c083],
        true,
    ),
    ("{ v0 = vmem(r0+#0) }", &[0x2800_c000], true),
    ("{ v0 = vmemu(r0+#0) }", &[0x2800_c0e0], true),
    ("{ vmem(r0+#0) = v1 }", &[0x2820_c001], true),
    ("{ vmemu(r0+#0) = v1 }", &[0x2820_c0e1], true),
    ("{ if (q0) vmem(r0+#0) = v1 }", &[0x2880_c001], true),
    ("{ if (p0) v0 = vmem(r0+#0) }", &[0x2880_c040], true),
    (
        "{ r4 = memw(r1+#0) ; v0 = vmem(r0+#0) }",
        &[0x9181_4004, 0x2800_c000],
        true,
    ),
    (
        "{ v2.w = vadd(v0.w,v1.w) ; v0.tmp = vmem(r0+#0) ; r4 = memw(r1+#0) }",
        &[0x1c41_4002, 0x2800_4040, 0x9181_c004],
        true,
    ),
    (
        "{ v2.w = vadd(v0.w,v1.w) ; r4 = memw(r1+#0) ; v0.cur = vmem(r0+#0) }",
        &[0x1c41_4002, 0x9181_4004, 0x2800_c020],
        true,
    ),
    (
        "{ vtmp.w = vgather(r0,m0,v1.w).w ; vmem(r1+#0) = vtmp.new }",
        &[0x2f00_4001, 0x2821_c022],
        true,
    ),
    ("{ vscatter(r0,m0,v1.w).w = v2 }", &[0x2f20_c102], true),
    ("{ vscatter(r0,m0,v1.h).h += v2 }", &[0x2f20_c1a2], true),
    (
        "{ r4 = memw(r1+#0) ; vscatter(r0,m0,v1.w).w = v2 }",
        &[0x9181_4004, 0x2f20_c102],
        true,
    ),
    (
        "{ if (p0) r4 = memw(r0+#0) ; if (p1) r4 = memw(r1+#0) }",
        &[0x4180_4004, 0x4181_c804],
        false,
    ),
    (
        "{ if (p1) r4 = add(r1,#4) ; if (p0) r4 = memw(r0+#0) }",
        &[0x7421_4084, 0x4180_c004],
        false,
    ),
    ("{ memw_locked(r0,p1) = r7 }", &[0xa0a0_c701], false),
];

/// Translations of the window with every kind of permission. In a virtual
/// machine, one page is mapped outside of the RAM, which is an exception. In
/// Monitor mode, such an access would end the run. No page has the address of
/// another one.
fn open_window(machine: &mut Machine) {
    if let Some(hw) = machine.cpu.hardware.as_deref_mut() {
        const VALID_AND_GLOBAL: u32 = 0xc000_0000;
        // All permissions and cached memory.
        const PAGE: u32 = 0xf700_0001;
        const RAM_AT_ZERO: u64 = 0xc000_0000_f700_0020;
        let entry = |page: u32, physical: u32, denied: u32| {
            let key = VALID_AND_GLOBAL | (WINDOW >> 12) + page;
            u64::from(key) << 32 | u64::from(PAGE & !denied | physical << 1)
        };
        let entries = [
            RAM_AT_ZERO,
            entry(0, 0x20, 0),
            entry(1, 0x21, 1 << 30),
            entry(2, 0x22, 1 << 29),
            entry(3, 0x23, 1 << 28),
            entry(5, 0x26, 0),
            // Two entries for one page.
            entry(6, 0x24, 0),
            entry(6, 0x24, 0),
            entry(7, 0x25, 0),
        ];
        configure(hw, &entries, 1);
    } else {
        // The RAM in one page for both modes, and a table of small pages.
        load(&machine.ram, TABLES, &[0xfe5, TABLES + 0x1000]);
        // Without writes, reads and the user mode.
        let denied = [0x2_1be0, 0x2_2de0, 0x2_3fc0];
        load(&machine.ram, TABLES + 0x1004, &denied);
        // The one behind page 4, which has no entry, is outside of the RAM.
        for (page, entry) in [(0, 0x2_0fe0), (5, 0x500_0fe0), (6, 0x2_4fe0), (7, 0x2_5fe0)] {
            load(&machine.ram, TABLES + 0x1000 + 4 * page, &[entry]);
        }
    }
}

/// Registers with addresses in and behind the window.
fn addresses(random: &mut Random) -> HexagonRegisters {
    let mut regs = registers(random, true);
    for index in [0, 1, 29, 30] {
        let offset = match random.below(12) {
            0..=6 => random.below(0x1ff) as u32 * 8,
            7 => 0xff8,
            8 => 0xffc,
            9 => 0xffe,
            10 => 0x801,
            _ => random.below(0x1000) as u32,
        };
        // Many of them have a translation, so that the packets also run.
        let page = match random.below(3) {
            0 => [0, 7][random.below(2) as usize],
            _ => random.below(u64::from(PAGES) + 1) as u32,
        };
        regs.r[index] = WINDOW + (page << 12) + offset;
    }
    // Behind a packet of one or two words.
    regs.r[2] = CODE + 4 * (1 + random.below(2) as u32);
    // The region of a gather or a scatter, and offsets in and behind it.
    const LIMITS: [u32; 7] = [0x3c, 0xff, 0x7ff, 0xffe, 0x1000, 0x7fff_ffff, 0x8000_0000];
    regs.c[6] = LIMITS[random.below(7) as usize];
    let limit = u64::from(regs.c[6] % 0x2000) + 1;
    regs.v[1] = std::array::from_fn(|_| random.below(limit + limit / 4) as u32);
    regs
}

/// Set the state in front of a slice, which `seed` stands for.
fn enter(machine: &mut Machine, seed: u64, handlers: bool) {
    let random = &mut Random(seed);
    let cpu = &mut machine.cpu;
    cpu.regs = addresses(random);
    cpu.halted = false;
    match random.below(3) {
        0 => cpu.monitor.clear(),
        _ => cpu.monitor.mark(u64::from(DATA) + 8 * random.below(4), 8),
    }
    if let Some(hw) = cpu.hardware.as_deref_mut() {
        // XE with UM, GM, both, none and EX.
        let modes = [1, 1, 1, 0b1001, 0b1000, 0, 0b10, 0b11];
        let status = 1 << 31 | modes[random.below(8) as usize] << 16;
        // This gives the lock of the translation buffer back.
        hw.return_from_exception(status);
        hw.write(6, status);
        hw.project_clocks(&mut cpu.regs.c);
        // The hardware has a copy of the vectors.
        hw.seed_vectors(hw.vector_index(), &cpu.regs);
    } else if let Some(vm) = &mut cpu.hvm {
        vm.user = false;
        if handlers {
            vm.service(0, 2, &mut [VECTORS; 32], |_, _| false).unwrap();
        }
        let enable = random.below(2) as u32;
        vm.service(0, 3, &mut [enable; 32], |_, _| false).unwrap();
        vm.user = random.below(4) != 0;
    }
}

/// What the harness does not compare.
fn events(machine: &Machine) -> impl PartialEq + std::fmt::Debug + use<> {
    let cpu = &machine.cpu;
    let vm = (cpu.hvm.as_ref()).map(|vm| (vm.events.clone(), vm.user));
    (vm, cpu.monitor.get(), cpu.halted)
}

/// The cause of the exception that a machine has taken.
fn cause(machine: &Machine) -> Option<u32> {
    let cpu = &machine.cpu;
    if cpu.regs.pc() & !0xff != VECTORS {
        return None;
    }
    let hardware = cpu.hardware.as_ref().map(|hw| hw.read(6) & 0xff);
    hardware.or_else(|| cpu.hvm.as_ref().map(|vm| vm.events.record[1] & 0xffff))
}

/// Run a packet in a loop with many different addresses. Returns the causes of
/// the exceptions, how many of them are [`REFUSED`], and the CPU with regions.
fn compare_faults(name: &str, packet: &[u32], mode: Mode) -> (BTreeSet<u32>, u64, Machine) {
    // { r12 = add(r12,#1) } { jump }
    let back = jump(-(packet.len() as i32) - 1);
    let code = [packet, &[0xb00c_c02c, back]].concat();
    let program = Program {
        mode,
        longest: 300,
        ..Program::new(HexagonIsa::V68, &code)
    };
    let mut random = Random(0x3c6e_f372_fe94_f82b);
    let seeds: Vec<_> = (0..SLICES).map(|_| random.next()).collect();
    let (mut causes, mut faults) = (BTreeSet::new(), 0);
    let mut expected = None;
    let (_, regions) = compare_with(&program, SLICES, |slice, machine| {
        if slice == 0 {
            open_window(machine);
        } else if machine.cpu.jit.enabled {
            let label = format!("{name} in {mode:?}, slice {}", slice - 1);
            assert_eq!(Some(events(machine)), expected, "{label}");
        } else {
            expected = Some(events(machine));
            let cause = cause(machine);
            faults += u64::from(cause.is_some_and(|cause| REFUSED.contains(&cause)));
            causes.extend(cause);
        }
        // The first exception without handlers ends the run.
        enter(machine, seeds[slice], slice < SLICES - 4);
    });
    (causes, faults, regions)
}

/// Executions of a packet by the transaction before all of its exceptions come
/// from native code. The first visit of an address has no region yet, and the
/// first limits that end inside of a block have no tail.
const COLD: u64 = 3;

/// Run all packets and expect the exceptions with these causes.
fn compare_all_faults(name: &str, mode: Mode, expected: &[u32]) {
    let mut causes = BTreeSet::new();
    for (packet, words, plain) in PACKETS {
        let (found, faults, regions) = compare_faults(packet, words, mode);
        causes.extend(found);
        let stats = regions.cpu.jit_stats();
        let end = regions.events.last();
        let label = format!("{packet} in {name} mode: {faults} faults, {stats:?}, {end:?}");
        if plain {
            assert!(faults > COLD, "{label}");
            assert!(stats.short_callouts + COLD >= faults, "{label}");
        }
    }
    for cause in expected {
        assert!(causes.contains(cause), "{cause:#x} in {causes:x?}");
    }
}

const IDLE: [u32; 8] = [0x5800_c000; 8];

/// V69 PRM Table 8-15 has the causes.
#[test]
fn exceptions_of_accesses_in_monitor_mode_equal_those_of_the_transaction() {
    let causes = [0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x70, 0x71];
    compare_all_faults("Monitor", Mode::Monitor(&IDLE), &causes);
}

#[test]
fn exceptions_of_accesses_in_a_virtual_machine_equal_those_of_the_transaction() {
    let causes = [0x20, 0x21, 0x22, 0x23, 0x24, 0x25];
    let mode = Mode::Virtual(&IDLE, AddressSpace::Table(TABLES));
    compare_all_faults("virtual", mode, &causes);
}

#[test]
fn an_exception_leaves_the_registers_of_its_packet() {
    let program = Program {
        mode: Mode::Virtual(&IDLE, AddressSpace::Table(TABLES)),
        // { memh(r0++#2) = r7 } { jump }
        ..Program::new(HexagonIsa::V68, &[0xab40_c708, 0x59ff_fffe])
    };
    let mut machine = program.start(Engine::Regions);
    open_window(&mut machine);
    enter(&mut machine, 1, true);
    machine.cpu.hvm.as_mut().expect("virtual machine").user = true;
    machine.cpu.regs.r[0] = WINDOW + 0xff0;
    machine.advance(40);
    // The stores behind the end of the first page have no permission.
    let vm = machine.cpu.hvm.as_ref().expect("virtual machine");
    assert_eq!(machine.cpu.regs.r[0], WINDOW + 0x1000);
    assert_eq!(vm.events.record[0], CODE);
    assert_eq!(vm.events.record[1] & 0xffff, 0x23);
    assert_eq!(vm.events.record[3], WINDOW + 0x1000);
    let stats = machine.cpu.jit_stats();
    assert_eq!(stats.short_callouts, 1, "{stats:?}");
}
