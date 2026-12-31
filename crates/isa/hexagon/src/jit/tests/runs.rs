//! Whole programs in regions and in the interpreter. All CPUs stop after the
//! same number of packets and are compared there.
use super::programs::*;
use super::*;
use crate::HexagonCore;
use crate::decode::TlbCommand;
use crate::hvm::mmu::AddressSpace;
use rax_contracts::RetirementStop;

const VECTORS_AT: u32 = 0x1800;

/// How a machine executes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Engine {
    Interpreter,
    Regions,
    /// Regions with a comparison of every packet.
    Verified,
}

pub(super) struct Machine {
    pub(super) ram: Arc<GuestMemoryMmap>,
    pub(super) cpu: HexagonVcpu,
    /// Device accesses and faults.
    pub(super) events: Vec<String>,
}

/// The CPU of a program, with the code of its event vectors.
#[derive(Clone, Copy, Debug)]
pub(super) enum Mode<'a> {
    User,
    /// A virtual processor.
    Virtual(&'a [u32], AddressSpace),
    /// The only thread of a core in Monitor mode.
    Monitor(&'a [u32]),
}

/// A program at [`CODE`] with random data behind it.
pub(super) struct Program<'a> {
    pub(super) isa: HexagonIsa,
    pub(super) code: &'a [u32],
    pub(super) ram: usize,
    pub(super) mode: Mode<'a>,
    pub(super) endian: Endianness,
    /// Packets of the longest slice.
    pub(super) longest: u64,
}

impl<'a> Program<'a> {
    pub(super) fn new(isa: HexagonIsa, code: &'a [u32]) -> Self {
        Self {
            isa,
            code,
            ram: RAM,
            mode: Mode::User,
            endian: Endianness::Little,
            longest: 3000,
        }
    }

    pub(super) fn start(&self, engine: Engine) -> Machine {
        let ram =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), self.ram)]).unwrap());
        let mut random = Random(0x0123_4567_89ab_cdef);
        let data: Vec<u8> = (0..0x2_0000).map(|_| random.next() as u8).collect();
        ram.write_slice(&data, GuestAddress(DATA.into())).unwrap();
        load_as(&ram, CODE, self.code, self.endian);
        let mut cpu = match self.mode {
            Mode::User => HexagonVcpu::new(0, Arc::clone(&ram), self.isa, self.endian),
            Mode::Virtual(vectors, map) => {
                load_as(&ram, VECTORS_AT, vectors, self.endian);
                let mut cpu = HexagonVcpu::new_hvm(0, Arc::clone(&ram), self.isa, self.endian);
                cpu.hvm.as_mut().expect("virtual processor").map = map;
                cpu
            }
            Mode::Monitor(vectors) => {
                load_as(&ram, VECTORS_AT, vectors, self.endian);
                let core = HexagonCore::new(self.isa, 1).unwrap();
                core.vcpu(0, Arc::clone(&ram), self.endian).unwrap()
            }
        };
        cpu.jit.enabled = engine != Engine::Interpreter;
        cpu.jit.verify = engine == Engine::Verified;
        cpu.jit.region_threshold = 2;
        let mut regs = HexagonRegisters::default();
        regs.set_pc(CODE);
        regs.r[29] = DATA + 0x1_0000;
        cpu.set_state(&CpuState::hexagon(regs)).unwrap();
        Machine {
            ram,
            cpu,
            events: Vec::new(),
        }
    }
}

impl Machine {
    /// Advance by `packets` attempts in a new slice, like behind a change of
    /// memory or registers by the host. Returns false after a fault.
    pub(super) fn advance(&mut self, packets: u64) -> bool {
        self.cpu.begin_regions();
        self.go_on(packets)
    }

    /// The same in the slice of the last turn. Regions then know about the
    /// stores of other CPUs only what these have reported.
    pub(super) fn go_on(&mut self, packets: u64) -> bool {
        let mut left = packets;
        while left != 0 {
            let (steps, exit) = match self.cpu.step_regions(left) {
                Ok(result) => result,
                Err(error) => {
                    self.events.push(format!("{error:?}"));
                    return false;
                }
            };
            left -= steps;
            let Some(exit) = exit else {
                continue;
            };
            self.events.push(format!("{exit:?}"));
            if let VcpuExit::MmioRead { addr, size } = exit {
                let value = (addr as u32 ^ self.events.len() as u32).wrapping_mul(0x9e37_79b9);
                self.cpu
                    .complete_io_in(&value.to_le_bytes()[..usize::from(size)]);
            }
        }
        true
    }

    pub(super) fn state(&self) -> (Vec<u32>, u64) {
        let CpuState::Hexagon(state) = self.cpu.get_state().unwrap() else {
            unreachable!("state of another guest");
        };
        let regs = state.regs;
        let predicates = regs.p.iter().map(|&p| u32::from(p));
        let words = (regs.r.iter().copied())
            .chain(predicates)
            .chain(regs.c.iter().copied())
            .chain(regs.v.iter().flatten().copied())
            .chain(regs.q.iter().flatten().copied())
            .collect();
        (words, self.cpu.instruction_count())
    }

    pub(super) fn memory(&self, bytes: usize) -> Vec<u8> {
        let mut data = vec![0; bytes];
        self.ram.read_slice(&mut data, GuestAddress(0)).unwrap();
        data
    }

    pub(super) fn registers(&self) -> HexagonRegisters {
        self.cpu.regs.clone()
    }
}

/// Run a program in slices of random length and compare all engines behind
/// each of them. `between` changes a machine before every slice. Returns the
/// interpreter and the CPU with regions.
pub(super) fn compare_with(
    program: &Program,
    slices: usize,
    mut between: impl FnMut(usize, &mut Machine),
) -> (Machine, Machine) {
    let mut machines = [Engine::Interpreter, Engine::Regions, Engine::Verified]
        .map(|engine| program.start(engine));
    let mut random = Random(0x5bd1_e995_1234_5678);
    'slices: for slice in 0..slices {
        let packets = match slice % 4 {
            0 => 1 + random.below(9),
            1 => 1 + random.below(300),
            _ => 1 + random.below(program.longest),
        };
        let mut runs = true;
        for machine in &mut machines {
            between(slice, machine);
            runs = machine.advance(packets);
        }
        let expected = (
            machines[0].state(),
            machines[0].memory(program.ram),
            machines[0].events.clone(),
        );
        for (machine, engine) in machines[1..].iter().zip(["regions", "verified regions"]) {
            let label = format!("{engine} on {:?}, slice {slice} of {packets}", program.isa);
            assert_eq!(machine.events, expected.2, "events of {label}");
            let state = machine.state();
            assert_eq!(state.1, expected.0.1, "packets of {label}");
            for (index, (a, b)) in state.0.iter().zip(&expected.0.0).enumerate() {
                assert_eq!(a, b, "word {index} of the registers of {label}");
            }
            assert!(
                machine.memory(program.ram) == expected.1,
                "memory of {label}"
            );
            let hardware = [machine, &machines[0]].map(|m| m.cpu.hardware());
            let changed: Vec<_> = (0..128)
                .map(|index| (index, hardware.map(|hw| hw.map(|hw| hw.read(index)))))
                .filter(|(_, [actual, expected])| actual != expected)
                .collect();
            assert!(
                hardware[0] == hardware[1],
                "Monitor state of {label}, registers {changed:x?}"
            );
            let [expected, actual] =
                [&machines[0], machine].map(|m| (m.cpu.dma(), m.cpu.fp_traps()));
            assert_eq!(actual, expected, "DMA engine and FP traps of {label}");
        }
        if !runs {
            break 'slices;
        }
    }
    let [interpreter, regions, verified] = machines;
    // Regions are not verified while another CPU can use the memory.
    if !verified.cpu.shares_memory() {
        let events = interpreter.events.last();
        assert_ne!(verified.cpu.jit_stats().verified_packets, 0, "{events:?}");
        assert_eq!(verified.cpu.jit_stats().region_entries, 0);
        // Native code can also do some of these packets, but not always.
        let served = regions.cpu.jit_stats().short_callouts;
        let checked = verified.cpu.jit_stats().verified_callouts;
        let code = program.code;
        assert!(checked >= served, "{checked} of {served}, {code:08x?}");
    }
    (interpreter, regions)
}

pub(super) fn compare(program: &Program, slices: usize) -> (Machine, Machine) {
    compare_with(program, slices, |_, _| {})
}

/// Share of the packets that ran in regions, in percent.
pub(super) fn share(machine: &Machine) -> u64 {
    machine.cpu.jit_stats().region_packets * 100 / machine.cpu.instruction_count()
}

const REVISIONS: [HexagonIsa; 4] = [
    HexagonIsa::V5,
    HexagonIsa::V60,
    HexagonIsa::V67,
    HexagonIsa::V69,
];

#[test]
fn loops_calls_and_branches_stay_in_regions() {
    for isa in REVISIONS {
        for code in [DOT_PRODUCT, FLOW, CONDITIONAL, CHOICES, CALLS] {
            let (interpreter, regions) = compare(&Program::new(isa, code), 24);
            assert_eq!(interpreter.events, [""; 0], "{isa:?}");
            assert!(share(&regions) > 95, "{:?}", regions.cpu.jit_stats());
        }
    }
}

#[test]
fn big_endian_programs_stay_in_regions() {
    for code in [
        DOT_PRODUCT,
        FLOW,
        CONDITIONAL,
        CHOICES,
        CALLS,
        VECTOR_FILTER,
        VECTORS,
        TABLES,
    ] {
        let program = Program {
            endian: Endianness::Big,
            ..Program::new(HexagonIsa::V68, code)
        };
        let (interpreter, regions) = compare(&program, 24);
        assert_eq!(interpreter.events, [""; 0]);
        assert!(share(&regions) > 95, "{:?}", regions.cpu.jit_stats());
    }
}

/// V68 PRM §1.5: a processor can have either order of the bytes of a scalar.
/// The bytes of a vector register keep theirs.
#[test]
fn a_big_endian_scalar_starts_with_its_most_significant_byte() {
    const ACCESSES: [u32; 9] = [
        0xa180_c200, // { memw(r0+#0) = r2 }
        0xa140_c202, // { memh(r0+#4) = r2 }
        0xa100_c206, // { memb(r0+#6) = r2 }
        0xa1c0_c201, // { memd(r0+#8) = r3:2 }
        0x9180_c004, // { r4 = memw(r0+#0) }
        0x9160_c025, // { r5 = memuh(r0+#2) }
        0x3e40_c005, // { memw(r0+#0) += r5 }
        0x9060_c026, // { r6 = memubh(r0+#2) }
        0x5800_c000, // { jump . }
    ];
    let mut regs = HexagonRegisters::default();
    regs.set_pc(CODE);
    regs.r[0] = DATA;
    regs.r[2] = 0x1122_3344;
    regs.r[3] = 0x5566_7788;
    let ram = memory();
    load_as(&ram, CODE, &ACCESSES, Endianness::Big);
    let mut cpu = cpu_as(&ram, HexagonIsa::V68, Endianness::Big, &regs);
    let (steps, exit) = cpu.step_regions(20).unwrap();
    assert!(exit.is_none());
    assert_eq!(native_packets(&cpu), steps);
    let mut bytes = [0; 16];
    ram.read_slice(&mut bytes, GuestAddress(DATA.into()))
        .unwrap();
    // The memory operation added 0x3344.
    assert_eq!(bytes[..4], [0x11, 0x22, 0x66, 0x88]);
    assert_eq!(bytes[4..7], [0x33, 0x44, 0x44]);
    assert_eq!(bytes[8..], [0x55, 0x66, 0x77, 0x88, 0x11, 0x22, 0x33, 0x44]);
    assert_eq!(cpu.regs.r[4], 0x1122_3344);
    assert_eq!(cpu.regs.r[5], 0x3344);
    // The first byte in memory is the low one here.
    assert_eq!(cpu.regs.r[6], 0x0088_0066);
}

#[test]
fn vector_kernels_stay_in_regions() {
    for isa in [HexagonIsa::V68, HexagonIsa::V69] {
        let masked = tables_with_byte_masks();
        for code in [VECTOR_FILTER, QFLOAT_FILTER, VECTORS, TABLES, &masked] {
            let (_, regions) = compare(&Program::new(isa, code), 12);
            assert!(share(&regions) > 95, "{:?}", regions.cpu.jit_stats());
        }
    }
}

#[test]
fn gathers_and_scatters_use_the_local_memory_of_a_core() {
    let code = [LOCAL_MEMORY, TABLES].concat();
    for isa in [HexagonIsa::V68, HexagonIsa::V69] {
        let program = Program {
            mode: Mode::Monitor(&[]),
            ..Program::new(isa, &code)
        };
        let (interpreter, regions) = compare(&program, 24);
        assert_eq!(interpreter.events, [""; 0], "{isa:?}");
        assert_ne!(interpreter.registers().v[7], [0; 32]);
        assert!(share(&regions) > 95, "{:?}", regions.cpu.jit_stats());
    }
}

#[test]
fn transfers_of_system_registers_stay_in_regions() {
    let mut guest = TRANSFERS.to_vec();
    guest[SYSTEM_CALL] = 0x7f00_c000; // { nop }
    let service = Mode::Virtual(&[], AddressSpace::Bootstrap);
    for (mode, code) in [(service, &guest[..]), (Mode::Monitor(&[]), TRANSFERS)] {
        for packets in [64, 3] {
            let program = Program {
                mode,
                ..Program::new(HexagonIsa::V68, code)
            };
            let (interpreter, regions) = compare_with(&program, 40, |_, machine| {
                machine.cpu.jit.region_options.packets = packets;
            });
            assert_eq!(interpreter.events, [""; 0]);
            let r = interpreter.registers().r;
            assert!(r[9] > 100, "{r:?}");
            assert!(r[8] > 100 || code != TRANSFERS, "{r:?}");
            assert!(share(&regions) > 98, "{:?}", regions.cpu.jit_stats());
        }
    }
}

#[test]
fn a_scatter_beyond_its_page_faults() {
    let program = Program {
        mode: Mode::Virtual(SKIP, AddressSpace::Table(0x8000)),
        ..Program::new(HexagonIsa::V68, TWO_PAGES)
    };
    let (interpreter, regions) = compare_with(&program, 40, |slice, machine| {
        if slice == 0 {
            load_system(&machine.ram);
        }
    });
    assert_eq!(interpreter.events, [""; 0]);
    let r = interpreter.registers().r;
    // Both scatters fault in every second iteration.
    assert!(r[20].abs_diff(r[8]) < r[8] / 8, "{} of {}", r[20], r[8]);
    assert!(share(&regions) > 60, "{:?}", regions.cpu.jit_stats());
}

#[test]
fn regions_continue_in_linked_regions() {
    const PACKETS: u64 = 60_000;
    for code in [DOT_PRODUCT, CALLS, FLOW, VECTOR_FILTER] {
        let program = Program::new(HexagonIsa::V68, code);
        let mut interpreter = program.start(Engine::Interpreter);
        let mut regions = program.start(Engine::Regions);
        regions.cpu.jit.region_options.packets = 2;
        for _ in 0..2 {
            interpreter.advance(PACKETS);
            regions.advance(PACKETS);
            assert_eq!(regions.state(), interpreter.state());
            assert!(regions.memory(program.ram) == interpreter.memory(program.ram));
        }
        let stats = regions.cpu.jit_stats();
        assert!(stats.region_links > 4, "{stats:?}");
        assert!(
            stats.region_packets > 100 * stats.region_entries,
            "{stats:?}"
        );
    }
}

/// The vCPU forgets all regions when there are too many. Their numbers then
/// stand for other ones.
#[test]
fn a_program_with_too_many_regions_starts_again() {
    const PACKETS: u32 = 5000;
    // { r1 = add(r1,#n) } or { r2 = add(r2,#n) }
    let mut code: Vec<u32> = (0..PACKETS)
        .map(|n| 0xb000_c000 | (n & 0xff) << 5 | (n % 2 + 1) * 0x1_0001)
        .collect();
    let back = PACKETS.wrapping_neg();
    code.push(0x5800_c000 | (back >> 13 & 0x1ff) << 16 | (back & 0x1fff) << 1); // { jump CODE }
    let program = Program::new(HexagonIsa::V68, &code);
    let mut machines = [Engine::Interpreter, Engine::Regions].map(|engine| program.start(engine));
    machines[1].cpu.jit.region_options.packets = 1;
    for _ in 0..5 {
        let [interpreter, regions] = &mut machines;
        interpreter.advance(u64::from(PACKETS) - 7);
        regions.advance(u64::from(PACKETS) - 7);
        assert_eq!(regions.state(), interpreter.state());
    }
    let stats = machines[1].cpu.jit_stats();
    assert!(stats.regions > 5000, "{stats:?}");
}

/// A loop from the last page of the address space to the first one. One of its
/// packets and two vector loads have parts in both. The gather faults, because
/// these pages are not in the local memory.
///
/// ```text
/// .org 0xffffffec
/// { loop0(0xfffffffc,#5) }
/// { r1 = add(r1,#1) }
/// { r0 = memw(r4+#0) }                            // the last word
/// { r2 = add(r2,r0) }
/// { r3 = ##0x12345678 }
/// { memd(r5+#0) = r3:2 }
/// { r7 = add(r7,#1) ; nop }:endloop0
/// { r6 = add(pc,#4) }
/// { v1 = vmem(r8+#0) }
/// { v2 = vmemu(r8+#1) }
/// { v4 = vmemu(r8+#0) }
/// { vtmp.w = vgather(r9,m0,v3.w).w ; vmem(r10+#0) = vtmp.new }
/// { r11 = add(r11,#1) }
/// { jumpr r28 }
/// ```
#[test]
fn a_loop_over_the_end_of_the_address_space_equals_the_interpreter() {
    const WRAP: [u32; 17] = [
        0x6900_c121,
        0xb001_c021,
        0x9184_c000,
        0xf302_c002,
        0x0123_5159,
        0x7800_c703,
        0xa1c5_c200,
        0xb007_8027,
        0x7f00_c000,
        0x6a49_c206,
        0x2808_c001,
        0x2808_c1e2,
        0x2808_c0e4,
        0x2f09_4003,
        0x282a_c022,
        0xb00b_c02b,
        0x529c_c000,
    ];
    // Every event vector jumps to a handler that skips one word:
    // { r12 = elr }  { r12 = add(r12,#4) }  { elr = r12 }
    // { r20 = add(r20,#1) }  { rte }
    const HANDLER: [u32; 5] = [
        0x6e83_c00c,
        0xb00c_c08c,
        0x670c_c003,
        0xb014_c034,
        0x57e0_c000,
    ];
    let mut vectors: Vec<u32> = (0..32).map(|n| 0x5800_c000 | (32 - n) << 1).collect();
    vectors.extend(HANDLER);
    let start = 0u32.wrapping_sub(20);
    let program = Program {
        mode: Mode::Monitor(&vectors),
        ..Program::new(HexagonIsa::V68, &[])
    };
    for packets in [64, 2] {
        let (interpreter, regions) = compare_with(&program, 40, |slice, machine| {
            if slice != 0 {
                return;
            }
            machine.cpu.jit.region_options.packets = packets;
            load(&machine.ram, 0x3fec, &WRAP[..5]);
            load(&machine.ram, 0x2000, &WRAP[5..]);
            let hw = machine.cpu.hardware.as_deref_mut().expect("Monitor");
            // Page 0 is at 0x2000, the last one at 0x3000, and the one in
            // front of it has data.
            let pages = [
                (0, 2),
                (1, 1),
                (0x20, 0x20),
                (0xf_fffe, 0x21),
                (0xf_ffff, 3),
            ];
            for (index, (page, physical)) in (0..).zip(pages) {
                let entry = 0b11 << 62 | page << 32 | 0xf7 << 24 | physical << 1 | 1;
                let write = hw.request_tlb(TlbCommand::Write, index, entry);
                hw.publish_tlb(write.change.expect("written entry"));
            }
            hw.write(6, 1 << 31); // SSR.XE
            hw.write(16, VECTORS_AT); // EVB
            hw.write(18, 1); // SYSCFG with the MMU
            let regs = &mut machine.cpu.regs;
            regs.r[4] = 0u32.wrapping_sub(4);
            regs.r[5] = 0xffff_e008;
            regs.r[8] = 0u32.wrapping_sub(124);
            regs.r[9] = 0u32.wrapping_sub(256);
            regs.r[10] = DATA + 0x800;
            regs.r[28] = start;
            regs.c[6] = 0x1ff;
            for (index, offset) in regs.v[3].iter_mut().enumerate() {
                *offset = 16 * index as u32;
            }
            regs.set_pc(start);
        });
        assert_eq!(interpreter.events, [""; 0]);
        let registers = interpreter.registers();
        let r = registers.r;
        assert!(r[11] > 100 && r[7] / 5 >= r[11], "{r:?}");
        // Only the gather and the store of its result fault.
        assert!(r[20].abs_diff(2 * r[11]) < 3, "{r:?}");
        assert_eq!(registers.v[4][31], WRAP[5]);
        let stats = regions.cpu.jit_stats();
        assert!(share(&regions) > 50, "{stats:?}, {} faults", r[20]);
    }
}

#[test]
fn writes_of_the_status_register_stay_in_regions() {
    let (interpreter, regions) = compare(&Program::new(HexagonIsa::V68, STATUS), 40);
    let stats = regions.cpu.jit_stats();
    assert!(share(&regions) > 98, "{stats:?}");
    // Only the packet counter's enable needs the vCPU.
    assert_ne!(stats.region_callouts, 0);
    assert_ne!(interpreter.registers().c[18], 0);
}

#[test]
fn stores_into_the_running_code_take_effect_at_the_next_packet() {
    let (_, regions) = compare(&Program::new(HexagonIsa::V68, PATCH), 24);
    assert_ne!(regions.cpu.jit_stats().region_packets, 0);
}

#[test]
fn code_changes_between_two_runs_are_seen() {
    let mut program = DOT_PRODUCT.to_vec();
    // The small regions reach the changed packet through links.
    for packets in [64, 1] {
        let (_, regions) = compare_with(
            &Program::new(HexagonIsa::V68, DOT_PRODUCT),
            40,
            |slice, machine| {
                machine.cpu.jit.region_options.packets = packets;
                // { r6 += mpyi(r4,r5) } becomes { r6 -= mpyi(r4,r5) } and back.
                program[13] = 0xef04_4506 ^ ((slice as u32 / 5 & 1) << 23);
                load(&machine.ram, CODE, &program);
            },
        );
        assert!(regions.cpu.jit_stats().regions > 4);
        assert!(share(&regions) > 90, "{:?}", regions.cpu.jit_stats());
    }
}

/// The host can change registers and memory between two runs. The regions keep
/// their links nevertheless.
#[test]
fn links_outlive_a_run() {
    for code in [CALLS, FLOW, VECTOR_FILTER, VECTORS] {
        let program = Program::new(HexagonIsa::V68, code);
        let (_, regions) = compare_with(&program, 120, |slice, machine| {
            machine.cpu.jit.region_options.packets = 2;
            if slice % 3 == 2 {
                let regs = &mut machine.cpu.regs;
                let vectors = regs.v.iter_mut().map(|vector| &mut vector[..]);
                let predicates = regs.q.iter_mut().map(|predicate| &mut predicate[..]);
                for (index, register) in vectors.chain(predicates).enumerate() {
                    register[slice % 4] ^= (index as u32 + 1) * 0x0103_0507;
                }
            }
        });
        let stats = regions.cpu.jit_stats();
        assert!(share(&regions) > 90, "{stats:?}");
        assert!(stats.region_links < 80, "{stats:?}");
    }
}

#[test]
fn locked_accesses_and_stores_between_them_agree() {
    let (interpreter, regions) = compare(&Program::new(HexagonIsa::V68, LOCKED), 24);
    assert_eq!(interpreter.events, [""; 0]);
    assert_ne!(interpreter.registers().r[1], 0);
    // One of ten pairs loses its reservation to a store.
    assert!(share(&regions) > 80, "{:?}", regions.cpu.jit_stats());
}

#[test]
fn atomic_sequences_stay_in_regions() {
    let (interpreter, regions) = compare(&Program::new(HexagonIsa::V68, ATOMICS), 24);
    assert_eq!(interpreter.events, [""; 0]);
    let r = interpreter.registers().r;
    // An exchange succeeds, or gives up, in all iterations but the last one.
    assert!((r[4] / 2).abs_diff(r[10]) < 3, "{} of {}", r[10], r[4]);
    assert!(share(&regions) > 95, "{:?}", regions.cpu.jit_stats());
}

#[test]
fn a_reservation_covers_all_mappings_of_its_page() {
    let program = Program {
        mode: Mode::Virtual(PAGER, AddressSpace::Table(0x8000)),
        ..Program::new(HexagonIsa::V68, ALIASES)
    };
    let (interpreter, regions) = compare_with(&program, 40, |slice, machine| {
        if slice == 0 {
            // A 4 MiB identity page, and two pages of 4 KiB at 0x10_0000.
            load(&machine.ram, 0x8000, &[0xfe5, 0x9000]);
            load(&machine.ram, 0x9000, &[0x10_0fe0, 0x10_0fe0]);
        }
    });
    let r = interpreter.registers().r;
    // The store of every eighth iteration takes the first reservation away.
    let [iterations, first, second] = [r[5], r[6], r[8]];
    assert!((iterations - iterations / 8).abs_diff(first) < 3, "{r:?}");
    assert!(iterations.abs_diff(second) < 3, "{r:?}");
    assert!(share(&regions) > 80, "{:?}", regions.cpu.jit_stats());
}

#[test]
fn device_accesses_leave_regions_in_order() {
    let program = Program::new(HexagonIsa::V68, DEVICE);
    let (interpreter, regions) = compare(&program, 24);
    for kind in ["MmioRead", "MmioWrite"] {
        let count = |machine: &Machine| {
            let events = machine.events.iter();
            events.filter(|event| event.starts_with(kind)).count()
        };
        assert!(count(&interpreter) > 100, "{:?}", interpreter.events.last());
    }
    assert!(share(&regions) > 50, "{:?}", regions.cpu.jit_stats());
}

#[test]
fn a_packet_with_a_failing_store_has_no_effect() {
    let program = Program {
        ram: 0x20_0000,
        ..Program::new(HexagonIsa::V68, END_OF_RAM)
    };
    let (interpreter, _) = compare_with(&program, 200, |_, machine| {
        // Only the devices of the test end a slice early.
        machine.events.truncate(4);
    });
    assert!(!interpreter.events.is_empty());
}

fn paged(root: u32) -> impl FnMut(usize, &mut Machine) {
    move |slice, machine| {
        if slice == 0 {
            // A 4 MiB identity page and the table of the pages above it,
            // which starts without entries.
            load(&machine.ram, root, &[0xfe5, 0x9000]);
        }
    }
}

#[test]
fn page_faults_and_table_changes_are_precise() {
    let program = Program {
        mode: Mode::Virtual(PAGER, AddressSpace::Table(0x8000)),
        ..Program::new(HexagonIsa::V68, PAGED_USER)
    };
    let (interpreter, regions) = compare_with(&program, 40, paged(0x8000));
    let faults = u64::from(interpreter.registers().r[20]);
    assert!(faults > 100, "handled page faults");
    let stats = regions.cpu.jit_stats();
    assert!(share(&regions) > 80, "{stats:?}");
    // The handler of a fault stores to the page table twice.
    assert!(
        stats.marked_stores > 2 * faults - 20,
        "{faults} faults, {stats:?}"
    );
}

/// Tables for [`SYSTEM_CALLS`], a 4 MiB identity page and 16 pages above it.
pub(super) fn load_system(ram: &GuestMemoryMmap) {
    load(ram, 0x8000, &[0xfe5, 0x9000]);
    let pages: Vec<u32> = (0..16).map(|page| 0x10_0fe0 + (page << 12)).collect();
    load(ram, 0x9000, &pages);
}

#[test]
fn a_program_and_its_kernel_stay_in_regions() {
    let program = Program {
        mode: Mode::Virtual(SERVICE, AddressSpace::Table(0x8000)),
        ..Program::new(HexagonIsa::V68, SYSTEM_CALLS)
    };
    // Each call is a trap0 and a vmrte. If regions are small, one of them is the
    // first packet of a region, and a function of the vCPU executes it.
    for packets in [64, 2] {
        let (interpreter, regions) = compare_with(&program, 60, |slice, machine| {
            machine.cpu.jit.region_options.packets = packets;
            if slice == 0 {
                load_system(&machine.ram);
            }
        });
        let calls = u64::from(interpreter.registers().r[21]);
        assert!(calls > 100, "system calls");
        let stats = regions.cpu.jit_stats();
        assert!(share(&regions) > 95, "{stats:?}");
        let served = if packets == 2 { calls } else { 0 };
        assert!(stats.region_callouts < served + 20, "{stats:?}");
        let transactions = stats.region_callouts - stats.short_callouts;
        assert!(transactions < 10, "{stats:?}");
        assert!(stats.region_entries > 2 * calls - 20, "{stats:?}");
        // Small regions need links, and a call keeps those of both sides.
        assert!(stats.region_links < 50, "{stats:?}");
    }
}

/// Tables and code of [`PROCESSES`], whose spaces start with the same identity
/// page.
fn load_processes(ram: &GuestMemoryMmap) {
    for (root, table, data) in [(0x8000, 0x9000, 0x10_0fe0), (0xa000, 0xb000, 0x12_0fe0)] {
        load(ram, root, &[0xfe5, table]);
        // The last of the 17 pages has the code.
        let pages: Vec<u32> = (0..17).map(|page| data + (page << 12)).collect();
        load(ram, table, &pages);
    }
    load(ram, 0x11_0000, &PROCESSES[12..24]);
    load(ram, 0x13_0000, &PROCESSES[24..36]);
}

#[test]
fn processes_with_code_at_the_same_address_keep_their_regions() {
    let program = Program {
        mode: Mode::Virtual(SCHEDULER, AddressSpace::Table(0x8000)),
        ..Program::new(HexagonIsa::V68, PROCESSES)
    };
    // The host moves another page of the second program between two runs, and
    // does not report it.
    for unreported in [false, true] {
        let (interpreter, regions) = compare_with(&program, 60, |slice, machine| {
            if slice == 0 {
                load_processes(&machine.ram);
            }
            if unreported {
                let page = 0x12_5fe0 ^ (slice as u32 / 3 & 1) << 17;
                load(&machine.ram, 0xb014, &[page]);
            }
        });
        assert!(
            interpreter.registers().r[21] > 100,
            "changes of the program"
        );
        let stats = regions.cpu.jit_stats();
        assert!(share(&regions) > 80, "{stats:?}");
        // The programs and the kernel need a few regions each. None of them is
        // compiled again because of the other program or a moved page.
        assert!(stats.regions < 12, "{stats:?}");
    }
}

#[test]
fn a_memory_operation_on_a_page_without_read_permission_faults() {
    let program = Program {
        mode: Mode::Virtual(SKIP, AddressSpace::Table(0x8000)),
        ..Program::new(HexagonIsa::V68, WRITE_ONLY)
    };
    let (interpreter, regions) = compare_with(&program, 40, |slice, machine| {
        if slice == 0 {
            // A 4 MiB identity page, and a page at 4 MiB with only the user
            // and write permissions.
            load(&machine.ram, 0x8000, &[0xfe5, 0x9000]);
            load(&machine.ram, 0x9000, &[0x10_05e0]);
        }
    });
    let r = interpreter.registers().r;
    // Only the memory operation reads.
    assert!(r[20] > 100, "{} faults", r[20]);
    assert_eq!(r[21], r[20].wrapping_mul(0x40_0008));
    assert_ne!(regions.cpu.jit_stats().region_packets, 0);
}

#[test]
fn timer_interrupts_arrive_at_the_same_packet() {
    let program = Program {
        mode: Mode::Virtual(TICK, AddressSpace::Bootstrap),
        ..Program::new(HexagonIsa::V68, INTERRUPTED)
    };
    let (interpreter, regions) = compare(&program, 120);
    assert!(interpreter.registers().r[20] > 10, "timer interrupts");
    assert!(share(&regions) > 90, "{:?}", regions.cpu.jit_stats());
}

/// The interrupt that becomes pending inside of a section arrives behind the
/// packet that enables interrupts again.
#[test]
fn sections_without_interrupts_stay_in_regions() {
    let mut uncounted = CRITICAL.to_vec();
    uncounted[COUNT_GUEST] = 0x7f00_c000; // { nop }
    for (code, native) in [(&uncounted[..], 97), (CRITICAL, 60)] {
        for packets in [64, 3] {
            let program = Program {
                mode: Mode::Virtual(SAVED_TICK, AddressSpace::Bootstrap),
                ..Program::new(HexagonIsa::V68, code)
            };
            let (interpreter, regions) = compare_with(&program, 120, |_, machine| {
                machine.cpu.jit.region_options.packets = packets;
            });
            assert_eq!(interpreter.events, [""; 0]);
            let registers = interpreter.registers();
            let r = registers.r;
            assert!(r[20] > 10, "{} timer interrupts", r[20]);
            // Interrupts are on before and off inside of a section.
            assert!(r[12] > 1000 && r[12] - r[19] < 2 && r[16] == 0, "{r:?}");
            assert_ne!(registers.c[18] == 0, code == CRITICAL);
            let stats = regions.cpu.jit_stats();
            assert!(share(&regions) > native, "{stats:?}");
        }
    }
}

#[test]
fn a_monitor_and_its_user_program_run_in_regions() {
    for isa in [HexagonIsa::V68, HexagonIsa::V69] {
        let program = Program {
            mode: Mode::Monitor(MONITOR_EVENTS),
            ..Program::new(isa, MONITOR)
        };
        let (interpreter, regions) = compare(&program, 120);
        assert_eq!(interpreter.events, [""; 0], "{isa:?}");
        let r = interpreter.registers().r;
        for (events, name) in [(r[22], "misses"), (r[18], "traps"), (r[19], "ticks")] {
            assert!(events > 10, "{events} {name} on {isa:?}");
        }
        let stats = regions.cpu.jit_stats();
        assert!(share(&regions) > 50, "{stats:?}");
        assert!(stats.short_callouts > r[18].into(), "{stats:?}");
    }
}

#[cfg(feature = "debug")]
#[test]
fn breakpoints_and_single_steps_stop_at_their_packets() {
    let mut machine = Program::new(HexagonIsa::V68, DOT_PRODUCT).start(Engine::Regions);
    machine.advance(5000);
    assert_ne!(machine.cpu.jit_stats().region_packets, 0);
    let address = machine.registers().pc();
    machine.cpu.set_single_step(true);
    let steps = machine.cpu.instruction_count();
    let exit = machine.cpu.run().unwrap();
    assert!(matches!(exit, VcpuExit::GdbStep), "{exit:?}");
    assert_eq!(machine.cpu.instruction_count(), steps + 1);
    machine.cpu.set_single_step(false);
    machine.cpu.set_debug_breakpoint(address.into()).unwrap();
    let exit = machine.cpu.run().unwrap();
    let expected = u64::from(address);
    assert!(
        matches!(exit, VcpuExit::GdbBreakpoint { addr } if addr == expected),
        "{exit:?}"
    );
    assert_eq!(machine.registers().pc(), address);
    machine.cpu.clear_debug_breakpoint(expected).unwrap();
    assert!(machine.cpu.regions_allowed());
}

/// The coordinator of a VM only runs CPUs with budgets. Small ones step single
/// packets.
#[test]
fn a_budget_ends_at_the_same_packet_in_all_engines() {
    let paged = Program {
        mode: Mode::Virtual(PAGER, AddressSpace::Table(0x8000)),
        ..Program::new(HexagonIsa::V68, PAGED_USER)
    };
    let timer = Program {
        mode: Mode::Virtual(TICK, AddressSpace::Bootstrap),
        ..Program::new(HexagonIsa::V68, INTERRUPTED)
    };
    for (program, native) in [
        (Program::new(HexagonIsa::V68, FLOW), 90),
        (Program::new(HexagonIsa::V68, DEVICE), 40),
        (paged, 40),
        (timer, 90),
    ] {
        let mut machines =
            [Engine::Interpreter, Engine::Regions].map(|engine| program.start(engine));
        for machine in &mut machines {
            load(&machine.ram, 0x8000, &[0xfe5, 0x9000]);
        }
        let mut random = Random(0x7a3d_9f10_2b4c_6e85);
        for turn in 0..60 {
            let budget = match turn % 4 {
                0 => random.below(4),
                1 => random.below(200),
                _ => random.below(9000),
            };
            let stops = machines.each_mut().map(|machine| {
                let before = machine.cpu.instruction_count();
                let run = machine.cpu.run_retirement_budget(budget).unwrap();
                let retired = machine.cpu.instruction_count() - before;
                assert_eq!(run.retired, retired);
                assert!(retired <= budget);
                match run.stop {
                    RetirementStop::BudgetExhausted => assert_eq!(retired, budget),
                    RetirementStop::Exit(VcpuExit::MmioRead { size, .. }) => {
                        machine.cpu.complete_io_in(&[0x5a; 8][..usize::from(size)])
                    }
                    RetirementStop::Fault(ref error) => panic!("{error:?}"),
                    _ => assert!(retired < budget),
                }
                format!("{retired} packets, {:?}", run.stop)
            });
            assert_eq!(stops[1], stops[0], "turn {turn} of {budget}");
            let [expected, state] = machines.each_ref().map(Machine::state);
            assert_eq!(state, expected, "turn {turn} of {budget}");
            let [expected, bytes] = machines.each_ref().map(|machine| machine.memory(RAM));
            assert!(bytes == expected, "turn {turn} of {budget}");
        }
        let stats = machines[1].cpu.jit_stats();
        assert!(share(&machines[1]) > native, "{stats:?}");
    }
}

#[test]
fn a_run_ends_after_its_exact_number_of_packets() {
    for engine in [Engine::Regions, Engine::Interpreter] {
        let mut machine = Program::new(HexagonIsa::V68, CALLS).start(engine);
        for batch in 1..=2 {
            assert!(matches!(machine.cpu.run().unwrap(), VcpuExit::Hlt));
            assert_eq!(machine.cpu.instruction_count(), batch * 100_000);
        }
    }
}
