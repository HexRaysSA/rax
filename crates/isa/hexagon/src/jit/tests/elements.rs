//! Gathers and scatters whose elements have no entry in the page table of a
//! region. All of their packets stay in native code.
use super::runs::{Mode, Program, compare_with};
use super::stores::jump;
use super::*;
use crate::hvm::mmu::AddressSpace;

const SLICES: usize = 14;
const TABLE: u32 = 0x1f_f000;
/// Two pages at this distance share an entry.
const CONFLICT: u32 = 1 << 20;

/// Where the elements of a packet are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Spread {
    /// At the ends of pages. Many of them continue in the next page.
    Crossing,
    /// In two pages that share an entry.
    Conflicting,
    /// In more new pages than one packet can ask for.
    Many,
    /// In and behind the page with the code.
    BesideCode,
}

struct Case {
    name: &'static str,
    words: Vec<u32>,
    /// The offsets have 16 bits.
    halves: bool,
    adds: bool,
    seed: u64,
}

fn cases() -> Vec<Case> {
    let mut samples = samples::hvx();
    samples.retain(|sample| {
        let name = sample.name();
        name.starts_with("V6_vgather") || name.starts_with("V6_vscatter")
    });
    assert_eq!(samples.len(), 15);
    let case = |sample: &samples::Sample| {
        let mut random = Random(0x510e_527f_ade6_82d1 ^ (sample.opcode as u64) << 8);
        let name = sample.name();
        Case {
            name,
            words: samples::vary(sample, &mut random),
            halves: name.contains("mh") && !name.contains("mhw"),
            adds: name.ends_with("_add"),
            seed: random.next(),
        }
    };
    samples.iter().map(case).collect()
}

/// Registers for one slice.
fn place(random: &mut Random, spread: Spread, halves: bool) -> HexagonRegisters {
    let mut regs = registers(random, true);
    let (base, limit) = match spread {
        Spread::Crossing => (DATA + random.below(0x1000) as u32, 0x5fff),
        Spread::Conflicting => (DATA + random.below(0x1000) as u32, CONFLICT + 0xfff),
        Spread::Many => (DATA + random.below(0x1000) as u32, 0xf_ffff),
        Spread::BesideCode => (CODE + 0x801 + random.below(0x400) as u32, 0x17ff),
    };
    regs.r = [base; 32];
    regs.c[6] = limit;
    regs.c[7] = limit;
    let mut offset = || match spread {
        Spread::Crossing => {
            let end = (base | 0xfff) - base + random.below(5) as u32 * 0x1000;
            (end + 4).saturating_sub(random.below(8) as u32)
        }
        Spread::Conflicting => random.below(2) as u32 * CONFLICT + random.below(0x1000) as u32,
        Spread::Many | Spread::BesideCode => random.below(u64::from(limit) + 1) as u32,
    };
    for word in regs.v.iter_mut().flatten() {
        *word = offset();
        if halves {
            *word = *word & 0xffff | offset() << 16;
        }
    }
    for word in regs.q.iter_mut().flatten() {
        let any = random.next() as u32;
        *word = [u32::MAX, any, any & 1][random.below(3) as usize];
    }
    regs
}

/// Run each gather and scatter in a loop, with other addresses in every slice.
/// With `shared`, another processor uses the same memory.
fn compare_elements(spread: Spread, mode: Mode, endian: Endianness, shared: bool) {
    let far = matches!(spread, Spread::Conflicting | Spread::Many);
    let mut served = 0;
    for case in cases().iter().filter(|case| !(far && case.halves)) {
        let code = [&case.words[..], &[jump(-(case.words.len() as i32))]].concat();
        let program = Program {
            mode,
            endian,
            ram: 0x20_0000,
            longest: 9,
            ..Program::new(HexagonIsa::V68, &code)
        };
        let mut random = Random(case.seed);
        let contents: Vec<u8> = (0..0x3000).map(|_| random.next() as u8).collect();
        let seeds: Vec<_> = (0..SLICES).map(|_| random.next()).collect();
        let mut peers = Vec::new();
        let (interpreter, regions) = compare_with(&program, SLICES, |slice, machine| {
            if slice == 0 {
                for address in [CODE + 0x1000, DATA + CONFLICT] {
                    let address = GuestAddress(address.into());
                    machine.ram.write_slice(&contents, address).unwrap();
                }
                // One page of 4 MiB with all permissions.
                load_as(&machine.ram, TABLE, &[0xfe5], endian);
                if shared {
                    peers.push(cpu(&machine.ram, HexagonIsa::V68, &Default::default()));
                }
            }
            let regs = place(&mut Random(seeds[slice]), spread, case.halves);
            let cpu = &mut machine.cpu;
            (cpu.regs.r, cpu.regs.v, cpu.regs.q) = (regs.r, regs.v, regs.q);
            (cpu.regs.c[6], cpu.regs.c[7]) = (regs.c[6], regs.c[7]);
        });
        let stats = regions.cpu.jit_stats();
        let Case { name, words, .. } = case;
        let label = format!("{name} {words:08x?}, {spread:?} in {mode:?}: {stats:?}");
        assert_eq!(interpreter.events, [""; 0], "{label}");
        assert_eq!(stats.region_callouts, 0, "{label}");
        let expected = match spread {
            // The elements of an addition are aligned.
            Spread::Crossing => !case.adds,
            Spread::Conflicting | Spread::Many => true,
            Spread::BesideCode => name.contains("scatter"),
        };
        assert!(!expected || stats.served_elements > 10, "{label}");
        served += stats.served_elements;
    }
    println!("[elements] {spread:?} in {mode:?}, shared {shared}: {served}");
}

const SPREADS: [Spread; 4] = [
    Spread::Crossing,
    Spread::Conflicting,
    Spread::Many,
    Spread::BesideCode,
];

#[test]
fn elements_without_an_entry_need_no_transaction() {
    for spread in SPREADS {
        compare_elements(spread, Mode::User, Endianness::Little, false);
    }
}

#[test]
fn elements_in_a_virtual_machine_need_no_transaction() {
    let idle = [0x5800_c000; 2];
    let mode = Mode::Virtual(&idle, AddressSpace::Table(TABLE));
    for spread in SPREADS {
        compare_elements(spread, mode, Endianness::Little, false);
    }
}

#[test]
fn elements_in_memory_of_several_processors_need_no_transaction() {
    for spread in [Spread::Crossing, Spread::Conflicting, Spread::BesideCode] {
        compare_elements(spread, Mode::User, Endianness::Little, true);
    }
}

#[test]
fn elements_of_a_big_endian_processor_need_no_transaction() {
    compare_elements(Spread::Crossing, Mode::User, Endianness::Big, false);
}
