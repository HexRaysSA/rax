//! Loads and stores of every encoding around the end of a page whose neighbour
//! has other permissions, compared with the interpreter. A part of the access
//! may then have an effect before the rest faults.

use std::collections::{BTreeMap, BTreeSet};

use super::alignment::TIERS;
use super::encodings::{Side, difference};
use super::programs::is_access;
use super::tags::add_tags;
use super::*;
use crate::aarch64::jit::tests::walker::{Encoding, Random, a64_encodings};

/// Words per encoding, unless `RAX_A64_JIT_SWEEP_WORDS` is set.
const WORDS_PER_ENCODING: u64 = 24;
/// Each page starts where the one before ends. The pages after the last two are
/// read-only and unmapped.
const PAGES: [u64; 5] = [
    KERNEL_DATA,
    USER_READ_ONLY,
    STACK,
    OTHER_DATA,
    // Not in the pages that `difference` compares, because nothing can write it.
    VECTORS,
];

fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |value| value.parse().unwrap())
}

/// A word of `encoding`, mostly without an immediate offset, so that the base
/// register holds the address.
fn access_word(encoding: &Encoding, random: &mut Random) -> u32 {
    let word = if random.below(4) == 0 {
        let words = encoding.special_words(random);
        random.pick(&words)
    } else {
        encoding.word(random)
    };
    // The offsets of LDR (unsigned), LDP, LDUR, and SVE with a multiple of VL.
    let offsets = [0xfff << 10, 0x7f << 15, 0x1ff << 12, 0xf << 16];
    let without_offset = offsets.map(|offset: u32| word & !offset);
    match random.below(5) as usize {
        4 => word,
        first => (first..4)
            .chain(0..first)
            .map(|index| without_offset[index])
            .find(|&word| encoding.matches(word))
            .unwrap_or(word),
    }
}

/// What a comparison has in common for both CPUs.
#[derive(Clone, Copy, Debug)]
struct Case {
    word: u32,
    el: u8,
    seed: u64,
    address: u64,
    has_wide_vectors: bool,
    /// Whether native code finds the pages in its TLBs.
    has_translations: bool,
    /// Whether native code compares no page with the recent one of the register.
    is_scattered: bool,
}

fn prepare(side: &mut Side, case: Case) {
    side.prepare(case.word, case.el, case.seed);
    let random = &mut Random(!case.seed);
    let cpu = &mut side.cpu;
    if case.has_wide_vectors {
        cpu.set_wide_vectors(true);
        cpu.restore_streaming_state(0, [0; 16]);
        for index in 0..32 {
            cpu.set_z_upper(index, u128::from(random.next()) << 64 | 5);
        }
    } else {
        cpu.set_wide_vectors(false);
    }
    // An access with few active elements can end before the page does.
    for predicate in cpu.sve_p.iter_mut().chain([&mut cpu.sve_ffr]) {
        let bits = random.next() as u32;
        let bits = random.pick(&[u32::MAX, u32::MAX, 0x1111_1111, 0xff, bits]);
        *predicate = if case.has_wide_vectors {
            bits
        } else {
            bits & 0xffff
        };
    }
    let base = (case.word >> 5 & 31) as u8;
    let index = (case.word >> 16 & 31) as u8;
    if index != 31 {
        cpu.set_x(index, random.pick(&[0, 0, 0, 1, 16]));
    }
    if base == 31 {
        cpu.set_current_sp(case.address);
    } else {
        cpu.set_x(base, case.address);
    }
    if case.is_scattered {
        let accesses = [CODE].into_iter().collect();
        cpu.jit.translations.add_scattered(&accesses);
    }
    if case.has_translations {
        for page in [USER_DATA].into_iter().chain(PAGES) {
            for write in [false, true] {
                cpu.jit_cache_page(page, write, false);
                cpu.jit_cache_page(page, write, true);
            }
        }
    }
}

/// A CPU with native code and one without. Their memory permits native code to
/// access it, but it may have no host pointers.
fn new_sides(has_host_pages: bool) -> [Side; 2] {
    [true, false].map(|jit| {
        let mut side = Side::with_every_extension(SCTLR_M, jit);
        if !has_host_pages {
            add_tags(&mut side.cpu, BTreeMap::new(), false, true);
        }
        side
    })
}

#[test]
fn every_access_around_the_end_of_a_page_matches_the_interpreter() {
    let words = setting("RAX_A64_JIT_SWEEP_WORDS", WORDS_PER_ENCODING);
    let seed = setting("RAX_A64_JIT_SWEEP_SEED", 0);
    let mut both_memories = [false, true].map(new_sides);
    let registers = both_memories[0][0].cpu.sysregs.clone();
    let mut random = Random(seed ^ 0xe4d);
    let mut failures = Vec::new();
    let mut faulting = BTreeSet::new();
    let mut ran = 0;
    for encoding in a64_encodings() {
        for index in 0..words {
            let word = access_word(&encoding, &mut random);
            if !is_access(word) {
                continue;
            }
            let end = random.pick(&PAGES);
            let distance = match random.below(4) {
                0 => random.below(8),
                1 => 8 * random.below(9),
                2 => 16 * random.below(5),
                _ => random.below(80),
            };
            let case = Case {
                word,
                el: random.below(2) as u8,
                seed: random.next(),
                address: end - distance,
                has_wide_vectors: random.below(3) == 0,
                has_translations: random.below(4) != 0,
                is_scattered: random.below(2) == 0,
            };
            let (tier, run_native) = TIERS[index as usize % TIERS.len()];
            let has_host_pages = random.below(4) != 0;
            let sides = &mut both_memories[usize::from(has_host_pages)];
            for side in &mut *sides {
                side.cpu.sysregs = registers.clone();
                prepare(side, case);
            }
            let [native, direct] = sides;
            let attempts = run_native(&mut native.cpu);
            for _ in 0..attempts {
                direct.cpu.step_system().unwrap();
            }
            ran += attempts.min(1);
            if attempts != 0 && took_exception(&direct.cpu) {
                faulting.insert(encoding.name.clone());
            }
            if let Some(difference) = difference(native, direct) {
                let name = &encoding.name;
                failures.push(format!(
                    "{tier}, {name}, {case:x?}, host pages {has_host_pages}: {difference}"
                ));
                *sides = new_sides(has_host_pages);
            }
        }
    }
    println!(
        "{ran} words ran in native code, {} encodings faulted there",
        faulting.len()
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(ran > 100 * words, "only {ran} words");
}
