//! Vector accesses that continue in the next page.

use super::*;

/// End of a page inside the data.
const PAGE_END: u64 = DATA + 0x1000;

/// Consecutive accesses of every length and element size that start in one page
/// and end in the next one, with the mapping of either page absent from and
/// present in the fast TLB.
fn check_page_crossings(xlen: Xlen, seed: u64, cases: usize) {
    let mut harts = Harts::new(xlen);
    let mut random = Random::seeded(seed);
    let words = vector_memory_words();
    let words = words.into_iter().filter(|word| word >> 26 & 3 == 0);
    for word in words {
        for (vtype, most) in vector_types() {
            harts.set_data(&mut random);
            for case in 0..scaled(cases) {
                let length = match random.below(3) {
                    0 => u64::from(most),
                    _ => random.below(u64::from(most) + 1),
                };
                let mut instruction = word | 8 << 7 | 12 << 15;
                if random.below(4) == 0 {
                    instruction &= !(1 << 25);
                }
                let mut state = State::new();
                let code = configured(&mut random, &mut state, vtype, length, most, instruction);
                random_vectors(&mut random, &mut state, 64);
                let element = 1 << (word >> 12 & 3);
                let before = random.below(144);
                state.x[12] = if case % 4 == 0 {
                    PAGE_END - before
                } else {
                    // Aligned elements.
                    PAGE_END - (before & !(element - 1))
                };
                harts.set_code(&code);
                let initial = state.clone();
                let what = || {
                    format!(
                        "{code:#010x?} vtype {vtype:#x} length {length} base {:#x}",
                        initial.x[12],
                    )
                };
                // The first access fills the translations the second one uses.
                harts.compare(&state, 2, &what);
                harts.compare(&state, 2, &what);
                harts.compare_data(&what);
            }
        }
    }
}

#[test]
fn vector_accesses_across_pages_match_direct_execution_on_rv64() {
    check_page_crossings(Xlen::Rv64, 0xacc0_0001, 12);
}

#[test]
fn vector_accesses_across_pages_match_direct_execution_on_rv32() {
    check_page_crossings(Xlen::Rv32, 0xacc0_0002, 6);
}
