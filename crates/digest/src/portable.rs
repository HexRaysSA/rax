//! The compression function for hosts without a version of their own.
//!
//! The rounds of a message are one chain of dependent operations on single
//! words, so they do not vectorize. The schedules of different blocks are
//! independent, and the compiler can expand several at once in vector
//! registers. `compress_groups` does so for the next blocks between the rounds
//! of the current ones, which leave the vector unit idle.

use crate::{BLOCK, K};

/// Blocks whose schedules are expanded together.
///
/// One row after every eight rounds gives the 64 rows of a group during the
/// `64 * LANES` rounds of the group before it.
const LANES: usize = 8;
const _: () = assert!(64 * LANES / 8 == 64);

/// Whether the target guarantees vector registers for which the compiler
/// vectorizes the rows. Without them the rows cost more loads and stores than
/// the 16-word window of `compress_block`.
const HAS_VECTORS: bool = cfg!(any(
    target_feature = "sse2",
    target_feature = "neon",
    target_feature = "simd128",
));

/// One schedule word of each block in a group.
type Row = [u32; LANES];

/// Applies FIPS 180-4 section 6.2.2 to each block.
pub(crate) fn compress(state: &mut [u32; 8], blocks: &[[u8; BLOCK]]) {
    let mut rest = blocks;
    if HAS_VECTORS {
        let (groups, tail) = blocks.as_chunks::<LANES>();
        compress_groups(state, groups);
        rest = tail;
    }
    for block in rest {
        compress_block(state, block);
    }
}

fn compress_groups(state: &mut [u32; 8], groups: &[[[u8; BLOCK]; LANES]]) {
    let [first, others @ ..] = groups else {
        return;
    };
    let mut words = [[0; LANES]; 64];
    let mut current = [[0; LANES]; 64];
    for (t, row) in current.iter_mut().enumerate() {
        *row = expand_row(&mut words, first, t);
    }

    let mut next = current;
    for group in others {
        group_rounds(state, &current, |t| {
            next[t] = expand_row(&mut words, group, t);
        });
        current = next;
    }
    group_rounds(state, &current, |_| {});
}

/// Sets row `t` of `words` from the rows before it, and returns it with the
/// round constant added.
#[inline(always)]
fn expand_row(words: &mut [Row; 64], group: &[[u8; BLOCK]; LANES], t: usize) -> Row {
    let mut row = [0; LANES];
    if t < 16 {
        for (word, block) in row.iter_mut().zip(group) {
            *word = u32::from_be_bytes(block.as_chunks::<4>().0[t]);
        }
    } else {
        let (w16, w15) = (&words[t - 16], &words[t - 15]);
        let (w7, w2) = (&words[t - 7], &words[t - 2]);
        for lane in 0..LANES {
            row[lane] = w16[lane]
                .wrapping_add(sigma0_by_shifts(w15[lane]))
                .wrapping_add(w7[lane])
                .wrapping_add(sigma1_by_shifts(w2[lane]));
        }
    }
    words[t] = row;

    for word in &mut row {
        *word = word.wrapping_add(K[t]);
    }
    row
}

/// Runs the rounds of every block in a group, given its rows with the round
/// constants added. Calls `after_eight` with 0 to 63, once per eight rounds.
#[inline(always)]
fn group_rounds(state: &mut [u32; 8], rows: &[Row; 64], mut after_eight: impl FnMut(usize)) {
    let mut calls = 0;
    for lane in 0..LANES {
        let mut working = *state;
        for rows in rows.as_chunks::<8>().0 {
            eight_rounds(&mut working, |i| rows[i][lane]);
            // The remainder changes no value. It proves to the compiler that
            // the number is in range, which removes the bounds checks.
            after_eight(calls % 64);
            calls += 1;
        }
        add_words(state, working);
    }
}

fn compress_block(state: &mut [u32; 8], block: &[u8; BLOCK]) {
    // The last 16 schedule words. Word `t` replaces word `t - 16`.
    let mut window = [0; 16];
    for (word, bytes) in window.iter_mut().zip(block.as_chunks::<4>().0) {
        *word = u32::from_be_bytes(*bytes);
    }

    let mut working = *state;
    eight_rounds(&mut working, |i| window[i].wrapping_add(K[i]));
    eight_rounds(&mut working, |i| window[i + 8].wrapping_add(K[i + 8]));
    for k in K[16..].as_chunks::<16>().0 {
        for i in 0..8 {
            window[i] = next_word(&window, i);
        }
        eight_rounds(&mut working, |i| window[i].wrapping_add(k[i]));
        for i in 8..16 {
            window[i] = next_word(&window, i);
        }
        eight_rounds(&mut working, |i| window[i + 8].wrapping_add(k[i + 8]));
    }
    add_words(state, working);
}

/// The schedule word that follows the 16 in `window`, of which `window[i]` is
/// the oldest.
#[inline(always)]
fn next_word(window: &[u32; 16], i: usize) -> u32 {
    window[i]
        .wrapping_add(sigma0(window[(i + 1) % 16]))
        .wrapping_add(window[(i + 9) % 16])
        .wrapping_add(sigma1(window[(i + 14) % 16]))
}

#[inline(always)]
fn sigma0(word: u32) -> u32 {
    word.rotate_right(7) ^ word.rotate_right(18) ^ (word >> 3)
}

#[inline(always)]
fn sigma1(word: u32) -> u32 {
    word.rotate_right(17) ^ word.rotate_right(19) ^ (word >> 10)
}

/// `sigma0` with each rotation split into its two shifts.
///
/// SSE2 has no vector rotation, and LLVM estimates the cost of replacing one so
/// high that it computes the lanes of a row one by one. Combining the right
/// shifts before the left shifts keeps it from recognizing the rotations.
#[inline(always)]
fn sigma0_by_shifts(word: u32) -> u32 {
    ((word >> 7) ^ (word >> 18) ^ (word >> 3)) ^ ((word << 25) ^ (word << 14))
}

/// `sigma1` in the form of `sigma0_by_shifts`.
#[inline(always)]
fn sigma1_by_shifts(word: u32) -> u32 {
    ((word >> 17) ^ (word >> 19) ^ (word >> 10)) ^ ((word << 15) ^ (word << 13))
}

/// Runs eight rounds. `wk(i)` returns the schedule word of round `i` of these
/// eight plus its constant.
#[inline(always)]
fn eight_rounds(working: &mut [u32; 8], wk: impl Fn(usize) -> u32) {
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *working;
    let mut bc = b ^ c;
    // Rotating the argument order replaces the eight register moves that end
    // each round. After eight rounds every name is back in place.
    round(a, b, &mut d, e, f, g, &mut h, &mut bc, wk(0));
    round(h, a, &mut c, d, e, f, &mut g, &mut bc, wk(1));
    round(g, h, &mut b, c, d, e, &mut f, &mut bc, wk(2));
    round(f, g, &mut a, b, c, d, &mut e, &mut bc, wk(3));
    round(e, f, &mut h, a, b, c, &mut d, &mut bc, wk(4));
    round(d, e, &mut g, h, a, b, &mut c, &mut bc, wk(5));
    round(c, d, &mut f, g, h, a, &mut b, &mut bc, wk(6));
    round(b, c, &mut e, f, g, h, &mut a, &mut bc, wk(7));
    *working = [a, b, c, d, e, f, g, h];
}

/// One round. `d` becomes the next `e`, and `h` becomes the next `a`.
///
/// `bc` holds `b ^ c` on entry. It leaves as `a ^ b`, which is `b ^ c` of the
/// next round.
#[inline(always)]
fn round(a: u32, b: u32, d: &mut u32, e: u32, f: u32, g: u32, h: &mut u32, bc: &mut u32, wk: u32) {
    let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
    let choose = g ^ (e & (f ^ g));
    let t1 = h.wrapping_add(wk).wrapping_add(choose).wrapping_add(sum1);

    let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
    let ab = a ^ b;
    let majority = (ab & *bc) ^ b;
    *bc = ab;

    *d = d.wrapping_add(t1);
    *h = t1.wrapping_add(sum0.wrapping_add(majority));
}

#[inline(always)]
fn add_words(state: &mut [u32; 8], working: [u32; 8]) {
    for (word, value) in state.iter_mut().zip(working) {
        *word = word.wrapping_add(value);
    }
}
