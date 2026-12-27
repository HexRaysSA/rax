//! Vectors of ordinary numbers in which one element is special. The checks of
//! the native code look at all results of a register or of two registers at
//! once, so every lane needs its own case.

use super::*;

const VD: u32 = 8;
const VS2: u32 = 16;
const VS1: u32 = 24;

/// A number between 1 and 2 whose products and sums are inexact.
pub(super) fn ordinary(random: &mut Random, bits: u32) -> u64 {
    match bits {
        16 => 0x3c00 | random.next() & 0x03ff,
        32 => 0x3f80_0000 | random.next() & 0x007f_ffff,
        _ => 0x3ff0_0000_0000_0000 | random.next() >> 12,
    }
}

/// A zero, an infinity, a NaN or a number at a limit of its format.
pub(super) fn special(random: &mut Random, bits: u32) -> u64 {
    match bits {
        16 => u64::from(random.pick(&HALVES)),
        32 => u64::from(random.pick(&SINGLES)),
        _ => random.pick(&DOUBLES),
    }
}

/// NaN-box a number for a scalar register.
pub(super) fn boxed(bits: u32, value: u64) -> u64 {
    match bits {
        64 => value,
        _ => value | u64::MAX << bits,
    }
}

pub(super) fn set_element(state: &mut State, first: u32, bits: u32, element: usize, value: u64) {
    let bytes = bits as usize / 8;
    let at = element * bytes;
    let register = &mut state.v[first as usize + at / VLENB];
    register[at % VLENB..][..bytes].copy_from_slice(&value.to_le_bytes()[..bytes]);
}

#[test]
fn one_special_element_is_found_in_every_lane() {
    let mut random = Random::seeded(0x1a4e_0001);
    let mut harts = Harts::new(Xlen::Rv64);
    let words = vector_words();
    let float = |word: &&u32| matches!(**word >> 12 & 7, 1 | 5);
    for word in words.iter().filter(float) {
        let mut instruction = word | VD << 7;
        if !has_no_second_source(*word) {
            instruction |= VS2 << 20;
        }
        if !has_selector(*word) {
            instruction |= if word >> 12 & 7 == 5 { 9 } else { VS1 } << 15;
        }
        for (vtype, most) in vector_types() {
            let bits = 8 << (vtype >> 3);
            if bits < 16 {
                continue;
            }
            for masked in [false, true] {
                let mut code = [vsetvli(10, vtype), instruction];
                if masked {
                    code[1] &= !(1 << 25);
                }
                harts.set_code(&code);
                for element in 0..most as usize {
                    let mut state = State::new();
                    state.x[10] = u64::from(most);
                    // The flag that ordinary results raise is already set.
                    state.fcsr = 1;
                    for first in [VD, VS2, VS1] {
                        for other in 0..(8 * VLENB) / (bits as usize / 8) {
                            let value = ordinary(&mut random, bits);
                            set_element(&mut state, first, bits, other, value);
                        }
                    }
                    state.f[9] = boxed(bits, ordinary(&mut random, bits));
                    // With a mask the special element is active or not.
                    state.v[0] = random.next().to_le_bytes().repeat(2).try_into().unwrap();
                    let special = special(&mut random, bits);
                    let operand = random.pick(&[VD, VS2, VS2, VS1]);
                    set_element(&mut state, operand, bits, element, special);
                    let what = || {
                        format!(
                            "{code:#010x?} vtype {vtype:#x} element {element} of v{operand} \
                             {special:#x}"
                        )
                    };
                    harts.compare(&state, 2, &what);
                }
            }
        }
    }
}
