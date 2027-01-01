//! The pinned translation that X30 still has from an earlier access.
//!
//! An access with a [`Pin`](super::Pin) loads the translation from the state into X30.
//! Accesses to the same object often follow each other, and most code between them does
//! not write X30. The next one then does not load it again.
//!
//! X30 is a scratch register for every emitter, so nothing here depends on what they
//! promise: the words of the code since the last look decide. Anything that could write
//! X30 or the pin counts as a write, and a branch ends the knowledge. Behind one, code
//! elsewhere can return into the middle of an instruction, after a call that has used
//! X30.
//!
//! A loop can also keep pins in [`RESIDENT_REGISTERS`] during all iterations. The guard
//! loads them. Emitters take these registers last for temporary values, and the words of
//! the loop tell whether they have.

use super::super::{A64_STATE_REG, Aarch64Lowerer};
use super::TMP2;
use super::helper::Thunk;

/// Registers for the pins that a loop keeps, in the order in which it uses them.
pub(in super::super) const RESIDENT_REGISTERS: [u8; 2] = [29, 22];

/// A pin that has a register during a loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct ResidentPin {
    pub register: u8,
    /// See [`Pin::slot`](super::Pin::slot).
    pub slot: usize,
}

/// The pins that have a register during an instruction.
pub(in super::super) type ResidentPins = [Option<ResidentPin>; RESIDENT_REGISTERS.len()];

/// The bit of loads and stores of vector registers.
const VECTOR: u32 = 1 << 26;

/// Where pins are at the beginning of an instruction.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct HeldPin {
    /// Offset of the word of the state that X30 has.
    word: Option<usize>,
    /// Position of the instruction in the code buffer.
    position: usize,
    residents: ResidentPins,
}

/// Whether the instruction `word`, no branch, could write the general register
/// `register`.
fn could_write(word: u32, register: u8) -> bool {
    let register = u32::from(register);
    let field = |low: u32| word >> low & 31;
    let (first, base, second, other) = (field(0), field(5), field(10), field(16));
    // The main groups of A64 instructions.
    match word >> 25 & 0xF {
        // Loads and stores.
        0b0100 | 0b0110 | 0b1100 | 0b1110 => {}
        // Floating-point and vector operations. Few have a general register as their
        // result: the conversions with it, UMOV and SMOV.
        0b0111 | 0b1111 => {
            let has_scale = word >> 21 & 1 == 0;
            let converts = word & 0x5F00_0000 == 0x1E00_0000 && (has_scale || second == 0);
            let copies = word & 0x9FE0_8400 == 0x0E00_0400;
            return first == register && (converts || copies);
        }
        // The others write at most the first register. Among them are MRS, MSR, barriers
        // and hints.
        _ => return first == register,
    }

    let is_vector = word & VECTOR != 0;
    let form = word & !VECTOR;
    let has_offset = form >> 24 & 0x3F == 0b11_1001;
    let has_index = form >> 24 & 0x3F == 0b11_1000 && word >> 21 & 1 != 0 && word >> 10 & 3 == 2;
    let is_pair = form >> 23 & 0x7F == 0b101_0010;
    if has_offset || has_index {
        !is_vector && first == register
    } else if is_pair {
        !is_vector && (first == register || second == register)
    } else {
        // Some of these write the base or a third register.
        [first, base, second, other].contains(&register)
    }
}

/// Whether the instruction `word` is a branch or raises an exception.
fn is_branch(word: u32) -> bool {
    let is_system = word >> 22 == 0b11_0101_0100;
    word >> 26 & 0x7 == 0b101 && !is_system
}

/// The word of the state in X30 behind the instruction `word`, if it has `held` in front
/// of it. `None` if control flow is not straight there.
fn held_behind(word: u32, held: Option<usize>) -> Option<Option<usize>> {
    const X28: u32 = A64_STATE_REG as u32;
    /// `LDR X30, [X28, #offset]` with its offset field empty.
    const LOAD: u32 = 0xF940_0000 | X28 << 5 | TMP2 as u32;

    if is_branch(word) {
        return None;
    }
    let offset = (word >> 10 & 0xFFF) as usize * 8;
    if word & !(0xFFF << 10) == LOAD {
        return Some(Some(offset));
    }
    let is_access = word >> 25 & 0b0101 == 0b0100;
    let is_load = word >> 22 & 1 != 0;
    // A store of 8 bytes to another word leaves the pin alone.
    let is_double = word >> 22 == 0b11_1110_0100;
    let writes_pin =
        is_access && !is_load && word >> 5 & 31 == X28 && !(is_double && held != Some(offset));
    Some(held.filter(|_| !could_write(word, TMP2) && !writes_pin))
}

/// The instructions in `code`.
fn words(code: &[u8]) -> impl Iterator<Item = u32> {
    let words = code.chunks_exact(4);
    words.map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
}

impl Aarch64Lowerer {
    /// The word of the state in X30 at the current position.
    fn held_x86_pin(&self) -> Option<usize> {
        let HeldPin { word, position, .. } = self.x86_simd.held_pin;
        let code = self.code.as_slice().get(position..)?;
        let mut held = word;
        for word in words(code) {
            held = held_behind(word, held)?;
        }
        held
    }

    /// Begin the code of a guest instruction. `is_straight` if control reaches it only
    /// from the code in front of it. Its loop keeps the pins `residents`.
    pub(in super::super) fn begin_x86_instruction(
        &mut self,
        is_straight: bool,
        residents: ResidentPins,
    ) {
        self.x86_simd.held_pin = HeldPin {
            word: self.held_x86_pin().filter(|_| is_straight),
            position: self.code.position(),
            residents,
        };
    }

    /// Registers of resident pins that the code of the instruction that began last
    /// could write. Of the code that it calls, only the routines of x87 instructions
    /// write any.
    pub(in super::super) fn overwritten_resident_pins(&self) -> Vec<u8> {
        let HeldPin {
            position,
            residents,
            ..
        } = self.x86_simd.held_pin;
        let calls = self.x86_simd.thunk_calls.iter();
        let mut calls = calls.filter(|(site, _)| *site >= position);
        let calls_x87 = calls.any(|(_, thunk)| matches!(thunk, Thunk::X87(_)));
        let code = self.code.as_slice().get(position..).unwrap_or_default();
        let registers = residents.into_iter().flatten().map(|pin| pin.register);
        registers
            .filter(|&register| {
                let writes = |word| !is_branch(word) && could_write(word, register);
                calls_x87 || words(code).any(writes)
            })
            .collect()
    }

    /// Give a pin its register for a loop.
    pub(in super::super) fn load_resident_pin(&mut self, pin: ResidentPin) {
        self.emit_state_access(pin.register, pin.slot as u32, true);
    }

    /// The register with the pin at the offset `slot` of the state. It is X30, or one
    /// that has to keep its value.
    pub(in super::super) fn load_x86_pin(&mut self, slot: usize) -> u8 {
        let mut residents = self.x86_simd.held_pin.residents.into_iter().flatten();
        if let Some(pin) = residents.find(|pin| pin.slot == slot) {
            return pin.register;
        }
        if self.held_x86_pin() != Some(slot) {
            self.emit_state_access(TMP2, slot as u32, true);
        }
        TMP2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PIN: usize = 0x4D8;

    #[test]
    fn a_write_of_x30_or_of_the_pin_ends_the_knowledge() {
        let keeps = Some(Some(PIN));
        let writes = Some(None);
        let leaves = None;
        for (word, expected, text) in [
            (0xF942_739E, Some(Some(0x4E0)), "ldr x30, [x28, #0x4e0]"),
            (0x3DC0_0BC2, keeps, "ldr q2, [x30, #0x20]"),
            (0x3DC0_03DE, keeps, "ldr q30, [x30]"),
            (0xF940_07DE, writes, "ldr x30, [x30, #8]"),
            (0xF902_6F93, writes, "str x19, [x28, #0x4d8]"),
            (0xF902_7393, keeps, "str x19, [x28, #0x4e0]"),
            (0xB904_E393, writes, "str w19, [x28, #0x4e0]"),
            (0x3D81_3781, writes, "str q1, [x28, #0x4d0]"),
            (0xA940_7B53, writes, "ldp x19, x30, [x26]"),
            (0xAD40_FBC1, keeps, "ldp q1, q30, [x30, #0x10]"),
            (0xA900_0F82, writes, "stp x2, x3, [x28]"),
            (0x8B01_03DE, writes, "add x30, x30, x1"),
            (0x4E21_D442, keeps, "fadd v2.4s, v2.4s, v1.4s"),
            (0xF862_6BC1, keeps, "ldr x1, [x30, x2]"),
            (0xF862_683E, writes, "ldr x30, [x1, x2]"),
            (0xF840_87C1, writes, "ldr x1, [x30], #8"),
            (0xF83E_0022, writes, "ldadd x30, x2, [x1]"),
            (0xC8BE_7C22, writes, "cas x30, x2, [x1]"),
            (0xF800_0381, writes, "stur x1, [x28]"),
            (0xD53B_4201, keeps, "mrs x1, nzcv"),
            (0xD53B_421E, writes, "mrs x30, nzcv"),
            (0xD503_3BBF, keeps, "dmb ish"),
            (0x9400_0010, leaves, "bl"),
            (0x5400_0080, leaves, "b.eq"),
            (0xB400_0083, leaves, "cbz x3"),
            (0xD63F_0220, leaves, "blr x17"),
        ] {
            assert_eq!(held_behind(word, Some(PIN)), expected, "{text}");
        }
    }

    #[test]
    fn vector_registers_are_no_general_registers() {
        for (word, expected, text) in [
            (0x6EBE_1FDD, false, "eor v29.16b, v30.16b, v30.16b"),
            (0x1E61_283D, false, "fadd d29, d1, d1"),
            (0x9E66_003D, true, "fmov x29, d1"),
            (0x1E38_003D, true, "fcvtzs w29, s1"),
            (0x9E18_FC3D, true, "fcvtzs x29, s1, #1"),
            (0x4E08_3C3D, true, "umov x29, v1.d[0]"),
            (0x0E01_2C3D, true, "smov w29, v1.b[0]"),
            (0x3DC0_003D, false, "ldr q29, [x1]"),
            (0xF940_003D, true, "ldr x29, [x1]"),
            (0xA940_7434, true, "ldp x20, x29, [x1]"),
            (0x8B02_003D, true, "add x29, x1, x2"),
            (0x8B1D_0022, false, "add x2, x1, x29"),
            // These only count as writes.
            (0x9E67_003D, true, "fmov d29, x1"),
            (0xF900_003D, true, "str x29, [x1]"),
        ] {
            assert!(!is_branch(word), "{text}");
            assert_eq!(could_write(word, 29), expected, "{text}");
            assert!(!could_write(word, 22), "{text}");
        }
    }

    /// Number of loads of a pin between accesses that load Q0 through it.
    #[test]
    fn straight_code_loads_a_pin_once() {
        const LOAD_Q0: u32 = 0x3DC0_03C0; // ldr q0, [x30]
        let mut lowerer = Aarch64Lowerer::new();
        let access = |lowerer: &mut Aarch64Lowerer, is_straight, slot| {
            let start = lowerer.code.position();
            lowerer.begin_x86_instruction(is_straight, ResidentPins::default());
            lowerer.load_x86_pin(slot);
            lowerer.emit(LOAD_Q0);
            (lowerer.code.position() - start) / 4
        };
        assert_eq!(access(&mut lowerer, false, PIN), 2);
        assert_eq!(access(&mut lowerer, true, PIN), 1);
        assert_eq!(access(&mut lowerer, true, PIN + 8), 2);
        assert_eq!(access(&mut lowerer, true, PIN), 2);
        // Code from elsewhere continues here.
        assert_eq!(access(&mut lowerer, false, PIN), 2);
        lowerer.emit(0x9400_0010); // bl
        assert_eq!(access(&mut lowerer, true, PIN), 2);
    }
}
