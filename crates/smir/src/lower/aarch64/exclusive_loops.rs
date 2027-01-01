//! The atomic instructions of `FEAT_LSE` on hosts without that extension.
//!
//! Every host has exclusive accesses. A loop loads the memory with one, computes the
//! new value, and stores it with another one, which fails if the memory has changed in
//! between. No other access is in the loop, because that could make every store fail.
//!
//! The host has one exclusive monitor. A load-exclusive of the guest that it holds for
//! native code is lost here, and the store-exclusive of the guest then fails, as after
//! a callback to the runtime. No loop leaves the monitor armed for its own address.
//!
//! An atomic instruction that acquires and releases is a full barrier: no access after it
//! can take effect before one that precedes it. A pair of exclusive accesses is none, since
//! a later load can take effect before the store. A `DMB` follows such a loop.

#[cfg(any(test, feature = "test-instrumentation"))]
use rax_core::extensions::aarch64::{self as extensions, Extensions};

use crate::ir::types::{ArmReg, OpWidth};
use crate::lower::LowerError;

use super::Aarch64Lowerer;

/// `XZR`.
const ZERO: u8 = 31;
const CLREX: u32 = 0xd503_3f5f;
const DMB_ISH: u32 = 0xd503_3bbf;

/// Whether [`without_lse_for_test`] calls the code.
#[cfg(any(test, feature = "test-instrumentation"))]
pub fn hides_lse() -> bool {
    extensions::hidden().contains(Extensions::LSE)
}

/// Call `run` on this thread, whose lowerers then have a host without `FEAT_LSE`.
#[cfg(any(test, feature = "test-instrumentation"))]
pub fn without_lse_for_test<T>(run: impl FnOnce() -> T) -> T {
    extensions::without(Extensions::LSE, run)
}

/// What an atomic instruction does. The numbers of a [`Self::Modify`] are those of its
/// field `o3:opc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Operation {
    /// `LDADD`, `LDCLR`, `LDEOR`, `LDSET`, `LDSMAX`, `LDSMIN`, `LDUMAX`, `LDUMIN` and
    /// `SWP`.
    Modify(u32),
    /// `CAS`.
    CompareAndSwap,
    /// `CASP`.
    CompareAndSwapPair,
}

/// An atomic instruction whose fields name host registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Atomic {
    operation: Operation,
    /// The operand of a [`Operation::Modify`]. The others compare the memory with it, and
    /// it receives the old value.
    rs: u8,
    rn: u8,
    /// Receives the old value of a [`Operation::Modify`]. The others store it.
    rt: u8,
    /// The binary logarithm of the number of bytes in one register.
    size: u32,
    acquire: u32,
    release: u32,
}

impl Atomic {
    /// `None` if `word` is another instruction.
    fn decode(word: u32) -> Option<Self> {
        const SWP: u32 = 8;
        let bit = |position: u32| word >> position & 1;
        let field = |low: u32| (word >> low & 31) as u8;
        let selected = word >> 12 & 15;
        let size = word >> 30;
        let (operation, size, acquire, release) =
            if word & 0x3f20_0c00 == 0x3820_0000 && selected <= SWP {
                (Operation::Modify(selected), size, bit(23), bit(22))
            } else if word & 0x3fa0_7c00 == 0x08a0_7c00 {
                (Operation::CompareAndSwap, size, bit(22), bit(15))
            } else if word & 0xbfa0_7c00 == 0x0820_7c00 {
                (Operation::CompareAndSwapPair, 2 + size, bit(22), bit(15))
            } else {
                return None;
            };
        Some(Self {
            operation,
            rs: field(16),
            rn: field(5),
            rt: field(0),
            size,
            acquire,
            release,
        })
    }

    fn width(self) -> OpWidth {
        if self.size == 3 {
            OpWidth::W64
        } else {
            OpWidth::W32
        }
    }
}

/// The register after `register`, which is even, in a pair.
fn next(register: u8) -> u8 {
    register | 1
}

impl Aarch64Lowerer {
    /// Emit `word`, whose fields name host registers. If it is an atomic instruction that
    /// the host does not have, emit a loop with the same results. Keeps NZCV and the
    /// other registers.
    pub(super) fn emit_atomic_word(&mut self, word: u32) -> Result<(), LowerError> {
        let decoded = Atomic::decode(word).filter(|_| !self.lse_available);
        let Some(atomic) = decoded else {
            self.emit(word);
            return Ok(());
        };
        let Atomic { rs, rn, rt, .. } = atomic;
        let used = [rs, next(rs), rn, rt, next(rt)];
        let temporaries = Self::scratch_regs(&used, 4)?;
        let [first, second, third, fourth] = [0, 1, 2, 3].map(|index| temporaries[index]);
        let temporaries = [first, second, third, fourth];
        self.emit_push_pair(first, second);
        self.emit_push_pair(third, fourth);
        match atomic.operation {
            Operation::Modify(selected) => self.emit_modification(atomic, selected, temporaries)?,
            Operation::CompareAndSwap => self.emit_exchange(atomic, temporaries)?,
            Operation::CompareAndSwapPair => self.emit_pair_exchange(atomic, temporaries)?,
        }
        if atomic.acquire & atomic.release != 0 {
            self.emit(DMB_ISH);
        }
        self.emit_pop_pair(third, fourth);
        self.emit_pop_pair(first, second);
        Ok(())
    }

    fn emit_modification(
        &mut self,
        atomic: Atomic,
        selected: u32,
        [loaded, new, status, flags]: [u8; 4],
    ) -> Result<(), LowerError> {
        let Atomic { rs, rn, size, .. } = atomic;
        let width = atomic.width();
        let compares = matches!(selected, 4..=7);
        if compares {
            self.emit_sysreg(flags, ArmReg::Nzcv, true)?;
        }
        let again = self.code.position();
        self.emit_load_exclusive_ordered(loaded, rn, size, atomic.acquire);
        let stored = match selected {
            0 => {
                self.emit_addsub_reg(new, loaded, rs, false, false, width)?;
                new
            }
            1 => {
                self.emit_logic_reg_n(new, loaded, rs, 0b00, true, width)?; // bic
                new
            }
            2 => {
                self.emit_logic_reg_n(new, loaded, rs, 0b10, false, width)?; // eor
                new
            }
            3 => {
                self.emit_logic_reg_n(new, loaded, rs, 0b01, false, width)?; // orr
                new
            }
            4..=7 => {
                self.emit_extremum(atomic, selected, loaded, new)?;
                new
            }
            _ => rs,
        };
        self.emit_store_exclusive_ordered(status, stored, rn, size, atomic.release);
        self.emit_compare_branch_to_offset(status, true, again)?;
        if compares {
            self.emit_sysreg(flags, ArmReg::Nzcv, false)?;
        }
        if atomic.rt != ZERO {
            self.emit_mov_reg(atomic.rt, loaded, width)?;
        }
        Ok(())
    }

    /// Put the larger or the smaller one of `loaded` and the operand in `new`. Changes
    /// NZCV.
    fn emit_extremum(
        &mut self,
        atomic: Atomic,
        selected: u32,
        loaded: u8,
        new: u8,
    ) -> Result<(), LowerError> {
        // Conditions for the loaded value.
        const GT: u32 = 12;
        const LT: u32 = 11;
        const HI: u32 = 8;
        const LO: u32 = 3;
        /// `CMP` with an extended register.
        const CMP: u32 = 0x6b20_001f;
        let Atomic { rs, size, .. } = atomic;
        let width = atomic.width();
        // LDSMAX, LDSMIN, LDUMAX and LDUMIN.
        let (is_signed, condition) = match selected {
            4 => (true, GT),
            5 => (true, LT),
            6 => (false, HI),
            _ => (false, LO),
        };
        let last_bit = (8 << size) - 1;
        let extension = if is_signed { 0b00 } else { 0b10 }; // sbfm or ubfm
        self.emit_bitfield(new, loaded, extension, 0, last_bit, width)?;
        // cmp new, rs, <extension of rs>
        let doublewords = u32::from(size == 3) << 31;
        let option = size | u32::from(is_signed) << 2;
        let registers = u32::from(rs) << 16 | u32::from(new) << 5;
        self.emit(CMP | doublewords | option << 13 | registers);
        self.emit_cond_select(new, new, rs, condition, 0, 0, width)
    }

    fn emit_exchange(
        &mut self,
        atomic: Atomic,
        [loaded, difference, ..]: [u8; 4],
    ) -> Result<(), LowerError> {
        let Atomic {
            rs, rn, rt, size, ..
        } = atomic;
        let width = atomic.width();
        let again = self.code.position();
        self.emit_load_exclusive_ordered(loaded, rn, size, atomic.acquire);
        self.emit_logic_reg_n(difference, loaded, rs, 0b10, false, width)?; // eor
        if size < 2 {
            let last_bit = (8 << size) - 1;
            self.emit_bitfield(difference, difference, 0b10, 0, last_bit, OpWidth::W32)?;
        }
        let differs = self.code.position();
        self.emit(0xb500_0000 | u32::from(difference)); // cbnz difference, <differs>
        let status = difference;
        self.emit_store_exclusive_ordered(status, rt, rn, size, atomic.release);
        self.emit_compare_branch_to_offset(status, true, again)?;
        self.patch_compare_branch_to_current(differs, difference, true)?;
        self.emit(CLREX);
        if rs != ZERO {
            self.emit_mov_reg(rs, loaded, width)?;
        }
        Ok(())
    }

    fn emit_pair_exchange(
        &mut self,
        atomic: Atomic,
        [low, high, work, difference]: [u8; 4],
    ) -> Result<(), LowerError> {
        /// `LDXP` and `STXP` of words.
        const LDXP: u32 = 0x887f_0000;
        const STXP: u32 = 0x8820_0000;
        let Atomic { rs, rn, rt, .. } = atomic;
        let pair = |opcode: u32, ordered: u32, [first, second]: [u8; 2]| {
            let registers = u32::from(second) << 10 | u32::from(rn) << 5 | u32::from(first);
            opcode | u32::from(atomic.size == 3) << 30 | ordered << 15 | registers
        };
        let status = difference;
        let store =
            |registers: [u8; 2]| pair(STXP, atomic.release, registers) | u32::from(status) << 16;
        let width = atomic.width();
        let again = self.code.position();
        self.emit(pair(LDXP, atomic.acquire, [low, high]));
        self.emit_logic_reg_n(difference, low, rs, 0b10, false, width)?; // eor
        self.emit_logic_reg_n(work, high, next(rs), 0b10, false, width)?;
        self.emit_logic_reg_n(difference, difference, work, 0b01, false, width)?; // orr
        let differs = self.code.position();
        self.emit(0xb500_0000 | u32::from(difference)); // cbnz difference, <differs>
        self.emit(store([rt, next(rt)]));
        self.emit_compare_branch_to_offset(status, true, again)?;
        let done = self.code.position();
        self.emit(0x1400_0000); // b <done>

        // The two registers are only one access to memory if a store succeeds.
        self.patch_compare_branch_to_current(differs, difference, true)?;
        self.emit(store([low, high]));
        self.emit_compare_branch_to_offset(status, true, again)?;
        self.patch_branch_to_current(done)?;
        for (register, loaded) in [(rs, low), (next(rs), high)] {
            if register != ZERO {
                self.emit_mov_reg(register, loaded, width)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(word: u32, has_lse: bool) -> Vec<u32> {
        let mut lowerer = extensions::with_all(Aarch64Lowerer::new);
        lowerer.set_lse_available_for_test(has_lse);
        lowerer.emit_atomic_word(word).unwrap();
        let (words, _) = lowerer.code.as_slice().as_chunks();
        words.iter().map(|word| u32::from_le_bytes(*word)).collect()
    }

    #[test]
    fn only_a_host_without_the_instructions_has_loops() {
        for (word, is_atomic, name) in [
            (0xb8e1_0043_u32, true, "ldaddal w1, w3, [x2]"),
            (0x38a1_7043, true, "lduminab w1, w3, [x2]"),
            (0xf821_8043, true, "swp x1, x3, [x2]"),
            (0xf821_005f, true, "ldadd x1, xzr, [x2]"),
            (0xc8a1_7c43, true, "cas x1, x3, [x2]"),
            (0x4822_7cc4, true, "casp x2, x3, x4, x5, [x6]"),
            (0x483e_7cc4, true, "casp x30, xzr, x4, x5, [x6]"),
            (0xf8bf_c041, false, "ldapr x1, [x2]"),
            (0xc8df_fc41, false, "ldar x1, [x2]"),
            (0xc85f_7c41, false, "ldxr x1, [x2]"),
            (0xf940_0041, false, "ldr x1, [x2]"),
        ] {
            assert_eq!(words(word, true), [word], "{name}");
            let loop_words = words(word, false);
            assert_eq!(loop_words != [word], is_atomic, "{name}: {loop_words:x?}");
            assert_eq!(loop_words.contains(&word), !is_atomic, "{name}");
        }
    }

    /// Only an instruction that acquires and releases orders the accesses before it with
    /// those after it.
    #[test]
    fn a_barrier_follows_the_loop_of_a_full_barrier() {
        for (word, is_barrier, name) in [
            (0xb8e1_0043_u32, true, "ldaddal w1, w3, [x2]"),
            (0x78e1_4043, true, "ldsmaxalh w1, w3, [x2]"),
            (0xb8a1_0043, false, "ldadda w1, w3, [x2]"),
            (0xb861_0043, false, "ldaddl w1, w3, [x2]"),
            (0xb821_0043, false, "ldadd w1, w3, [x2]"),
            (0xf8e1_8043, true, "swpal x1, x3, [x2]"),
            (0xc8e1_fc43, true, "casal x1, x3, [x2]"),
            (0xc8e1_7c43, false, "casa x1, x3, [x2]"),
            (0xc8a1_fc43, false, "casl x1, x3, [x2]"),
            (0x4862_fcc4, true, "caspal x2, x3, x4, x5, [x6]"),
            (0x4862_7cc4, false, "caspa x2, x3, x4, x5, [x6]"),
        ] {
            let code = words(word, false);
            let barrier = code.iter().position(|&word| word == DMB_ISH);
            assert_eq!(barrier.is_some(), is_barrier, "{name}");
            let is_exclusive = |word: &u32| word & 0x3f80_0000 == 0x0800_0000;
            let last = code.iter().rposition(is_exclusive);
            assert!(barrier.is_none() || barrier > last, "{name}");
        }
    }

    /// Only the two exclusive accesses are between the target of the last branch back and
    /// that branch.
    #[test]
    fn the_loops_have_no_other_access() {
        // Loads and stores have 1x0 in bits 27 to 25.
        let is_access = |word: u32| word >> 25 & 0b101 == 0b100;
        for (word, name) in [
            (0xb8e1_0043_u32, "ldaddal w1, w3, [x2]"),
            (0x7861_4043, "ldsmaxlh w1, w3, [x2]"),
            (0xc8e1_fc43, "casal x1, x3, [x2]"),
            (0x4862_fcc4, "caspal x2, x3, x4, x5, [x6]"),
        ] {
            let code = words(word, false);
            let is_exclusive = |word: u32| word & 0x3f80_0000 == 0x0800_0000;
            let first = code.iter().position(|&word| is_exclusive(word)).unwrap();
            let last = code.iter().rposition(|&word| is_exclusive(word)).unwrap();
            for &word in &code[first..=last] {
                let is_allowed = !is_access(word) || is_exclusive(word);
                assert!(is_allowed, "{name}: {word:#010x}");
            }
        }
    }
}
