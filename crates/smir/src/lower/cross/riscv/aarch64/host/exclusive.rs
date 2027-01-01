//! Atomic operations on a host without FEAT_LSE.
//!
//! A loop loads the memory with an exclusive access and stores the new value with
//! another one, which fails if the memory has changed in between. No other access is in
//! the loop, because that could make every store fail.
//!
//! `LDADDAL`, `CASAL` and `CASPAL` are full barriers. A store-release exclusive is none:
//! a later load can take effect before it. The `DMB` behind each loop orders the later
//! accesses after both exclusive ones, so the load needs no acquire semantics.

use super::*;

/// `LDXR` and `STLXR` without their size.
const LDXR: u32 = 0x085f_7c00;
const STLXR: u32 = 0x0800_fc00;
/// `LDXP` and `STLXP` of 64-bit registers.
const LDXP: u32 = 0xc87f_0000;
const STLXP: u32 = 0xc820_8000;

/// Field `Rt2` of a pair.
fn second(register: Gpr) -> u32 {
    u32::from(register) << 10
}

fn size_field(size: u32) -> u32 {
    size.trailing_zeros() << 30
}

impl Assembler {
    /// Branch to `retry` if the last exclusive store, whose status is in [`LINK`], has
    /// failed.
    fn retry_failed_store(&mut self, retry: Label) {
        self.branch(compare_and_branch(false, LINK), retry, Reach::Near);
    }

    /// [`Masm::amo`] for 4 or 8 bytes.
    pub(super) fn amo_loop(&mut self, op: Amo, size: u32, old: Gpr, address: Gpr, operand: Gpr) {
        let wide = size == 8;
        let (loaded, new) = (A, B);
        let retry = self.new_label();
        self.bind(retry);
        self.emit(LDXR | size_field(size) | registers(loaded, address, 0));
        let opcode = match op {
            Amo::Add => Some(ADD),
            Amo::And => Some(AND),
            Amo::Or => Some(ORR),
            Amo::Xor => Some(EOR),
            Amo::Swap | Amo::Max | Amo::Min | Amo::Umax | Amo::Umin => None,
        };
        // The condition under which the old value stays.
        let keeps = match op {
            Amo::Max => Some(Cc::Sgt),
            Amo::Min => Some(Cc::Slt),
            Amo::Umax => Some(Cc::Ugt),
            Amo::Umin => Some(Cc::Ult),
            _ => None,
        };
        let mut stored = new;
        if let Some(opcode) = opcode {
            self.three(opcode, wide, new, loaded, operand);
        } else if let Some(keeps) = keeps {
            self.cmp(wide, loaded, operand);
            self.select(keeps, new, loaded, operand);
        } else {
            stored = operand;
        }
        self.emit(STLXR | size_field(size) | registers(stored, address, LINK));
        self.retry_failed_store(retry);
        self.fence();
        self.mov(old, loaded);
    }

    /// [`Masm::compare_and_swap`].
    pub(super) fn compare_and_swap_loop(&mut self, size: u32, address: Gpr, new: Gpr) {
        let expected = A;
        let old = Self::T0;
        self.mov(expected, old);
        let retry = self.new_label();
        let done = self.new_label();
        self.bind(retry);
        self.emit(LDXR | size_field(size) | registers(old, address, 0));
        self.cmp(true, old, expected);
        self.branch_if(condition(Cc::Ne), done);
        self.emit(STLXR | size_field(size) | registers(new, address, LINK));
        self.retry_failed_store(retry);
        self.bind(done);
        self.fence();
    }

    /// [`Masm::compare_and_swap_pair`].
    pub(super) fn compare_and_swap_pair_loop(&mut self, low: i32) {
        let address = Self::T2;
        let old = [Self::T0, Self::T1];
        // The upper half of the new value is there already.
        const { assert!(Self::SPARE == B) };
        self.load(A, SP, low, 8, false);
        self.fmov_from_gpr(true, 4, old[0]);
        self.fmov_from_gpr(true, 5, old[1]);
        let retry = self.new_label();
        let differs = self.new_label();
        let done = self.new_label();
        self.bind(retry);
        self.emit(LDXP | second(old[1]) | registers(old[0], address, 0));
        self.fmov_to_gpr(true, LINK, 4);
        self.cmp(true, old[0], LINK);
        self.fmov_to_gpr(true, LINK, 5);
        self.emit(CCMP_EQ | registers(0, old[1], LINK));
        self.branch_if(condition(Cc::Ne), differs);
        self.emit(STLXP | second(B) | registers(A, address, LINK));
        self.retry_failed_store(retry);
        self.jump(done);
        // The two registers are only one access to memory if a store succeeds.
        self.bind(differs);
        self.emit(STLXP | second(old[1]) | registers(old[0], address, LINK));
        self.retry_failed_store(retry);
        self.bind(done);
        self.fence();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(emit: impl FnOnce(&mut Assembler)) -> Vec<u32> {
        let mut assembler = Assembler::new(Features::default());
        emit(&mut assembler);
        let code = assembler.finish().unwrap();
        let (words, _) = code.as_chunks();
        words.iter().map(|word| u32::from_le_bytes(*word)).collect()
    }

    /// llvm-mc -triple=aarch64 -show-encoding
    #[test]
    fn loops_have_the_words_of_the_llvm_assembler() {
        let add = words(|code| code.amo(Amo::Add, 4, 3, 1, 2));
        let expected_add = [
            0x885f_7c30, // ldxr w16, [x1]
            0x0b02_0211, // add w17, w16, w2
            0x881e_fc31, // stlxr w30, w17, [x1]
            0x35ff_ffbe, // cbnz w30, #-12
            0xd503_3bbf, // dmb ish
            0xaa10_03e3, // mov x3, x16
        ];
        assert_eq!(add, expected_add);
        let swap = words(|code| code.compare_and_swap(8, 1, 2));
        let expected_swap = [
            0xaa00_03f0, // mov x16, x0
            0xc85f_7c20, // ldxr x0, [x1]
            0xeb10_001f, // cmp x0, x16
            0x5400_0061, // b.ne #12
            0xc81e_fc22, // stlxr w30, x2, [x1]
            0x35ff_ff9e, // cbnz w30, #-16
            0xd503_3bbf, // dmb ish
        ];
        assert_eq!(swap, expected_swap);
        let pair = words(|code| code.compare_and_swap_pair(32));
        let expected_pair = [
            0xf940_13f0, // ldr x16, [sp, #32]
            0x9e67_0004, // fmov d4, x0
            0x9e67_0025, // fmov d5, x1
            0xc87f_0440, // ldxp x0, x1, [x2]
            0x9e66_009e, // fmov x30, d4
            0xeb1e_001f, // cmp x0, x30
            0x9e66_00be, // fmov x30, d5
            0xfa5e_0020, // ccmp x1, x30, #0, eq
            0x5400_0081, // b.ne #16
            0xc83e_c450, // stlxp w30, x16, x17, [x2]
            0x35ff_ff3e, // cbnz w30, #-28
            0x1400_0003, // b #12
            0xc83e_8440, // stlxp w30, x0, x1, [x2]
            0x35ff_fede, // cbnz w30, #-40
            0xd503_3bbf, // dmb ish
        ];
        assert_eq!(pair, expected_pair);
    }

    /// The exclusive store follows its load without another access in between.
    #[test]
    fn loops_have_no_other_access() {
        const OPERATIONS: [Amo; 9] = [
            Amo::Add,
            Amo::And,
            Amo::Or,
            Amo::Xor,
            Amo::Swap,
            Amo::Max,
            Amo::Min,
            Amo::Umax,
            Amo::Umin,
        ];
        // Loads and stores have 1x0 in bits 27 to 25.
        let is_access = |word: &&u32| **word >> 25 & 0b101 == 0b100;
        for op in OPERATIONS {
            for size in [4, 8] {
                // The old value replaces the operand or the address.
                for old in [0, 1, 2] {
                    let code = words(|code| code.amo(op, size, old, 1, 2));
                    let accesses = code.iter().filter(is_access).count();
                    assert_eq!(accesses, 2, "{op:?} {size}: {code:x?}");
                    assert_eq!(code[code.len() - 2], BARRIER, "{op:?} {size}");
                }
            }
        }
    }
}
