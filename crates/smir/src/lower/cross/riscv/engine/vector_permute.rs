//! Gathers, slides by a register and instructions on the set bits of a mask.
//!
//! Gathers and short slides look up bytes in the source registers. A byte number
//! outside the group selects no byte, which yields 0. Longer slides load their
//! source from the guest state at an address that contains the slide amount.

use super::masm::{Alu, Cc, Gpr, Lane, Masm, Shift, Simd, Unary};
use super::values::{csr, vector_offset};
use super::vector::group_registers;
use super::vector_ops::ELEMENT_NUMBERS;
use super::vector_plan::{FirstBit, Kind, Work};
use super::{Engine, frame};
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::lower::LowerError;

/// Longest group in which a slide looks up bytes.
const TABLE_REGISTERS: u32 = 2;

/// Bytes of the longest group.
const LONGEST_GROUP: usize = 128;

/// Frame slots for a prefix count of more than 64 bits, and for the number of
/// bits below the current register in every lane.
const COUNTED_BITS: i32 = frame::OUTGOING;
const COUNT: i32 = frame::OUTGOING + 16;

// A slide in the guest state moves its loads by at most one group, which stays
// inside the state.
const _: () = assert!(
    Regs::V_OFFSET as usize >= LONGEST_GROUP
        && Regs::V_OFFSET as usize + 32 * 16 + LONGEST_GROUP <= size_of::<Regs>()
);

/// Numbers of the bytes of a group.
#[repr(C, align(16))]
struct ByteNumbers([u8; LONGEST_GROUP]);

static BYTE_NUMBERS: ByteNumbers = {
    let mut numbers = [0; LONGEST_GROUP];
    let mut n = 0;
    while n < numbers.len() {
        numbers[n] = n as u8;
        n += 1;
    }
    ByteNumbers(numbers)
};

/// Factor and offset that turn an element number into the numbers of the bytes
/// of the element.
fn byte_numbers(bits: u32) -> (u64, u64) {
    match bits {
        8 => (1, 0),
        16 => (0x0202, 0x0100),
        32 => (0x0404_0404, 0x0302_0100),
        _ => (0x0808_0808_0808_0808, 0x0706_0504_0302_0100),
    }
}

impl<'a, M: Masm> Engine<'a, M> {
    /// `V3` = the bytes of `count` registers starting at `first` whose numbers
    /// are in `V0`. Changes `V0` and `V2`.
    fn look_up(&mut self, first: u8, count: u32) {
        for n in 0..count {
            let table = self.vector_operand(first + n as u8, M::V2);
            if n == 0 {
                self.m.table_bytes(M::V3, table, M::V0);
            } else {
                self.m.table_bytes(M::V2, table, M::V0);
                self.m.lanes(Lane::Or, 64, M::V3, M::V3, M::V2);
            }
            if n + 1 != count {
                self.m.imm(M::T1, 16);
                self.m.splat_gpr(8, M::V2, M::T1);
                self.m.lanes(Lane::Sub, 8, M::V0, M::V0, M::V2);
            }
        }
    }

    /// `V0` = byte numbers for the element numbers in `source`. Changes `V1` and
    /// `V2`.
    fn number_bytes(&mut self, work: &Work<'a>, source: Simd) {
        let bits = work.bits();
        // Numbers beyond the group become all ones, which select nothing.
        self.m.imm(M::T1, u64::from(work.most() - 1));
        self.m.splat_gpr(bits, M::V2, M::T1);
        self.m.lanes(Lane::CmpGtU, bits, M::V2, source, M::V2);
        if bits == 8 {
            self.m.lanes(Lane::Or, 64, M::V0, source, M::V2);
            return;
        }
        let (factor, offset) = byte_numbers(bits);
        self.m.imm(M::T1, factor);
        self.m.splat_gpr(bits, M::V1, M::T1);
        self.m.lanes(Lane::Mul, bits, M::V0, source, M::V1);
        self.m.imm(M::T1, offset);
        self.m.splat_gpr(bits, M::V1, M::T1);
        self.m.lanes(Lane::Add, bits, M::V0, M::V0, M::V1);
        self.m.lanes(Lane::Or, 64, M::V0, M::V0, M::V2);
    }

    /// Repeat the element that `rs1` selects in `V1`.
    pub(super) fn prepare_gathered(&mut self, work: &Work<'a>) -> Result<(), LowerError> {
        let bits = work.bits();
        let most = work.most();
        let (factor, offset) = byte_numbers(bits);
        if work.has_immediate() {
            let element = u64::from(work.insn.rs1);
            let bytes = if element < u64::from(most) {
                element.wrapping_mul(factor).wrapping_add(offset)
            } else {
                u64::MAX
            };
            self.m.imm(M::T0, bytes);
        } else {
            self.unsigned_scalar(work, M::T0)?;
            self.m.imm(M::T1, factor);
            self.m.mul(true, M::T2, M::T0, M::T1);
            self.m.imm(M::T1, offset);
            self.m.alu(Alu::Add, true, M::T2, M::T2, M::T1);
            self.m.cmp_imm(true, M::T0, i64::from(most));
            self.m.imm(M::T1, u64::MAX);
            self.m.select(Cc::Ult, M::T0, M::T2, M::T1);
        }
        self.m.splat_gpr(bits, M::V0, M::T0);
        self.look_up(work.insn.rs2, group_registers(work.plan.vtype));
        self.m.vmov(M::V1, M::V3);
        Ok(())
    }

    /// The register `rs1` zero-extended from XLEN bits in `out`.
    fn unsigned_scalar(&mut self, work: &Work<'a>, out: Gpr) -> Result<(), LowerError> {
        let rs1 = work.insn.rs1;
        let source = work.state.x_srcs[usize::from(rs1)];
        let value = self.vector_source_in(source, rs1, out)?;
        self.m.mov_w(work.xlen == 64, out, value);
        Ok(())
    }

    /// Compute destination register `i` of a gather in `out`.
    pub(super) fn compute_gathered(&mut self, work: &Work<'a>, i: u32, out: Simd) {
        if work.has_scalar() {
            self.m.vmov(out, M::V1);
            return;
        }
        let vs1 = work.insn.rs1;
        let source = if work.plan.kind == Kind::GatherHalf {
            self.halfword_numbers(work, i)
        } else {
            self.vector_operand(vs1 + i as u8, M::V0)
        };
        self.number_bytes(work, source);
        self.look_up(work.insn.rs2, group_registers(work.plan.vtype));
        self.m.vmov(out, M::V3);
    }

    /// Element numbers of register `i` from the 16-bit elements of `vs1`, in
    /// lanes of the element size. Changes `V0`, `V1` and `V2`.
    fn halfword_numbers(&mut self, work: &Work<'a>, i: u32) -> Simd {
        let vs1 = work.insn.rs1;
        match work.bits() {
            8 => {
                // Larger numbers than 255 stay outside every group.
                self.m.imm(M::T1, 0xff);
                self.m.splat_gpr(16, M::V1, M::T1);
                let low = self.vector_operand(vs1 + 2 * i as u8, M::V0);
                self.m.lanes(Lane::MinU, 16, M::V0, low, M::V1);
                if work.most() > 8 {
                    let high = self.vector_operand(vs1 + 2 * i as u8 + 1, M::V2);
                    self.m.lanes(Lane::MinU, 16, M::V2, high, M::V1);
                } else {
                    self.m.vmov(M::V2, M::V0);
                }
                self.m.narrow(8, M::V0, M::V0, M::V2);
            }
            16 => return self.vector_operand(vs1 + i as u8, M::V0),
            32 => {
                let source = self.vector_operand(vs1 + (i / 2) as u8, M::V0);
                self.m.widen(16, false, i % 2 == 1, M::V0, source);
            }
            _ => {
                let source = self.vector_operand(vs1 + (i / 4) as u8, M::V0);
                self.m.widen(16, false, i % 4 >= 2, M::V0, source);
                self.m.widen(32, false, i % 2 == 1, M::V0, M::V0);
            }
        }
        M::V0
    }

    /// The number of elements to slide by, at most the length of the group.
    fn slide_amount(&mut self, work: &Work<'a>, out: Gpr, scratch: Gpr) -> Result<(), LowerError> {
        self.unsigned_scalar(work, out)?;
        self.m.imm(scratch, u64::from(work.most()));
        self.m.cmp(true, out, scratch);
        self.m.select(Cc::Ult, out, out, scratch);
        Ok(())
    }

    /// Repeat the number of bytes to slide by in every byte of `V1`. A slide of
    /// more than [`TABLE_REGISTERS`] reads the group in the guest state instead:
    /// the lower half of `V1` becomes the address of the state moved by the
    /// slide, and every byte of the upper half the number of bytes that remain
    /// in the group after a slide down.
    pub(super) fn prepare_slide(&mut self, work: &Work<'a>, up: bool) -> Result<(), LowerError> {
        self.slide_amount(work, M::T0, M::T1)?;
        let size = work.bits() / 8;
        self.m
            .shift_imm(Shift::Shl, true, M::T0, M::T0, size.trailing_zeros());
        let registers = group_registers(work.plan.vtype);
        if registers <= TABLE_REGISTERS {
            self.m.splat_gpr(8, M::V1, M::T0);
            return Ok(());
        }
        for n in 0..registers {
            let index = usize::from(work.insn.rs2) + n as usize;
            if let Some(host) = self.regions.vector_pins[index] {
                self.m.fstore(host, M::STATE, vector_offset(index), 16);
            }
        }
        if up {
            self.m.alu(Alu::Sub, true, M::T1, M::STATE, M::T0);
            self.m.fmov_from_gpr(true, M::V1, M::T1);
        } else {
            self.m.alu(Alu::Add, true, M::T1, M::STATE, M::T0);
            self.m.imm(M::T2, u64::from(16 * registers));
            self.m.alu(Alu::Sub, true, M::T2, M::T2, M::T0);
            self.m.splat_gpr(8, M::V1, M::T2);
            self.m.insert_lane(64, M::V1, 0, M::T1);
        }
        Ok(())
    }

    /// Remove the elements below the slide amount from the active elements.
    /// They keep their values.
    pub(super) fn exclude_elements_below_slide(
        &mut self,
        work: &Work<'a>,
    ) -> Result<(), LowerError> {
        if work.most() < 64 {
            self.slide_amount(work, M::T2, M::T1)?;
            self.m.imm(M::T1, u64::MAX);
            self.m.shift(Shift::Shl, true, M::T1, M::T1, M::T2);
            self.m.alu(Alu::And, true, M::T0, M::T0, M::T1);
            return Ok(());
        }
        let words = [(M::T0, frame::OUTGOING), (M::T2, frame::OUTGOING + 8)];
        for (word, slot) in words {
            self.m.store(word, M::FRAME, slot, 8);
        }
        self.slide_amount(work, M::T1, M::T0)?;
        self.first_elements(M::T1, work.most());
        for (word, slot) in words {
            self.m.load(M::T1, M::FRAME, slot, 8, false);
            self.m.alu(Alu::AndNot, true, word, M::T1, word);
        }
        Ok(())
    }

    /// `V3` = register `i` of a slide that reads the guest state.
    fn load_slid_register(&mut self, work: &Work<'a>, up: bool, i: u32) {
        let index = usize::from(work.insn.rs2) + i as usize;
        self.m.fmov_to_gpr(true, M::T1, M::V1);
        self.m.fload(M::V3, M::T1, vector_offset(index), 16);
        if up {
            // Elements below the slide amount come from other state and are not
            // active.
            return;
        }
        // Bytes beyond the group come from other state and become 0.
        self.m.extract_lane(64, M::T1, M::V1, 1);
        self.m.splat_gpr(64, M::V0, M::T1);
        self.load_byte_numbers(M::V2, i);
        self.m.lanes(Lane::CmpGtU, 8, M::V0, M::V0, M::V2);
        self.m.lanes(Lane::And, 64, M::V3, M::V3, M::V0);
    }

    /// Compute destination register `i` of a slide by a register in `out`.
    pub(super) fn compute_slide(&mut self, work: &Work<'a>, up: bool, i: u32, out: Simd) {
        let registers = group_registers(work.plan.vtype);
        if registers > TABLE_REGISTERS {
            self.load_slid_register(work, up, i);
            self.m.vmov(out, M::V3);
            return;
        }
        self.m.imm(M::T1, ELEMENT_NUMBERS.0[0].as_ptr() as u64);
        self.m.fload(M::V0, M::T1, 0, 16);
        if up {
            // Numbers below 0 wrap and select nothing.
            if i != 0 {
                self.m.imm(M::T1, u64::from(16 * i));
                self.m.splat_gpr(8, M::V2, M::T1);
                self.m.lanes(Lane::Add, 8, M::V0, M::V0, M::V2);
            }
            self.m.lanes(Lane::Sub, 8, M::V0, M::V0, M::V1);
            self.look_up(work.insn.rs2, i + 1);
        } else {
            self.m.lanes(Lane::Add, 8, M::V0, M::V0, M::V1);
            let group = work.most() * work.bits() / 8;
            if group < 16 {
                self.m.imm(M::T1, u64::from(group - 1));
                self.m.splat_gpr(8, M::V2, M::T1);
                self.m.lanes(Lane::CmpGtU, 8, M::V2, M::V0, M::V2);
                self.m.lanes(Lane::Or, 64, M::V0, M::V0, M::V2);
            }
            // The registers before this one may already hold results.
            self.look_up(work.insn.rs2 + i as u8, registers - i);
        }
        self.m.vmov(out, M::V3);
    }

    /// `V2` = lanes of register `i` of 8-bit elements that hold the last element
    /// below `vl`. Changes `V0` and `T1`.
    pub(super) fn last_element_lanes(&mut self, i: u32) -> Result<(), LowerError> {
        let vl = self.value(csr(0xc20), M::T1)?;
        self.m.alu_imm(Alu::Sub, true, M::T1, vl, 1);
        self.m.splat_gpr(8, M::V0, M::T1);
        self.load_byte_numbers(M::V2, i);
        self.m.lanes(Lane::CmpEq, 8, M::V2, M::V2, M::V0);
        Ok(())
    }

    /// `dst` = numbers of the bytes in register `i` of a group. Changes `T1`.
    fn load_byte_numbers(&mut self, dst: Simd, i: u32) {
        let numbers = &BYTE_NUMBERS.0[16 * i as usize..];
        self.m.imm(M::T1, numbers.as_ptr() as u64);
        self.m.fload(dst, M::T1, 0, 16);
    }

    /// Keep the bits of `vs2` for the active elements in `T0` and `T2`: up to 64
    /// in `T2`, otherwise in the frame next to a count of 0.
    pub(super) fn start_prefix_count(&mut self, work: &Work<'a>) {
        let source = self.vector_operand(work.insn.rs2, M::V0);
        if work.most() <= 64 {
            self.m.fmov_to_gpr(true, M::T2, source);
            self.m.alu(Alu::And, true, M::T2, M::T2, M::T0);
            return;
        }
        self.m.fmov_from_gpr(true, M::V2, M::T0);
        self.m.insert_lane(64, M::V2, 1, M::T2);
        self.m.lanes(Lane::And, 64, M::V2, M::V2, source);
        self.m.fstore(M::V2, M::FRAME, COUNTED_BITS, 16);
        self.m.vzero(M::V2);
        self.m.fstore(M::V2, M::FRAME, COUNT, 16);
    }

    /// Compute register `i` of the numbers of set bits below each element in
    /// `out` after [`Self::start_prefix_count`].
    pub(super) fn compute_prefix_count(&mut self, work: &Work<'a>, i: u32, out: Simd) {
        let bits = work.bits();
        let lanes = 128 / bits;
        let first = i * lanes;
        let in_frame = work.most() > 64;
        if in_frame {
            let bytes = COUNTED_BITS + (first / 8) as i32;
            self.m.load(M::T1, M::FRAME, bytes, 2, false);
        } else {
            self.m.shift_imm(Shift::Shr, true, M::T1, M::T2, first);
        }
        self.m.lane_mask_from_gpr(bits, M::V3, M::T1);
        // Add the lanes below, each of which holds -1 or 0.
        self.m.vzero(M::V2);
        let size = bits / 8;
        self.m.extract_bytes(M::V3, M::V2, M::V3, 16 - size);
        let mut distance = size;
        while distance < 16 {
            self.m.extract_bytes(M::V0, M::V2, M::V3, 16 - distance);
            self.m.lanes(Lane::Add, bits, M::V3, M::V3, M::V0);
            distance *= 2;
        }
        if in_frame {
            // The count so far, then with the bits of this register.
            self.m.fload(M::V2, M::FRAME, COUNT, 16);
            self.m.unary(Unary::Popcnt, true, M::T1, M::T1);
            self.m.splat_gpr(bits, M::V0, M::T1);
            self.m.lanes(Lane::Add, bits, M::V0, M::V0, M::V2);
            self.m.fstore(M::V0, M::FRAME, COUNT, 16);
            self.m.lanes(Lane::Sub, bits, out, M::V2, M::V3);
            return;
        }
        if first == 0 {
            self.m.lanes(Lane::Sub, bits, out, M::V2, M::V3);
            return;
        }
        self.m.shift_imm(Shift::Shl, true, M::T1, M::T2, 64 - first);
        self.m.unary(Unary::Popcnt, true, M::T1, M::T1);
        self.m.splat_gpr(bits, M::V2, M::T1);
        self.m.lanes(Lane::Sub, bits, out, M::V2, M::V3);
    }

    /// `vmsbf.m`, `vmsif.m` and `vmsof.m`.
    pub(super) fn lower_first_bit(
        &mut self,
        work: &Work<'a>,
        form: FirstBit,
    ) -> Result<(), LowerError> {
        self.active_elements(work.most(), work.plan.masked)?;
        let source = self.vector_operand(work.insn.rs2, M::V0);
        self.m.fmov_to_gpr(true, M::T1, source);
        self.m.alu(Alu::And, true, M::T1, M::T1, M::T0);
        if work.most() <= 64 {
            self.first_bit_of_word(form, M::T2, M::T1);
            self.m.fmov_from_gpr(true, M::V3, M::T2);
        } else {
            let words = [(M::T0, frame::OUTGOING), (M::T2, frame::OUTGOING + 8)];
            for (word, slot) in words {
                self.m.store(word, M::FRAME, slot, 8);
            }
            self.first_bit_of_word(form, M::T0, M::T1);
            self.m.fmov_from_gpr(true, M::V3, M::T0);
            self.m.extract_lane(64, M::T0, source, 1);
            self.m.alu(Alu::And, true, M::T2, M::T2, M::T0);
            self.first_bit_of_word(form, M::T0, M::T2);
            // Every bit of the upper word lies above a set bit in the lower one.
            self.m.imm(M::T2, 0);
            self.m.cmp_imm(true, M::T1, 0);
            self.m.select(Cc::Eq, M::T0, M::T0, M::T2);
            self.m.insert_lane(64, M::V3, 1, M::T0);
            for (word, slot) in words {
                self.m.load(word, M::FRAME, slot, 8, false);
            }
        }
        self.merge_mask_bits(work.insn.rd, work.most());
        self.finish_vector()
    }

    /// `out` = bits up to the lowest set bit of `word`, or all without one, in
    /// the given form.
    fn first_bit_of_word(&mut self, form: FirstBit, out: Gpr, word: Gpr) {
        self.m.alu_imm(Alu::Sub, true, out, word, 1);
        self.m.alu(Alu::Xor, true, out, out, word);
        match form {
            FirstBit::Before => self.m.alu(Alu::AndNot, true, out, out, word),
            FirstBit::Including => {}
            FirstBit::Only => self.m.alu(Alu::And, true, out, out, word),
        }
    }
}
