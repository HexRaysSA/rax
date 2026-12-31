//! The part of a guard that all guests share: translations of the streams, and
//! the iterations that stay in their pages.
//!
//! Nothing here changes NZCV.

use crate::abi::aarch64::A64_FAST_TLB_BITS;
use crate::ir::types::{OpWidth, VReg};
use crate::lower::LowerError;
use crate::optimize::page_loops::{Alignment, Stream};

use super::super::Aarch64Lowerer;

const PAGE_BYTES: i64 = 4096;
/// Largest table that is looked up like one access. Few of them lie in two
/// pages.
const MIN_SPLIT_SPAN: u32 = 64;
/// Most iterations of the fast copy after one guard, less one. The CPU does not
/// see requests of others while they run.
pub(in super::super) const MOST_ITERATIONS: u32 = 1023;
/// Iterations of the slow copy after a guard found that a translation is missing
/// or that a page ends, less one.
pub(in super::super) const ITERATIONS_AFTER_MISS: u32 = 1;
/// The same when the last page of a table has no translation. The loop may
/// hardly ever use it.
pub(in super::super) const ITERATIONS_AFTER_UNUSED: u32 = 31;

/// Registers of a guard that nothing else uses.
#[derive(Clone, Copy)]
pub(in super::super) struct GuardRegisters {
    /// Iterations behind the next one in which every stream stays in its page.
    /// Negative if one leaves it in the next iteration.
    pub count: u8,
    pub scratches: [u8; 3],
}

/// log2 of the smallest power of two that is not less than `value`.
pub(super) fn ceil_log2(value: u64) -> u32 {
    value.next_power_of_two().trailing_zeros()
}

/// The change of the address of `stream` in an iteration, as log2 of a bound.
/// `None` if it stays the same.
fn step_shift(stream: &Stream) -> Option<u32> {
    let (least, most) = stream.step;
    let largest = least.unsigned_abs().max(most.unsigned_abs());
    (largest != 0).then(|| ceil_log2(largest))
}

/// Whether some page of `streams` lasts for more iterations than a guard allows.
pub(super) fn outlasts_guard(streams: &[Stream]) -> bool {
    let shortest_stay = streams.iter().filter_map(step_shift).max().unwrap_or(0);
    PAGE_BYTES >> shortest_stay > i64::from(MOST_ITERATIONS) + 1
}

/// Translates streams with the registers and the state of one region compiler.
pub(in super::super) trait StreamGuard {
    fn lowerer(&mut self) -> &mut Aarch64Lowerer;

    /// The host register of a guest register. It is `scratch` if the guest
    /// register is in the state.
    fn emit_term(&mut self, register: VReg, scratch: u8) -> Result<u8, LowerError>;

    /// The register with the address of the fast TLB for reads or writes. It can
    /// be `scratch`.
    fn emit_table(&mut self, writes: bool, scratch: u8) -> u8;

    /// Make `distance`, from guest to host addresses, the translation of the
    /// stream with the number `pin`, whose lowest byte is at `address`. Changes
    /// `distance`.
    fn emit_pin(
        &mut self,
        pin: usize,
        stream: &Stream,
        address: u8,
        distance: u8,
    ) -> Result<(), LowerError>;

    /// The distance that [`Self::emit_pin`] got.
    fn emit_pinned_distance(
        &mut self,
        pin: usize,
        stream: &Stream,
        result: u8,
        scratch: u8,
    ) -> Result<(), LowerError>;

    /// Unless `register` is 0, continue with the slow copy for `iterations`
    /// iterations and one more.
    fn emit_failure(&mut self, register: u8, iterations: u32);

    /// Translate the bytes of a stream in the next iteration, set its pin, and
    /// lower the count to the iterations in which they stay in their page.
    fn emit_stream_guard(
        &mut self,
        pin: usize,
        stream: &Stream,
        registers: GuardRegisters,
    ) -> Result<(), LowerError> {
        let GuardRegisters {
            count,
            scratches: [first, tag, distance],
        } = registers;
        let address = self.emit_stream_address(stream, first, tag)?;
        self.emit_page_lookup(stream.writes, address, tag, distance)?;
        // The slow copy does not look at the pin, so it may be wrong there.
        self.emit_pin(pin, stream, address, distance)?;
        self.emit_page_check(tag, address, distance)?;
        self.emit_failure(tag, ITERATIONS_AFTER_MISS);
        if let Some(Alignment { bytes, distance }) = stream.alignment {
            // An address without it stays without it in every iteration.
            let mask = i64::from(bytes) - 1;
            let offset = distance.wrapping_sub(stream.low) & mask;
            let mut aligned = address;
            if offset != 0 {
                let code = self.lowerer();
                code.emit_addsub_imm(tag, address, offset, false, false, OpWidth::W64)?;
                aligned = tag;
            }
            let code = self.lowerer();
            code.emit_logic_imm_mask(tag, aligned, 0b00, mask, OpWidth::W64)?;
            self.emit_failure(tag, MOST_ITERATIONS);
        }

        let span = i64::from(stream.span);
        let [offset, limit] = [tag, distance];
        let code = self.lowerer();
        // Bytes of the page in front of the stream.
        code.emit_logic_imm_mask(offset, address, 0b00, PAGE_BYTES - 1, OpWidth::W64)?;
        let Some(shift) = step_shift(stream) else {
            if span == 1 {
                return Ok(());
            }
            // The table ends in the next page if `offset` is above this limit.
            code.emit_mov_imm(limit, PAGE_BYTES - span, OpWidth::W64)?;
            code.emit_addsub_reg(offset, limit, offset, true, false, OpWidth::W64)?;
            code.emit_bitfield(offset, offset, 0b10, 63, 63, OpWidth::W64)?; // lsr #63
            if stream.span <= MIN_SPLIT_SPAN {
                self.emit_failure(offset, MOST_ITERATIONS);
                return Ok(());
            }
            return self.emit_split_table(pin, stream, registers.scratches);
        };
        if stream.step.1 > 0 {
            code.emit_mov_imm(limit, PAGE_BYTES - span, OpWidth::W64)?;
            code.emit_addsub_reg(offset, limit, offset, true, false, OpWidth::W64)?;
        } else if span > 1 {
            // count |= (4096 - span - offset) >> 63
            code.emit_mov_imm(limit, PAGE_BYTES - span, OpWidth::W64)?;
            code.emit_addsub_reg(limit, limit, offset, true, false, OpWidth::W64)?;
            code.emit_logic_shifted(count, count, limit, 0b01, false, 0b10, 63, OpWidth::W64)?;
        }
        code.emit_arithmetic_shift(offset, offset, shift)?;
        code.emit_minimum(count, offset)
    }

    /// Continue with the slow copy if a table lies in two pages that do not
    /// follow each other in host memory. `tag` is 0 if it lies in one.
    fn emit_split_table(
        &mut self,
        pin: usize,
        stream: &Stream,
        [first, tag, distance]: [u8; 3],
    ) -> Result<(), LowerError> {
        let whole = self.lowerer().code.position();
        self.lowerer().emit(0xb400_0000 | u32::from(tag)); // cbz tag, <whole>
        let address = self.emit_stream_address(stream, first, tag)?;
        let last = i64::from(stream.span) - 1;
        let code = self.lowerer();
        code.emit_add_signed_imm(first, address, last, OpWidth::W64)?;
        self.emit_page_lookup(stream.writes, first, tag, distance)?;
        self.emit_page_check(tag, first, first)?;
        self.emit_failure(tag, ITERATIONS_AFTER_UNUSED);
        self.emit_pinned_distance(pin, stream, first, tag)?;
        let code = self.lowerer();
        code.emit_logic_reg_n(first, first, distance, 0b10, false, OpWidth::W64)?; // eor
        self.emit_failure(first, MOST_ITERATIONS);
        let code = self.lowerer();
        code.patch_compare_branch_to_current(whole, tag, false)
    }

    /// Load the entry for the page of `address`: its page, and the distance
    /// between host and guest addresses.
    fn emit_page_lookup(
        &mut self,
        writes: bool,
        address: u8,
        tag: u8,
        distance: u8,
    ) -> Result<(), LowerError> {
        let table = self.emit_table(writes, distance);
        let last_bit = 12 + A64_FAST_TLB_BITS - 1;
        let code = self.lowerer();
        code.emit_bitfield(tag, address, 0b10, 12, last_bit, OpWidth::W64)?;
        code.emit_addsub_shifted(distance, table, tag, false, false, 0, 4, OpWidth::W64)?;
        // ldp tag, distance, [distance]
        let [rt, rt2] = [u32::from(tag), u32::from(distance)];
        code.emit(0xa940_0000 | rt2 << 10 | rt2 << 5 | rt);
        Ok(())
    }

    /// Leave 0 in `tag` if it is the page of `address`.
    fn emit_page_check(&mut self, tag: u8, address: u8, scratch: u8) -> Result<(), LowerError> {
        let mask = !(PAGE_BYTES - 1);
        let code = self.lowerer();
        code.emit_logic_imm_mask(scratch, address, 0b00, mask, OpWidth::W64)?;
        code.emit_logic_reg_n(tag, tag, scratch, 0b10, false, OpWidth::W64) // eor
    }

    /// The lowest address of a stream in the next iteration, in `result` or in a
    /// register of the guest.
    fn emit_stream_address(
        &mut self,
        stream: &Stream,
        result: u8,
        scratch: u8,
    ) -> Result<u8, LowerError> {
        let mut sum = None;
        for &(register, shift) in &stream.terms {
            let value = self.emit_term(register, scratch)?;
            let code = self.lowerer();
            sum = Some(match sum {
                None if shift == 0 && value != scratch => value,
                None => {
                    // lsl result, value, #shift
                    let [rotate, last] = [(64 - shift) % 64, 63 - shift];
                    code.emit_bitfield(result, value, 0b10, rotate, last, OpWidth::W64)?;
                    result
                }
                Some(sum) => {
                    let width = OpWidth::W64;
                    code.emit_addsub_shifted(result, sum, value, false, false, 0, shift, width)?;
                    result
                }
            });
        }
        let code = self.lowerer();
        let Some(sum) = sum else {
            code.emit_mov_imm(result, stream.low, OpWidth::W64)?;
            return Ok(result);
        };
        if stream.low == 0 {
            return Ok(sum);
        }
        if Aarch64Lowerer::signed_addsub_imm_fits(stream.low) {
            code.emit_add_signed_imm(result, sum, stream.low, OpWidth::W64)?;
        } else {
            code.emit_mov_imm(scratch, stream.low, OpWidth::W64)?;
            code.emit_addsub_reg(result, sum, scratch, false, false, OpWidth::W64)?;
        }
        Ok(result)
    }
}

impl Aarch64Lowerer {
    /// `count = min(count, value)`, for signed numbers whose difference does not
    /// overflow. Changes `value`.
    pub(in super::super) fn emit_minimum(
        &mut self,
        count: u8,
        value: u8,
    ) -> Result<(), LowerError> {
        self.emit_addsub_reg(value, value, count, true, false, OpWidth::W64)?;
        // and value, value, value, asr #63
        self.emit_logic_shifted(value, value, value, 0b00, false, 0b10, 63, OpWidth::W64)?;
        self.emit_addsub_reg(count, count, value, false, false, OpWidth::W64)
    }

    /// `asr dst, src, #amount`
    pub(super) fn emit_arithmetic_shift(
        &mut self,
        dst: u8,
        src: u8,
        amount: u32,
    ) -> Result<(), LowerError> {
        if amount == 0 && dst == src {
            return Ok(());
        }
        self.emit_bitfield(dst, src, 0b00, amount, 63, OpWidth::W64)
    }
}
