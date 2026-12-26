//! `VFIXUPIMM`.
//!
//! Every lane belongs to one of eight classes. A 32-bit table in the lane of
//! the second operand has a 4-bit response for each class, and the response
//! selects the result: an operand, a value that depends on the operand, or a
//! constant.

use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::ops::{OpKind, SmirOp};

use super::super::encoding::{ADD, BIC, CMEQ, CMEQ_ZERO, CMTST, UQSUB, USHL};
use super::super::graph::{Bit, Graph, Id, Inline, NoInline};
use super::Builder;
use super::special::{Format, Lanes};

/// Responses whose result depends on the operands.
const KEEP_DESTINATION: u64 = 0;
const SOURCE: u64 = 1;
const QUIET_NAN: u64 = 2;
const SIGNED_INFINITY: u64 = 6;

/// `MXCSR.DAZ`.
const DAZ: u32 = 6;

/// Results of all responses in single and double precision. The results that
/// depend on an operand are zero, or infinity without its sign.
const SINGLE: [u64; 16] = [
    0,
    0,
    0,
    0xffc0_0000,
    0xff80_0000,
    0x7f80_0000,
    0x7f80_0000,
    0x8000_0000,
    0,
    0xbf80_0000,
    0x3f80_0000,
    0x3f00_0000,
    0x42b4_0000,
    0x3fc9_0fdb,
    0x7f7f_ffff,
    0xff7f_ffff,
];
const DOUBLE: [u64; 16] = [
    0,
    0,
    0,
    0xfff8_0000_0000_0000,
    0xfff0_0000_0000_0000,
    0x7ff0_0000_0000_0000,
    0x7ff0_0000_0000_0000,
    0x8000_0000_0000_0000,
    0,
    0xbff0_0000_0000_0000,
    0x3ff0_0000_0000_0000,
    0x3fe0_0000_0000_0000,
    0x4056_8000_0000_0000,
    0x3ff9_21fb_5444_2d18,
    0x7fef_ffff_ffff_ffff,
    0xffef_ffff_ffff_ffff,
];

/// The constant results as a table of bytes. The low responses give the same
/// value for most bytes of the result, so they share one entry.
struct ResponseTable {
    bytes: Vec<u8>,
    /// For each byte of a result, the last response that uses its first entry.
    shared: [u8; 16],
    /// The first entry for each byte of a result.
    starts: [u8; 16],
}

impl ResponseTable {
    fn new(lane: usize) -> Self {
        let results = if lane == 4 { SINGLE } else { DOUBLE };
        let mut table = Self {
            bytes: Vec::new(),
            shared: [0; 16],
            starts: [0; 16],
        };
        for byte in 0..lane {
            let column = results.map(|result| result.to_le_bytes()[byte]);
            let shared = column
                .iter()
                .take_while(|value| **value == column[0])
                .count()
                - 1;
            for index in (byte..16).step_by(lane) {
                table.shared[index] = shared as u8;
                table.starts[index] = table.bytes.len() as u8;
            }
            table.bytes.extend(&column[shared..]);
        }
        table
    }
}

/// Lane masks of the classes of an operand.
struct Classes {
    nan: Id,
    /// The most significant fraction bit is set.
    quiet: Id,
    zero: Id,
    one: Id,
    infinite: Id,
    negative: Id,
}

impl Builder {
    pub(super) fn fixup_op(&mut self, op: &SmirOp) -> Inline<bool> {
        let OpKind::X86FixupImm {
            dst,
            src1,
            src2,
            mask,
            elem,
            width,
            lanes,
            imm,
            scalar,
            mask_zeroing,
            suppress_exceptions,
        } = &op.kind
        else {
            return Ok(false);
        };
        let lanes = Lanes {
            elem: *elem,
            count: *lanes,
            width: *width,
            mask: *mask,
            zeroing: *mask_zeroing,
        };
        if !matches!(elem.bytes(), 4 | 8) {
            return Err(NoInline);
        }
        let format = Format::new(elem.bytes());
        let mut source = self.vector_ids(*src1, lanes.bytes())?;
        let responses = self.vector_ids(*src2, lanes.bytes())?;
        let old = self.vector_ids(*dst, lanes.bytes())?;

        let Bit::Of(mxcsr, _) = self.ext_word(X86A64ExtState::MXCSR_OFFSET, 4)[0] else {
            return Err(NoInline);
        };
        let graph = self.graph();
        let daz = graph.sbfx(mxcsr, DAZ, 1);
        let daz = graph.duplicate(8, daz, 0);
        for id in &mut source {
            *id = graph.flush_denormals(format, *id, daz);
        }
        if *imm != 0 && !*suppress_exceptions {
            self.check_lanes(lanes, |graph, piece| {
                let classes = graph.classes(format, source[piece]);
                graph.reported_lanes(&classes, *imm)
            })?;
        }
        let graph = self.graph();
        let table = ResponseTable::new(elem.bytes() as usize);
        let results: Vec<_> = source
            .iter()
            .zip(&responses)
            .zip(&old)
            .map(|((source, responses), old)| {
                let response = graph.response(format, *source, *responses);
                let result = graph.fix_up(format, &table, response, *source, *old);
                graph.piece(result)
            })
            .collect();
        let merge = scalar.then_some(*src1);
        self.write_destination(&lanes.destination(*dst, merge), &results)?;
        Ok(true)
    }
}

impl Graph {
    /// Replace lanes with an exponent of zero by a zero of the same sign where
    /// `daz` is set.
    fn flush_denormals(&mut self, format: Format, source: Id, daz: Id) -> Id {
        let exponent = self.splat(format.lane, format.infinity());
        let exponent = self.and(source, exponent);
        let is_small = self.v2s(CMEQ_ZERO, format.lane, exponent);
        let is_flushed = self.and(is_small, daz);
        let magnitude = self.splat(format.lane, format.sign() - 1);
        let flushed = self.and(is_flushed, magnitude);
        self.bitwise(BIC, source, flushed)
    }

    fn classes(&mut self, format: Format, source: Id) -> Classes {
        let lane = format.lane;
        let magnitude = self.splat(lane, format.sign() - 1);
        let magnitude = self.and(source, magnitude);
        let infinity = self.splat(lane, format.infinity());
        let one = self.splat(lane, format.power(0));
        let quiet = self.splat(lane, format.smallest_normal() / 2);
        Classes {
            nan: self.is_nan(lane, source),
            quiet: self.v3s(CMTST, lane, source, quiet),
            zero: self.v2s(CMEQ_ZERO, lane, magnitude),
            one: self.v3s(CMEQ, lane, source, one),
            infinite: self.v3s(CMEQ, lane, magnitude, infinity),
            negative: self.sign_mask(lane, source),
        }
    }

    /// Lanes that report an exception which `imm` enables.
    fn reported_lanes(&mut self, classes: &Classes, imm: u8) -> Id {
        let mut found = self.zero();
        let mut report = |graph: &mut Self, bits: u8, lanes: Id| {
            if imm & bits != 0 {
                found = graph.orr(found, lanes);
            }
        };
        report(self, 0x03, classes.zero);
        report(self, 0x0c, classes.one);
        let signaling = self.bitwise(BIC, classes.nan, classes.quiet);
        report(self, 0x10, signaling);
        let negative_infinity = self.and(classes.infinite, classes.negative);
        report(self, 0x20, negative_infinity);
        let mut others = self.orr(classes.nan, classes.zero);
        others = self.orr(others, classes.infinite);
        let negative = self.bitwise(BIC, classes.negative, others);
        report(self, 0x40, negative);
        let positive_infinity = self.bitwise(BIC, classes.infinite, classes.negative);
        report(self, 0x80, positive_infinity);
        found
    }

    /// Look up the response of each lane. `USHL` with a negative amount shifts
    /// the table to the right by four bits for each class.
    fn response(&mut self, format: Format, source: Id, responses: Id) -> Id {
        let lane = format.lane;
        let classes = self.classes(format, source);
        let shift_to = |graph: &mut Self, class: i64| graph.splat(lane, (-4 * class) as u64);
        // Positive numbers have class 7, negative ones 6, infinities 5 and 4.
        let mut amount = shift_to(self, 7);
        let bits = self.splat(lane, 4);
        let bits = self.and(classes.negative, bits);
        amount = self.v3s(ADD, lane, amount, bits);
        let bits = self.splat(lane, 8);
        let bits = self.and(classes.infinite, bits);
        amount = self.v3s(ADD, lane, amount, bits);
        let one = shift_to(self, 3);
        amount = self.select(classes.one, one, amount);
        let zero = shift_to(self, 2);
        amount = self.select(classes.zero, zero, amount);
        let signaling = shift_to(self, 1);
        let nan = self.bitwise(BIC, signaling, classes.quiet);
        amount = self.select(classes.nan, nan, amount);
        let response = self.v3s(USHL, lane, responses, amount);
        let low = self.splat(lane, 15);
        self.and(response, low)
    }

    fn fix_up(
        &mut self,
        format: Format,
        table: &ResponseTable,
        response: Id,
        source: Id,
        old: Id,
    ) -> Id {
        let lane = format.lane;
        // Bytes of the constants.
        let repeat = self.constant(std::array::from_fn(|byte| {
            (byte as u32 / lane * lane) as u8
        }));
        let index = self.table(&[response], repeat);
        let shared = self.constant(table.shared);
        let index = self.v3s(UQSUB, 1, index, shared);
        let starts = self.constant(table.starts);
        let index = self.v3s(ADD, 1, index, starts);
        let entries: Vec<Id> = table
            .bytes
            .chunks(16)
            .map(|chunk| {
                let entry = |byte| chunk.get(byte).copied().unwrap_or(0);
                self.constant(std::array::from_fn(entry))
            })
            .collect();
        let mut result = self.table(&entries, index);

        let is = |graph: &mut Self, value: u64| {
            let value = graph.splat(lane, value);
            graph.v3s(CMEQ, lane, response, value)
        };
        let sign = self.splat(lane, format.sign());
        let sign = self.and(source, sign);
        let has_sign = is(self, SIGNED_INFINITY);
        let sign = self.and(sign, has_sign);
        result = self.orr(result, sign);

        // A number keeps its sign and its fraction as the payload.
        let quiet = format.infinity() | format.smallest_normal() / 2;
        let quiet = self.splat(lane, quiet);
        let nan = self.orr(source, quiet);
        let is_quiet_nan = is(self, QUIET_NAN);
        result = self.select(is_quiet_nan, nan, result);
        let is_source = is(self, SOURCE);
        result = self.select(is_source, source, result);
        let is_old = is(self, KEEP_DESTINATION);
        self.select(is_old, old, result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn response_tables_have_the_result_of_every_response() {
        for (lane, results) in [(4, SINGLE), (8, DOUBLE)] {
            let table = ResponseTable::new(lane);
            assert!(table.bytes.len() <= 64);
            for (response, result) in results.iter().enumerate() {
                for byte in 0..16 {
                    let entry = (response as u8).saturating_sub(table.shared[byte]);
                    let index = usize::from(table.starts[byte] + entry);
                    assert_eq!(
                        table.bytes[index],
                        result.to_le_bytes()[byte % lane],
                        "lane={lane} response={response} byte={byte}"
                    );
                }
            }
        }
    }
}
