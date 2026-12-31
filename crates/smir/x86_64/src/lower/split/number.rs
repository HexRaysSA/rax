//! Conversions between floating-point formats and integers that no VEX
//! instruction performs.
//!
//! The elements pass in chunks of four or eight through FP32 or FP64. Each step
//! before the last one is exact or rounds to odd, so that the last one gives the
//! result and the exceptions of a single rounding.

use super::emit::{
    HALF, Operand, Split, VMOVDQU_LOAD, VPAND, VPANDN, VPBLENDVB, VPOR, VPXOR, Vex, broadcast,
    compare_equal, constant, dwords, memory_operand, qwords, slot, vex, vex_w1,
};
use super::encoding::Evex;
use super::fp16::Denormals;
use crate::LowerError;

const VEXTRACTI128: Vex = vex(3, 1, 0x39);
const VINSERTI128: Vex = vex(3, 1, 0x38);
const VPUNPCKLQDQ: Vex = vex(1, 1, 0x6C);
const VSHUFPS: Vex = vex(1, 0, 0xC6);
const VPADDQ: Vex = vex(1, 1, 0xD4);
const VCVTPS2PD: Vex = vex(1, 0, 0x5A);
const VCVTPD2PS: Vex = vex(1, 1, 0x5A);
const VCVTDQ2PS: Vex = vex(1, 0, 0x5B);
const VCVTTPS2DQ: Vex = vex(1, 2, 0x5B);
const VCVTPH2PS: Vex = vex(2, 1, 0x13);
const VCVTPS2PH: Vex = vex(3, 1, 0x1D);

/// Predicates of `VCMPPS` that raise an exception for signaling NaNs only.
const AT_LEAST: u8 = 0x1D;
const LESS: u8 = 0x11;
const NOT_EQUAL: u8 = 0x0C;
const NOT_EQUAL_OR_UNORDERED: u8 = 0x04;

/// Rounding operand of `VROUNDPS` and `VCVTPS2PH`.
const TOWARD_ZERO: u8 = 3;
const DOWN: u8 = 1;
const BY_MXCSR: u8 = 4;
/// `VROUNDPS` does not report an inexact result.
const EXACT: u8 = 8;

/// 2^52 and 2^84 as FP64 values. An integer in their low bits adds itself.
const TWO_52: u64 = 0x4330_0000_0000_0000;
const TWO_84: u64 = 0x4530_0000_0000_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Number {
    Bf16,
    F16,
    F32,
    F64,
    /// Integer with this many bits.
    Signed(u32),
    Unsigned(u32),
}

impl Number {
    fn bytes(self) -> u32 {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
            Self::F64 => 8,
            Self::Signed(bits) | Self::Unsigned(bits) => bits / 8,
        }
    }

    fn is_integer(self) -> bool {
        matches!(self, Self::Signed(_) | Self::Unsigned(_))
    }
}

/// Where the operands of a conversion are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    Packed,
    /// Low element, below the upper elements of the first source.
    Scalar,
    FromGeneral,
    ToGeneral,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct NumberConversion {
    from: Number,
    to: Number,
    form: Form,
    truncate: bool,
    /// The nearest integer replaces the integer indefinite value.
    saturate: bool,
}

impl NumberConversion {
    pub(super) fn raises_exceptions(self) -> bool {
        self.from != Number::Bf16
    }

    pub(super) fn memory_bytes(self, insn: &Evex) -> u32 {
        if self.form != Form::Packed || insn.b {
            self.from.bytes()
        } else {
            self.lanes(insn) * self.from.bytes()
        }
    }

    /// Bytes per destination element. A saturated byte has the size of the
    /// source element.
    fn element(self) -> u32 {
        match self.to.bytes() {
            1 => self.from.bytes(),
            bytes => bytes,
        }
    }

    fn lanes(self, insn: &Evex) -> u32 {
        insn.vector_bytes() / self.element().max(self.from.bytes())
    }

    /// Elements that one 256-bit register holds in every step.
    fn chunk(self) -> u32 {
        let through_double = (self.from, self.to) == (Number::Unsigned(32), Number::F32);
        if through_double || self.element().max(self.from.bytes()) == 8 {
            4
        } else {
            8
        }
    }
}

/// Conversion that `insn` performs.
pub(super) fn number_conversion(insn: &Evex) -> Option<NumberConversion> {
    use Number::*;

    let wide = 8 * insn.wide_element();
    let single_or_double = if insn.w { F64 } else { F32 };
    let general = |from, to, truncate| NumberConversion {
        from,
        to,
        form: Form::ToGeneral,
        truncate,
        saturate: false,
    };
    let packed = |from, to| NumberConversion {
        from,
        to,
        form: Form::Packed,
        truncate: false,
        saturate: false,
    };
    let truncated = |from, to| NumberConversion {
        truncate: true,
        ..packed(from, to)
    };
    let scalar = |from, to| NumberConversion {
        form: Form::Scalar,
        ..packed(from, to)
    };
    let from_general = |from| NumberConversion {
        form: Form::FromGeneral,
        ..packed(from, F16)
    };
    let saturated = |from, to, truncate| NumberConversion {
        truncate,
        saturate: true,
        ..packed(from, to)
    };
    let even = insn.opcode & 1 == 0;
    Some(match (insn.map, insn.pp, insn.opcode) {
        // VCVT(T)PS2UDQ, VCVT(T)PD2UDQ, VCVT(T)PS2UQQ, VCVT(T)PD2UQQ.
        (1, 0 | 1, 0x78 | 0x79) => NumberConversion {
            truncate: even,
            ..packed(single_or_double, Unsigned(32 << insn.pp))
        },
        // VCVT(T)SS2USI, VCVT(T)SD2USI.
        (1, 2, 0x78 | 0x79) => general(F32, Unsigned(wide), even),
        (1, 3, 0x78 | 0x79) => general(F64, Unsigned(wide), even),
        // VCVT(T)PS2QQ, VCVT(T)PD2QQ.
        (1, 1, 0x7A | 0x7B) => NumberConversion {
            truncate: even,
            ..packed(single_or_double, Signed(64))
        },
        (1, 2, 0x7A) => packed(Unsigned(wide), F64),
        (1, 3, 0x7A) => packed(Unsigned(wide), F32),
        (1, 2, 0xE6) if insn.w => packed(Signed(64), F64),
        (1, 0, 0x5B) if insn.w => packed(Signed(64), F32),

        (5, 0, 0x5A) => packed(F16, F64),
        (5, 1, 0x5A) => packed(F64, F16),
        (5, 2, 0x5A) => scalar(F16, F64),
        (5, 3, 0x5A) => scalar(F64, F16),
        (5, 1, 0x1D) => packed(F32, F16),
        (5, 0, 0x1D) => scalar(F32, F16),
        (6, 1, 0x13) => packed(F16, F32),
        (6, 0, 0x13) => scalar(F16, F32),
        (5, 0, 0x5B) => packed(Signed(wide), F16),
        (5, 1, 0x5B) => packed(F16, Signed(32)),
        (5, 2, 0x5B) => truncated(F16, Signed(32)),
        (5, 0 | 1, 0x78 | 0x79) => NumberConversion {
            truncate: even,
            ..packed(F16, Unsigned(32 << insn.pp))
        },
        (5, 2, 0x78 | 0x79) => general(F16, Unsigned(wide), even),
        (5, 1, 0x7A) => truncated(F16, Signed(64)),
        (5, 1, 0x7B) => packed(F16, Signed(64)),
        (5, 3, 0x7A) => packed(Unsigned(wide), F16),
        (5, 0, 0x7C) => truncated(F16, Unsigned(16)),
        (5, 1, 0x7C) => truncated(F16, Signed(16)),
        (5, 0, 0x7D) => packed(F16, Unsigned(16)),
        (5, 1, 0x7D) => packed(F16, Signed(16)),
        (5, 2, 0x7D) => packed(Signed(16), F16),
        (5, 3, 0x7D) => packed(Unsigned(16), F16),
        (5, 2, 0x2A) => from_general(Signed(wide)),
        (5, 2, 0x7B) => from_general(Unsigned(wide)),
        (5, 2, 0x2C) => general(F16, Signed(wide), true),
        (5, 2, 0x2D) => general(F16, Signed(wide), false),

        // VCVT(T)PH2I(U)BS, VCVT(T)PS2I(U)BS, VCVT(T)BF162I(U)BS.
        (5, 0 | 1 | 3, 0x68..=0x6B) => {
            let from = [F16, F32, F16, Bf16][usize::from(insn.pp)];
            let to = if insn.opcode < 0x6A {
                Signed(8)
            } else {
                Unsigned(8)
            };
            saturated(from, to, even)
        }
        // VCVTTPS2(U)DQS, VCVTTPD2(U)DQS, VCVTTPS2(U)QQS, VCVTTPD2(U)QQS.
        (5, 0 | 1, 0x6C) => saturated(single_or_double, Unsigned(32 << insn.pp), true),
        (5, 0 | 1, 0x6D) => saturated(single_or_double, Signed(32 << insn.pp), true),
        // VCVTTSS2(U)SIS, VCVTTSD2(U)SIS.
        (5, 2 | 3, 0x6C | 0x6D) => NumberConversion {
            form: Form::ToGeneral,
            ..saturated(
                if insn.pp == 2 { F32 } else { F64 },
                if even { Unsigned(wide) } else { Signed(wide) },
                true,
            )
        },
        _ => return None,
    })
}

/// Floating-point type of the values in a register.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Precision {
    double: bool,
}

const SINGLE: Precision = Precision { double: false };
const DOUBLE: Precision = Precision { double: true };

impl Precision {
    /// Packed instruction with this opcode.
    fn insn(self, opcode: u8) -> Vex {
        vex(1, u8::from(self.double), opcode)
    }

    /// `VROUNDPS`, `VROUNDPD`.
    fn round(self) -> Vex {
        vex(3, 1, 0x08 | u8::from(self.double))
    }

    /// Power of two in every element.
    fn power(self, exponent: u32) -> Operand {
        if self.double {
            qwords(u64::from(1023 + exponent) << 52)
        } else {
            dwords((127 + exponent) << 23)
        }
    }

    fn negative_power(self, exponent: u32) -> Operand {
        if self.double {
            qwords(1 << 63 | u64::from(1023 + exponent) << 52)
        } else {
            dwords(1 << 31 | (127 + exponent) << 23)
        }
    }

    fn value(self, value: f32) -> Operand {
        if self.double {
            qwords(f64::from(value).to_bits())
        } else {
            dwords(value.to_bits())
        }
    }
}

impl Split<'_> {
    pub(super) fn convert_number(
        &mut self,
        conversion: NumberConversion,
    ) -> Result<(), LowerError> {
        let overrides = self.insn.overrides_mxcsr();
        let rounding = self.insn.length;
        if conversion.form != Form::Packed {
            // The vector length is ignored, or holds the rounding mode.
            self.insn.b = false;
            self.insn.length = 0;
        }
        if overrides {
            self.override_mxcsr(Some(rounding))?;
        }
        self.scoped(|split| {
            // VCVTPH2PSX reports denormals in its broadcast form, as the SDM lists
            // its exceptions and as the lifter reads the list.
            let reports_denormals = conversion.from == Number::F16
                && match conversion.to {
                    Number::F64 => true,
                    Number::F32 => conversion.form == Form::Scalar || split.insn.b,
                    _ => false,
                };
            let denormals = split.start_denormals(overrides || !reports_denormals)?;
            if conversion.form == Form::Packed {
                split.convert_packed(conversion, denormals)
            } else {
                split.convert_scalar(conversion, denormals)
            }
        })?;
        if overrides {
            self.restore_mxcsr();
        }
        Ok(())
    }

    fn convert_packed(
        &mut self,
        conversion: NumberConversion,
        denormals: Denormals,
    ) -> Result<(), LowerError> {
        let lanes = conversion.lanes(&self.insn);
        let chunk = conversion.chunk();
        let mut parts = Vec::with_capacity(4);
        for first in (0..lanes).step_by(chunk as usize) {
            let part = self.temporary()?;
            self.scoped(|split| {
                let count = chunk.min(lanes - first);
                let value = split.chunk_source(conversion.from.bytes(), first, count)?;
                if split.insn.mask != 0 {
                    let element = conversion.from.bytes();
                    let selected = split.expand_bits(split.insn.mask, first, element)?;
                    let register = Operand::Register(value);
                    split.op(VPAND, true, value, selected, register, None);
                }
                let result = split.convert_chunk(conversion, value, denormals)?;
                split.op(VMOVDQU_LOAD, true, part, 0, Operand::Register(result), None);
                Ok(())
            })?;
            parts.push(part);
        }
        self.record_denormals(denormals)?;

        let element = conversion.element();
        let mut bytes = chunk * element;
        while bytes < HALF as u32 && parts.len() > 1 {
            let joined = parts.chunks(2).map(|pair| {
                if let &[low, high] = pair {
                    let high = Operand::Register(high);
                    match bytes {
                        16 => self.op(VINSERTI128, true, low, low, high, Some(1)),
                        _ => self.op(VPUNPCKLQDQ, false, low, low, high, None),
                    }
                }
                pair[0]
            });
            parts = joined.collect();
            bytes *= 2;
        }
        if lanes * element < self.insn.vector_bytes() {
            let destination = self.insn.reg;
            return self.commit_narrow(destination, parts[0], lanes * element, element);
        }
        for (half, value) in parts.into_iter().enumerate() {
            self.commit(half, value, element)?;
        }
        self.clear_above(self.insn.reg)
    }

    /// Temporary with `count` elements of the source operand from `first` on,
    /// and zeros above them.
    fn chunk_source(&mut self, element: u32, first: u32, count: u32) -> Result<u8, LowerError> {
        let offset = (first * element) as i32;
        let bytes = count * element;
        let value = self.temporary()?;
        let source = if !self.insn.memory {
            let register = self.insn.rm;
            if register >= 16 || offset >= HALF {
                Operand::State(slot(register) + offset)
            } else {
                match offset {
                    0 => Operand::Register(register),
                    16 => {
                        let upper = Operand::Register(value);
                        self.op(VEXTRACTI128, true, register, 0, upper, Some(1));
                        return Ok(value);
                    }
                    _ => {
                        // vpsrldq
                        let shift = vex(1, 1, 0x73);
                        let source = Operand::Register(register);
                        self.op(shift, false, 3, value, source, Some(offset as u8));
                        return Ok(value);
                    }
                }
            }
        } else if self.insn.b {
            let limit = constant(1, |byte| if byte < bytes { 0xFF } else { 0 });
            self.op(broadcast(element), true, value, 0, memory_operand(0), None);
            self.op(VPAND, true, value, value, limit, None);
            return Ok(value);
        } else {
            memory_operand(offset)
        };
        let load = match bytes {
            4 => vex(1, 1, 0x6E), // vmovd
            8 => vex(1, 2, 0x7E), // vmovq
            _ => VMOVDQU_LOAD,
        };
        if let (4, Operand::Register(_)) = (bytes, source) {
            // vmovd has no form with two vector registers.
            let low = constant(4, |lane| if lane == 0 { 0xFFFF_FFFF } else { 0 });
            self.op(VMOVDQU_LOAD, false, value, 0, low, None);
            self.op(VPAND, false, value, value, source, None);
        } else {
            self.op(load, bytes > 16, value, 0, source, None);
        }
        Ok(value)
    }

    fn convert_scalar(
        &mut self,
        conversion: NumberConversion,
        denormals: Denormals,
    ) -> Result<(), LowerError> {
        let NumberConversion { from, to, form, .. } = conversion;
        let mask = if form == Form::Scalar {
            self.low_mask(to.bytes())?
        } else {
            None
        };
        let value = match (form, from.bytes()) {
            (Form::FromGeneral, bytes) => {
                let value = self.temporary()?;
                let load = Vex {
                    w: bytes == 8 && !self.insn.memory,
                    ..vex(1, 1, 0x6E)
                };
                if bytes == 8 && self.insn.memory {
                    self.op(vex(1, 2, 0x7E), false, value, 0, memory_operand(0), None);
                } else {
                    let source = self.general_source();
                    self.op(load, false, value, 0, source, None);
                }
                value
            }
            (_, 2) => {
                let source = self.scalar_source();
                self.low_word(source)?
            }
            (_, bytes) => self.chunk_source(bytes, 0, 1)?,
        };
        if let Some(mask) = mask {
            // The mask covers the low element of the larger type as well.
            let element = from.bytes().max(to.bytes());
            let selected = if element == to.bytes() {
                mask
            } else {
                self.low_mask(element)?.unwrap_or(mask)
            };
            let register = Operand::Register(value);
            self.op(VPAND, false, value, selected, register, None);
        }
        let result = self.convert_chunk(conversion, value, denormals)?;
        self.record_denormals(denormals)?;
        if form == Form::ToGeneral {
            let store = Vex {
                w: to.bytes() == 8,
                ..vex(1, 1, 0x7E)
            };
            let destination = self.insn.reg;
            self.write_general(destination, |split, target| {
                split.op(store, false, result, 0, Operand::Register(target), None);
            });
            return Ok(());
        }
        let upper = self.first(0);
        if to == Number::F16 {
            self.insert_low_word(result, upper)?;
        } else {
            let upper = self.load(upper)?;
            let pp = if to == Number::F32 { 2 } else { 3 };
            let low = Operand::Register(result);
            self.op(vex(1, pp, 0x10), false, result, upper, low, None); // vmovss, vmovsd
        }
        self.commit_scalar(result, mask)
    }

    /// Convert the elements in the low bytes of the temporary `value`. Returns a
    /// temporary with the results in its low bytes and zeros above them.
    fn convert_chunk(
        &mut self,
        conversion: NumberConversion,
        value: u8,
        denormals: Denormals,
    ) -> Result<u8, LowerError> {
        let NumberConversion { from, to, .. } = conversion;
        let source = Operand::Register(value);
        if from.is_integer() {
            return self.from_integer(from, to, value);
        }
        match (from, to) {
            (Number::Bf16, _) => {
                self.op(vex(2, 1, 0x33), true, value, 0, source, None); // vpmovzxwd
                self.op(vex(1, 1, 0x72), true, 6, value, source, Some(16)); // vpslld
                // Denormals are zeros, and no exception is recorded.
                self.with_control(0x1FC0, |split| {
                    split.to_integer(conversion, SINGLE, value)?;
                    Ok(())
                })?;
                Ok(value)
            }
            (Number::F16, Number::F32 | Number::F64) => {
                self.note_denormals(denormals, &[value], &[value])?;
                self.op(VCVTPH2PS, true, value, 0, source, None);
                if to == Number::F64 {
                    self.op(VCVTPS2PD, true, value, 0, source, None);
                }
                Ok(value)
            }
            (Number::F16, _) => {
                self.op(VCVTPH2PS, true, value, 0, source, None);
                self.to_integer(conversion, SINGLE, value)
            }
            (Number::F32, Number::F16) => {
                self.op(VCVTPS2PH, true, value, 0, source, Some(BY_MXCSR));
                Ok(value)
            }
            (Number::F64, Number::F16) => self.half_from_double(value),
            (Number::F64, _) => self.to_integer(conversion, DOUBLE, value),
            _ => self.to_integer(conversion, SINGLE, value),
        }
    }

    /// FP64 to FP16 through an FP32 value that is rounded to odd.
    fn half_from_double(&mut self, value: u8) -> Result<u8, LowerError> {
        const SIGN: u32 = 0x8000_0000;
        /// Larger than 2^-100, whose FP16 result is that of all smaller values.
        const TINY: u32 = 0x0D80_0001;
        let register = Operand::Register;
        let other = self.temporary()?;
        // DAZ applies to the operand. The comparison raises the exceptions of
        // denormals and signaling NaNs.
        let zero = qwords(0);
        let compare = DOUBLE.insn(0xC2);
        let nonzero = Some(NOT_EQUAL_OR_UNORDERED);
        self.op(compare, true, other, value, zero, nonzero);
        self.op(VPOR, true, other, other, qwords(1 << 63), None);
        self.op(VPAND, true, value, value, register(other), None);
        // Truncation and a set last bit give the odd neighbor.
        let single = self.temporary()?;
        self.with_control(0x7F80, |split| {
            split.op(VCVTPD2PS, true, single, 0, register(value), None);
            split.op(VCVTPS2PD, true, other, 0, register(single), None);
            let inexact = Some(NOT_EQUAL);
            split.op(compare, true, other, other, register(value), inexact);
            Ok(())
        })?;
        self.low_dwords(other)?;
        self.op(VPAND, false, other, other, dwords(1), None);
        self.op(VPOR, false, single, single, register(other), None);
        // Denormals in FP32 become normal values.
        self.op(VPAND, false, value, single, dwords(!SIGN), None);
        self.op(compare_equal(4), false, other, value, dwords(0), None);
        self.op(vex(2, 1, 0x3D), false, value, value, dwords(TINY), None); // vpmaxsd
        self.op(VPANDN, false, value, other, register(value), None);
        self.op(VPAND, false, single, single, dwords(SIGN), None);
        self.op(VPOR, false, value, value, register(single), None);
        self.op(VCVTPS2PH, false, value, 0, register(value), Some(BY_MXCSR));
        Ok(value)
    }

    /// Move the low halves of four quadwords to the low 128 bits.
    fn low_dwords(&mut self, value: u8) -> Result<(), LowerError> {
        self.scoped(|split| {
            let upper = Operand::Register(split.temporary()?);
            split.op(VEXTRACTI128, true, value, 0, upper, Some(1));
            split.op(VSHUFPS, false, value, value, upper, Some(0x88));
            Ok(())
        })
    }

    /// Convert the FP32 or FP64 elements of the temporary `value`.
    fn to_integer(
        &mut self,
        conversion: NumberConversion,
        precision: Precision,
        value: u8,
    ) -> Result<u8, LowerError> {
        let NumberConversion {
            from,
            to,
            truncate,
            saturate,
            ..
        } = conversion;
        let register = Operand::Register;
        let (bits, signed) = match to {
            Number::Signed(bits) => (bits, true),
            Number::Unsigned(bits) => (bits, false),
            _ => return Err(super::unsupported("conversion to an integer")),
        };
        if bits == 32 && signed && !saturate && !precision.double {
            // vcvttps2dq, vcvtps2dq
            let insn = vex(1, if truncate { 2 } else { 1 }, 0x5B);
            self.op(insn, true, value, 0, register(value), None);
            return Ok(value);
        }
        let mode = if truncate { TOWARD_ZERO } else { BY_MXCSR };
        let compare = precision.insn(0xC2);
        let rounded = self.temporary()?;
        let inside = self.temporary()?;
        let extra = self.temporary()?;
        let below = self.temporary()?;
        let zero = precision.value(0.0);

        // Elements whose rounded value is in the range of the integer. VCVTPS2IUBS
        // accepts the operands between -1 and 256 in every rounding mode. A
        // comparison of the operand itself could report a denormal.
        let clamps = to == Number::Unsigned(8) && matches!(from, Number::F32 | Number::Bf16);
        let test = Some(EXACT | if clamps { TOWARD_ZERO } else { mode });
        self.op(precision.round(), true, rounded, 0, register(value), test);
        let lowest = if signed {
            precision.negative_power(bits - 1)
        } else {
            zero
        };
        let limit = precision.power(bits - u32::from(signed));
        self.op(compare, true, inside, rounded, lowest, Some(AT_LEAST));
        self.op(compare, true, extra, rounded, limit, Some(LESS));
        self.op(VPAND, true, inside, inside, register(extra), None);
        // The conversion of a NaN raises the invalid exception.
        self.op(VPANDN, true, extra, inside, dwords(0x7FC0_0000), None);
        self.op(VCVTTPS2DQ, true, extra, 0, register(extra), None);
        if saturate {
            // Both comparisons fail for a NaN.
            self.op(compare, true, extra, rounded, zero, Some(AT_LEAST));
            self.op(compare, true, below, rounded, zero, Some(LESS));
        }

        // Round the other elements as zero, and report an inexact result.
        self.op(VPAND, true, rounded, value, register(inside), None);
        let (round, source) = (precision.round(), register(rounded));
        self.op(round, true, rounded, 0, source, Some(mode));
        if clamps {
            let (minimum, maximum) = (precision.insn(0x5D), precision.insn(0x5F));
            let largest = precision.value(255.0);
            self.op(maximum, true, rounded, rounded, zero, None);
            self.op(minimum, true, rounded, rounded, largest, None);
        }

        // Integers for the elements outside of the range.
        let (minimum, maximum) = if signed {
            (u64::MAX << (bits - 1), (1 << (bits - 1)) - 1)
        } else {
            (0, u64::MAX >> (64 - bits))
        };
        let fill = |value: u64| {
            if bits == 64 {
                qwords(value)
            } else {
                dwords(value as u32)
            }
        };
        let widens = bits == 64 && !precision.double;
        let narrows = bits < 64 && precision.double;
        let resize = |split: &mut Self, mask: u8| -> Result<(), LowerError> {
            if widens {
                split.op(vex(2, 1, 0x25), true, mask, 0, register(mask), None); // vpmovsxdq
            } else if narrows {
                split.low_dwords(mask)?;
            }
            Ok(())
        };
        if saturate {
            // NaNs become zero.
            resize(self, extra)?;
            resize(self, below)?;
            self.op(VPAND, true, extra, extra, fill(maximum), None);
            self.op(VPAND, true, below, below, fill(minimum), None);
            self.op(VPOR, true, extra, extra, register(below), None);
        } else {
            let indefinite = if signed { minimum } else { maximum };
            self.op(VMOVDQU_LOAD, true, extra, 0, fill(indefinite), None);
        }
        resize(self, inside)?;
        self.op(VPANDN, true, extra, inside, register(extra), None);

        match (bits, precision.double) {
            (64, double) => {
                if !double {
                    self.op(VCVTPS2PD, true, rounded, 0, register(rounded), None);
                }
                self.quadword_from_double(rounded)?;
            }
            (_, true) => {
                // The integer is in the low bits of its sum with 2^52, or with
                // 1.5 * 2^52 for a negative one.
                let bias = TWO_52 | if signed { 1 << 51 } else { 0 };
                self.op(vex(1, 1, 0x58), true, rounded, rounded, qwords(bias), None);
                self.low_dwords(rounded)?;
            }
            (32, false) if !signed => {
                // Subtract 2^31 where the value does not fit a signed integer.
                let limit = precision.power(31);
                self.op(compare, true, inside, rounded, limit, Some(AT_LEAST));
                self.op(VPAND, true, value, inside, limit, None);
                let subtract = precision.insn(0x5C);
                self.op(subtract, true, rounded, rounded, register(value), None);
                self.op(VCVTTPS2DQ, true, rounded, 0, register(rounded), None);
                self.op(VPAND, true, inside, inside, dwords(1 << 31), None);
                self.op(VPXOR, true, rounded, rounded, register(inside), None);
            }
            _ => self.op(VCVTTPS2DQ, true, rounded, 0, register(rounded), None),
        }
        // `rounded` holds zeros where `extra` does not.
        let long = !narrows;
        self.op(VPOR, long, value, rounded, register(extra), None);
        if bits == 8 {
            self.op(VPAND, true, value, value, dwords(0xFF), None);
        }
        if conversion.element() == 2 {
            // vpackssdw, vpackusdw
            let pack = if signed && bits == 16 {
                vex(1, 1, 0x6B)
            } else {
                vex(2, 1, 0x2B)
            };
            self.op(VEXTRACTI128, true, value, 0, register(extra), Some(1));
            self.op(pack, false, value, value, register(extra), None);
        }
        Ok(value)
    }

    /// Replace integral FP64 values in the range of a quadword by the integers.
    fn quadword_from_double(&mut self, value: u8) -> Result<(), LowerError> {
        let register = Operand::Register;
        self.scoped(|split| {
            // value = upper * 2^32 + lower, and all steps are exact.
            let upper = split.temporary()?;
            let scale = qwords((1023 - 32) << 52);
            split.op(DOUBLE.insn(0x59), true, upper, value, scale, None);
            let down = Some(DOWN | EXACT);
            split.op(DOUBLE.round(), true, upper, 0, register(upper), down);
            let subtract_product = vex_w1(2, 1, 0xBC); // vfnmadd231pd
            split.op(subtract_product, true, value, upper, DOUBLE.power(32), None);
            let bias = qwords(TWO_52 | 1 << 51);
            split.op(DOUBLE.insn(0x58), true, upper, upper, bias, None);
            split.op(vex(1, 1, 0x73), true, 6, upper, register(upper), Some(32)); // vpsllq
            split.op(DOUBLE.insn(0x58), true, value, value, qwords(TWO_52), None);
            split.op(VPXOR, true, value, value, qwords(TWO_52), None);
            split.op(VPOR, true, value, value, register(upper), None);
            Ok(())
        })
    }

    /// Convert the integers of the temporary `value`.
    fn from_integer(&mut self, from: Number, to: Number, value: u8) -> Result<u8, LowerError> {
        /// Beyond the largest FP16 value.
        const LARGE: u32 = 1 << 17;
        let register = Operand::Register;
        let source = register(value);
        match (from, to) {
            (Number::Signed(16) | Number::Unsigned(16), _) => {
                let signed = from == Number::Signed(16);
                let extend = vex(2, 1, if signed { 0x23 } else { 0x33 });
                self.op(extend, true, value, 0, source, None);
            }
            (Number::Signed(32), Number::F16) => {
                let (smaller, larger) = (vex(2, 1, 0x39), vex(2, 1, 0x3D));
                let lowest = dwords(LARGE.wrapping_neg());
                self.op(smaller, true, value, value, dwords(LARGE), None);
                self.op(larger, true, value, value, lowest, None);
            }
            (Number::Unsigned(32), Number::F16) => {
                self.op(vex(2, 1, 0x3B), true, value, value, dwords(LARGE), None);
            }
            (Number::Unsigned(32), _) => {
                self.op(vex(2, 1, 0x35), true, value, 0, source, None); // vpmovzxdq
                self.op(VPOR, true, value, value, qwords(TWO_52), None);
                self.op(DOUBLE.insn(0x5C), true, value, value, qwords(TWO_52), None);
                // Zero is negative when the difference rounds down.
                self.op(VPAND, true, value, value, qwords(u64::MAX >> 1), None);
                if to == Number::F32 {
                    self.op(VCVTPD2PS, true, value, 0, source, None);
                }
                return Ok(value);
            }
            (_, Number::F16) => {
                self.limit_quadwords(value, from == Number::Signed(64))?;
                self.low_dwords(value)?;
            }
            _ => return self.from_quadword(from == Number::Signed(64), to, value),
        }
        // The integers have at most 18 bits, which FP32 represents.
        self.op(VCVTDQ2PS, true, value, 0, source, None);
        self.op(VCVTPS2PH, true, value, 0, source, Some(BY_MXCSR));
        Ok(value)
    }

    /// Replace quadwords of large magnitude by one that is beyond the FP16
    /// range.
    fn limit_quadwords(&mut self, value: u8, signed: bool) -> Result<(), LowerError> {
        const LARGE: u64 = 1 << 17;
        let register = Operand::Register;
        self.scoped(|split| {
            let (small, limit) = (split.temporary()?, split.temporary()?);
            split.op(VMOVDQU_LOAD, true, limit, 0, qwords(LARGE), None);
            let mut bits = 17;
            let mut tested = value;
            if signed {
                // Test for the range from -2^17 to 2^17 - 1.
                split.op(VPADDQ, true, small, limit, register(value), None);
                (tested, bits) = (small, 18);
            }
            let shift = vex(1, 1, 0x73); // vpsrlq
            split.op(shift, true, 2, small, register(tested), Some(bits));
            split.op(compare_equal(8), true, small, small, qwords(0), None);
            if signed {
                // The complement of the limit for a negative value.
                split.scoped(|split| {
                    let negative = split.temporary()?;
                    let insn = vex(2, 1, 0x37); // vpcmpgtq
                    let zero = negative;
                    split.op(VPXOR, true, zero, zero, register(zero), None);
                    split.op(insn, true, negative, zero, register(value), None);
                    split.op(VPXOR, true, limit, limit, register(negative), None);
                    Ok(())
                })?;
            }
            let kept = register(value);
            let selection = Some(Self::field(small));
            split.op(VPBLENDVB, true, value, limit, kept, selection);
            Ok(())
        })
    }

    /// Quadwords to FP64 or FP32.
    fn from_quadword(&mut self, signed: bool, to: Number, value: u8) -> Result<u8, LowerError> {
        let register = Operand::Register;
        let (upper, zero) = (self.temporary()?, self.temporary()?);
        let shift = vex(1, 1, 0x73);
        if to == Number::F32 {
            // FP64 represents a value below 2^53. The low 11 bits of a larger one
            // become a sticky bit, which FP32 does not reach either.
            let mut tested = value;
            let mut bits = 53;
            if signed {
                self.op(VPADDQ, true, upper, value, qwords(1 << 53), None);
                (tested, bits) = (upper, 54);
            }
            self.op(shift, true, 2, upper, register(tested), Some(bits)); // vpsrlq
            self.op(compare_equal(8), true, upper, upper, qwords(0), None);
            self.op(VPAND, true, zero, value, qwords(0x7FF), None);
            self.op(compare_equal(8), true, zero, zero, qwords(0), None);
            self.op(VPANDN, true, zero, zero, qwords(0x800), None);
            self.op(VPOR, true, zero, zero, register(value), None);
            self.op(VPAND, true, zero, zero, qwords(!0x7FF), None);
            let small = register(value);
            let selection = Some(Self::field(upper));
            self.op(VPBLENDVB, true, value, zero, small, selection);
        }
        // value = (upper - bias) + lower, where the difference is exact.
        self.op(compare_equal(8), true, zero, value, qwords(0), None);
        self.op(shift, true, 2, upper, register(value), Some(32));
        let mut bias = TWO_84 | 1 << 20; // 2^84 + 2^52
        let mut exponent = TWO_84;
        if signed {
            // The upper half becomes unsigned, with a bias of 2^63.
            exponent |= 1 << 31;
            bias |= 1 << 31;
        }
        self.op(VPXOR, true, upper, upper, qwords(exponent), None);
        self.op(DOUBLE.insn(0x5C), true, upper, upper, qwords(bias), None);
        // The odd dwords come from 2^52.
        let blend = vex(3, 1, 0x02); // vpblendd
        self.op(blend, true, value, value, qwords(TWO_52), Some(0xAA));
        self.op(DOUBLE.insn(0x58), true, value, value, register(upper), None);
        // The sum has a negative zero when it rounds down.
        self.op(VPANDN, true, value, zero, register(value), None);
        if to == Number::F32 {
            self.op(VCVTPD2PS, true, value, 0, register(value), None);
        }
        Ok(value)
    }
}
