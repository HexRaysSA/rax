//! SSE2 and AVX packed floating-point conversions with a device source.

use super::vector_logic::{Encoding, read_element, register};
use super::{
    Action, Context, Effect, ExitRecord, PhysicalMemory, Plan, SimdFpWrite, validate_memory,
};
use crate::isa::x86_64::instruction_metadata::{Flow, Instruction, OperandKind};
use crate::smir::SmirInterpreter;
use serde::{Deserialize, Serialize};

const INVALID: u32 = 1;
const DENORMAL: u32 = 1 << 1;
const PRECISION: u32 = 1 << 5;
const DAZ: u32 = 1 << 6;
const INDEFINITE: u32 = 0x8000_0000;

// Append-only wire order. The first three discriminants also match the original Encoding field.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum Format {
    SingleLegacy,
    SingleVex128,
    SingleVex256,
    DoubleLegacy,
    DoubleVex128,
    DoubleVex256,
    WidenLegacy,
    WidenVex128,
    WidenVex256,
    NarrowLegacy,
    NarrowVex128,
    NarrowVex256,
    I32ToSingleLegacy,
    I32ToSingleVex128,
    I32ToSingleVex256,
    I32ToDoubleLegacy,
    I32ToDoubleVex128,
    I32ToDoubleVex256,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Conversion {
    ToI32,
    Precision { widen: bool },
    FromI32 { double: bool },
}

impl Format {
    fn encoding(self) -> Encoding {
        match self {
            Self::SingleLegacy
            | Self::DoubleLegacy
            | Self::WidenLegacy
            | Self::NarrowLegacy
            | Self::I32ToSingleLegacy
            | Self::I32ToDoubleLegacy => Encoding::Legacy,
            Self::SingleVex256
            | Self::WidenVex256
            | Self::I32ToSingleVex256
            | Self::I32ToDoubleVex256 => Encoding::Vex256,
            _ => Encoding::Vex128,
        }
    }

    fn lane_size(self) -> usize {
        match self {
            Self::SingleLegacy
            | Self::SingleVex128
            | Self::SingleVex256
            | Self::WidenLegacy
            | Self::WidenVex128
            | Self::WidenVex256
            | Self::I32ToSingleLegacy
            | Self::I32ToSingleVex128
            | Self::I32ToSingleVex256
            | Self::I32ToDoubleLegacy
            | Self::I32ToDoubleVex128
            | Self::I32ToDoubleVex256 => 4,
            _ => 8,
        }
    }

    fn conversion(self) -> Conversion {
        match self {
            Self::WidenLegacy | Self::WidenVex128 | Self::WidenVex256 => {
                Conversion::Precision { widen: true }
            }
            Self::NarrowLegacy | Self::NarrowVex128 | Self::NarrowVex256 => {
                Conversion::Precision { widen: false }
            }
            Self::I32ToSingleLegacy | Self::I32ToSingleVex128 | Self::I32ToSingleVex256 => {
                Conversion::FromI32 { double: false }
            }
            Self::I32ToDoubleLegacy | Self::I32ToDoubleVex128 | Self::I32ToDoubleVex256 => {
                Conversion::FromI32 { double: true }
            }
            _ => Conversion::ToI32,
        }
    }

    fn memory_size(self) -> u8 {
        match self {
            Self::WidenLegacy
            | Self::WidenVex128
            | Self::I32ToDoubleLegacy
            | Self::I32ToDoubleVex128 => 8,
            Self::SingleVex256
            | Self::DoubleVex256
            | Self::NarrowVex256
            | Self::I32ToSingleVex256 => 32,
            _ => 16,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct Target {
    index: u8,
    format: Format,
    truncate: bool,
}

impl Target {
    pub(crate) fn encoding(self) -> Encoding {
        self.format.encoding()
    }

    pub(crate) fn memory_size(self) -> u8 {
        self.format.memory_size()
    }

    fn valid(self, code: u32) -> bool {
        self.index < if code == 64 { 16 } else { 8 }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Input {
    pub(crate) target: Target,
    pub(crate) length: u64,
    pub(crate) mxcsr: u32,
    pub(crate) osxmmexcpt: bool,
    pub(crate) data_causes: u64,
}

impl Input {
    pub(super) fn validate(&self) -> Result<(), String> {
        let format = self.target.format;
        let min_len = if matches!(format, Format::WidenLegacy | Format::I32ToSingleLegacy) {
            3
        } else {
            4
        };
        if !self.target.valid(64)
            || !(min_len..=15).contains(&self.length)
            || (format.conversion() != Conversion::ToI32 && self.target.truncate)
            || self.mxcsr & !0xffff != 0
        {
            return Err("invalid packed conversion MMIO input descriptor".into());
        }
        super::validate_data_breakpoints(self.data_causes)
    }

    pub(crate) fn matches_cpu(
        &self,
        code: u32,
        mxcsr: u32,
        cr4: u64,
        reply: Option<&[u8]>,
    ) -> bool {
        self.target.valid(code)
            && self.osxmmexcpt == super::osxmmexcpt(cr4)
            && (mxcsr == self.mxcsr
                || reply.is_some_and(|data| {
                    self.convert(data)
                        .is_ok_and(|(_, status)| mxcsr == self.mxcsr | status)
                }))
    }

    fn convert(&self, data: &[u8]) -> Result<([u8; 32], u32), String> {
        if data.len() != usize::from(self.target.memory_size()) {
            return Err("packed conversion MMIO reply has the wrong width".into());
        }
        let (value, mut status) = match self.target.format.conversion() {
            Conversion::ToI32 => self.convert_i32(data),
            Conversion::Precision { widen } => self.convert_fp(data, widen, |bits| {
                SmirInterpreter::x86_fp32_fp64_conversion(bits, widen, self.mxcsr)
            }),
            Conversion::FromI32 { double } => {
                self.convert_fp(data, double, |bits| {
                    // Binary64 exactly represents every signed dword. Rounding
                    // from that exact value to binary32 uses the issuing MXCSR.
                    let exact = f64::from(bits as i32).to_bits();
                    if double {
                        (exact, 0)
                    } else {
                        SmirInterpreter::x86_fp32_fp64_conversion(exact, false, self.mxcsr)
                    }
                })
            }
        };
        // An unmasked pre-computation exception stops the post-computation stage.
        let pre = status & (INVALID | DENORMAL);
        if pre & !(self.mxcsr >> 7) != 0 {
            status = pre;
        }
        Ok((value, status))
    }

    fn convert_fp(
        &self,
        data: &[u8],
        double: bool,
        lane: impl Fn(u64) -> (u64, u32),
    ) -> ([u8; 32], u32) {
        let mut value = [0; 32];
        let mut status = 0;
        let output_width = if double { 8 } else { 4 };
        for (source, dest) in data
            .chunks_exact(self.target.format.lane_size())
            .zip(value.chunks_exact_mut(output_width))
        {
            let (bits, flags) = lane(read_element(source));
            dest.copy_from_slice(&bits.to_le_bytes()[..output_width]);
            status |= flags;
        }
        (value, status)
    }

    fn convert_i32(&self, data: &[u8]) -> ([u8; 32], u32) {
        let round = if self.target.truncate {
            3
        } else {
            (self.mxcsr >> 13) & 3
        };
        let mut value = [0; 32];
        let mut status = 0;
        for (lane, dword) in data
            .chunks_exact(self.target.format.lane_size())
            .zip(value.chunks_exact_mut(4))
        {
            let (bits, flags) = if let Ok(single) = <[u8; 4]>::try_from(lane) {
                let bits = u32::from_le_bytes(single);
                convert_lane::<23, 127>(
                    bits >> 31 != 0,
                    u64::from(bits & 0x7fff_ffff),
                    round,
                    self.mxcsr,
                )
            } else {
                let bits = u64::from_le_bytes(lane.try_into().unwrap());
                convert_lane::<52, 1023>(
                    bits >> 63 != 0,
                    bits & 0x7fff_ffff_ffff_ffff,
                    round,
                    self.mxcsr,
                )
            };
            dword.copy_from_slice(&bits.to_le_bytes());
            status |= flags;
        }
        (value, status)
    }

    pub(super) fn effect(&self, data: &[u8]) -> Result<Effect, String> {
        let (value, status) = self.convert(data)?;
        let fault = super::simd_fp_fault(status, self.mxcsr, self.osxmmexcpt);
        Ok(Effect::SimdFp {
            gpr: None,
            vector: fault.is_none().then_some(SimdFpWrite {
                index: self.target.index,
                encoding: self.target.encoding(),
                value,
            }),
            mxcsr: self.mxcsr | status,
            fault,
            length: self.length,
            data_causes: self.data_causes,
        })
    }
}

fn convert_lane<const FRACTION_BITS: u32, const EXPONENT_BIAS: u32>(
    negative: bool,
    absolute: u64,
    round: u32,
    mxcsr: u32,
) -> (u32, u32) {
    let exponent = (absolute >> FRACTION_BITS) as u32;
    if exponent > EXPONENT_BIAS + 31 {
        // Values of magnitude at least 2^32, infinity, and NaN are invalid in every mode.
        return (INDEFINITE, INVALID);
    }
    if exponent == 0 && (absolute == 0 || mxcsr & DAZ != 0) {
        return (0, 0);
    }
    let fraction = absolute & ((1 << FRACTION_BITS) - 1);
    let significand = fraction | (u64::from(exponent != 0) << FRACTION_BITS);
    let integral_scale = EXPONENT_BIAS + FRACTION_BITS;
    let (magnitude, status) = if exponent >= integral_scale {
        (significand << (exponent - integral_scale), 0)
    } else {
        // For larger shifts every nonzero significand is strictly between zero and half.
        let shift = (integral_scale - exponent).min(FRACTION_BITS + 2);
        let base = significand >> shift;
        let remainder = significand & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        let increment = remainder != 0
            && match round {
                0 => remainder > half || (remainder == half && base & 1 != 0),
                1 => negative,
                2 => !negative,
                _ => false,
            };
        (
            base + u64::from(increment),
            u32::from(remainder != 0) * PRECISION,
        )
    };
    // Close binary64 values can round back into range. Invalid lanes do not raise precision.
    if magnitude > i32::MAX as u64 + u64::from(negative) {
        return (INDEFINITE, INVALID);
    }
    let magnitude = magnitude as u32;
    let result = if negative {
        magnitude.wrapping_neg()
    } else {
        magnitude
    };
    (result, status)
}

pub(super) fn prepare<M: PhysicalMemory>(
    context: &Context,
    memory: &mut M,
    record: ExitRecord,
    instruction: &Instruction,
    read: bool,
) -> Result<Option<Plan>, String> {
    use Format::*;
    let (formats, truncate): (&[Format], bool) = match instruction.mnemonic.as_str() {
        "cvtps2dq" => (&[SingleLegacy], false),
        "cvttps2dq" => (&[SingleLegacy], true),
        "vcvtps2dq" => (&[SingleVex128, SingleVex256], false),
        "vcvttps2dq" => (&[SingleVex128, SingleVex256], true),
        "cvtpd2dq" => (&[DoubleLegacy], false),
        "cvttpd2dq" => (&[DoubleLegacy], true),
        "vcvtpd2dq" => (&[DoubleVex128, DoubleVex256], false),
        "vcvttpd2dq" => (&[DoubleVex128, DoubleVex256], true),
        "cvtps2pd" => (&[WidenLegacy], false),
        "vcvtps2pd" => (&[WidenVex128, WidenVex256], false),
        "cvtpd2ps" => (&[NarrowLegacy], false),
        "vcvtpd2ps" => (&[NarrowVex128, NarrowVex256], false),
        "cvtdq2ps" => (&[I32ToSingleLegacy], false),
        "vcvtdq2ps" => (&[I32ToSingleVex128, I32ToSingleVex256], false),
        "cvtdq2pd" => (&[I32ToDoubleLegacy], false),
        "vcvtdq2pd" => (&[I32ToDoubleVex128, I32ToDoubleVex256], false),
        _ => return Ok(None),
    };
    let [destination, source] = instruction.operands.as_slice() else {
        return Err("wrong operands for packed conversion MMIO".into());
    };
    let format = formats
        .iter()
        .copied()
        .find(|format| u32::from(format.memory_size()) * 8 == source.width_bits)
        .ok_or("invalid packed conversion source width")?;
    let width = u32::from(format.encoding().size()) * 8;
    let index =
        register(destination, width, false, true).ok_or("invalid packed conversion destination")?;
    let target = Target {
        index,
        format,
        truncate,
    };
    if !read
        || !target.valid(context.code_bits)
        || !instruction.operands_complete
        || instruction.flow != Flow::Next
        || source.kind != OperandKind::Memory
        || !source.read
        || source.write
        || source.conditional
    {
        return Err("packed conversion MMIO requires a complete device read operand".into());
    }
    if target.encoding() == Encoding::Legacy
        && target.memory_size() == 16
        && record.linear & 15 != 0
    {
        return Err("misaligned legacy packed conversion MMIO input".into());
    }
    validate_memory(context, memory, record, source, target.memory_size())?;
    Ok(Some(Plan {
        physical: record.physical,
        linear: record.linear,
        length: u64::from(instruction.size),
        action: Action::PackedConvert(target),
    }))
}
