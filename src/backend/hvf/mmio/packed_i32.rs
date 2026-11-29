//! SSE2 and AVX packed floating-point-to-signed-dword device reads.

use super::vector_logic::{Encoding, register};
use super::{
    Action, Context, Effect, ExitRecord, PhysicalMemory, Plan, SimdFpWrite, validate_memory,
};
use crate::isa::x86_64::instruction_metadata::{Flow, Instruction, OperandKind};
use serde::{Deserialize, Serialize};

const INVALID: u32 = 1;
const PRECISION: u32 = 1 << 5;
const DAZ: u32 = 1 << 6;
const INVALID_MASK: u32 = 1 << 7;
const INDEFINITE: u32 = 0x8000_0000;

// The first three discriminants match the original serialized Encoding field.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum Format {
    SingleLegacy,
    SingleVex128,
    SingleVex256,
    DoubleLegacy,
    DoubleVex128,
    DoubleVex256,
}

impl Format {
    fn encoding(self) -> Encoding {
        match self {
            Self::SingleLegacy | Self::DoubleLegacy => Encoding::Legacy,
            Self::SingleVex256 => Encoding::Vex256,
            Self::SingleVex128 | Self::DoubleVex128 | Self::DoubleVex256 => Encoding::Vex128,
        }
    }

    fn lane_size(self) -> usize {
        match self {
            Self::SingleLegacy | Self::SingleVex128 | Self::SingleVex256 => 4,
            Self::DoubleLegacy | Self::DoubleVex128 | Self::DoubleVex256 => 8,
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
        match self.format {
            Format::SingleVex256 | Format::DoubleVex256 => 32,
            _ => 16,
        }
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
        if !self.target.valid(64) || !(4..=15).contains(&self.length) || self.mxcsr & !0xffff != 0 {
            return Err("invalid packed i32 MMIO input descriptor".into());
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
            return Err("packed i32 MMIO reply has the wrong width".into());
        }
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
        // An unmasked pre-computation exception stops the precision stage for the pack.
        if status & INVALID != 0 && self.mxcsr & INVALID_MASK == 0 {
            status = INVALID;
        }
        Ok((value, status))
    }

    pub(super) fn effect(&self, data: &[u8]) -> Result<Effect, String> {
        let (value, status) = self.convert(data)?;
        let fault = super::simd_fp_fault(status, self.mxcsr, self.osxmmexcpt);
        Ok(Effect::SimdFp {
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
    let (double, vex, truncate) = match instruction.mnemonic.as_str() {
        "cvtps2dq" => (false, false, false),
        "cvttps2dq" => (false, false, true),
        "vcvtps2dq" => (false, true, false),
        "vcvttps2dq" => (false, true, true),
        "cvtpd2dq" => (true, false, false),
        "cvttpd2dq" => (true, false, true),
        "vcvtpd2dq" => (true, true, false),
        "vcvttpd2dq" => (true, true, true),
        _ => return Ok(None),
    };
    let [destination, source] = instruction.operands.as_slice() else {
        return Err("wrong operands for packed i32 MMIO".into());
    };
    let format = match (double, vex, source.width_bits) {
        (false, false, 128) => Format::SingleLegacy,
        (false, true, 128) => Format::SingleVex128,
        (false, true, 256) => Format::SingleVex256,
        (true, false, 128) => Format::DoubleLegacy,
        (true, true, 128) => Format::DoubleVex128,
        (true, true, 256) => Format::DoubleVex256,
        _ => return Err("invalid packed i32 source width".into()),
    };
    let width = u32::from(format.encoding().size()) * 8;
    let index =
        register(destination, width, false, true).ok_or("invalid packed i32 destination")?;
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
        return Err("packed i32 MMIO requires a complete device read operand".into());
    }
    if !vex && record.linear & 15 != 0 {
        return Err("misaligned legacy packed i32 MMIO input".into());
    }
    validate_memory(context, memory, record, source, target.memory_size())?;
    Ok(Some(Plan {
        physical: record.physical,
        linear: record.linear,
        length: u64::from(instruction.size),
        action: Action::PackedI32(target),
    }))
}
