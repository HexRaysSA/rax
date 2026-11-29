//! SSE2 and AVX packed binary32-to-signed-dword device reads.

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

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct Target {
    index: u8,
    pub(crate) encoding: Encoding,
    truncate: bool,
}

impl Target {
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
        if data.len() != usize::from(self.target.encoding.size()) {
            return Err("packed i32 MMIO reply has the wrong width".into());
        }
        let round = if self.target.truncate {
            3
        } else {
            (self.mxcsr >> 13) & 3
        };
        let mut value = [0; 32];
        let mut status = 0;
        for (single, dword) in data.chunks_exact(4).zip(value.chunks_exact_mut(4)) {
            let (bits, flags) = convert_lane(
                u32::from_le_bytes(single.try_into().unwrap()),
                round,
                self.mxcsr,
            );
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
                encoding: self.target.encoding,
                value,
            }),
            mxcsr: self.mxcsr | status,
            fault,
            length: self.length,
            data_causes: self.data_causes,
        })
    }
}

fn convert_lane(bits: u32, round: u32, mxcsr: u32) -> (u32, u32) {
    let negative = bits >> 31 != 0;
    let absolute = bits & 0x7fff_ffff;
    if absolute >= 0x4f00_0000 {
        // Above this boundary the only signed dword representable in binary32 is -2^31 itself.
        return (INDEFINITE, u32::from(bits != 0xcf00_0000) * INVALID);
    }
    let exponent = absolute >> 23;
    if exponent == 0 && (absolute == 0 || mxcsr & DAZ != 0) {
        return (0, 0);
    }
    let fraction = absolute & 0x007f_ffff;
    let significand = fraction | (u32::from(exponent != 0) << 23);
    let (magnitude, status) = if exponent >= 150 {
        (significand << (exponent - 150), 0)
    } else {
        // The 24-bit significand is strictly below half for shifts of 25 or more.
        let shift = (150 - exponent).min(25);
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
            base + u32::from(increment),
            u32::from(remainder != 0) * PRECISION,
        )
    };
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
    let (vex, truncate) = match instruction.mnemonic.as_str() {
        "cvtps2dq" => (false, false),
        "cvttps2dq" => (false, true),
        "vcvtps2dq" => (true, false),
        "vcvttps2dq" => (true, true),
        _ => return Ok(None),
    };
    let [destination, source] = instruction.operands.as_slice() else {
        return Err("wrong operands for packed i32 MMIO".into());
    };
    let encoding = if !vex {
        Encoding::Legacy
    } else if destination.width_bits == 256 {
        Encoding::Vex256
    } else {
        Encoding::Vex128
    };
    let size = encoding.size();
    let width = u32::from(size) * 8;
    let index =
        register(destination, width, false, true).ok_or("invalid packed i32 destination")?;
    let target = Target {
        index,
        encoding,
        truncate,
    };
    if !read
        || !target.valid(context.code_bits)
        || !instruction.operands_complete
        || instruction.flow != Flow::Next
        || source.kind != OperandKind::Memory
        || source.width_bits != width
        || !source.read
        || source.write
        || source.conditional
    {
        return Err("packed i32 MMIO requires a complete device read operand".into());
    }
    if !vex && record.linear & 15 != 0 {
        return Err("misaligned legacy packed i32 MMIO input".into());
    }
    validate_memory(context, memory, record, source, size)?;
    Ok(Some(Plan {
        physical: record.physical,
        linear: record.linear,
        length: u64::from(instruction.size),
        action: Action::PackedI32(target),
    }))
}
