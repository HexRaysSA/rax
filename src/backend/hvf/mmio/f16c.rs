//! F16C device operands use the same packed conversions as the x86 emulator.
use super::vector_logic::Encoding;
use super::{
    Action, Context, Effect, ExitRecord, PhysicalMemory, Plan, SimdFpWrite, validate_memory,
};
use crate::isa::x86_64::instruction_metadata::{Flow, Instruction, OperandKind};
use serde::{Deserialize, Serialize};

#[path = "../../../isa/x86_64/execute/f16c.rs"]
mod convert;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Vector {
    pub(crate) index: u8,
    pub(crate) wide: bool,
}

impl Vector {
    pub(crate) fn size(self) -> u8 {
        if self.wide { 32 } else { 16 }
    }

    pub(crate) fn memory_size(self) -> u8 {
        self.size() / 2
    }

    pub(crate) fn valid(self, code: u32) -> bool {
        self.index < if code == 64 { 16 } else { 8 }
    }

    pub(crate) fn read<E>(
        self,
        read_xmm: impl FnOnce(u8) -> Result<[u8; 16], E>,
        read_ymm: impl FnOnce(u8) -> Result<[u8; 32], E>,
    ) -> Result<[u8; 32], E> {
        if self.wide {
            read_ymm(self.index)
        } else {
            let mut value = [0; 32];
            value[..16].copy_from_slice(&read_xmm(self.index)?);
            Ok(value)
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Input {
    pub(crate) target: Vector,
    pub(crate) length: u64,
    pub(crate) mxcsr: u32,
    pub(crate) osxmmexcpt: bool,
    pub(crate) data_causes: u64,
}

impl Input {
    pub(super) fn validate(&self) -> Result<(), String> {
        if !self.target.valid(64) || !(5..=15).contains(&self.length) || self.mxcsr & !0xffff != 0 {
            return Err("invalid HVF F16C input descriptor".into());
        }
        super::validate_data_breakpoints(self.data_causes)
    }

    pub(super) fn effect(&self, data: &[u8]) -> Result<Effect, String> {
        if data.len() != usize::from(self.target.memory_size()) {
            return Err("HVF F16C input has the wrong width".into());
        }
        let mut value = [0; 32];
        let mut status = 0;
        for (half, single) in data.chunks_exact(2).zip(value.chunks_exact_mut(4)) {
            let (bits, faults) = convert::widen(u16::from_le_bytes(half.try_into().unwrap()));
            single.copy_from_slice(&bits.to_le_bytes());
            status |= faults;
        }
        let fault = super::simd_fp_fault(status, self.mxcsr, self.osxmmexcpt);
        Ok(Effect::SimdFp {
            gpr: None,
            vector: fault.is_none().then_some(SimdFpWrite {
                index: self.target.index,
                encoding: if self.target.wide {
                    Encoding::Vex256
                } else {
                    Encoding::Vex128
                },
                value,
            }),
            mxcsr: self.mxcsr | status,
            fault,
            length: self.length,
            data_causes: self.data_causes,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Store {
    pub(crate) source: Vector,
    pub(crate) control: u8,
}

impl Store {
    pub(crate) fn convert(self, bytes: &[u8; 32], mxcsr: u32) -> (Vec<u8>, u32) {
        let rounding = convert::rounding(self.control, mxcsr);
        let mut data = Vec::with_capacity(usize::from(self.source.memory_size()));
        let mut status = 0;
        for single in bytes[..usize::from(self.source.size())].chunks_exact(4) {
            let converted = convert::narrow(
                u32::from_le_bytes(single.try_into().unwrap()),
                rounding,
                mxcsr,
            );
            data.extend_from_slice(&converted.bits.to_le_bytes());
            status |= converted.status;
        }
        (data, status)
    }
}

pub(super) fn prepare<M: PhysicalMemory>(
    context: &Context,
    memory: &mut M,
    record: ExitRecord,
    instruction: &Instruction,
    read: bool,
) -> Result<Option<Plan>, String> {
    let (vector, operand, control) = match (
        instruction.mnemonic.as_str(),
        instruction.operands.as_slice(),
    ) {
        ("vcvtph2ps", [vector, operand]) if read => (vector, operand, None),
        ("vcvtps2ph", [operand, vector, control]) if !read => (
            vector,
            operand,
            Some(super::vector_logic::byte_control(
                control,
                "invalid F16C rounding control",
            )?),
        ),
        ("vcvtph2ps" | "vcvtps2ph", _) => {
            return Err("wrong F16C MMIO direction or operands".into());
        }
        _ => return Ok(None),
    };
    let wide = vector.width_bits == 256;
    let index = super::vector_logic::register(vector, if wide { 256 } else { 128 }, !read, read)
        .ok_or("invalid F16C vector register")?;
    let target = Vector { index, wide };
    let size = target.memory_size();
    if !instruction.operands_complete
        || instruction.flow != Flow::Next
        || !target.valid(context.code_bits)
        || operand.kind != OperandKind::Memory
        || operand.width_bits != u32::from(size) * 8
        || operand.read != read
        || operand.write == read
        || operand.conditional
    {
        return Err("invalid F16C MMIO operand effects".into());
    }
    validate_memory(context, memory, record, operand, size)?;
    Ok(Some(Plan {
        physical: record.physical,
        linear: record.linear,
        length: u64::from(instruction.size),
        action: match control {
            None => Action::F16cRead(target),
            Some(control) => Action::F16cWrite(Store {
                source: target,
                control,
            }),
        },
    }))
}
