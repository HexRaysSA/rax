//! Legacy SSE and VEX scalar conversions with an MMIO source and XMM result.
use super::vector_logic::{Encoding, read_element, register};
use super::{
    Action, Context, Effect, ExitRecord, PhysicalMemory, Plan, SimdFpWrite, validate_memory,
};
use crate::isa::x86_64::instruction_metadata::{Flow, Instruction, OperandKind};
use crate::smir::SmirInterpreter;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum Conversion {
    Integer { qword: bool, double: bool },
    Precision { widen: bool },
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct Target {
    index: u8,
    merge: Option<u8>,
    conversion: Conversion,
}

impl Target {
    pub(crate) fn vex(self) -> bool {
        self.merge.is_some()
    }

    pub(crate) fn source_register(self) -> u8 {
        self.merge.unwrap_or(self.index)
    }

    pub(crate) fn memory_size(self) -> u8 {
        match self.conversion {
            Conversion::Integer { qword, .. } => 4 << u8::from(qword),
            Conversion::Precision { widen } => 4 << u8::from(!widen),
        }
    }

    fn result_size(self) -> usize {
        let double = match self.conversion {
            Conversion::Integer { double, .. } => double,
            Conversion::Precision { widen } => widen,
        };
        4 << usize::from(double)
    }

    fn valid(self, code: u32) -> bool {
        let count = if code == 64 { 16 } else { 8 };
        self.index < count
            && self.source_register() < count
            && (code == 64 || !matches!(self.conversion, Conversion::Integer { qword: true, .. }))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Input {
    pub(crate) target: Target,
    pub(crate) length: u64,
    pub(crate) mxcsr: u32,
    pub(crate) osxmmexcpt: bool,
    pub(crate) data_causes: u64,
    pub(crate) merge_value: [u8; 16],
}

impl Input {
    pub(super) fn validate(&self) -> Result<(), String> {
        let qword = matches!(
            self.target.conversion,
            Conversion::Integer { qword: true, .. }
        );
        if !self.target.valid(64)
            || !(4 + u64::from(qword)..=15).contains(&self.length)
            || self.mxcsr & !0xffff != 0
        {
            return Err("invalid scalar conversion MMIO input descriptor".into());
        }
        super::validate_data_breakpoints(self.data_causes)
    }

    pub(crate) fn matches_cpu(
        &self,
        code: u32,
        mxcsr: u32,
        cr4: u64,
        merge: &[u8; 16],
        reply: Option<&[u8]>,
    ) -> bool {
        let start = self.target.result_size();
        self.target.valid(code)
            && merge[start..] == self.merge_value[start..]
            && self.osxmmexcpt == super::osxmmexcpt(cr4)
            && (mxcsr == self.mxcsr
                || reply.is_some_and(|data| {
                    self.convert(data)
                        .is_ok_and(|(_, status)| mxcsr == self.mxcsr | status)
                }))
    }

    fn convert(&self, data: &[u8]) -> Result<(u64, u32), String> {
        if data.len() != usize::from(self.target.memory_size()) {
            return Err("scalar conversion MMIO reply has the wrong width".into());
        }
        let source = read_element(data);
        Ok(match self.target.conversion {
            Conversion::Integer { qword, double } => {
                let signed = if qword {
                    source as i64
                } else {
                    i64::from(source as i32)
                };
                SmirInterpreter::x86_signed_integer_to_fp(signed, double, self.mxcsr)
            }
            Conversion::Precision { widen } => {
                let (bits, status) =
                    SmirInterpreter::x86_fp32_fp64_conversion(source, widen, self.mxcsr);
                // Invalid and denormal precede the computation stage.
                let pre = status & 3;
                let status = if pre & !(self.mxcsr >> 7) == 0 {
                    status
                } else {
                    pre
                };
                (bits, status)
            }
        })
    }

    pub(super) fn effect(&self, data: &[u8]) -> Result<Effect, String> {
        let (bits, status) = self.convert(data)?;
        let fault = super::simd_fp_fault(status, self.mxcsr, self.osxmmexcpt);
        let vector = fault.is_none().then(|| {
            let mut value = [0; 32];
            let size = self.target.result_size();
            value[..size].copy_from_slice(&bits.to_le_bytes()[..size]);
            value[size..16].copy_from_slice(&self.merge_value[size..]);
            SimdFpWrite {
                index: self.target.index,
                encoding: if self.target.vex() {
                    Encoding::Vex128
                } else {
                    Encoding::Legacy
                },
                value,
            }
        });
        Ok(Effect::SimdFp {
            gpr: None,
            vector,
            mxcsr: self.mxcsr | status,
            fault,
            length: self.length,
            data_causes: self.data_causes,
        })
    }
}

pub(super) fn prepare<M: PhysicalMemory>(
    context: &Context,
    memory: &mut M,
    record: ExitRecord,
    instruction: &Instruction,
    read: bool,
) -> Result<Option<Plan>, String> {
    let name = instruction.mnemonic.as_str();
    let kind = name.strip_prefix('v').unwrap_or(name);
    if !matches!(kind, "cvtsi2ss" | "cvtsi2sd" | "cvtss2sd" | "cvtsd2ss") {
        return Ok(None);
    }
    let (dst, merge, source) = match instruction.operands.as_slice() {
        [dst, source] if name == kind => (dst, None, source),
        [dst, merge, source] if name != kind => (
            dst,
            Some(
                register(merge, 128, true, false)
                    .ok_or("invalid scalar conversion merge register")?,
            ),
            source,
        ),
        _ => return Err("wrong operands for scalar conversion MMIO".into()),
    };
    let index =
        register(dst, 128, merge.is_none(), true).ok_or("invalid scalar conversion destination")?;
    let conversion = match kind {
        "cvtsi2ss" | "cvtsi2sd" => Conversion::Integer {
            qword: source.width_bits == 64,
            double: kind == "cvtsi2sd",
        },
        _ => Conversion::Precision {
            widen: kind == "cvtss2sd",
        },
    };
    let target = Target {
        index,
        merge,
        conversion,
    };
    let size = target.memory_size();
    if !read
        || !target.valid(context.code_bits)
        || !instruction.operands_complete
        || instruction.flow != Flow::Next
        || source.kind != OperandKind::Memory
        || source.width_bits != u32::from(size) * 8
        || !source.read
        || source.write
        || source.conditional
    {
        return Err("scalar conversion MMIO requires a complete device read operand".into());
    }
    validate_memory(context, memory, record, source, size)?;
    Ok(Some(Plan {
        physical: record.physical,
        linear: record.linear,
        length: u64::from(instruction.size),
        action: Action::ScalarConvert(target),
    }))
}
