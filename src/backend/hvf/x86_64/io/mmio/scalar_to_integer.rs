//! Legacy SSE and VEX scalar conversions from an MMIO float to a GPR.
use super::vector_logic::read_element;
use super::{
    Action, Context, Effect, ExitRecord, PhysicalMemory, Plan, RegisterPart, validate_memory,
};
use crate::isa::x86_64::instruction_metadata::{Flow, Instruction, OperandKind};
use crate::smir::SmirInterpreter;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct Target {
    destination: RegisterPart,
    original: u64,
    pub(crate) vex: bool,
    double: bool,
    truncate: bool,
}

impl Target {
    pub(crate) fn memory_size(self) -> u8 {
        4 << u8::from(self.double)
    }

    fn valid(self, code: u32) -> bool {
        self.destination.valid()
            && matches!(self.destination.bits, 32 | 64)
            && (code == 64 || self.destination.bits == 32 && self.destination.index < 8)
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
        let min_length = 4 + u64::from(self.target.destination.bits == 64);
        if !self.target.valid(64)
            || !(min_length..=15).contains(&self.length)
            || self.mxcsr & !0xffff != 0
        {
            return Err("invalid scalar FP-to-integer MMIO input descriptor".into());
        }
        super::validate_data_breakpoints(self.data_causes)
    }

    pub(crate) fn matches_cpu(
        &self,
        code: u32,
        mxcsr: u32,
        cr4: u64,
        registers: &[u64; 16],
        reply: Option<&[u8]>,
    ) -> bool {
        if !self.target.valid(code) || self.osxmmexcpt != super::osxmmexcpt(cr4) {
            return false;
        }
        let original = self.target.original;
        let current = registers[self.target.destination.index];
        if current == original && mxcsr == self.mxcsr {
            return true;
        }
        // A failed host write, debug publish or RIP update can retain a reply
        // and part of the completion. The GPR is published after MXCSR only.
        reply
            .and_then(|data| self.convert(data).ok())
            .is_some_and(|(value, status)| {
                mxcsr == self.mxcsr | status
                    && (current == original || self.fault(status).is_none() && current == value)
            })
    }

    fn convert(&self, data: &[u8]) -> Result<(u64, u32), String> {
        let target = self.target;
        if data.len() != usize::from(target.memory_size()) {
            return Err("scalar FP-to-integer MMIO reply has the wrong width".into());
        }
        let (value, status) = SmirInterpreter::x86_fp_to_signed_integer(
            read_element(data),
            target.double,
            target.destination.bits == 64,
            target.truncate,
            self.mxcsr,
        );
        Ok((target.destination.merge(target.original, value), status))
    }

    fn fault(&self, status: u32) -> Option<u8> {
        super::simd_fp_fault(status, self.mxcsr, self.osxmmexcpt)
    }

    pub(super) fn effect(&self, data: &[u8]) -> Result<Effect, String> {
        let (value, status) = self.convert(data)?;
        let fault = self.fault(status);
        Ok(Effect::SimdFp {
            vector: None,
            gpr: fault
                .is_none()
                .then_some((self.target.destination.index, value)),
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
    let (double, truncate) = match kind {
        "cvtss2si" => (false, false),
        "cvttss2si" => (false, true),
        "cvtsd2si" => (true, false),
        "cvttsd2si" => (true, true),
        _ => return Ok(None),
    };
    let [dst, source] = instruction.operands.as_slice() else {
        return Err("wrong operands for scalar FP-to-integer MMIO".into());
    };
    let destination = RegisterPart::parse(&dst.reg).ok_or("invalid scalar conversion GPR")?;
    let target = Target {
        destination,
        original: context.registers[destination.index],
        vex: name != kind,
        double,
        truncate,
    };
    let size = target.memory_size();
    if !read
        || !target.valid(context.code_bits)
        || !instruction.operands_complete
        || instruction.flow != Flow::Next
        || dst.kind != OperandKind::Register
        || dst.width_bits != destination.bits
        || dst.read
        || !dst.write
        || dst.conditional
        || source.kind != OperandKind::Memory
        || source.width_bits != u32::from(size) * 8
        || !source.read
        || source.write
        || source.conditional
    {
        return Err("scalar FP-to-integer MMIO requires a complete device read operand".into());
    }
    validate_memory(context, memory, record, source, size)?;
    Ok(Some(Plan {
        physical: record.physical,
        linear: record.linear,
        length: u64::from(instruction.size),
        action: Action::FpToInteger(target),
    }))
}
