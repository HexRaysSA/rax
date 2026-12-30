//! RVV execution over the hart's register files and translated memory.

use rax_model_riscv::vector::VectorUnit;

use crate::cpu::RiscVCpu;
use crate::memory::{Access, DataMemory};

#[cfg(test)]
mod tests;

impl RiscVCpu {
    pub(super) fn with_vector_unit<T>(
        &mut self,
        execute: impl FnOnce(&mut VectorUnit<'_>) -> T,
    ) -> T {
        let translation = self.active_translation(Access::Load);
        let mut memory = DataMemory {
            memory: self.mem.as_mut(),
            translation,
            log: &mut self.access_log,
        };
        let mut unit = VectorUnit {
            xlen: self.cfg.xlen,
            x: &mut self.x,
            f: &mut self.f,
            v: &mut self.v,
            fcsr: self.fcsr,
            vl: self.vl,
            vtype: self.vtype,
            vstart: self.vstart,
            vxrm: self.vxrm,
            vxsat: self.vxsat,
            memory: &mut memory,
        };

        // Faults can commit earlier elements and the restart index.
        let result = execute(&mut unit);
        self.fcsr = unit.fcsr;
        self.vl = unit.vl;
        self.vtype = unit.vtype;
        self.vstart = unit.vstart;
        self.vxrm = unit.vxrm;
        self.vxsat = unit.vxsat;
        result
    }
}
