//! Complete represented core/controller state, excluding memory and host debug controls.
use super::*;
use crate::cortex_m::execute::Snapshot;
use rax_core::error::{Error, Result};
use serde::{Deserialize, Serialize};

// Bound decoded queue storage as well as the outer 16 MiB wire record.
const MAX_PENDING: usize = 262_144;
const _: () = assert!(std::mem::size_of::<ArmException>() <= 64);
fn pending<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Vec<ArmException>, D::Error> {
    rax_core::checkpoint_serde::vector::<ArmException, D, MAX_PENDING>(d)
}

#[derive(Clone, Serialize, Deserialize)]
pub struct CoreCheckpoint {
    variant: CortexMVariant,
    registers: Snapshot,
    nvic: Nvic,
    scb: Scb,
    systick: SysTick,
    vfp: Option<VfpState>,
    halted: bool,
    #[serde(deserialize_with = "pending")]
    pending_exceptions: Vec<ArmException>,
    insn_addr: u32,
    it_rewritten: bool,
    features: u64,
    version: ArmVersion,
}

impl CoreCheckpoint {
    pub fn capture(cpu: &CortexMCpu) -> Result<Self> {
        if cpu.pending_exceptions.len() > MAX_PENDING {
            return Err(Error::InvalidConfig(
                "Cortex-M checkpoint pending exceptions exceed budget".into(),
            ));
        }
        let image = Self {
            variant: cpu.variant,
            registers: cpu.snapshot(),
            nvic: cpu.nvic.clone(),
            scb: cpu.scb.clone(),
            systick: cpu.systick.clone(),
            vfp: cpu.vfp.clone(),
            halted: cpu.halted,
            pending_exceptions: cpu.pending_exceptions.clone(),
            // Every instruction sets these before it uses them. Fixed values
            // make the record independent of how the last one was executed.
            insn_addr: cpu.pc,
            it_rewritten: false,
            features: cpu.features.bits(),
            version: cpu.version,
        };
        image.validate(cpu)?;
        Ok(image)
    }
    pub fn validate(&self, target: &CortexMCpu) -> Result<()> {
        if self.variant != target.variant
            || self.features != target.features.bits()
            || self.version != target.version
            || self.vfp.is_some()
            || self.pending_exceptions.len() > MAX_PENDING
        {
            return Err(Error::InvalidConfig(
                "Cortex-M checkpoint model/profile differs or unsupported FPU state".into(),
            ));
        }
        self.registers.validate_checkpoint()?;
        self.nvic.validate_checkpoint(&target.nvic)?;
        self.scb.validate_checkpoint(target.variant)?;
        self.systick.validate_checkpoint(&target.systick)
    }
    /// Only a detached, already admitted core is modified; no register callbacks.
    pub fn install(self, target: &mut CortexMCpu) {
        target.restore(self.registers);
        target.nvic = self.nvic;
        target.scb = self.scb;
        target.systick = self.systick;
        target.vfp = self.vfp;
        target.halted = self.halted;
        target.pending_exceptions = self.pending_exceptions;
        target.insn_addr = self.insn_addr;
        target.it_rewritten = self.it_rewritten;
    }
}

impl CortexMCpu {
    pub fn retain_checkpoint_host_controls(&mut self, target: &Self) {
        self.breakpoints = target.breakpoints.clone();
        self.watchpoints = target.watchpoints.clone();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_model_arm::common::cpu::{ArmCpu, WatchpointKind};

    #[test]
    fn imported_counter_boundary_wraps_without_losing_controller_state() {
        let mut source = CortexMCpu::new_m4(0x4000);
        source.memory_mut().write(0x1000, &[0x00, 0xbf]).unwrap();
        source.set_pc(0x1000);
        source.insn_count = u64::MAX;
        source.cycle_count = u64::MAX;
        // Raw set_sp is an existing API; admission must retain even this value.
        source.set_sp(0x3001);
        let image = CoreCheckpoint::capture(&source).unwrap();
        let mut target = CortexMCpu::new_m4(0x4000);
        target.memory_mut().write(0x1000, &[0x00, 0xbf]).unwrap();
        image.validate(&target).unwrap();
        image.install(&mut target);
        assert_eq!(target.get_sp(), 0x3001);
        target.execute_one().unwrap();
        assert_eq!(target.instruction_count(), 0);
        assert_eq!(target.cycle_count(), Some(0));
    }

    /// A handler can return to Handler mode with a stacked IPSR that names an
    /// exception that is not active. `ExceptionReturn()` (Armv7-M, B1.5.8)
    /// only compares the mode with whether IPSR is zero.
    #[test]
    fn handler_mode_with_an_inactive_exception_is_admitted() {
        use crate::cortex_m::exception::number;
        use crate::cortex_m::system::scb::cfsr;

        const HANDLER: u32 = 0x800;
        let prepare = || {
            let mut cpu = CortexMCpu::new_m4(0x4000);
            for vector in 1..16 {
                cpu.memory_mut().write_u32(4 * vector, HANDLER | 1).unwrap();
            }
            // bx lr
            cpu.memory_mut().write_u16(HANDLER.into(), 0x4770).unwrap();
            cpu.sp_main = 0x3000;
            cpu
        };
        let mut source = prepare();
        // Two nested exceptions, so that the first return stays in a handler.
        source.take_synchronous(number::SV_CALL, 0x1000).unwrap();
        source.take_synchronous(number::PEND_SV, 0x1000).unwrap();
        let stacked_xpsr = u64::from(source.sp_main) + 28;
        let number = u32::from(number::SYS_TICK);
        source
            .memory_mut()
            .write_u32(stacked_xpsr, 1 << 24 | number)
            .unwrap();
        source.execute_one().unwrap();
        assert!(!source.thread_mode);
        assert_eq!(source.current_exception, number::SYS_TICK);
        assert_eq!(source.active[0], 1 << number::SV_CALL);

        let image = CoreCheckpoint::capture(&source).unwrap();
        let mut target = prepare();
        image.validate(&target).unwrap();
        image.install(&mut target);
        assert_eq!(target.snapshot(), source.snapshot());

        // The return from the inactive exception takes a UsageFault.
        for cpu in [&mut source, &mut target] {
            cpu.lr = 0xFFFF_FFF1;
            cpu.set_pc(HANDLER.into());
            cpu.execute_one().unwrap();
            assert_eq!(cpu.current_exception, number::HARD_FAULT);
            assert_ne!(cpu.scb().read(0x28, 0, None) & cfsr::INVPC, 0);
        }
    }

    #[test]
    fn checkpoint_rebind_keeps_target_debug_controls() {
        let mut source = CortexMCpu::new_m4(0x4000);
        source.set_breakpoint(0x1000).unwrap();
        source
            .set_watchpoint(0x2000, 4, WatchpointKind::Write)
            .unwrap();
        let mut target = CortexMCpu::new_m4(0x4000);
        target.set_breakpoint(0x3000).unwrap();
        target
            .set_watchpoint(0x2100, 2, WatchpointKind::Read)
            .unwrap();
        let mut candidate = CortexMCpu::new_m4(0x4000);
        CoreCheckpoint::capture(&source)
            .unwrap()
            .install(&mut candidate);
        candidate.retain_checkpoint_host_controls(&target);
        assert_eq!(candidate.breakpoints, target.breakpoints);
        assert_eq!(candidate.watchpoints, target.watchpoints);
    }

    #[test]
    fn decoded_pending_queue_cannot_exceed_the_storage_budget() {
        let mut source = CortexMCpu::new_m4(0x4000);
        source.pending_exceptions = vec![ArmException::UndefinedInstruction; MAX_PENDING + 1];
        assert!(CoreCheckpoint::capture(&source).is_err());
        let mut image = CoreCheckpoint::capture(&CortexMCpu::new_m4(0x4000)).unwrap();
        image.pending_exceptions = source.pending_exceptions;
        let raw = rax_core::codec::serialize(&image).unwrap();
        assert!(rax_core::codec::deserialize::<CoreCheckpoint>(&raw).is_err());
    }
}
