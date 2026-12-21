//! Shared operations on a backend-owned virtual machine.

use crate::backend_context::{BackendContext, BackendContexts};
use crate::{CheckpointBoundary, CpuPowerRequest, VCpu};
use rax_config::CheckpointConfig;
use rax_core::error::{Error, Result};
use rax_devices::interrupt::ioapic::IoApic;
use std::any::Any;
use std::sync::{Arc, Mutex};
use vm_memory::GuestMemoryMmap;

/// Abstract VM interface.
///
/// Represents a virtual machine that can create vCPUs and manage interrupts.
pub trait Vm: Send + Sync {
    /// Native x86 PIC/IOAPIC/LAPIC ownership excludes duplicate software routing.
    fn uses_native_x86_irqchip(&self) -> bool {
        false
    }

    /// Cold BSP CPUID.1 EAX/EDX for PC firmware, without executing a CPU.
    /// Native IRQ-chip backends publish their own platform description.
    fn x86_firmware_identity(&self) -> Result<Option<(u32, u32)>> {
        Ok(None)
    }

    /// Bind software GSI publication to the controller owned by the PC buses
    /// and checkpoints. Rebinding to a different controller must fail.
    fn bind_software_ioapic(&self, _controller: Arc<Mutex<IoApic>>) -> Result<()> {
        Err(Error::InvalidConfig(
            "backend does not support a software I/O APIC binding".into(),
        ))
    }

    /// Exclude hardware entry and backend-owned external mutations until the
    /// complete CPU/controller/RAM operation has finished.
    fn checkpoint_boundary(&self) -> Result<CheckpointBoundary<'_>> {
        Ok(CheckpointBoundary::empty())
    }

    /// Shared backend state, captured once at the same stopped boundary.
    fn capture_checkpoint_vm_context(
        &self,
        _boundary: &CheckpointBoundary<'_>,
    ) -> Result<Option<BackendContext>> {
        Ok(None)
    }

    /// Admit the shared record and complete CPU graph before publication.
    fn validate_checkpoint_vm_context(
        &self,
        _config: &CheckpointConfig,
        context: Option<&BackendContext>,
        _cpus: Option<&BackendContexts>,
    ) -> Result<()> {
        if context.is_some() {
            Err(Error::InvalidConfig(
                "checkpoint shared context producer differs from target backend".into(),
            ))
        } else {
            Ok(())
        }
    }

    /// Publish an admitted shared record while every native CPU stays stopped.
    fn restore_checkpoint_vm_context(
        &self,
        _boundary: &CheckpointBoundary<'_>,
        context: Option<&BackendContext>,
    ) -> Result<()> {
        if context.is_some() {
            Err(Error::InvalidConfig(
                "backend has no shared checkpoint context".into(),
            ))
        } else {
            Ok(())
        }
    }

    /// Restore the original destination's shared state after a failed import.
    /// Backends with host clock bindings can distinguish this from rebasing a
    /// checkpoint onto a new destination epoch.
    fn rollback_checkpoint_vm_context(
        &self,
        boundary: &CheckpointBoundary<'_>,
        context: Option<&BackendContext>,
    ) -> Result<()> {
        self.restore_checkpoint_vm_context(boundary, context)
    }

    /// Irrecoverable hardware rollback must prohibit further guest entry.
    fn poison_checkpoint_restore(&self) {}

    /// Establish immutable CPU topology before creating any vCPU.
    fn configure_cpu_topology(&self, _count: u8, _ram_end: u64) -> Result<()> {
        Ok(())
    }

    /// Whether the backend's shared guest power latch has stopped the entire VM.
    fn firmware_shutdown(&self) -> Result<bool> {
        Ok(false)
    }

    /// Obtain firmware requests at an instruction boundary. Backends may retain
    /// them until acknowledgement so failed publication remains retryable.
    fn take_cpu_power_requests(&self) -> Result<Vec<CpuPowerRequest>> {
        Ok(Vec::new())
    }

    /// Publish completion only after a requested CPU entry state is installed.
    fn complete_cpu_start(&self, _cpu_id: u32) -> Result<()> {
        Err(Error::InvalidConfig(
            "CPU startup is not supported by this VM".into(),
        ))
    }

    /// Acknowledge powerdown of a CPU that already blocks guest entry.
    /// The coordinator clears its online bit after this succeeds.
    fn complete_cpu_stop(&self, _cpu_id: u32) -> Result<()> {
        Ok(())
    }

    /// Create a new vCPU.
    fn create_vcpu(&self, id: u32, mem: Arc<GuestMemoryMmap>) -> Result<Box<dyn VCpu>>;

    /// Set IRQ line level.
    fn set_irq_line(&self, irq: u32, level: bool) -> Result<()>;

    /// Get reference as Any for downcasting to concrete types.
    fn as_any(&self) -> &dyn Any;
}
