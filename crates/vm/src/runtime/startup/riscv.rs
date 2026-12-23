//! Machine-specific initial participation in the execution coordinator.
use crate::machine::{BootInfo, Machine};
use crate::vcpu::{CpuState, VCpu};
use rax_contracts::Vm;
use rax_core::error::Result;
use vm_memory::GuestMemoryMmap;

pub(in crate::runtime) fn boot_state(
    vm: &dyn Vm,
    machine: &dyn Machine,
    memory: &GuestMemoryMmap,
    boot: &BootInfo,
    cpu: &dyn VCpu,
    count: u8,
) -> Result<Option<CpuState>> {
    #[cfg(feature = "guest-riscv")]
    if vm
        .as_any()
        .downcast_ref::<super::EmulatorVm>()
        .is_some_and(super::EmulatorVm::boots_all_riscv_harts)
    {
        return hart_state(memory, boot, cpu, count).map(Some);
    }
    if cpu.id() == 0 {
        return machine.initial_cpu_state(memory, boot).map(Some);
    }
    Ok(None)
}

#[cfg(feature = "guest-riscv")]
fn hart_state(
    memory: &GuestMemoryMmap,
    boot: &BootInfo,
    cpu: &dyn VCpu,
    count: u8,
) -> Result<CpuState> {
    use rax_core::error::Error;
    use rax_isa_riscv::Xlen;

    let config = cpu.riscv_configuration().ok_or_else(|| {
        Error::InvalidConfig("generic RV64 machine has no hart configuration".into())
    })?;
    if config.xlen != Xlen::Rv64 {
        return Err(Error::InvalidConfig(
            "RV64 machine requires RV64 boot harts".into(),
        ));
    }
    crate::machine::riscv::virt::startup::hart_state(memory, boot, cpu.id(), count)
}
