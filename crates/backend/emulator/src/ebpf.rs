//! eBPF and Solana SBPF virtual CPU adapter.

use std::sync::Arc;

use vm_memory::GuestMemoryMmap;

use rax_contracts::{VCpu, VcpuExit};
use rax_core::error::{Error, Result};
use rax_isa_ebpf::{EbpfConfig, EbpfCpu, EbpfExit};
use rax_state::snapshot::CpuState;

/// Architecture-neutral [`VCpu`] adapter for [`EbpfCpu`].
pub struct EbpfVcpu {
    id: u32,
    cpu: EbpfCpu,
    mem: Arc<GuestMemoryMmap>,
    halted: bool,
}

const RUN_BATCH_INSNS: u64 = 100_000;

impl EbpfVcpu {
    /// Create a new eBPF / Solana SBPF vCPU backed by `mem`.
    pub fn new(id: u32, mem: Arc<GuestMemoryMmap>, config: EbpfConfig) -> Self {
        Self {
            id,
            cpu: EbpfCpu::new(config),
            mem,
            halted: false,
        }
    }

    /// Borrow the underlying [`EbpfCpu`].
    pub fn cpu(&self) -> &EbpfCpu {
        &self.cpu
    }

    /// Mutably borrow the underlying [`EbpfCpu`].
    pub fn cpu_mut(&mut self) -> &mut EbpfCpu {
        &mut self.cpu
    }

    /// Return this vCPU's numeric identifier.
    pub fn id(&self) -> u32 {
        self.id
    }
}

impl VCpu for EbpfVcpu {
    fn id(&self) -> u32 {
        self.id
    }

    fn run(&mut self) -> Result<VcpuExit> {
        if self.halted {
            return Ok(VcpuExit::Hlt);
        }
        for _ in 0..RUN_BATCH_INSNS {
            if let Some(exit) = self.step_insn()? {
                return Ok(exit);
            }
        }
        Ok(VcpuExit::Hlt)
    }

    fn step_insn(&mut self) -> Result<Option<VcpuExit>> {
        if self.halted {
            return Ok(Some(VcpuExit::Hlt));
        }
        let mut mem_ref: &GuestMemoryMmap = &self.mem;
        match self.cpu.step(&mut mem_ref) {
            Ok(None) => Ok(None),
            Ok(Some(EbpfExit::Exit { .. })) => {
                self.halted = true;
                Ok(Some(VcpuExit::Shutdown))
            }
            Ok(Some(EbpfExit::Syscall { .. } | EbpfExit::BtfHelper { .. })) => {
                Ok(Some(VcpuExit::SystemCall))
            }
            Ok(Some(EbpfExit::Trap(trap))) | Err(trap) => {
                self.halted = true;
                Err(Error::Emulator(format!("eBPF trap: {trap:?}")))
            }
        }
    }

    fn supports_stepping(&self) -> bool {
        true
    }

    fn current_pc(&self) -> u64 {
        self.cpu.regs.pc
    }

    fn wake(&mut self) {
        self.halted = false;
    }

    fn instruction_count(&self) -> u64 {
        self.cpu.insn_count
    }

    fn get_state(&self) -> Result<CpuState> {
        Ok(CpuState::ebpf(self.cpu.regs.clone()))
    }

    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        let CpuState::Ebpf(ebpf_state) = state else {
            return Err(Error::Emulator(
                "expected ebpf state for ebpf vCPU".to_string(),
            ));
        };
        self.cpu.regs = ebpf_state.regs.clone();
        Ok(())
    }

    fn complete_io_in(&mut self, _data: &[u8]) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_memory::{Bytes, GuestAddress};

    #[test]
    fn waking_a_halted_cpu_resumes_at_the_restored_pc() {
        let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap();
        let exit = [0x95, 0, 0, 0, 0, 0, 0, 0];
        memory.write_slice(&exit, GuestAddress(0)).unwrap();

        let mut vcpu = EbpfVcpu::new(0, Arc::new(memory), EbpfConfig::default());
        let initial = vcpu.get_state().unwrap();
        assert!(matches!(vcpu.run(), Ok(VcpuExit::Shutdown)));

        vcpu.set_state(&initial).unwrap();
        assert!(matches!(vcpu.run(), Ok(VcpuExit::Hlt)));
        assert_eq!(vcpu.instruction_count(), 1);

        vcpu.wake();
        assert!(matches!(vcpu.run(), Ok(VcpuExit::Shutdown)));
        assert_eq!(vcpu.instruction_count(), 2);
    }
}
