//! eBPF and Solana SBPF virtual CPU adapter.

use std::sync::Arc;

use vm_memory::GuestMemoryMmap;

use rax_contracts::{VCpu, VcpuExit};
use rax_core::error::{Error, Result};
use rax_isa_ebpf::memory::{EbpfMemory, SharedRam};
use rax_isa_ebpf::{EbpfConfig, EbpfCpu, EbpfExit};
use rax_state::snapshot::CpuState;

/// Architecture-neutral [`VCpu`] adapter for [`EbpfCpu`].
///
/// [`VCpu::run`] uses native code where the host and the `smir-jit` feature
/// provide it; single steps always use the interpreter.
pub struct EbpfVcpu {
    id: u32,
    cpu: EbpfCpu,
    mem: Arc<GuestMemoryMmap>,
    /// Keeps the store observers of `mem` allocated. Every access looks them
    /// up, and without another owner each lookup would create them again.
    _observers: SharedRam,
    engine: engine::Engine,
    halted: bool,
}

const RUN_BATCH_INSNS: u64 = 100_000;

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod engine {
    pub use rax_isa_ebpf::jit::EbpfJit as Engine;
}

#[cfg(not(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
mod engine {
    use super::{EbpfCpu, EbpfExit, EbpfMemory};

    /// The interpreter behind the interface of the native engine.
    #[derive(Debug, Default)]
    pub struct Engine;

    impl Engine {
        /// Run at most `instructions` instructions; returns the exit that
        /// ended execution, if any did.
        pub fn run_bounded(
            &mut self,
            cpu: &mut EbpfCpu,
            memory: &mut dyn EbpfMemory,
            instructions: u64,
        ) -> Option<EbpfExit> {
            (0..instructions).find_map(|_| match cpu.step(memory) {
                Ok(exit) => exit,
                Err(trap) => Some(EbpfExit::Trap(trap)),
            })
        }
    }
}

impl EbpfVcpu {
    /// Create a new eBPF / Solana SBPF vCPU backed by `mem`.
    pub fn new(id: u32, mem: Arc<GuestMemoryMmap>, config: EbpfConfig) -> Self {
        Self {
            id,
            cpu: EbpfCpu::new(config),
            _observers: SharedRam::new(&mem),
            mem,
            engine: engine::Engine::default(),
            halted: false,
        }
    }

    /// Report an exit of the CPU, and halt when it cannot continue.
    fn finish(&mut self, exit: EbpfExit) -> Result<VcpuExit> {
        match exit {
            EbpfExit::Exit { .. } => {
                self.halted = true;
                Ok(VcpuExit::Shutdown)
            }
            EbpfExit::Syscall { .. } | EbpfExit::BtfHelper { .. } => Ok(VcpuExit::SystemCall),
            EbpfExit::Trap(trap) => {
                self.halted = true;
                Err(Error::Emulator(format!("eBPF trap: {trap:?}")))
            }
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
        let mut memory: &GuestMemoryMmap = &self.mem;
        let exit = self
            .engine
            .run_bounded(&mut self.cpu, &mut memory, RUN_BATCH_INSNS);
        match exit {
            Some(exit) => self.finish(exit),
            None => Ok(VcpuExit::Hlt),
        }
    }

    fn step_insn(&mut self) -> Result<Option<VcpuExit>> {
        if self.halted {
            return Ok(Some(VcpuExit::Hlt));
        }
        let mut mem_ref: &GuestMemoryMmap = &self.mem;
        let exit = match self.cpu.step(&mut mem_ref) {
            Ok(exit) => exit,
            Err(trap) => Some(EbpfExit::Trap(trap)),
        };
        exit.map(|exit| self.finish(exit)).transpose()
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

    /// One little-endian instruction slot.
    fn encode_basic(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
        let off_b = off.to_le_bytes();
        let imm_b = imm.to_le_bytes();
        [
            opc,
            (src << 4) | (dst & 0x0f),
            off_b[0],
            off_b[1],
            imm_b[0],
            imm_b[1],
            imm_b[2],
            imm_b[3],
        ]
    }

    #[test]
    fn batches_agree_with_single_steps() {
        const ITERATIONS: u64 = 60_000;
        // r0 += r2; *(u64 *)(r1 + 0) = r0; r2 -= 1; if r2 != 0 goto -4; exit
        let program = [
            encode_basic(0x0f, 0, 2, 0, 0),
            encode_basic(0x7b, 1, 0, 0, 0),
            encode_basic(0x07, 2, 0, 0, -1),
            encode_basic(0x55, 2, 0, -4, 0),
            encode_basic(0x95, 0, 0, 0, 0),
        ]
        .concat();
        let vcpu = || {
            let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x1000)]).unwrap();
            memory.write_slice(&program, GuestAddress(0)).unwrap();
            let mut vcpu = EbpfVcpu::new(0, Arc::new(memory), EbpfConfig::default());
            vcpu.cpu_mut().regs.r[1] = 0x800;
            vcpu.cpu_mut().regs.r[2] = ITERATIONS;
            vcpu
        };

        let mut batched = vcpu();
        for batch in 1..=2 {
            assert!(matches!(batched.run(), Ok(VcpuExit::Hlt)));
            assert_eq!(batched.instruction_count(), batch * RUN_BATCH_INSNS);
        }
        assert!(matches!(batched.run(), Ok(VcpuExit::Shutdown)));
        assert_eq!(batched.instruction_count(), 4 * ITERATIONS + 1);

        let mut stepped = vcpu();
        while let Ok(None) = stepped.step_insn() {}
        assert_eq!(batched.instruction_count(), stepped.instruction_count());
        assert_eq!(batched.cpu().regs, stepped.cpu().regs);
        let sum = ITERATIONS * (ITERATIONS + 1) / 2;
        for vcpu in [&batched, &stepped] {
            let stored: u64 = vcpu.mem.read_obj(GuestAddress(0x800)).unwrap();
            assert_eq!((vcpu.cpu().regs.r[0], stored), (sum, sum));
        }
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        if std::env::var_os("RAX_NO_JIT").is_none() {
            assert!(batched.engine.stats().native_instructions > 2 * RUN_BATCH_INSNS);
        }
    }

    #[test]
    fn vcpu_adapter_steps_exits_resumes_traps_and_round_trips_state() {
        // r0 = 40; call 77 (unregistered helper); r0 += 2; exit
        let program = [
            encode_basic(0xb7, 0, 0, 0, 40),
            encode_basic(0x85, 0, 0, 0, 77),
            encode_basic(0x07, 0, 0, 0, 2),
            encode_basic(0x95, 0, 0, 0, 0),
        ]
        .concat();
        let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x1000)]).unwrap());
        memory.write_slice(&program, GuestAddress(0)).unwrap();
        let mut vcpu = EbpfVcpu::new(3, memory.clone(), EbpfConfig::default());
        assert_eq!((VCpu::id(&vcpu), vcpu.id()), (3, 3));
        assert!(vcpu.supports_stepping());

        // One step executes one guest instruction.
        assert!(matches!(vcpu.step_insn(), Ok(None)));
        assert_eq!((vcpu.current_pc(), vcpu.instruction_count()), (8, 1));
        // The unregistered helper exits at its continuation; the host
        // supplies r0 and resumes.
        assert!(matches!(vcpu.run(), Ok(VcpuExit::SystemCall)));
        assert_eq!((vcpu.current_pc(), vcpu.instruction_count()), (16, 2));
        vcpu.cpu_mut().regs.r[0] = 40;
        assert!(matches!(vcpu.run(), Ok(VcpuExit::Shutdown)));
        assert_eq!((vcpu.cpu().regs.r[0], vcpu.instruction_count()), (42, 4));
        // A halted vCPU reports Hlt until woken.
        assert!(matches!(vcpu.run(), Ok(VcpuExit::Hlt)));
        assert!(matches!(vcpu.step_insn(), Ok(Some(VcpuExit::Hlt))));

        // State round trip; a foreign architecture's state is rejected.
        let state = vcpu.get_state().unwrap();
        let mut other = EbpfVcpu::new(4, memory.clone(), EbpfConfig::default());
        other.set_state(&state).unwrap();
        assert_eq!(other.cpu().regs, vcpu.cpu().regs);
        let foreign = CpuState::riscv(Default::default());
        assert!(other.set_state(&foreign).is_err());

        // A fault is an error and halts the vCPU; wake clears the halt.
        memory
            .write_slice(&encode_basic(0x61, 0, 1, 0, 0), GuestAddress(0))
            .unwrap();
        let mut faulting = EbpfVcpu::new(5, memory.clone(), EbpfConfig::default());
        faulting.cpu_mut().regs.r[1] = 0x10_0000;
        assert!(faulting.run().is_err());
        assert!(matches!(faulting.run(), Ok(VcpuExit::Hlt)));
        faulting.wake();
        assert!(faulting.step_insn().is_err());

        // A spin loop yields Hlt after one batch without halting.
        memory
            .write_slice(&encode_basic(0x05, 0, 0, -1, 0), GuestAddress(0))
            .unwrap();
        let mut spinning = EbpfVcpu::new(6, memory.clone(), EbpfConfig::default());
        assert!(matches!(spinning.run(), Ok(VcpuExit::Hlt)));
        assert_eq!(spinning.instruction_count(), 100_000);
        assert!(matches!(spinning.step_insn(), Ok(None)));
        assert_eq!(spinning.instruction_count(), 100_001);

        // Stores, atomics, and loads reach the shared guest memory:
        // *(u64 *)(r1 + 0) = r2; lock *(u64 *)(r1 + 0) += r3;
        // r0 = *(u64 *)(r1 + 0); exit
        let program = [
            encode_basic(0x7b, 1, 2, 0, 0),
            encode_basic(0xdb, 1, 3, 0, 0x00),
            encode_basic(0x79, 0, 1, 0, 0),
            encode_basic(0x95, 0, 0, 0, 0),
        ]
        .concat();
        memory.write_slice(&program, GuestAddress(0)).unwrap();
        let mut storing = EbpfVcpu::new(7, memory.clone(), EbpfConfig::default());
        storing.cpu_mut().regs.r[1] = 0x800;
        storing.cpu_mut().regs.r[2] = 0x1122_3344_5566_7788;
        storing.cpu_mut().regs.r[3] = 0x0101_0101_0101_0101;
        assert!(matches!(storing.run(), Ok(VcpuExit::Shutdown)));
        let stored: u64 = memory.read_obj(GuestAddress(0x800)).unwrap();
        assert_eq!(stored, 0x1223_3445_5667_7889);
        assert_eq!(storing.cpu().regs.r[0], stored);

        // A store outside guest memory is a write fault at its start address.
        let mut store_fault = EbpfVcpu::new(8, memory, EbpfConfig::default());
        store_fault.cpu_mut().regs.r[1] = 0x10_0000;
        let error = store_fault.run().unwrap_err().to_string();
        assert!(
            error.contains("addr: 1048576, size: 8, write: true"),
            "{error}"
        );
        assert_eq!(store_fault.current_pc(), 0);
    }
}
