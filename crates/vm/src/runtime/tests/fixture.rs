//! A software x86 VM stopped at `BSP` in flat protected mode.
use super::*;
use crate::config::{CliConfig, MemorySize, ThreadingMode};
use crate::vcpu::Segment;
use rax_core::timing::ClockMode;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use vm_memory::GuestAddress;

static NEXT: AtomicU64 = AtomicU64::new(0);
pub(in crate::runtime) const BSP: u64 = 0x8000;
pub(in crate::runtime) const FLAGS: u64 = 0x7000;

/// The registers of `cpu` as a row of `count` cells.
pub(super) fn cells(cpu: &dyn VCpu, count: usize) -> Vec<u64> {
    let mut cells = vec![0; count];
    assert!(cpu.read_registers(&mut cells));
    cells
}

/// Address, mode and bytes of the next `count` instructions of `cpu`, as it
/// describes them to a recorder. None of them causes an exception.
pub(super) fn attempts(cpu: &mut dyn VCpu, count: u64) -> Vec<(u64, u8, Vec<u8>)> {
    const CELLS: usize = 48;
    let log = cpu.attempt_log().unwrap();
    log.set(true);
    log.watch_registers(CELLS);
    let step = |_| {
        let before = cells(cpu, CELLS);
        cpu.run_retirement_budget(1).unwrap();
        let log = cpu.attempt_log().unwrap();
        assert_eq!(log.registers_before(), before);
        assert_eq!(log.registers_after(), None);
        let attempt = log.take().unwrap();
        (attempt.address, attempt.mode, attempt.code().to_vec())
    };
    let attempts = (0..count).map(step).collect();
    cpu.attempt_log().unwrap().set(false);
    cpu.run_retirement_budget(1).unwrap();
    assert_eq!(cpu.attempt_log().unwrap().take(), None);
    attempts
}

pub(in crate::runtime) struct Fixture {
    pub(in crate::runtime) kernel: PathBuf,
    pub(in crate::runtime) vm: Vmm,
}

impl Fixture {
    pub(in crate::runtime) fn new(count: u8) -> Self {
        Self::with_memory(count, 65536)
    }

    pub(in crate::runtime) fn with_memory(count: u8, bytes: u64) -> Self {
        Self::with_devices(count, bytes, false, ClockMode::Wall)
    }

    pub(in crate::runtime) fn with_pci(count: u8) -> Self {
        Self::with_devices(count, 65536, true, ClockMode::Wall)
    }

    pub(in crate::runtime) fn with_retired_clock() -> Self {
        Self::with_retired_cpus(1)
    }

    pub(in crate::runtime) fn with_retired_cpus(count: u8) -> Self {
        Self::with_devices(count, 128 << 20, false, ClockMode::Retired)
    }

    fn with_devices(count: u8, bytes: u64, pci_devices: bool, clock_mode: ClockMode) -> Self {
        Self::with_schedule(count, bytes, pci_devices, clock_mode, ThreadingMode::Auto)
    }

    pub(in crate::runtime) fn deterministic(count: u8, bytes: u64) -> Self {
        Self::with_schedule(
            count,
            bytes,
            false,
            ClockMode::Wall,
            ThreadingMode::Deterministic,
        )
    }

    fn with_schedule(
        count: u8,
        bytes: u64,
        pci_devices: bool,
        clock_mode: ClockMode,
        threading_mode: ThreadingMode,
    ) -> Self {
        let kernel = std::env::temp_dir().join(format!(
            "rax-coordinator-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&kernel, [0; 64]).unwrap();
        let mut config = VmConfig::from_sources(
            CliConfig {
                arch: Some(ArchKind::X86_64),
                backend: Some(BackendKind::Emulator),
                vcpus: Some(count),
                threading_mode: Some(threading_mode),
                kernel: Some(kernel.clone()),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        config.memory = MemorySize(bytes);
        config.pci_devices = pci_devices;
        let mut vm =
            Vmm::build_with_contexts(config, ConstructionMode::RestoreTarget, None, clock_mode)
                .unwrap();
        let mut state = vm.vcpus[0].get_state().unwrap();
        let CpuState::X86_64(s) = &mut state else {
            unreachable!()
        };
        s.regs.rip = BSP;
        s.regs.rsp = 0xe000;
        s.regs.rflags = 2;
        s.sregs.cr0 = 0x11;
        s.sregs.cr3 = 0;
        s.sregs.cr4 = 0;
        s.sregs.efer = 0;
        s.sregs.cs = Segment {
            selector: 8,
            limit: u32::MAX,
            type_: 11,
            present: true,
            s: true,
            db: true,
            g: true,
            ..Default::default()
        };
        let data = Segment {
            selector: 16,
            limit: u32::MAX,
            type_: 3,
            present: true,
            s: true,
            db: true,
            g: true,
            ..Default::default()
        };
        s.sregs.ds = data.clone();
        s.sregs.es = data.clone();
        s.sregs.ss = data;
        vm.vcpus[0].set_state(&state).unwrap();
        let fixture = Self { kernel, vm };
        fixture.write(0x7200, &[23, 0, 0, 0x73, 0, 0]);
        let gdt: Vec<u8> = [0u64, 0x00cf_9a00_0000_ffff, 0x00cf_9200_0000_ffff]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect();
        fixture.write(0x7300, &gdt);
        fixture
    }

    pub(in crate::runtime) fn write(&self, address: u64, bytes: &[u8]) {
        self.vm
            .guest_mem
            .memory()
            .write_slice(bytes, GuestAddress(address))
            .unwrap();
    }

    /// Puts every CPU online in 64-bit mode, CPU `n` in front of the instruction
    /// at `BSP + 256 * n`. The first 2 MiB are mapped at their physical address.
    #[cfg(feature = "debug")]
    pub(super) fn enter_long_mode(&mut self) {
        self.write(0x1000, &0x2003u64.to_le_bytes());
        self.write(0x2000, &0x3003u64.to_le_bytes());
        self.write(0x3000, &0x83u64.to_le_bytes());
        let original = self.vm.vcpus[0].get_state().unwrap();
        for (index, vcpu) in self.vm.vcpus.iter_mut().enumerate() {
            let mut state = original.clone();
            let CpuState::X86_64(cpu) = &mut state else {
                unreachable!()
            };
            cpu.regs.rip = BSP + 256 * index as u64;
            cpu.sregs.cr0 |= 1 << 31;
            cpu.sregs.cr3 = 0x1000;
            cpu.sregs.cr4 |= 1 << 5;
            cpu.sregs.efer = (1 << 8) | (1 << 10);
            cpu.sregs.cs.l = true;
            cpu.sregs.cs.db = false;
            vcpu.set_state(&state).unwrap();
        }
        self.vm.coordinator.online.fill(true);
    }

    pub(super) fn flag(&self, index: usize) -> u32 {
        let mut value = [0; 4];
        self.vm
            .guest_mem
            .memory()
            .read_slice(&mut value, GuestAddress(FLAGS + 4 * index as u64))
            .unwrap();
        u32::from_le_bytes(value)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            std::fs::remove_file(&self.kernel).unwrap();
        }
    }
}
