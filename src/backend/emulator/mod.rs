//! Software-emulation backend adapters.
//!
//! Instruction semantics live under [`crate::isa`]. This module selects the
//! appropriate adapter and exposes it through the architecture-neutral VM API.

pub mod aarch32;
pub mod aarch64;
pub mod armv6;
mod checkpoint_machine;
pub mod cortex_m;
pub mod ebpf;
pub mod gsc;
pub mod hexagon;
pub mod riscv;
pub mod s5l8900;
pub mod x86_64;
use checkpoint_machine::MachineFamily;

use std::any::Any;
use std::sync::{Arc, OnceLock};

use vm_memory::{Address, GuestMemory, GuestMemoryMmap};

use crate::config::{
    Aarch32Isa, ArchKind, Arm32BoardKind, Endianness, HexagonBoardKind, HexagonIsa,
};
use crate::error::{Error, Result};
use crate::isa::arm::aarch32::events::EventGroup;
use crate::isa::hexagon::{HexagonCore, HexagonVcpu};
use crate::isa::riscv::RiscVConfig;
use crate::isa::x86_64::X86_64Vcpu;
use crate::machine::gsc::runtime::GscVcpu;
use crate::machine::s3c64xx::runtime::Armv6Vcpu;
use crate::machine::s5l8900::runtime::S5L8900Vcpu;
use crate::vm::vcpu::VCpu;

use super::{Backend, Vm};

/// Software emulator backend.
pub struct EmulatorBackend {
    arch: ArchKind,
    aarch32_isa: Aarch32Isa,
    arm_board: Option<Arm32BoardKind>,
    hexagon_board: Option<HexagonBoardKind>,
    hexagon_isa: HexagonIsa,
    hexagon_endian: Endianness,
    riscv_config: Option<RiscVConfig>,
    checkpoint_machine: Option<MachineFamily>,
}

impl EmulatorBackend {
    pub fn new(arch: ArchKind, hexagon_isa: HexagonIsa, hexagon_endian: Endianness) -> Self {
        EmulatorBackend {
            arch,
            aarch32_isa: Aarch32Isa::default_for_arch(arch),
            arm_board: None,
            hexagon_board: None,
            hexagon_isa,
            hexagon_endian,
            riscv_config: None,
            checkpoint_machine: None,
        }
    }

    pub fn with_riscv_config(
        arch: ArchKind,
        hexagon_isa: HexagonIsa,
        hexagon_endian: Endianness,
        riscv_config: RiscVConfig,
    ) -> Self {
        EmulatorBackend {
            arch,
            aarch32_isa: Aarch32Isa::default_for_arch(arch),
            arm_board: None,
            hexagon_board: None,
            hexagon_isa,
            hexagon_endian,
            riscv_config: Some(riscv_config),
            checkpoint_machine: None,
        }
    }

    pub(crate) fn with_aarch32_isa(mut self, isa: Aarch32Isa) -> Self {
        self.aarch32_isa = isa;
        self
    }

    pub(crate) fn with_arm_board(mut self, board: Option<Arm32BoardKind>) -> Self {
        self.arm_board = board;
        self
    }

    pub fn with_hexagon_board(mut self, board: Option<HexagonBoardKind>) -> Self {
        self.hexagon_board = board;
        self
    }

    pub(crate) fn for_checkpoint(
        mut self,
        contexts: Option<&crate::vm::snapshot::BackendContexts>,
    ) -> Result<Self> {
        if contexts.is_some() && self.arch == ArchKind::Hexagon {
            self.hexagon_board =
                HexagonBoardKind::for_resume(self.arch, self.hexagon_board, contexts)?;
        }
        self.checkpoint_machine = checkpoint_machine::family(self.arch, contexts)?;
        Ok(self)
    }
}

impl Backend for EmulatorBackend {
    fn name(&self) -> &'static str {
        "emulator"
    }

    fn create_vm(&self) -> Result<Box<dyn Vm>> {
        let mut vm = EmulatorVm::new(
            self.arch,
            self.hexagon_isa,
            self.hexagon_endian,
            self.riscv_config,
        );
        vm.aarch32_isa = self.aarch32_isa;
        if let Some(board) = self.arm_board {
            vm.machine = MachineFamily::from_arm_board(self.arch, board);
        }
        if let Some(board) = self.hexagon_board {
            if self.arch != ArchKind::Hexagon {
                return Err(Error::InvalidConfig(
                    "Hexagon board requires a Hexagon CPU".into(),
                ));
            }
            vm.hexagon_monitor = board == HexagonBoardKind::Monitor;
            if board == HexagonBoardKind::Comet {
                vm.machine = MachineFamily::Comet;
            }
        }
        if let Some(machine) = self.checkpoint_machine {
            vm.machine = machine;
            vm.checkpoint_targets = matches!(machine, MachineFamily::Gsc | MachineFamily::S5l8900);
        }
        Ok(Box::new(vm))
    }
}

/// Emulated VM instance.
pub struct EmulatorVm {
    machine: MachineFamily,
    hexagon_monitor: bool,
    hexagon_core: OnceLock<HexagonCore>,
    aarch32_isa: Aarch32Isa,
    checkpoint_targets: bool,
    arm_cluster: OnceLock<Arc<aarch64::cluster::ArmCluster>>,
    hvm_cluster: OnceLock<Arc<crate::isa::hexagon::hvm::cluster::HvmCluster>>,
    aarch32_events: OnceLock<Arc<EventGroup>>,
    coordinated_armv6_jit: OnceLock<()>,
    riscv_platform: OnceLock<Arc<riscv::platform::Platform>>,
    created_cpus: std::sync::Mutex<Vec<u32>>,
    irq_pending: std::sync::Mutex<Vec<u32>>,
    software_ioapic: super::software_irq::SoftwareIoApic,
    arch: ArchKind,
    hexagon_isa: HexagonIsa,
    hexagon_endian: Endianness,
    riscv_config: Option<RiscVConfig>,
}

impl EmulatorVm {
    pub fn new(
        arch: ArchKind,
        hexagon_isa: HexagonIsa,
        hexagon_endian: Endianness,
        riscv_config: Option<RiscVConfig>,
    ) -> Self {
        EmulatorVm {
            machine: MachineFamily::from_env(arch),
            hexagon_monitor: false,
            hexagon_core: OnceLock::new(),
            aarch32_isa: Aarch32Isa::default(),
            checkpoint_targets: false,
            arm_cluster: OnceLock::new(),
            hvm_cluster: OnceLock::new(),
            aarch32_events: OnceLock::new(),
            coordinated_armv6_jit: OnceLock::new(),
            riscv_platform: OnceLock::new(),
            created_cpus: std::sync::Mutex::new(Vec::new()),
            irq_pending: std::sync::Mutex::new(Vec::new()),
            software_ioapic: super::software_irq::SoftwareIoApic::default(),
            arch,
            hexagon_isa,
            hexagon_endian,
            riscv_config,
        }
    }
}

impl EmulatorVm {
    /// Only the generic RV64 bare-metal machine resets every configured hart.
    /// Other boards retain their own power/reset and interrupt topology.
    pub(crate) fn boots_all_riscv_harts(&self) -> bool {
        self.arch == ArchKind::Riscv64 && self.machine == MachineFamily::Generic
    }

    pub(crate) fn enable_coordinated_armv6_jit(&self) {
        if cfg!(all(
            feature = "smir-jit",
            target_arch = "x86_64",
            target_os = "linux"
        )) && self.arch == ArchKind::Armv7a
            && self.machine == MachineFamily::Generic
            && std::env::var_os("RAX_NO_JIT").is_none()
        {
            let _ = self.coordinated_armv6_jit.set(());
        }
    }

    pub(crate) fn supports_coordinated_armv6_jit(&self) -> bool {
        self.coordinated_armv6_jit.get().is_some()
    }

    pub(crate) fn riscv_platform(&self) -> Option<Arc<riscv::platform::Platform>> {
        self.riscv_platform.get().cloned()
    }

    pub(crate) fn arm_cluster(&self) -> Option<Arc<aarch64::cluster::ArmCluster>> {
        self.arm_cluster.get().cloned()
    }

    pub(crate) fn hvm_cluster(&self) -> Option<Arc<crate::isa::hexagon::hvm::cluster::HvmCluster>> {
        self.hvm_cluster.get().cloned()
    }
}

impl Vm for EmulatorVm {
    fn x86_firmware_identity(&self) -> Result<Option<(u32, u32)>> {
        if self.arch != ArchKind::X86_64 {
            return Ok(None);
        }
        let (eax, _, _, edx) =
            crate::isa::x86_64::execute::system::evaluate_cpuid(1, 0, Default::default());
        Ok(Some((eax, edx)))
    }

    fn bind_software_ioapic(
        &self,
        controller: Arc<std::sync::Mutex<crate::devices::ioapic::IoApic>>,
    ) -> Result<()> {
        if self.arch != ArchKind::X86_64 {
            return Err(Error::InvalidConfig(
                "software I/O APIC requires an x86 PC".into(),
            ));
        }
        self.software_ioapic.bind(controller)
    }

    fn configure_cpu_topology(&self, count: u8, ram_end: u64) -> Result<()> {
        if self.hexagon_monitor {
            let created = self
                .created_cpus
                .lock()
                .map_err(|_| Error::Emulator("CPU topology lock poisoned".into()))?;
            if !created.is_empty() {
                return Err(Error::InvalidConfig(
                    "CPU topology must precede vCPU creation".into(),
                ));
            }
            return self
                .hexagon_core
                .set(HexagonCore::new(self.hexagon_isa, count)?)
                .map_err(|_| {
                    Error::InvalidConfig("Hexagon Monitor topology already configured".into())
                });
        }
        if self.machine == MachineFamily::Comet {
            HexagonBoardKind::validate_comet_topology(count, ram_end)?;
            if count > 1 {
                let _ = self
                    .hvm_cluster
                    .set(crate::isa::hexagon::hvm::cluster::HvmCluster::new(usize::from(
                        count,
                    )));
            }
            return Ok(());
        }
        if self.arch == ArchKind::Hexagon {
            if count > 1 {
                let _ = self
                    .hvm_cluster
                    .set(crate::isa::hexagon::hvm::cluster::HvmCluster::new(usize::from(
                        count,
                    )));
            }
            return Ok(());
        }
        if self.arch != ArchKind::Aarch64 && !self.boots_all_riscv_harts() {
            return Ok(());
        }
        let created = self
            .created_cpus
            .lock()
            .map_err(|_| Error::Emulator("CPU topology lock poisoned".into()))?;
        if !created.is_empty() {
            return Err(Error::InvalidConfig(
                "CPU topology must precede vCPU creation".into(),
            ));
        }
        if self.arm_cluster.get().is_some() || self.riscv_platform.get().is_some() {
            return Err(Error::InvalidConfig(
                "CPU topology is already configured".into(),
            ));
        }
        if self.boots_all_riscv_harts() {
            let clock = crate::vm::timing::TimingContext::current()
                .unwrap_or_else(|| Arc::new(crate::vm::timing::TimingContext::new()));
            let architectural_traps = std::env::var("RAX_MACHINE").as_deref() == Ok("riscv-virt");
            return self
                .riscv_platform
                .set(Arc::new(riscv::platform::Platform::new(
                    count,
                    ram_end,
                    clock,
                    architectural_traps,
                )?))
                .map_err(|_| {
                    Error::InvalidConfig("CPU topology was configured concurrently".into())
                });
        }
        self.arm_cluster
            .set(Arc::new(aarch64::cluster::ArmCluster::new(count, ram_end)?))
            .map_err(|_| Error::InvalidConfig("CPU topology was configured concurrently".into()))
    }
    fn firmware_shutdown(&self) -> Result<bool> {
        Ok(self
            .arm_cluster
            .get()
            .is_some_and(|cluster| cluster.shutdown())
            || self
                .riscv_platform
                .get()
                .is_some_and(|platform| platform.shutdown()))
    }

    fn take_cpu_power_requests(&self) -> Result<Vec<crate::vm::vcpu::CpuPowerRequest>> {
        match self.arm_cluster.get() {
            Some(cluster) => cluster.pending_requests(),
            None => Ok(Vec::new()),
        }
    }
    fn complete_cpu_start(&self, id: u32) -> Result<()> {
        self.arm_cluster
            .get()
            .ok_or_else(|| Error::InvalidConfig("missing AArch64 topology".into()))?
            .complete_start(id)
    }

    fn complete_cpu_stop(&self, id: u32) -> Result<()> {
        match self.arm_cluster.get() {
            Some(cluster) => cluster.complete_stop(id),
            None => Ok(()),
        }
    }

    fn create_vcpu(&self, id: u32, mem: Arc<GuestMemoryMmap>) -> Result<Box<dyn VCpu>> {
        let mut created = self
            .created_cpus
            .lock()
            .map_err(|_| Error::Emulator("CPU topology lock poisoned".into()))?;
        if (self.arm_cluster.get().is_some() || self.riscv_platform.get().is_some())
            && created.contains(&id)
        {
            let architecture = if self.arch == ArchKind::Aarch64 {
                "AArch64"
            } else {
                "RISC-V"
            };
            return Err(Error::InvalidConfig(format!(
                "{architecture} CPU id already exists"
            )));
        }
        let cpu: Result<Box<dyn VCpu>> = match self.arch {
            ArchKind::X86_64 => Ok(Box::new(X86_64Vcpu::new(id, mem))),
            ArchKind::Hexagon if self.hexagon_monitor => {
                if created.contains(&id) {
                    return Err(Error::InvalidConfig("duplicate Hexagon thread id".into()));
                }
                if let Some(core) = self.hexagon_core.get() {
                    Ok(Box::new(core.vcpu(id, mem, self.hexagon_endian)?))
                } else if id == 0 {
                    let core = HexagonCore::new(self.hexagon_isa, 1)?;
                    Ok(Box::new(core.vcpu(id, mem, self.hexagon_endian)?))
                } else {
                    Err(Error::InvalidConfig(
                        "configure Hexagon threads before creating a secondary".into(),
                    ))
                }
            }
            ArchKind::Hexagon if self.machine == MachineFamily::Comet => {
                if self.hvm_cluster.get().is_none() && (id != 0 || !created.is_empty()) {
                    return Err(Error::InvalidConfig("Comet has only vCPU 0".into()));
                }
                HexagonBoardKind::validate_comet_topology(
                    self.hvm_cluster
                        .get()
                        .map_or(1, |c| c.vp_count() as u8),
                    mem.last_addr().raw_value().saturating_add(1),
                )?;
                let mut cpu =
                    HexagonVcpu::new_hvm(id, mem, self.hexagon_isa, self.hexagon_endian);
                if let Some(cluster) = self.hvm_cluster.get() {
                    cpu.attach_hvm_cluster(cluster.clone());
                }
                Ok(Box::new(cpu))
            }
            ArchKind::Hexagon => {
                let mut cpu = HexagonVcpu::new(id, mem, self.hexagon_isa, self.hexagon_endian);
                if let Some(cluster) = self.hvm_cluster.get() {
                    cpu.attach_hvm_cluster(cluster.clone());
                }
                Ok(Box::new(cpu))
            }
            ArchKind::Riscv64 => {
                if self.machine == MachineFamily::Gsc {
                    if self.checkpoint_targets {
                        Ok(Box::new(GscVcpu::new_checkpoint_target(id, mem)?))
                    } else {
                        Ok(Box::new(GscVcpu::new(id, mem)))
                    }
                } else if let Some(platform) = self.riscv_platform.get() {
                    let config = self.riscv_config.unwrap_or_else(|| {
                        let mut config = RiscVConfig::rv64gc();
                        if platform.architectural_traps() {
                            // Firmware uses misa.H to discover the hypervisor
                            // register file and two-stage address translation.
                            config.isa.h = false;
                        }
                        config
                    });
                    Ok(Box::new(riscv::RiscVVcpu::new_in_platform(
                        id,
                        mem,
                        config,
                        platform.clone(),
                    )?))
                } else {
                    Ok(Box::new(riscv::RiscVVcpu::new_with_config(
                        id,
                        mem,
                        self.riscv_config.unwrap_or_else(RiscVConfig::rv64gc),
                    )))
                }
            }
            ArchKind::Aarch64 => match self.arm_cluster.get() {
                Some(cluster) => Ok(Box::new(aarch64::Aarch64Vcpu::new_in_cluster(
                    id,
                    mem,
                    cluster.clone(),
                )?)),
                None => Ok(Box::new(aarch64::Aarch64Vcpu::new(id, mem))),
            },
            ArchKind::CortexM => Ok(Box::new(cortex_m::CortexMVcpu::new(id, mem))),
            ArchKind::Armv5tej => {
                let board = match self.machine {
                    MachineFamily::IntegratorCp => Arm32BoardKind::IntegratorCp,
                    _ => Arm32BoardKind::VersatilePb,
                };
                let mut cpu =
                    crate::machine::versatilepb::Arm926BoardVcpu::new(id, board, mem, true);
                cpu.configure_isa(self.aarch32_isa);
                Ok(Box::new(cpu))
            }
            ArchKind::Armv7a => {
                let events = self.aarch32_events.get_or_init(Default::default);
                if self.machine == MachineFamily::S5l8900 {
                    let mut cpu = if self.checkpoint_targets {
                        S5L8900Vcpu::new_checkpoint_target(id, mem)?
                    } else {
                        S5L8900Vcpu::new(id, mem)
                    };
                    cpu.configure_fp_profile(self.aarch32_isa);
                    cpu.join_event_group(events);
                    Ok(Box::new(cpu))
                } else {
                    let mut cpu = Armv6Vcpu::new(id, mem);
                    cpu.configure_fp_profile(self.aarch32_isa);
                    cpu.join_event_group(events);
                    cpu.set_coordinated_jit(self.supports_coordinated_armv6_jit());
                    Ok(Box::new(cpu))
                }
            }
            _ => Err(Error::Emulator(format!(
                "Unsupported architecture: {:?}",
                self.arch
            ))),
        };
        if cpu.is_ok() {
            created.push(id);
        }
        cpu
    }

    fn set_irq_line(&self, irq: u32, level: bool) -> Result<()> {
        if self.arch == ArchKind::X86_64 {
            return self.software_ioapic.set_irq_line(irq, level);
        }
        if let Some(cluster) = self.arm_cluster.get() {
            return cluster.set_irq_line(irq, level);
        }
        if let Some(platform) = self.riscv_platform.get() {
            return platform.set_irq_line(irq, level);
        }
        if level {
            let mut pending = self.irq_pending.lock().unwrap();
            if !pending.contains(&irq) {
                pending.push(irq);
            }
        }
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
