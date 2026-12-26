//! Software virtual machines.
//!
//! Instruction semantics live in the guest ISA crates. This module selects the
//! adapter for a guest and board and exposes it through the VM contract. Each
//! guest family is compiled only when its feature is enabled.

use std::any::Any;
use std::sync::{Arc, Mutex};

use rax_config::kinds::{Arm32BoardKind, HexagonBoardKind};
#[cfg(feature = "guest-arm")]
use rax_contracts::CpuPowerRequest;
use rax_contracts::backend_context::BackendContexts;
use rax_contracts::{VCpu, Vm};
use rax_core::guest::{Aarch32Isa, ArchKind, Endianness, HexagonIsa};
use rax_core::{Error, Result};
#[cfg(feature = "guest-x86_64")]
use rax_devices_pc::ioapic::IoApic;
use rax_model_riscv::RiscVConfig;
use vm_memory::GuestMemoryMmap;

use crate::Backend;
use checkpoint_machine::MachineFamily;

#[cfg(feature = "guest-arm")]
mod arm;
mod checkpoint_machine;
mod excluded;
#[cfg(not(feature = "guest-hexagon"))]
pub use excluded::hexagon;
#[cfg(feature = "guest-hexagon")]
pub mod hexagon;
pub mod platform;
#[cfg(feature = "guest-riscv")]
mod riscv;

use platform::{ArmCluster, RiscvPlatform};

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
            riscv_config: Some(riscv_config),
            ..Self::new(arch, hexagon_isa, hexagon_endian)
        }
    }

    /// Select the 32-bit Arm instruction set exposed to the guest.
    pub fn with_aarch32_isa(mut self, isa: Aarch32Isa) -> Self {
        self.aarch32_isa = isa;
        self
    }

    /// Select a 32-bit Arm board. `None` keeps the `RAX_MACHINE` selection.
    pub fn with_arm_board(mut self, board: Option<Arm32BoardKind>) -> Self {
        self.arm_board = board;
        self
    }

    pub fn with_hexagon_board(mut self, board: Option<HexagonBoardKind>) -> Self {
        self.hexagon_board = board;
        self
    }

    /// Select the machine that wrote the saved private CPU records.
    ///
    /// Conflicting producers fail here, before any CPU is constructed.
    pub fn for_checkpoint(mut self, contexts: Option<&BackendContexts>) -> Result<Self> {
        #[cfg(feature = "guest-hexagon")]
        if contexts.is_some() && self.arch == ArchKind::Hexagon {
            self.hexagon_board = hexagon::resume_board(self.arch, self.hexagon_board, contexts)?;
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
        require_guest(self.arch)?;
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

/// The feature that compiles a guest, and whether this build enables it.
fn guest_feature(arch: ArchKind) -> (bool, &'static str) {
    match arch {
        ArchKind::X86_64 => (cfg!(feature = "guest-x86_64"), "guest-x86_64"),
        ArchKind::Hexagon => (cfg!(feature = "guest-hexagon"), "guest-hexagon"),
        ArchKind::Riscv64 => (cfg!(feature = "guest-riscv"), "guest-riscv"),
        ArchKind::Aarch64
        | ArchKind::Armv7a
        | ArchKind::Armv8a32
        | ArchKind::CortexM
        | ArchKind::CortexR
        | ArchKind::Armv5tej => (cfg!(feature = "guest-arm"), "guest-arm"),
    }
}

pub fn includes_guest(arch: ArchKind) -> bool {
    guest_feature(arch).0
}

/// Reject a guest whose CPU was left out of this build.
pub fn require_guest(arch: ArchKind) -> Result<()> {
    if includes_guest(arch) {
        return Ok(());
    }
    Err(excluded_guest(arch))
}

/// The error for work that needs a guest this build leaves out.
pub fn excluded_guest(arch: ArchKind) -> Error {
    let (_, feature) = guest_feature(arch);
    Error::InvalidConfig(format!(
        "{arch:?} guests are not included in this build (enable the {feature} feature)"
    ))
}

/// Emulated VM instance.
pub struct EmulatorVm {
    arch: ArchKind,
    machine: MachineFamily,
    aarch32_isa: Aarch32Isa,
    hexagon_monitor: bool,
    hexagon_isa: HexagonIsa,
    hexagon_endian: Endianness,
    riscv_config: Option<RiscVConfig>,
    checkpoint_targets: bool,
    created_cpus: Mutex<Vec<u32>>,
    irq_pending: Mutex<Vec<u32>>,
    #[cfg(feature = "guest-arm")]
    arm: arm::Shared,
    #[cfg(feature = "guest-hexagon")]
    hexagon: hexagon::Shared,
    #[cfg(feature = "guest-riscv")]
    riscv: riscv::Shared,
    #[cfg(feature = "guest-x86_64")]
    software_ioapic: crate::software_irq::SoftwareIoApic,
}

impl EmulatorVm {
    pub fn new(
        arch: ArchKind,
        hexagon_isa: HexagonIsa,
        hexagon_endian: Endianness,
        riscv_config: Option<RiscVConfig>,
    ) -> Self {
        EmulatorVm {
            arch,
            machine: MachineFamily::from_env(arch),
            aarch32_isa: Aarch32Isa::default(),
            hexagon_monitor: false,
            hexagon_isa,
            hexagon_endian,
            riscv_config,
            checkpoint_targets: false,
            created_cpus: Mutex::new(Vec::new()),
            irq_pending: Mutex::new(Vec::new()),
            #[cfg(feature = "guest-arm")]
            arm: Default::default(),
            #[cfg(feature = "guest-hexagon")]
            hexagon: Default::default(),
            #[cfg(feature = "guest-riscv")]
            riscv: Default::default(),
            #[cfg(feature = "guest-x86_64")]
            software_ioapic: Default::default(),
        }
    }

    /// AArch64 power and interrupt state, once the topology is configured.
    pub fn arm_cluster(&self) -> Option<Arc<ArmCluster>> {
        #[cfg(feature = "guest-arm")]
        return self.arm.cluster.get().cloned();
        #[cfg(not(feature = "guest-arm"))]
        None
    }

    /// CLINT, PLIC and firmware state, once the topology is configured.
    pub fn riscv_platform(&self) -> Option<Arc<RiscvPlatform>> {
        #[cfg(feature = "guest-riscv")]
        return self.riscv.platform.get().cloned();
        #[cfg(not(feature = "guest-riscv"))]
        None
    }

    /// Allow native A32 and T32 regions on a board while the VM coordinates
    /// its CPUs.
    ///
    /// CPUs read this once, so call it before creating them.
    pub fn enable_coordinated_aarch32_jit(&self) {
        #[cfg(feature = "guest-arm")]
        self.allow_coordinated_aarch32_jit();
    }

    pub fn supports_coordinated_aarch32_jit(&self) -> bool {
        #[cfg(feature = "guest-arm")]
        return self.arm.coordinated_aarch32_jit();
        #[cfg(not(feature = "guest-arm"))]
        false
    }

    /// Only the generic RV64 bare-metal machine resets every configured hart.
    /// Other boards retain their own power/reset and interrupt topology.
    pub fn boots_all_riscv_harts(&self) -> bool {
        self.arch == ArchKind::Riscv64 && self.machine == MachineFamily::Generic
    }

    /// Whether an interrupt topology shared by all CPUs has been configured.
    fn has_cluster(&self) -> bool {
        #[cfg(feature = "guest-arm")]
        if self.arm.cluster.get().is_some() {
            return true;
        }
        #[cfg(feature = "guest-riscv")]
        if self.riscv.platform.get().is_some() {
            return true;
        }
        false
    }

    /// CPUs share the topology, so it cannot change once one of them exists.
    #[cfg(any(
        feature = "guest-arm",
        feature = "guest-hexagon",
        feature = "guest-riscv"
    ))]
    fn require_no_cpus(&self) -> Result<()> {
        let created = self
            .created_cpus
            .lock()
            .map_err(|_| Error::Emulator("CPU topology lock poisoned".into()))?;
        if !created.is_empty() {
            return Err(Error::InvalidConfig(
                "CPU topology must precede vCPU creation".into(),
            ));
        }
        Ok(())
    }

    #[cfg(any(feature = "guest-arm", feature = "guest-riscv"))]
    fn require_new_cluster(&self) -> Result<()> {
        self.require_no_cpus()?;
        if self.has_cluster() {
            return Err(Error::InvalidConfig(
                "CPU topology is already configured".into(),
            ));
        }
        Ok(())
    }
}

impl Vm for EmulatorVm {
    #[cfg(feature = "guest-x86_64")]
    fn x86_firmware_identity(&self) -> Result<Option<(u32, u32)>> {
        if self.arch != ArchKind::X86_64 {
            return Ok(None);
        }
        let (eax, _, _, edx) = rax_model_x86_64::system::evaluate_cpuid(1, 0, Default::default());
        Ok(Some((eax, edx)))
    }

    #[cfg(feature = "guest-x86_64")]
    fn bind_software_ioapic(&self, controller: Arc<Mutex<IoApic>>) -> Result<()> {
        if self.arch != ArchKind::X86_64 {
            return Err(Error::InvalidConfig(
                "software I/O APIC requires an x86 PC".into(),
            ));
        }
        self.software_ioapic.bind(controller)
    }

    fn configure_cpu_topology(&self, count: u8, ram_end: u64) -> Result<()> {
        match self.arch {
            #[cfg(feature = "guest-hexagon")]
            ArchKind::Hexagon => self.configure_hexagon_topology(count, ram_end),
            #[cfg(feature = "guest-arm")]
            ArchKind::Aarch64 => self.configure_arm_cluster(count, ram_end),
            #[cfg(feature = "guest-riscv")]
            ArchKind::Riscv64 if self.boots_all_riscv_harts() => {
                self.configure_riscv_platform(count, ram_end)
            }
            _ => Ok(()),
        }
    }

    fn firmware_shutdown(&self) -> Result<bool> {
        #[cfg(feature = "guest-arm")]
        if self
            .arm
            .cluster
            .get()
            .is_some_and(|cluster| cluster.shutdown())
        {
            return Ok(true);
        }
        #[cfg(feature = "guest-riscv")]
        if self
            .riscv
            .platform
            .get()
            .is_some_and(|platform| platform.shutdown())
        {
            return Ok(true);
        }
        Ok(false)
    }

    #[cfg(feature = "guest-arm")]
    fn take_cpu_power_requests(&self) -> Result<Vec<CpuPowerRequest>> {
        match self.arm.cluster.get() {
            Some(cluster) => cluster.pending_requests(),
            None => Ok(Vec::new()),
        }
    }

    #[cfg(feature = "guest-arm")]
    fn complete_cpu_start(&self, id: u32) -> Result<()> {
        self.arm
            .cluster
            .get()
            .ok_or_else(|| Error::InvalidConfig("missing AArch64 topology".into()))?
            .complete_start(id)
    }

    #[cfg(feature = "guest-arm")]
    fn complete_cpu_stop(&self, id: u32) -> Result<()> {
        match self.arm.cluster.get() {
            Some(cluster) => cluster.complete_stop(id),
            None => Ok(()),
        }
    }

    fn create_vcpu(&self, id: u32, mem: Arc<GuestMemoryMmap>) -> Result<Box<dyn VCpu>> {
        let mut created = self
            .created_cpus
            .lock()
            .map_err(|_| Error::Emulator("CPU topology lock poisoned".into()))?;
        if self.has_cluster() && created.contains(&id) {
            let architecture = if self.arch == ArchKind::Aarch64 {
                "AArch64"
            } else {
                "RISC-V"
            };
            return Err(Error::InvalidConfig(format!(
                "{architecture} CPU id already exists"
            )));
        }
        let cpu: Box<dyn VCpu> = match self.arch {
            #[cfg(feature = "guest-x86_64")]
            ArchKind::X86_64 => {
                let mut cpu = rax_isa_x86_64::X86_64Vcpu::new(id, mem);
                cpu.set_vector_enable_checks(true);
                Box::new(cpu)
            }
            #[cfg(feature = "guest-hexagon")]
            ArchKind::Hexagon => self.create_hexagon_vcpu(id, mem, &created)?,
            #[cfg(feature = "guest-riscv")]
            ArchKind::Riscv64 => self.create_riscv_vcpu(id, mem)?,
            #[cfg(feature = "guest-arm")]
            ArchKind::Aarch64 | ArchKind::Armv7a | ArchKind::Armv5tej | ArchKind::CortexM => {
                self.create_arm_vcpu(id, mem)?
            }
            _ => {
                return Err(Error::Emulator(format!(
                    "Unsupported architecture: {:?}",
                    self.arch
                )));
            }
        };
        created.push(id);
        Ok(cpu)
    }

    fn set_irq_line(&self, irq: u32, level: bool) -> Result<()> {
        #[cfg(feature = "guest-x86_64")]
        if self.arch == ArchKind::X86_64 {
            return self.software_ioapic.set_irq_line(irq, level);
        }
        #[cfg(feature = "guest-arm")]
        if let Some(cluster) = self.arm.cluster.get() {
            return cluster.set_irq_line(irq, level);
        }
        #[cfg(feature = "guest-riscv")]
        if let Some(platform) = self.riscv.platform.get() {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Every architecture either belongs to this build or names its feature.
    #[test]
    fn missing_guests_are_rejected_before_a_vm_exists() {
        for (arch, included, feature) in [
            (
                ArchKind::X86_64,
                cfg!(feature = "guest-x86_64"),
                "guest-x86_64",
            ),
            (
                ArchKind::Hexagon,
                cfg!(feature = "guest-hexagon"),
                "guest-hexagon",
            ),
            (
                ArchKind::Riscv64,
                cfg!(feature = "guest-riscv"),
                "guest-riscv",
            ),
            (ArchKind::Aarch64, cfg!(feature = "guest-arm"), "guest-arm"),
            (ArchKind::Armv7a, cfg!(feature = "guest-arm"), "guest-arm"),
            (ArchKind::Armv5tej, cfg!(feature = "guest-arm"), "guest-arm"),
            (ArchKind::CortexM, cfg!(feature = "guest-arm"), "guest-arm"),
        ] {
            let backend = EmulatorBackend::new(arch, HexagonIsa::default(), Endianness::Little);
            match backend.create_vm() {
                Ok(_) => assert!(included, "{arch:?} was created without {feature}"),
                Err(Error::InvalidConfig(message)) => {
                    assert!(!included, "{arch:?}: {message}");
                    assert!(message.contains(feature), "{arch:?}: {message}");
                }
                Err(error) => panic!("{arch:?}: {error}"),
            }
        }
    }
}
