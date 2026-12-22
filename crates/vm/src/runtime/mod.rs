//! The running virtual machine: ownership of its devices, processors and buses,
//! and the modules that execute, stop, save and debug it.

#[cfg(feature = "debug")]
use std::sync::mpsc::TryRecvError;
use std::sync::{Arc, MutexGuard};

use tracing::{debug, info};
use vm_memory::Bytes;

use crate::backend::Vm;
use crate::backend::emulator::EmulatorVm;
use crate::backend::emulator::platform::{ArmCluster, RiscvPlatform};
#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
use crate::backend::kvm::KvmVm;
use crate::config::{ArchKind, BackendKind, CheckpointConfig, VmConfig};
#[cfg(feature = "debug")]
use crate::debug::gdb::{self, GdbCommand, GdbResponse, VmmGdbChannels};
use crate::devices::bus::{IoBus, IoDevice, MmioBus, MmioRange};
use crate::devices::lapic::{IpiRequest, IpiTarget, LAPIC_BASE, LAPIC_SIZE, LocalApic};
use crate::devices::pic::DualPic;
use crate::devices::pit::Pit;
use crate::devices::pl011::Pl011;
use crate::devices::s3c64xx::S3cUart;
use crate::devices::serial::Serial16550;
use crate::error::{Error, Result};
use crate::machine::{self, BootInfo, Machine};
use crate::memory::GuestMemoryWrapper;
use crate::snapshot::{DeviceState, Snapshot, SnapshotConfig};
use crate::vcpu::{CpuState, VCpu, VcpuExit};
use rax_host::console::{Console, ConsoleAction, ESCAPE_HELP};
use rax_host::terminal::RawTty;

mod checkpoint;
mod construction;
mod coordinator;
#[cfg(feature = "debug")]
mod debugger;
mod devices;
mod execution;
mod interrupts;
mod parallel;
mod power;
mod startup;
mod timing;

pub use devices::pci as pci_state;

use checkpoint::CHECKPOINT_SIGNAL;
#[cfg(unix)]
use checkpoint::sigusr1_handler;
use construction::ConstructionMode;
use devices::bus_owner::BusOwner;
use devices::pci::PciDevices;
use devices::{PCI_MMIO_AP_BASE, PL011_MMIO_LEN, SERIAL_BASE, mmio, port_io};
use interrupts::serial::publish_native_serial_irq;

pub struct Vmm {
    timing_context: Arc<crate::timing::TimingContext>,
    #[cfg(all(feature = "hvf", target_os = "macos", target_arch = "x86_64"))]
    intel_resume_clock: Option<u64>,
    /// Typed ownership of the x86 bridge and every optional endpoint.
    pci_devices: Option<PciDevices>,
    pc_devices: Option<crate::machine::pc::PcDevices>,
    vm: Arc<dyn Vm>,
    backend_kind: BackendKind,
    hvf_parallel_vcpus: bool,
    threading_mode: crate::config::ThreadingMode,
    tso_policy: crate::config::TsoPolicy,
    quantum: u64,
    io_pool: crate::devices::io_pool::AsyncIoPool,
    guest_mem: GuestMemoryWrapper,
    io_bus: BusOwner<IoBus>,
    mmio_bus: BusOwner<MmioBus>,
    serial: Arc<std::sync::Mutex<Serial16550>>,
    /// PL011 console device (AArch64 machines only).
    pl011: Option<Arc<std::sync::Mutex<Pl011>>>,
    /// Samsung S3C UART console device (ARMv6 machines only).
    s3c_uart: Option<Arc<std::sync::Mutex<S3cUart>>>,
    /// Shared host-to-guest console RX queue for ARM926EJ-S (`versatilepb` / `integratorcp`) boards.
    arm926_rx: Option<Arc<std::sync::Mutex<Vec<u8>>>>,
    pit: Arc<std::sync::Mutex<Pit>>,
    pic: Arc<std::sync::Mutex<DualPic>>,
    lapic: Arc<std::sync::Mutex<LocalApic>>,
    /// One owner per configured CPU; element zero aliases the legacy BSP view.
    local_apics: Vec<Arc<std::sync::Mutex<LocalApic>>>,
    /// Per-vCPU asynchronous wakeup handles (retained across parallel runs).
    vcpu_kicks: Vec<Arc<crate::sync::VcpuKick>>,
    vcpus: Vec<Box<dyn VCpu>>,
    coordinator: coordinator::ExecutionCoordinator,
    machine: Box<dyn Machine>,
    boot_info: BootInfo,
    serial_mmio_base: Option<u64>,
    serial_irq: Option<u32>,
    /// GDB server channels (when --features debug and --gdb is used).
    #[cfg(feature = "debug")]
    gdb_channels: Option<VmmGdbChannels>,
    /// GDB server thread handle.
    #[cfg(feature = "debug")]
    gdb_thread: Option<gdb::OwnedServer>,
    /// Whether in single-step mode for GDB.
    #[cfg(feature = "debug")]
    gdb_single_step: bool,
    #[cfg(feature = "debug")]
    debugger: debugger::State,
    /// Whether GDB requested a stop.
    #[cfg(feature = "debug")]
    gdb_stopped: bool,
    /// Internal debugger execute breakpoints.
    #[cfg(feature = "debug")]
    gdb_breakpoints: std::collections::HashSet<u64>,
    /// Wait for GDB connection before starting.
    #[cfg(feature = "debug")]
    wait_gdb: bool,
    /// Snapshot configuration
    snapshot_config: Option<SnapshotConfig>,
    /// Retirement count of the last successful automatic checkpoint.
    last_snapshot_insn: u64,
    /// Machine-defining configuration embedded in checkpoints this VM writes.
    checkpoint_config: CheckpointConfig,
    /// Where hotkey/signal-triggered checkpoints are written.
    snapshot_out: std::path::PathBuf,
}

impl Vmm {
    /// Bind this VM's timing domain in explicitly managed worker threads.
    /// Worker contexts are not inherited implicitly across thread creation.
    pub fn timing_context(&self) -> &Arc<crate::timing::TimingContext> {
        &self.timing_context
    }

    pub fn boot_info(&self) -> &BootInfo {
        &self.boot_info
    }

    pub fn retired_units(&self) -> u64 {
        self.coordinator.retired
    }

    pub fn arm926_input(&mut self, event: crate::host::board::Command) -> Result<()> {
        self.vcpus
            .first_mut()
            .ok_or_else(|| Error::InvalidConfig("no vCPU".into()))?
            .arm926_input(event)
    }

    pub fn guest_mem(&self) -> &GuestMemoryWrapper {
        &self.guest_mem
    }

    pub fn machine(&self) -> &dyn Machine {
        self.machine.as_ref()
    }

    /// Compatibility accessor for callers using the previous terminology.
    pub fn arch(&self) -> &dyn Machine {
        self.machine()
    }
}

#[cfg(feature = "debug")]
impl Drop for Vmm {
    fn drop(&mut self) {
        // Cancel pending owner-response waits before joining the transport.
        // Guest/backend resources remain alive until this shutdown completes.
        drop(self.gdb_channels.take());
        drop(self.gdb_thread.take());
    }
}

// These tests build machines or saved records for more than one guest.
#[cfg(all(test, feature = "all-guests"))]
mod tests;
