//! The console, timer and interrupt controllers that each board gives the VM.
//!
//! Base checkpoints store a 16550, a PIT, both PICs and the local APIC of CPU 0
//! for every guest. All boards therefore create these devices and register the
//! timer and controller ranges, including boards whose hardware has none of
//! them.

use std::sync::{Arc, Mutex};

use super::x86_64::pc::PcDevices;
use crate::config::BackendKind;
use rax_core::error::Result;
use rax_devices::bus::{IoBus, IoDevice, IoRange, MmioBus, MmioRange};
use rax_devices::interrupt::lapic::{LAPIC_BASE, LAPIC_SIZE, LapicDevice, LocalApic};
use rax_devices::interrupt::pic::{DualPic, MasterPicDevice, SlavePicDevice};
use rax_devices::serial::pl011::Pl011;
use rax_devices::serial::uart16550::{Serial16550, SerialMmioDevice};
use rax_devices::soc::s3c64xx::S3cUart;
use rax_devices::timer::pit::Pit;

pub(crate) const SERIAL_BASE: u16 = 0x3f8;
pub(crate) const PL011_MMIO_LEN: u64 = 0x1000;

/// Choices of the VM that affect how a board creates its devices.
pub struct BoardSetup<'a> {
    pub backend: BackendKind,
    /// The CPU comes from outside the backend and does not read the ARM926 input.
    pub external_cpu: bool,
    /// Devices returned by `Machine::setup_owned_devices`.
    pub pc: Option<&'a PcDevices>,
}

/// Devices that a board has created and registered. The VM owns them, attaches
/// them to its CPUs and stores them in checkpoints.
pub struct BoardDevices {
    pub serial: Arc<Mutex<Serial16550>>,
    /// Console of the AArch64 board.
    pub pl011: Option<Arc<Mutex<Pl011>>>,
    /// Console of the S3C64xx and S5L8900 boards, served by the memory bridge of
    /// the CPU.
    pub s3c_uart: Option<Arc<Mutex<S3cUart>>>,
    /// Host input for the console of an ARM926 board.
    pub arm926_rx: Option<Arc<Mutex<Vec<u8>>>>,
    pub pit: Arc<Mutex<Pit>>,
    pub pic: Arc<Mutex<DualPic>>,
    /// Local APIC of CPU 0.
    pub lapic: Arc<Mutex<LocalApic>>,
}

impl BoardDevices {
    /// Create the devices of a board whose console is the 16550, and give it an
    /// MMIO window if the board has a console address.
    pub(super) fn with_uart(
        uart_base: Option<u64>,
        setup: &BoardSetup<'_>,
        io_bus: &mut IoBus,
        mmio_bus: &mut MmioBus,
    ) -> Result<Self> {
        let serial = create_uart(uart_base);
        if let Some(base) = uart_base {
            mmio_bus.register(
                MmioRange { base, len: 8 },
                Box::new(SerialMmioDevice::new(serial.clone())),
            )?;
        }
        Self::connect(serial, setup, io_bus, mmio_bus)
    }

    /// Create the devices of a board that has another console at `uart_base`.
    /// The 16550 keeps that address for checkpoints but has no window.
    pub(super) fn with_other_console(
        uart_base: Option<u64>,
        setup: &BoardSetup<'_>,
        io_bus: &mut IoBus,
        mmio_bus: &mut MmioBus,
    ) -> Result<Self> {
        Self::connect(create_uart(uart_base), setup, io_bus, mmio_bus)
    }

    fn connect(
        serial: Arc<Mutex<Serial16550>>,
        setup: &BoardSetup<'_>,
        io_bus: &mut IoBus,
        mmio_bus: &mut MmioBus,
    ) -> Result<Self> {
        let pit = Arc::new(Mutex::new(if setup.backend == BackendKind::Kvm {
            Pit::new_unprogrammed()
        } else {
            Pit::new()
        }));
        let pic = Arc::new(Mutex::new(DualPic::new()));

        io_bus.register(
            IoRange { base: 0x40, len: 4 },
            Box::new(PitDevice { pit: pit.clone() }),
        )?;
        io_bus.register(
            IoRange { base: 0x20, len: 2 },
            Box::new(MasterPicDevice::new(pic.clone())),
        )?;
        io_bus.register(
            IoRange { base: 0xA0, len: 2 },
            Box::new(SlavePicDevice::new(pic.clone())),
        )?;

        let lapic = Arc::new(Mutex::new(LocalApic::new(0)));
        mmio_bus.register(
            MmioRange {
                base: LAPIC_BASE,
                len: LAPIC_SIZE,
            },
            Box::new(LapicDevice::new(lapic.clone())),
        )?;

        Ok(Self {
            serial,
            pl011: None,
            s3c_uart: None,
            arm926_rx: None,
            pit,
            pic,
            lapic,
        })
    }
}

fn create_uart(mmio_base: Option<u64>) -> Arc<Mutex<Serial16550>> {
    let mut serial = Serial16550::new(SERIAL_BASE);
    if let Some(base) = mmio_base {
        serial.set_mmio_base(base);
    }
    Arc::new(Mutex::new(serial))
}

/// PIT ports backed by the device that the VM also services and checkpoints.
struct PitDevice {
    pit: Arc<Mutex<Pit>>,
}

impl IoDevice for PitDevice {
    fn read(&mut self, port: u16) -> u8 {
        if let Ok(mut pit) = self.pit.lock() {
            pit.read(port)
        } else {
            0xFF
        }
    }

    fn write(&mut self, port: u16, value: u8) {
        if let Ok(mut pit) = self.pit.lock() {
            pit.write(port, value);
        }
    }
}
