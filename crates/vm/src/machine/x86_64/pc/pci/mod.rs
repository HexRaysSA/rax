//! Optional PCI endpoints of the PC: slots, BARs, I/O ports and interrupt lines.
//!
//! The firmware tables and the guest see fixed addresses, and checkpoints store
//! the configuration space of every function. The VM runtime owns the attached
//! models, their I/O workers and their interrupt sink.

mod windows;

use std::sync::{Arc, Mutex};

use vm_memory::GuestMemoryMmap;

use self::windows::{Ac97NabmWindow, Ac97NamWindow, AsyncAhciMmio, AsyncNvmeMmio};
use super::PCI_MMIO_AP_BASE;
use crate::memory::reservations::DeviceMemory;
use rax_devices::audio::ac97::Ac97;
use rax_devices::bus::{SharedIoDevice, SharedMmioDevice};
use rax_devices::network::e1000::E1000;
use rax_devices::pci::{Bar, ConfigSpace, PciStub};
use rax_devices::storage::ahci::AhciController;
use rax_devices::storage::image::BlockImage;
use rax_devices::storage::io_pool::IoPoolHandle;
use rax_devices::storage::nvme::NvmeController;
use rax_devices::usb::uhci::Uhci;

/// PCI INTx IRQ lines assigned to optional storage controllers.
pub(crate) const NVME_PCI_IRQ: u8 = 11;
pub(crate) const AHCI_PCI_IRQ: u8 = 10;

/// Typed handles to the models registered behind the bridge.
pub(crate) struct Endpoints {
    pub(crate) e1000: Arc<Mutex<E1000>>,
    pub(crate) uhci: Arc<Mutex<Uhci>>,
    pub(crate) nvme: Arc<Mutex<NvmeController<DeviceMemory>>>,
    pub(crate) ahci: Arc<Mutex<AhciController<DeviceMemory>>>,
    pub(crate) ac97: Arc<Mutex<Ac97>>,
    /// Workers for storage commands. Controllers run them inline until the
    /// runtime fills this slot.
    pub(crate) io_pool: Arc<Mutex<Option<IoPoolHandle>>>,
}

impl Endpoints {
    /// Create all endpoints and attach them to `bridge` in slot order, which is
    /// also the order of the functions in a checkpoint.
    pub(crate) fn attach(
        bridge: &mut PciStub,
        mem: &Arc<GuestMemoryMmap>,
        nvme_image: BlockImage,
        ahci_image: BlockImage,
    ) -> Self {
        Self::attach_at_slot_offset(bridge, mem, nvme_image, ahci_image, 0)
    }

    /// Create all optional endpoints and attach them starting at device slot
    /// `1 + slot_offset` (`00:01.0..00:05.0` when `slot_offset == 0`;
    /// `00:03.0..00:07.0` in real-firmware mode where `00:01.x` is PIIX3/4 and
    /// `00:02.0` is StdVGA).
    pub(crate) fn attach_at_slot_offset(
        bridge: &mut PciStub,
        mem: &Arc<GuestMemoryMmap>,
        nvme_image: BlockImage,
        ahci_image: BlockImage,
        slot_offset: u8,
    ) -> Self {
        // Intel 82540EM (e1000) NIC — BAR0 is a 128 KiB MMIO register block.
        let mac = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
        let mut e1000_cfg = ConfigSpace::device(0x8086, 0x100E, 0x02_00_00, 0x00);
        e1000_cfg.set_bar(0, Bar::mem32(0x2_0000));
        e1000_cfg.set_u32(0x10, PCI_MMIO_AP_BASE as u32);
        e1000_cfg.set_u16(0x04, 0x0006); // memory-space + bus-master enable
        e1000_cfg.set_u8(0x3d, 0x01); // interrupt pin INTA#
        let e1000 = Arc::new(Mutex::new(E1000::new(mac)));
        bridge.attach_mmio(
            0,
            1 + slot_offset,
            0,
            e1000_cfg,
            0,
            Box::new(SharedMmioDevice::new(e1000.clone())),
        );

        // Intel PIIX-style UHCI USB controller — BAR4 is a 32-byte I/O window.
        let mut uhci_cfg = ConfigSpace::device(0x8086, 0x7020, 0x0C_03_00, 0x00);
        uhci_cfg.set_bar(4, Bar::io(0x20));
        uhci_cfg.set_u32(0x10 + 4 * 4, 0x0000_C001); // I/O base 0xC000 (bit0 = I/O)
        uhci_cfg.set_u16(0x04, 0x0001); // I/O-space enable
        let uhci = Arc::new(Mutex::new(Uhci::new(0)));
        bridge.attach_pio(
            0,
            2 + slot_offset,
            0,
            uhci_cfg,
            4,
            Box::new(SharedIoDevice::new(uhci.clone())),
        );

        let io_pool: Arc<Mutex<Option<IoPoolHandle>>> = Arc::new(Mutex::new(None));

        // NVMe controller — BAR0 is an 8 KiB MMIO register block.
        let nvme = Arc::new(Mutex::new(NvmeController::with_image(
            0,
            DeviceMemory::new(mem.clone()),
            nvme_image,
        )));
        let mut nvme_cfg = ConfigSpace::device(0x8086, 0x5845, 0x01_08_02, 0x00);
        nvme_cfg.set_bar(0, Bar::mem32(0x2000));
        nvme_cfg.set_u32(0x10, (PCI_MMIO_AP_BASE + 0x10_0000) as u32);
        nvme_cfg.set_u16(0x04, 0x0006); // memory-space + bus-master enable
        nvme_cfg.set_u8(0x3c, NVME_PCI_IRQ);
        nvme_cfg.set_u8(0x3d, 0x01); // INTA#
        bridge.attach_mmio(
            0,
            3 + slot_offset,
            0,
            nvme_cfg,
            0,
            Box::new(AsyncNvmeMmio {
                dev: nvme.clone(),
                io_pool: io_pool.clone(),
            }),
        );

        // AHCI SATA controller — ABAR (BAR5) is an 8 KiB MMIO block.
        let ahci = Arc::new(Mutex::new(AhciController::with_image(
            0,
            DeviceMemory::new(mem.clone()),
            ahci_image,
        )));
        let mut ahci_cfg = ConfigSpace::device(0x8086, 0x2922, 0x01_06_01, 0x00);
        ahci_cfg.set_bar(5, Bar::mem32(0x2000));
        ahci_cfg.set_u32(0x10 + 5 * 4, (PCI_MMIO_AP_BASE + 0x20_0000) as u32);
        ahci_cfg.set_u16(0x04, 0x0006);
        ahci_cfg.set_u8(0x3c, AHCI_PCI_IRQ);
        ahci_cfg.set_u8(0x3d, 0x01); // INTA#
        bridge.attach_mmio(
            0,
            4 + slot_offset,
            0,
            ahci_cfg,
            5,
            Box::new(AsyncAhciMmio {
                dev: ahci.clone(),
                io_pool: io_pool.clone(),
            }),
        );

        // Intel ICH AC'97 audio — BAR0 = NAM (256 B), BAR1 = NABM (64 B).
        let ac97 = Arc::new(Mutex::new(Ac97::new()));
        let mut ac97_cfg = ConfigSpace::device(0x8086, 0x2415, 0x04_01_00, 0x00);
        ac97_cfg.set_bar(0, Bar::io(0x100));
        ac97_cfg.set_bar(1, Bar::io(0x40));
        ac97_cfg.set_u32(0x10, 0x0000_D001); // NAM  @ I/O 0xD000
        ac97_cfg.set_u32(0x14, 0x0000_D101); // NABM @ I/O 0xD100
        ac97_cfg.set_u16(0x04, 0x0001); // I/O-space enable
        bridge.attach_pio(
            0,
            5 + slot_offset,
            0,
            ac97_cfg.clone(),
            0,
            Box::new(Ac97NamWindow(ac97.clone())),
        );
        bridge.attach_pio(
            0,
            5 + slot_offset,
            0,
            ac97_cfg,
            1,
            Box::new(Ac97NabmWindow(ac97.clone())),
        );

        Self {
            e1000,
            uhci,
            nvme,
            ahci,
            ac97,
            io_pool,
        }
    }
}
