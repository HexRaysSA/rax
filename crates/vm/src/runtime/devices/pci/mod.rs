//! Typed optional PCI ownership and atomic device-set state replacement.
//!
//! The PC board defines the endpoints and their addresses. This module opens
//! their images, connects the I/O workers and the interrupt sink, and captures
//! and restores the whole set.
use crate::config::StorageConfig;
use crate::machine::x86_64::pc::pci::{AHCI_PCI_IRQ, Endpoints, NVME_PCI_IRQ};
use crate::memory::reservations::DeviceMemory;
use rax_core::error::{Error, Result};
use rax_devices::audio::ac97;
use rax_devices::network::e1000;
use rax_devices::pci::{self, PciIrqSink};
use rax_devices::storage::image::BlockImage;
use rax_devices::storage::io_pool::IoPoolHandle;
use rax_devices::storage::{ahci, nvme};
use rax_devices::usb::uhci;
use std::sync::{Arc, Mutex, MutexGuard};
use vm_memory::GuestMemoryMmap;

pub use crate::snapshot::{PciDeviceCheckpoint, PciEndpointCheckpoint};

/// Retains typed handles to exactly the models registered behind the bridge.
/// Capture/restore hold the bridge lock before taking endpoint locks, matching
/// MMIO/PIO dispatch. Callers must separately quiesce CPUs/RAM writers and must
/// not retain a bridge guard while calling these methods.
pub struct PciDevices {
    bridge: Arc<Mutex<pci::PciStub>>,
    memory: Arc<GuestMemoryMmap>,
    topology: pci::PciCheckpoint,
    endpoints: Option<Endpoints>,
}
impl std::fmt::Debug for PciDevices {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PciDevices")
            .field("optional_endpoints", &self.endpoints.is_some())
            .finish_non_exhaustive()
    }
}
fn state_error(error: std::io::Error) -> Error {
    Error::Emulator(format!("PCI checkpoint: {error}"))
}
fn locked<T>(value: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    value
        .lock()
        .map_err(|_| Error::Emulator("PCI state lock poisoned".to_string()))
}
impl PciDevices {
    /// Build the same firmware-assigned bridge/endpoints as the x86 runtime.
    pub fn new(
        memory: Arc<GuestMemoryMmap>,
        storage: &StorageConfig,
        enabled: bool,
    ) -> Result<Self> {
        let bridge = Arc::new(Mutex::new(pci::PciStub::new()));
        if enabled {
            Self::attach(&bridge, memory, storage)
        } else if storage.has_images() {
            Err(Error::InvalidConfig(
                "PCI images require enabled optional endpoints".to_string(),
            ))
        } else {
            Self::bridge_only(bridge, memory)
        }
    }
    /// Access the actual runtime bridge for config/PIO/MMIO dispatch.
    pub fn bridge(&self) -> Arc<Mutex<pci::PciStub>> {
        self.bridge.clone()
    }

    /// Attach the VMM's async I/O worker pool handle and PCI interrupt sink.
    pub(in crate::runtime) fn attach_runtime_services(
        &self,
        io_pool: IoPoolHandle,
        irq_sink: Option<Arc<dyn PciIrqSink>>,
    ) {
        if let Some(sink) = &irq_sink {
            if let Ok(mut bridge) = self.bridge.lock() {
                bridge.set_irq_sink(sink.clone());
            }
        }
        if let Some(e) = &self.endpoints {
            if let Ok(mut slot) = e.io_pool.lock() {
                *slot = Some(io_pool);
            }
            if let Some(sink) = irq_sink {
                if let Ok(mut nvme) = e.nvme.lock() {
                    let s = sink.clone();
                    nvme.attach_irq_callback(Arc::new(move |asserted| {
                        s.set_intx(NVME_PCI_IRQ, asserted);
                    }));
                }
                if let Ok(mut ahci) = e.ahci.lock() {
                    ahci.attach_irq_callback(Arc::new(move |asserted| {
                        sink.set_intx(AHCI_PCI_IRQ, asserted);
                    }));
                }
            }
        }
    }
    pub(in crate::runtime) fn bridge_only(
        bridge: Arc<Mutex<pci::PciStub>>,
        memory: Arc<GuestMemoryMmap>,
    ) -> Result<Self> {
        let topology = locked(&bridge)?.checkpoint().map_err(state_error)?;
        Ok(Self {
            bridge,
            memory,
            topology,
            endpoints: None,
        })
    }
    /// Capture a consistent bridge/endpoint boundary without running DMA. This
    /// does not serialize or stop independent guest-memory writers.
    pub fn checkpoint(&self) -> Result<PciDeviceCheckpoint> {
        self.checkpoint_with(Ok)
    }
    /// Retain every endpoint guard while the caller captures CPU/controller/RAM
    /// state. Endpoint DMA takes its device lock before the physical domain.
    pub(in crate::runtime) fn checkpoint_with<T>(
        &self,
        capture: impl FnOnce(PciDeviceCheckpoint) -> Result<T>,
    ) -> Result<T> {
        let bridge = locked(&self.bridge)?;
        bridge
            .validate_checkpoint(&self.topology)
            .map_err(state_error)?;
        let state = bridge.checkpoint().map_err(state_error)?;
        match &self.endpoints {
            None => capture(PciDeviceCheckpoint {
                bridge: state,
                endpoints: None,
            }),
            Some(e) => {
                let net = locked(&e.e1000)?;
                let usb = locked(&e.uhci)?;
                let nvme = locked(&e.nvme)?;
                let ahci = locked(&e.ahci)?;
                let ac97 = locked(&e.ac97)?;
                capture(PciDeviceCheckpoint {
                    bridge: state,
                    endpoints: Some(PciEndpointCheckpoint {
                        e1000: net.checkpoint().map_err(state_error)?,
                        uhci: usb.checkpoint().map_err(state_error)?,
                        nvme: nvme.checkpoint().map_err(state_error)?,
                        ahci: ahci.checkpoint().map_err(state_error)?,
                        ac97: ac97.checkpoint().map_err(state_error)?,
                    }),
                })
            }
        }
    }
    /// Validate every endpoint into detached candidates before changing live
    /// state. Bridge restore is atomic; all endpoint assignments after it are
    /// infallible. Restore performs no DMA or external-file write/reopen.
    pub fn restore_checkpoint(&self, checkpoint: PciDeviceCheckpoint) -> Result<()> {
        self.restore_checkpoint_with(checkpoint, || Ok(()))
    }
    /// Admit all candidates and obtain every live PCI lock before calling the
    /// represented CPU/RAM/device commit. No PCI mutation occurs if it fails.
    pub(in crate::runtime) fn restore_checkpoint_with<T>(
        &self,
        checkpoint: PciDeviceCheckpoint,
        commit: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        match (&self.endpoints, checkpoint.endpoints) {
            (None, None) => {
                let mut bridge = locked(&self.bridge)?;
                bridge
                    .validate_checkpoint(&self.topology)
                    .map_err(state_error)?;
                bridge.restore_checkpoint_with(checkpoint.bridge, commit, state_error)
            }
            (Some(e), Some(state)) => {
                let mut net = e1000::E1000::default();
                net.restore_checkpoint(state.e1000).map_err(state_error)?;
                let mut usb = uhci::Uhci::new(0);
                usb.restore_checkpoint(state.uhci).map_err(state_error)?;
                let memory = DeviceMemory::new(self.memory.clone());
                let mut n = nvme::NvmeController::new(0, memory.clone(), Vec::new());
                n.restore_checkpoint(state.nvme).map_err(state_error)?;
                let mut a = ahci::AhciController::new(0, memory, Vec::new());
                a.restore_checkpoint(state.ahci).map_err(state_error)?;
                let mut audio = ac97::Ac97::new();
                audio.restore_checkpoint(state.ac97).map_err(state_error)?;
                if usb.base() != 0 || n.mmio_base() != 0 || a.mmio_base() != 0 {
                    return Err(Error::InvalidConfig(
                        "PCI checkpoint endpoint origin must be BAR-relative zero".to_string(),
                    ));
                }
                let mut bridge = locked(&self.bridge)?;
                bridge
                    .validate_checkpoint(&self.topology)
                    .map_err(state_error)?;
                let mut net_live = locked(&e.e1000)?;
                let mut usb_live = locked(&e.uhci)?;
                let mut n_live = locked(&e.nvme)?;
                let mut a_live = locked(&e.ahci)?;
                let mut audio_live = locked(&e.ac97)?;
                let result =
                    bridge.restore_checkpoint_with(checkpoint.bridge, commit, state_error)?;
                if let Some(cb) = n_live.irq_callback() {
                    n.attach_irq_callback(cb);
                }
                if let Some(cb) = a_live.irq_callback() {
                    a.attach_irq_callback(cb);
                }
                *net_live = net;
                *usb_live = usb;
                *n_live = n;
                *a_live = a;
                *audio_live = audio;
                Ok(result)
            }
            _ => Err(Error::InvalidConfig(
                "PCI checkpoint optional-endpoint topology mismatch".to_string(),
            )),
        }
    }
    pub(in crate::runtime) fn attach(
        pci: &Arc<std::sync::Mutex<pci::PciStub>>,
        mem: Arc<vm_memory::GuestMemoryMmap>,
        storage: &crate::config::StorageConfig,
    ) -> Result<Self> {
        Self::attach_with_slot_offset(pci, mem, storage, 0)
    }

    pub(in crate::runtime) fn attach_with_slot_offset(
        pci: &Arc<std::sync::Mutex<pci::PciStub>>,
        mem: Arc<vm_memory::GuestMemoryMmap>,
        storage: &crate::config::StorageConfig,
        slot_offset: u8,
    ) -> Result<Self> {
        let n = match &storage.nvme {
            Some(image) => image.open()?,
            None => BlockImage::from_bytes(Vec::new()),
        };
        let a = match &storage.ahci {
            Some(image) => image.open()?,
            None => BlockImage::from_bytes(Vec::new()),
        };
        Self::attach_images(pci, mem, n, a, slot_offset)
    }
    /// Register the same fixed endpoints with empty detached images. A private
    /// resume constructor imports the verified checkpoint before exposing the VM.
    pub(in crate::runtime) fn attach_detached(
        pci: &Arc<Mutex<pci::PciStub>>,
        mem: Arc<GuestMemoryMmap>,
    ) -> Result<Self> {
        Self::attach_detached_with_slot_offset(pci, mem, 0)
    }

    pub(in crate::runtime) fn attach_detached_with_slot_offset(
        pci: &Arc<Mutex<pci::PciStub>>,
        mem: Arc<GuestMemoryMmap>,
        slot_offset: u8,
    ) -> Result<Self> {
        Self::attach_images(
            pci,
            mem,
            BlockImage::from_bytes(Vec::new()),
            BlockImage::from_bytes(Vec::new()),
            slot_offset,
        )
    }
    fn attach_images(
        pci: &Arc<Mutex<pci::PciStub>>,
        mem: Arc<GuestMemoryMmap>,
        nvme_image: BlockImage,
        ahci_image: BlockImage,
        slot_offset: u8,
    ) -> Result<Self> {
        let mut bridge = pci
            .lock()
            .map_err(|_| Error::Emulator("pci bridge lock poisoned".to_string()))?;
        let endpoints = Endpoints::attach_at_slot_offset(
            &mut bridge,
            &mem,
            nvme_image,
            ahci_image,
            slot_offset,
        );
        let topology = bridge.checkpoint().map_err(state_error)?;
        drop(bridge);
        Ok(Self {
            bridge: pci.clone(),
            memory: mem,
            topology,
            endpoints: Some(endpoints),
        })
    }
}

#[cfg(test)]
mod checkpoint_commit_tests;
#[cfg(test)]
mod topology_tests;
