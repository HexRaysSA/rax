//! Concurrent read-shared device bus for parallel vCPU dispatch, with
//! exclusive write access for construction and stopped checkpoint settling.
use crate::devices::bus::{IoBus, MmioBus};
use crate::error::{Error, Result};
use std::sync::{Arc, RwLock, RwLockReadGuard};

pub(super) struct BusOwner<T> {
    bus: Arc<RwLock<T>>,
}

impl<T> BusOwner<T> {
    pub(super) fn new(bus: T) -> Self {
        Self {
            bus: Arc::new(RwLock::new(bus)),
        }
    }

    pub(super) fn shared(&self) -> Arc<RwLock<T>> {
        self.bus.clone()
    }

    pub(super) fn get_mut(&mut self) -> Result<&mut T> {
        Arc::get_mut(&mut self.bus)
            .ok_or_else(|| Error::Emulator("VMM device bus has active shared readers".into()))?
            .get_mut()
            .map_err(|_| Error::Emulator("VMM device bus ownership poisoned".into()))
    }

    /// Acquire shared read access to the bus topology so parallel vCPU threads
    /// can dispatch to independent devices concurrently.
    pub(super) fn read_lock(&self) -> Result<RwLockReadGuard<'_, T>> {
        self.bus
            .read()
            .map_err(|_| Error::Emulator("VMM device bus ownership poisoned".into()))
    }

    /// Called before checkpoint device/RAM publication locks. The caller owns
    /// a stopped VMM and releases its CPU owner before invoking this callback.
    /// This private owner is neither cloneable nor exposed to device models;
    /// a callback cannot reenter this same bus through another safe alias.
    pub(super) fn with_stopped<R>(&self, operation: impl FnOnce(&mut T) -> Result<R>) -> Result<R> {
        let mut bus = self
            .bus
            .write()
            .map_err(|_| Error::Emulator("VMM device bus ownership poisoned".into()))?;
        operation(&mut bus)
    }
}

impl BusOwner<IoBus> {
    pub(super) fn register(
        &mut self,
        range: crate::devices::bus::IoRange,
        device: Box<dyn crate::devices::bus::IoDevice>,
    ) -> Result<()> {
        self.get_mut()?.register(range, device)
    }

    pub(super) fn read(&mut self, port: u16, bytes: &mut [u8]) -> Result<()> {
        self.get_mut()?.read(port, bytes)
    }
    pub(super) fn write(&mut self, port: u16, bytes: &[u8]) -> Result<()> {
        self.get_mut()?.write(port, bytes)
    }
}

impl BusOwner<MmioBus> {
    pub(super) fn register(
        &mut self,
        range: crate::devices::bus::MmioRange,
        device: Box<dyn crate::devices::bus::MmioDevice>,
    ) -> Result<()> {
        self.get_mut()?.register(range, device)
    }

    pub(super) fn ranges(&self) -> Result<Vec<crate::devices::bus::MmioRange>> {
        self.with_stopped(|bus| Ok(bus.ranges()))
    }

    pub(super) fn read(&mut self, address: u64, bytes: &mut [u8]) -> Result<()> {
        self.get_mut()?.read(address, bytes)
    }
    pub(super) fn write(&mut self, address: u64, bytes: &[u8]) -> Result<()> {
        self.get_mut()?.write(address, bytes)
    }
}
