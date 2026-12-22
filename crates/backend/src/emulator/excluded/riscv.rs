//! Stand-ins for the RISC-V interrupt, timer and firmware state shared by harts.

use std::sync::{Arc, Mutex};

use rax_contracts::backend_context::BackendContext;
use rax_core::guest::ArchKind;
use rax_core::timing::ClockState;
use rax_core::{Error, Result};
use rax_devices::interconnect::bus::MmioRange;
use rax_devices::peripheral::serial::Serial16550;
use rax_state::snapshot::CpuState;

use crate::emulator::excluded_guest;

fn excluded() -> Error {
    excluded_guest(ArchKind::Riscv64)
}

/// No RISC-V platform exists without the `guest-riscv` feature.
pub enum Platform {}

impl Platform {
    pub fn enabled(&self) -> bool {
        match *self {}
    }

    pub fn shutdown(&self) -> bool {
        match *self {}
    }

    pub fn bind_serial(&self, _serial: Arc<Mutex<Serial16550>>) -> Result<()> {
        match *self {}
    }

    pub fn queue_uart_input(&self, _bytes: &[u8]) -> Result<bool> {
        match *self {}
    }

    pub fn owns_uart(&self, _address: u64, _size: usize) -> bool {
        match *self {}
    }

    pub fn write_uart(&self, _address: u64, _bytes: &[u8]) -> Result<bool> {
        match *self {}
    }

    pub fn publish_uart_write(&self) -> Result<()> {
        match *self {}
    }

    pub fn controller_ranges(&self) -> Vec<MmioRange> {
        match *self {}
    }

    pub fn checkpoint(&self) -> Result<Option<PlatformCheckpoint>> {
        match *self {}
    }

    pub fn checkpoint_with<T>(
        &self,
        _capture: impl FnOnce(Option<PlatformCheckpoint>) -> Result<T>,
    ) -> Result<T> {
        match *self {}
    }

    pub fn validate_checkpoint(&self, _saved: Option<&PlatformCheckpoint>) -> Result<()> {
        match *self {}
    }

    pub fn restore_with<T>(
        &self,
        _saved: Option<PlatformCheckpoint>,
        _commit: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        match *self {}
    }
}

/// Saved platform state, which only a build with `guest-riscv` can read.
#[derive(Clone)]
pub enum PlatformCheckpoint {}

impl PlatformCheckpoint {
    pub fn decode<const LIMIT: usize>(_bytes: &[u8]) -> Result<Self> {
        Err(excluded())
    }

    pub fn encode(&self, _limit: usize) -> Result<Vec<u8>> {
        match *self {}
    }

    pub fn validate(&self, _count: usize, _ram_end: u64) -> Result<()> {
        match *self {}
    }

    pub fn validate_uart(&self, _serial: &Serial16550) -> Result<()> {
        match *self {}
    }

    pub fn plic_enabled(&self) -> bool {
        match *self {}
    }

    pub fn sv39_enabled(&self) -> bool {
        match *self {}
    }

    pub fn project_cpu(
        &self,
        _hart: usize,
        _clock: &ClockState,
        _private: Option<&BackendContext>,
    ) -> Result<(CpuState, BackendContext)> {
        match *self {}
    }
}

/// Saved hart records need the RISC-V CPU to decode them.
pub fn checkpoint_profiles(_raw: &[u8]) -> Result<([bool; 3], bool)> {
    Err(excluded())
}
