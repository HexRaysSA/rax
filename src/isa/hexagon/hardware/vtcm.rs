//! Board VTCM is ordinary physical memory, not a byte-wide MMIO device.
//! Keep it in the guest RAM map so packet logs, DMA, peer threads and
//! snapshots use the same backing. See HVX V69 §3.2 and the V66G_1024
//! and V68N_1024 configuration tables in QEMU hw/hexagon.
use super::Hardware;
use crate::config::Endianness;
use crate::error::{Error, Result};
use std::ops::Range;
use std::sync::{Arc, Weak};
use vm_memory::{GuestAddress, GuestMemory, GuestMemoryMmap, GuestRegionMmap};

#[derive(Clone, Copy)]
pub(super) struct Geometry {
    pub base: u32,
    pub size: u32,
    pub bank_width: u32,
}

impl Hardware {
    pub(super) fn vtcm(&self) -> Option<Geometry> {
        self.devices.as_ref()?;
        match self.get(29) & 0xff {
            0x66 | 0x67 => Some(Geometry {
                base: 0xd820_0000,
                size: 256 << 10,
                bank_width: 0,
            }),
            0x68 | 0x69 => Some(Geometry {
                base: 0xd840_0000,
                size: 4 << 20,
                bank_width: 0x1f1f_1f1f,
            }),
            _ => None,
        }
    }

    /// Physical byte interval to supply when using a custom SMIR memory.
    /// The end address is exclusive. Standalone hardware has no board VTCM.
    pub fn vtcm_range(&self) -> Option<Range<u64>> {
        let geometry = self.vtcm()?;
        let base = u64::from(geometry.base);
        Some(base..base + u64::from(geometry.size))
    }
}

/// Keep the caller's identity separate from the potentially wider bus map.
/// Only the first successful binding may allocate a bank.
#[derive(Debug)]
pub(super) struct Binding {
    source: Weak<GuestMemoryMmap>,
    endian: Endianness,
    pub bus: Arc<GuestMemoryMmap>,
}

impl Binding {
    pub(super) fn new(
        hw: &Hardware,
        source: &Arc<GuestMemoryMmap>,
        endian: Endianness,
    ) -> Result<Self> {
        let mut bus = source.clone();
        if let Some(geometry) = hw.vtcm() {
            let at = GuestAddress(geometry.base.into());
            let bytes = geometry.size as usize;
            if !source.check_range(at, bytes) {
                // Insertion rejects any partial overlap. Never shadow or
                // discard an existing mapping supplied by the embedder.
                let bank = GuestRegionMmap::from_range(at, bytes, None)?;
                let extended = source.insert_region(Arc::new(bank)).map_err(|why| {
                    Error::InvalidConfig(format!("cannot map Hexagon VTCM at {at:?}: {why}"))
                })?;
                bus = Arc::new(extended);
            }
        }
        Ok(Self {
            source: Arc::downgrade(source),
            endian,
            bus,
        })
    }

    pub(super) fn matches(&self, source: &Arc<GuestMemoryMmap>, endian: Endianness) -> bool {
        self.source.ptr_eq(&Arc::downgrade(source)) && self.endian == endian
    }
}
