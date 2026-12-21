//! Deduplicated immutable bytes referenced by CPU and machine checkpoint images.

#[cfg(feature = "compression")]
mod wire;
#[cfg(feature = "compression")]
pub use wire::{MAX_SECTION, ResourcesSnapshot};

use rax_core::error::{Error, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::Arc;

pub const BOOT_CDROM_RESOURCE: u32 = 1;
pub const PC_DEVICE_BYTES_RESOURCE: u32 = 2;
pub const GSC_STATE_RESOURCE: u32 = 3;
pub const GSC_AP_FLASH_RESOURCE: u32 = 4;
pub const S5L_STATE_RESOURCE: u32 = 5;
pub const S5L_NAND_RESOURCE: u32 = 6;
pub const MAX_S5L_STATE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_GSC_STATE_BYTES: usize = 64 * 1024 * 1024;

const MAX_RESOURCES: usize = 1024;
const MAX_TOTAL: u64 = 64 * 1024 * 1024 * 1024;

fn invalid(message: impl std::fmt::Display) -> Error {
    Error::Emulator(format!("checkpoint resources: {message}"))
}

/// The reported RAM/media budget excludes the separately admitted RAM padding.
pub fn remaining_budget(memory: u64, media: u64) -> Result<u64> {
    MAX_TOTAL
        .checked_sub(memory)
        .and_then(|remaining| remaining.checked_sub(media))
        .ok_or_else(|| invalid("RAM plus media exceeds bundle budget"))
}

/// Identity includes the resource's interpretation and complete byte content.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ResourceKey {
    kind: u32,
    size: u64,
    digest: [u8; 32],
}

impl ResourceKey {
    pub fn kind(self) -> u32 {
        self.kind
    }

    pub fn size(self) -> u64 {
        self.size
    }

    pub fn sha256(self) -> [u8; 32] {
        self.digest
    }

    pub fn validate(self) -> Result<()> {
        if ![
            BOOT_CDROM_RESOURCE,
            PC_DEVICE_BYTES_RESOURCE,
            GSC_STATE_RESOURCE,
            GSC_AP_FLASH_RESOURCE,
            S5L_STATE_RESOURCE,
            S5L_NAND_RESOURCE,
        ]
        .contains(&self.kind)
            || self.size > MAX_TOTAL
            || (self.kind == S5L_STATE_RESOURCE
                && !(9..=MAX_S5L_STATE_BYTES as u64).contains(&self.size))
            || (self.kind == S5L_NAND_RESOURCE && self.size < 6329)
            || (self.kind == GSC_STATE_RESOURCE
                && !(9..=MAX_GSC_STATE_BYTES as u64).contains(&self.size))
        {
            return Err(invalid("unknown resource kind or excessive size"));
        }
        Ok(())
    }
}

/// A backend's immutable source binding. Empty media remain distinct from none.
#[derive(Clone)]
pub struct CheckpointResource {
    key: ResourceKey,
    bytes: Arc<Vec<u8>>,
}

impl CheckpointResource {
    pub fn boot_cdrom(bytes: Arc<Vec<u8>>) -> Result<Self> {
        Self::from_bytes(BOOT_CDROM_RESOURCE, bytes)
    }

    /// Immutable checkpoint bytes copied into a mutable device owner on restore.
    pub fn pc_device_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_bytes(PC_DEVICE_BYTES_RESOURCE, Arc::new(bytes))
    }

    pub fn gsc_state(bytes: Vec<u8>) -> Result<Self> {
        Self::from_bytes(GSC_STATE_RESOURCE, Arc::new(bytes))
    }

    pub fn gsc_ap_flash(bytes: Arc<Vec<u8>>) -> Result<Self> {
        Self::from_bytes(GSC_AP_FLASH_RESOURCE, bytes)
    }

    pub fn s5l_state(bytes: Vec<u8>) -> Result<Self> {
        Self::from_bytes(S5L_STATE_RESOURCE, Arc::new(bytes))
    }

    pub fn s5l_nand(bytes: Vec<u8>) -> Result<Self> {
        Self::from_bytes(S5L_NAND_RESOURCE, Arc::new(bytes))
    }

    fn from_bytes(kind: u32, bytes: Arc<Vec<u8>>) -> Result<Self> {
        if bytes.len() as u64 > MAX_TOTAL {
            return Err(invalid("resource exceeds size limit"));
        }
        let key = ResourceKey {
            kind,
            size: bytes.len() as u64,
            digest: Sha256::digest(bytes.as_slice()).into(),
        };
        key.validate()?;
        Ok(Self { key, bytes })
    }

    pub fn key(&self) -> ResourceKey {
        self.key
    }
}

/// Verified bytes shared by immutable bindings and copied into mutable owners.
#[derive(Default)]
pub struct PreparedResources {
    entries: BTreeMap<ResourceKey, Arc<Vec<u8>>>,
}

impl PreparedResources {
    /// Admit existing immutable bindings without compressing or copying media.
    pub fn from_bindings(resources: Vec<CheckpointResource>) -> Result<Self> {
        let mut entries: BTreeMap<ResourceKey, Arc<Vec<u8>>> = BTreeMap::new();
        let mut total = 0u64;
        for resource in resources {
            resource.key.validate()?;
            if let Some(bytes) = entries.get(&resource.key) {
                if !Arc::ptr_eq(bytes, &resource.bytes) && **bytes != *resource.bytes {
                    return Err(invalid("conflicting content for one resource identity"));
                }
            } else {
                total = total
                    .checked_add(resource.key.size)
                    .ok_or_else(|| invalid("size overflow"))?;
                if entries.len() == MAX_RESOURCES || total > MAX_TOTAL {
                    return Err(invalid("resource count or aggregate exceeds limit"));
                }
                entries.insert(resource.key, resource.bytes);
            }
        }
        Ok(Self { entries })
    }

    pub fn resolve(&self, key: ResourceKey) -> Result<Arc<Vec<u8>>> {
        self.entries
            .get(&key)
            .cloned()
            .ok_or_else(|| invalid("missing resource binding"))
    }

    pub fn keys(&self) -> impl Iterator<Item = ResourceKey> + '_ {
        self.entries.keys().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn existing_binding_preparation_retains_the_original_arc_without_reencoding() {
        let bytes = Arc::new(vec![0xa5; 2048]);
        let binding = CheckpointResource::boot_cdrom(bytes.clone()).unwrap();
        let key = binding.key();
        let prepared = PreparedResources::from_bindings(vec![binding.clone(), binding]).unwrap();
        assert_eq!(prepared.keys().count(), 1);
        assert!(Arc::ptr_eq(&prepared.resolve(key).unwrap(), &bytes));
        assert_eq!(
            PreparedResources::from_bindings(Vec::new())
                .unwrap()
                .keys()
                .count(),
            0
        );
    }
}
