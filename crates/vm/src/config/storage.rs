//! Resolve configured image paths and overrides from TOML, CLI and saved metadata.

use super::{CliConfig, FileConfig, MemorySize};
pub use rax_config::storage::{
    DEFAULT_IMAGE_BYTES, ImageAccess, ImageAttachment, ImageIdentity, StorageConfig,
};
use rax_core::error::{Error, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
/// One image table from a TOML configuration.
pub struct FileImageConfig {
    pub path: PathBuf,
    pub mode: Option<ImageAccess>,
    pub max_bytes: Option<MemorySize>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
/// Typed TOML image tables; unknown names are errors.
pub struct FileStorageConfig {
    pub nvme: Option<FileImageConfig>,
    pub ahci: Option<FileImageConfig>,
    pub ide_primary: Option<FileImageConfig>,
    pub cdrom: Option<FileImageConfig>,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidConfig(message.into())
}

pub(super) fn from_checkpoint(previous: &StorageConfig, cli: &CliConfig) -> Result<StorageConfig> {
    if cli.nvme_image.is_none()
        && cli.nvme_image_mode.is_none()
        && cli.nvme_image_limit.is_none()
        && cli.ahci_image.is_none()
        && cli.ahci_image_mode.is_none()
        && cli.ahci_image_limit.is_none()
    {
        return Ok(previous.clone());
    }
    let file = |a: &ImageAttachment| FileImageConfig {
        path: a.path.clone(),
        mode: Some(a.mode),
        max_bytes: Some(MemorySize(a.max_bytes)),
    };
    from_sources(
        cli,
        &FileConfig {
            storage: Some(FileStorageConfig {
                nvme: previous.nvme.as_ref().map(file),
                ahci: previous.ahci.as_ref().map(file),
                ide_primary: None,
                cdrom: None,
            }),
            ..Default::default()
        },
    )
}

pub(super) fn from_sources(cli: &CliConfig, file: &FileConfig) -> Result<StorageConfig> {
    fn one(
        name: &str,
        path: Option<&Path>,
        mode: Option<ImageAccess>,
        budget: Option<MemorySize>,
        file: Option<&FileImageConfig>,
    ) -> Result<Option<ImageAttachment>> {
        let path = path.or_else(|| file.map(|f| f.path.as_path()));
        let mode = mode.or_else(|| file.and_then(|f| f.mode));
        let budget = budget.or_else(|| file.and_then(|f| f.max_bytes));
        let Some(path) = path else {
            if mode.is_some() || budget.is_some() {
                return Err(invalid(format!(
                    "{name} image mode/budget requires an image path"
                )));
            }
            return Ok(None);
        };
        ImageAttachment::capture(
            path,
            mode.unwrap_or_default(),
            budget.map_or(DEFAULT_IMAGE_BYTES, MemorySize::bytes),
        )
        .map(Some)
    }
    let input = file.storage.as_ref();
    Ok(StorageConfig {
        nvme: one(
            "NVMe",
            cli.nvme_image.as_deref(),
            cli.nvme_image_mode,
            cli.nvme_image_limit,
            input.and_then(|s| s.nvme.as_ref()),
        )?,
        ahci: one(
            "AHCI",
            cli.ahci_image.as_deref(),
            cli.ahci_image_mode,
            cli.ahci_image_limit,
            input.and_then(|s| s.ahci.as_ref()),
        )?,
    })
}

pub(super) fn resolve_ide_and_cdrom(
    cli: &CliConfig,
    file: &FileConfig,
) -> Result<(Option<ImageAttachment>, Option<ImageAttachment>)> {
    let input = file.storage.as_ref();
    let ide_file = input.and_then(|s| s.ide_primary.as_ref());
    let ide_path = cli
        .ide_image
        .as_deref()
        .or_else(|| ide_file.map(|f| f.path.as_path()));
    let ide_mode = cli.ide_image_mode.or_else(|| ide_file.and_then(|f| f.mode));
    let ide_budget = cli
        .ide_image_limit
        .or_else(|| ide_file.and_then(|f| f.max_bytes));
    let ide_primary = match ide_path {
        Some(path) => Some(ImageAttachment::capture(
            path,
            ide_mode.unwrap_or_default(),
            ide_budget.map_or(DEFAULT_IMAGE_BYTES, MemorySize::bytes),
        )?),
        None => {
            if ide_mode.is_some() || ide_budget.is_some() {
                return Err(invalid(
                    "IDE image mode/budget requires an --ide-image path",
                ));
            }
            None
        }
    };

    let cdrom_file = input.and_then(|s| s.cdrom.as_ref());
    let cdrom_path = cli
        .cdrom
        .as_deref()
        .or(file.cdrom.as_deref())
        .or_else(|| cdrom_file.map(|f| f.path.as_path()));
    let cdrom = match cdrom_path {
        Some(path) => {
            let budget = cdrom_file
                .and_then(|f| f.max_bytes)
                .map_or(DEFAULT_IMAGE_BYTES, MemorySize::bytes);
            let attachment = ImageAttachment::capture(path, ImageAccess::ReadOnly, budget)?;
            if attachment.identity.bytes % 2048 != 0 {
                return Err(invalid(
                    "CD-ROM image length must be a multiple of 2,048 bytes",
                ));
            }
            Some(attachment)
        }
        None => None,
    };

    Ok((ide_primary, cdrom))
}
