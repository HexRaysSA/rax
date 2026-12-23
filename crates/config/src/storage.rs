//! Configured PCI raw-image attachments and immutable source identities.

use rax_core::error::{Error, Result};
use rax_devices_core::block_image::{BlockImage, ImageMode, MAX_IMAGE_BYTES};
use rax_digest::{OverlappedSha256, Sha256};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Default per-image admission budget (4 GiB); loaded images are fully resident.
pub const DEFAULT_IMAGE_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Selected guest write policy for an attached raw image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
#[serde(rename_all = "snake_case")]
pub enum ImageAccess {
    ReadOnly,
    ReadWrite,
    #[default]
    CopyOnWrite,
}

impl From<ImageAccess> for ImageMode {
    fn from(mode: ImageAccess) -> Self {
        match mode {
            ImageAccess::ReadOnly => Self::ReadOnly,
            ImageAccess::ReadWrite => Self::ReadWrite,
            ImageAccess::CopyOnWrite => Self::CopyOnWrite,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
/// Source length and SHA-256 over the captured file bytes.
pub struct ImageIdentity {
    pub bytes: u64,
    pub sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
/// Canonical source, access policy, byte budget and captured content identity.
pub struct ImageAttachment {
    pub path: PathBuf,
    pub mode: ImageAccess,
    pub max_bytes: u64,
    pub identity: ImageIdentity,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
/// Optional image bindings for the existing x86 PCI controllers.
pub struct StorageConfig {
    pub nvme: Option<ImageAttachment>,
    pub ahci: Option<ImageAttachment>,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidConfig(message.into())
}

impl ImageAttachment {
    /// Resolve canonical path and hash the bounded source under a shared lock.
    /// This does not open a writable descriptor or modify image bytes.
    pub fn capture(path: impl AsRef<Path>, mode: ImageAccess, max_bytes: u64) -> Result<Self> {
        if max_bytes == 0 || max_bytes > MAX_IMAGE_BYTES {
            return Err(invalid("image budget must be between 1 byte and 64 GiB"));
        }
        let path = path.as_ref().canonicalize()?;
        if !std::fs::metadata(&path)?.is_file() {
            return Err(invalid("image path is not a regular file"));
        }
        let mut file = std::fs::File::open(&path)?;
        file.try_lock_shared().map_err(std::io::Error::from)?;
        let size = file.metadata()?.len();
        if size == 0 || size % 512 != 0 || size > max_bytes {
            return Err(invalid(
                "image must be nonempty, sector-aligned and within its byte budget",
            ));
        }
        let mut hasher = Sha256::new();
        let mut bytes = 0u64;
        let mut scratch = [0; 64 * 1024];
        loop {
            let count = match file.read(&mut scratch) {
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            };
            if count == 0 {
                break;
            }
            bytes = bytes
                .checked_add(count as u64)
                .ok_or_else(|| invalid("image byte count overflow"))?;
            if bytes > max_bytes {
                return Err(invalid("image grew beyond its byte budget"));
            }
            hasher.update(&scratch[..count]);
        }
        if bytes != size || file.metadata()?.len() != size {
            return Err(invalid("image size changed during identity capture"));
        }
        Ok(Self {
            path,
            mode,
            max_bytes,
            identity: ImageIdentity {
                bytes,
                sha256: hasher.finalize(),
            },
        })
    }

    /// Validate a serialized record without opening its source file.
    pub fn validate_metadata(&self) -> Result<()> {
        if !self.path.is_absolute()
            || self.max_bytes == 0
            || self.max_bytes > MAX_IMAGE_BYTES
            || self.identity.bytes == 0
            || self.identity.bytes % 512 != 0
            || self.identity.bytes > self.max_bytes
        {
            return Err(invalid("invalid recorded storage image metadata"));
        }
        Ok(())
    }

    /// Bind the loaded bytes to the captured identity before exposing a device.
    pub fn open(&self) -> Result<BlockImage> {
        self.validate_metadata()?;
        let mut hasher = LoadHasher::new(self.identity.bytes);
        let image =
            BlockImage::open_observed(&self.path, self.mode.into(), self.max_bytes, |chunk| {
                hasher.update(chunk);
            })?;
        if image.len() as u64 != self.identity.bytes || hasher.finalize() != self.identity.sha256 {
            return Err(invalid(format!(
                "storage image identity changed: {}",
                self.path.display()
            )));
        }
        Ok(image)
    }
}

/// Hashes an image while it loads.
enum LoadHasher {
    /// Hashes the loaded bytes in place.
    Caller(Sha256),
    /// Copies the loaded bytes, so that a second thread can hash them while the
    /// load goes on.
    Overlapped(OverlappedSha256),
}

impl LoadHasher {
    /// Shortest image in bytes that is copied for a second thread. For shorter
    /// messages [`OverlappedSha256`] does not start one.
    const MIN_OVERLAPPED_BYTES: u64 = 4 * 1024 * 1024;

    /// `image_bytes` is the expected length of the image.
    fn new(image_bytes: u64) -> Self {
        if image_bytes < Self::MIN_OVERLAPPED_BYTES {
            Self::Caller(Sha256::new())
        } else {
            Self::Overlapped(OverlappedSha256::new(image_bytes))
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        match self {
            Self::Caller(hasher) => hasher.update(bytes),
            Self::Overlapped(hasher) => {
                for chunk in bytes.chunks(OverlappedSha256::CHUNK) {
                    let Ok(_) = hasher.fill(|buffer| {
                        buffer[..chunk.len()].copy_from_slice(chunk);
                        Ok::<_, Infallible>(chunk.len())
                    });
                }
            }
        }
    }

    fn finalize(self) -> [u8; 32] {
        match self {
            Self::Caller(hasher) => hasher.finalize(),
            Self::Overlapped(hasher) => hasher.finalize(),
        }
    }
}

impl StorageConfig {
    /// Whether a configured controller has an image attachment.
    pub fn has_images(&self) -> bool {
        self.nvme.is_some() || self.ahci.is_some()
    }

    pub fn validate_metadata(&self) -> Result<()> {
        for image in [&self.nvme, &self.ahci].into_iter().flatten() {
            image.validate_metadata()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn saved_image_length_must_fit_the_budget_in_whole_sectors() {
        let mut image = ImageAttachment {
            path: std::env::current_dir().unwrap().join("unopened.img"),
            mode: ImageAccess::ReadOnly,
            max_bytes: 512,
            identity: ImageIdentity {
                bytes: 512,
                sha256: [0; 32],
            },
        };

        image.validate_metadata().unwrap();
        for bytes in [0, 511, 1024] {
            image.identity.bytes = bytes;
            assert!(image.validate_metadata().is_err());
        }
    }

    /// One sector, several chunks, and enough bytes to be hashed on a second
    /// thread. The last two end with a partial chunk.
    const LENGTHS: [usize; 3] = [512, 3 * 64 * 1024 + 512, 5 * 1024 * 1024 + 512];

    struct Source {
        path: PathBuf,
        bytes: Vec<u8>,
    }

    impl Source {
        fn new(length: usize) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "rax-attachment-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let bytes = (0..length)
                .map(|i| (i as u8).wrapping_mul(37) ^ (i >> 9) as u8 ^ (i >> 16) as u8)
                .collect();
            std::fs::write(&path, &bytes).unwrap();
            Self { path, bytes }
        }

        /// Records the present contents with room for another megabyte.
        fn capture(&self) -> ImageAttachment {
            let budget = self.bytes.len() as u64 + 1024 * 1024;
            ImageAttachment::capture(&self.path, ImageAccess::ReadOnly, budget).unwrap()
        }

        fn rejection(&self, attachment: &ImageAttachment) -> String {
            attachment.open().unwrap_err().to_string()
        }
    }

    impl Drop for Source {
        fn drop(&mut self) {
            std::fs::remove_file(&self.path).unwrap();
        }
    }

    #[test]
    fn an_unchanged_image_opens_with_its_bytes_in_every_mode() {
        for length in LENGTHS {
            let source = Source::new(length);
            let mut attachment = source.capture();
            assert_eq!(attachment.identity.sha256, Sha256::digest(&source.bytes));
            for (access, mode) in [
                (ImageAccess::ReadOnly, ImageMode::ReadOnly),
                (ImageAccess::ReadWrite, ImageMode::ReadWrite),
                (ImageAccess::CopyOnWrite, ImageMode::CopyOnWrite),
            ] {
                attachment.mode = access;
                let image = attachment.open().unwrap();
                assert!(*image == *source.bytes, "{length} bytes, {access:?}");
                assert_eq!(image.mode(), mode);
            }
        }
    }

    #[test]
    fn one_changed_byte_in_any_chunk_changes_the_identity() {
        for length in LENGTHS {
            let source = Source::new(length);
            let attachment = source.capture();
            for at in [0, length / 2, length - 1] {
                let mut changed = source.bytes.clone();
                changed[at] ^= 1;
                std::fs::write(&source.path, &changed).unwrap();
                let error = source.rejection(&attachment);
                assert!(
                    error.contains("storage image identity changed"),
                    "byte {at} of {length}: {error}"
                );
            }
            std::fs::write(&source.path, &source.bytes).unwrap();
            attachment.open().unwrap();
        }
    }

    #[test]
    fn a_shorter_or_longer_image_changes_the_identity() {
        for length in LENGTHS {
            let source = Source::new(length);
            let mut attachment = source.capture();

            let longer = [source.bytes.as_slice(), &[0; 512]].concat();
            std::fs::write(&source.path, &longer).unwrap();
            let error = source.rejection(&attachment);
            assert!(error.contains("storage image identity changed"), "{error}");

            // The digest alone does not suffice: the lengths must agree too.
            attachment.identity.sha256 = Sha256::digest(&longer);
            let error = source.rejection(&attachment);
            assert!(error.contains("storage image identity changed"), "{error}");

            if length > 512 {
                std::fs::write(&source.path, &source.bytes[..length - 512]).unwrap();
                let error = source.rejection(&attachment);
                assert!(error.contains("storage image identity changed"), "{error}");
            }
        }
    }

    #[test]
    fn errors_of_the_load_precede_a_changed_identity() {
        let source = Source::new(LENGTHS[2]);
        let mut attachment = source.capture();
        attachment.identity.sha256 = [0; 32];
        let error = source.rejection(&attachment);
        assert!(error.contains("storage image identity changed"), "{error}");

        let holder = BlockImage::open(&source.path, ImageMode::ReadWrite, MAX_IMAGE_BYTES).unwrap();
        let locked = BlockImage::open(&source.path, ImageMode::ReadOnly, MAX_IMAGE_BYTES);
        assert_eq!(
            source.rejection(&attachment),
            Error::from(locked.unwrap_err()).to_string()
        );
        drop(holder);

        for length in [0, 1000, attachment.max_bytes as usize + 512] {
            std::fs::write(&source.path, vec![0; length]).unwrap();
            let error = source.rejection(&attachment);
            assert!(
                error.contains("image must be a nonempty sector-aligned regular file"),
                "{length} bytes: {error}"
            );
        }

        attachment.path.set_extension("absent");
        let Error::Io(error) = attachment.open().unwrap_err() else {
            panic!("a missing image is an I/O error");
        };
        assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
    }
}
