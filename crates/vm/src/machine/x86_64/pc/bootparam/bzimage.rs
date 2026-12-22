//! The bzImage container: real-mode setup sectors that hold the setup header,
//! followed by the protected-mode kernel.

use std::io;
use std::ops::Range;

use rax_core::error::{Error, Result};
use vm_memory::{Address, GuestAddress, GuestMemoryMmap};

use super::{BootImage, LOADED_HIGH, SetupHeader, field};

const SIGNATURE: [u8; 4] = *b"HdrS";
/// The first protocol version with a setup header.
const MIN_VERSION: u16 = 0x0200;
const SECTOR_BYTES: u64 = 512;
/// Meaning of `setup_sects == 0`, kept by the protocol for old kernels.
const DEFAULT_SETUP_SECTS: u8 = 4;

/// A bzImage whose header RAX accepts.
///
/// The CRC, `syssize` and the payload fields are not examined: everything after
/// the setup sectors is the kernel.
pub struct BzImage<'a> {
    image: &'a BootImage,
    header: SetupHeader,
    kernel: Range<u64>,
}

impl<'a> BzImage<'a> {
    pub fn detect(image: &BootImage) -> io::Result<bool> {
        image.has_magic(field::HEADER as u64, SIGNATURE)
    }

    /// Reads and checks the setup header.
    ///
    /// The setup sectors span at least 1024 bytes, so an image that ends inside
    /// the header has no kernel and is rejected instead of being zero-filled.
    pub fn parse(image: &'a BootImage) -> Result<Self> {
        let header_end = (field::SETUP_SECTS + SetupHeader::BYTES) as u64;
        if image.len() < header_end {
            return Err(Error::KernelLoad(format!(
                "bzImage has {} bytes and ends inside its setup header",
                image.len()
            )));
        }
        let mut header = SetupHeader::default();
        image
            .read_at(field::SETUP_SECTS as u64, &mut header.0)
            .map_err(|error| {
                Error::KernelLoad(format!("failed to read bzImage setup header: {error}"))
            })?;

        if header.header() != SIGNATURE {
            return Err(Error::KernelLoad("bzImage lacks its HdrS signature".into()));
        }
        let version = header.version();
        if version < MIN_VERSION {
            return Err(Error::KernelLoad(format!(
                "bzImage boot protocol {version:#06x} is older than {MIN_VERSION:#06x}"
            )));
        }
        if header.loadflags() & LOADED_HIGH == 0 {
            return Err(Error::KernelLoad(
                "bzImage kernel must load below 1 MiB (LOADED_HIGH is clear)".into(),
            ));
        }

        let setup_sects = match header.setup_sects() {
            0 => DEFAULT_SETUP_SECTS,
            sectors => sectors,
        };
        // The boot sector precedes the setup sectors.
        let setup_bytes = (u64::from(setup_sects) + 1) * SECTOR_BYTES;
        if image.len() < setup_bytes {
            return Err(Error::KernelLoad(format!(
                "bzImage has {} bytes and ends inside its {setup_bytes} bytes of setup code",
                image.len()
            )));
        }
        Ok(Self {
            image,
            header,
            kernel: setup_bytes..image.len(),
        })
    }

    /// Size of the protected-mode kernel, which may be zero.
    pub fn kernel_bytes(&self) -> u64 {
        self.kernel.end - self.kernel.start
    }

    /// Copies the protected-mode kernel to `address` and returns the setup
    /// header with `code32_start` naming that address.
    pub fn load(mut self, mem: &GuestMemoryMmap, address: GuestAddress) -> Result<SetupHeader> {
        let code32_start = u32::try_from(address.raw_value()).map_err(|_| {
            Error::KernelLoad(format!(
                "bzImage load address {:#x} is above 4 GiB",
                address.raw_value()
            ))
        })?;
        self.image
            .copy_to_guest(self.kernel, mem, address, "bzImage kernel")?;
        self.header.set_code32_start(code32_start);
        Ok(self.header)
    }
}
