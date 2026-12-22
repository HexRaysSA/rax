//! Linux x86 boot protocol data: the zero page, its setup header, the command
//! line and the bzImage container.
//!
//! Offsets follow the kernel's `Documentation/arch/x86/boot.rst` and
//! `zero-page.rst`, and `struct screen_info` in `linux/screen_info.h`. Guest
//! structures are byte arrays with little-endian accessors, so their layout
//! does not depend on the host's byte order.

mod bzimage;
mod image;
#[cfg(test)]
pub(super) mod tests;

pub use bzimage::BzImage;
pub use image::BootImage;

use rax_core::error::{Error, Result};
use vm_memory::{Address, Bytes, GuestAddress, GuestMemory, GuestMemoryMmap};

/// `loadflags` bit 0: the protected-mode kernel loads at 1 MiB or above.
pub const LOADED_HIGH: u8 = 0x01;
/// `loadflags` bit 6: the 32-bit entry point must not reload segment registers.
pub const KEEP_SEGMENTS: u8 = 0x40;

/// `setup_header` field offsets as the protocol lists them, from the start of a
/// bzImage or of the zero page.
mod field {
    pub const SETUP_SECTS: usize = 0x1f1;
    pub const HEADER: usize = 0x202;
    pub const VERSION: usize = 0x206;
    pub const TYPE_OF_LOADER: usize = 0x210;
    pub const LOADFLAGS: usize = 0x211;
    pub const CODE32_START: usize = 0x214;
    pub const RAMDISK_IMAGE: usize = 0x218;
    pub const RAMDISK_SIZE: usize = 0x21c;
    pub const CMD_LINE_PTR: usize = 0x228;
    pub const INITRD_ADDR_MAX: usize = 0x22c;
    pub const CMDLINE_SIZE: usize = 0x238;
    pub const PREF_ADDRESS: usize = 0x258;
    pub const INIT_SIZE: usize = 0x260;
}

/// `struct setup_header`, which starts with `setup_sects`.
#[derive(Clone)]
pub struct SetupHeader([u8; SetupHeader::BYTES]);

impl Default for SetupHeader {
    fn default() -> Self {
        Self([0; Self::BYTES])
    }
}

impl SetupHeader {
    pub const BYTES: usize = 123;

    fn get<const N: usize>(&self, field: usize) -> [u8; N] {
        let start = field - field::SETUP_SECTS;
        let mut value = [0; N];
        value.copy_from_slice(&self.0[start..start + N]);
        value
    }

    fn set<const N: usize>(&mut self, field: usize, value: [u8; N]) {
        let start = field - field::SETUP_SECTS;
        self.0[start..start + N].copy_from_slice(&value);
    }

    pub fn setup_sects(&self) -> u8 {
        u8::from_le_bytes(self.get(field::SETUP_SECTS))
    }

    /// The signature, `HdrS` in a bzImage.
    pub fn header(&self) -> [u8; 4] {
        self.get(field::HEADER)
    }

    pub fn version(&self) -> u16 {
        u16::from_le_bytes(self.get(field::VERSION))
    }

    pub fn set_type_of_loader(&mut self, value: u8) {
        self.set(field::TYPE_OF_LOADER, value.to_le_bytes());
    }

    pub fn loadflags(&self) -> u8 {
        u8::from_le_bytes(self.get(field::LOADFLAGS))
    }

    pub fn set_loadflags(&mut self, value: u8) {
        self.set(field::LOADFLAGS, value.to_le_bytes());
    }

    pub fn code32_start(&self) -> u32 {
        u32::from_le_bytes(self.get(field::CODE32_START))
    }

    pub fn set_code32_start(&mut self, value: u32) {
        self.set(field::CODE32_START, value.to_le_bytes());
    }

    pub fn set_ramdisk_image(&mut self, value: u32) {
        self.set(field::RAMDISK_IMAGE, value.to_le_bytes());
    }

    pub fn set_ramdisk_size(&mut self, value: u32) {
        self.set(field::RAMDISK_SIZE, value.to_le_bytes());
    }

    pub fn set_cmd_line_ptr(&mut self, value: u32) {
        self.set(field::CMD_LINE_PTR, value.to_le_bytes());
    }

    /// Highest address the initrd may occupy; zero means no limit is given.
    pub fn initrd_addr_max(&self) -> u32 {
        u32::from_le_bytes(self.get(field::INITRD_ADDR_MAX))
    }

    pub fn set_cmdline_size(&mut self, value: u32) {
        self.set(field::CMDLINE_SIZE, value.to_le_bytes());
    }

    pub fn set_pref_address(&mut self, value: u64) {
        self.set(field::PREF_ADDRESS, value.to_le_bytes());
    }

    pub fn init_size(&self) -> u32 {
        u32::from_le_bytes(self.get(field::INIT_SIZE))
    }
}

/// E820 type of usable RAM.
pub const E820_RAM: u32 = 1;
/// E820 type of memory the guest must leave alone.
pub const E820_RESERVED: u32 = 2;

/// One range of the memory map in the zero page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct E820Entry {
    pub addr: u64,
    pub size: u64,
    pub type_: u32,
}

/// `struct boot_params`, the page that `%rsi` names at the kernel's entry point.
pub struct ZeroPage([u8; ZeroPage::BYTES]);

impl ZeroPage {
    pub const BYTES: usize = 4096;

    // `struct screen_info` starts at offset 0.
    const ORIG_VIDEO_MODE: usize = 0x06;
    const ORIG_VIDEO_COLS: usize = 0x07;
    const ORIG_VIDEO_LINES: usize = 0x0e;
    const ORIG_VIDEO_IS_VGA: usize = 0x0f;
    const ORIG_VIDEO_POINTS: usize = 0x10;

    const E820_ENTRIES: usize = 0x1e8;
    const SETUP_HEADER: usize = field::SETUP_SECTS;
    const E820_TABLE: usize = 0x2d0;
    const E820_ENTRY_BYTES: usize = 20;
    const E820_MAX_ENTRIES: usize = 128;

    /// A page that holds `header` and describes a VGA console in text mode 3:
    /// 80 columns, 25 lines and 16 scan lines per character.
    pub fn new(header: &SetupHeader) -> Self {
        let mut page = [0; Self::BYTES];
        page[Self::SETUP_HEADER..Self::SETUP_HEADER + SetupHeader::BYTES]
            .copy_from_slice(&header.0);
        page[Self::ORIG_VIDEO_MODE] = 3;
        page[Self::ORIG_VIDEO_COLS] = 80;
        page[Self::ORIG_VIDEO_LINES] = 25;
        page[Self::ORIG_VIDEO_IS_VGA] = 1;
        page[Self::ORIG_VIDEO_POINTS..Self::ORIG_VIDEO_POINTS + 2]
            .copy_from_slice(&16u16.to_le_bytes());
        Self(page)
    }

    pub fn set_e820(&mut self, entries: &[E820Entry]) -> Result<()> {
        if entries.len() > Self::E820_MAX_ENTRIES {
            return Err(Error::KernelLoad(format!(
                "memory map has {} entries, but the zero page holds {}",
                entries.len(),
                Self::E820_MAX_ENTRIES
            )));
        }
        self.0[Self::E820_ENTRIES] = entries.len() as u8;
        let table = self.0[Self::E820_TABLE..].chunks_exact_mut(Self::E820_ENTRY_BYTES);
        for (row, entry) in table.zip(entries) {
            row[0..8].copy_from_slice(&entry.addr.to_le_bytes());
            row[8..16].copy_from_slice(&entry.size.to_le_bytes());
            row[16..20].copy_from_slice(&entry.type_.to_le_bytes());
        }
        Ok(())
    }

    /// Replaces the whole guest page, so no stale byte reaches the kernel.
    pub fn write(&self, mem: &GuestMemoryMmap, address: GuestAddress) -> Result<()> {
        write_ram(mem, address, &self.0, "zero page")
    }
}

/// A kernel command line with its terminating NUL.
pub struct Cmdline(Vec<u8>);

impl Cmdline {
    /// Longest text, which leaves room for the NUL in a 4096-byte buffer.
    pub const MAX_TEXT_BYTES: usize = 4095;

    /// Accepts printable ASCII, without the white space around it. The text is
    /// not parsed: quotes and `--` pass through.
    pub fn new(text: &str) -> Result<Self> {
        let text = text.trim();
        if let Some(rejected) = text.chars().find(|c| !matches!(c, ' '..='~')) {
            return Err(Error::InvalidConfig(format!(
                "kernel command line contains {rejected:?}, which is not printable ASCII"
            )));
        }
        if text.len() > Self::MAX_TEXT_BYTES {
            return Err(Error::InvalidConfig(format!(
                "kernel command line has {} bytes, more than the limit of {}",
                text.len(),
                Self::MAX_TEXT_BYTES
            )));
        }
        let mut bytes = Vec::with_capacity(text.len() + 1);
        bytes.extend_from_slice(text.as_bytes());
        bytes.push(0);
        Ok(Self(bytes))
    }

    /// Size in guest memory, including the NUL.
    pub fn size(&self) -> u32 {
        self.0.len() as u32
    }

    pub fn write(&self, mem: &GuestMemoryMmap, address: GuestAddress) -> Result<()> {
        write_ram(mem, address, &self.0, "kernel command line")
    }
}

/// Checks that all of `[address, address + len)` is RAM and returns `len` as a
/// host size. Guest memory otherwise copies up to the first gap and then fails.
fn require_ram(
    mem: &GuestMemoryMmap,
    address: GuestAddress,
    len: u64,
    what: &str,
) -> Result<usize> {
    usize::try_from(len)
        .ok()
        .filter(|len| mem.check_range(address, *len))
        .ok_or_else(|| {
            Error::KernelLoad(format!(
                "{what} ({len} bytes at {:#x}) does not fit in guest memory",
                address.raw_value()
            ))
        })
}

/// Copies `bytes` to `address` in one write, or leaves guest memory unchanged
/// when they do not fit. `what` names the data in errors.
pub fn write_ram(
    mem: &GuestMemoryMmap,
    address: GuestAddress,
    bytes: &[u8],
    what: &str,
) -> Result<()> {
    require_ram(mem, address, bytes.len() as u64, what)?;
    mem.write_slice(bytes, address).map_err(|error| {
        Error::KernelLoad(format!("failed to write {what} to guest memory: {error}"))
    })
}
