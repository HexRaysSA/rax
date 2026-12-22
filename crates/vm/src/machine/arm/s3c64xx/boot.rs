//! Loading of a 32-bit Arm Linux kernel with its device tree and initrd.

use std::fs::File;
use std::io::Read;

use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use crate::config::VmConfig;
use crate::machine::{ArmBootInfo, BootInfo};
use rax_backend_emulator::arm::boards::s3c64xx::S3C_RAM_BASE;
use rax_core::error::{Error, Result};
use rax_platform::fdt::fdt_set_initrd;

/// RAM base of the board as a guest physical address.
pub const RAM_BASE: u64 = S3C_RAM_BASE as u64;
/// Kernel Image load offset (TEXT_OFFSET 0x8000 for 32-bit ARM).
pub const TEXT_OFFSET: u64 = 0x8000;
/// Where the DTB is placed.
pub const DTB_ADDR: u64 = 0x5300_0000;
/// Where the initrd/initramfs is placed.
pub const INITRD_ADDR: u64 = 0x5400_0000;

/// Load an uncompressed Image at `TEXT_OFFSET` in RAM and the device tree above
/// it, following the 32-bit Arm boot protocol. `r2` holds the DTB address.
pub(crate) fn load_linux(mem: &GuestMemoryMmap, config: &VmConfig) -> Result<BootInfo> {
    let mut file = File::open(&config.kernel)?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf)?;

    if buf.len() < 4 {
        return Err(Error::KernelLoad("image is too small".to_string()));
    }

    let load_addr = RAM_BASE + TEXT_OFFSET;
    mem.write_slice(&buf, GuestAddress(load_addr))?;

    // The device tree: --dtb on the command line, with a fallback to a
    // `dtbs/` directory next to the kernel image.
    let dtb_path = match &config.arm_dtb {
        Some(p) => p.clone(),
        None => {
            let fallback = config
                .kernel
                .parent()
                .map(|d| d.join("dtbs/s3c6410-smdk6410.dtb"))
                .filter(|p| p.exists());
            fallback.ok_or_else(|| {
                Error::InvalidConfig(
                    "armv7a DT boot requires --dtb <file> (no dtbs/s3c6410-smdk6410.dtb \
                     found next to the kernel)"
                        .to_string(),
                )
            })?
        }
    };
    let mut dtb = Vec::new();
    File::open(&dtb_path)?.read_to_end(&mut dtb)?;

    // Optional initramfs: loaded high in RAM and advertised through the
    // /chosen node so the kernel picks it up.
    let mut initrd_len = 0usize;
    if let Some(initrd_path) = &config.initrd {
        let mut initrd = Vec::new();
        File::open(initrd_path)?.read_to_end(&mut initrd)?;
        initrd_len = initrd.len();
        mem.write_slice(&initrd, GuestAddress(INITRD_ADDR))?;
        dtb = fdt_set_initrd(
            &dtb,
            INITRD_ADDR as u32,
            (INITRD_ADDR as usize + initrd_len) as u32,
        )?;
    }
    mem.write_slice(&dtb, GuestAddress(DTB_ADDR))?;

    tracing::info!(
        entry = format!("{:#x}", load_addr),
        image_size = buf.len(),
        dtb = %dtb_path.display(),
        dtb_addr = format!("{:#x}", DTB_ADDR),
        initrd_len,
        "ARMv6/ARMv7-A boot layout"
    );

    Ok(BootInfo::Arm(ArmBootInfo {
        entry_point: load_addr,
        load_addr,
        image_size: buf.len() as u64,
        dtb_addr: Some(DTB_ADDR),
        initial_sp: None,
    }))
}
