//! Shared kernel/firmware loader (32-bit ELF, Linux ARM `zImage` `0x016F2818`,
//! and raw binary) plus built-in FDT and ATAG generators for ARM926EJ-S system
//! boards (`versatilepb` `MACH_TYPE = 387` and `integratorcp` `MACH_TYPE = 275`).

use std::fs::File;
use std::io::Read;

use goblin::elf::{Elf, header::EM_ARM, program_header::PT_LOAD};
use vm_memory::{Address, Bytes, GuestAddress, GuestMemory, GuestMemoryMmap};

use crate::config::{Arm32BoardKind, VmConfig};
use crate::error::{Error, Result};
use crate::machine::ArmBootInfo;
use crate::machine::atags::{ATAGS_RAM_OFFSET, build_atags};
use crate::machine::fdt::FdtBuilder;

/// Linux ARM `zImage` magic number stored at byte offset `0x24`.
pub const ARM_ZIMAGE_MAGIC: u32 = 0x016F_2818;
/// Linux `MACH_TYPE_VERSATILE_PB` (`387` / `0x183`).
pub const MACH_TYPE_VERSATILE_PB: u32 = 387;
/// Linux `MACH_TYPE_INTEGRATOR` (`275` / `0x113`).
pub const MACH_TYPE_INTEGRATOR_CP: u32 = 275;

/// Returns `true` when `buf` carries the 32-bit ARM Linux `zImage` magic at `0x24`.
pub fn is_arm_zimage(buf: &[u8]) -> bool {
    if buf.len() < 0x30 {
        return false;
    }
    u32::from_le_bytes([buf[0x24], buf[0x25], buf[0x26], buf[0x27]]) == ARM_ZIMAGE_MAGIC
}

/// Generate a valid minimal Flattened Device Tree (`.dtb`) for RealView Versatile/PB926EJ-S.
pub fn build_versatilepb_dtb(
    ram_size: u64,
    cmdline: Option<&str>,
    initrd: Option<(u32, u32)>,
) -> Vec<u8> {
    let mut fdt = FdtBuilder::new();
    fdt.begin_node("");
    fdt.prop_str_list("compatible", &["arm,versatile-pb", "arm,versatile-ab"]);
    fdt.prop_str("model", "ARM Versatile PB");
    fdt.prop_u32("#address-cells", 1);
    fdt.prop_u32("#size-cells", 1);
    fdt.prop_u32("interrupt-parent", 1);

    fdt.begin_node("cpus");
    fdt.prop_u32("#address-cells", 1);
    fdt.prop_u32("#size-cells", 0);
    fdt.begin_node("cpu@0");
    fdt.prop_str("device_type", "cpu");
    fdt.prop_str("compatible", "arm,arm926ej-s");
    fdt.prop_u32("reg", 0);
    fdt.end_node();
    fdt.end_node();

    fdt.begin_node("memory@0");
    fdt.prop_str("device_type", "memory");
    fdt.prop_cells("reg", &[0, ram_size.min(u64::from(u32::MAX)) as u32]);
    fdt.end_node();

    fdt.begin_node("chosen");
    fdt.prop_str("stdout-path", "/amba/uart@101f1000");
    if let Some(cmd) = cmdline
        && !cmd.is_empty()
    {
        fdt.prop_str("bootargs", cmd);
    }
    if let Some((start, size)) = initrd
        && size > 0
    {
        fdt.prop_u32("linux,initrd-start", start);
        fdt.prop_u32("linux,initrd-end", start.saturating_add(size));
    }
    fdt.end_node();

    fdt.begin_node("amba");
    fdt.prop_str("compatible", "arm,amba-bus");
    fdt.prop_u32("#address-cells", 1);
    fdt.prop_u32("#size-cells", 1);
    fdt.prop_empty("ranges");

    fdt.begin_node("interrupt-controller@10140000");
    fdt.prop_str("compatible", "arm,versatile-vic");
    fdt.prop_empty("interrupt-controller");
    fdt.prop_u32("#interrupt-cells", 1);
    fdt.prop_cells("reg", &[0x1014_0000, 0x1000]);
    fdt.prop_u32("phandle", 1);
    fdt.end_node();

    fdt.begin_node("timer@101e2000");
    fdt.prop_str_list("compatible", &["arm,sp804", "arm,primecell"]);
    fdt.prop_cells("reg", &[0x101E_2000, 0x1000]);
    fdt.prop_u32("interrupts", 4);
    fdt.end_node();

    fdt.begin_node("rtc@101e8000");
    fdt.prop_str_list("compatible", &["arm,pl031", "arm,primecell"]);
    fdt.prop_cells("reg", &[0x101E_8000, 0x1000]);
    fdt.prop_u32("interrupts", 10);
    fdt.end_node();

    fdt.begin_node("uart@101f1000");
    fdt.prop_str_list("compatible", &["arm,pl011", "arm,primecell"]);
    fdt.prop_cells("reg", &[0x101F_1000, 0x1000]);
    fdt.prop_u32("interrupts", 12);
    fdt.end_node();

    fdt.end_node(); // amba
    fdt.end_node(); // root
    fdt.finish()
}

/// Generate a valid minimal Flattened Device Tree (`.dtb`) for ARM Integrator/CP + CM926EJ-S.
pub fn build_integratorcp_dtb(
    ram_size: u64,
    cmdline: Option<&str>,
    initrd: Option<(u32, u32)>,
) -> Vec<u8> {
    let mut fdt = FdtBuilder::new();
    fdt.begin_node("");
    fdt.prop_str("compatible", "arm,integrator-cp");
    fdt.prop_str("model", "ARM Integrator/CP (CM926EJ-S)");
    fdt.prop_u32("#address-cells", 1);
    fdt.prop_u32("#size-cells", 1);
    fdt.prop_u32("interrupt-parent", 1);

    fdt.begin_node("cpus");
    fdt.prop_u32("#address-cells", 1);
    fdt.prop_u32("#size-cells", 0);
    fdt.begin_node("cpu@0");
    fdt.prop_str("device_type", "cpu");
    fdt.prop_str("compatible", "arm,arm926ej-s");
    fdt.prop_u32("reg", 0);
    fdt.end_node();
    fdt.end_node();

    fdt.begin_node("memory@0");
    fdt.prop_str("device_type", "memory");
    fdt.prop_cells("reg", &[0, ram_size.min(u64::from(u32::MAX)) as u32]);
    fdt.end_node();

    fdt.begin_node("chosen");
    fdt.prop_str("stdout-path", "/uart@16000000");
    if let Some(cmd) = cmdline
        && !cmd.is_empty()
    {
        fdt.prop_str("bootargs", cmd);
    }
    if let Some((start, size)) = initrd
        && size > 0
    {
        fdt.prop_u32("linux,initrd-start", start);
        fdt.prop_u32("linux,initrd-end", start.saturating_add(size));
    }
    fdt.end_node();

    fdt.begin_node("pic@14000000");
    fdt.prop_str("compatible", "arm,integrator-cp-ic");
    fdt.prop_empty("interrupt-controller");
    fdt.prop_u32("#interrupt-cells", 1);
    fdt.prop_cells("reg", &[0x1400_0000, 0x1000]);
    fdt.prop_u32("phandle", 1);
    fdt.end_node();

    fdt.begin_node("timer@13000000");
    fdt.prop_str("compatible", "arm,integrator-cp-timer");
    fdt.prop_cells("reg", &[0x1300_0000, 0x1000]);
    fdt.prop_cells("interrupts", &[5, 6, 7]);
    fdt.end_node();

    fdt.begin_node("rtc@15000000");
    fdt.prop_str_list("compatible", &["arm,pl031", "arm,primecell"]);
    fdt.prop_cells("reg", &[0x1500_0000, 0x1000]);
    fdt.prop_u32("interrupts", 8);
    fdt.end_node();

    fdt.begin_node("uart@16000000");
    fdt.prop_str_list("compatible", &["arm,pl011", "arm,primecell"]);
    fdt.prop_cells("reg", &[0x1600_0000, 0x1000]);
    fdt.prop_u32("interrupts", 1);
    fdt.end_node();

    fdt.end_node();
    fdt.finish()
}

/// Load a 32-bit ARM ELF, Linux `zImage`, or raw binary onto an ARM926EJ-S board (`ram_base == 0`),
/// placing optional `initrd` and either a `--dtb` FDT or an ATAG parameter block in RAM.
pub fn load_arm926_board_image(
    board: Arm32BoardKind,
    mem: &GuestMemoryMmap,
    config: &VmConfig,
) -> Result<ArmBootInfo> {
    let mut buf = Vec::new();
    File::open(&config.kernel)?.read_to_end(&mut buf)?;
    if buf.len() < 4 {
        return Err(Error::KernelLoad(
            "ARM926 image is smaller than 4 bytes".into(),
        ));
    }

    let ram_bytes = mem.last_addr().raw_value().saturating_add(1);

    // Optional initrd loaded in upper RAM (at min(ram_bytes / 2, 0x0200_0000) aligned to 4 KiB).
    let initrd_info: Option<(u32, u32)> = if let Some(initrd_path) = &config.initrd {
        let mut initrd = Vec::new();
        File::open(initrd_path)?.read_to_end(&mut initrd)?;
        if !initrd.is_empty() {
            let max_top = ram_bytes.min(0x0800_0000);
            let len = initrd.len() as u64;
            if len + 0x10_0000 > max_top {
                return Err(Error::KernelLoad(
                    "initrd does not fit in configured ARM926 board RAM".into(),
                ));
            }
            let addr = ((max_top - len - 0x4_0000) & !0xFFF) as u32;
            mem.write_slice(&initrd, GuestAddress(u64::from(addr)))?;
            Some((addr, initrd.len() as u32))
        } else {
            None
        }
    } else {
        None
    };

    // 1. 32-bit ARM ELF image (`\x7fELF`):
    let (entry_point, load_addr, image_size, lowest_loaded) = if buf.starts_with(b"\x7fELF") {
        let elf =
            Elf::parse(&buf).map_err(|e| Error::KernelLoad(format!("ELF parse error: {e}")))?;
        if elf.is_64 || elf.header.e_machine != EM_ARM {
            return Err(Error::KernelLoad(
                "ARM926 board requires a 32-bit EM_ARM ELF binary".into(),
            ));
        }
        let mut min_addr = u64::MAX;
        let mut max_addr = 0u64;
        for ph in &elf.program_headers {
            if ph.p_type != PT_LOAD || ph.p_memsz == 0 {
                continue;
            }
            let dest = if ph.p_paddr != 0 || ph.p_vaddr == 0 {
                ph.p_paddr
            } else {
                ph.p_vaddr
            };
            if ph.p_filesz > 0 {
                let start = ph.p_offset as usize;
                let end = start
                    .checked_add(ph.p_filesz as usize)
                    .filter(|&e| e <= buf.len())
                    .ok_or_else(|| Error::KernelLoad("ELF segment truncated".into()))?;
                mem.write_slice(&buf[start..end], GuestAddress(dest))?;
            }
            if ph.p_memsz > ph.p_filesz {
                let bss_len = (ph.p_memsz - ph.p_filesz) as usize;
                let zeroes = vec![0u8; bss_len.min(4096)];
                let mut cur = dest + ph.p_filesz;
                let mut rem = bss_len;
                while rem > 0 {
                    let chunk = rem.min(zeroes.len());
                    mem.write_slice(&zeroes[..chunk], GuestAddress(cur))?;
                    cur += chunk as u64;
                    rem -= chunk;
                }
            }
            min_addr = min_addr.min(dest);
            max_addr = max_addr.max(dest + ph.p_memsz);
        }
        if min_addr == u64::MAX {
            return Err(Error::KernelLoad("ELF contains no PT_LOAD segments".into()));
        }
        let entry = config.arm_entry.map(|a| a.raw()).unwrap_or(elf.entry);
        (entry, min_addr, max_addr.saturating_sub(min_addr), min_addr)
    } else if is_arm_zimage(&buf) {
        // 2. Linux ARM `zImage` (`0x016F2818`): load at `--arm-load-addr` or `0x0001_0000`.
        let load = config.arm_load_addr.map(|a| a.raw()).unwrap_or(0x0001_0000);
        mem.write_slice(&buf, GuestAddress(load))?;
        let entry = config.arm_entry.map(|a| a.raw()).unwrap_or(load);
        (entry, load, buf.len() as u64, load)
    } else {
        // 3. Raw binary / uncompressed Linux `Image`: load at `--arm-load-addr`
        //    (or `--arm-entry` when specified, defaulting to `0x0000_8000`).
        let load = config
            .arm_load_addr
            .or(config.arm_entry)
            .map(|a| a.raw())
            .unwrap_or(0x0000_8000);
        mem.write_slice(&buf, GuestAddress(load))?;
        let entry = config.arm_entry.map(|a| a.raw()).unwrap_or(load);
        (entry, load, buf.len() as u64, load)
    };

    // Boot parameters (`r2`):
    // - If `--dtb <file>` is supplied, load that FDT high in RAM (below initrd or at top - 64 KiB).
    // - Otherwise, if the loaded image leaves `0x0000_0100..0x0000_0800` free (`lowest_loaded >= 0x1000`),
    //   install a canonical ATAG list at `0x0000_0100`! (When bare-metal firmware loads directly at
    //   `0x0000_0000`, skip ATAG writes at `0x100` so its vector table/code is untouched.)
    let boot_param_addr = if let Some(dtb_path) = &config.arm_dtb {
        let mut dtb = Vec::new();
        File::open(dtb_path)?.read_to_end(&mut dtb)?;
        if let Some((start, size)) = initrd_info {
            dtb = crate::machine::arm_virt::fdt_set_initrd(&dtb, start, start.saturating_add(size))
                .unwrap_or(dtb);
        }
        let dtb_top = initrd_info
            .map(|(start, _)| u64::from(start))
            .unwrap_or_else(|| ram_bytes.min(0x0800_0000));
        let dtb_addr = (dtb_top.saturating_sub(dtb.len() as u64 + 0x4000)) & !0xFFF;
        mem.write_slice(&dtb, GuestAddress(dtb_addr))?;
        Some(dtb_addr)
    } else if lowest_loaded >= 0x1000 {
        let atags = build_atags(
            0,
            ram_bytes.min(u64::from(u32::MAX)) as u32,
            initrd_info,
            Some(&config.cmdline),
        );
        mem.write_slice(&atags, GuestAddress(ATAGS_RAM_OFFSET))?;
        Some(ATAGS_RAM_OFFSET)
    } else {
        let _ = board;
        None
    };

    Ok(ArmBootInfo {
        entry_point,
        load_addr,
        image_size,
        dtb_addr: boot_param_addr,
        initial_sp: None,
    })
}
