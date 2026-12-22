//! Shared kernel/firmware loader (32-bit ELF, Linux ARM `zImage` `0x016F2818`,
//! and raw binary) plus built-in FDT and ATAG generators for ARM926EJ-S system
//! boards (`versatilepb` `MACH_TYPE = 387` and `integratorcp` `MACH_TYPE = 275`).

use std::fs::File;
use std::io::Read;

use rax_elf::EM_ARM;
use vm_memory::{Address, Bytes, GuestAddress, GuestMemory, GuestMemoryMmap};

use crate::config::{Arm32BoardKind, VmConfig};
use crate::machine::common::atags::{ATAGS_RAM_OFFSET, build_atags};
use crate::machine::common::elf;
use crate::machine::{ArmBootInfo, BootInfo};
use crate::vcpu::{Aarch32Registers, Aarch32SystemRegisters, CpuState};
use rax_core::error::{Error, Result};
use rax_platform::fdt::FdtBuilder;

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

/// Registers at the kernel entry point of an ARM926 board.
pub(crate) fn arm926_initial_cpu_state(
    mem: &GuestMemoryMmap,
    boot: &BootInfo,
    mach_type: u32,
) -> Result<CpuState> {
    let BootInfo::Arm(info) = boot else {
        return Err(Error::InvalidConfig("expected ARM boot info".into()));
    };
    let mut regs = Aarch32Registers::default();
    regs.pc = info.entry_point as u32;
    let mem_end = mem
        .last_addr()
        .raw_value()
        .saturating_add(1)
        .min(0x1000_0000);
    regs.sp = info.initial_sp.unwrap_or(mem_end.saturating_sub(16) & !7) as u32;
    regs.r[0] = 0;
    regs.r[1] = mach_type;
    regs.r[2] = info.dtb_addr.unwrap_or(0) as u32;
    // Supervisor mode, IRQ + FIQ masked, ARM state.
    regs.cpsr = 0x0000_00D3;

    let mut sregs = Aarch32SystemRegisters::default();
    // ARM926EJ-S reset SCTLR (`0x0005_0078`).
    sregs.sctlr = 0x0005_0078;
    Ok(CpuState::aarch32(regs, sregs))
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

    // Standalone embedders may supply a smaller, unpadded memory mapping.
    let ram_bytes = config
        .memory
        .bytes()
        .min(mem.last_addr().raw_value().saturating_add(1));
    if !(0x1000..=0x1000_0000).contains(&ram_bytes)
        || !mem.check_range(GuestAddress(0), ram_bytes as usize)
    {
        return Err(Error::KernelLoad("invalid ARM926 board RAM extent".into()));
    }
    let check = |start: u64, size: u64| -> Result<u64> {
        start
            .checked_add(size)
            .filter(|&end| end <= ram_bytes)
            .ok_or_else(|| {
                Error::KernelLoad(format!(
                    "ARM926 image range at {start:#x} ({size:#x} bytes) exceeds RAM"
                ))
            })
    };

    // Validate the entire layout before exposing any of it to the guest.
    let mut segments = Vec::new();
    let entry = if buf.starts_with(b"\x7fELF") {
        let elf = elf::parse(&buf)?;
        if elf.is_64() || elf.header().e_machine != EM_ARM {
            return Err(Error::KernelLoad(
                "ARM926 board requires a 32-bit EM_ARM ELF binary".into(),
            ));
        }
        for ph in elf.load_segments() {
            if ph.p_filesz > ph.p_memsz {
                return Err(Error::KernelLoad("ELF filesz exceeds memsz".into()));
            }
            if ph.p_memsz == 0 {
                continue;
            }
            let dest = if ph.p_paddr != 0 {
                ph.p_paddr
            } else {
                ph.p_vaddr
            };
            let end = check(dest, ph.p_memsz)?;
            let bytes = if ph.p_filesz == 0 {
                &[][..]
            } else {
                let start = ph.p_offset as usize;
                start
                    .checked_add(ph.p_filesz as usize)
                    .and_then(|limit| buf.get(start..limit))
                    .ok_or_else(|| Error::KernelLoad("ELF segment truncated".into()))?
            };
            segments.push((dest..end, bytes));
        }
        elf.entry()
    } else {
        let load = if is_arm_zimage(&buf) {
            config.arm_load_addr.map(|a| a.raw()).unwrap_or(0x0001_0000)
        } else {
            config
                .arm_load_addr
                .or(config.arm_entry)
                .map(|a| a.raw())
                .unwrap_or(0x8000)
        };
        segments.push((load..check(load, buf.len() as u64)?, buf.as_slice()));
        load
    };
    let entry_point = config.arm_entry.map(|a| a.raw()).unwrap_or(entry);
    let entry_offset = if board == Arm32BoardKind::IntegratorCp && entry_point >= 0x8000_0000 {
        entry_point - 0x8000_0000
    } else {
        entry_point
    };
    check(entry_offset, 4)?;
    let load_addr = segments
        .iter()
        .map(|(range, _)| range.start)
        .min()
        .ok_or_else(|| Error::KernelLoad("ELF contains no PT_LOAD segments".into()))?;
    let image_end = segments
        .iter()
        .map(|(range, _)| range.end)
        .max()
        .unwrap_or(load_addr);
    let check_extra = |start: u64, size: usize| -> Result<()> {
        let end = check(start, size as u64)?;
        if segments
            .iter()
            .any(|(range, _)| start < range.end && end > range.start)
        {
            return Err(Error::KernelLoad(
                "ARM926 boot data overlaps the kernel".into(),
            ));
        }
        Ok(())
    };

    let initrd = config
        .initrd
        .as_ref()
        .map(std::fs::read)
        .transpose()?
        .unwrap_or_default();
    let top = ram_bytes.min(0x0800_0000);
    let initrd_info = if initrd.is_empty() {
        None
    } else {
        let addr = top
            .checked_sub(initrd.len() as u64)
            .filter(|&free| free >= 0x10_0000)
            .ok_or_else(|| Error::KernelLoad("initrd exceeds ARM926 board RAM".into()))?;
        let addr = (addr - 0x4_0000) & !0xfff;
        check_extra(addr, initrd.len())?;
        Some((addr as u32, initrd.len() as u32))
    };
    let params = if let Some(path) = &config.arm_dtb {
        let mut dtb = std::fs::read(path)?;
        update_memory_node(&mut dtb, ram_bytes as u32)?;
        if let Some((start, size)) = initrd_info {
            dtb = crate::machine::arm::virt::fdt_set_initrd(&dtb, start, start + size)?;
        }
        let limit = initrd_info.map_or(top, |(addr, _)| u64::from(addr));
        let addr = limit
            .checked_sub(dtb.len() as u64)
            .and_then(|n| n.checked_sub(0x4000))
            .ok_or_else(|| Error::KernelLoad("DTB exceeds ARM926 board RAM".into()))?
            & !0xfff;
        Some((addr, dtb))
    } else if load_addr >= 0x1000 {
        Some((
            ATAGS_RAM_OFFSET,
            build_atags(0, ram_bytes as u32, initrd_info, Some(&config.cmdline)),
        ))
    } else {
        None
    };
    if let Some((addr, bytes)) = &params {
        check_extra(*addr, bytes.len())?;
        if initrd_info.is_some_and(|(start, _)| *addr + bytes.len() as u64 > u64::from(start)) {
            return Err(Error::KernelLoad(
                "ARM926 boot parameters overlap initrd".into(),
            ));
        }
    }

    for (range, bytes) in segments {
        if !bytes.is_empty() {
            mem.write_slice(bytes, GuestAddress(range.start))?;
        }
        let mut cursor = range.start + bytes.len() as u64;
        while cursor < range.end {
            let count = (range.end - cursor).min(4096);
            mem.write_slice(&[0; 4096][..count as usize], GuestAddress(cursor))?;
            cursor += count;
        }
    }
    if let Some((addr, _)) = initrd_info {
        mem.write_slice(&initrd, GuestAddress(u64::from(addr)))?;
    }
    if let Some((addr, bytes)) = &params {
        mem.write_slice(bytes, GuestAddress(*addr))?;
    }
    Ok(ArmBootInfo {
        entry_point,
        load_addr,
        image_size: image_end - load_addr,
        dtb_addr: params.map(|(addr, _)| addr),
        initial_sp: Some((ram_bytes - 16) & !7),
    })
}

/// ARM926 uses one RAM bank beginning at zero. Preserve the supplied tree's
/// peripherals and reservations while updating the RAM size in big-endian cells.
fn update_memory_node(dtb: &mut [u8], ram_size: u32) -> Result<()> {
    let bad = || Error::KernelLoad("invalid ARM926 device tree".into());
    let word = |data: &[u8], offset: usize| -> Result<u32> {
        data.get(offset..)
            .and_then(|s| s.get(..4))
            .and_then(|s| s.try_into().ok())
            .map(u32::from_be_bytes)
            .ok_or_else(bad)
    };
    if word(dtb, 0)? != 0xd00d_feed {
        return Err(bad());
    }
    let total = word(dtb, 4)? as usize;
    let dtb = dtb.get_mut(..total).ok_or_else(bad)?;
    let structure = word(dtb, 8)? as usize;
    let strings = word(dtb, 12)? as usize;
    let names_len = word(dtb, 32)? as usize;
    let size = word(dtb, 36)? as usize;
    if structure < 40 || structure > strings || size > strings - structure {
        return Err(bad());
    }
    let (front, names) = dtb.split_at_mut_checked(strings).ok_or_else(bad)?;
    let names = names.get(..names_len).ok_or_else(bad)?;
    let data = &mut front[structure..structure + size];
    let mut pos = 0;
    let mut depth = 0usize;
    // DTSpec §2.3.5 defaults when the root omits its cell counts.
    let (mut address_cells, mut size_cells) = (2usize, 1usize);
    let mut memory = false;
    let mut updated = false;
    loop {
        let token = word(data, pos)?;
        pos += 4;
        match token {
            1 => {
                let len = data[pos..].iter().position(|&b| b == 0).ok_or_else(bad)?;
                let name = &data[pos..pos + len];
                if depth == 1 {
                    memory = name == b"memory" || name.starts_with(b"memory@");
                    if memory && updated {
                        return Err(bad());
                    }
                }
                depth += 1;
                pos = (pos + len + 4) & !3;
            }
            2 => {
                if depth == 2 && memory && !updated {
                    return Err(bad());
                }
                depth = depth.checked_sub(1).ok_or_else(bad)?;
            }
            3 => {
                let len = word(data, pos)? as usize;
                let index = word(data, pos + 4)? as usize;
                pos += 8;
                let name = names.get(index..).ok_or_else(bad)?;
                let value = data
                    .get_mut(pos..)
                    .and_then(|s| s.get_mut(..len))
                    .ok_or_else(bad)?;
                if depth == 1
                    && (name.starts_with(b"#address-cells\0") || name.starts_with(b"#size-cells\0"))
                {
                    let cells = word(value, 0)? as usize;
                    if len != 4 || !(1..=2).contains(&cells) {
                        return Err(bad());
                    }
                    if name.starts_with(b"#address-cells\0") {
                        address_cells = cells;
                    } else {
                        size_cells = cells;
                    }
                } else if memory && depth == 2 && name.starts_with(b"reg\0") {
                    if updated
                        || len != 4 * (address_cells + size_cells)
                        || value[..4 * address_cells].iter().any(|&byte| byte != 0)
                    {
                        return Err(Error::KernelLoad(
                            "expected one zero-based ARM926 memory bank".into(),
                        ));
                    }
                    value[4 * address_cells..].fill(0);
                    value[len - 4..].copy_from_slice(&ram_size.to_be_bytes());
                    updated = true;
                }
                pos = (pos + len + 3) & !3;
            }
            4 => {}
            9 if depth == 0 && updated => return Ok(()),
            _ => return Err(bad()),
        }
    }
}

#[cfg(test)]
mod tests {
    use rax_elf::ElfClass;

    use super::*;
    use crate::config::{ArchKind, BackendKind, CliConfig};
    use crate::machine::common::elf::fixture::{self, Damage};

    /// Removes the file when the test ends, including after a panic.
    struct RemoveOnDrop<'a>(&'a std::path::Path);

    impl Drop for RemoveOnDrop<'_> {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(self.0);
        }
    }

    #[test]
    fn damaged_metadata_does_not_change_how_an_elf_loads() {
        const ADDRESS: u64 = 0x2000;
        let kernel =
            std::env::temp_dir().join(format!("rax-arm926-damaged-{}.elf", std::process::id()));
        let _cleanup = RemoveOnDrop(&kernel);
        // Configuration requires an existing kernel.
        std::fs::write(&kernel, []).unwrap();
        let config = VmConfig::from_sources(
            CliConfig {
                arch: Some(ArchKind::Armv5tej),
                backend: Some(BackendKind::Emulator),
                kernel: Some(kernel.clone()),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        for damage in [None].into_iter().chain(Damage::ALL.map(Some)) {
            let image = fixture::image(ElfClass::Elf32, EM_ARM, ADDRESS, damage);
            std::fs::write(&kernel, image).unwrap();
            let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap();
            mem.write_slice(&[0xa5; 0x1000], GuestAddress(ADDRESS))
                .unwrap();
            let loaded = load_arm926_board_image(Arm32BoardKind::VersatilePb, &mem, &config);
            let info = loaded.unwrap_or_else(|error| panic!("{damage:?}: {error}"));
            assert_eq!(info.entry_point, ADDRESS, "{damage:?}");
            assert_eq!(info.load_addr, ADDRESS, "{damage:?}");
            assert_eq!(info.image_size, fixture::MEMORY_SIZE, "{damage:?}");

            let mut actual = [0; fixture::MEMORY_SIZE as usize + 1];
            mem.read_slice(&mut actual, GuestAddress(ADDRESS)).unwrap();
            let (contents, rest) = actual.split_at(fixture::CODE.len());
            let (zeroed, beyond) = rest.split_at(rest.len() - 1);
            assert_eq!(contents, fixture::CODE, "{damage:?}");
            assert!(zeroed.iter().all(|&byte| byte == 0), "{damage:?}");
            assert_eq!(beyond, [0xa5], "{damage:?}");
        }
    }

    #[test]
    fn arm926_rewrites_exactly_one_root_memory_bank_in_the_declared_cell_widths() {
        fn tree(address: u32, size: u32, banks: &[&[u32]]) -> Vec<u8> {
            let mut fdt = FdtBuilder::new();
            fdt.begin_node("");
            fdt.prop_u32("#address-cells", address);
            fdt.prop_u32("#size-cells", size);
            for &cells in banks {
                fdt.begin_node("memory@0");
                fdt.prop_str("device_type", "memory");
                fdt.prop_cells("reg", cells);
                fdt.end_node();
            }
            fdt.end_node();
            fdt.finish()
        }

        for address in 1..=2 {
            for size in 1..=2 {
                let mut cells = vec![0; (address + size) as usize];
                cells[address as usize..].fill(u32::MAX);
                let mut dtb = tree(address, size, &[&cells]);
                update_memory_node(&mut dtb, 128 << 20).unwrap();
                cells[address as usize..].fill(0);
                *cells.last_mut().unwrap() = 128 << 20;
                assert_eq!(dtb, tree(address, size, &[&cells]));
            }
        }
        for mut dtb in [
            tree(1, 1, &[]),
            tree(1, 1, &[&[1, 4096]]),
            tree(1, 1, &[&[0, 4096], &[0, 8192]]),
            tree(1, 1, &[&[0, 4096, 4096, 4096]]),
            tree(2, 1, &[&[0, 4096]]),
        ] {
            assert!(update_memory_node(&mut dtb, 128 << 20).is_err());
        }
    }
}
