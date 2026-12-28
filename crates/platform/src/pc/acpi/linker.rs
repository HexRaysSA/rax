//! QEMU `etc/table-loader` ROMFILE linker builder for SeaBIOS ACPI delivery.
//!
//! Produces the three standard QEMU fw_cfg files:
//! - `etc/acpi/tables` (FACS, DSDT, FADT, MADT, HPET, RSDT, XSDT — no MCFG on i440FX)
//! - `etc/acpi/rsdp` (ACPI 2.0 RSDP allocated in F-segment)
//! - `etc/table-loader` (128-byte `BiosLinkerLoaderEntry` command stream)

use super::dsdt::build_pc_firmware_dsdt;
use super::{
    RSDP_LEN, SDT_HEADER_LEN, build_facs, build_fadt_firmware, build_hpet, build_madt_firmware,
    build_rsdp, build_rsdt, build_xsdt,
};

const FILE_TABLES: &str = "etc/acpi/tables";
const FILE_RSDP: &str = "etc/acpi/rsdp";

const CMD_ALLOCATE: u32 = 1;
const CMD_ADD_POINTER: u32 = 2;
const CMD_ADD_CHECKSUM: u32 = 3;

const ZONE_HIGH: u8 = 1;
const ZONE_FSEG: u8 = 2;

const LOADER_ENTRY_LEN: usize = 128;
const LOADER_NAME_LEN: usize = 56;

/// Complete fw_cfg ACPI payload consumed by SeaBIOS's `acpi_setup()`.
#[derive(Clone, Debug)]
pub struct FirmwareAcpiBundle {
    pub tables: Vec<u8>,
    pub rsdp: Vec<u8>,
    pub table_loader: Vec<u8>,
}

fn write_name(dst: &mut [u8], name: &str) {
    let b = name.as_bytes();
    assert!(b.len() < LOADER_NAME_LEN, "linker filename too long");
    dst[..b.len()].copy_from_slice(b);
}

fn push_allocate(loader: &mut Vec<u8>, file: &str, align: u32, zone: u8) {
    let mut entry = [0u8; LOADER_ENTRY_LEN];
    entry[0..4].copy_from_slice(&CMD_ALLOCATE.to_le_bytes());
    write_name(&mut entry[4..60], file);
    entry[60..64].copy_from_slice(&align.to_le_bytes());
    entry[64] = zone;
    loader.extend_from_slice(&entry);
}

fn push_add_pointer(loader: &mut Vec<u8>, dest: &str, src: &str, offset: u32, size: u8) {
    let mut entry = [0u8; LOADER_ENTRY_LEN];
    entry[0..4].copy_from_slice(&CMD_ADD_POINTER.to_le_bytes());
    write_name(&mut entry[4..60], dest);
    write_name(&mut entry[60..116], src);
    entry[116..120].copy_from_slice(&offset.to_le_bytes());
    entry[120] = size;
    loader.extend_from_slice(&entry);
}

fn push_add_checksum(loader: &mut Vec<u8>, file: &str, offset: u32, start: u32, length: u32) {
    let mut entry = [0u8; LOADER_ENTRY_LEN];
    entry[0..4].copy_from_slice(&CMD_ADD_CHECKSUM.to_le_bytes());
    write_name(&mut entry[4..60], file);
    entry[60..64].copy_from_slice(&offset.to_le_bytes());
    entry[64..68].copy_from_slice(&start.to_le_bytes());
    entry[68..72].copy_from_slice(&length.to_le_bytes());
    loader.extend_from_slice(&entry);
}

fn align_tables(buf: &mut Vec<u8>, align: usize) -> usize {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
    buf.len()
}

/// Build the complete SeaBIOS `etc/acpi/{tables,rsdp}` + `etc/table-loader` bundle
/// for an i440FX + PIIX3/PIIX4 PC machine.
pub fn build_pc_firmware_acpi(vcpus: u32, low_ram_end: u64) -> FirmwareAcpiBundle {
    let mut tables = Vec::new();
    let mut loader = Vec::new();

    // 1. FACS (64-byte aligned per ACPI spec).
    let facs_off = align_tables(&mut tables, 64);
    tables.extend_from_slice(&build_facs());

    // 2. DSDT (complete i440FX + PIIX3/PIIX4 AML).
    let dsdt_off = align_tables(&mut tables, 16);
    let dsdt = build_pc_firmware_dsdt(vcpus, low_ram_end);
    let dsdt_len = dsdt.len();
    tables.extend_from_slice(&dsdt);

    // 3. FADT (FACP) with relative offsets to FACS and DSDT, patched by ADD_POINTER.
    let fadt_off = align_tables(&mut tables, 16);
    let mut fadt = build_fadt_firmware(facs_off as u32, dsdt_off as u32);
    fadt[9] = 0; // zero checksum before ADD_CHECKSUM
    let fadt_len = fadt.len();
    tables.extend_from_slice(&fadt);

    // 4. MADT (APIC) with LAPICs, IOAPIC, ISOs, and Local APIC NMI (LINT1 on all CPUs).
    let madt_off = align_tables(&mut tables, 16);
    let madt = build_madt_firmware(vcpus);
    tables.extend_from_slice(&madt);

    // 5. HPET at 0xFED0_0000 (omitting MCFG — i440FX has no PCIe ECAM).
    let hpet_off = align_tables(&mut tables, 16);
    let hpet = build_hpet();
    tables.extend_from_slice(&hpet);

    // 6. RSDT (32-bit child offsets to FADT, MADT, HPET).
    let rsdt_off = align_tables(&mut tables, 16);
    let child_32 = [fadt_off as u32, madt_off as u32, hpet_off as u32];
    let mut rsdt = build_rsdt(&child_32);
    rsdt[9] = 0;
    let rsdt_len = rsdt.len();
    tables.extend_from_slice(&rsdt);

    // 7. XSDT (64-bit child offsets to FADT, MADT, HPET).
    let xsdt_off = align_tables(&mut tables, 16);
    let child_64 = [fadt_off as u64, madt_off as u64, hpet_off as u64];
    let mut xsdt = build_xsdt(&child_64);
    xsdt[9] = 0;
    let xsdt_len = xsdt.len();
    tables.extend_from_slice(&xsdt);

    // 8. RSDP (36 bytes, allocated in F-segment) with relative offsets to RSDT and XSDT.
    let mut rsdp = build_rsdp(rsdt_off as u32, xsdt_off as u64);
    rsdp[8] = 0; // ACPI 1.0 checksum zeroed before ADD_CHECKSUM
    rsdp[32] = 0; // ACPI 2.0 extended checksum zeroed before ADD_CHECKSUM

    // Emit SeaBIOS linker commands.
    push_allocate(&mut loader, FILE_TABLES, 64, ZONE_HIGH);
    push_allocate(&mut loader, FILE_RSDP, 16, ZONE_FSEG);

    // Patch FADT pointers to FACS/DSDT (32-bit and 64-bit) and checksum FADT.
    push_add_pointer(
        &mut loader,
        FILE_TABLES,
        FILE_TABLES,
        (fadt_off + 36) as u32,
        4,
    );
    push_add_pointer(
        &mut loader,
        FILE_TABLES,
        FILE_TABLES,
        (fadt_off + 40) as u32,
        4,
    );
    push_add_pointer(
        &mut loader,
        FILE_TABLES,
        FILE_TABLES,
        (fadt_off + 132) as u32,
        8,
    );
    push_add_pointer(
        &mut loader,
        FILE_TABLES,
        FILE_TABLES,
        (fadt_off + 140) as u32,
        8,
    );
    push_add_checksum(
        &mut loader,
        FILE_TABLES,
        (fadt_off + 9) as u32,
        fadt_off as u32,
        fadt_len as u32,
    );

    // Patch RSDT child pointers and checksum RSDT.
    for i in 0..child_32.len() {
        push_add_pointer(
            &mut loader,
            FILE_TABLES,
            FILE_TABLES,
            (rsdt_off + SDT_HEADER_LEN + i * 4) as u32,
            4,
        );
    }
    push_add_checksum(
        &mut loader,
        FILE_TABLES,
        (rsdt_off + 9) as u32,
        rsdt_off as u32,
        rsdt_len as u32,
    );

    // Patch XSDT child pointers and checksum XSDT.
    for i in 0..child_64.len() {
        push_add_pointer(
            &mut loader,
            FILE_TABLES,
            FILE_TABLES,
            (xsdt_off + SDT_HEADER_LEN + i * 8) as u32,
            8,
        );
    }
    push_add_checksum(
        &mut loader,
        FILE_TABLES,
        (xsdt_off + 9) as u32,
        xsdt_off as u32,
        xsdt_len as u32,
    );

    // Patch RSDP pointers to RSDT (32-bit) and XSDT (64-bit) and compute both checksums.
    push_add_pointer(&mut loader, FILE_RSDP, FILE_TABLES, 16, 4);
    push_add_pointer(&mut loader, FILE_RSDP, FILE_TABLES, 24, 8);
    push_add_checksum(&mut loader, FILE_RSDP, 8, 0, 20);
    push_add_checksum(&mut loader, FILE_RSDP, 32, 0, RSDP_LEN as u32);

    let _ = dsdt_len;
    FirmwareAcpiBundle {
        tables,
        rsdp,
        table_loader: loader,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn read_cstr(buf: &[u8]) -> &str {
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        std::str::from_utf8(&buf[..end]).unwrap()
    }

    fn byte_sum(slice: &[u8]) -> u8 {
        slice.iter().fold(0u8, |a, &b| a.wrapping_add(b))
    }

    /// Pure-Rust implementation of SeaBIOS's `romfile_loader_execute` verifying
    /// every allocation, pointer relocation, table signature, and checksum.
    #[test]
    fn seabios_linker_relocates_and_checksums_every_table() {
        let bundle = build_pc_firmware_acpi(2, 0x8000_0000);
        assert_eq!(bundle.table_loader.len() % LOADER_ENTRY_LEN, 0);

        let mut files: HashMap<String, (u64, Vec<u8>)> = HashMap::new();
        let mut high_cursor = 0x7FFE_0000u64;
        let mut fseg_cursor = 0x000F_5000u64;

        for entry in bundle.table_loader.chunks_exact(LOADER_ENTRY_LEN) {
            let cmd = u32::from_le_bytes(entry[0..4].try_into().unwrap());
            match cmd {
                CMD_ALLOCATE => {
                    let name = read_cstr(&entry[4..60]).to_string();
                    let align =
                        u64::from(u32::from_le_bytes(entry[60..64].try_into().unwrap())).max(1);
                    let zone = entry[64];
                    let bytes = match name.as_str() {
                        FILE_TABLES => bundle.tables.clone(),
                        FILE_RSDP => bundle.rsdp.clone(),
                        other => panic!("unexpected allocate file {other}"),
                    };
                    let base = if zone == ZONE_FSEG {
                        fseg_cursor = (fseg_cursor + align - 1) & !(align - 1);
                        let b = fseg_cursor;
                        fseg_cursor += bytes.len() as u64;
                        b
                    } else {
                        high_cursor = (high_cursor + align - 1) & !(align - 1);
                        let b = high_cursor;
                        high_cursor += bytes.len() as u64;
                        b
                    };
                    files.insert(name, (base, bytes));
                }
                CMD_ADD_POINTER => {
                    let dest = read_cstr(&entry[4..60]).to_string();
                    let src = read_cstr(&entry[60..116]).to_string();
                    let off = u32::from_le_bytes(entry[116..120].try_into().unwrap()) as usize;
                    let size = entry[120];
                    let src_base = files[&src].0;
                    let dst_buf = &mut files.get_mut(&dest).unwrap().1;
                    match size {
                        4 => {
                            let cur = u32::from_le_bytes(dst_buf[off..off + 4].try_into().unwrap());
                            let val = cur.wrapping_add(src_base as u32);
                            dst_buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
                        }
                        8 => {
                            let cur = u64::from_le_bytes(dst_buf[off..off + 8].try_into().unwrap());
                            let val = cur.wrapping_add(src_base);
                            dst_buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
                        }
                        other => panic!("unsupported pointer size {other}"),
                    }
                }
                CMD_ADD_CHECKSUM => {
                    let file = read_cstr(&entry[4..60]).to_string();
                    let off = u32::from_le_bytes(entry[60..64].try_into().unwrap()) as usize;
                    let start = u32::from_le_bytes(entry[64..68].try_into().unwrap()) as usize;
                    let len = u32::from_le_bytes(entry[68..72].try_into().unwrap()) as usize;
                    let buf = &mut files.get_mut(&file).unwrap().1;
                    let sum = byte_sum(&buf[start..start + len]);
                    buf[off] = buf[off].wrapping_sub(sum);
                }
                other => panic!("unknown linker cmd {other}"),
            }
        }

        let (_, rsdp) = &files[FILE_RSDP];
        assert_eq!(&rsdp[0..8], b"RSD PTR ");
        assert_eq!(byte_sum(&rsdp[0..20]), 0);
        assert_eq!(byte_sum(rsdp), 0);

        let (tables_base, tables) = &files[FILE_TABLES];
        let slice_at = |phys: u64| -> &[u8] {
            let off = (phys - *tables_base) as usize;
            let len = u32::from_le_bytes(tables[off + 4..off + 8].try_into().unwrap()) as usize;
            &tables[off..off + len]
        };

        let rsdt_phys = u64::from(u32::from_le_bytes(rsdp[16..20].try_into().unwrap()));
        let xsdt_phys = u64::from_le_bytes(rsdp[24..32].try_into().unwrap());
        let rsdt = slice_at(rsdt_phys);
        let xsdt = slice_at(xsdt_phys);
        assert_eq!(&rsdt[0..4], b"RSDT");
        assert_eq!(&xsdt[0..4], b"XSDT");
        assert_eq!(byte_sum(rsdt), 0);
        assert_eq!(byte_sum(xsdt), 0);

        // Expect exactly 3 tables in XSDT: FACP, APIC, HPET (no MCFG on i440FX!).
        let count = (xsdt.len() - SDT_HEADER_LEN) / 8;
        assert_eq!(count, 3);
        let mut sigs = Vec::new();
        for i in 0..count {
            let ptr = u64::from_le_bytes(
                xsdt[SDT_HEADER_LEN + i * 8..SDT_HEADER_LEN + (i + 1) * 8]
                    .try_into()
                    .unwrap(),
            );
            let tbl = slice_at(ptr);
            assert_eq!(byte_sum(tbl), 0);
            sigs.push(&tbl[0..4]);
            if &tbl[0..4] == b"FACP" {
                assert_eq!(tbl[108], 0x32, "FADT CENTURY must be CMOS 0x32");
                assert_eq!(
                    u16::from_le_bytes(tbl[109..111].try_into().unwrap()),
                    0x0003,
                    "IAPC_BOOT_ARCH must advertise LEGACY_DEVICES | 8042"
                );
                let facs_phys = u64::from_le_bytes(tbl[132..140].try_into().unwrap());
                let dsdt_phys = u64::from_le_bytes(tbl[140..148].try_into().unwrap());
                assert_eq!(&slice_at(facs_phys)[0..4], b"FACS");
                let dsdt = slice_at(dsdt_phys);
                assert_eq!(&dsdt[0..4], b"DSDT");
                assert_eq!(byte_sum(dsdt), 0);
                assert!(dsdt.len() > 256, "firmware DSDT must carry full PIIX4 AML");
            }
        }
        assert_eq!(sigs, vec![b"FACP", b"APIC", b"HPET"]);
    }
}
