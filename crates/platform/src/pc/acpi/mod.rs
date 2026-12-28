//! ACPI firmware table builders (direct-kernel static tables + SeaBIOS
//! `etc/table-loader` dynamic tables with complete i440FX/PIIX4 AML DSDT).

#![allow(dead_code)]

pub mod dsdt;
pub mod linker;

pub use dsdt::build_pc_firmware_dsdt;
pub use linker::{FirmwareAcpiBundle, build_pc_firmware_acpi};

// ---------------------------------------------------------------------------
// Hardware constants
// ---------------------------------------------------------------------------

pub const LOCAL_APIC_BASE: u32 = 0xFEE0_0000;
pub const IO_APIC_BASE: u32 = 0xFEC0_0000;
pub const HPET_BASE: u64 = 0xFED0_0000;
pub const IO_APIC_ID: u8 = 0;

const PM1A_EVT_BLK: u32 = 0x0600;
const PM1A_CNT_BLK: u32 = 0x0604;
const PM_TMR_BLK: u32 = 0x0608;
const GPE0_BLK: u32 = 0x0620;
const SCI_INT: u16 = 9;
const SMI_CMD: u32 = 0x00B2;
const ACPI_ENABLE: u8 = 0xF1;
const ACPI_DISABLE: u8 = 0xF0;

const OEM_ID: &[u8; 6] = b"RAXVMM";
const OEM_TABLE_ID: &[u8; 8] = b"RAXACPI ";
const OEM_REVISION: u32 = 1;
const CREATOR_ID: &[u8; 4] = b"RAX ";
const CREATOR_REVISION: u32 = 1;

pub const SDT_HEADER_LEN: usize = 36;
pub const RSDP_LEN: usize = 36;
pub const FACS_LEN: usize = 64;
pub const DEFAULT_ECAM_BASE: u64 = 0xB000_0000;
pub const DEFAULT_PCI_BUS_END: u8 = 0xFF;

// ---------------------------------------------------------------------------
// Checksum & SDT header helpers
// ---------------------------------------------------------------------------

fn compute_checksum(bytes: &[u8]) -> u8 {
    let sum = bytes.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    0u8.wrapping_sub(sum)
}

fn set_checksum(bytes: &mut [u8], start: usize, end: usize, csum_off: usize) {
    bytes[csum_off] = 0;
    bytes[csum_off] = compute_checksum(&bytes[start..end]);
}

pub(super) fn push_sdt_header(out: &mut Vec<u8>, signature: &[u8; 4], revision: u8) {
    out.extend_from_slice(signature);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.push(revision);
    out.push(0);
    out.extend_from_slice(OEM_ID);
    out.extend_from_slice(OEM_TABLE_ID);
    out.extend_from_slice(&OEM_REVISION.to_le_bytes());
    out.extend_from_slice(CREATOR_ID);
    out.extend_from_slice(&CREATOR_REVISION.to_le_bytes());
}

pub(super) fn finalize_sdt(table: &mut Vec<u8>) {
    let len = table.len() as u32;
    table[4..8].copy_from_slice(&len.to_le_bytes());
    let total = table.len();
    set_checksum(table, 0, total, 9);
}

fn push_gas(out: &mut Vec<u8>, space_id: u8, bit_width: u8, address: u64) {
    push_gas_with_access(out, space_id, bit_width, 0, address);
}

fn push_gas_with_access(
    out: &mut Vec<u8>,
    space_id: u8,
    bit_width: u8,
    access_size: u8,
    address: u64,
) {
    out.push(space_id);
    out.push(bit_width);
    out.push(0); // bit_offset
    out.push(access_size);
    out.extend_from_slice(&address.to_le_bytes());
}

// ---------------------------------------------------------------------------
// RSDP / RSDT / XSDT
// ---------------------------------------------------------------------------

pub fn build_rsdp(rsdt_addr: u32, xsdt_addr: u64) -> Vec<u8> {
    let mut rsdp = Vec::with_capacity(RSDP_LEN);
    rsdp.extend_from_slice(b"RSD PTR ");
    rsdp.push(0);
    rsdp.extend_from_slice(OEM_ID);
    rsdp.push(2);
    rsdp.extend_from_slice(&rsdt_addr.to_le_bytes());
    rsdp.extend_from_slice(&(RSDP_LEN as u32).to_le_bytes());
    rsdp.extend_from_slice(&xsdt_addr.to_le_bytes());
    rsdp.push(0);
    rsdp.extend_from_slice(&[0u8; 3]);
    set_checksum(&mut rsdp, 0, 20, 8);
    set_checksum(&mut rsdp, 0, RSDP_LEN, 32);
    rsdp
}

pub fn build_rsdt(entries: &[u32]) -> Vec<u8> {
    let mut t = Vec::new();
    push_sdt_header(&mut t, b"RSDT", 1);
    for &e in entries {
        t.extend_from_slice(&e.to_le_bytes());
    }
    finalize_sdt(&mut t);
    t
}

pub fn build_xsdt(entries: &[u64]) -> Vec<u8> {
    let mut t = Vec::new();
    push_sdt_header(&mut t, b"XSDT", 1);
    for &e in entries {
        t.extend_from_slice(&e.to_le_bytes());
    }
    finalize_sdt(&mut t);
    t
}

// ---------------------------------------------------------------------------
// FADT (FACP)
// ---------------------------------------------------------------------------

fn build_fadt_inner(facs_addr: u32, dsdt_addr: u32, firmware: bool) -> Vec<u8> {
    let mut t = Vec::new();
    push_sdt_header(&mut t, b"FACP", 6);

    t.extend_from_slice(&facs_addr.to_le_bytes()); // 36: FIRMWARE_CTRL
    t.extend_from_slice(&dsdt_addr.to_le_bytes()); // 40: DSDT
    t.push(0); // 44: reserved
    t.push(1); // 45: Preferred_PM_Profile (Desktop)
    t.extend_from_slice(&SCI_INT.to_le_bytes()); // 46: SCI_INT
    t.extend_from_slice(&SMI_CMD.to_le_bytes()); // 48: SMI_CMD
    t.push(ACPI_ENABLE); // 52: ACPI_ENABLE
    t.push(ACPI_DISABLE); // 53: ACPI_DISABLE
    t.push(0); // 54: S4BIOS_REQ
    t.push(0); // 55: PSTATE_CNT
    t.extend_from_slice(&PM1A_EVT_BLK.to_le_bytes()); // 56: PM1a_EVT_BLK
    t.extend_from_slice(&0u32.to_le_bytes()); // 60: PM1b_EVT_BLK
    t.extend_from_slice(&PM1A_CNT_BLK.to_le_bytes()); // 64: PM1a_CNT_BLK
    t.extend_from_slice(&0u32.to_le_bytes()); // 68: PM1b_CNT_BLK
    t.extend_from_slice(&0u32.to_le_bytes()); // 72: PM2_CNT_BLK
    t.extend_from_slice(&PM_TMR_BLK.to_le_bytes()); // 76: PM_TMR_BLK
    t.extend_from_slice(&(if firmware { GPE0_BLK } else { 0 }).to_le_bytes()); // 80: GPE0_BLK
    t.extend_from_slice(&0u32.to_le_bytes()); // 84: GPE1_BLK
    t.push(4); // 88: PM1_EVT_LEN
    t.push(2); // 89: PM1_CNT_LEN
    t.push(0); // 90: PM2_CNT_LEN
    t.push(4); // 91: PM_TMR_LEN
    t.push(if firmware { 4 } else { 0 }); // 92: GPE0_BLK_LEN
    t.push(0); // 93: GPE1_BLK_LEN
    t.push(0); // 94: GPE1_BASE
    t.push(0); // 95: CST_CNT
    t.extend_from_slice(&0u16.to_le_bytes()); // 96: P_LVL2_LAT
    t.extend_from_slice(&0u16.to_le_bytes()); // 98: P_LVL3_LAT
    t.extend_from_slice(&0u16.to_le_bytes()); // 100: FLUSH_SIZE
    t.extend_from_slice(&0u16.to_le_bytes()); // 102: FLUSH_STRIDE
    t.push(0); // 104: DUTY_OFFSET
    t.push(0); // 105: DUTY_WIDTH
    t.push(0); // 106: DAY_ALRM
    t.push(0); // 107: MON_ALRM
    t.push(if firmware { 0x32 } else { 0 }); // 108: CENTURY (CMOS 0x32)
    let boot_arch: u16 = if firmware { 0x0003 } else { 0x0002 }; // LEGACY_DEVICES | 8042
    t.extend_from_slice(&boot_arch.to_le_bytes()); // 109: IAPC_BOOT_ARCH
    t.push(0); // 111: reserved
    // WBINVD | PROC_C1 | SLP_BUTTON | TMR_VAL_EXT | RESET_REG_SUP
    let flags: u32 = (1 << 0) | (1 << 2) | (1 << 5) | (1 << 8) | (1 << 10);
    t.extend_from_slice(&flags.to_le_bytes()); // 112: Flags
    // ACPI 6.0 GAS AccessSize: 1=Byte, 2=Word, 3=DWord. Windows 10 pmregs.c
    // treats AccessSize=0 as 1 byte and bugchecks 0x5C (0x8200) if smaller than
    // the register's architectural access width (2B for PM1a, 4B for PM_TMR).
    let (reset_acc, pm1_acc, tmr_acc, gpe_acc) = if firmware { (1, 2, 3, 1) } else { (0, 0, 0, 0) };
    push_gas_with_access(&mut t, 1, 8, reset_acc, 0x0000_0CF9); // 116: RESET_REG
    t.push(0x06); // 128: RESET_VALUE
    t.extend_from_slice(&0u16.to_le_bytes()); // 129: ARM_BOOT_ARCH
    t.push(0); // 131: FADT minor version
    t.extend_from_slice(&u64::from(facs_addr).to_le_bytes()); // 132: X_FIRMWARE_CTRL
    t.extend_from_slice(&u64::from(dsdt_addr).to_le_bytes()); // 140: X_DSDT
    push_gas_with_access(&mut t, 1, 32, pm1_acc, u64::from(PM1A_EVT_BLK)); // 148: X_PM1a_EVT_BLK
    push_gas(&mut t, 0, 0, 0); // 160: X_PM1b_EVT_BLK
    push_gas_with_access(&mut t, 1, 16, pm1_acc, u64::from(PM1A_CNT_BLK)); // 172: X_PM1a_CNT_BLK
    push_gas(&mut t, 0, 0, 0); // 184: X_PM1b_CNT_BLK
    push_gas(&mut t, 0, 0, 0); // 196: X_PM2_CNT_BLK
    push_gas_with_access(&mut t, 1, 32, tmr_acc, u64::from(PM_TMR_BLK)); // 208: X_PM_TMR_BLK
    if firmware {
        push_gas_with_access(&mut t, 1, 32, gpe_acc, u64::from(GPE0_BLK)); // 220: X_GPE0_BLK
    } else {
        push_gas(&mut t, 0, 0, 0);
    }
    push_gas(&mut t, 0, 0, 0); // 232: X_GPE1_BLK
    push_gas(&mut t, 0, 0, 0); // 244: SLEEP_CONTROL_REG
    push_gas(&mut t, 0, 0, 0); // 256: SLEEP_STATUS_REG
    t.extend_from_slice(b"RAXVMM\0\0"); // 268: Hypervisor Vendor Identity

    finalize_sdt(&mut t);
    t
}

pub fn build_fadt(facs_addr: u32, dsdt_addr: u32) -> Vec<u8> {
    build_fadt_inner(facs_addr, dsdt_addr, false)
}

pub(super) fn build_fadt_firmware(facs_addr: u32, dsdt_addr: u32) -> Vec<u8> {
    build_fadt_inner(facs_addr, dsdt_addr, true)
}

// ---------------------------------------------------------------------------
// MADT (APIC)
// ---------------------------------------------------------------------------

const MADT_PCAT_COMPAT: u32 = 1 << 0;
const MADT_TYPE_LOCAL_APIC: u8 = 0;
const MADT_TYPE_IO_APIC: u8 = 1;
const MADT_TYPE_INT_SRC_OVERRIDE: u8 = 2;
const MADT_TYPE_LOCAL_APIC_NMI: u8 = 4;

fn push_local_apic(out: &mut Vec<u8>, processor_uid: u8, apic_id: u8) {
    out.push(MADT_TYPE_LOCAL_APIC);
    out.push(8);
    out.push(processor_uid);
    out.push(apic_id);
    out.extend_from_slice(&1u32.to_le_bytes());
}

fn push_io_apic(out: &mut Vec<u8>, io_apic_id: u8, address: u32, gsi_base: u32) {
    out.push(MADT_TYPE_IO_APIC);
    out.push(12);
    out.push(io_apic_id);
    out.push(0);
    out.extend_from_slice(&address.to_le_bytes());
    out.extend_from_slice(&gsi_base.to_le_bytes());
}

fn push_int_src_override(out: &mut Vec<u8>, bus: u8, source: u8, gsi: u32, flags: u16) {
    out.push(MADT_TYPE_INT_SRC_OVERRIDE);
    out.push(10);
    out.push(bus);
    out.push(source);
    out.extend_from_slice(&gsi.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
}

fn push_local_apic_nmi(out: &mut Vec<u8>, acpi_uid: u8, flags: u16, lint: u8) {
    out.push(MADT_TYPE_LOCAL_APIC_NMI);
    out.push(6);
    out.push(acpi_uid);
    out.extend_from_slice(&flags.to_le_bytes());
    out.push(lint);
}

fn build_madt_inner(cpu_count: u32, include_nmi: bool) -> Vec<u8> {
    let mut t = Vec::new();
    push_sdt_header(&mut t, b"APIC", 5);
    t.extend_from_slice(&LOCAL_APIC_BASE.to_le_bytes());
    t.extend_from_slice(&MADT_PCAT_COMPAT.to_le_bytes());
    for cpu in 0..cpu_count {
        push_local_apic(&mut t, cpu as u8, cpu as u8);
    }
    push_io_apic(&mut t, IO_APIC_ID, IO_APIC_BASE, 0);
    push_int_src_override(&mut t, 0, 0, 2, 0);
    push_int_src_override(&mut t, 0, 9, 9, 0x000D);
    if include_nmi {
        // Local APIC NMI on LINT1 for all processors (0xFF).
        push_local_apic_nmi(&mut t, 0xFF, 0x0000, 1);
    }
    finalize_sdt(&mut t);
    t
}

pub fn build_madt(cpu_count: u32) -> Vec<u8> {
    build_madt_inner(cpu_count, false)
}

pub(super) fn build_madt_firmware(cpu_count: u32) -> Vec<u8> {
    build_madt_inner(cpu_count, true)
}

pub fn madt_count_local_apics(madt: &[u8]) -> usize {
    count_madt_entries(madt, MADT_TYPE_LOCAL_APIC)
}

pub fn madt_count_io_apics(madt: &[u8]) -> usize {
    count_madt_entries(madt, MADT_TYPE_IO_APIC)
}

fn count_madt_entries(madt: &[u8], entry_type: u8) -> usize {
    let mut count = 0;
    let mut off = 44;
    while off + 2 <= madt.len() {
        let etype = madt[off];
        let elen = madt[off + 1] as usize;
        if elen == 0 || off + elen > madt.len() {
            break;
        }
        if etype == entry_type {
            count += 1;
        }
        off += elen;
    }
    count
}

// ---------------------------------------------------------------------------
// HPET / MCFG / DSDT (minimal legacy) / FACS
// ---------------------------------------------------------------------------

pub fn build_hpet() -> Vec<u8> {
    let mut t = Vec::new();
    push_sdt_header(&mut t, b"HPET", 1);
    let event_timer_block_id: u32 = (0x8086 << 16) | (1 << 15) | (1 << 13) | (2 << 8) | 0x01;
    t.extend_from_slice(&event_timer_block_id.to_le_bytes());
    push_gas(&mut t, 0, 64, HPET_BASE);
    t.push(0);
    t.extend_from_slice(&0x0080u16.to_le_bytes());
    t.push(0);
    finalize_sdt(&mut t);
    t
}

pub fn build_mcfg(ecam_base: u64, bus_start: u8, bus_end: u8) -> Vec<u8> {
    let mut t = Vec::new();
    push_sdt_header(&mut t, b"MCFG", 1);
    t.extend_from_slice(&0u64.to_le_bytes());
    t.extend_from_slice(&ecam_base.to_le_bytes());
    t.extend_from_slice(&0u16.to_le_bytes());
    t.push(bus_start);
    t.push(bus_end);
    t.extend_from_slice(&0u32.to_le_bytes());
    finalize_sdt(&mut t);
    t
}

pub fn build_dsdt() -> Vec<u8> {
    let mut t = Vec::new();
    push_sdt_header(&mut t, b"DSDT", 2);
    let aml: [u8; 6] = [0x10, 0x05, b'_', b'S', b'B', b'_'];
    t.extend_from_slice(&aml);
    finalize_sdt(&mut t);
    t
}

pub fn build_facs() -> Vec<u8> {
    let mut t = vec![0u8; FACS_LEN];
    t[0..4].copy_from_slice(b"FACS");
    t[4..8].copy_from_slice(&(FACS_LEN as u32).to_le_bytes());
    t[32] = 2;
    t
}

// ---------------------------------------------------------------------------
// Direct-kernel static ACPI orchestrator
// ---------------------------------------------------------------------------

fn align16(addr: u64) -> u64 {
    (addr + 15) & !15
}

pub struct AcpiTables {
    pub rsdp: (u64, Vec<u8>),
    pub tables: Vec<(u64, Vec<u8>)>,
}

pub fn build_acpi_tables(
    base: u64,
    cpu_count: u32,
    ecam_base: u64,
    bus_end: u8,
) -> (Vec<u8>, Vec<(u64, Vec<u8>)>) {
    let facs = build_facs();
    let dsdt = build_dsdt();
    let mut cursor = align16(base);
    let _rsdp_addr = cursor;
    cursor = align16(cursor + RSDP_LEN as u64);
    let facs_addr = cursor;
    cursor = align16(cursor + facs.len() as u64);
    let dsdt_addr = cursor;
    cursor = align16(cursor + dsdt.len() as u64);

    let fadt = build_fadt(facs_addr as u32, dsdt_addr as u32);
    let fadt_addr = cursor;
    cursor = align16(cursor + fadt.len() as u64);

    let madt = build_madt(cpu_count);
    let madt_addr = cursor;
    cursor = align16(cursor + madt.len() as u64);

    let hpet = build_hpet();
    let hpet_addr = cursor;
    cursor = align16(cursor + hpet.len() as u64);

    let mcfg = build_mcfg(ecam_base, 0, bus_end);
    let mcfg_addr = cursor;
    cursor = align16(cursor + mcfg.len() as u64);

    let child_32 = [
        fadt_addr as u32,
        madt_addr as u32,
        hpet_addr as u32,
        mcfg_addr as u32,
    ];
    let child_64 = [fadt_addr, madt_addr, hpet_addr, mcfg_addr];

    let rsdt = build_rsdt(&child_32);
    let rsdt_addr = cursor;
    cursor = align16(cursor + rsdt.len() as u64);

    let xsdt = build_xsdt(&child_64);
    let xsdt_addr = cursor;

    let rsdp = build_rsdp(rsdt_addr as u32, xsdt_addr);
    let tables = vec![
        (facs_addr, facs),
        (dsdt_addr, dsdt),
        (fadt_addr, fadt),
        (madt_addr, madt),
        (hpet_addr, hpet),
        (mcfg_addr, mcfg),
        (rsdt_addr, rsdt),
        (xsdt_addr, xsdt),
    ];
    (rsdp, tables)
}

pub fn build_acpi_tables_struct(base: u64, cpu_count: u32) -> AcpiTables {
    let rsdp_addr = align16(base);
    let (rsdp, tables) = build_acpi_tables(base, cpu_count, DEFAULT_ECAM_BASE, DEFAULT_PCI_BUS_END);
    AcpiTables {
        rsdp: (rsdp_addr, rsdp),
        tables,
    }
}

pub const ACPI_RSDP_ADDR: u64 = 0x000E_0000;
pub const ACPI_TABLES_BASE: u64 = 0x000E_1000;
const ACPI_WINDOW_END: u64 = 0x000F_0000;

pub fn publish(
    memory: &vm_memory::GuestMemoryMmap,
    cpu_count: u8,
    boot_image: Option<&std::ops::Range<u64>>,
) -> rax_core::Result<()> {
    use vm_memory::{Bytes, GuestAddress, GuestMemory};
    if cpu_count == 0 {
        return Ok(());
    }
    if let Some(image) = boot_image
        && !image.is_empty()
        && ACPI_RSDP_ADDR < image.end
        && image.start < ACPI_WINDOW_END
    {
        return Ok(());
    }
    let window_len = (ACPI_WINDOW_END - ACPI_RSDP_ADDR) as usize;
    if !memory.check_range(GuestAddress(ACPI_RSDP_ADDR), window_len) {
        return Ok(());
    }
    let acpi = build_acpi_tables_struct(ACPI_TABLES_BASE, u32::from(cpu_count));
    for (addr, blob) in &acpi.tables {
        if *addr < ACPI_TABLES_BASE
            || addr
                .checked_add(blob.len() as u64)
                .is_none_or(|end| end > ACPI_WINDOW_END)
        {
            return Ok(());
        }
    }
    for (addr, blob) in &acpi.tables {
        memory.write_slice(blob, GuestAddress(*addr))?;
    }
    memory.write_slice(&acpi.rsdp.1, GuestAddress(ACPI_RSDP_ADDR))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn byte_sum(t: &[u8]) -> u8 {
        t.iter().fold(0u8, |a, &b| a.wrapping_add(b))
    }

    fn rd_u32(t: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(t[off..off + 4].try_into().unwrap())
    }

    fn rd_u64(t: &[u8], off: usize) -> u64 {
        u64::from_le_bytes(t[off..off + 8].try_into().unwrap())
    }

    #[test]
    fn sdt_header_checksums_sum_to_zero() {
        let tables: Vec<(&str, Vec<u8>)> = vec![
            ("RSDT", build_rsdt(&[0x1000, 0x2000])),
            ("XSDT", build_xsdt(&[0x1000, 0x2000])),
            ("FACP", build_fadt(0x1000, 0x2000)),
            ("APIC", build_madt(4)),
            ("HPET", build_hpet()),
            ("MCFG", build_mcfg(0xB000_0000, 0, 0xFF)),
            ("DSDT", build_dsdt()),
            ("FW_DSDT", build_pc_firmware_dsdt(2, 0x8000_0000)),
        ];
        for (name, t) in tables {
            assert_eq!(byte_sum(&t), 0, "{name} checksum does not sum to 0");
        }
    }

    #[test]
    fn rsdp_and_madt_entries_valid() {
        let rsdp = build_rsdp(0x1234, 0x5678_9ABC);
        assert_eq!(&rsdp[0..8], b"RSD PTR ");
        assert_eq!(byte_sum(&rsdp[0..20]), 0);
        assert_eq!(byte_sum(&rsdp), 0);

        let madt = build_madt(8);
        assert_eq!(madt_count_local_apics(&madt), 8);
        assert_eq!(madt_count_io_apics(&madt), 1);
        assert_eq!(count_madt_entries(&madt, MADT_TYPE_INT_SRC_OVERRIDE), 2);

        let fw_madt = build_madt_firmware(2);
        assert_eq!(madt_count_local_apics(&fw_madt), 2);
        assert_eq!(count_madt_entries(&fw_madt, MADT_TYPE_LOCAL_APIC_NMI), 1);
    }

    #[test]
    fn orchestrator_places_tables_and_pointers_resolve() {
        let base = 0x000F_0000u64;
        let (rsdp, tables) = build_acpi_tables(base, 4, DEFAULT_ECAM_BASE, DEFAULT_PCI_BUS_END);
        assert_eq!(&rsdp[0..8], b"RSD PTR ");
        assert_eq!(byte_sum(&rsdp), 0);
        let map: std::collections::HashMap<u64, &Vec<u8>> =
            tables.iter().map(|(a, b)| (*a, b)).collect();
        let rsdt = map[&(rd_u32(&rsdp, 16) as u64)];
        let xsdt = map[&rd_u64(&rsdp, 24)];
        assert_eq!(&rsdt[0..4], b"RSDT");
        assert_eq!(&xsdt[0..4], b"XSDT");
        assert_eq!((xsdt.len() - SDT_HEADER_LEN) / 8, 4);
    }
}
