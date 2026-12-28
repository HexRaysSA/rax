//! Complete i440FX + PIIX3/PIIX4 ACPI AML DSDT builder for Windows and Linux guests.
//!
//! Emits a well-formed ACPI 2.0 AML DSDT declaring:
//! - `\_S5` sleep package (`{ 0, 0, 0, 0 }` -> `PM1_CNT = 0x2000` clean power-off)
//! - `\_PIC` method recording interrupt model (`PICF`: 0 = PIC, 1 = APIC)
//! - `\_SB.CPxx` processor objects (`0..vcpus`)
//! - `\_SB.HPET` (`PNP0103` at `0xFED0_0000`, 1 KiB)
//! - `\_SB.PCI0` (`PNP0A03` Bus 0, `_CRS` I/O + VGA + 32-bit PCI MMIO window, `_PRT` PIC/APIC)
//! - `\_SB.PCI0.ISA` (`00:01.0` PIIX3 ISA bridge with `P40C` PCI config opregion `0x60..0x63`,
//!   `LNKA..LNKD` `PNP0C0F` PCI interrupt links, and legacy ISA devices `PIC`, `DMA0`, `TMR`,
//!   `RTC`, `SPKR`, `KBD`, `MOU`, `FPU`, `COM1`).

use super::{finalize_sdt, push_sdt_header};

/// Encode a 7-character EISA ID (e.g. `"PNP0A03"`) as a little-endian 32-bit integer.
fn eisa_id(s: &str) -> u32 {
    let b = s.as_bytes();
    assert_eq!(b.len(), 7, "EISA ID must be 7 ASCII chars");
    let c0 = b[0] - b'@';
    let c1 = b[1] - b'@';
    let c2 = b[2] - b'@';
    let hex = |c: u8| -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'A'..=b'F' => c - b'A' + 10,
            b'a'..=b'f' => c - b'a' + 10,
            _ => panic!("invalid EISA hex char"),
        }
    };
    let out = [
        (c0 << 2) | (c1 >> 3),
        ((c1 & 0x07) << 5) | c2,
        (hex(b[3]) << 4) | hex(b[4]),
        (hex(b[5]) << 4) | hex(b[6]),
    ];
    u32::from_le_bytes(out)
}

/// Append an ACPI AML `PkgLength` covering `body_len` plus the length field itself.
fn push_pkg_len(out: &mut Vec<u8>, body_len: usize) {
    if body_len + 1 < 64 {
        out.push((body_len + 1) as u8);
    } else if body_len + 2 < 4096 {
        let total = body_len + 2;
        out.push(0x40 | ((total & 0x0F) as u8));
        out.push((total >> 4) as u8);
    } else {
        let total = body_len + 3;
        out.push(0x80 | ((total & 0x0F) as u8));
        out.push(((total >> 4) & 0xFF) as u8);
        out.push(((total >> 12) & 0xFF) as u8);
    }
}

/// Append a 4-byte AML NameSeg (padded with `_`).
fn push_name_seg(out: &mut Vec<u8>, name: &str) {
    let b = name.as_bytes();
    for i in 0..4 {
        out.push(b.get(i).copied().unwrap_or(b'_'));
    }
}

/// Append an AML NameString (supports leading `\` and `.`-separated segments).
fn push_name_str(out: &mut Vec<u8>, path: &str) {
    let rest = if let Some(stripped) = path.strip_prefix('\\') {
        out.push(0x5C); // RootChar
        stripped
    } else {
        path
    };
    let segs: Vec<&str> = rest.split('.').collect();
    match segs.len() {
        1 => push_name_seg(out, segs[0]),
        2 => {
            out.push(0x2E); // DualNamePrefix
            push_name_seg(out, segs[0]);
            push_name_seg(out, segs[1]);
        }
        n => {
            out.push(0x2F); // MultiNamePrefix
            out.push(n as u8);
            for s in segs {
                push_name_seg(out, s);
            }
        }
    }
}

/// Append an AML integer constant using the most compact canonical encoding.
fn push_int(out: &mut Vec<u8>, val: u64) {
    if val == 0 {
        out.push(0x00); // ZeroOp
    } else if val == 1 {
        out.push(0x01); // OneOp
    } else if val <= 0xFF {
        out.push(0x0A); // BytePrefix
        out.push(val as u8);
    } else if val <= 0xFFFF {
        out.push(0x0B); // WordPrefix
        out.extend_from_slice(&(val as u16).to_le_bytes());
    } else if val <= 0xFFFF_FFFF {
        out.push(0x0C); // DWordPrefix
        out.extend_from_slice(&(val as u32).to_le_bytes());
    } else {
        out.push(0x0E); // QWordPrefix
        out.extend_from_slice(&val.to_le_bytes());
    }
}

fn aml_buffer(bytes: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    push_int(&mut body, bytes.len() as u64);
    body.extend_from_slice(bytes);
    let mut out = Vec::with_capacity(body.len() + 4);
    out.push(0x11); // BufferOp
    push_pkg_len(&mut out, body.len());
    out.extend_from_slice(&body);
    out
}

fn aml_package(elements: &[Vec<u8>]) -> Vec<u8> {
    let mut body = Vec::new();
    body.push(elements.len() as u8);
    for elem in elements {
        body.extend_from_slice(elem);
    }
    let mut out = Vec::with_capacity(body.len() + 4);
    out.push(0x12); // PackageOp
    push_pkg_len(&mut out, body.len());
    out.extend_from_slice(&body);
    out
}

fn aml_name(name: &str, value: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(0x08); // NameOp
    push_name_str(&mut out, name);
    out.extend_from_slice(value);
    out
}

fn aml_name_int(name: &str, val: u64) -> Vec<u8> {
    let mut v = Vec::new();
    push_int(&mut v, val);
    aml_name(name, &v)
}

fn aml_scope(name: &str, items: &[Vec<u8>]) -> Vec<u8> {
    let mut body = Vec::new();
    push_name_str(&mut body, name);
    for item in items {
        body.extend_from_slice(item);
    }
    let mut out = Vec::new();
    out.push(0x10); // ScopeOp
    push_pkg_len(&mut out, body.len());
    out.extend_from_slice(&body);
    out
}

fn aml_device(name: &str, items: &[Vec<u8>]) -> Vec<u8> {
    let mut body = Vec::new();
    push_name_str(&mut body, name);
    for item in items {
        body.extend_from_slice(item);
    }
    let mut out = Vec::new();
    out.extend_from_slice(&[0x5B, 0x82]); // ExtOp + DeviceOp
    push_pkg_len(&mut out, body.len());
    out.extend_from_slice(&body);
    out
}

fn aml_method(name: &str, flags: u8, body_ops: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    push_name_str(&mut body, name);
    body.push(flags);
    body.extend_from_slice(body_ops);
    let mut out = Vec::new();
    out.push(0x14); // MethodOp
    push_pkg_len(&mut out, body.len());
    out.extend_from_slice(&body);
    out
}

fn aml_processor(name: &str, proc_id: u8, pblk_addr: u32, pblk_len: u8) -> Vec<u8> {
    let mut body = Vec::new();
    push_name_str(&mut body, name);
    body.push(proc_id);
    body.extend_from_slice(&pblk_addr.to_le_bytes());
    body.push(pblk_len);
    let mut out = Vec::new();
    out.extend_from_slice(&[0x5B, 0x83]); // ExtOp + ProcessorOp
    push_pkg_len(&mut out, body.len());
    out.extend_from_slice(&body);
    out
}

// ---- ACPI Resource Descriptor helpers --------------------------------------

fn res_io(min: u16, max: u16, align: u8, len: u8) -> Vec<u8> {
    let mut out = vec![0x47, 0x01]; // 16-bit decode
    out.extend_from_slice(&min.to_le_bytes());
    out.extend_from_slice(&max.to_le_bytes());
    out.push(align);
    out.push(len);
    out
}

fn res_irq_no_flags(irq: u8) -> Vec<u8> {
    let mask = 1u16 << irq;
    let mut out = vec![0x22];
    out.extend_from_slice(&mask.to_le_bytes());
    out
}

fn res_irq_level_low_shared(mask: u16) -> Vec<u8> {
    // ACPI 6.5 §6.4.2.1: bit0=0 (Level), bit3=1 (ActiveLow), bit4=1 (Shared) => 0x18.
    let mut out = vec![0x23];
    out.extend_from_slice(&mask.to_le_bytes());
    out.push(0x18);
    out
}

fn res_dma(channel: u8) -> Vec<u8> {
    vec![0x2A, 1u8 << channel, 0x00]
}

fn res_mem32_fixed(rw: bool, base: u32, len: u32) -> Vec<u8> {
    let mut out = vec![0x86, 0x09, 0x00, u8::from(rw)];
    out.extend_from_slice(&base.to_le_bytes());
    out.extend_from_slice(&len.to_le_bytes());
    out
}

fn res_word_bus_number(min: u16, max: u16) -> Vec<u8> {
    let len = max.wrapping_sub(min).wrapping_add(1);
    let mut out = vec![0x88, 13, 0, 2, 0x0C, 0x00]; // type=2 BusNumber, MinFixed|MaxFixed
    out.extend_from_slice(&0u16.to_le_bytes()); // gran
    out.extend_from_slice(&min.to_le_bytes());
    out.extend_from_slice(&max.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // translation
    out.extend_from_slice(&len.to_le_bytes());
    out
}

fn res_word_io(min: u16, max: u16) -> Vec<u8> {
    let len = max.wrapping_sub(min).wrapping_add(1);
    let mut out = vec![0x88, 13, 0, 1, 0x0C, 0x03]; // type=1 IO, MinFixed|MaxFixed, EntireRange
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&min.to_le_bytes());
    out.extend_from_slice(&max.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&len.to_le_bytes());
    out
}

fn res_dword_mem(min: u32, max: u32) -> Vec<u8> {
    let len = max.wrapping_sub(min).wrapping_add(1);
    // type=0 Memory, flags=0x0C (MinFixed|MaxFixed), tflags=0x01 (ReadWrite, non-cacheable)
    let mut out = vec![0x87, 23, 0, 0, 0x0C, 0x01];
    out.extend_from_slice(&0u32.to_le_bytes()); // gran
    out.extend_from_slice(&min.to_le_bytes());
    out.extend_from_slice(&max.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // translation
    out.extend_from_slice(&len.to_le_bytes());
    out
}

fn res_template(parts: &[Vec<u8>]) -> Vec<u8> {
    let mut raw = Vec::new();
    for p in parts {
        raw.extend_from_slice(p);
    }
    raw.extend_from_slice(&[0x79, 0x00]); // EndTag
    aml_buffer(&raw)
}

/// Build one PCI Interrupt Link device (`LNKA`..`LNKD`) backed by `00:01.0` `PIRQRC` (`PRQA`..`PRQD`).
fn build_pci_link(name: &str, uid: u64, reg_path: &str) -> Vec<u8> {
    // _PRS: IRQ (Level, ActiveLow, Shared) { 5, 10, 11 }
    let prs = aml_name(
        "_PRS",
        &res_template(&[res_irq_level_low_shared((1 << 5) | (1 << 10) | (1 << 11))]),
    );

    // _STA: If (And (reg, 0x80)) { Return (0x09) } Else { Return (0x0B) }
    let mut sta_body = Vec::new();
    {
        let mut if_body = Vec::new();
        if_body.push(0x7B); // AndOp
        push_name_str(&mut if_body, reg_path);
        push_int(&mut if_body, 0x80);
        if_body.push(0x00); // NullName target
        if_body.push(0xA4); // ReturnOp
        push_int(&mut if_body, 0x09);
        sta_body.push(0xA0); // IfOp
        push_pkg_len(&mut sta_body, if_body.len());
        sta_body.extend_from_slice(&if_body);
        sta_body.push(0xA4); // ReturnOp
        push_int(&mut sta_body, 0x0B);
    }
    let sta = aml_method("_STA", 0, &sta_body);

    // _DIS: Or (reg, 0x80, reg)
    let mut dis_body = Vec::new();
    dis_body.push(0x7D); // OrOp
    push_name_str(&mut dis_body, reg_path);
    push_int(&mut dis_body, 0x80);
    push_name_str(&mut dis_body, reg_path);
    let dis = aml_method("_DIS", 0, &dis_body);

    // _CRS:
    //   Name (RTMP, ResourceTemplate() { IRQ(Level, ActiveLow, Shared) {} })
    //   CreateWordField (RTMP, 1, IRQM)
    //   Store (And (reg, 0x8F), Local0)
    //   If (LNot (And (Local0, 0x80))) { Store (ShiftLeft (1, Local0), IRQM) }
    //   Return (RTMP)
    let mut crs_body = Vec::new();
    crs_body.extend_from_slice(&aml_name(
        "RTMP",
        &res_template(&[res_irq_level_low_shared(0)]),
    ));
    // CreateWordField (RTMP, 1, IRQM)
    crs_body.push(0x8B);
    push_name_str(&mut crs_body, "RTMP");
    push_int(&mut crs_body, 1);
    push_name_str(&mut crs_body, "IRQM");
    // And (reg, 0x8F, Local0)
    crs_body.push(0x7B);
    push_name_str(&mut crs_body, reg_path);
    push_int(&mut crs_body, 0x8F);
    crs_body.push(0x60); // Local0
    // If (LNot (And (Local0, 0x80))) { ShiftLeft (1, Local0, IRQM) }
    {
        let mut if_body = Vec::new();
        if_body.push(0x92); // LNotOp
        if_body.push(0x7B); // AndOp
        if_body.push(0x60); // Local0
        push_int(&mut if_body, 0x80);
        if_body.push(0x00); // NullName
        if_body.push(0x79); // ShiftLeftOp
        push_int(&mut if_body, 1);
        if_body.push(0x60); // Local0
        push_name_str(&mut if_body, "IRQM");
        crs_body.push(0xA0); // IfOp
        push_pkg_len(&mut crs_body, if_body.len());
        crs_body.extend_from_slice(&if_body);
    }
    crs_body.push(0xA4); // ReturnOp
    push_name_str(&mut crs_body, "RTMP");
    let crs = aml_method("_CRS", 0, &crs_body);

    // _SRS (Arg0):
    //   CreateWordField (Arg0, 1, IRQM)
    //   FindSetRightBit (IRQM, Local0)
    //   If (Local0) { Decrement (Local0); Store (Local0, reg) }
    let mut srs_body = Vec::new();
    srs_body.push(0x8B); // CreateWordField
    srs_body.push(0x68); // Arg0
    push_int(&mut srs_body, 1);
    push_name_str(&mut srs_body, "IRQM");
    srs_body.push(0x82); // FindSetRightBitOp
    push_name_str(&mut srs_body, "IRQM");
    srs_body.push(0x60); // Local0
    {
        let mut if_body = Vec::new();
        if_body.push(0x60); // Predicate: Local0 != 0
        if_body.push(0x76); // DecrementOp
        if_body.push(0x60); // Local0
        if_body.push(0x70); // StoreOp
        if_body.push(0x60); // Local0
        push_name_str(&mut if_body, reg_path);
        srs_body.push(0xA0); // IfOp
        push_pkg_len(&mut srs_body, if_body.len());
        srs_body.extend_from_slice(&if_body);
    }
    let srs = aml_method("_SRS", 1, &srs_body);

    aml_device(
        name,
        &[
            aml_name_int("_HID", u64::from(eisa_id("PNP0C0F"))),
            aml_name_int("_UID", uid),
            prs,
            sta,
            dis,
            crs,
            srs,
        ],
    )
}

/// Build `Device (ISA)` (`00:01.0` PIIX3 ISA bridge) with `P40C` PIRQRC field
/// and standard PC legacy ISA devices (`PIC`, `DMA0`, `TMR`, `RTC`, `SPKR`, `KBD`, `MOU`, `FPU`, `COM1`).
fn build_isa_device() -> Vec<u8> {
    // OperationRegion (P40C, PCI_Config, 0x60, 0x04)
    let mut opreg = vec![0x5B, 0x80];
    push_name_str(&mut opreg, "P40C");
    opreg.push(0x02); // PCI_Config space
    push_int(&mut opreg, 0x60);
    push_int(&mut opreg, 0x04);

    // Field (P40C, ByteAcc, NoLock, Preserve) { PRQA, 8, PRQB, 8, PRQC, 8, PRQD, 8 }
    let mut field_body = Vec::new();
    push_name_str(&mut field_body, "P40C");
    field_body.push(0x01); // ByteAcc | NoLock | Preserve
    for reg in ["PRQA", "PRQB", "PRQC", "PRQD"] {
        push_name_seg(&mut field_body, reg);
        field_body.push(8);
    }
    let mut field = vec![0x5B, 0x81];
    push_pkg_len(&mut field, field_body.len());
    field.extend_from_slice(&field_body);

    let pic = aml_device(
        "PIC_",
        &[
            aml_name_int("_HID", u64::from(eisa_id("PNP0000"))),
            aml_name(
                "_CRS",
                &res_template(&[
                    res_io(0x0020, 0x0020, 1, 2),
                    res_io(0x00A0, 0x00A0, 1, 2),
                    res_io(0x04D0, 0x04D0, 1, 2),
                    res_irq_no_flags(2),
                ]),
            ),
        ],
    );

    let dma = aml_device(
        "DMA0",
        &[
            aml_name_int("_HID", u64::from(eisa_id("PNP0200"))),
            aml_name(
                "_CRS",
                &res_template(&[
                    res_io(0x0000, 0x0000, 1, 16),
                    res_io(0x0081, 0x0081, 1, 3),
                    res_io(0x0087, 0x0087, 1, 1),
                    res_io(0x0089, 0x0089, 1, 3),
                    res_io(0x008F, 0x008F, 1, 1),
                    res_io(0x00C0, 0x00C0, 1, 32),
                    res_dma(4),
                ]),
            ),
        ],
    );

    let tmr = aml_device(
        "TMR_",
        &[
            aml_name_int("_HID", u64::from(eisa_id("PNP0100"))),
            aml_name(
                "_CRS",
                &res_template(&[res_io(0x0040, 0x0040, 1, 4), res_irq_no_flags(0)]),
            ),
        ],
    );

    let rtc = aml_device(
        "RTC_",
        &[
            aml_name_int("_HID", u64::from(eisa_id("PNP0B00"))),
            aml_name(
                "_CRS",
                &res_template(&[res_io(0x0070, 0x0070, 1, 2), res_irq_no_flags(8)]),
            ),
        ],
    );

    let spkr = aml_device(
        "SPKR",
        &[
            aml_name_int("_HID", u64::from(eisa_id("PNP0800"))),
            aml_name("_CRS", &res_template(&[res_io(0x0061, 0x0061, 1, 1)])),
        ],
    );

    let kbd = aml_device(
        "KBD_",
        &[
            aml_name_int("_HID", u64::from(eisa_id("PNP0303"))),
            aml_name_int("_STA", 0x0F),
            aml_name(
                "_CRS",
                &res_template(&[
                    res_io(0x0060, 0x0060, 1, 1),
                    res_io(0x0064, 0x0064, 1, 1),
                    res_irq_no_flags(1),
                ]),
            ),
        ],
    );

    let mou = aml_device(
        "MOU_",
        &[
            aml_name_int("_HID", u64::from(eisa_id("PNP0F13"))),
            aml_name_int("_STA", 0x0F),
            aml_name("_CRS", &res_template(&[res_irq_no_flags(12)])),
        ],
    );

    let fpu = aml_device(
        "FPU_",
        &[
            aml_name_int("_HID", u64::from(eisa_id("PNP0C04"))),
            aml_name(
                "_CRS",
                &res_template(&[res_io(0x00F0, 0x00F0, 1, 16), res_irq_no_flags(13)]),
            ),
        ],
    );

    let com1 = aml_device(
        "COM1",
        &[
            aml_name_int("_HID", u64::from(eisa_id("PNP0501"))),
            aml_name_int("_UID", 1),
            aml_name_int("_STA", 0x0F),
            aml_name(
                "_CRS",
                &res_template(&[res_io(0x03F8, 0x03F8, 1, 8), res_irq_no_flags(4)]),
            ),
        ],
    );

    aml_device(
        "ISA_",
        &[
            aml_name_int("_ADR", 0x0001_0000),
            opreg,
            field,
            pic,
            dma,
            tmr,
            rtc,
            spkr,
            kbd,
            mou,
            fpu,
            com1,
        ],
    )
}

/// Build `PCI0._PRT` returning link devices in PIC mode (`PICF == 0`) or direct
/// IOAPIC GSIs (`10`/`11`) in APIC mode (`PICF != 0`).
fn build_pci_prt() -> Vec<u8> {
    const LINKS: [&str; 4] = ["LNKA", "LNKB", "LNKC", "LNKD"];
    const APIC_GSIS: [u64; 4] = [11, 10, 11, 10];

    let mut pic_entries = Vec::new();
    let mut apic_entries = Vec::new();
    for slot in 1u64..=7 {
        for pin in 0u64..4 {
            let link_idx = ((slot + pin - 1) & 3) as usize;
            let addr = (slot << 16) | 0xFFFF;

            let mut a = Vec::new();
            push_int(&mut a, addr);
            let mut p = Vec::new();
            push_int(&mut p, pin);
            let mut zero = Vec::new();
            push_int(&mut zero, 0);

            let mut link_name = Vec::new();
            push_name_str(&mut link_name, LINKS[link_idx]);
            pic_entries.push(aml_package(&[
                a.clone(),
                p.clone(),
                link_name,
                zero.clone(),
            ]));

            let mut gsi = Vec::new();
            push_int(&mut gsi, APIC_GSIS[link_idx]);
            apic_entries.push(aml_package(&[a, p, zero, gsi]));
        }
    }

    let pic_pkg = aml_package(&pic_entries);
    let apic_pkg = aml_package(&apic_entries);

    // Method (_PRT, 0, NotSerialized) {
    //   If (LEqual (\PICF, 0)) { Return (pic_pkg) }
    //   Return (apic_pkg)
    // }
    let mut body = Vec::new();
    {
        let mut if_body = Vec::new();
        if_body.push(0x93); // LEqualOp
        push_name_str(&mut if_body, "\\PICF");
        push_int(&mut if_body, 0);
        if_body.push(0xA4); // ReturnOp
        if_body.extend_from_slice(&pic_pkg);
        body.push(0xA0); // IfOp
        push_pkg_len(&mut body, if_body.len());
        body.extend_from_slice(&if_body);
    }
    body.push(0xA4); // ReturnOp
    body.extend_from_slice(&apic_pkg);
    aml_method("_PRT", 0, &body)
}

/// Build the complete i440FX + PIIX3/PIIX4 DSDT table for real-firmware PC boot.
///
/// `low_ram_end` determines the start of the 32-bit PCI MMIO window
/// (`[low_ram_end, 0xFEBFFFFF]`, clamped to `>= 0x8000_0000` to match SeaBIOS).
pub fn build_pc_firmware_dsdt(vcpus: u32, low_ram_end: u64) -> Vec<u8> {
    let mut t = Vec::new();
    push_sdt_header(&mut t, b"DSDT", 2);

    // Top-level \_S5 = Package (4) { 0, 0, 0, 0 } (SLP_TYP=0 -> PM1_CNT = 0x2000).
    let zero_elem = vec![0x00];
    let s5 = aml_name(
        "\\_S5_",
        &aml_package(&[
            zero_elem.clone(),
            zero_elem.clone(),
            zero_elem.clone(),
            zero_elem,
        ]),
    );
    t.extend_from_slice(&s5);

    // Top-level PICF flag and \_PIC(Arg0) method.
    t.extend_from_slice(&aml_name_int("\\PICF", 0));
    let mut pic_body = Vec::new();
    pic_body.push(0x70); // StoreOp
    pic_body.push(0x68); // Arg0
    push_name_str(&mut pic_body, "\\PICF");
    t.extend_from_slice(&aml_method("\\_PIC", 1, &pic_body));

    // \_SB scope: CPUs, HPET, and PCI0 root bridge.
    let mut sb_items = Vec::new();
    for cpu in 0..vcpus.min(255) {
        let name = format!("CP{:02X}", cpu);
        sb_items.push(aml_processor(&name, cpu as u8, 0x0610, 6));
    }

    let hpet = aml_device(
        "HPET",
        &[
            aml_name_int("_HID", u64::from(eisa_id("PNP0103"))),
            aml_name_int("_UID", 0),
            aml_name_int("_STA", 0x0F),
            aml_name(
                "_CRS",
                &res_template(&[res_mem32_fixed(true, 0xFED0_0000, 0x0400)]),
            ),
        ],
    );
    sb_items.push(hpet);

    // 32-bit PCI MMIO aperture: [max(low_ram_end, 0x8000_0000), 0xFEBF_FFFF].
    let pci_mmio_lo = (low_ram_end.max(0x8000_0000) as u32).min(0xFE00_0000);
    let pci_mmio_hi = 0xFEBF_FFFFu32;

    let pci0 = aml_device(
        "PCI0",
        &[
            aml_name_int("_HID", u64::from(eisa_id("PNP0A03"))),
            aml_name_int("_ADR", 0),
            aml_name_int("_UID", 0),
            aml_name_int("_BBN", 0),
            aml_name(
                "_CRS",
                &res_template(&[
                    res_word_bus_number(0x0000, 0x00FF),
                    res_io(0x0CF8, 0x0CF8, 1, 8),
                    res_word_io(0x0000, 0x0CF7),
                    res_word_io(0x0D00, 0xFFFF),
                    res_dword_mem(0x000A_0000, 0x000B_FFFF),
                    res_dword_mem(pci_mmio_lo, pci_mmio_hi),
                ]),
            ),
            build_isa_device(),
            build_pci_link("LNKA", 1, "\\_SB_.PCI0.ISA_.PRQA"),
            build_pci_link("LNKB", 2, "\\_SB_.PCI0.ISA_.PRQB"),
            build_pci_link("LNKC", 3, "\\_SB_.PCI0.ISA_.PRQC"),
            build_pci_link("LNKD", 4, "\\_SB_.PCI0.ISA_.PRQD"),
            build_pci_prt(),
        ],
    );
    sb_items.push(pci0);

    t.extend_from_slice(&aml_scope("\\_SB_", &sb_items));

    finalize_sdt(&mut t);
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iasl_disassembles_and_recompiles_firmware_dsdt_cleanly() {
        let dsdt = build_pc_firmware_dsdt(2, 0x8000_0000);
        let dir = std::env::temp_dir().join(format!("rax_dsdt_verify_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let aml_path = dir.join("dsdt.aml");
        std::fs::write(&aml_path, &dsdt).unwrap();

        let out = std::process::Command::new("iasl")
            .arg("-d")
            .arg(&aml_path)
            .current_dir(&dir)
            .output();
        let Ok(out) = out else {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        let dsl_path = dir.join("dsdt.dsl");
        let dsl = std::fs::read_to_string(&dsl_path).unwrap_or_default();
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "iasl -d failed:\nstdout:\n{stdout}\nstderr:\n{stderr}\ndsl:\n{dsl}"
        );
        // Also recompile the disassembled ASL with `iasl` to verify zero AML errors.
        let compile = std::process::Command::new("iasl")
            .arg("-p")
            .arg(dir.join("recompiled"))
            .arg(&dsl_path)
            .current_dir(&dir)
            .output();
        let _ = std::fs::remove_dir_all(&dir);
        if let Ok(c) = compile {
            assert!(
                c.status.success(),
                "iasl recompile failed:\nstdout:\n{}\nstderr:\n{}\ndsl:\n{dsl}",
                String::from_utf8_lossy(&c.stdout),
                String::from_utf8_lossy(&c.stderr),
            );
        }
        assert!(
            !dsl.contains("External (") && !dsl.contains("/* Error") && !dsl.contains("ParseError"),
            "disassembled DSDT contains AML decode errors:\n{dsl}"
        );
        assert!(dsl.contains("Name (\\_S5"), "missing _S5 in DSDT:\n{dsl}");
        assert!(
            dsl.contains("Method (\\_PIC"),
            "missing _PIC in DSDT:\n{dsl}"
        );
        assert!(
            dsl.contains("Device (PCI0)"),
            "missing PCI0 in DSDT:\n{dsl}"
        );
        assert!(
            dsl.contains("Device (HPET)"),
            "missing HPET in DSDT:\n{dsl}"
        );
        assert!(
            dsl.contains("Device (LNKA)"),
            "missing LNKA in DSDT:\n{dsl}"
        );
        assert!(
            dsl.contains("Device (COM1)"),
            "missing COM1 in DSDT:\n{dsl}"
        );
    }
}
