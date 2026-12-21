use super::*;
use std::io::Cursor;

fn header() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&ARCH_X86_64.to_le_bytes());
    out
}

fn record(out: &mut Vec<u8>, tag: u8, aux: u8, a: u64, b: u64, c: u64) {
    out.push(tag);
    out.push(aux);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&a.to_le_bytes());
    out.extend_from_slice(&b.to_le_bytes());
    out.extend_from_slice(&c.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
}

#[test]
fn classifies_code_context_and_pointer_table() {
    let mut bytes = header();
    bytes.push(TAG_SNAPSHOT);
    bytes.push(0);
    bytes.extend_from_slice(&0u16.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    // code page 0x1000
    record(&mut bytes, TAG_EXEC, 4, 0x1000, 0, 0x1000);
    record(&mut bytes, TAG_EXEC, 4, 0x1010, 0, 0x1010);
    // context page 0x8000 written from code pages 0x1000 and 0x2000
    for i in 0..32u64 {
        let rip = if i % 2 == 0 { 0x1000 } else { 0x2000 };
        record(&mut bytes, TAG_WRITE, 8, 0x8000 + i * 8, 0x1000 + i, rip);
    }
    record(&mut bytes, TAG_EXEC, 4, 0x2000, 0, 0x2000);
    record(&mut bytes, TAG_EXEC, 4, 0x2010, 0, 0x2010);
    // self-modifying page 0x7000: fetched, patched, fetched again
    record(&mut bytes, TAG_EXEC, 4, 0x7000, 0, 0x7000);
    record(&mut bytes, TAG_WRITE, 8, 0x7010, 0xdead_beef, 0x7000);
    record(&mut bytes, TAG_EXEC, 4, 0x7000, 0, 0x7000);
    // pointer table page 0x9000 read from a third code page
    record(&mut bytes, TAG_EXEC, 4, 0x3000, 0, 0x3000);
    for i in 0..8u64 {
        record(
            &mut bytes,
            TAG_READ,
            8,
            0x9000 + i * 8,
            0x1000 + i * 0x10,
            0x3000,
        );
    }
    let mut cursor = Cursor::new(bytes);
    let report = analyze_reader(&mut cursor).unwrap();
    assert_eq!(report.totals.execs, 7);
    assert_eq!(report.totals.writes, 33);
    assert!(report.regions.iter().any(|r| r.kind == "executable code"));
    assert!(
        report
            .regions
            .iter()
            .any(|r| r.kind == "multi-writer context")
    );
    assert!(
        report
            .regions
            .iter()
            .any(|r| r.kind == "pointer / dispatch table")
    );
    assert!(
        report
            .regions
            .iter()
            .any(|r| r.kind == "self-modifying code")
    );
}

#[test]
fn terminal_and_json_reports_count_data_accesses_once() {
    let mut trace = header();
    record(&mut trace, TAG_READ, 4, 0x1000, 0x1234, 0x3000);
    record(&mut trace, TAG_WRITE, 8, 0x2000, 0x5678, 0x3004);

    let report = analyze_reader(&mut Cursor::new(trace)).unwrap();
    let terminal = report.render(&Options::default());
    let json: serde_json::Value = serde_json::from_str(&report.to_json()).unwrap();

    assert!(terminal.contains("2 accesses, 2 pages"));
    assert_eq!(json["format"], "raxtrace");
    assert_eq!(json["arch"], "x86_64");
    assert_eq!(json["totals"]["accesses"], 2);
    assert_eq!(json["totals"]["pages_touched"], 2);
    assert_eq!(json["totals"]["bytes_read"], 4);
    assert_eq!(json["totals"]["bytes_written"], 8);
}
