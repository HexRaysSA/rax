use super::*;

#[test]
fn solana_sbpf_memory_mapping_enforces_regions_and_permissions() {
    let mut mapping = SbpfMemoryMapping::new_solana_default(
        b"\x95\x00\x00\x00\x00\x00\x00\x00",
        b"readonly_rodata!",
        4096,
        4096,
        b"input_payload_00",
    );

    let ro_val = mapping
        .load(MM_RODATA_START, EbpfMemWidth::B8, false, Endian::Little)
        .unwrap();
    assert_eq!(ro_val, u64::from_le_bytes(*b"readonly"));

    // Writing to read-only rodata must fault with write = true
    let err = mapping
        .store(
            MM_RODATA_START,
            0xdead_beef,
            EbpfMemWidth::B4,
            Endian::Little,
        )
        .unwrap_err();
    assert!(err.write);
    assert_eq!(err.addr, MM_RODATA_START);

    // Writing and reading in stack and heap succeeds
    mapping
        .store(
            MM_STACK_START + 16,
            0x1122_3344_5566_7788,
            EbpfMemWidth::B8,
            Endian::Little,
        )
        .unwrap();
    let stack_val = mapping
        .load(MM_STACK_START + 16, EbpfMemWidth::B8, false, Endian::Little)
        .unwrap();
    assert_eq!(stack_val, 0x1122_3344_5566_7788);
}
