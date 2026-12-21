use super::*;

#[test]
fn test_is_prefix() {
    // Segment overrides
    assert!(Decoder::is_prefix(0x26));
    assert!(Decoder::is_prefix(0x2E));
    assert!(Decoder::is_prefix(0x36));
    assert!(Decoder::is_prefix(0x3E));
    assert!(Decoder::is_prefix(0x64));
    assert!(Decoder::is_prefix(0x65));

    // Operand/address size
    assert!(Decoder::is_prefix(0x66));
    assert!(Decoder::is_prefix(0x67));

    // LOCK, REP
    assert!(Decoder::is_prefix(0xF0));
    assert!(Decoder::is_prefix(0xF2));
    assert!(Decoder::is_prefix(0xF3));

    // REX
    for i in 0x40..=0x4F {
        assert!(Decoder::is_prefix(i), "REX 0x{:02X} not detected", i);
    }

    // REX2
    assert!(Decoder::is_prefix(0xD5));

    // Non-prefixes
    assert!(!Decoder::is_prefix(0x00));
    assert!(!Decoder::is_prefix(0x90)); // NOP
    assert!(!Decoder::is_prefix(0xB8)); // MOV
    assert!(!Decoder::is_prefix(0xFF));
}

#[test]
fn test_rex2_decode() {
    // REX2 with M=0, W=1, and all extension bits set.
    let mut bytes = [0u8; MAX_INSN_LEN];
    bytes[0] = 0xD5;
    // 0x7F = 0b0111_1111.
    bytes[1] = 0x7F;
    bytes[2] = 0x90; // NOP opcode
    let ctx = Decoder::decode_prefixes(bytes, 3, false, true).unwrap();
    assert!(ctx.rex2.is_some());
    let rex2 = ctx.rex2.unwrap();
    assert!(!rex2.m); // M=0 (legacy map)
    assert!(rex2.w); // W=1 (64-bit)
    assert!(rex2.r3); // High R extension bit (+16)
    assert!(rex2.r4); // Low R extension bit (+8)
    assert_eq!(ctx.cursor, 2); // Cursor should be after REX2

    // REX2 with M=1 (0F map), W=0, all extension bits cleared.
    // 0xD5 0x80 = REX2 with M=1
    bytes[1] = 0x80;
    let ctx = Decoder::decode_prefixes(bytes, 3, false, true).unwrap();
    let rex2 = ctx.rex2.unwrap();
    assert!(rex2.m); // M=1 (0F map)
    assert!(!rex2.w); // W=0
    assert!(!rex2.r3);
    assert!(!rex2.r4);
}

#[test]
fn test_legacy_prefix_after_rex_clears_rex_state() {
    let mut bytes = [0u8; MAX_INSN_LEN];
    bytes[0] = 0x48; // REX.W
    bytes[1] = 0xF3; // REP after REX: hardware ignores the earlier REX.
    bytes[2] = 0xAB; // STOS
    let ctx = Decoder::decode_prefixes(bytes, 3, false, true).unwrap();
    assert_eq!(ctx.rex, None);
    assert_eq!(ctx.rep_prefix, Some(0xF3));
    assert_eq!(ctx.cursor, 2);

    bytes[0] = 0xF3;
    bytes[1] = 0x48;
    bytes[2] = 0xAB;
    let ctx = Decoder::decode_prefixes(bytes, 3, false, true).unwrap();
    assert_eq!(ctx.rex, Some(0x48));
    assert_eq!(ctx.rep_prefix, Some(0xF3));
    assert_eq!(ctx.cursor, 2);
}

#[test]
fn deferred_page_fault_is_reported_only_after_the_last_fetched_byte() {
    let mut bytes = [0; MAX_INSN_LEN];
    bytes[0] = 0x90;
    let fault = DeferredFetchFault::Page {
        address: 0x1000,
        error_code: 0x14,
    };

    let mut ctx = Decoder::decode_prefixes_with_fault(bytes, 1, false, true, Some(fault)).unwrap();
    assert_eq!(ctx.consume_u8().unwrap(), 0x90);
    assert!(matches!(
        ctx.consume_u8(),
        Err(Error::PageFault {
            vaddr: 0x1000,
            error_code: 0x14
        })
    ));
}

#[test]
fn lock_requires_a_writable_memory_destination() {
    let add = metadata::decode(64, 0x1000, &[0xf0, 0x01, 0x08]).unwrap();
    assert_eq!(add.mnemonic, "add");
    assert_eq!(add.size, 3);

    for bytes in [[0xf0, 0x01, 0xc8], [0xf0, 0x03, 0x08]] {
        assert!(matches!(
            metadata::decode(64, 0x1000, &bytes),
            Err(metadata::DecodeFailure::Invalid)
        ));
    }
}
