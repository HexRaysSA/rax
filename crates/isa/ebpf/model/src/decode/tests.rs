use super::*;

fn encode_basic(opc: u8, dst: u8, src: u8, off: i16, imm: i32, endian: Endian) -> [u8; 8] {
    let regs = match endian {
        Endian::Little => (src << 4) | (dst & 0x0f),
        Endian::Big => (dst << 4) | (src & 0x0f),
    };
    let off_b = match endian {
        Endian::Little => off.to_le_bytes(),
        Endian::Big => off.to_be_bytes(),
    };
    let imm_b = match endian {
        Endian::Little => imm.to_le_bytes(),
        Endian::Big => imm.to_be_bytes(),
    };
    [
        opc, regs, off_b[0], off_b[1], imm_b[0], imm_b[1], imm_b[2], imm_b[3],
    ]
}

#[test]
fn decode_encode_roundtrip_rfc9669_le_and_be() {
    let samples: &[(u8, u8, u8, i16, i32)] = &[
        (0x07, 1, 0, 0, 42),   // add64 r1, 42
        (0x0f, 2, 3, 0, 0),    // add64 r2, r3
        (0x37, 4, 0, 1, -7),   // sdiv64 r4, -7
        (0x97, 5, 0, 1, 3),    // smod64 r5, 3
        (0xbf, 6, 7, 8, 0),    // movsx64 r6, r7, 8
        (0xbf, 6, 7, 16, 0),   // movsx64 r6, r7, 16
        (0xbf, 6, 7, 32, 0),   // movsx64 r6, r7, 32
        (0xbc, 6, 7, 8, 0),    // movsx32 r6, r7, 8
        (0xd7, 8, 0, 0, 16),   // bswap16 r8
        (0xd7, 8, 0, 0, 32),   // bswap32 r8
        (0xd7, 8, 0, 0, 64),   // bswap64 r8
        (0x91, 1, 2, -8, 0),   // ldsxb r1, [r2-8]
        (0x89, 1, 2, 16, 0),   // ldsxh r1, [r2+16]
        (0x81, 1, 2, 32, 0),   // ldsxw r1, [r2+32]
        (0x06, 0, 0, 0, 128),  // ja32 +128
        (0xdb, 1, 2, 8, 0x01), // lock *(u64 *)(r1+8) += r2 (fetch)
        (0xdb, 1, 2, 8, 0xe1), // r2 = xchg_64(r1+8, r2)
        (0xdb, 1, 2, 8, 0xf1), // r0 = cmpxchg_64(r1+8, r0, r2)
        (0x95, 0, 0, 0, 0),    // exit
    ];

    for endian in [Endian::Little, Endian::Big] {
        for &(opc, dst, src, off, imm) in samples {
            let bytes = encode_basic(opc, dst, src, off, imm, endian);
            let decoded = decode_insn(&bytes, EbpfDialect::Rfc9669, endian)
                .unwrap_or_else(|e| panic!("failed to decode 0x{opc:02x} ({endian:?}): {e}"));
            assert_eq!(decoded.encode(endian), bytes);
            assert!(!decoded.mnemonic().is_empty());
            assert!(!decoded.disassemble().is_empty());
        }
    }
}
