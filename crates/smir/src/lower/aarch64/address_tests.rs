use super::*;
use crate::ir::types::DispSize;

#[test]
fn mem_helper_address_width_selects_w32_wrapping_arithmetic() {
    let address = Address::BaseIndexScale {
        base: Some(VReg::Arch(ArchReg::Arm(ArmReg::X(1)))),
        index: VReg::Arch(ArchReg::Arm(ArmReg::X(2))),
        scale: 4,
        disp: 8,
        disp_size: DispSize::Auto,
    };

    let mut w32 = Aarch64Lowerer::new();
    w32.set_mem_helper_addr_width(OpWidth::W32);
    w32.emit_mem_helper_addr(&address).expect("W32 address");
    let w32_words: Vec<u32> = w32
        .code
        .as_slice()
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();

    let mut w64 = Aarch64Lowerer::new();
    w64.emit_mem_helper_addr(&address).expect("W64 address");
    let w64_words: Vec<u32> = w64
        .code
        .as_slice()
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();

    assert_eq!(w32_words.len(), 4);
    assert_eq!(w64_words.len(), 4);
    assert_eq!(w32_words[0], w64_words[0], "base state load is W64");
    assert_eq!(w32_words[1], w64_words[1], "index state load is W64");
    assert_eq!(
        w32_words[2] ^ w64_words[2],
        1 << 31,
        "scaled addition differs only by the sf width bit"
    );
    assert_eq!(
        w32_words[3] ^ w64_words[3],
        1 << 31,
        "displacement addition differs only by the sf width bit"
    );
}

#[test]
fn mem_helper_w32_absolute_address_is_materialized_and_range_checked() {
    let mut lowerer = Aarch64Lowerer::new();
    lowerer.set_mem_helper_addr_width(OpWidth::W32);
    lowerer
        .emit_mem_helper_addr(&Address::Absolute(0xfedc_ba98))
        .expect("bounded W32 absolute address");
    let words: Vec<u32> = lowerer
        .code
        .as_slice()
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    assert_eq!(
        words.len(),
        2,
        "MOVZ+MOVK materialize the complete W32 address"
    );
    assert!(
        words.iter().all(|word| word & 0x1f == 1),
        "address is written to W1"
    );

    let mut out_of_range = Aarch64Lowerer::new();
    out_of_range.set_mem_helper_addr_width(OpWidth::W32);
    assert!(matches!(
        out_of_range.emit_mem_helper_addr(&Address::Absolute(u64::from(u32::MAX) + 1)),
        Err(LowerError::InvalidOperand { .. })
    ));
    assert!(out_of_range.code.is_empty());
}
