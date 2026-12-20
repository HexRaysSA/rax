//! Prefix, ModR/M and snapshot decoding at the lifter boundary.

use super::*;

#[test]
fn test_modrm_decode() {
    // MOD=3 (register)
    let prefix = X86Prefix::default();
    let modrm = decode_modrm(&[0xC0], &prefix, 0).unwrap();
    assert!(!modrm.is_memory);
    assert_eq!(modrm.reg, 0);
    assert_eq!(modrm.rm, 0);

    // MOD=0, RM=5 (RIP-relative)
    let modrm = decode_modrm(&[0x05, 0x10, 0x00, 0x00, 0x00], &prefix, 0).unwrap();
    assert!(modrm.is_memory);
    assert!(modrm.addr.as_ref().unwrap().rip_relative);
    assert_eq!(modrm.bytes_consumed, 5);
}

#[test]
fn modrm_memory_decode_retains_apx_evex_base_and_index_high_bits() {
    let prefix = X86Prefix {
        evex_mem_base_high: true,
        evex_mem_index_high: true,
        ..X86Prefix::default()
    };
    // mod=01, r/m=SIB; scale=4, index=1, base=2, disp8=4.
    let modrm = decode_modrm(&[0x44, 0x8A, 0x04], &prefix, 0).unwrap();
    let addr = modrm.addr.as_ref().unwrap();
    assert_eq!(addr.base, Some(18));
    assert_eq!(addr.index, Some(17));
    assert_eq!(addr.scale, 4);
    assert_eq!(addr.disp, 4);
    assert_eq!(addr.disp_size, DispSize::Disp8);

    // A low SIB index field of 4 is the no-index sentinel only when every
    // extension bit is zero. EVEX.X4 turns it into R20.
    let prefix = X86Prefix {
        evex_mem_index_high: true,
        ..X86Prefix::default()
    };
    let modrm = decode_modrm(&[0x04, 0x65, 0x20, 0, 0, 0], &prefix, 0).unwrap();
    let addr = modrm.addr.as_ref().unwrap();
    assert_eq!(addr.base, None);
    assert_eq!(addr.index, Some(20));
    assert_eq!(addr.scale, 2);
    assert_eq!(addr.disp, 0x20);
    assert_eq!(addr.disp_size, DispSize::Disp32);
}

#[test]
fn modrm_rm5_remains_eip_relative_and_wraps_at_32_bits() {
    let mut prefix = X86Prefix::default();
    prefix.address_size_override = true;
    let decoded = decode_modrm(&[0x05, 0, 0, 0, 0], &prefix, 0).expect("decode addr32 rm5");
    assert!(decoded.addr.as_ref().unwrap().rip_relative);

    let mut lifter = X86_64Lifter::strict();
    let mut ctx = LiftContext::new(SourceArch::X86_64);
    let high_pc = 0x1_0000_1000;
    let high = lifter
        .lift_insn(high_pc, &[0x67, 0x48, 0x8b, 0x05, 0, 0, 0, 0], &mut ctx)
        .expect("addr32 EIP-relative load");
    assert!(matches!(
        high.ops.as_slice(),
        [SmirOp {
            kind: OpKind::Load {
                addr: Address::X86Addr32(inner),
                ..
            },
            ..
        }] if matches!(inner.as_ref(), Address::Absolute(0x1008))
    ));

    let low = lifter
        .lift_insn(
            0,
            &[0x67, 0x48, 0x8b, 0x05, 0xf7, 0xff, 0xff, 0xff],
            &mut ctx,
        )
        .expect("wrapping addr32 EIP-relative load");
    assert!(matches!(
        low.ops.as_slice(),
        [SmirOp {
            kind: OpKind::Load {
                addr: Address::X86Addr32(inner),
                ..
            },
            ..
        }] if matches!(inner.as_ref(), Address::Absolute(0xffff_ffff))
    ));
}

#[test]
fn rex2_modrm_decode_extends_to_apx_gprs() {
    let prefix = decode_prefixes(&[0xD5, 0x5D, 0x89, 0xF8]).unwrap();
    let modrm = decode_modrm(&[0xF8], &prefix, 0).unwrap();
    assert!(!modrm.is_memory);
    assert_eq!(modrm.reg, 31);
    assert_eq!(modrm.rm, 24);
}

#[test]
fn snapshot_lift_retains_frontiers_and_exact_instruction_bytes() {
    let entry = 0x1000;
    for (code, frontier) in [
        (&[0xeb, 0x01, 0x90, 0xb8, 0x7f][..], entry + 3),
        (&[0xeb, 0xfc][..], entry - 2),
    ] {
        let mut lifter = X86_64Lifter::strict();
        lifter.set_interpreter_frontiers(true);
        lifter.set_instruction_retirement(true);
        let mut ctx = LiftContext::new(SourceArch::X86_64);
        let func = lifter
            .lift_function_from_slice(entry, code, &mut ctx)
            .unwrap();
        assert_eq!(func.blocks.len(), 2);
        let branch = func.get_block(func.entry).unwrap();
        let Terminator::Branch { target } = branch.terminator else {
            panic!("expected the lifted short jump");
        };
        let exit = func.get_block(target).unwrap();
        assert_eq!(exit.guest_pc, frontier);
        assert!(exit.ops.is_empty());
        assert!(matches!(exit.terminator, Terminator::Return { .. }));
        assert_eq!(func.x86_instruction_bytes.len(), 1);
        assert_eq!(
            func.x86_instruction_bytes[&(func.entry, entry)].as_slice(),
            &code[..2]
        );
    }
}

#[test]
fn conditional_compare_default_carry_also_supplies_parity() {
    assert_eq!(X86_64Lifter::apx_ccmp_default_rflags(0), 0x02);
    assert_eq!(
        X86_64Lifter::apx_ccmp_default_rflags(1),
        0x07,
        "DFV.CF also supplies PF"
    );
}
