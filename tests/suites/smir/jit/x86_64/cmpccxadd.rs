//! CMPccXADD strict-frontier native-JIT tests.

use super::*;

#[test]
fn jit_original_vex_cmpccxadd_matches_direct_transaction_state() {
    const DATA: u64 = 0x20_0000;
    // CMPNZXADD rcx,rdx,[rbx]; HLT
    let code = [0xC4, 0xE2, 0xE9, 0xE5, 0x0B, 0xF4];
    let setup = |vcpu: &mut X86_64Vcpu, memory: &Arc<GuestMemoryMmap>| {
        memory.write_obj(5_u64, GuestAddress(DATA)).unwrap();
        let mut regs = vcpu.get_regs().unwrap();
        regs.rbx = DATA;
        regs.rcx = 1;
        regs.rdx = 7;
        regs.rflags = 0x2 | 0x8D5;
        vcpu.set_regs(&regs).unwrap();
        vcpu.set_jit_mem(true);
        vcpu.set_jit_call(false);
    };

    let (mut direct, direct_memory) = make_vcpu_mem(&code);
    setup(&mut direct, &direct_memory);
    assert!(direct.step().expect("direct CMPNZXADD").is_none());
    let expected = direct.get_regs().unwrap();

    let (mut jit, jit_memory) = make_vcpu_mem(&code);
    setup(&mut jit, &jit_memory);
    assert!(
        jit.jit_try_block().expect("native CMPNZXADD"),
        "original VEX CMPccXADD must enter the helper-backed native tier"
    );
    let actual = jit.get_regs().unwrap();

    assert_eq!(actual.rbx, expected.rbx);
    assert_eq!(actual.rcx, expected.rcx);
    assert_eq!(actual.rdx, expected.rdx);
    assert_eq!(actual.rsp, expected.rsp);
    assert_eq!(actual.rflags, expected.rflags);
    assert_eq!(actual.rip, expected.rip);
    assert_eq!(
        jit_memory.read_obj::<u64>(GuestAddress(DATA)).unwrap(),
        direct_memory.read_obj::<u64>(GuestAddress(DATA)).unwrap()
    );
    assert_eq!(actual.rcx, 5);
    assert_eq!(jit_memory.read_obj::<u64>(GuestAddress(DATA)).unwrap(), 12);
}

#[test]
fn jit_executes_supported_prefix_before_reserved_cmpccxadd_frontiers() {
    for (name, invalid, apx) in [
        (
            "VEX reserved mandatory prefix",
            &[0xC4, 0xE2, 0x72, 0xE2][..],
            false,
        ),
        (
            "VEX reserved vector length",
            &[0xC4, 0xE2, 0x75, 0xE2][..],
            false,
        ),
        (
            "VEX reserved register ModR/M",
            &[0xC4, 0xE2, 0x71, 0xE2, 0xC0][..],
            false,
        ),
        (
            "APX reserved payload",
            &[0x62, 0xEA, 0x61, 0x04, 0xE2][..],
            true,
        ),
        (
            "APX reserved mandatory prefix",
            &[0x62, 0xEA, 0x62, 0x00, 0xE2][..],
            true,
        ),
        (
            "APX reserved register ModR/M",
            &[0x62, 0xEA, 0x61, 0x00, 0xE2, 0xC0][..],
            true,
        ),
    ] {
        let mut code = vec![0xBE, 0x78, 0x56, 0x34, 0x12]; // mov esi,0x12345678
        code.extend_from_slice(invalid);
        code.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00, 0xF4]);

        let mut vcpu = make_vcpu_code(&code);
        vcpu.set_apx_enabled(apx);
        let mut before = vcpu.get_regs().unwrap();
        before.rdi = 0xDEAD_BEEF_CAFE_BABE;
        before.rflags = 0x2 | 0x8D5;
        vcpu.set_regs(&before).unwrap();

        assert!(
            vcpu.jit_try_block()
                .unwrap_or_else(|error| panic!("{name}: {error}")),
            "{name}: reserved CMPccXADD frontier must retain the native prefix"
        );
        let after = vcpu.get_regs().unwrap();
        assert_eq!(after.rsi, 0x1234_5678, "{name}: native prefix result");
        assert_eq!(after.rdi, before.rdi, "{name}: following instruction");
        assert_eq!(after.rflags, before.rflags, "{name}: flags");
        assert_eq!(after.rip, LOAD_ADDR + 5, "{name}: exact handoff PC");
    }
}

#[test]
fn jit_apx_evex_cmpccxadd_egpr_matches_direct_and_deopts_on_apx_disabled_or_misaligned() {
    const DATA: u64 = 0x20_0000;
    // APX EVEX CMPBXADD r16d, [r17 + r18*4 + 0x20], r19d ; HLT
    let code = [0x62, 0xEA, 0x61, 0x00, 0xE2, 0x44, 0x91, 0x20, 0xF4];
    let setup = |vcpu: &mut X86_64Vcpu, memory: &Arc<GuestMemoryMmap>, addr: u64, apx: bool| {
        memory.write_obj(5_u32, GuestAddress(addr)).unwrap();
        let mut regs = vcpu.get_regs().unwrap();
        regs.r16 = 0xFFFF_FFFF_0000_000A; // cmp = 10 -> 5 < 10 -> CF=1 -> condition B holds
        regs.r17 = addr - 0x20;
        regs.r18 = 0;
        regs.r19 = 7; // add = 7 -> memory becomes 12
        regs.rflags = 0x2 | 0x400; // DF=1 preserved
        vcpu.set_regs(&regs).unwrap();
        vcpu.set_apx_enabled(apx);
        vcpu.set_jit_mem(true);
        vcpu.set_jit_call(false);
    };

    // 1. Enabled & aligned: executes natively and matches direct bit-for-bit.
    let (mut direct, direct_mem) = make_vcpu_mem(&code);
    setup(&mut direct, &direct_mem, DATA, true);
    assert!(direct.step().expect("direct APX CMPBXADD").is_none());
    let expected = direct.get_regs().unwrap();

    let (mut jit, jit_mem) = make_vcpu_mem(&code);
    setup(&mut jit, &jit_mem, DATA, true);
    assert!(
        jit.jit_try_block().expect("native APX CMPBXADD"),
        "APX EVEX CMPccXADD must enter the helper-backed native tier"
    );
    let actual = jit.get_regs().unwrap();
    assert_eq!(actual.r16, expected.r16);
    assert_eq!(actual.r16, 5);
    assert_eq!(actual.r17, expected.r17);
    assert_eq!(actual.r18, expected.r18);
    assert_eq!(actual.r19, expected.r19);
    assert_eq!(actual.rflags, expected.rflags);
    assert_eq!(actual.rip, expected.rip);
    assert_eq!(jit_mem.read_obj::<u32>(GuestAddress(DATA)).unwrap(), 12);

    // 2. APX disabled: native region deopts non-committingly at LOAD_ADDR.
    let (mut disabled, disabled_mem) = make_vcpu_mem(&code);
    setup(&mut disabled, &disabled_mem, DATA, false);
    let before = disabled.get_regs().unwrap();
    assert!(disabled.jit_try_block().expect("apx-disabled deopt"));
    let after = disabled.get_regs().unwrap();
    assert_eq!(after.rip, LOAD_ADDR);
    assert_eq!(after.r16, before.r16);
    assert_eq!(after.rflags, before.rflags);
    assert_eq!(disabled_mem.read_obj::<u32>(GuestAddress(DATA)).unwrap(), 5);

    // 3. Misaligned (DATA + 1): native region deopts non-committingly at LOAD_ADDR.
    let (mut unaligned, unaligned_mem) = make_vcpu_mem(&code);
    setup(&mut unaligned, &unaligned_mem, DATA + 1, true);
    let before = unaligned.get_regs().unwrap();
    assert!(unaligned.jit_try_block().expect("misaligned deopt"));
    let after = unaligned.get_regs().unwrap();
    assert_eq!(after.rip, LOAD_ADDR);
    assert_eq!(after.r16, before.r16);
    assert_eq!(after.rflags, before.rflags);
    assert_eq!(
        unaligned_mem
            .read_obj::<u32>(GuestAddress(DATA + 1))
            .unwrap(),
        5
    );
}
