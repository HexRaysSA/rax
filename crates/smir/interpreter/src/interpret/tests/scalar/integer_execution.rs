use super::*;

#[test]
fn lifted_x86_xchg_preserves_word_uppers_and_zero_extends_dword_self_exchange() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let r8 = VReg::Arch(ArchReg::X86(X86Reg::R8));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();

    ctx.write_vreg(rax, 0x1122_3344_5566_1234);
    ctx.write_vreg(r8, 0xAABB_CCDD_EEFF_7788);
    execute_lifted_x86(&[0x66, 0x44, 0x87, 0xC0], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_7788);
    assert_eq!(ctx.read_vreg(r8), 0xAABB_CCDD_EEFF_1234);

    ctx.write_vreg(rax, 0xAABB_CCDD_1234_5678);
    execute_lifted_x86(&[0x87, 0xC0], &mut ctx, &mut memory);
    assert_eq!(
        ctx.read_vreg(rax),
        0x1234_5678,
        "XCHG EAX,EAX is a 32-bit write even though 90 is not"
    );
}
#[test]
fn lifted_cbw_cwde_cdqe_execute_with_x86_partial_write_semantics() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));

    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();
    ctx.write_vreg(rax, 0x1122_3344_5566_7780);
    assert!(matches!(
        execute_lifted_x86(&[0x66, 0x98], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_FF80, "CBW");

    ctx.write_vreg(rax, 0x1122_3344_0000_8001);
    execute_lifted_x86(&[0x98], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0x0000_0000_FFFF_8001, "CWDE");

    ctx.write_vreg(rax, 0x0000_0000_8000_0001);
    execute_lifted_x86(&[0x48, 0x98], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0xFFFF_FFFF_8000_0001, "CDQE");
}
#[test]
fn lifted_cwd_cdq_cqo_execute_partial_writes_and_preserve_flags() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rdx = VReg::Arch(ArchReg::X86(X86Reg::Rdx));
    const STATUS: u64 = 0x08D5;

    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();
    ctx.flags.materialized = MaterializedFlags::from_rflags(0x08D7);
    ctx.flags.lazy = None;

    ctx.write_vreg(rax, 0x1122_3344_5566_8001);
    ctx.write_vreg(rdx, 0xAABB_CCDD_EEFF_1234);
    execute_lifted_x86(&[0x66, 0x99], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_8001, "CWD RAX");
    assert_eq!(ctx.read_vreg(rdx), 0xAABB_CCDD_EEFF_FFFF, "CWD RDX");

    ctx.write_vreg(rax, 0x1122_3344_8000_0001);
    ctx.write_vreg(rdx, u64::MAX);
    execute_lifted_x86(&[0x99], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_8000_0001, "CDQ RAX");
    assert_eq!(ctx.read_vreg(rdx), 0x0000_0000_FFFF_FFFF, "CDQ RDX");

    ctx.write_vreg(rax, 0x8000_0000_0000_0001);
    ctx.write_vreg(rdx, 0);
    execute_lifted_x86(&[0x48, 0x99], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0x8000_0000_0000_0001, "CQO RAX");
    assert_eq!(ctx.read_vreg(rdx), u64::MAX, "CQO RDX");

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags() & STATUS, 0x08D5);
}
#[test]
fn lifted_popcnt_tzcnt_lzcnt_execute_results_aliases_and_flags() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();

    ctx.write_vreg(rbx, 0);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;
    execute_lifted_x86(&[0xF3, 0x0F, 0xB8, 0xC3], &mut ctx, &mut memory);
    ctx.flags.materialize_all();
    assert_eq!(ctx.read_vreg(rax), 0, "POPCNT zero result");
    assert_eq!(
        ctx.flags.materialized.to_rflags(),
        0x442,
        "POPCNT must preserve DF, set ZF, and clear CF/PF/AF/SF/OF"
    );

    ctx.write_vreg(rax, 0x0000_0000_0000_0100);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;
    execute_lifted_x86(&[0xF3, 0x0F, 0xBC, 0xC0], &mut ctx, &mut memory);
    ctx.flags.materialize_all();
    assert_eq!(ctx.read_vreg(rax), 8, "TZCNT source/destination alias");
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xC96);

    ctx.write_vreg(rax, 0);
    execute_lifted_x86(&[0xF3, 0x0F, 0xBC, 0xC0], &mut ctx, &mut memory);
    ctx.flags.materialize_all();
    assert_eq!(ctx.read_vreg(rax), 32, "TZCNT zero input");
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xC97, "TZCNT CF");

    ctx.write_vreg(rax, 0x8000_0000);
    execute_lifted_x86(&[0xF3, 0x0F, 0xBD, 0xC0], &mut ctx, &mut memory);
    ctx.flags.materialize_all();
    assert_eq!(ctx.read_vreg(rax), 0, "LZCNT high bit");
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD6, "LZCNT ZF");
}
#[test]
fn x86_count_ir_honors_full_partial_and_suppressed_flag_updates() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));

    let (result, flags) = exec_x86_rax_op(
        OpKind::X86Count {
            dst: rax,
            src: rcx,
            width: OpWidth::W64,
            kind: X86CountKind::Popcnt,
            flags: FlagUpdate::All,
        },
        0,
        0xF0,
        0xCD7,
    );
    assert_eq!(result, 4);
    assert_eq!(flags, 0x402, "POPCNT clears every arithmetic status flag");

    let (result, flags) = exec_x86_rax_op(
        OpKind::X86Count {
            dst: rax,
            src: rcx,
            width: OpWidth::W32,
            kind: X86CountKind::Tzcnt,
            flags: FlagUpdate::Specific(FlagSet::CF.union(FlagSet::ZF)),
        },
        u64::MAX,
        0,
        0xCD7,
    );
    assert_eq!(result, 32);
    assert_eq!(
        flags, 0xC97,
        "TZCNT replaces CF/ZF and retains undefined flags"
    );

    let (result, flags) = exec_x86_rax_op(
        OpKind::X86Count {
            dst: rax,
            src: rcx,
            width: OpWidth::W64,
            kind: X86CountKind::Lzcnt,
            flags: FlagUpdate::Specific(FlagSet::ZF),
        },
        0,
        1 << 63,
        0xC97,
    );
    assert_eq!(result, 0);
    assert_eq!(flags, 0xCD7, "partial update changes ZF only");

    let (result, flags) = exec_x86_rax_op(
        OpKind::X86Count {
            dst: rax,
            src: rcx,
            width: OpWidth::W16,
            kind: X86CountKind::Popcnt,
            flags: FlagUpdate::None,
        },
        0x1122_3344_5566_7788,
        0,
        0xCD7,
    );
    assert_eq!(result, 0x1122_3344_5566_0000);
    assert_eq!(flags, 0xCD7, "APX NF suppresses every flag update");
}
#[test]
fn lifted_bit_test_updates_execute_immediate_lock_and_fault_ordering() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    let mut memory = FlatMemory::new(0x4000);
    let mut ctx = SmirContext::new_x86_64();

    ctx.write_vreg(rax, 0x2200);
    memory.write(0x2200, &0u32.to_le_bytes()).unwrap();
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;
    execute_lifted_x86(&[0x0F, 0xBA, 0x28, 37], &mut ctx, &mut memory); // BTS [RAX],37 => bit5
    let mut dword = [0u8; 4];
    memory.read(0x2200, &mut dword).unwrap();
    assert_eq!(u32::from_le_bytes(dword), 1 << 5);
    ctx.flags.materialize_all();
    assert_eq!(
        ctx.flags.materialized.to_rflags(),
        0xCD6,
        "old bit was zero"
    );

    ctx.write_vreg(rcx, 3);
    memory.write(0x2200, &0u64.to_le_bytes()).unwrap();
    execute_lifted_x86(&[0xF0, 0x48, 0x0F, 0xBB, 0x08], &mut ctx, &mut memory); // LOCK BTC [RAX],RCX
    let mut qword = [0u8; 8];
    memory.read(0x2200, &mut qword).unwrap();
    assert_eq!(u64::from_le_bytes(qword), 1 << 3);

    let mut inner = FlatMemory::new(0x4000);
    inner.write(0x2200, &1u32.to_le_bytes()).unwrap();
    let mut read_only = StoreFaultMemory {
        inner,
        stores_before_fault: 0,
    };
    ctx.write_vreg(rax, 0x2200);
    ctx.write_vreg(rcx, 0);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD6);
    ctx.flags.lazy = None;
    let exit = execute_lifted_x86(&[0x0F, 0xB3, 0x08], &mut ctx, &mut read_only);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: true, .. })
    ));
    ctx.flags.materialize_all();
    assert_eq!(
        ctx.flags.materialized.to_rflags(),
        0xCD6,
        "faulting BTR store must not commit CF"
    );
}
#[test]
fn lifted_lahf_sahf_execute_status_flag_transfers() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();
    ctx.write_vreg(rax, 0x1122_3344_5566_AA88);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0x8D5);
    ctx.flags.lazy = None;
    execute_lifted_x86(&[0x9F], &mut ctx, &mut memory);
    assert_eq!(
        ctx.read_vreg(rax),
        0x1122_3344_5566_D788,
        "LAHF must replace AH only and force bit 1"
    );

    ctx.write_vreg(rax, 0x0000_0000_0000_D500);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xC02); // OF|DF
    ctx.flags.lazy = None;
    execute_lifted_x86(&[0x9E], &mut ctx, &mut memory);
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7, "SAHF");
}
#[test]
fn lifted_group4_legacy_high_bytes_and_rex_low_bytes_are_distinct() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();

    ctx.write_vreg(rax, 0x1122_3344_5566_7FFF);
    ctx.flags.materialized = MaterializedFlags::from_rflags(1); // CF=1 must survive INC.
    ctx.flags.lazy = None;
    execute_lifted_x86(&[0xFE, 0xC4], &mut ctx, &mut memory); // INC AH
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_80FF);
    ctx.flags.materialize_all();
    assert!(ctx.flags.materialized.cf);
    assert!(ctx.flags.materialized.of);
    assert!(ctx.flags.materialized.sf);
    assert!(ctx.flags.materialized.af);
    assert!(!ctx.flags.materialized.zf);
    assert!(!ctx.flags.materialized.pf);

    ctx.write_vreg(rbx, 0xAABB_CCDD_EEFF_0011);
    execute_lifted_x86(&[0xFE, 0xCF], &mut ctx, &mut memory); // DEC BH
    assert_eq!(ctx.read_vreg(rbx), 0xAABB_CCDD_EEFF_FF11);
    ctx.flags.materialize_all();
    assert!(ctx.flags.materialized.cf);
    assert!(!ctx.flags.materialized.of);
    assert!(ctx.flags.materialized.sf);
    assert!(ctx.flags.materialized.af);
    assert!(!ctx.flags.materialized.zf);
    assert!(ctx.flags.materialized.pf);

    ctx.write_vreg(rsp, 0x1234_5678_9ABC_DE7F);
    execute_lifted_x86(&[0x40, 0xFE, 0xC4], &mut ctx, &mut memory); // INC SPL
    assert_eq!(ctx.read_vreg(rsp), 0x1234_5678_9ABC_DE80);
}
#[test]
fn lifted_mov_forms_read_and_write_legacy_high_bytes() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();

    ctx.write_vreg(rax, 0x1122_3344_5566_7788);
    execute_lifted_x86(&[0xB4, 0x5A], &mut ctx, &mut memory); // MOV AH,5Ah
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_5A88);
    execute_lifted_x86(&[0xC6, 0xC4, 0x33], &mut ctx, &mut memory); // MOV AH,33h
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_3388);

    ctx.write_vreg(rax, 0x1122_3344_5566_1234);
    execute_lifted_x86(&[0x88, 0xE0], &mut ctx, &mut memory); // MOV AL,AH
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_1212);
    ctx.write_vreg(rax, 0x1122_3344_5566_1234);
    execute_lifted_x86(&[0x88, 0xC4], &mut ctx, &mut memory); // MOV AH,AL
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_3434);

    ctx.write_vreg(rax, 0x1122_3344_5566_A5CC);
    ctx.write_vreg(rbx, 0x200);
    execute_lifted_x86(&[0x88, 0x23], &mut ctx, &mut memory); // MOV [RBX],AH
    let mut byte = [0u8; 1];
    memory.read(0x200, &mut byte).unwrap();
    assert_eq!(byte[0], 0xA5);
    memory.write(0x200, &[0x6D]).unwrap();
    execute_lifted_x86(&[0x8A, 0x23], &mut ctx, &mut memory); // MOV AH,[RBX]
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_6DCC);

    ctx.write_vreg(rsp, 0x1234_5678_9ABC_DE7F);
    execute_lifted_x86(&[0x40, 0xB4, 0x5A], &mut ctx, &mut memory); // MOV SPL,5Ah
    assert_eq!(ctx.read_vreg(rsp), 0x1234_5678_9ABC_DE5A);
}
#[test]
fn lifted_test_reads_legacy_high_bytes_without_modifying_registers() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();

    ctx.write_vreg(rax, 0x1122_3344_5566_F0AA);
    ctx.write_vreg(rbx, 0xAABB_CCDD_EEFF_0F55);
    execute_lifted_x86(&[0x84, 0xFC], &mut ctx, &mut memory); // TEST AH,BH
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_F0AA);
    assert_eq!(ctx.read_vreg(rbx), 0xAABB_CCDD_EEFF_0F55);
    ctx.flags.materialize_all();
    assert!(ctx.flags.materialized.zf);
    assert!(!ctx.flags.materialized.sf);
    assert!(!ctx.flags.materialized.cf);
    assert!(!ctx.flags.materialized.of);

    memory.write(0x200, &[0x80]).unwrap();
    ctx.write_vreg(rbx, 0x200);
    execute_lifted_x86(&[0x84, 0x23], &mut ctx, &mut memory); // TEST [RBX],AH
    ctx.flags.materialize_all();
    assert!(!ctx.flags.materialized.zf);
    assert!(ctx.flags.materialized.sf);
}
#[test]
fn lifted_binary_alu_reads_and_writes_legacy_high_bytes() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();

    ctx.write_vreg(rax, 0x1122_3344_5566_01AA);
    ctx.write_vreg(rbx, 0xAABB_CCDD_EEFF_0255);
    execute_lifted_x86(&[0x00, 0xFC], &mut ctx, &mut memory); // ADD AH,BH
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_03AA);
    assert_eq!(ctx.read_vreg(rbx), 0xAABB_CCDD_EEFF_0255);

    ctx.write_vreg(rax, 0x1122_3344_5566_02AA);
    ctx.write_vreg(rbx, 0xAABB_CCDD_EEFF_0555);
    execute_lifted_x86(&[0x28, 0xE7], &mut ctx, &mut memory); // SUB BH,AH
    assert_eq!(ctx.read_vreg(rbx), 0xAABB_CCDD_EEFF_0355);

    ctx.write_vreg(rax, 0x1122_3344_5566_F0AA);
    ctx.write_vreg(rbx, 0xAABB_CCDD_EEFF_0F55);
    execute_lifted_x86(&[0x30, 0xFC], &mut ctx, &mut memory); // XOR AH,BH
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_FFAA);

    ctx.write_vreg(rax, 0x1122_3344_5566_80AA);
    ctx.write_vreg(rbx, 0xAABB_CCDD_EEFF_8055);
    execute_lifted_x86(&[0x38, 0xFC], &mut ctx, &mut memory); // CMP AH,BH
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_80AA);
    assert_eq!(ctx.read_vreg(rbx), 0xAABB_CCDD_EEFF_8055);
    ctx.flags.materialize_all();
    assert!(ctx.flags.materialized.zf);

    memory.write(0x200, &[2]).unwrap();
    ctx.write_vreg(rax, 0x1122_3344_5566_01AA);
    ctx.write_vreg(rbx, 0x200);
    execute_lifted_x86(&[0x02, 0x23], &mut ctx, &mut memory); // ADD AH,[RBX]
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_03AA);
    execute_lifted_x86(&[0x00, 0x23], &mut ctx, &mut memory); // ADD [RBX],AH
    let mut byte = [0u8; 1];
    memory.read(0x200, &mut byte).unwrap();
    assert_eq!(byte[0], 5);

    ctx.write_vreg(rax, 1);
    ctx.write_vreg(rsp, 0x1234_5678_9ABC_DE7F);
    execute_lifted_x86(&[0x40, 0x00, 0xC4], &mut ctx, &mut memory); // ADD SPL,AL
    assert_eq!(ctx.read_vreg(rsp), 0x1234_5678_9ABC_DE80);

    ctx.write_vreg(rax, 0xFFFF_FFFF_1234_56AA);
    execute_lifted_x86(&[0x34, 0xFF], &mut ctx, &mut memory); // XOR AL,FFh
    assert_eq!(ctx.read_vreg(rax), 0xFFFF_FFFF_1234_5655);
    execute_lifted_x86(&[0x35, 0x55, 0x56, 0x34, 0x12], &mut ctx, &mut memory); // XOR EAX,12345655h
    assert_eq!(ctx.read_vreg(rax), 0);
}
#[test]
fn lifted_immediate_shift_and_group3_forms_handle_legacy_high_bytes() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();

    ctx.write_vreg(rax, 0x1122_3344_5566_01AA);
    execute_lifted_x86(&[0x80, 0xC4, 1], &mut ctx, &mut memory); // ADD AH,1
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_02AA);
    execute_lifted_x86(&[0x80, 0xFC, 2], &mut ctx, &mut memory); // CMP AH,2
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_02AA);
    ctx.flags.materialize_all();
    assert!(ctx.flags.materialized.zf);

    execute_lifted_x86(&[0xD0, 0xE4], &mut ctx, &mut memory); // SHL AH,1
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_04AA);
    ctx.write_vreg(rbx, 0xAABB_CCDD_EEFF_1055);
    execute_lifted_x86(&[0xC0, 0xCF, 4], &mut ctx, &mut memory); // ROR BH,4
    assert_eq!(ctx.read_vreg(rbx), 0xAABB_CCDD_EEFF_0155);

    ctx.write_vreg(rcx, 0x1122_3344_5566_0101);
    execute_lifted_x86(&[0xD2, 0xE5], &mut ctx, &mut memory); // SHL CH,CL
    assert_eq!(ctx.read_vreg(rcx), 0x1122_3344_5566_0201);

    ctx.write_vreg(rax, 0x1122_3344_5566_0FAA);
    execute_lifted_x86(&[0xF6, 0xD4], &mut ctx, &mut memory); // NOT AH
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_F0AA);
    ctx.write_vreg(rbx, 0xAABB_CCDD_EEFF_0155);
    execute_lifted_x86(&[0xF6, 0xDF], &mut ctx, &mut memory); // NEG BH
    assert_eq!(ctx.read_vreg(rbx), 0xAABB_CCDD_EEFF_FF55);

    execute_lifted_x86(&[0xF6, 0xC4, 0xF0], &mut ctx, &mut memory); // TEST AH,F0h
    ctx.flags.materialize_all();
    assert!(!ctx.flags.materialized.zf);
    ctx.write_vreg(rax, 0x1122_3344_5566_0304);
    execute_lifted_x86(&[0xF6, 0xE4], &mut ctx, &mut memory); // MUL AH
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_000C);

    let rdx = VReg::Arch(ArchReg::X86(X86Reg::Rdx));
    ctx.write_vreg(rax, 0x1122_3344_5566_0120);
    ctx.write_vreg(rbx, 0xAABB_CCDD_EEFF_0010);
    ctx.write_vreg(rdx, 0x8877_6655_4433_2211);
    execute_lifted_x86(&[0xF6, 0xF3], &mut ctx, &mut memory); // DIV BL
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_0012);
    assert_eq!(ctx.read_vreg(rdx), 0x8877_6655_4433_2211);

    ctx.write_vreg(rax, 0x1122_3344_5566_FFEB);
    ctx.write_vreg(rbx, 0xAABB_CCDD_EEFF_00FD);
    execute_lifted_x86(&[0xF6, 0xFB], &mut ctx, &mut memory); // IDIV BL
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_0007);
    assert_eq!(ctx.read_vreg(rdx), 0x8877_6655_4433_2211);
}
#[test]
fn lifted_setcc_writes_legacy_high_bytes_and_rex_low_bytes() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();

    ctx.flags.materialized = MaterializedFlags::from_rflags(1 << 6); // ZF=1
    ctx.flags.lazy = None;
    ctx.write_vreg(rax, 0x1122_3344_5566_AA55);
    execute_lifted_x86(&[0x0F, 0x94, 0xC4], &mut ctx, &mut memory); // SETE AH
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_0155);

    ctx.write_vreg(rbx, 0xAABB_CCDD_EEFF_AA55);
    execute_lifted_x86(&[0x0F, 0x95, 0xC7], &mut ctx, &mut memory); // SETNE BH
    assert_eq!(ctx.read_vreg(rbx), 0xAABB_CCDD_EEFF_0055);

    ctx.write_vreg(rsp, 0x1234_5678_9ABC_DE7F);
    execute_lifted_x86(&[0x40, 0x0F, 0x94, 0xC4], &mut ctx, &mut memory); // SETE SPL
    assert_eq!(ctx.read_vreg(rsp), 0x1234_5678_9ABC_DE01);
}
#[test]
fn lifted_cmpxchg_xadd_handle_legacy_high_bytes_and_aliases() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    let rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    let rdx = VReg::Arch(ArchReg::X86(X86Reg::Rdx));
    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let rbp = VReg::Arch(ArchReg::X86(X86Reg::Rbp));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();

    ctx.write_vreg(rax, 0x1122_3344_5566_0505);
    ctx.write_vreg(rbx, 0xAABB_CCDD_EEFF_0955);
    execute_lifted_x86(&[0x0F, 0xB0, 0xFC], &mut ctx, &mut memory); // CMPXCHG AH,BH
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_0905);
    assert_eq!(ctx.read_vreg(rbx), 0xAABB_CCDD_EEFF_0955);
    ctx.flags.materialize_all();
    assert!(ctx.flags.materialized.zf);

    ctx.write_vreg(rax, 0x1122_3344_5566_0503);
    ctx.write_vreg(rbx, 0xAABB_CCDD_EEFF_0955);
    execute_lifted_x86(&[0x0F, 0xB0, 0xFC], &mut ctx, &mut memory); // mismatch
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_0505);
    assert_eq!(ctx.read_vreg(rbx), 0xAABB_CCDD_EEFF_0955);
    ctx.flags.materialize_all();
    assert!(!ctx.flags.materialized.zf);

    ctx.write_vreg(rax, 0x1122_3344_5566_0201);
    execute_lifted_x86(&[0x0F, 0xB0, 0xE0], &mut ctx, &mut memory); // CMPXCHG AL,AH
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_0202);

    ctx.write_vreg(rax, 0xFFFF_AAAA_1234_5678);
    ctx.write_vreg(rcx, 0xBBBB_CCCC_89AB_CDEF);
    ctx.write_vreg(rdx, 0xDDDD_EEEE_1234_5678);
    execute_lifted_x86(&[0x0F, 0xB1, 0xCA], &mut ctx, &mut memory); // CMPXCHG EDX,ECX
    assert_eq!(
        ctx.read_vreg(rax),
        0xFFFF_AAAA_1234_5678,
        "matching EAX must leave full RAX unchanged"
    );
    assert_eq!(ctx.read_vreg(rdx), 0x89AB_CDEF, "matching EDX zero-extends");

    ctx.write_vreg(rax, 0xFFFF_AAAA_1111_2222);
    ctx.write_vreg(rdx, 0xDDDD_EEEE_3333_4444);
    execute_lifted_x86(&[0x0F, 0xB1, 0xCA], &mut ctx, &mut memory); // mismatch
    assert_eq!(ctx.read_vreg(rax), 0x3333_4444, "mismatch zero-extends EAX");
    assert_eq!(
        ctx.read_vreg(rdx),
        0xDDDD_EEEE_3333_4444,
        "mismatch leaves the destination entirely unchanged"
    );

    ctx.write_vreg(rax, 0x7F);
    ctx.write_vreg(rsp, 0x1234_5678_9ABC_DE7F);
    ctx.write_vreg(rbp, 0xAABB_CCDD_EEFF_0055);
    execute_lifted_x86(&[0x40, 0x0F, 0xB0, 0xEC], &mut ctx, &mut memory); // CMPXCHG SPL,BPL
    assert_eq!(ctx.read_vreg(rsp), 0x1234_5678_9ABC_DE55);
    assert_eq!(ctx.read_vreg(rbp), 0xAABB_CCDD_EEFF_0055);

    ctx.write_vreg(rax, 0x1122_3344_5566_0201);
    ctx.write_vreg(rbx, 0xAABB_CCDD_EEFF_0355);
    execute_lifted_x86(&[0x0F, 0xC0, 0xFC], &mut ctx, &mut memory); // XADD AH,BH
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_0501);
    assert_eq!(ctx.read_vreg(rbx), 0xAABB_CCDD_EEFF_0255);

    ctx.write_vreg(rax, 0x1122_3344_5566_0201);
    execute_lifted_x86(&[0x0F, 0xC0, 0xE0], &mut ctx, &mut memory); // XADD AL,AH
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_0103);

    ctx.write_vreg(rax, 0x1122_3344_5566_0080);
    execute_lifted_x86(&[0x0F, 0xC0, 0xC0], &mut ctx, &mut memory); // XADD AL,AL
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_0000);
    ctx.flags.materialize_all();
    assert!(ctx.flags.materialized.cf);
    assert!(ctx.flags.materialized.of);
    assert!(ctx.flags.materialized.zf);

    ctx.write_vreg(rax, 0x1122_3344_5566_03AA);
    ctx.write_vreg(rbx, 0x200);
    memory.write(0x200, &[4]).unwrap();
    execute_lifted_x86(&[0x0F, 0xC0, 0x23], &mut ctx, &mut memory); // XADD [RBX],AH
    let mut byte = [0u8; 1];
    memory.read(0x200, &mut byte).unwrap();
    assert_eq!(byte[0], 7);
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_04AA);

    ctx.write_vreg(rax, 1);
    ctx.write_vreg(rsp, 0x1234_5678_9ABC_DE02);
    execute_lifted_x86(&[0x40, 0x0F, 0xC0, 0xC4], &mut ctx, &mut memory); // XADD SPL,AL
    assert_eq!(ctx.read_vreg(rsp), 0x1234_5678_9ABC_DE03);
    assert_eq!(ctx.read_vreg(rax), 2);
}
#[test]
fn lifted_xlat_executes_address_size_segment_and_fault_semantics() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    let fs = VReg::Arch(ArchReg::X86(X86Reg::FsBase));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();

    memory.write(0x103, &[0xA5]).unwrap();
    ctx.write_vreg(rax, 0x1122_3344_5566_7703);
    ctx.write_vreg(rbx, 0x100);
    execute_lifted_x86(&[0xD7], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0x1122_3344_5566_77A5);

    memory.write(0x104, &[0x6D]).unwrap();
    ctx.write_vreg(rax, 0xAABB_CCDD_EEFF_0004);
    ctx.write_vreg(rbx, 0xFFFF_FFFF_0000_0100);
    execute_lifted_x86(&[0x67, 0xD7], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0xAABB_CCDD_EEFF_006D);

    memory.write(0x322, &[0x3C]).unwrap();
    ctx.write_vreg(rax, 0x0123_4567_89AB_CD02);
    ctx.write_vreg(rbx, 0x20);
    ctx.write_vreg(fs, 0x300);
    execute_lifted_x86(&[0x64, 0xD7], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0x0123_4567_89AB_CD3C);

    ctx.write_vreg(rax, 0xDEAD_BEEF_CAFE_BA10);
    ctx.write_vreg(rbx, 0x2000);
    let exit = execute_lifted_x86(&[0xD7], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    assert_eq!(ctx.read_vreg(rax), 0xDEAD_BEEF_CAFE_BA10);
}
#[test]
fn lifted_enter_executes_all_frame_phases_and_fault_ordering() {
    let rbp = VReg::Arch(ArchReg::X86(X86Reg::Rbp));
    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();
    let ArchRegState::X86_64(x86) = &mut ctx.arch_regs else {
        unreachable!()
    };
    x86.efer = 1 << 10;
    x86.cs_l = true;

    ctx.write_vreg(rbp, 0x600);
    ctx.write_vreg(rsp, 0x800);
    execute_lifted_x86(&[0xC8, 0x20, 0x00, 0], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rbp), 0x7F8);
    assert_eq!(ctx.read_vreg(rsp), 0x7D8);
    let mut qword = [0u8; 8];
    memory.read(0x7F8, &mut qword).unwrap();
    assert_eq!(u64::from_le_bytes(qword), 0x600);

    memory.write(0x6FE, &0xBEEFu16.to_le_bytes()).unwrap();
    ctx.write_vreg(rbp, 0x700);
    ctx.write_vreg(rsp, 0x900);
    execute_lifted_x86(&[0x66, 0xC8, 0x10, 0x00, 2], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rbp), 0x8FE);
    assert_eq!(ctx.read_vreg(rsp), 0x8EA);
    let mut word = [0u8; 2];
    memory.read(0x8FE, &mut word).unwrap();
    assert_eq!(u16::from_le_bytes(word), 0x700);
    memory.read(0x8FC, &mut word).unwrap();
    assert_eq!(u16::from_le_bytes(word), 0xBEEF);
    memory.read(0x8FA, &mut word).unwrap();
    assert_eq!(u16::from_le_bytes(word), 0x8FE);

    let mut fault_memory = FlatMemory::with_base(0x700, 0x100);
    ctx.write_vreg(rbp, 0x600);
    ctx.write_vreg(rsp, 0x800);
    let exit = execute_lifted_x86(&[0xC8, 0, 1, 0], &mut ctx, &mut fault_memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    assert_eq!(ctx.read_vreg(rsp), 0x800);
    assert_eq!(ctx.read_vreg(rbp), 0x600);
    fault_memory.read(0x7F8, &mut qword).unwrap();
    assert_eq!(u64::from_le_bytes(qword), 0x600);

    let mut late_read_fault = FlatMemory::with_base(0x700, 0x100);
    ctx.write_vreg(rbp, 0x600);
    ctx.write_vreg(rsp, 0x800);
    let exit = execute_lifted_x86(&[0xC8, 0, 0, 2], &mut ctx, &mut late_read_fault);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    assert_eq!(ctx.read_vreg(rsp), 0x800);
    assert_eq!(ctx.read_vreg(rbp), 0x600);
    late_read_fault.read(0x7F8, &mut qword).unwrap();
    assert_eq!(
        u64::from_le_bytes(qword),
        0x600,
        "the earlier display store precedes a later parent-read fault"
    );

    let mut canonicality_memory = FlatMemory::new(0x1000);
    let noncanonical_rsp = 0x0000_8000_0000_0008;
    ctx.write_vreg(rbp, 0x600);
    ctx.write_vreg(rsp, noncanonical_rsp);
    let exit = execute_lifted_x86(&[0xC8, 0, 0, 0], &mut ctx, &mut canonicality_memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::StackSegment {
            addr: 0x1000,
            error_code: 0
        })
    ));
    assert_eq!(ctx.read_vreg(rsp), noncanonical_rsp);
    assert_eq!(ctx.read_vreg(rbp), 0x600);

    ctx.write_vreg(rsp, 0x800);
    let ArchRegState::X86_64(x86) = &mut ctx.arch_regs else {
        unreachable!()
    };
    x86.apx_enabled = false;
    let exit = execute_lifted_x86(
        &[0xD5, 0x00, 0xC8, 0, 0, 0],
        &mut ctx,
        &mut canonicality_memory,
    );
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::Undefined { addr: 0x1000, .. })
    ));
    assert_eq!(ctx.read_vreg(rsp), 0x800);
    assert_eq!(ctx.read_vreg(rbp), 0x600);
}
#[test]
fn lifted_rdtsc_reads_cycle_counter_and_zero_extends_edx_eax() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rdx = VReg::Arch(ArchReg::X86(X86Reg::Rdx));
    let mut memory = FlatMemory::new(0x1000);
    let mut ctx = SmirContext::new_x86_64();
    ctx.cycle_count = 0x1234_5678_9ABC_DEF0;
    ctx.write_vreg(rax, u64::MAX);
    ctx.write_vreg(rdx, u64::MAX);

    execute_lifted_x86(&[0x0F, 0x31], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0x9ABC_DEF0);
    assert_eq!(ctx.read_vreg(rdx), 0x1234_5678);
    assert_eq!(ctx.cycle_count, 0x1234_5678_9ABC_DEF0);
}
#[test]
fn x87_legacy_environment_images_match_16_and_32_bit_protected_layouts() {
    fn raw(id: u8) -> [u8; 10] {
        [id, id, id, id, id, id, id, id, id, id]
    }

    let mut state = crate::context::X86X87State::default();
    state.control_word = 0x1240;
    // An unmasked invalid operation with ES and B.
    state.status_word = 0xDA81;
    state.tag_word = 0x39E4;
    state.instr_ptr = 0x1122_3344_5566_7788;
    state.data_ptr = 0x99AA_BBCC_DDEE_FF00;
    state.last_opcode = 0x0765;
    for physical in 0..8 {
        state.regs[physical] = raw(physical as u8);
    }

    let (env32, len32) = SmirInterpreter::x86_x87_environment_image(&state, X86X87EnvWidth::W32);
    assert_eq!(len32, 28);
    let mut expected32 = [0u8; 28];
    expected32[0..2].copy_from_slice(&0x1240u16.to_le_bytes());
    expected32[4..6].copy_from_slice(&0xDA81u16.to_le_bytes());
    expected32[8..10].copy_from_slice(&0x39E4u16.to_le_bytes());
    expected32[12..16].copy_from_slice(&0x5566_7788u32.to_le_bytes());
    expected32[18..20].copy_from_slice(&0x0765u16.to_le_bytes());
    expected32[20..24].copy_from_slice(&0xDDEE_FF00u32.to_le_bytes());
    assert_eq!(env32, expected32);

    let (env16, len16) = SmirInterpreter::x86_x87_environment_image(&state, X86X87EnvWidth::W16);
    assert_eq!(len16, 14);
    let mut expected16 = [0u8; 14];
    expected16[0..2].copy_from_slice(&0x1240u16.to_le_bytes());
    expected16[2..4].copy_from_slice(&0xDA81u16.to_le_bytes());
    expected16[4..6].copy_from_slice(&0x39E4u16.to_le_bytes());
    expected16[6..8].copy_from_slice(&0x7788u16.to_le_bytes());
    expected16[10..12].copy_from_slice(&0xFF00u16.to_le_bytes());
    assert_eq!(&env16[..14], &expected16);
    assert_eq!(&env16[14..], &[0; 14]);

    let (save32, save32_len) = SmirInterpreter::x86_x87_state_image(&state, X86X87EnvWidth::W32);
    assert_eq!(save32_len, 108);
    assert_eq!(&save32[..28], &expected32);
    for logical in 0..8u8 {
        let expected_physical = state.physical_index(logical) as u8;
        let offset = 28 + logical as usize * 10;
        assert_eq!(&save32[offset..offset + 10], &raw(expected_physical));
    }

    let (save16, save16_len) = SmirInterpreter::x86_x87_state_image(&state, X86X87EnvWidth::W16);
    assert_eq!(save16_len, 94);
    assert_eq!(&save16[..14], &expected16);
    for logical in 0..8u8 {
        let expected_physical = state.physical_index(logical) as u8;
        let offset = 14 + logical as usize * 10;
        assert_eq!(&save16[offset..offset + 10], &raw(expected_physical));
    }

    let mut restored = crate::context::X86X87State::default();
    SmirInterpreter::restore_x86_x87_state(&mut restored, &save32, X86X87EnvWidth::W32);
    assert_eq!(restored.control_word, state.control_word);
    assert_eq!(restored.status_word, state.status_word);
    assert_eq!(restored.tag_word, state.tag_word);
    assert_eq!(restored.instr_ptr, 0x5566_7788);
    assert_eq!(restored.data_ptr, 0xDDEE_FF00);
    assert_eq!(restored.last_opcode, state.last_opcode);
    assert_eq!(restored.regs, state.regs);

    let mut restored16 = crate::context::X86X87State::default();
    restored16.last_opcode = 0x0321;
    SmirInterpreter::restore_x86_x87_state(&mut restored16, &save16, X86X87EnvWidth::W16);
    assert_eq!(restored16.control_word, state.control_word);
    assert_eq!(restored16.status_word, state.status_word);
    assert_eq!(restored16.tag_word, state.tag_word);
    assert_eq!(restored16.instr_ptr, 0x7788);
    assert_eq!(restored16.data_ptr, 0xFF00);
    assert_eq!(restored16.last_opcode, 0x0321, "m14byte has no FOP field");
    assert_eq!(restored16.regs, state.regs);
}
#[test]
fn lifted_group9_cmpxchg_random_seed_and_rdpid_semantics() {
    fn read_u64(memory: &mut FlatMemory, addr: u64) -> u64 {
        let mut bytes = [0u8; 8];
        memory.read(addr, &mut bytes).unwrap();
        u64::from_le_bytes(bytes)
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    let rdx = VReg::Arch(ArchReg::X86(X86Reg::Rdx));
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    let rsi = VReg::Arch(ArchReg::X86(X86Reg::Rsi));
    let r8 = VReg::Arch(ArchReg::X86(X86Reg::R8));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.write_vreg(rsi, 0x100);

    // CMPXCHG8B success writes ECX:EBX, sets only ZF, and leaves the
    // implicit comparison registers unchanged.
    let expected8 = 0x1122_3344_5566_7788u64;
    memory.write(0x100, &expected8.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0xAAAA_AAAA_5566_7788);
    ctx.write_vreg(rdx, 0xBBBB_BBBB_1122_3344);
    ctx.write_vreg(rbx, 0xDEAD_BEEF_CAFE_BABE);
    ctx.write_vreg(rcx, 0x0123_4567_89AB_CDEF);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0x895);
    ctx.flags.lazy = None;
    execute_lifted_x86(&[0x0F, 0xC7, 0x0E], &mut ctx, &mut memory);
    assert_eq!(read_u64(&mut memory, 0x100), 0x89AB_CDEF_CAFE_BABE);
    assert_eq!(ctx.read_vreg(rax), 0xAAAA_AAAA_5566_7788);
    assert_eq!(ctx.read_vreg(rdx), 0xBBBB_BBBB_1122_3344);
    ctx.flags.materialize_all();
    assert!(ctx.flags.materialized.zf);
    assert_eq!(
        ctx.flags.materialized.to_rflags() & !0x40,
        MaterializedFlags::from_rflags(0x895).to_rflags() & !0x40
    );

    // Failure writes no source value and zero-extends the memory halves
    // into EDX:EAX while preserving every non-ZF arithmetic flag.
    let observed8 = 0xA1A2_A3A4_B1B2_B3B4u64;
    memory.write(0x100, &observed8.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, u64::MAX);
    ctx.write_vreg(rdx, u64::MAX);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0x8D5);
    ctx.flags.lazy = None;
    execute_lifted_x86(&[0xF0, 0x0F, 0xC7, 0x0E], &mut ctx, &mut memory);
    assert_eq!(read_u64(&mut memory, 0x100), observed8);
    assert_eq!(ctx.read_vreg(rax), 0xB1B2_B3B4);
    assert_eq!(ctx.read_vreg(rdx), 0xA1A2_A3A4);
    ctx.flags.materialize_all();
    assert!(!ctx.flags.materialized.zf);
    assert_eq!(
        ctx.flags.materialized.to_rflags() & !0x40,
        MaterializedFlags::from_rflags(0x8D5).to_rflags() & !0x40
    );

    let mut read_only = StoreFaultMemory {
        inner: FlatMemory::new(0x200),
        stores_before_fault: 0,
    };
    read_only
        .inner
        .write(0x100, &observed8.to_le_bytes())
        .unwrap();
    ctx.write_vreg(rax, 0x1111_1111);
    ctx.write_vreg(rdx, 0x2222_2222);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;
    let exit = execute_lifted_x86(&[0xF0, 0x0F, 0xC7, 0x0E], &mut ctx, &mut read_only);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault {
            addr: 0x100,
            write: true
        })
    ));
    assert_eq!(ctx.read_vreg(rax), 0x1111_1111);
    assert_eq!(ctx.read_vreg(rdx), 0x2222_2222);
    ctx.flags.materialize_all();
    assert_eq!(
        ctx.flags.materialized.to_rflags(),
        MaterializedFlags::from_rflags(0xCD7).to_rflags()
    );

    // CMPXCHG16B transfers full 128-bit pairs and requires 16-byte
    // alignment before any memory or register side effect.
    memory
        .write(0x100, &0x0102_0304_0506_0708u64.to_le_bytes())
        .unwrap();
    memory
        .write(0x108, &0x1112_1314_1516_1718u64.to_le_bytes())
        .unwrap();
    ctx.write_vreg(rax, 0x0102_0304_0506_0708);
    ctx.write_vreg(rdx, 0x1112_1314_1516_1718);
    ctx.write_vreg(rbx, 0x2122_2324_2526_2728);
    ctx.write_vreg(rcx, 0x3132_3334_3536_3738);
    execute_lifted_x86(&[0x48, 0x0F, 0xC7, 0x0E], &mut ctx, &mut memory);
    assert_eq!(read_u64(&mut memory, 0x100), 0x2122_2324_2526_2728);
    assert_eq!(read_u64(&mut memory, 0x108), 0x3132_3334_3536_3738);
    ctx.write_vreg(rax, 0);
    ctx.write_vreg(rdx, 0);
    execute_lifted_x86(&[0x48, 0x0F, 0xC7, 0x0E], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0x2122_2324_2526_2728);
    assert_eq!(ctx.read_vreg(rdx), 0x3132_3334_3536_3738);

    ctx.write_vreg(rsi, 0x108);
    ctx.write_vreg(rax, 0x55);
    ctx.write_vreg(rdx, 0x66);
    let before = read_u64(&mut memory, 0x108);
    let exit = execute_lifted_x86(&[0x48, 0x0F, 0xC7, 0x0E], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::GeneralProtection {
            addr: 0x1000,
            error_code: 0
        })
    ));
    assert_eq!(ctx.read_vreg(rax), 0x55);
    assert_eq!(ctx.read_vreg(rdx), 0x66);
    assert_eq!(read_u64(&mut memory, 0x108), before);

    // RDRAND/RDSEED use the host entropy source when available. Both
    // success and architecturally permitted source-not-ready outcomes are
    // accepted; width and flag behavior are invariant.
    ctx.write_vreg(rax, 0xCAFE_BABE_DEAD_BEEF);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0x8D5);
    ctx.flags.lazy = None;
    execute_lifted_x86(&[0x66, 0x0F, 0xC7, 0xF0], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax) >> 16, 0xCAFE_BABE_DEAD);
    ctx.flags.materialize_all();
    assert!(!ctx.flags.materialized.of);
    assert!(!ctx.flags.materialized.sf);
    assert!(!ctx.flags.materialized.zf);
    assert!(!ctx.flags.materialized.af);
    assert!(!ctx.flags.materialized.pf);
    if !ctx.flags.materialized.cf {
        assert_eq!(ctx.read_vreg(rax) as u16, 0);
    }

    ctx.write_vreg(r8, u64::MAX);
    execute_lifted_x86(&[0x41, 0x0F, 0xC7, 0xF8], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(r8) >> 32, 0);
    if !ctx.flags.materialized.cf {
        assert_eq!(ctx.read_vreg(r8), 0);
    }

    // RDPID reads the common IA32_TSC_AUX state, ignores 66/REX.W, and
    // leaves all flags unchanged.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.tsc_aux = 0xA1B2_C3D4;
    }
    ctx.write_vreg(rax, u64::MAX);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;
    execute_lifted_x86(&[0x66, 0xF3, 0x0F, 0xC7, 0xF8], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0xA1B2_C3D4);
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);
    ctx.write_vreg(rax, u64::MAX);
    execute_lifted_x86(&[0xF3, 0x48, 0x0F, 0xC7, 0xF8], &mut ctx, &mut memory);
    assert_eq!(ctx.read_vreg(rax), 0xA1B2_C3D4);
}
#[test]
fn lifted_x86_cache_control_preserves_state_and_faults_on_invalid_address() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x220);
    ctx.write_vreg(rax, 0x200);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;
    let original = [0xA5u8; 16];
    memory.write(0x200, &original).unwrap();
    for bytes in [
        &[0x0F, 0xAE, 0x38][..],
        &[0x66, 0x0F, 0xAE, 0x38][..],
        &[0x66, 0x0F, 0xAE, 0x30][..],
    ] {
        assert!(matches!(
            execute_lifted_x86(bytes, &mut ctx, &mut memory),
            BlockResult::Exit(ExitReason::Halt)
        ));
    }
    let mut actual = [0u8; 16];
    memory.read(0x200, &mut actual).unwrap();
    assert_eq!(actual, original);
    ctx.write_vreg(rax, 0x400);
    assert!(matches!(
        execute_lifted_x86(&[0x0F, 0x1C, 0x00], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    assert!(matches!(
        execute_lifted_x86(&[0x0F, 0xAE, 0x38], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);
}

#[test]
fn bit_tests_preserve_the_zero_flag_of_a_pending_compare() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x1000);
    ctx.write_vreg(rax, 4);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0x2);
    ctx.flags.lazy = None;

    // cmp rax, 4; bt rax, 2
    for bytes in [
        &[0x48, 0x83, 0xF8, 0x04][..],
        &[0x48, 0x0F, 0xBA, 0xE0, 0x02],
    ] {
        let exit = execute_lifted_x86(bytes, &mut ctx, &mut memory);
        assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    }
    ctx.flags.materialize_all();
    assert!(ctx.flags.materialized.zf);
    assert!(ctx.flags.materialized.cf);
}

/// Arm ARM DDI 0487, C6.2, "SDIV" and "UDIV": a division by zero has the
/// quotient zero and does not trap.
#[test]
fn arm_divisions_by_zero_complete_with_the_quotient_zero() {
    let x = |index| VReg::Arch(ArchReg::Arm(ArmReg::X(index)));
    for width in [OpWidth::W32, OpWidth::W64] {
        for signed in [false, true] {
            let (quot, src1, flags) = (x(2), x(0), FlagUpdate::None);
            let src2 = SrcOperand::Reg(x(1));
            let kind = if signed {
                OpKind::DivS {
                    quot,
                    rem: None,
                    src1,
                    src2,
                    width,
                    flags,
                }
            } else {
                OpKind::DivU {
                    quot,
                    rem: None,
                    src1,
                    src2,
                    width,
                    flags,
                }
            };
            let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
            builder.push_op(0x1000, kind);
            builder.set_terminator(Terminator::Trap {
                kind: TrapKind::Halt,
            });
            let function = builder.finish();
            for dividend in [0, 1, u64::MAX, 1 << 31, 1 << 63] {
                let mut ctx = SmirContext::new_aarch64();
                let mut memory = FlatMemory::new(0x1000);
                ctx.write_vreg(x(0), dividend);
                // The upper half of the divisor does not count for W32.
                let upper = u64::from(width == OpWidth::W32) << 40;
                ctx.write_vreg(x(1), upper);
                ctx.write_vreg(x(2), u64::MAX);
                let exit = SmirInterpreter::new().execute_block(
                    &mut ctx,
                    &mut memory,
                    &function.blocks[0],
                );
                assert!(
                    matches!(exit, BlockResult::Exit(ExitReason::Halt)),
                    "{width:?} signed {signed} dividend {dividend:#x}: {exit:?}"
                );
                assert_eq!(ctx.read_vreg(x(2)), 0, "{width:?} signed {signed}");
            }
        }
    }
}

/// UBFM X0, X1, #0, #63 has a field of 64 bits.
#[test]
fn a_bit_field_can_be_as_wide_as_the_register() {
    let x = |index| VReg::Arch(ArchReg::Arm(ArmReg::X(index)));
    let (dst, src, op_width) = (x(0), x(1), OpWidth::W64);
    let (lsb, width_bits) = (0, 64);
    let extract = |sign_extend| OpKind::Bfx {
        dst,
        src,
        lsb,
        width_bits,
        sign_extend,
        op_width,
    };
    let insert = OpKind::Bfi {
        dst,
        dst_in: dst,
        src,
        lsb,
        width_bits,
        op_width,
    };
    for kind in [extract(false), extract(true), insert] {
        for value in [0, 1, 0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0001, u64::MAX] {
            let mut ctx = SmirContext::new_aarch64();
            let mut memory = FlatMemory::new(0x1000);
            ctx.write_vreg(dst, 0x5555_5555_5555_5555);
            ctx.write_vreg(src, value);
            let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
            builder.push_op(0x1000, kind.clone());
            builder.set_terminator(Terminator::Trap {
                kind: TrapKind::Halt,
            });
            let function = builder.finish();
            SmirInterpreter::new().execute_block(&mut ctx, &mut memory, &function.blocks[0]);
            assert_eq!(ctx.read_vreg(dst), value, "{kind:?}");
        }
    }
}

#[test]
fn inc_and_dec_preserve_the_carry_of_a_pending_compare() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    let update = |increment: bool| {
        let (dst, src, width, flags) = (rcx, rcx, OpWidth::W64, FlagUpdate::All);
        if increment {
            OpKind::Inc {
                dst,
                src,
                width,
                flags,
            }
        } else {
            OpKind::Dec {
                dst,
                src,
                width,
                flags,
            }
        }
    };
    for increment in [true, false] {
        // The compare borrows for 1 - 2 but not for 2 - 1. The flags before it
        // hold the opposite carry.
        for (value, stale, carry) in [(1, 0x2, true), (2, 0x3, false)] {
            let mut ctx = SmirContext::new_x86_64();
            let mut memory = FlatMemory::new(0x1000);
            ctx.write_vreg(rax, value);
            ctx.write_vreg(rcx, 5);
            ctx.flags.materialized = MaterializedFlags::from_rflags(stale);
            ctx.flags.lazy = None;

            let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
            builder.push_op(
                0x1000,
                OpKind::Cmp {
                    src1: rax,
                    src2: SrcOperand::Imm(3 - value as i64),
                    width: OpWidth::W64,
                },
            );
            builder.push_op(0x1004, update(increment));
            builder.set_terminator(Terminator::Trap {
                kind: TrapKind::Halt,
            });
            let function = builder.finish();
            let exit =
                SmirInterpreter::new().execute_block(&mut ctx, &mut memory, &function.blocks[0]);
            assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
            ctx.flags.materialize_all();
            assert_eq!(
                ctx.flags.materialized.cf, carry,
                "increment {increment}, compared value {value}"
            );
        }
    }
}
