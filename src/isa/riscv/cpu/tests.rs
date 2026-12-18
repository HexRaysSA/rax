use super::*;
use crate::isa::riscv::memory::FlatMemory;

fn cpu() -> RiscVCpu {
    RiscVCpu::new(
        RiscVConfig::rv64gc(),
        Box::new(FlatMemory::new(0, 0x1_0000)),
    )
}

/// Encode a register-register OP instruction.
fn r_type(funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

fn run_one(c: &mut RiscVCpu, w: u32) -> RiscVExit {
    c.write_memory(c.pc(), &w.to_le_bytes()).unwrap();
    c.step()
}

fn run_half(c: &mut RiscVCpu, h: u16) -> RiscVExit {
    c.write_memory(c.pc(), &h.to_le_bytes()).unwrap();
    c.step()
}

#[test]
fn addi_and_add() {
    let mut c = cpu();
    // addi x1, x0, 100
    run_one(&mut c, (100u32 << 20) | (0 << 15) | (3 << 7) | 0x13);
    assert_eq!(c.x(3), 100);
}

#[test]
fn add_sub_words() {
    let mut c = cpu();
    c.set_x(1, 0xffff_ffff_0000_0005);
    c.set_x(2, 7);
    // addw x3, x1, x2 -> (5+7) sign-extended = 12
    run_one(&mut c, r_type(0, 2, 1, 0, 3, 0x3b));
    assert_eq!(c.x(3), 12);
}

#[test]
fn xida_sltw_compares_low_words_signed() {
    let mut cfg = RiscVConfig::rv64gc();
    cfg.isa.xida_sltw = true;
    let mut c = RiscVCpu::new(cfg, Box::new(FlatMemory::new(0, 0x1_0000)));
    c.set_x(1, 0x0000_0000_8000_0000);
    c.set_x(2, 0x0000_0000_7fff_ffff);
    run_one(&mut c, r_type(0, 2, 1, 2, 3, 0x3b));
    assert_eq!(c.x(3), 1);

    c.set_x(1, 0x0000_0001_0000_0000);
    c.set_x(2, 0xffff_ffff_ffff_ffff);
    run_one(&mut c, r_type(0, 2, 1, 2, 4, 0x3b));
    assert_eq!(c.x(4), 0);
}

#[test]
fn q_decode_only_ops_trap_on_execute() {
    let mut cfg = RiscVConfig::rv64gc();
    cfg.isa.q = true;
    let mut c = RiscVCpu::new(cfg, Box::new(FlatMemory::new(0, 0x1_0000)));
    let fadd_q = r_type(0b0000011, 11, 10, 0, 12, 0x53);

    match run_one(&mut c, fadd_q) {
        RiscVExit::Trap(trap) => {
            assert_eq!(trap.cause, cause::ILLEGAL_INSTR);
            assert_eq!(trap.tval, fadd_q as u64);
        }
        other => panic!("expected illegal-instruction trap, got {other:?}"),
    }
}

#[test]
fn sra_arith() {
    let mut c = cpu();
    c.set_x(1, 0xffff_ffff_ffff_0000);
    c.set_x(2, 4);
    // sra x3, x1, x2
    run_one(&mut c, r_type(0b0100000, 2, 1, 5, 3, 0x33));
    assert_eq!(c.x(3), 0xffff_ffff_ffff_f000);
}

#[test]
fn mul_div_rem() {
    let mut c = cpu();
    c.set_x(1, (-20i64) as u64);
    c.set_x(2, 3);
    run_one(&mut c, r_type(1, 2, 1, 4, 3, 0x33)); // div
    assert_eq!(c.x(3) as i64, -6);
    run_one(&mut c, r_type(1, 2, 1, 6, 4, 0x33)); // rem
    assert_eq!(c.x(4) as i64, -2);
    // div by zero -> -1
    c.set_x(2, 0);
    run_one(&mut c, r_type(1, 2, 1, 4, 5, 0x33));
    assert_eq!(c.x(5), u64::MAX);
}

#[test]
fn div_overflow() {
    let mut c = cpu();
    c.set_x(1, i64::MIN as u64);
    c.set_x(2, (-1i64) as u64);
    run_one(&mut c, r_type(1, 2, 1, 4, 3, 0x33));
    assert_eq!(c.x(3), i64::MIN as u64);
    run_one(&mut c, r_type(1, 2, 1, 6, 4, 0x33));
    assert_eq!(c.x(4), 0);
}

#[test]
fn branch_taken() {
    let mut c = cpu();
    c.set_pc(0x100);
    c.set_x(1, 5);
    c.set_x(2, 5);
    // beq x1,x2,+8
    let b4_1 = 0b0100u32;
    run_one(&mut c, (b4_1 << 8) | (2 << 20) | (1 << 15) | 0x63);
    assert_eq!(c.pc(), 0x108);
}

#[test]
fn load_store_roundtrip() {
    let mut c = cpu();
    c.set_x(1, 0x2000); // base
    c.set_x(2, 0x1122_3344_5566_7788);
    // sd x2, 0(x1)
    let s_imm_lo = 0u32;
    run_one(
        &mut c,
        (0 << 25) | (2 << 20) | (1 << 15) | (3 << 12) | (s_imm_lo << 7) | 0x23,
    );
    // ld x3, 0(x1)
    run_one(
        &mut c,
        (0u32 << 20) | (1 << 15) | (3 << 12) | (3 << 7) | 0x03,
    );
    assert_eq!(c.x(3), 0x1122_3344_5566_7788);
}

#[test]
fn amo_add() {
    let mut c = cpu();
    c.set_x(1, 0x2000);
    c.write_memory(0x2000, &10u64.to_le_bytes()).unwrap();
    c.set_x(2, 5);
    // amoadd.d x3, x2, (x1): funct5=00000, funct3=011
    run_one(
        &mut c,
        (0b00000 << 27) | (2 << 20) | (1 << 15) | (3 << 12) | (3 << 7) | 0x2f,
    );
    assert_eq!(c.x(3), 10); // returns old
    assert_eq!(c.mem_read_u64(0x2000).unwrap(), 15);
}

// Encode B/J/U/I-type for control-flow tests.
fn b_type(imm: i32, rs2: u32, rs1: u32, funct3: u32) -> u32 {
    let u = (imm as u32) & 0x1fff;
    let b12 = (u >> 12) & 1;
    let b11 = (u >> 11) & 1;
    let b10_5 = (u >> 5) & 0x3f;
    let b4_1 = (u >> 1) & 0xf;
    (b12 << 31)
        | (b10_5 << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (funct3 << 12)
        | (b4_1 << 8)
        | (b11 << 7)
        | 0x63
}
fn j_type(imm: i32, rd: u32) -> u32 {
    let u = (imm as u32) & 0x1f_ffff;
    let b20 = (u >> 20) & 1;
    let b19_12 = (u >> 12) & 0xff;
    let b11 = (u >> 11) & 1;
    let b10_1 = (u >> 1) & 0x3ff;
    (b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | (rd << 7) | 0x6f
}

#[test]
fn branches_all_conditions() {
    let cases: &[(u32, &str, u64, u64, bool)] = &[
        (0, "beq", 5, 5, true),
        (0, "beq", 5, 6, false),
        (1, "bne", 5, 6, true),
        (1, "bne", 5, 5, false),
        (4, "blt", (-1i64) as u64, 1, true), // signed: -1 < 1
        (4, "blt", 1, (-1i64) as u64, false),
        (5, "bge", 1, (-1i64) as u64, true), // signed: 1 >= -1
        (5, "bge", (-1i64) as u64, 1, false),
        (6, "bltu", 1, 2, true), // unsigned
        (6, "bltu", 0xffff_ffff_ffff_ffff, 1, false),
        (7, "bgeu", 0xffff_ffff_ffff_ffff, 1, true),
        (7, "bgeu", 1, 2, false),
    ];
    for &(f3, name, a, b, taken) in cases {
        let mut c = cpu();
        c.set_pc(0x400);
        c.set_x(1, a);
        c.set_x(2, b);
        run_one(&mut c, b_type(0x40, 2, 1, f3)); // imm = +0x40
        let expect = if taken { 0x440 } else { 0x404 };
        assert_eq!(c.pc(), expect, "{name} a={a:#x} b={b:#x} taken={taken}");
    }
    // negative (backward) branch offset
    let mut c = cpu();
    c.set_pc(0x400);
    c.set_x(1, 1);
    c.set_x(2, 1);
    run_one(&mut c, b_type(-0x10, 2, 1, 0)); // beq, imm=-0x10
    assert_eq!(c.pc(), 0x3f0);
}

#[test]
fn branch_alignment_traps_only_when_taken_without_compressed_extension() {
    let mut config = RiscVConfig::rv64gc();
    config.isa.c = false;
    let make_cpu = || RiscVCpu::new(config, Box::new(FlatMemory::new(0, 0x1_0000)));

    let mut taken = make_cpu();
    taken.set_pc(0x400);
    taken.set_x(1, 5);
    taken.set_x(2, 5);
    assert_eq!(
        run_one(&mut taken, b_type(2, 2, 1, 0)),
        RiscVExit::Trap(Trap {
            cause: cause::INSTR_MISALIGNED,
            tval: 0x402,
        })
    );
    assert_eq!(taken.csr_read(0x341), Ok(0x400));

    let mut not_taken = make_cpu();
    not_taken.set_pc(0x400);
    not_taken.set_x(1, 5);
    not_taken.set_x(2, 6);
    assert_eq!(
        run_one(&mut not_taken, b_type(2, 2, 1, 0)),
        RiscVExit::Continue
    );
    assert_eq!(not_taken.pc(), 0x404);
}

#[test]
fn jal_jalr_link_and_target() {
    let mut c = cpu();
    c.set_pc(0x1000);
    // jal x1, +0x20 : x1 = 0x1004, pc = 0x1020
    run_one(&mut c, j_type(0x20, 1));
    assert_eq!(c.x(1), 0x1004);
    assert_eq!(c.pc(), 0x1020);
    // jalr x5, x6, 3 : target = (x6 + 3) & ~1, link = pc+4
    c.set_pc(0x2000);
    c.set_x(6, 0x3001);
    run_one(
        &mut c,
        (3u32 << 20) | (6 << 15) | (0 << 12) | (5 << 7) | 0x67,
    );
    assert_eq!(c.x(5), 0x2004);
    assert_eq!(c.pc(), 0x3004 & !1); // (0x3001+3)=0x3004, &~1 = 0x3004
}

#[test]
fn lui_auipc() {
    let mut c = cpu();
    c.set_pc(0x8000);
    // lui x1, 0xfffff (sign-extended): x1 = 0xfffffffff_ffff000
    run_one(&mut c, (0xfffffu32 << 12) | (1 << 7) | 0x37);
    assert_eq!(c.x(1), 0xffff_ffff_ffff_f000);
    // auipc x2, 0x1 : x2 = pc + 0x1000 = 0x8004 + 0x1000... pc at auipc is 0x8004
    c.set_pc(0x8004);
    run_one(&mut c, (0x1u32 << 12) | (2 << 7) | 0x17);
    assert_eq!(c.x(2), 0x9004);
}

#[test]
fn system_ecall_ebreak_fence() {
    let mut c = cpu();
    c.set_pc(0x200);
    // ecall (funct12=0) -> Ecall exit, PC unchanged.
    assert_eq!(run_one(&mut c, 0x0000_0073), RiscVExit::Ecall);
    assert_eq!(c.pc(), 0x200);
    // ebreak (funct12=1) -> Ebreak exit.
    c.set_pc(0x204);
    assert_eq!(run_one(&mut c, 0x0010_0073), RiscVExit::Ebreak);
    assert_eq!(c.pc(), 0x204);
    // fence -> nop, advances PC.
    c.set_pc(0x208);
    assert_eq!(run_one(&mut c, 0x0ff0_000f), RiscVExit::Continue);
    assert_eq!(c.pc(), 0x20c);
    // wfi -> Wfi exit, advances PC.
    c.set_pc(0x210);
    assert_eq!(run_one(&mut c, 0x1050_0073), RiscVExit::Wfi);
    assert_eq!(c.pc(), 0x214);
}

#[test]
fn privileged_fences_are_flat_memory_noops() {
    let mut c = cpu();
    c.set_pc(0x300);
    c.set_x(10, 0x4000);
    c.set_x(11, 0x22);
    let sys = |funct7: u32, rs2: u32, rs1: u32| (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | 0x73;
    for w in [
        sys(0x09, 11, 10), // sfence.vma a0, a1
        sys(0x0b, 11, 10), // sinval.vma a0, a1
        sys(0x0c, 0, 0),   // sfence.w.inval
        sys(0x0c, 1, 0),   // sfence.inval.ir
        sys(0x11, 11, 10), // hfence.vvma a0, a1
        sys(0x13, 11, 10), // hinval.vvma a0, a1
        sys(0x31, 11, 10), // hfence.gvma a0, a1
        sys(0x33, 11, 10), // hinval.gvma a0, a1
    ] {
        assert_eq!(run_one(&mut c, w), RiscVExit::Continue);
    }
    assert_eq!(c.x(10), 0x4000);
    assert_eq!(c.x(11), 0x22);
    assert_eq!(c.pc(), 0x300 + 8 * 4);
}

#[test]
fn hypervisor_virtual_load_store_use_flat_memory() {
    let mut c = cpu();
    c.set_x(1, 0x3000);
    c.write_memory(0x3000, &[0x80, 0x7f, 0x34, 0x12, 0, 0, 0, 0])
        .unwrap();

    // hlv.b x3, (x1)
    assert_eq!(
        run_one(
            &mut c,
            (0x30 << 25) | (1 << 15) | (4 << 12) | (3 << 7) | 0x73
        ),
        RiscVExit::Continue
    );
    assert_eq!(c.x(3), (-128i64) as u64);

    // hlvx.hu x4, (x1)
    assert_eq!(
        run_one(
            &mut c,
            (0x32 << 25) | (3 << 20) | (1 << 15) | (4 << 12) | (4 << 7) | 0x73
        ),
        RiscVExit::Continue
    );
    assert_eq!(c.x(4), 0x7f80);

    // hsv.w x5, (x1)
    c.set_x(5, 0xaabb_ccdd);
    assert_eq!(
        run_one(
            &mut c,
            (0x35 << 25) | (5 << 20) | (1 << 15) | (4 << 12) | 0x73
        ),
        RiscVExit::Continue
    );
    let mut buf = [0u8; 4];
    c.read_memory(0x3000, &mut buf).unwrap();
    assert_eq!(u32::from_le_bytes(buf), 0xaabb_ccdd);
}

#[test]
fn cbo_zero_zeroes_aligned_cache_block() {
    let mut c = cpu();
    let pattern = [0xa5; 0xc0];
    c.write_memory(0x4000, &pattern).unwrap();
    c.set_x(10, 0x4043);
    c.set_pc(0x200);

    let cbo_zero = (0x004u32 << 20) | (10 << 15) | (2 << 12) | 0x0f;
    assert_eq!(run_one(&mut c, cbo_zero), RiscVExit::Continue);

    let mut before = [0u8; 0x40];
    let mut zeroed = [0xffu8; 0x40];
    let mut after = [0u8; 0x40];
    c.read_memory(0x4000, &mut before).unwrap();
    c.read_memory(0x4040, &mut zeroed).unwrap();
    c.read_memory(0x4080, &mut after).unwrap();

    assert_eq!(before, [0xa5; 0x40]);
    assert_eq!(zeroed, [0; 0x40]);
    assert_eq!(after, [0xa5; 0x40]);
}

#[test]
fn cache_and_wait_hints_retire_without_state_changes() {
    let mut c = cpu();
    let pattern = [0xa5; 0x80];
    c.write_memory(0x4000, &pattern).unwrap();
    c.set_x(10, 0x4040);
    c.set_pc(0x200);

    let enc_cbo = |rs2: u32| (rs2 << 20) | (10 << 15) | (2 << 12) | 0x0f;
    for w in [
        0x0100_000f,                               // pause
        0x00d0_0073,                               // wrs.nto
        0x01d0_0073,                               // wrs.sto
        (2 << 20) | 0x33,                          // ntl.p1
        enc_cbo(0),                                // cbo.inval
        enc_cbo(1),                                // cbo.clean
        enc_cbo(2),                                // cbo.flush
        (1 << 20) | (10 << 15) | (6 << 12) | 0x13, // prefetch.r
    ] {
        assert_eq!(run_one(&mut c, w), RiscVExit::Continue);
    }

    let mut out = [0u8; 0x80];
    c.read_memory(0x4000, &mut out).unwrap();
    assert_eq!(out, pattern);
}

#[test]
fn amocas_word_double_and_quad() {
    let mut c = cpu();
    c.set_x(10, 0x5000);
    c.write_memory(0x5000, &0x1122_3344u32.to_le_bytes())
        .unwrap();
    c.set_x(5, 0x1122_3344);
    c.set_x(6, 0xaabb_ccdd);
    let amocas_w = (0b00101 << 27) | (6 << 20) | (10 << 15) | (0b010 << 12) | (5 << 7) | 0x2f;
    assert_eq!(run_one(&mut c, amocas_w), RiscVExit::Continue);
    assert_eq!(c.x(5), 0x1122_3344);
    assert_eq!(c.mem_read_u64(0x5000).unwrap() as u32, 0xaabb_ccdd);

    c.write_memory(0x5008, &0x0123_4567_89ab_cdefu64.to_le_bytes())
        .unwrap();
    c.set_x(10, 0x5008);
    c.set_x(5, 0); // compare mismatch
    c.set_x(6, 0xfedc_ba98_7654_3210);
    let amocas_d = (0b00101 << 27) | (6 << 20) | (10 << 15) | (0b011 << 12) | (5 << 7) | 0x2f;
    assert_eq!(run_one(&mut c, amocas_d), RiscVExit::Continue);
    assert_eq!(c.x(5), 0x0123_4567_89ab_cdef);
    assert_eq!(c.mem_read_u64(0x5008).unwrap(), 0x0123_4567_89ab_cdef);

    let old_lo = 0x1111_2222_3333_4444u64;
    let old_hi = 0x5555_6666_7777_8888u64;
    let new_lo = 0x9999_aaaa_bbbb_ccccu64;
    let new_hi = 0xdddd_eeee_ffff_0001u64;
    c.write_memory(0x5010, &old_lo.to_le_bytes()).unwrap();
    c.write_memory(0x5018, &old_hi.to_le_bytes()).unwrap();
    c.set_x(10, 0x5010);
    c.set_x(6, old_lo);
    c.set_x(7, old_hi);
    c.set_x(8, new_lo);
    c.set_x(9, new_hi);
    let amocas_q = (0b00101 << 27) | (8 << 20) | (10 << 15) | (0b100 << 12) | (6 << 7) | 0x2f;
    assert_eq!(run_one(&mut c, amocas_q), RiscVExit::Continue);
    assert_eq!(c.x(6), old_lo);
    assert_eq!(c.x(7), old_hi);
    assert_eq!(c.mem_read_u64(0x5010).unwrap(), new_lo);
    assert_eq!(c.mem_read_u64(0x5018).unwrap(), new_hi);

    // A pair beginning at x0 reads as 128 zero bits, and an rd=x0 pair
    // discards both result words rather than writing the high word to x1.
    c.write_memory(0x5020, &[0; 16]).unwrap();
    c.set_x(10, 0x5020);
    c.set_x(1, 0xfeed_face_cafe_beef);
    let amocas_q_rd_x0 = (0b00101 << 27) | (8 << 20) | (10 << 15) | (0b100 << 12) | 0x2f;
    assert_eq!(run_one(&mut c, amocas_q_rd_x0), RiscVExit::Continue);
    assert_eq!(c.x(1), 0xfeed_face_cafe_beef);
    assert_eq!(c.mem_read_u64(0x5020).unwrap(), new_lo);
    assert_eq!(c.mem_read_u64(0x5028).unwrap(), new_hi);

    // The same two-zero rule applies to a replacement pair beginning at x0.
    c.write_memory(0x5030, &old_lo.to_le_bytes()).unwrap();
    c.write_memory(0x5038, &old_hi.to_le_bytes()).unwrap();
    c.set_x(10, 0x5030);
    c.set_x(6, old_lo);
    c.set_x(7, old_hi);
    let amocas_q_rs2_x0 = (0b00101 << 27) | (10 << 15) | (0b100 << 12) | (6 << 7) | 0x2f;
    assert_eq!(run_one(&mut c, amocas_q_rs2_x0), RiscVExit::Continue);
    assert_eq!(c.mem_read_u64(0x5030).unwrap(), 0);
    assert_eq!(c.mem_read_u64(0x5038).unwrap(), 0);
}

#[test]
fn csr_readwrite_and_illegal() {
    let mut c = cpu();
    // csrrwi x5, mscratch(0x340), 0 then csrrw to set, read back.
    c.set_x(1, 0xdead_beef);
    // csrrw x2, mscratch, x1
    run_one(&mut c, csr(0x340, 1, 1, 2));
    assert_eq!(c.csr_read(0x340).unwrap(), 0xdead_beef);
    // csrrs x3, mscratch, x0 -> read without modifying
    run_one(&mut c, csr(0x340, 0, 2, 3));
    assert_eq!(c.x(3), 0xdead_beef);
    // Writing a read-only CSR (cycle, 0xC00) must trap illegal.
    c.set_x(4, 1);
    assert!(matches!(
        run_one(&mut c, csr(0xC00, 4, 1, 5)),
        RiscVExit::Trap(_)
    ));
}

#[test]
fn sstatus_preserves_machine_only_mstatus_bits() {
    let mut c = cpu();
    let machine_only = (0b11 << 11) | (1 << 7) | (1 << 3) | (1 << 17);
    let supervisor_visible = (1 << 1) | (1 << 5) | (1 << 8) | (0b11 << 13);

    c.csr_write(0x300, machine_only | supervisor_visible)
        .unwrap();
    let sstatus = c.csr_read(0x100).unwrap();
    assert_eq!(sstatus & machine_only, 0);
    assert_eq!(sstatus & supervisor_visible, supervisor_visible);

    c.csr_write(0x300, 0).unwrap();
    c.csr_write(0x100, 0b11 << 11).unwrap();
    assert_eq!(c.csr_read(0x300).unwrap() & (0b11 << 11), 0);
}

#[test]
fn sstatus_cannot_escalate_sret_via_mpp() {
    let mut c = cpu();
    c.csr_write(0x100, 0b11 << 11).unwrap();
    assert_eq!(c.csr_read(0x300).unwrap() & (0b11 << 11), 0);

    c.priv_ = Priv::Supervisor;
    c.mepc = 0x40;
    c.set_pc(0x100);
    assert_eq!(run_one(&mut c, 0x1020_0073), RiscVExit::Continue); // sret
    assert_ne!(c.priv_, Priv::Machine);
}

#[test]
fn supervisor_interrupt_csrs_are_delegated_views() {
    let mut c = cpu();
    let ssip = 1 << 1;
    let msip = 1 << 3;
    let stip = 1 << 5;
    let mtip = 1 << 7;
    let seip = 1 << 9;

    c.csr_write(0x303, ssip | stip).unwrap(); // mideleg
    c.csr_write(0x304, msip | mtip | seip).unwrap(); // mie
    assert_eq!(c.csr_read(0x104).unwrap(), 0);

    c.csr_write(0x104, ssip | stip | seip | msip | mtip)
        .unwrap();
    assert_eq!(c.csr_read(0x304).unwrap() & (ssip | stip), ssip | stip);
    assert_eq!(
        c.csr_read(0x304).unwrap() & (msip | mtip | seip),
        msip | mtip | seip
    );
    assert_eq!(c.csr_read(0x104).unwrap(), ssip | stip);

    c.set_interrupt_pending(msip | mtip, true);
    c.csr_write(0x344, ssip | stip).unwrap(); // mip
    assert_eq!(c.csr_read(0x144).unwrap(), ssip | stip);
    c.csr_write(0x144, 0).unwrap();
    assert_eq!(c.csr_read(0x344).unwrap() & ssip, 0);
    assert_eq!(
        c.csr_read(0x344).unwrap() & (msip | mtip | stip),
        msip | mtip | stip
    );
}

#[test]
fn ecall_exit_can_be_delivered_as_machine_trap() {
    let mut c = cpu();
    c.set_pc(0x200);
    c.csr_write(0x305, 0x1000).unwrap(); // mtvec

    assert_eq!(run_one(&mut c, 0x0000_0073), RiscVExit::Ecall);
    c.deliver_ecall_trap();

    assert_eq!(c.pc(), 0x1000);
    assert_eq!(c.csr_read(0x341).unwrap(), 0x200); // mepc
    assert_eq!(c.csr_read(0x342).unwrap(), cause::ECALL_M); // mcause
    assert_eq!(c.csr_read(0x343).unwrap(), 0); // mtval
}

#[test]
fn machine_external_interrupt_enters_rv32_vectored_mtvec() {
    let mut c = rv32();
    c.set_pc(0x200);
    c.csr_write(0x305, 0x1001).unwrap(); // mtvec BASE=0x1000, MODE=vectored
    c.csr_write(0x304, MIP_MEIP).unwrap(); // mie.MEIE
    c.csr_write(0x300, MSTATUS_MIE).unwrap(); // mstatus.MIE

    c.set_interrupt_pending(MIP_MEIP, true);

    assert_eq!(c.step(), RiscVExit::Continue);
    assert_eq!(c.pc(), 0x1000 + 4 * cause::INT_M_EXTERNAL);
    assert_eq!(c.csr_read(0x341).unwrap(), 0x200); // mepc
    assert_eq!(
        c.csr_read(0x342).unwrap(),
        (1u64 << 31) | cause::INT_M_EXTERNAL
    );
    assert_eq!(c.csr_read(0x343).unwrap(), 0); // mtval
    assert_eq!(c.csr_read(0x300).unwrap() & MSTATUS_MIE, 0);
    assert_eq!(c.instret(), 0);

    c.set_interrupt_pending(MIP_MEIP, false);
    assert_eq!(c.csr_read(0x344).unwrap() & MIP_MEIP, 0);
}

#[test]
fn fcsr_subfields() {
    let mut c = cpu();
    c.set_fcsr(0xff);
    // frm (0x002) reads bits [7:5] = 0b111 = 7.
    run_one(&mut c, csr(0x002, 0, 2, 6));
    assert_eq!(c.x(6), 7);
    // fflags (0x001) reads bits [4:0] = 0x1f.
    run_one(&mut c, csr(0x001, 0, 2, 7));
    assert_eq!(c.x(7), 0x1f);
}

/// Encode a CSR instruction.
fn csr(addr: u32, rs1: u32, funct3: u32, rd: u32) -> u32 {
    (addr << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | 0x73
}

// -- RV32: exercise every XLEN-sensitive branch (32-bit wrap, 5-bit shift
//    amounts, 32-bit signed/unsigned semantics, 32-bit mulh/div). --

fn rv32() -> RiscVCpu {
    let cfg = RiscVConfig {
        xlen: Xlen::Rv32,
        isa: Isa::rv64gc(),
    };
    RiscVCpu::new(cfg, Box::new(FlatMemory::new(0, 0x1_0000)))
}

#[test]
fn rv32_add_wraps_32() {
    let mut c = rv32();
    c.set_x(1, 0xffff_ffff);
    c.set_x(2, 1);
    run_one(&mut c, r_type(0, 2, 1, 0, 3, 0x33)); // add
    assert_eq!(c.x(3), 0); // wraps at 32 bits, zero-extended
}

#[test]
fn rv32_fallthrough_pc_wraps_at_xlen() {
    let mut c = rv32();
    let addi = (1u32 << 20) | (1 << 15) | (1 << 7) | 0x13;
    let instruction = crate::isa::riscv::decode(addi, Xlen::Rv32, &Isa::rv64gc());
    assert_eq!(
        c.execute_insn(&instruction, 0xffff_fffc),
        Ok(RiscVExit::Continue)
    );
    assert_eq!(c.pc(), 0);
}

#[test]
fn rv32_shift_amount_masked_5_bits() {
    let mut c = rv32();
    c.set_x(1, 1);
    c.set_x(2, 33); // 33 & 31 == 1
    run_one(&mut c, r_type(0, 2, 1, 1, 3, 0x33)); // sll
    assert_eq!(c.x(3), 2);
}

#[test]
fn rv32_zbkb_zip_unzip_interleave_bits() {
    let mut c = rv32();
    c.set_x(1, 0x0001_0002);
    run_one(
        &mut c,
        (0x04 << 25) | (15 << 20) | (1 << 15) | (1 << 12) | (3 << 7) | 0x13,
    );
    assert_eq!(c.x(3), 0x0000_0006);

    c.set_x(4, c.x(3));
    run_one(
        &mut c,
        (0x04 << 25) | (15 << 20) | (4 << 15) | (5 << 12) | (5 << 7) | 0x13,
    );
    assert_eq!(c.x(5), 0x0001_0002);
}

#[test]
fn rv32_aes32_scalar_crypto() {
    let mut c = rv32();
    c.set_x(1, 0x1020_3040);
    c.set_x(2, 0x0011_2233);

    run_one(&mut c, r_type(0x11, 2, 1, 0, 3, 0x33)); // aes32esi bs=0
    run_one(&mut c, r_type(0x33, 2, 1, 0, 4, 0x33)); // aes32esmi bs=1
    run_one(&mut c, r_type(0x55, 2, 1, 0, 5, 0x33)); // aes32dsi bs=2
    run_one(&mut c, r_type(0x77, 2, 1, 0, 6, 0x33)); // aes32dsmi bs=3

    assert_eq!(c.x(3), 0x1020_3083);
    assert_eq!(c.x(4), 0x83b3_0dee);
    assert_eq!(c.x(5), 0x10c3_3040);
    assert_eq!(c.x(6), 0x4170_97b4);
}

#[test]
fn rv32_sha512_pair_crypto() {
    let mut c = rv32();
    c.set_x(1, 0x89ab_cdef);
    c.set_x(2, 0x0123_4567);

    run_one(&mut c, r_type(0x2a, 2, 1, 0, 3, 0x33)); // sha512sig0l
    run_one(&mut c, r_type(0x2e, 2, 1, 0, 4, 0x33)); // sha512sig0h
    run_one(&mut c, r_type(0x2b, 2, 1, 0, 5, 0x33)); // sha512sig1l
    run_one(&mut c, r_type(0x2f, 2, 1, 0, 6, 0x33)); // sha512sig1h
    run_one(&mut c, r_type(0x28, 2, 1, 0, 7, 0x33)); // sha512sum0r
    run_one(&mut c, r_type(0x29, 2, 1, 0, 8, 0x33)); // sha512sum1r

    assert_eq!(c.x(3), 0x6c4f_1aa1);
    assert_eq!(c.x(4), 0xa24f_1aa1);
    assert_eq!(c.x(5), 0xbbd4_317a);
    assert_eq!(c.x(6), 0x27d4_317a);
    assert_eq!(c.x(7), 0x0c7e_c1ab);
    assert_eq!(c.x(8), 0x3347_5567);
}

#[test]
fn rv32_sra_signed_32() {
    let mut c = rv32();
    c.set_x(1, 0xffff_0000); // negative i32
    c.set_x(2, 4);
    run_one(&mut c, r_type(0b0100000, 2, 1, 5, 3, 0x33)); // sra
    assert_eq!(c.x(3), 0xffff_f000);
}

#[test]
fn rv32_slt_signed() {
    let mut c = rv32();
    c.set_x(1, 0xffff_ffff); // -1 as i32
    c.set_x(2, 1);
    run_one(&mut c, r_type(0, 2, 1, 2, 3, 0x33)); // slt -> -1 < 1 == 1
    assert_eq!(c.x(3), 1);
    run_one(&mut c, r_type(0, 2, 1, 3, 4, 0x33)); // sltu -> 0xffffffff < 1 == 0
    assert_eq!(c.x(4), 0);
}

#[test]
fn rv32_mulh_div() {
    let mut c = rv32();
    c.set_x(1, 0x8000_0000); // i32::MIN
    c.set_x(2, 2);
    run_one(&mut c, r_type(1, 2, 1, 1, 3, 0x33)); // mulh (signed high 32)
    // (-2^31) * 2 = -2^32; high 32 bits = 0xffffffff
    assert_eq!(c.x(3), 0xffff_ffff);
    // div overflow: i32::MIN / -1 = i32::MIN
    c.set_x(2, 0xffff_ffff);
    run_one(&mut c, r_type(1, 2, 1, 4, 4, 0x33)); // div
    assert_eq!(c.x(4), 0x8000_0000);
    run_one(&mut c, r_type(1, 2, 1, 6, 5, 0x33)); // rem -> 0
    assert_eq!(c.x(5), 0);
}

#[test]
fn rv32_load_sign_extends_to_32() {
    let mut c = rv32();
    c.set_x(1, 0x100);
    c.write_memory(0x100, &[0x80]).unwrap();
    // lb x2, 0(x1): 0x80 -> sign-extended to 0xffffff80 (32-bit, zero-ext to 64)
    run_one(
        &mut c,
        (0u32 << 20) | (1 << 15) | (0 << 12) | (2 << 7) | 0x03,
    );
    assert_eq!(c.x(2), 0xffff_ff80);
}

#[test]
fn rv32_no_word_ops() {
    // ADDW (OP-32) is illegal on RV32.
    let mut c = rv32();
    assert!(matches!(
        run_one(&mut c, r_type(0, 2, 1, 0, 3, 0x3b)),
        RiscVExit::Trap(_)
    ));
}

#[test]
fn rv32_zilsd_pair_load_store() {
    let mut isa = Isa::rv64gc();
    isa.zilsd = true;
    let mut c = RiscVCpu::new(
        RiscVConfig::rv32(isa),
        Box::new(FlatMemory::new(0, 0x1_0000)),
    );
    c.set_x(10, 0x200);
    c.write_memory(0x208, &0xaabb_ccdd_1122_3344u64.to_le_bytes())
        .unwrap();

    let load_pair = (8u32 << 20) | (10 << 15) | (3 << 12) | (6 << 7) | 0x03;
    run_one(&mut c, load_pair);
    assert_eq!(c.x(6), 0x1122_3344);
    assert_eq!(c.x(7), 0xaabb_ccdd);

    c.set_x(6, 0x5566_7788);
    c.set_x(7, 0x99aa_bbcc);
    let store_pair = (6 << 20) | (10 << 15) | (3 << 12) | (8 << 7) | 0x23;
    run_one(&mut c, store_pair);
    assert_eq!(c.mem_read_u64(0x208).unwrap(), 0x99aa_bbcc_5566_7788);
}

#[test]
fn rv32_zclsd_compressed_pair_load() {
    let mut isa = Isa::rv64gc();
    isa.zclsd = true;
    let mut c = RiscVCpu::new(
        RiscVConfig::rv32(isa),
        Box::new(FlatMemory::new(0, 0x1_0000)),
    );
    c.set_x(2, 0x300);
    c.write_memory(0x300, &0x8877_6655_4433_2211u64.to_le_bytes())
        .unwrap();

    let c_ldsp = ((0b011 << 13) | (8 << 7) | 0b10) as u16;
    run_half(&mut c, c_ldsp);
    assert_eq!(c.x(8), 0x4433_2211);
    assert_eq!(c.x(9), 0x8877_6655);
}

#[test]
fn zcmp_push_pop_and_return() {
    let mut isa = Isa::rv64gc();
    isa.zcmp = true;
    let mut c = RiscVCpu::new(
        RiscVConfig {
            xlen: Xlen::Rv64,
            isa,
        },
        Box::new(FlatMemory::new(0, 0x1_0000)),
    );
    c.set_x(2, 0x8000);
    c.set_x(1, 0x1235);
    c.set_x(8, 0x8888);
    c.set_x(9, 0x9999);

    let cm_push = ((0b101 << 13) | (0x18 << 8) | (5 << 4) | 0b10) as u16;
    run_half(&mut c, cm_push);
    assert_eq!(c.x(2), 0x7ff0);
    assert_eq!(c.mem_read_u64(0x7ff8).unwrap(), 0x8888);
    assert_eq!(c.mem_read_u64(0x7ff0).unwrap(), 0x1235);

    c.set_x(1, 0);
    c.set_x(8, 0);
    c.set_x(9, 0);
    c.set_x(10, 0xffff);
    let cm_popretz = ((0b101 << 13) | (0x1c << 8) | (5 << 4) | 0b10) as u16;
    run_half(&mut c, cm_popretz);
    assert_eq!(c.x(2), 0x8000);
    assert_eq!(c.x(1), 0x1235);
    assert_eq!(c.x(8), 0x8888);
    assert_eq!(c.x(9), 0);
    assert_eq!(c.x(10), 0);
    assert_eq!(c.pc(), 0x1234);
}

#[test]
fn zcmp_register_moves_and_zcmt_table_jumps() {
    let mut isa = Isa::rv64gc();
    isa.zcmp = true;
    isa.zcmt = true;
    let mut c = RiscVCpu::new(
        RiscVConfig {
            xlen: Xlen::Rv64,
            isa,
        },
        Box::new(FlatMemory::new(0, 0x1_0000)),
    );

    c.set_x(10, 0xaaaa);
    c.set_x(11, 0xbbbb);
    let cm_mvsa01 =
        ((0b101 << 13) | (0b011 << 10) | (0 << 7) | (0b01 << 5) | (2 << 2) | 0b10) as u16;
    run_half(&mut c, cm_mvsa01);
    assert_eq!(c.x(8), 0xaaaa);
    assert_eq!(c.x(18), 0xbbbb);

    c.set_x(9, 0x9999);
    c.set_x(19, 0x1919);
    let cm_mva01s =
        ((0b101 << 13) | (0b011 << 10) | (1 << 7) | (0b11 << 5) | (3 << 2) | 0b10) as u16;
    run_half(&mut c, cm_mva01s);
    assert_eq!(c.x(10), 0x9999);
    assert_eq!(c.x(11), 0x1919);

    c.csr_write(0x017, 0x4000).unwrap();
    c.write_memory(0x4000 + 17 * 8, &0x5001u64.to_le_bytes())
        .unwrap();
    let cm_jt = ((0b101 << 13) | (17 << 2) | 0b10) as u16;
    run_half(&mut c, cm_jt);
    assert_eq!(c.pc(), 0x5000);

    c.set_pc(0x200);
    c.write_memory(0x4000 + 32 * 8, &0x6000u64.to_le_bytes())
        .unwrap();
    let cm_jalt = ((0b101 << 13) | (32 << 2) | 0b10) as u16;
    run_half(&mut c, cm_jalt);
    assert_eq!(c.pc(), 0x6000);
    assert_eq!(c.x(1), 0x202);

    c.set_pc(0x300);
    c.csr_write(0x017, 0x4001).unwrap();
    assert_eq!(c.csr_read(0x017), Ok(0x4000));
    assert_eq!(run_half(&mut c, cm_jt), RiscVExit::Continue);
    assert_eq!(c.pc(), 0x5000);
}

/// Encode an OP-V vector instruction (funct6/vm/vs2/vs1|rs1/funct3/vd).
fn op_v(funct6: u32, vm: u32, vs2: u32, src: u32, funct3: u32, vd: u32) -> u32 {
    (funct6 << 26) | (vm << 25) | (vs2 << 20) | (src << 15) | (funct3 << 12) | (vd << 7) | 0x57
}

/// Fresh CPU with a valid e8,m1 vtype (vl = VLMAX) so vector ops aren't vill.
fn cpu_e8m1() -> RiscVCpu {
    let mut c = cpu();
    // vsetvli x1, x0, e8, m1 (rs1=x0 keeps AVL=VLMAX).
    run_one(
        &mut c,
        (0u32 << 20) | (0 << 15) | (7 << 12) | (1 << 7) | 0x57,
    );
    c
}

#[test]
fn vslidedown_oversized_offset_zeroes_lane() {
    // vslidedown.vx v1, v2, x5 with x5 = u64::MAX. Each source index
    // i+offset must be treated as >= VLMAX (zero), not wrap to an in-range
    // element. v2[0] is non-zero, so a wrapped read would be observable.
    let mut c = cpu_e8m1();
    c.set_x(5, u64::MAX);
    c.set_vreg(2, &[0xAAu8; VLENB as usize]);
    c.set_vreg(1, &[0x55u8; VLENB as usize]); // dest pre-filled
    assert!(matches!(
        run_one(&mut c, op_v(0b001111, 1, 2, 5, 0b100, 1)),
        RiscVExit::Continue
    ));
    // Every lane zeroed (no wrap into v2[0]==0xAA).
    assert_eq!(c.vreg(1), [0u8; VLENB as usize]);
}

#[test]
fn vfncvt_fp8_result_rejects_sew8() {
    // vfncvt.f.f.w (funct6 010010, OPFV, vs1=10100) under SEW=8 has no
    // defined FP8 result format and must trap.
    let mut c = cpu_e8m1(); // e8 -> SEW=8
    assert!(matches!(
        run_one(&mut c, op_v(0b010010, 1, 2, 0b10100, 0b001, 1)),
        RiscVExit::Trap(_)
    ));
}

#[test]
fn vrgather_rejects_overlapping_operands() {
    // vrgather.vv (funct6 001100, vv) with vd overlapping vs2 is reserved.
    assert!(matches!(
        run_one(&mut cpu_e8m1(), op_v(0b001100, 1, 1, 2, 0b000, 1)),
        RiscVExit::Trap(_)
    ));
    // vd overlapping the index source vs1 is also reserved.
    assert!(matches!(
        run_one(&mut cpu_e8m1(), op_v(0b001100, 1, 2, 1, 0b000, 1)),
        RiscVExit::Trap(_)
    ));
    // Distinct vd/vs2/vs1 still executes.
    assert!(matches!(
        run_one(&mut cpu_e8m1(), op_v(0b001100, 1, 2, 3, 0b000, 1)),
        RiscVExit::Continue
    ));
}

#[test]
fn vlseg_rejects_oversized_register_group() {
    // vlseg2e8.v under LMUL=8: EMUL=8 per field, so NFIELDS*EMUL=16 > 8.
    // This reserved register-group size must trap before any access.
    let mut c = cpu();
    // vsetvli x1, x0, e8, m8 (vtype = vlmul=011, vsew=000 => 0b00011).
    run_one(
        &mut c,
        (0b00011u32 << 20) | (0 << 15) | (7 << 12) | (1 << 7) | 0x57,
    );
    // vlseg2e8.v v8, (x10): nf field=1, mop=00, lumop=0, width=0, vd=8.
    let vlseg = (1u32 << 29) | (1 << 25) | (10 << 15) | (0 << 12) | (8 << 7) | 0x07;
    assert!(matches!(run_one(&mut c, vlseg), RiscVExit::Trap(_)));
}

#[test]
fn vmask_logical_rejects_masked_encoding() {
    // vmand.mm etc. (funct6 011001, OPMVV funct3=010) are always unmasked;
    // the vm=0 form is reserved and must trap.
    let mut c = cpu_e8m1();
    // vm=0 (masked) vmand.mm v1, v2, v3 -> illegal.
    assert!(matches!(
        run_one(&mut c, op_v(0b011001, 0, 2, 3, 0b010, 1)),
        RiscVExit::Trap(_)
    ));
    // vm=1 (proper) form still executes.
    assert!(matches!(
        run_one(&mut cpu_e8m1(), op_v(0b011001, 1, 2, 3, 0b010, 1)),
        RiscVExit::Continue
    ));
}

#[test]
fn vadc_vsbc_reject_unmasked_encoding() {
    // vadc.vvm (funct6 010000) and vsbc.vvm (010010) consume the v0 carry
    // and are only defined masked (vm=0); the vm=1 form is reserved.
    for funct6 in [0b010000u32, 0b010010] {
        assert!(
            matches!(
                run_one(&mut cpu_e8m1(), op_v(funct6, 1, 2, 3, 0b000, 1)),
                RiscVExit::Trap(_)
            ),
            "unmasked funct6={funct6:06b} must trap"
        );
        // Masked (vm=0) form executes (vd=1 avoids overwriting v0 mask).
        assert!(matches!(
            run_one(&mut cpu_e8m1(), op_v(funct6, 0, 2, 3, 0b000, 1)),
            RiscVExit::Continue
        ));
    }
}

#[test]
fn vcompress_rejects_reserved_states() {
    // vcompress.vm (funct6 010111, OPMVV) must be unmasked, vstart==0, and
    // its destination must not overlap vs2 or the vs1 mask source.
    // Masked (vm=0) -> illegal.
    assert!(matches!(
        run_one(&mut cpu_e8m1(), op_v(0b010111, 0, 2, 3, 0b010, 1)),
        RiscVExit::Trap(_)
    ));
    // vd overlaps vs2 -> illegal.
    assert!(matches!(
        run_one(&mut cpu_e8m1(), op_v(0b010111, 1, 1, 3, 0b010, 1)),
        RiscVExit::Trap(_)
    ));
    // vd overlaps vs1 (mask source) -> illegal.
    assert!(matches!(
        run_one(&mut cpu_e8m1(), op_v(0b010111, 1, 2, 1, 0b010, 1)),
        RiscVExit::Trap(_)
    ));
    // Nonzero vstart -> illegal.
    let mut c = cpu_e8m1();
    c.set_vstart(3);
    assert!(matches!(
        run_one(&mut c, op_v(0b010111, 1, 2, 3, 0b010, 1)),
        RiscVExit::Trap(_)
    ));
    // Valid form (distinct vd/vs2/vs1, vm=1, vstart=0) executes.
    assert!(matches!(
        run_one(&mut cpu_e8m1(), op_v(0b010111, 1, 2, 3, 0b010, 1)),
        RiscVExit::Continue
    ));
}

#[test]
fn mask_reductions_reject_nonzero_vstart() {
    // vcpop.m/vfirst.m/vmsbf.m/vmsof.m/vmsif.m/viota.m are not restartable;
    // a guest-set non-zero vstart must raise illegal, not skip elements.
    // funct6 010000 OPMVV with vs1 select: vcpop=10000, vfirst=10001,
    // vmsbf=00001, vmsof=00010, vmsif=00011, viota=10000(funct6 010100).
    let cases: &[(u32, u32, u32)] = &[
        (0b010000, 0b10000, 1), // vcpop.m   -> x1
        (0b010000, 0b10001, 1), // vfirst.m  -> x1
        (0b010100, 0b00001, 2), // vmsbf.m   -> v2
        (0b010100, 0b00010, 2), // vmsof.m   -> v2
        (0b010100, 0b00011, 2), // vmsif.m   -> v2
        (0b010100, 0b10000, 2), // viota.m   -> v2
    ];
    for &(funct6, vs1, vd) in cases {
        let mut c = cpu_e8m1();
        c.set_vstart(2);
        assert!(
            matches!(
                run_one(&mut c, op_v(funct6, 1, 4, vs1, 0b010, vd)),
                RiscVExit::Trap(_)
            ),
            "funct6={funct6:06b} vs1={vs1:05b} with vstart!=0 must trap"
        );
    }
}

#[test]
fn vmvr_rejects_reserved_encodings() {
    // vmv<nr>r.v: funct6=0b100111, funct3=0b011, OP-V (0x57). Only nr in
    // {1,2,4,8} (simm 0/1/3/7), unmasked, with vd/vs2 aligned to nr are
    // defined. Reserved simm, masked, or misaligned forms must trap.
    let op_mvr = |vm: u32, vs2: u32, simm: u32, vd: u32| -> u32 {
        (0b100111u32 << 26)
            | (vm << 25)
            | (vs2 << 20)
            | (simm << 15)
            | (0b011 << 12)
            | (vd << 7)
            | 0x57
    };
    let setup = || {
        let mut c = cpu();
        // vsetvli x1, x0, e8, m1 -> valid (non-vill) vtype.
        run_one(
            &mut c,
            (0u32 << 20) | (0 << 15) | (7 << 12) | (1 << 7) | 0x57,
        );
        c
    };

    // Reserved simm=2 (would be a 3-register move): illegal.
    assert!(matches!(
        run_one(&mut setup(), op_mvr(1, 16, 2, 8)),
        RiscVExit::Trap(_)
    ));
    // Masked encoding (vm=0) of an otherwise-valid vmv1r.v: illegal.
    assert!(matches!(
        run_one(&mut setup(), op_mvr(0, 16, 0, 8)),
        RiscVExit::Trap(_)
    ));
    // vmv2r.v with misaligned vd=9 (not a multiple of 2): illegal.
    assert!(matches!(
        run_one(&mut setup(), op_mvr(1, 16, 1, 9)),
        RiscVExit::Trap(_)
    ));

    // Valid vmv1r.v v8, v16 executes and copies the register.
    let mut c = setup();
    let pat: [u8; VLENB as usize] =
        core::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(1));
    c.set_vreg(16, &pat);
    assert!(matches!(
        run_one(&mut c, op_mvr(1, 16, 0, 8)),
        RiscVExit::Continue
    ));
    assert_eq!(c.vreg(8), pat);
}

#[test]
fn vector_config() {
    let mut c = cpu();
    // vsetvli x1, x2(=100), e8,m1 (vtype=0): VLMAX=128/8=16, vl=min(100,16)=16
    c.set_x(2, 100);
    run_one(
        &mut c,
        (0u32 << 20) | (2 << 15) | (7 << 12) | (1 << 7) | 0x57,
    );
    assert_eq!(c.x(1), 16);
    assert_eq!(c.csr_read(0xC20).unwrap(), 16); // vl
    assert_eq!(c.csr_read(0xC21).unwrap(), 0); // vtype
    assert_eq!(c.csr_read(0xC22).unwrap(), 16); // vlenb (VLEN/8)

    // e32,m1: VLMAX = 128/32 = 4. AVL=100 -> vl=4.
    run_one(
        &mut c,
        ((2u32 << 3) << 20) | (2 << 15) | (7 << 12) | (3 << 7) | 0x57,
    );
    assert_eq!(c.x(3), 4);

    // Keep form (rs1=x0, rd=x0): vl unchanged. Set vl=4 first (above), then keep.
    run_one(
        &mut c,
        (0u32 << 20) | (0 << 15) | (7 << 12) | (0 << 7) | 0x57,
    );
    assert_eq!(c.csr_read(0xC20).unwrap(), 4); // vl retained

    // Illegal vtype (vsew=4 -> SEW=128 > ELEN): vill set, vl=0.
    run_one(
        &mut c,
        ((4u32 << 3) << 20) | (0 << 15) | (7 << 12) | (5 << 7) | 0x57,
    );
    assert_eq!(c.x(5), 0);
    assert_eq!(c.csr_read(0xC21).unwrap() >> 63, 1); // vtype.vill

    // vsetivli x6, 3, e64,m1: VLMAX = 128/64 = 2, vl = min(3,2) = 2.
    run_one(
        &mut c,
        (0b11u32 << 30) | ((3u32 << 3) << 20) | (3 << 15) | (7 << 12) | (6 << 7) | 0x57,
    );
    assert_eq!(c.x(6), 2);
}

#[test]
fn clz_cpop() {
    let mut c = cpu();
    c.set_x(1, 0x0000_0000_0000_00ff);
    // clz x2, x1 : funct7=0110000 rs2=0 funct3=1 opcode=0x13
    run_one(
        &mut c,
        (0b0110000u32 << 25) | (0 << 20) | (1 << 15) | (1 << 12) | (2 << 7) | 0x13,
    );
    assert_eq!(c.x(2), 56);
    // cpop x3, x1
    run_one(
        &mut c,
        (0b0110000u32 << 25) | (2 << 20) | (1 << 15) | (1 << 12) | (3 << 7) | 0x13,
    );
    assert_eq!(c.x(3), 8);
}

// ------------------------------------------------------------------
// Xsoteria (Google Soteria/GSC) vendor extension.
//
// Encodings and semantics are validated against the ti50-sdk LLVM-15
// "soteria" backend patch (byte-exact `# encoding:` strings) and the
// bitmanip GREV definition.
// ------------------------------------------------------------------

fn rv32_ti50() -> RiscVCpu {
    let cfg = RiscVConfig {
        xlen: Xlen::Rv32,
        isa: Isa::ti50(),
    };
    RiscVCpu::new(cfg, Box::new(FlatMemory::new(0, 0x1_0000)))
}

fn rv32_hazard3() -> RiscVCpu {
    let cfg = RiscVConfig {
        xlen: Xlen::Rv32,
        isa: Isa {
            xhazard3: true,
            ..Isa::rv_i()
        },
    };
    RiscVCpu::new(cfg, Box::new(FlatMemory::new(0, 0x1_0000)))
}

fn rv64_andes() -> RiscVCpu {
    let cfg = RiscVConfig {
        xlen: Xlen::Rv64,
        isa: Isa {
            xandes: true,
            ..Isa::rv64gc()
        },
    };
    RiscVCpu::new(cfg, Box::new(FlatMemory::new(0, 0x1_0000)))
}

fn rv64_thead() -> RiscVCpu {
    let cfg = RiscVConfig {
        xlen: Xlen::Rv64,
        isa: Isa {
            xthead: true,
            ..Isa::rv64gc()
        },
    };
    RiscVCpu::new(cfg, Box::new(FlatMemory::new(0, 0x1_0000)))
}

// CUSTOM-1 (0x2b) register form: r_type(funct7, rs2, rs1, funct3, rd, 0x2b).
// CUSTOM-0 (0x0b) immediate form: r_type(funct7, imm5, rs1, funct3, rd, 0x0b).

#[test]
fn xsoteria_decode_golden_bytes() {
    // Byte-exact encodings lifted from the ti50-sdk LLVM soteria patch.
    let cases: &[(u32, Op)] = &[
        (0x00b5_052b, Op::Grev),  // 2b 05 b5 00
        (0x0105_050b, Op::Grevi), // 0b 05 05 01 (imm=16)
        (0x00b5_152b, Op::Bitc),  // 2b 15 b5 00
        (0x0125_150b, Op::Bitci), // 0b 15 25 01 (imm=18)
        (0x40b5_152b, Op::Bits),  // 2b 15 b5 40
        (0x41f5_150b, Op::Bitsi), // 0b 15 f5 41 (imm=31)
        (0x0005_350b, Op::Pcnt),  // 0b 35 05 00
        (0x4005_250b, Op::Clz),   // 0b 25 05 40
        (0x0005_250b, Op::Fls),   // 0b 25 05 00
    ];
    for &(w, op) in cases {
        let insn = crate::isa::riscv::decode::decode(w, Xlen::Rv32, &Isa::ti50());
        assert_eq!(insn.op, op, "encoding {w:#010x} should decode to {op:?}");
    }
}

#[test]
fn xsoteria_decode_gated_rv32_and_flag() {
    let grev = 0x00b5_052bu32;
    // Off without the flag.
    let no_ext = Isa {
        xsoteria: false,
        ..Isa::ti50()
    };
    assert!(crate::isa::riscv::decode::decode(grev, Xlen::Rv32, &no_ext).is_illegal());
    // RV32-only: illegal under RV64 even with the flag set.
    let rv64_ext = Isa {
        xsoteria: true,
        ..Isa::rv64gc()
    };
    assert!(crate::isa::riscv::decode::decode(grev, Xlen::Rv64, &rv64_ext).is_illegal());
    // Enabled under RV32.
    assert_eq!(
        crate::isa::riscv::decode::decode(grev, Xlen::Rv32, &Isa::ti50()).op,
        Op::Grev
    );
}

#[test]
fn xsoteria_grev_full_reverse_and_rev8() {
    let mut c = rv32_ti50();
    // grev x3, x1, x2 with ctrl=31 -> full bit reverse.
    c.set_x(1, 0x0000_0001);
    c.set_x(2, 31);
    run_one(&mut c, r_type(0x00, 2, 1, 0b000, 3, 0x2b));
    assert_eq!(c.x(3), 0x8000_0000);
    // grevi x4, x1, 24 -> rev8 (whole-word byte swap).
    c.set_x(1, 0x1122_3344);
    run_one(&mut c, r_type(0x00, 24, 1, 0b000, 4, 0x0b));
    assert_eq!(c.x(4), 0x4433_2211);
    // Control masks to 5 bits: ctrl 24+32 == 24 -> still rev8.
    c.set_x(2, 24 + 32);
    run_one(&mut c, r_type(0x00, 2, 1, 0b000, 5, 0x2b));
    assert_eq!(c.x(5), 0x4433_2211);
}

#[test]
fn xsoteria_bit_set_clear() {
    let mut c = rv32_ti50();
    // bitci x3, x1, 4 -> clear bit 4.
    c.set_x(1, 0xffff_ffff);
    run_one(&mut c, r_type(0x00, 4, 1, 0b001, 3, 0x0b));
    assert_eq!(c.x(3), 0xffff_ffef);
    // bitsi x4, x0, 31 -> set bit 31.
    run_one(&mut c, r_type(0x20, 31, 0, 0b001, 4, 0x0b));
    assert_eq!(c.x(4), 0x8000_0000);
    // bitc x5, x1, x2 (rs2=36 -> 36&31=4) -> clear bit 4.
    c.set_x(1, 0xffff_ffff);
    c.set_x(2, 36);
    run_one(&mut c, r_type(0x00, 2, 1, 0b001, 5, 0x2b));
    assert_eq!(c.x(5), 0xffff_ffef);
    // bits x6, x0, x2 (rs2=36 -> bit 4) -> 0x10.
    run_one(&mut c, r_type(0x20, 2, 0, 0b001, 6, 0x2b));
    assert_eq!(c.x(6), 0x0000_0010);
}

#[test]
fn xsoteria_pcnt_clz_fls() {
    let mut c = rv32_ti50();
    // pcnt x3, x1
    c.set_x(1, 0xf0f0_f0f0);
    run_one(&mut c, r_type(0x00, 0, 1, 0b011, 3, 0x0b));
    assert_eq!(c.x(3), 16);
    // clz x4, x1 (0x00010000 -> 15); clz(0) -> 32.
    c.set_x(1, 0x0001_0000);
    run_one(&mut c, r_type(0x20, 0, 1, 0b010, 4, 0x0b));
    assert_eq!(c.x(4), 15);
    c.set_x(1, 0);
    run_one(&mut c, r_type(0x20, 0, 1, 0b010, 5, 0x0b));
    assert_eq!(c.x(5), 32);
    // fls (1-based MSB index): fls(0)=0, fls(1)=1, fls(0x80000000)=32,
    // fls(0x00010000)=17.
    for (input, expect) in [(0u64, 0u64), (1, 1), (0x8000_0000, 32), (0x0001_0000, 17)] {
        c.set_x(1, input);
        run_one(&mut c, r_type(0x00, 0, 1, 0b010, 6, 0x0b));
        assert_eq!(c.x(6), expect, "fls({input:#x})");
    }
}

#[test]
fn xsoteria_csr_scratch_permissive_only_when_enabled() {
    // On a ti50 hart, unmodeled/vendor CSRs are store-only scratch.
    let mut c = rv32_ti50();
    for addr in [
        0x7c0u16, 0x7c1, 0x7d0, 0x3a0, /* pmpcfg0 */
        0x3b0, /* pmpaddr0 */
    ] {
        c.csr_write(addr, 0xdead_beef).unwrap();
        assert_eq!(c.csr_read(addr).unwrap(), 0xdead_beef);
    }
    // Never-written vendor CSR reads back 0.
    assert_eq!(c.csr_read(0x7cf).unwrap(), 0);
    // On a strict RV64GC hart, the same CSR is illegal.
    let mut g = cpu();
    assert!(g.csr_write(0x7c0, 1).is_err());
    assert!(g.csr_read(0x7c0).is_err());
}

#[test]
fn xthead_scalar_arithmetic_and_fmv() {
    let mut c = rv64_thead();

    // th.addsl x3, x1, x2, 2 -> x1 + (x2 << 2).
    c.set_x(1, 5);
    c.set_x(2, 3);
    run_one(&mut c, r_type(0x02, 2, 1, 0b001, 3, 0x0b));
    assert_eq!(c.x(3), 17);

    // th.srri x4, x5, 9.
    c.set_x(5, 0x8000_0000_0000_0001);
    run_one(&mut c, r_type(0x08, 9, 5, 0b001, 4, 0x0b));
    assert_eq!(c.x(4), 0x00c0_0000_0000_0000);

    // th.ext sign-extends the extracted field; th.extu zero-extends it.
    c.set_x(10, 0xf0);
    run_one(&mut c, r_type(7 << 1, 4, 10, 0b010, 6, 0x0b));
    assert_eq!(c.x(6), u64::MAX);
    run_one(&mut c, r_type(7 << 1, 4, 10, 0b011, 7, 0x0b));
    assert_eq!(c.x(7), 0xf);

    c.set_x(10, 0x0000_00ff_0000_0000);
    run_one(&mut c, r_type(0x40, 0, 10, 0b001, 8, 0x0b));
    assert_eq!(c.x(8), 0xffff_ff00_ffff_ffff);

    c.set_x(9, 0x11);
    c.set_x(10, 0);
    run_one(&mut c, r_type(0x20, 10, 9, 0b001, 11, 0x0b));
    assert_eq!(c.x(11), 0x11);
    c.set_x(11, 0x55);
    c.set_x(10, 1);
    run_one(&mut c, r_type(0x20, 10, 9, 0b001, 11, 0x0b));
    assert_eq!(c.x(11), 0x55);

    c.set_x(12, 7);
    c.set_x(13, 6);
    c.set_x(14, 100);
    run_one(&mut c, r_type(0x10, 13, 12, 0b001, 14, 0x0b));
    assert_eq!(c.x(14), 142);

    c.set_f(5, 0x1111_2222_3333_4444);
    c.set_x(6, 0xaabb_ccdd);
    run_one(&mut c, r_type(0x50, 0, 6, 0b001, 5, 0x0b));
    assert_eq!(c.f(5), 0xaabb_ccdd_3333_4444);
    run_one(&mut c, r_type(0x60, 0, 5, 0b001, 7, 0x0b));
    assert_eq!(c.x(7), 0xaabb_ccdd);
}

#[test]
fn xthead_indexed_integer_and_fp_memory() {
    let mut c = rv64_thead();

    c.set_x(10, 0x100);
    c.write_memory(0x100, &[0xfe]).unwrap();
    run_one(&mut c, r_type(0x0c, 2, 10, 0b100, 5, 0x0b)); // th.lbia x5,(x10),2,0
    assert_eq!(c.x(5), (-2i64) as u64);
    assert_eq!(c.x(10), 0x102);

    c.set_x(10, 0x120);
    c.set_x(6, 0x1122_3344);
    run_one(&mut c, r_type(0x25, 1, 10, 0b101, 6, 0x0b)); // th.swib x6,(x10),1,1
    assert_eq!(c.x(10), 0x122);
    let mut word = [0u8; 4];
    c.read_memory(0x122, &mut word).unwrap();
    assert_eq!(u32::from_le_bytes(word), 0x1122_3344);

    c.set_x(10, 0x200);
    c.set_x(11, 3);
    c.write_memory(0x20c, &0x8000_0000u32.to_le_bytes())
        .unwrap();
    run_one(&mut c, r_type(0x22, 11, 10, 0b100, 7, 0x0b)); // th.lrw x7,x10,x11,2
    assert_eq!(c.x(7), 0xffff_ffff_8000_0000);

    c.set_x(10, 0x300);
    c.set_x(5, 0xffff_ffff_89ab_cdef);
    c.set_x(6, 0x1122_3344);
    run_one(&mut c, r_type(0x70, 6, 10, 0b101, 5, 0x0b)); // th.swd x5,x6,0(x10)
    run_one(&mut c, r_type(0x78, 8, 10, 0b100, 7, 0x0b)); // th.lwud x7,x8,0(x10)
    assert_eq!(c.x(7), 0x89ab_cdef);
    assert_eq!(c.x(8), 0x1122_3344);

    c.set_x(10, 0x400);
    c.set_x(11, 4);
    c.set_f(5, 0xffff_ffff_aabb_ccdd);
    run_one(&mut c, r_type(0x20, 11, 10, 0b111, 5, 0x0b)); // th.fsrw f5,x10,x11,0
    let mut fp_word = [0u8; 4];
    c.read_memory(0x404, &mut fp_word).unwrap();
    assert_eq!(u32::from_le_bytes(fp_word), 0xaabb_ccdd);
    run_one(&mut c, r_type(0x20, 11, 10, 0b110, 6, 0x0b)); // th.flrw f6,x10,x11,0
    assert_eq!(c.f(6), 0xffff_ffff_aabb_ccdd);
}

#[test]
fn xthead_vdot_documented_vmaqa_executes() {
    let mut c = rv64_thead();
    c.set_vl_vtype(2, 2 << 3); // e32,m1

    let mut vd = [0u8; VLENB as usize];
    vd[0..4].copy_from_slice(&10u32.to_le_bytes());
    vd[4..8].copy_from_slice(&0xffff_ff00u32.to_le_bytes());
    c.set_vreg(1, &vd);

    let mut vs1 = [0u8; VLENB as usize];
    vs1[0..4].copy_from_slice(&[1, 2, 0xff, 0x80]);
    vs1[4..8].copy_from_slice(&[0xff, 0, 1, 2]);
    c.set_vreg(2, &vs1);

    let mut vs2 = [0u8; VLENB as usize];
    vs2[0..4].copy_from_slice(&[3, 4, 5, 0xff]);
    vs2[4..8].copy_from_slice(&[1, 2, 3, 4]);
    c.set_vreg(3, &vs2);

    assert_eq!(
        run_one(&mut c, r_type((0x20 << 1) | 1, 3, 2, 0b110, 1, 0x0b)),
        RiscVExit::Continue
    );

    let out = c.vreg(1);
    assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 144);
    assert_eq!(
        u32::from_le_bytes(out[4..8].try_into().unwrap()),
        0xffff_ff0a
    );
}

#[test]
fn xthead_vdot_mask_is_byte_granular() {
    let mut c = rv64_thead();
    c.set_vl_vtype(1, 2 << 3); // e32,m1

    let mut vd = [0u8; VLENB as usize];
    vd[0..4].copy_from_slice(&100u32.to_le_bytes());
    c.set_vreg(1, &vd);

    let mut vs2 = [0u8; VLENB as usize];
    vs2[0..4].copy_from_slice(&[5, 6, 7, 8]);
    c.set_vreg(3, &vs2);

    let mut mask = [0u8; VLENB as usize];
    mask[0] = 0b0000_0101; // include source bytes 0 and 2 only.
    c.set_vreg(0, &mask);
    c.set_x(5, 0xfc03_fe01); // signed bytes: 1, -2, 3, -4.

    assert_eq!(
        run_one(&mut c, r_type(0x25 << 1, 3, 5, 0b110, 1, 0x0b)),
        RiscVExit::Continue
    );

    let out = c.vreg(1);
    assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 126);
}

#[test]
fn xthead_vdot_rejects_bad_sew_and_undocumented_packed_exec() {
    let mut bad_sew = rv64_thead();
    bad_sew.set_vl_vtype(1, 0); // e8,m1 is illegal for documented vmaqa*.
    assert!(matches!(
        run_one(&mut bad_sew, r_type((0x20 << 1) | 1, 3, 2, 0b110, 1, 0x0b)),
        RiscVExit::Trap(_)
    ));

    let mut packed = rv64_thead();
    packed.set_vl_vtype(1, 2 << 3);
    assert!(matches!(
        run_one(&mut packed, r_type((0x20 << 1) | 1, 3, 2, 0b111, 1, 0x0b)),
        RiscVExit::Trap(_)
    ));
}

#[test]
fn hazard3_bextm_and_bextmi_extract_multiple_bits() {
    let mut c = rv32_hazard3();

    // h3.bextm x3, x1, x2, 4 extracts bits [rs2 +: 4].
    c.set_x(1, 0b1101_0110_1001);
    c.set_x(2, 4);
    run_one(&mut c, r_type(0b0000110, 2, 1, 0b000, 3, 0x0b));
    assert_eq!(c.x(3), 0b0110);

    // h3.bextmi x4, x1, 8, 6 extracts an immediate-position field.
    let imm12 = (0b101 << 6) | 8;
    run_one(
        &mut c,
        (imm12 << 20) | (1 << 15) | (0b100 << 12) | (4 << 7) | 0x0b,
    );
    assert_eq!(c.x(4), 0b1101);

    // Register shift amounts use the RV32 low 5 bits.
    c.set_x(2, 36);
    run_one(&mut c, r_type(0b0000010, 2, 1, 0b000, 5, 0x0b));
    assert_eq!(c.x(5), 0b10);
}

#[test]
fn hazard3_power_hints_are_gated() {
    let mut h3 = rv32_hazard3();
    assert_eq!(
        run_one(&mut h3, r_type(0, 0, 0, 0b010, 0, 0x33)),
        RiscVExit::Wfi
    );

    let mut h3_unblock = rv32_hazard3();
    assert_eq!(
        run_one(&mut h3_unblock, r_type(0, 1, 0, 0b010, 0, 0x33)),
        RiscVExit::Continue
    );

    let mut plain = RiscVCpu::new(
        RiscVConfig::rv32(Isa::rv_i()),
        Box::new(FlatMemory::new(0, 0x1_0000)),
    );
    assert_eq!(
        run_one(&mut plain, r_type(0, 0, 0, 0b010, 0, 0x33)),
        RiscVExit::Continue
    );
}

#[test]
fn andes_gp_relative_load_store_and_addigp() {
    let mut c = rv64_andes();
    c.set_x(3, 0x200);
    c.write_memory(0x200, &[0x80, 0x34, 0x12, 0xef, 0xcd, 0xab, 0x89, 0x67])
        .unwrap();

    run_one(&mut c, (5 << 7) | 0x0b); // nds.lbgp t0, 0
    assert_eq!(c.x(5), 0xffff_ffff_ffff_ff80);
    run_one(&mut c, (0b10 << 12) | (6 << 7) | 0x0b); // nds.lbugp t1, 0
    assert_eq!(c.x(6), 0x80);
    run_one(&mut c, (0b001 << 12) | (7 << 7) | 0x2b); // nds.lhgp t2, 0
    assert_eq!(c.x(7), 0x3480);
    run_one(&mut c, (0b010 << 12) | (28 << 7) | 0x2b); // nds.lwgp t3, 0
    assert_eq!(c.x(28), 0xffff_ffff_ef12_3480);
    run_one(&mut c, (0b011 << 12) | (29 << 7) | 0x2b); // nds.ldgp t4, 0
    assert_eq!(c.x(29), 0x6789_abcd_ef12_3480);

    c.set_x(30, 0xaa);
    run_one(&mut c, (30 << 20) | (0b11 << 12) | 0x0b); // nds.sbgp t5, 0
    let mut one = [0u8; 1];
    c.read_memory(0x200, &mut one).unwrap();
    assert_eq!(one[0], 0xaa);

    run_one(&mut c, (31 << 7) | (0b01 << 12) | 0x0b); // nds.addigp t6, 0
    assert_eq!(c.x(31), 0x200);
}

#[test]
fn andes_bitfield_lea_branch_and_byte_scans() {
    let mut c = rv64_andes();

    c.set_x(10, 0b1011_0100);
    run_one(
        &mut c,
        (7 << 26) | (4 << 20) | (10 << 15) | (0b010 << 12) | (5 << 7) | 0x5b,
    );
    assert_eq!(c.x(5), 0b1011);
    run_one(
        &mut c,
        (7 << 26) | (4 << 20) | (10 << 15) | (0b011 << 12) | (6 << 7) | 0x5b,
    );
    assert_eq!(c.x(6), 0xffff_ffff_ffff_fffb);

    c.set_x(4, 0x1000);
    c.set_x(5, 3);
    run_one(
        &mut c,
        (0x06 << 25) | (5 << 20) | (4 << 15) | (7 << 7) | 0x5b,
    );
    assert_eq!(c.x(7), 0x100c);
    c.set_x(5, 0xffff_ffff_0000_0003);
    run_one(
        &mut c,
        (0x0a << 25) | (5 << 20) | (4 << 15) | (28 << 7) | 0x5b,
    );
    assert_eq!(c.x(28), 0x100c);

    c.set_x(10, 0);
    let pc = c.pc();
    run_one(
        &mut c,
        (4 << 8) | (1 << 20) | (10 << 15) | (0b111 << 12) | 0x5b,
    );
    assert_eq!(c.pc(), pc + 8);

    c.set_x(1, 0x4433_2211);
    c.set_x(2, 0x33);
    run_one(
        &mut c,
        (0x10 << 25) | (2 << 20) | (1 << 15) | (3 << 7) | 0x5b,
    );
    assert_eq!(c.x(3), 2);

    c.set_x(1, 0x1122_3344);
    c.set_x(2, 0x1122_0044);
    run_one(
        &mut c,
        (0x12 << 25) | (2 << 20) | (1 << 15) | (4 << 7) | 0x5b,
    );
    assert_eq!(c.x(4), 1);
    run_one(
        &mut c,
        (0x11 << 25) | (2 << 20) | (1 << 15) | (5 << 7) | 0x5b,
    );
    assert_eq!(c.x(5), 1);
    run_one(
        &mut c,
        (0x13 << 25) | (2 << 20) | (1 << 15) | (6 << 7) | 0x5b,
    );
    assert_eq!(c.x(6), 1);
}

#[test]
fn warm_reset_clears_arch_state_keeps_nothing() {
    let mut c = rv32_ti50();
    c.set_x(5, 0x1234);
    c.set_pc(0x9999);
    c.csr_write(0x7c0, 0xabcd).unwrap();
    c.reset(0x956b2);
    assert_eq!(c.pc(), 0x956b2);
    assert_eq!(c.x(5), 0);
    // Vendor scratch CSRs are cleared by reset.
    assert_eq!(c.csr_read(0x7c0).unwrap(), 0);
}
