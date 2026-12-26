//! End-to-end differential tests for Track C-Part 1:
//! - C1: Helper-backed `X86String` (`MOVS`/`STOS`/`LODS`/`SCAS`/`CMPS` + `REP`/`REPE`/`REPNE`)
//! - C2: Helper-backed x87 transcendentals (`F2XM1`..`FCOS`)
//! - C3: Helper-backed `MOVDIR64B` (legacy + APX, zero AVX-512 requirement)
//!
//! All tests enable `set_jit_strict_host(true)` to guarantee every sequence
//! executes through its dedicated native lowering rather than per-op fallback.

use super::{LOAD_ADDR, MEM_SIZE, make_vcpu_mem, run_interp};
use rax::vm::vcpu::{Registers, VCpu};
use vm_memory::{Bytes, GuestAddress};

const SRC_ADDR: u64 = 0x20_0000;
const DST_ADDR: u64 = 0x21_0000;
const FS_BASE: u64 = 0x22_0000;

fn assert_core_regs_equal(jit: &Registers, direct: &Registers, label: &str) {
    assert_eq!(jit.rip, direct.rip, "{label}: rip");
    assert_eq!(jit.rax, direct.rax, "{label}: rax");
    assert_eq!(jit.rcx, direct.rcx, "{label}: rcx");
    assert_eq!(jit.rdx, direct.rdx, "{label}: rdx");
    assert_eq!(jit.rbx, direct.rbx, "{label}: rbx");
    assert_eq!(jit.rsp, direct.rsp, "{label}: rsp");
    assert_eq!(jit.rbp, direct.rbp, "{label}: rbp");
    assert_eq!(jit.rsi, direct.rsi, "{label}: rsi");
    assert_eq!(jit.rdi, direct.rdi, "{label}: rdi");
    assert_eq!(jit.r8, direct.r8, "{label}: r8");
    assert_eq!(jit.r9, direct.r9, "{label}: r9");
    assert_eq!(jit.r16, direct.r16, "{label}: r16");
    assert_eq!(jit.r17, direct.r17, "{label}: r17");
    assert_eq!(jit.rflags, direct.rflags, "{label}: rflags");
}

#[test]
fn jit_string_ops_all_kinds_widths_directions_prefixes_match_direct() {
    struct Case {
        name: &'static str,
        insn: &'static [u8],
        rax: u64,
        rcx: u64,
        rsi: u64,
        rdi: u64,
        rflags: u64,
        fs_base: u64,
    }

    let cases = [
        // MOVS single & REP (all widths, DF=0/1, addr32, zero-count, FS:)
        Case {
            name: "MOVSB single DF=0",
            insn: &[0xA4],
            rax: 0xDEAD,
            rcx: 7,
            rsi: SRC_ADDR,
            rdi: DST_ADDR,
            rflags: 0x2 | 0x45,
            fs_base: 0,
        },
        Case {
            name: "REP MOVSB DF=0",
            insn: &[0xF3, 0xA4],
            rax: 0,
            rcx: 19,
            rsi: SRC_ADDR,
            rdi: DST_ADDR,
            rflags: 0x2,
            fs_base: 0,
        },
        Case {
            name: "REP MOVSW DF=1",
            insn: &[0xF3, 0x66, 0xA5],
            rax: 0,
            rcx: 6,
            rsi: SRC_ADDR + 32,
            rdi: DST_ADDR + 32,
            rflags: 0x2 | 0x400, // DF=1
            fs_base: 0,
        },
        Case {
            name: "REP MOVSD addr32",
            insn: &[0x67, 0xF3, 0xA5],
            rax: 0,
            rcx: 0xFFFF_0000_0000_0005,
            rsi: 0xAAAA_0000_0000_0000 | SRC_ADDR,
            rdi: 0xBBBB_0000_0000_0000 | DST_ADDR,
            rflags: 0x2,
            fs_base: 0,
        },
        Case {
            name: "REP MOVSQ zero-count addr32",
            insn: &[0x67, 0xF3, 0x48, 0xA5],
            rax: 0,
            rcx: 0x1234_5678_0000_0000,
            rsi: 0xAAAA_0000_0000_0000 | SRC_ADDR,
            rdi: 0xBBBB_0000_0000_0000 | DST_ADDR,
            rflags: 0x2 | 0x8D5,
            fs_base: 0,
        },
        Case {
            name: "FS REP MOVSQ",
            insn: &[0x64, 0xF3, 0x48, 0xA5],
            rax: 0,
            rcx: 4,
            rsi: 0x10,
            rdi: DST_ADDR,
            rflags: 0x2,
            fs_base: FS_BASE,
        },
        // STOS single & REP (all widths, DF=0/1, zero-count)
        Case {
            name: "REP STOSB DF=0",
            insn: &[0xF3, 0xAA],
            rax: 0x5A,
            rcx: 23,
            rsi: SRC_ADDR,
            rdi: DST_ADDR,
            rflags: 0x2,
            fs_base: 0,
        },
        Case {
            name: "REP STOSW DF=1",
            insn: &[0xF3, 0x66, 0xAB],
            rax: 0x1234,
            rcx: 5,
            rsi: SRC_ADDR,
            rdi: DST_ADDR + 40,
            rflags: 0x2 | 0x400,
            fs_base: 0,
        },
        Case {
            name: "REP STOSD",
            insn: &[0xF3, 0xAB],
            rax: 0xCAFE_BABE,
            rcx: 7,
            rsi: SRC_ADDR,
            rdi: DST_ADDR,
            rflags: 0x2,
            fs_base: 0,
        },
        Case {
            name: "REP STOSQ zero-count",
            insn: &[0xF3, 0x48, 0xAB],
            rax: 0x0102_0304_0506_0708,
            rcx: 0,
            rsi: SRC_ADDR,
            rdi: DST_ADDR,
            rflags: 0x2 | 0x45,
            fs_base: 0,
        },
        // LODS single & REP (all widths, FS:)
        Case {
            name: "LODSB single",
            insn: &[0xAC],
            rax: 0xFFFF_FFFF_FFFF_FF00,
            rcx: 3,
            rsi: SRC_ADDR + 3,
            rdi: DST_ADDR,
            rflags: 0x2,
            fs_base: 0,
        },
        Case {
            name: "LODSW single",
            insn: &[0x66, 0xAD],
            rax: 0xDEAD_BEEF_CAFE_0000,
            rcx: 3,
            rsi: SRC_ADDR + 4,
            rdi: DST_ADDR,
            rflags: 0x2,
            fs_base: 0,
        },
        Case {
            name: "LODSD single zeroes upper 32",
            insn: &[0xAD],
            rax: 0xDEAD_BEEF_CAFE_BABE,
            rcx: 3,
            rsi: SRC_ADDR + 8,
            rdi: DST_ADDR,
            rflags: 0x2,
            fs_base: 0,
        },
        Case {
            name: "FS REP LODSQ",
            insn: &[0x64, 0xF3, 0x48, 0xAD],
            rax: 0,
            rcx: 3,
            rsi: 0x08,
            rdi: DST_ADDR,
            rflags: 0x2,
            fs_base: FS_BASE,
        },
        // SCAS single, REPE mismatch, REPNE match, zero-count preserves flags
        Case {
            name: "SCASB single",
            insn: &[0xAE],
            rax: 0x13,
            rcx: 5,
            rsi: SRC_ADDR,
            rdi: SRC_ADDR + 3,
            rflags: 0x2,
            fs_base: 0,
        },
        Case {
            name: "REPNE SCASB finds target byte",
            insn: &[0xF2, 0xAE],
            rax: 0x17, // matches byte at SRC_ADDR + 7
            rcx: 16,
            rsi: SRC_ADDR,
            rdi: SRC_ADDR,
            rflags: 0x2,
            fs_base: 0,
        },
        Case {
            name: "REPE SCASD stops on mismatch",
            insn: &[0xF3, 0xAF],
            rax: 0x1312_1110,
            rcx: 8,
            rsi: SRC_ADDR,
            rdi: SRC_ADDR,
            rflags: 0x2,
            fs_base: 0,
        },
        Case {
            name: "REPE SCASQ zero-count preserves flags",
            insn: &[0xF3, 0x48, 0xAF],
            rax: 0,
            rcx: 0,
            rsi: SRC_ADDR,
            rdi: SRC_ADDR,
            rflags: 0x2 | 0x8D5,
            fs_base: 0,
        },
        // CMPS single, REPE mismatch, REPNE match, DF=1, FS:, zero-count
        Case {
            name: "REPE CMPSB stops on mismatch",
            insn: &[0xF3, 0xA6],
            rax: 0,
            rcx: 16,
            rsi: SRC_ADDR,
            rdi: DST_ADDR,
            rflags: 0x2,
            fs_base: 0,
        },
        Case {
            name: "REPNE CMPSW DF=1",
            insn: &[0xF2, 0x66, 0xA7],
            rax: 0,
            rcx: 6,
            rsi: SRC_ADDR + 12,
            rdi: DST_ADDR + 12,
            rflags: 0x2 | 0x400,
            fs_base: 0,
        },
        Case {
            name: "FS REPE CMPSQ",
            insn: &[0x64, 0xF3, 0x48, 0xA7],
            rax: 0,
            rcx: 4,
            rsi: 0,
            rdi: SRC_ADDR,
            rflags: 0x2,
            fs_base: FS_BASE,
        },
        Case {
            name: "REPE CMPSQ zero-count preserves flags",
            insn: &[0xF3, 0x48, 0xA7],
            rax: 0,
            rcx: 0,
            rsi: SRC_ADDR,
            rdi: DST_ADDR,
            rflags: 0x2 | 0x8D5,
            fs_base: 0,
        },
    ];

    for case in &cases {
        // Prefix with a native op and follow with a native op + HLT so the JIT
        // executes an entire multi-op region around the string helper.
        let mut code = vec![0x49, 0xFF, 0xC0]; // inc r8
        code.extend_from_slice(case.insn);
        code.extend_from_slice(&[0x49, 0xFF, 0xC1]); // inc r9
        let hlt_pc = LOAD_ADDR + code.len() as u64;
        code.push(0xF4); // hlt

        let init = |vcpu: &mut rax::isa::x86_64::X86_64Vcpu, mem: &vm_memory::GuestMemoryMmap| {
            for i in 0..128u64 {
                mem.write_obj(0x10u8.wrapping_add(i as u8), GuestAddress(SRC_ADDR + i))
                    .unwrap();
                // DST matches SRC for the first 5 bytes, then diverges.
                let dst_byte = if i < 5 {
                    0x10u8.wrapping_add(i as u8)
                } else {
                    0xE0u8.wrapping_sub(i as u8)
                };
                mem.write_obj(dst_byte, GuestAddress(DST_ADDR + i)).unwrap();
                let fs_byte = if i < 16 {
                    0x10u8.wrapping_add(i as u8)
                } else {
                    0x80u8.wrapping_add(i as u8)
                };
                mem.write_obj(fs_byte, GuestAddress(FS_BASE + i)).unwrap();
            }
            let mut sregs = vcpu.get_sregs().unwrap();
            sregs.fs.base = case.fs_base;
            vcpu.set_sregs(&sregs).unwrap();
            let mut regs = vcpu.get_regs().unwrap();
            regs.rax = case.rax;
            regs.rcx = case.rcx;
            regs.rsi = case.rsi;
            regs.rdi = case.rdi;
            regs.r8 = 0x100;
            regs.r9 = 0x200;
            regs.rflags = case.rflags;
            vcpu.set_regs(&regs).unwrap();
        };

        let (mut direct, dmem) = make_vcpu_mem(&code);
        init(&mut direct, &dmem);
        run_interp(&mut direct);
        let expected = direct.get_regs().unwrap();

        let (mut jit, jmem) = make_vcpu_mem(&code);
        jit.set_jit_strict_host(true);
        init(&mut jit, &jmem);
        assert!(
            jit.jit_try_block().expect(case.name),
            "{}: string instruction must execute natively in strict-host JIT",
            case.name
        );
        assert_eq!(
            jit.get_regs().unwrap().rip,
            hlt_pc,
            "{}: JIT must retire full region up to HLT",
            case.name
        );
        run_interp(&mut jit);
        let actual = jit.get_regs().unwrap();
        assert_core_regs_equal(&actual, &expected, case.name);

        let mut dbuf = [0u8; 128];
        let mut jbuf = [0u8; 128];
        dmem.read_slice(&mut dbuf, GuestAddress(DST_ADDR)).unwrap();
        jmem.read_slice(&mut jbuf, GuestAddress(DST_ADDR)).unwrap();
        assert_eq!(jbuf, dbuf, "{}: DST memory mismatch", case.name);
    }
}

#[test]
fn jit_string_mid_rep_fault_commits_partial_progress_and_preserves_cmps_flags() {
    // 1) REP MOVSQ starting 16 bytes before end of mapped RAM (2 elements succeed,
    //    3rd faults): partial progress commits 2 copies and decrements RCX by 2,
    //    leaving RIP on the REP MOVSQ for the direct interpreter to deliver the fault.
    let mut movs_code = vec![0x49, 0xFF, 0xC0]; // inc r8 (3 B)
    let movs_pc = LOAD_ADDR + movs_code.len() as u64;
    movs_code.extend_from_slice(&[0xF3, 0x48, 0xA5]); // rep movsq
    movs_code.push(0xF4);

    let near_end = MEM_SIZE - 16;
    let init_movs = |vcpu: &mut rax::isa::x86_64::X86_64Vcpu, mem: &vm_memory::GuestMemoryMmap| {
        for i in 0..32u64 {
            mem.write_obj(0x30u8 + i as u8, GuestAddress(SRC_ADDR + i))
                .unwrap();
        }
        for i in 0..16u64 {
            mem.write_obj(0xCCu8, GuestAddress(near_end + i)).unwrap();
        }
        let mut regs = vcpu.get_regs().unwrap();
        regs.rsi = SRC_ADDR;
        regs.rdi = near_end;
        regs.rcx = 4;
        regs.r8 = 1;
        regs.rflags = 0x2 | 0x45;
        vcpu.set_regs(&regs).unwrap();
    };

    let (mut direct, dmem) = make_vcpu_mem(&movs_code);
    init_movs(&mut direct, &dmem);
    let _ = direct.step(); // inc r8
    assert!(
        direct.step().is_err(),
        "direct REP MOVSQ must fault on 3rd qword"
    );
    let expected = direct.get_regs().unwrap();

    let (mut jit, jmem) = make_vcpu_mem(&movs_code);
    jit.set_jit_strict_host(true);
    init_movs(&mut jit, &jmem);
    assert!(
        jit.jit_try_block().expect("mid-REP MOVSQ deopt"),
        "REP MOVSQ region must compile and execute in strict-host JIT"
    );
    let at_deopt = jit.get_regs().unwrap();
    assert_eq!(at_deopt.rip, movs_pc, "must deopt at faulting REP MOVSQ");
    assert_eq!(
        at_deopt.rcx, 4,
        "clean boundary deopt leaves REP MOVSQ intact"
    );
    assert_eq!(at_deopt.rsi, SRC_ADDR);
    assert_eq!(at_deopt.rdi, near_end);
    assert!(
        jit.step().is_err(),
        "direct replay at frontier must commit 2 qwords and raise the fault"
    );
    let actual = jit.get_regs().unwrap();
    assert_eq!(actual.rcx, 2, "must commit 2 completed qwords");
    assert_eq!(actual.rsi, SRC_ADDR + 16);
    assert_eq!(actual.rdi, near_end + 16);
    assert_core_regs_equal(&actual, &expected, "mid-REP MOVSQ partial fault");

    let mut dtail = [0u8; 16];
    let mut jtail = [0u8; 16];
    dmem.read_slice(&mut dtail, GuestAddress(near_end)).unwrap();
    jmem.read_slice(&mut jtail, GuestAddress(near_end)).unwrap();
    assert_eq!(jtail, dtail, "committed bytes before fault must match");

    // 2) REPE CMPSB faulting after 2 matching bytes must preserve entry RFLAGS.
    let mut cmps_code = vec![0x41, 0xB8, 0x07, 0x00, 0x00, 0x00]; // mov r8d, 7 (flags unchanged)
    let cmps_pc = LOAD_ADDR + cmps_code.len() as u64;
    cmps_code.extend_from_slice(&[0xF3, 0xA6]); // repe cmpsb
    cmps_code.push(0xF4);

    let near_end_2 = MEM_SIZE - 2;
    let init_cmps = |vcpu: &mut rax::isa::x86_64::X86_64Vcpu, mem: &vm_memory::GuestMemoryMmap| {
        mem.write_obj(0x41u8, GuestAddress(SRC_ADDR)).unwrap();
        mem.write_obj(0x42u8, GuestAddress(SRC_ADDR + 1)).unwrap();
        mem.write_obj(0x43u8, GuestAddress(SRC_ADDR + 2)).unwrap();
        mem.write_obj(0x41u8, GuestAddress(near_end_2)).unwrap();
        mem.write_obj(0x42u8, GuestAddress(near_end_2 + 1)).unwrap();
        let mut regs = vcpu.get_regs().unwrap();
        regs.rsi = SRC_ADDR;
        regs.rdi = near_end_2;
        regs.rcx = 4;
        regs.rflags = 0x2 | 0x895; // distinct flags with ZF=0, CF=1, OF=1, SF=1
        vcpu.set_regs(&regs).unwrap();
    };

    let (mut direct_c, dmem_c) = make_vcpu_mem(&cmps_code);
    init_cmps(&mut direct_c, &dmem_c);
    let _ = direct_c.step(); // inc r8
    assert!(direct_c.step().is_err());
    let expected_c = direct_c.get_regs().unwrap();

    let (mut jit_c, jmem_c) = make_vcpu_mem(&cmps_code);
    jit_c.set_jit_strict_host(true);
    init_cmps(&mut jit_c, &jmem_c);
    assert!(jit_c.jit_try_block().expect("mid-REP CMPSB deopt"));
    let deopt_c = jit_c.get_regs().unwrap();
    assert_eq!(deopt_c.rip, cmps_pc);
    assert_eq!(
        deopt_c.rflags,
        0x2 | 0x895,
        "mid-REP CMPSB fault must preserve entry RFLAGS"
    );
    assert!(jit_c.step().is_err());
    assert_core_regs_equal(
        &jit_c.get_regs().unwrap(),
        &expected_c,
        "mid-REP CMPSB fault",
    );
}

#[test]
fn jit_string_smc_store_to_code_page_deopts_cleanly() {
    // REP STOSB targeting an address on the code page (LOAD_ADDR + 0x40) must
    // deopt safely before overwriting code memory and match direct interpreter.
    let mut code = vec![0x49, 0xFF, 0xC0]; // inc r8 (3 B)
    let stos_pc = LOAD_ADDR + code.len() as u64;
    code.extend_from_slice(&[0xF3, 0xAA]); // rep stosb
    code.extend_from_slice(&[0x49, 0xFF, 0xC1]); // inc r9
    code.push(0xF4); // hlt

    let init = |vcpu: &mut rax::isa::x86_64::X86_64Vcpu| {
        let mut regs = vcpu.get_regs().unwrap();
        regs.rax = 0x90;
        regs.rcx = 4;
        regs.rdi = LOAD_ADDR + 0x40;
        regs.r8 = 10;
        regs.r9 = 20;
        vcpu.set_regs(&regs).unwrap();
    };

    let (mut direct, dmem) = make_vcpu_mem(&code);
    init(&mut direct);
    run_interp(&mut direct);
    let expected = direct.get_regs().unwrap();

    let (mut jit, jmem) = make_vcpu_mem(&code);
    jit.set_jit_strict_host(true);
    init(&mut jit);
    assert!(jit.jit_try_block().expect("SMC REP STOSB"));
    assert_eq!(
        jit.get_regs().unwrap().rip,
        stos_pc,
        "REP STOSB targeting code page must deopt at the string instruction"
    );
    run_interp(&mut jit);
    let actual = jit.get_regs().unwrap();
    assert_core_regs_equal(&actual, &expected, "SMC REP STOSB");

    let mut dbytes = [0u8; 4];
    let mut jbytes = [0u8; 4];
    dmem.read_slice(&mut dbytes, GuestAddress(LOAD_ADDR + 0x40))
        .unwrap();
    jmem.read_slice(&mut jbytes, GuestAddress(LOAD_ADDR + 0x40))
        .unwrap();
    assert_eq!(jbytes, dbytes);
    assert_eq!(jbytes, [0x90; 4]);
}

#[test]
fn jit_x87_all_eight_transcendentals_execute_natively_and_match_direct() {
    // Each case loads operand(s) from [rsi] / [rsi+8], executes one x87
    // transcendental opcode, stores ST(0) (and ST(1) for two-output ops) to
    // [rdi] / [rdi+8], and halts.
    struct Case {
        name: &'static str,
        opcode: u8,
        inputs: &'static [f64],
        outputs: usize,
    }

    let cases = [
        Case {
            name: "F2XM1",
            opcode: 0xF0,
            inputs: &[0.5],
            outputs: 1,
        },
        Case {
            name: "FYL2X",
            opcode: 0xF1,
            inputs: &[3.0, 8.0], // ST(1)=y=3.0, ST(0)=x=8.0 -> 3*log2(8)=9
            outputs: 1,
        },
        Case {
            name: "FPTAN",
            opcode: 0xF2,
            inputs: &[0.75],
            outputs: 2, // ST(0)=1.0, ST(1)=tan(0.75)
        },
        Case {
            name: "FPATAN",
            opcode: 0xF3,
            inputs: &[1.0, 1.0], // ST(1)=y=1, ST(0)=x=1 -> pi/4
            outputs: 1,
        },
        Case {
            name: "FYL2XP1",
            opcode: 0xF9,
            inputs: &[2.0, 0.25], // 2*log2(1.25)
            outputs: 1,
        },
        Case {
            name: "FSINCOS",
            opcode: 0xFB,
            inputs: &[0.5],
            outputs: 2, // ST(0)=cos(0.5), ST(1)=sin(0.5)
        },
        Case {
            name: "FSIN",
            opcode: 0xFE,
            inputs: &[0.5],
            outputs: 1,
        },
        Case {
            name: "FCOS",
            opcode: 0xFF,
            inputs: &[0.5],
            outputs: 1,
        },
    ];

    for case in &cases {
        let mut code = vec![0xDB, 0xE3]; // fninit
        for idx in 0..case.inputs.len() {
            // fld qword ptr [rsi + idx*8] -> DD 46 <disp8>
            code.extend_from_slice(&[0xDD, 0x46, (idx * 8) as u8]);
        }
        code.extend_from_slice(&[0xD9, case.opcode]);
        for idx in 0..case.outputs {
            // fstp qword ptr [rdi + idx*8] -> DD 5F <disp8>
            code.extend_from_slice(&[0xDD, 0x5F, (idx * 8) as u8]);
        }
        let hlt_pc = LOAD_ADDR + code.len() as u64;
        code.push(0xF4);

        let init = |vcpu: &mut rax::isa::x86_64::X86_64Vcpu, mem: &vm_memory::GuestMemoryMmap| {
            for (idx, val) in case.inputs.iter().enumerate() {
                mem.write_slice(
                    &val.to_le_bytes(),
                    GuestAddress(SRC_ADDR + (idx * 8) as u64),
                )
                .unwrap();
            }
            for idx in 0..case.outputs {
                mem.write_slice(&[0u8; 8], GuestAddress(DST_ADDR + (idx * 8) as u64))
                    .unwrap();
            }
            let mut regs = vcpu.get_regs().unwrap();
            regs.rsi = SRC_ADDR;
            regs.rdi = DST_ADDR;
            vcpu.set_regs(&regs).unwrap();
        };

        let (mut direct, dmem) = make_vcpu_mem(&code);
        init(&mut direct, &dmem);
        run_interp(&mut direct);
        let expected = direct.get_regs().unwrap();

        let (mut jit, jmem) = make_vcpu_mem(&code);
        jit.set_jit_strict_host(true);
        init(&mut jit, &jmem);
        assert!(
            jit.jit_try_block().expect(case.name),
            "{}: x87 transcendental must execute natively in strict-host JIT",
            case.name
        );
        assert_eq!(
            jit.get_regs().unwrap().rip,
            hlt_pc,
            "{}: JIT must retire full x87 block up to HLT",
            case.name
        );
        run_interp(&mut jit);
        let actual = jit.get_regs().unwrap();
        assert_core_regs_equal(&actual, &expected, case.name);

        let mut dbuf = vec![0u8; case.outputs * 8];
        let mut jbuf = vec![0u8; case.outputs * 8];
        dmem.read_slice(&mut dbuf, GuestAddress(DST_ADDR)).unwrap();
        jmem.read_slice(&mut jbuf, GuestAddress(DST_ADDR)).unwrap();
        assert_eq!(jbuf, dbuf, "{}: x87 output bits mismatch", case.name);
        assert_ne!(
            jbuf,
            vec![0u8; case.outputs * 8],
            "{}: non-zero output",
            case.name
        );
    }
}

#[test]
fn jit_movdir64b_legacy_and_apx_execute_natively_and_preserve_fault_precision() {
    // 1) Legacy `movdir64b rcx, [rsi]` (`66 0F 38 F8 0E`) + APX `movdir64b r16, [r17]`
    //    (`62 EC 7D 08 F8 01`), both executed with strict-host JIT (no AVX-512 needed!).
    for (name, insn, apx) in [
        (
            "legacy MOVDIR64B rcx, [rsi]",
            &[0x66, 0x0F, 0x38, 0xF8, 0x0E][..],
            false,
        ),
        (
            "addr32 legacy MOVDIR64B ecx, [esi]",
            &[0x67, 0x66, 0x0F, 0x38, 0xF8, 0x0E][..],
            false,
        ),
        (
            "APX MOVDIR64B r16, [r17]",
            &[0x62, 0xEC, 0x7D, 0x08, 0xF8, 0x01][..],
            true,
        ),
    ] {
        let mut code = vec![0x49, 0xFF, 0xC0]; // inc r8
        code.extend_from_slice(insn);
        code.extend_from_slice(&[0x49, 0xFF, 0xC1]); // inc r9
        let hlt_pc = LOAD_ADDR + code.len() as u64;
        code.push(0xF4);

        let init = |vcpu: &mut rax::isa::x86_64::X86_64Vcpu, mem: &vm_memory::GuestMemoryMmap| {
            vcpu.set_apx_enabled(apx);
            for i in 0..64u64 {
                mem.write_obj(0xA0u8 ^ (i as u8), GuestAddress(SRC_ADDR + i))
                    .unwrap();
                mem.write_obj(0x00u8, GuestAddress(DST_ADDR + i)).unwrap();
            }
            let mut regs = vcpu.get_regs().unwrap();
            regs.rcx = DST_ADDR;
            regs.rsi = SRC_ADDR;
            regs.r16 = DST_ADDR;
            regs.r17 = SRC_ADDR;
            regs.r8 = 5;
            regs.r9 = 9;
            vcpu.set_regs(&regs).unwrap();
        };

        let (mut direct, dmem) = make_vcpu_mem(&code);
        init(&mut direct, &dmem);
        run_interp(&mut direct);
        let expected = direct.get_regs().unwrap();

        let (mut jit, jmem) = make_vcpu_mem(&code);
        jit.set_jit_strict_host(true);
        init(&mut jit, &jmem);
        assert!(
            jit.jit_try_block().expect(name),
            "{name}: MOVDIR64B must execute natively in strict-host JIT without AVX-512"
        );
        assert_eq!(
            jit.get_regs().unwrap().rip,
            hlt_pc,
            "{name}: must reach HLT"
        );
        run_interp(&mut jit);
        assert_core_regs_equal(&jit.get_regs().unwrap(), &expected, name);

        let mut dbuf = [0u8; 64];
        let mut jbuf = [0u8; 64];
        dmem.read_slice(&mut dbuf, GuestAddress(DST_ADDR)).unwrap();
        jmem.read_slice(&mut jbuf, GuestAddress(DST_ADDR)).unwrap();
        assert_eq!(jbuf, dbuf, "{name}: 64-byte payload mismatch");
    }

    // 2) Misaligned destination (DST_ADDR + 1) must deopt before touching memory
    //    and deliver #GP(0) (vector 13) at the exact MOVDIR64B PC.
    let mut mis_code = vec![0x49, 0xFF, 0xC0]; // inc r8 (3 B)
    let mis_pc = LOAD_ADDR + mis_code.len() as u64;
    mis_code.extend_from_slice(&[0x66, 0x0F, 0x38, 0xF8, 0x0E]); // movdir64b rcx, [rsi]
    mis_code.push(0xF4);

    let (mut jit_mis, jmem_mis) = make_vcpu_mem(&mis_code);
    jit_mis.set_jit_strict_host(true);
    for i in 0..64u64 {
        jmem_mis
            .write_obj(0x55u8, GuestAddress(DST_ADDR + i))
            .unwrap();
    }
    let mut regs = jit_mis.get_regs().unwrap();
    regs.rcx = DST_ADDR + 1; // misaligned!
    regs.rsi = 0xFFFF_FFFF_0000_0000; // unreadable source; #GP must fire first
    regs.r8 = 10;
    jit_mis.set_regs(&regs).unwrap();
    assert!(jit_mis.jit_try_block().expect("misaligned MOVDIR64B"));
    let at_mis = jit_mis.get_regs().unwrap();
    assert_eq!(at_mis.rip, mis_pc);
    assert_eq!(at_mis.r8, 11);
    let err = jit_mis.step().expect_err("misaligned MOVDIR64B must #GP");
    assert!(
        format!("{err:?}").contains("IDT entry 13 not present"),
        "expected #GP(0) (vector 13), got {err:?}"
    );
    let mut untouched = [0u8; 64];
    jmem_mis
        .read_slice(&mut untouched, GuestAddress(DST_ADDR))
        .unwrap();
    assert_eq!(untouched, [0x55u8; 64]);

    // 3) APX MOVDIR64B is undefined with APX disabled. The region calls the
    //    interpreter for it, which must deliver #UD (vector 6).
    let mut apx_off = vec![0x49, 0xFF, 0xC0]; // inc r8 (3 B)
    let apx_pc = LOAD_ADDR + apx_off.len() as u64;
    apx_off.extend_from_slice(&[0x62, 0xEC, 0x7D, 0x08, 0xF8, 0x01]);
    apx_off.push(0xF4);
    let (mut jit_off, _) = make_vcpu_mem(&apx_off);
    jit_off.set_apx_enabled(false);
    let mut regs = jit_off.get_regs().unwrap();
    regs.r16 = DST_ADDR;
    regs.r17 = SRC_ADDR;
    jit_off.set_regs(&regs).unwrap();
    assert!(jit_off.jit_try_block().expect("APX disabled MOVDIR64B"));
    assert_eq!(jit_off.get_regs().unwrap().rip, apx_pc);
    let err = jit_off.step().expect_err("APX disabled must #UD");
    assert!(
        format!("{err:?}").contains("IDT entry 6 not present"),
        "expected #UD (vector 6), got {err:?}"
    );
}
