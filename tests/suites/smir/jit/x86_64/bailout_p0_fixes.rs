//! Track 1 end-to-end verification tests for P0 systemic bailout fixes:
//! - APX EGPR (`R16..R31`) Group-1 ALU (`ADD/SUB/OR/ADC/SBB/AND/XOR/CMP/TEST`)
//! - APX MAP4 `0x66` NDD `ADCX`/`ADOX` direct & JIT parity
//! - State-backed `Terminator::Switch` index (`RSP`/`RBP`/`R16`)
//! - 64-bit folded `SegmentRel` displacement (`emit_add_rsi_imm` -> wrapping i64)
//! - Memory-source `X86Count` (`POPCNT`/`TZCNT`/`LZCNT`) honoring `host_scalar_caps`

use super::*;
use rax::smir::ir::flags::{FlagSet, FlagUpdate};
use rax::smir::ir::ops::{OpKind, SmirOp, X86CountKind};
use rax::smir::ir::types::{
    Address, ArchReg, BlockId, FunctionId, MemWidth, OpId, OpWidth, SignExtend, SrcOperand, VReg,
    VirtualId, X86Reg,
};
use rax::smir::ir::{SmirBlock, SmirFunction, Terminator};
use rax::smir::lower::SmirLowerer;
use rax::smir::lower::runtime::{ExecMem, GuestRegs, is_native_clobber_safe};
use rax::smir::lower::x86_64::{X86_64Lowerer, X86HostScalarCaps};

fn make_long_mode_vcpu(code: &[u8], entry: u64, rsp: u64) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let region = MmapRegion::new(MEM_SIZE as usize).unwrap();
    let guest_region = GuestRegionMmap::new(region, GuestAddress(0)).unwrap();
    let memory = Arc::new(GuestMemoryMmap::from_regions(vec![guest_region]).unwrap());
    memory.write_slice(code, GuestAddress(entry)).unwrap();

    let mut regs = Registers::default();
    regs.rip = entry;
    regs.rsp = rsp;
    regs.rflags = 0x2;

    let mut sregs = SystemRegisters::default();
    sregs.cr0 = 0x21; // PE | NE
    sregs.cr4 = 0x620; // PAE | OSFXSR | OSXMMEXCPT
    sregs.efer = 0x500; // LME | LMA
    sregs.cs.selector = 0x08;
    sregs.cs.l = true;
    sregs.cs.present = true;
    sregs.cs.s = true;
    sregs.cs.type_ = 0xB;
    sregs.ss.selector = 0x10;
    sregs.ss.present = true;
    sregs.ss.s = true;
    sregs.ss.type_ = 0x3;

    let mut vcpu = X86_64Vcpu::new(0, memory.clone());
    vcpu.set_regs(&regs).unwrap();
    vcpu.set_sregs(&sregs).unwrap();
    vcpu.set_jit_mem(true);
    vcpu.set_jit_call(true);
    (vcpu, memory)
}

fn step_direct_to_hlt(cpu: &mut X86_64Vcpu, max_steps: u64) {
    for _ in 0..max_steps {
        match cpu.step_with_faults().expect("direct step") {
            Some(VcpuExit::Hlt) => return,
            Some(other) => panic!("unexpected direct exit: {other:?}"),
            None => {}
        }
    }
    panic!("direct execution did not reach HLT within {max_steps} steps");
}

fn run_to_hlt(cpu: &mut X86_64Vcpu, hlt_end_pc: u64) {
    for _ in 0..10_000 {
        let exit = cpu.run().expect("jit run");
        assert!(matches!(exit, VcpuExit::Hlt), "unexpected exit: {exit:?}");
        if cpu.current_pc() == hlt_end_pc {
            return;
        }
    }
    panic!("JIT execution did not reach HLT end PC {hlt_end_pc:#x}");
}

#[test]
fn apx_egpr_group1_alu_cmp_test_compile_and_match_direct_natively() {
    // Loop executing REX2 Group-1 ALU, CMP, and TEST directly on R16/R17/R18:
    //   mov rcx, 80
    // loop:
    //   add r16, r17          (D5 8C 01 C8 -> wait: encode cleanly via REX2)
    // REX2 byte layout: [D5, M0|R4|X4|B4|W|R3|X3|B3]
    //   reg = R4<<4 | R3<<3 | modrm.reg
    //   rm  = B4<<4 | B3<<3 | modrm.rm
    // R16: bit4=1, bit3=0, low3=0. R17: bit4=1, bit3=0, low3=1. R18: bit4=1, bit3=0, low3=2.
    //   add r16, r17   (01 /r: rm=r16, reg=r17 -> R4=1,B4=1,W=1 => payload=0x58, modrm=0xC8)
    //   xor r17, r18   (31 /r: rm=r17, reg=r18 -> payload=0x58, modrm=0xD1)
    //   or  r18, 0x15  (83 /1 ib: rm=r18 -> B4=1,W=1 => payload=0x18, modrm=0xCA, 0x15)
    //   and r16, 0x7FFF (81 /4 id: rm=r16 -> payload=0x18, modrm=0xE0, imm32)
    //   sub r18, r16   (29 /r: rm=r18, reg=r16 -> payload=0x58, modrm=0xC2)
    //   stc            (F9)
    //   adc r17, r16   (11 /r: rm=r17, reg=r16 -> payload=0x58, modrm=0xC1)
    //   sbb r18, 3     (83 /3 ib: rm=r18 -> payload=0x18, modrm=0xDA, 0x03)
    //   cmp r16, r17   (39 /r: rm=r16, reg=r17 -> payload=0x58, modrm=0xC8)
    //   setl al        (0F 9C C0)
    //   test r18, 0x55 (F7 /0 id: rm=r18 -> payload=0x18, modrm=0xC2, 0x55,0,0,0)
    //   setnz dl       (0F 95 C2)
    //   add rbx, rax   (48 01 C3)
    //   add rbx, rdx   (48 01 D3)
    //   dec rcx        (48 FF C9)
    //   jnz loop
    //   hlt
    let mut code = Vec::new();
    code.extend_from_slice(&[0xB9, 80, 0, 0, 0]); // mov ecx, 80
    let loop_off = code.len();
    code.extend_from_slice(&[0xD5, 0x58, 0x01, 0xC8]); // add r16, r17
    code.extend_from_slice(&[0xD5, 0x58, 0x31, 0xD1]); // xor r17, r18
    code.extend_from_slice(&[0xD5, 0x18, 0x83, 0xCA, 0x15]); // or r18, 0x15
    code.extend_from_slice(&[0xD5, 0x18, 0x81, 0xE0, 0xFF, 0x7F, 0x00, 0x00]); // and r16, 0x7FFF
    code.extend_from_slice(&[0xD5, 0x58, 0x29, 0xC2]); // sub r18, r16
    code.push(0xF9); // stc
    code.extend_from_slice(&[0xD5, 0x58, 0x11, 0xC1]); // adc r17, r16
    code.extend_from_slice(&[0xD5, 0x18, 0x83, 0xDA, 0x03]); // sbb r18, 3
    code.extend_from_slice(&[0xD5, 0x58, 0x39, 0xC8]); // cmp r16, r17
    code.extend_from_slice(&[0x0F, 0x9C, 0xC0]); // setl al
    code.extend_from_slice(&[0xD5, 0x18, 0xF7, 0xC2, 0x55, 0, 0, 0]); // test r18, 0x55
    code.extend_from_slice(&[0x0F, 0x95, 0xC2]); // setnz dl
    code.extend_from_slice(&[0x48, 0x01, 0xC3]); // add rbx, rax
    code.extend_from_slice(&[0x48, 0x01, 0xD3]); // add rbx, rdx
    code.extend_from_slice(&[0x48, 0xFF, 0xC9]); // dec rcx
    let jnz_next = code.len() + 2;
    let rel = (loop_off as isize - jnz_next as isize) as i8;
    code.extend_from_slice(&[0x75, rel as u8]); // jnz loop
    code.push(0xF4); // hlt

    let entry = 0x2000u64;
    let hlt_end = entry + code.len() as u64;

    let init_regs = |cpu: &mut X86_64Vcpu| {
        cpu.set_apx_enabled(true);
        let mut r = cpu.get_regs().unwrap();
        r.rax = 0;
        r.rbx = 0;
        r.rdx = 0;
        r.r16 = 0x1234;
        r.r17 = 0x5678;
        r.r18 = 0x9ABC;
        cpu.set_regs(&r).unwrap();
    };

    let (mut direct, _) = make_long_mode_vcpu(&code, entry, 0x8000);
    init_regs(&mut direct);
    step_direct_to_hlt(&mut direct, 10_000);

    let (mut jit, _) = make_long_mode_vcpu(&code, entry, 0x8000);
    init_regs(&mut jit);
    jit.set_jit_strict_host(true);
    run_to_hlt(&mut jit, hlt_end);

    assert!(
        jit.jit_region_count() > 0,
        "APX EGPR Group-1 loop must compile natively with strict-host (no fallback)"
    );
    let dr = direct.get_regs().unwrap();
    let jr = jit.get_regs().unwrap();
    assert_eq!(jr.r16, dr.r16);
    assert_eq!(jr.r17, dr.r17);
    assert_eq!(jr.r18, dr.r18);
    assert_eq!(jr.rbx, dr.rbx);
    assert_eq!(jr.rflags & 0x8D5, dr.rflags & 0x8D5);
}

#[test]
fn apx_map4_0x66_ndd_adcx_adox_execute_identically_in_direct_and_jit() {
    // EVEX MAP4 0x66 NDD ADCX/ADOX:
    //   P0 = 0x62
    //   P1 = R' X' B' R4 | mm=4 -> for reg=r16(10000), rm=r17(10001):
    //        R3=0->inv1, X3=0->inv1, B3=0->inv1, R4=1->inv0, mm=0100 => 0b1110_0100 = 0xE4
    //        Wait: EVEX P1 bits: [7:R3_inv, 6:X3_inv, 5:B3_inv, 4:R4_inv, 3:B4, 2:0=mm]
    //        For reg=R16(R4=1,R3=0,r=0), rm=R17(B4=1,B3=0,m=1), X4=0,X3=0:
    //        P1 = (1<<7)|(1<<6)|(1<<5)|(0<<4)|(1<<3)|4 = 0xEC
    //   P2 = [7:W, 6:3:vvvv_inv, 2:X4_inv, 1:0:pp]
    //        dst=R18(V4=1, vvvv=0010 -> inv=1101=0xD), X4=0 -> inv=1, W=1, pp=1(66=ADCX) or 2(F3=ADOX)
    //        P2(ADCX W64) = 0x80 | (0xD<<3) | 0x04 | 1 = 0xED
    //        P2(ADOX W64) = 0x80 | (0xD<<3) | 0x04 | 2 = 0xEE
    //   P3 = [7:z=0, 6:5:00, 4:ND=1, 3:V4_inv=0, 2:NF=0, 1:0:00] = 0x10
    //   opcode = 0x66, ModRM = 11 | reg=0 | rm=1 = 0xC1
    let mut code = Vec::new();
    code.extend_from_slice(&[0xB9, 70, 0, 0, 0]); // mov ecx, 70
    let loop_off = code.len();
    code.push(0xF9); // stc (CF=1)
    // adcx r18, r16, r17 (64-bit)
    code.extend_from_slice(&[0x62, 0xEC, 0xED, 0x10, 0x66, 0xC1]);
    // adox r19, r18, r16 (dst=r19: vvvv=3->inv=0xC, reg=r18(r=2,R4=1), rm=r16(m=0,B4=1), W=1, pp=2)
    // P1 = 0xEC, P2 = 0x80 | (0xC<<3) | 0x04 | 2 = 0xE6, P3 = 0x10, op = 0x66, modrm = 0xD0
    code.extend_from_slice(&[0x62, 0xEC, 0xE6, 0x10, 0x66, 0xD0]);
    // add r16, r19 (update r16 for next iteration)
    code.extend_from_slice(&[0xD5, 0x58, 0x01, 0xD8]); // add r16, r19 (reg=r19(3), rm=r16(0))
    code.extend_from_slice(&[0x48, 0xFF, 0xC9]); // dec rcx
    let rel = (loop_off as isize - (code.len() + 2) as isize) as i8;
    code.extend_from_slice(&[0x75, rel as u8]);
    code.push(0xF4); // hlt

    let entry = 0x2000u64;
    let hlt_end = entry + code.len() as u64;
    let init = |cpu: &mut X86_64Vcpu| {
        cpu.set_apx_enabled(true);
        let mut r = cpu.get_regs().unwrap();
        r.r16 = 0xFFFF_FFFF_FFFF_FF00;
        r.r17 = 0x0000_0000_0000_0123;
        r.r18 = 0;
        r.r19 = 0;
        cpu.set_regs(&r).unwrap();
    };

    let (mut direct, _) = make_long_mode_vcpu(&code, entry, 0x8000);
    init(&mut direct);
    step_direct_to_hlt(&mut direct, 10_000);

    let (mut jit, _) = make_long_mode_vcpu(&code, entry, 0x8000);
    init(&mut jit);
    run_to_hlt(&mut jit, hlt_end);

    assert!(
        jit.jit_region_count() > 0,
        "APX ADCX/ADOX loop must JIT-compile"
    );
    let dr = direct.get_regs().unwrap();
    let jr = jit.get_regs().unwrap();
    assert_eq!(jr.r16, dr.r16);
    assert_eq!(jr.r17, dr.r17);
    assert_eq!(jr.r18, dr.r18);
    assert_eq!(jr.r19, dr.r19);
    assert_eq!(jr.rflags & 0x8D5, dr.rflags & 0x8D5);
}

#[test]
fn state_backed_switch_index_dispatches_rsp_rbp_and_egpr_without_clobbering_rax_or_flags() {
    for (reg, slot_idx) in [(X86Reg::Rsp, 4usize), (X86Reg::Rbp, 5), (X86Reg::R16, 16)] {
        let mut func = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
        let mut entry = SmirBlock::new(BlockId(0), 0x1000);
        entry.set_terminator(Terminator::Switch {
            index: VReg::Arch(ArchReg::X86(reg)),
            targets: vec![BlockId(1), BlockId(2)],
            default: BlockId(3),
        });
        let make_case = |id: u32, val: i64| {
            let mut b = SmirBlock::new(BlockId(id), 0x1000 + u64::from(id) * 0x10);
            b.push_op(SmirOp::new(
                OpId(0),
                b.guest_pc,
                OpKind::Mov {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Rbx)),
                    src: SrcOperand::Imm(val),
                    width: OpWidth::W64,
                },
            ));
            b.set_terminator(Terminator::Return { values: vec![] });
            b
        };
        func.add_block(entry);
        func.add_block(make_case(1, 0x111));
        func.add_block(make_case(2, 0x222));
        func.add_block(make_case(3, 0x999));

        assert!(
            is_native_clobber_safe(&func),
            "Switch on {reg:?} must pass clobber gate"
        );
        let mut lowerer = X86_64Lowerer::new();
        let res = lowerer.lower_function(&func).expect("lower switch");
        let code = lowerer.finalize().expect("finalize switch");
        let mem = ExecMem::new(&code).expect("exec mem");

        for (case_val, expected_rbx) in [(0u64, 0x111u64), (1, 0x222), (7, 0x999)] {
            let mut gr = GuestRegs::default();
            gr.gpr[0] = 0xDEAD_BEEF_CAFE_BABE; // RAX sentinel
            gr.gpr[slot_idx] = case_val;
            gr.rflags = 0x0845; // CF | PF | ZF | OF sentinel
            mem.run(res.entry_offset, &mut gr);
            assert_eq!(gr.gpr[3], expected_rbx, "{reg:?} case {case_val}");
            assert_eq!(
                gr.gpr[0], 0xDEAD_BEEF_CAFE_BABE,
                "{reg:?} must preserve guest RAX"
            );
            assert_eq!(
                gr.rflags & 0x08D5,
                0x0845,
                "{reg:?} must preserve guest RFLAGS"
            );
        }
    }
}

#[test]
fn jit_memory_address_accepts_64bit_segment_relative_displacement() {
    // Load from FS + 0x0000_0001_0000_0040 (exceeds signed i32!) where
    // fs_base = 0xFFFF_FFFF_0000_2000 so effective address wraps to 0x2040.
    let mut func = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
    let mut b = SmirBlock::new(BlockId(0), 0x1000);
    b.push_op(SmirOp::new(
        OpId(0),
        0x1000,
        OpKind::Load {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
            addr: Address::SegmentRel {
                segment: VReg::Arch(ArchReg::X86(X86Reg::FsBase)),
                base: None,
                index: None,
                scale: 1,
                disp: 0x0000_0001_0000_0040,
            },
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        },
    ));
    b.set_terminator(Terminator::Return { values: vec![] });
    func.add_block(b);

    let mut lowerer = X86_64Lowerer::new();
    lowerer.set_mem_helpers(true);
    let res = lowerer
        .lower_function(&func)
        .expect("64-bit SegmentRel displacement must not bail");
    let code = lowerer.finalize().expect("finalize");
    let mem = ExecMem::new(&code).expect("exec mem");

    #[repr(C)]
    struct JitLoadRet {
        value: u64,
        ok: u64,
    }

    unsafe extern "C" fn load_stub(
        _ctx: *mut std::ffi::c_void,
        addr: u64,
        size: u32,
        _signed: u32,
    ) -> JitLoadRet {
        assert_eq!(size, 8);
        assert_eq!(addr, 0x2040);
        JitLoadRet {
            value: 0x1122_3344_5566_7788,
            ok: 1,
        }
    }

    let mut gr = GuestRegs::default();
    gr.fs_base = 0xFFFF_FFFF_0000_2000;
    gr.load_fn = load_stub as *const () as usize as u64;
    mem.run(res.entry_offset, &mut gr);
    assert_eq!(gr.gpr[0], 0x1122_3344_5566_7788);
}

#[test]
fn memory_source_x86_count_uses_software_path_when_host_scalar_caps_absent() {
    #[repr(C)]
    struct JitLoadRet {
        value: u64,
        ok: u64,
    }

    unsafe extern "C" fn load_val(
        ctx: *mut std::ffi::c_void,
        _addr: u64,
        _size: u32,
        _signed: u32,
    ) -> JitLoadRet {
        // SAFETY: `ctx` points to a local u64 test value.
        let value = unsafe { *(ctx as *const u64) };
        JitLoadRet { value, ok: 1 }
    }

    for (kind, width, mem_w, flags, input, expected) in [
        (
            X86CountKind::Popcnt,
            OpWidth::W64,
            MemWidth::B8,
            FlagUpdate::All,
            0xF0F0_0F0F_1234_5678u64,
            29u64,
        ),
        (
            X86CountKind::Tzcnt,
            OpWidth::W64,
            MemWidth::B8,
            FlagUpdate::Specific(FlagSet::CF.union(FlagSet::ZF)),
            0x0000_0000_0000_0000u64,
            64u64,
        ),
        (
            X86CountKind::Lzcnt,
            OpWidth::W32,
            MemWidth::B4,
            FlagUpdate::Specific(FlagSet::CF.union(FlagSet::ZF)),
            0x0010_0000u64,
            11u64,
        ),
    ] {
        let mut func = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
        let mut b = SmirBlock::new(BlockId(0), 0x1000);
        let tmp = VReg::Virtual(VirtualId(0));
        b.push_op(SmirOp::new(
            OpId(0),
            0x1000,
            OpKind::Load {
                dst: tmp,
                addr: Address::Direct(VReg::Arch(ArchReg::X86(X86Reg::Rbx))),
                width: mem_w,
                sign: SignExtend::Zero,
            },
        ));
        b.push_op(SmirOp::new(
            OpId(1),
            0x1000,
            OpKind::X86Count {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
                src: tmp,
                width,
                kind,
                flags,
            },
        ));
        b.set_terminator(Terminator::Return { values: vec![] });
        func.add_block(b);

        let mut lowerer = X86_64Lowerer::new();
        lowerer.set_mem_helpers(true);
        lowerer.set_host_scalar_caps(X86HostScalarCaps::baseline());
        let res = lowerer.lower_function(&func).expect("lower sw count");
        let code = lowerer.finalize().expect("finalize");
        // Verify hardware POPCNT/TZCNT/LZCNT opcodes (`F3 ... 0F B8 / BC / BD`) were NOT emitted.
        assert!(
            !code
                .windows(3)
                .any(|w| w[0] == 0xF3 && w[1] == 0x0F && matches!(w[2], 0xB8 | 0xBC | 0xBD)),
            "hardware count opcode leaked with caps=baseline for {kind:?}"
        );

        let mem = ExecMem::new(&code).expect("exec mem");
        let mut cell = input;
        let mut gr = GuestRegs::default();
        gr.ctx = (&mut cell as *mut u64) as usize as u64;
        gr.load_fn = load_val as *const () as usize as u64;
        mem.run(res.entry_offset, &mut gr);
        assert_eq!(gr.gpr[0], expected, "{kind:?}({input:#x})");
    }
}
