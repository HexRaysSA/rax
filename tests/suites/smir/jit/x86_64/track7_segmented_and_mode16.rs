//! Track 7 end-to-end JIT runtime tests:
//! - Non-flat segmented 32-bit protected/compatibility mode (`CS/DS/ES/SS/FS/GS`
//!   non-zero bases, SS-default `[ebp]`/`[esp]`, `LEA` segment-base exclusion,
//!   segmented `PUSH`/`POP`/`CALL`/`RET`/`LEAVE`/`REP MOVSD`/`REP STOSD`, and
//!   linear `CS.base + EIP` SMC invalidation).
//! - 16-bit Real Mode (`CR0.PE = 0`) and 16-bit Protected Mode (`CR0.PE = 1,
//!   !CS.DB`) via `X86LiftMode::Mode16`, including 16-bit ModR/M, `66h`/`67h`
//!   overrides, 16-bit `SP` wrap preserving `ESP[31:16]`, `CALL rel16`/`RET`/
//!   `RET imm16`, `PUSHA`/`POPA`, `LEAVE`, `LOOP`, indirect `JMP r/m16`, and
//!   segmented `REP MOVSW`/`REP STOSW`.
//! - Mixed 32-bit code with 16-bit stack (`CS.DB = 1, SS.DB = 0`).
//! - Code-segment cache isolation when distinct `CS.base` values execute at the
//!   exact same `IP`.

use super::*;
use rax::vm::vcpu::Segment;

const TRACK7_MEM_SIZE: usize = 0x80000; // 512 KiB

fn make_segment(selector: u16, base: u64, limit: u32, code: bool, db: bool) -> Segment {
    Segment {
        base,
        limit,
        selector,
        type_: if code { 0xB } else { 0x3 },
        present: true,
        dpl: 0,
        db,
        s: true,
        l: false,
        g: limit > 0xFFFFF,
        avl: false,
        unusable: false,
    }
}

fn new_track7_memory() -> Arc<GuestMemoryMmap> {
    let region = MmapRegion::new(TRACK7_MEM_SIZE).unwrap();
    let guest_region = GuestRegionMmap::new(region, GuestAddress(0)).unwrap();
    Arc::new(GuestMemoryMmap::from_regions(vec![guest_region]).unwrap())
}

fn run_to_hlt(vcpu: &mut X86_64Vcpu, hlt_end: u64, enable_jit: bool) {
    if !enable_jit {
        loop {
            if let Some(VcpuExit::Hlt) = vcpu.step().unwrap() {
                break;
            }
        }
        assert_eq!(vcpu.current_pc(), hlt_end, "direct did not stop at HLT");
    } else {
        for _ in 0..4096 {
            let exit = vcpu.run().unwrap();
            assert!(matches!(exit, VcpuExit::Hlt), "unexpected exit: {exit:?}");
            if vcpu.current_pc() == hlt_end {
                return;
            }
        }
        panic!(
            "did not reach HLT at {hlt_end:#x} (stuck at {:#x})",
            vcpu.current_pc()
        );
    }
}

#[test]
fn track7_non_flat_mode32_segments_stack_lea_string_match_direct() {
    const CS_BASE: u64 = 0x10000;
    const DS_BASE: u64 = 0x20000;
    const ES_BASE: u64 = 0x30000;
    const SS_BASE: u64 = 0x40000;
    const FS_BASE: u64 = 0x50000;
    const GS_BASE: u64 = 0x60000;

    let mut code = Vec::new();
    // 0x0000: setup
    code.extend_from_slice(&[0xBD, 0x00, 0x08, 0x00, 0x00]); // mov ebp, 0x0800
    code.extend_from_slice(&[0xBC, 0xF0, 0x07, 0x00, 0x00]); // mov esp, 0x07F0
    code.extend_from_slice(&[0xBB, 0x00, 0x01, 0x00, 0x00]); // mov ebx, 0x0100
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
    code.extend_from_slice(&[0xB9, 80, 0, 0, 0]); // mov ecx, 80

    let loop_off = code.len();
    code.push(0x51); // push ecx (SS:[esp-4])
    code.extend_from_slice(&[0x03, 0x43, 0x04]); // add eax, [ebx + 4] (DS)
    code.extend_from_slice(&[0x03, 0x45, 0xFC]); // add eax, [ebp - 4] (SS)
    code.extend_from_slice(&[0x26, 0x03, 0x03]); // add eax, es:[ebx] (ES)
    code.extend_from_slice(&[0x2E, 0x03, 0x05, 0xF0, 0x00, 0x00, 0x00]); // add eax, cs:[0x00F0]
    code.extend_from_slice(&[0x64, 0x03, 0x05, 0x10, 0x00, 0x00, 0x00]); // add eax, fs:[0x0010]
    code.extend_from_slice(&[0x65, 0x03, 0x05, 0x14, 0x00, 0x00, 0x00]); // add eax, gs:[0x0014]
    code.extend_from_slice(&[0x8D, 0x54, 0x5D, 0x10]); // lea edx, [ebp + ebx*2 + 0x10] (no seg base!)
    code.extend_from_slice(&[0xA3, 0x80, 0x01, 0x00, 0x00]); // mov [0x0180], eax (moffs32 -> DS)
    code.extend_from_slice(&[0xBE, 0x00, 0x02, 0x00, 0x00]); // mov esi, 0x0200
    code.extend_from_slice(&[0xBF, 0x00, 0x03, 0x00, 0x00]); // mov edi, 0x0300
    code.extend_from_slice(&[0xB9, 0x04, 0x00, 0x00, 0x00]); // mov ecx, 4
    code.extend_from_slice(&[0xF3, 0xA5]); // rep movsd (DS:[esi] -> ES:[edi])
    code.extend_from_slice(&[0xBF, 0x40, 0x03, 0x00, 0x00]); // mov edi, 0x0340
    code.extend_from_slice(&[0xB9, 0x03, 0x00, 0x00, 0x00]); // mov ecx, 3
    code.extend_from_slice(&[0xF3, 0xAB]); // rep stosd (EAX -> ES:[edi])
    let call_off = code.len();
    let helper_off: usize = 0xB0;
    let call_rel = (helper_off as i32) - ((call_off + 5) as i32);
    code.push(0xE8);
    code.extend_from_slice(&call_rel.to_le_bytes());
    code.push(0x59); // pop ecx
    code.push(0x49); // dec ecx
    let jnz_off = code.len();
    let jnz_rel = (loop_off as i8) - ((jnz_off + 2) as i8);
    code.extend_from_slice(&[0x75, jnz_rel as u8]);
    code.push(0xF4); // hlt
    let hlt_end = code.len() as u64;

    assert!(code.len() <= helper_off);
    code.resize(0x100, 0x90);
    // Helper @ CS:0x00B0: push ebp; mov ebp, esp; add eax, 3; leave; ret
    code[helper_off..helper_off + 8]
        .copy_from_slice(&[0x55, 0x89, 0xE5, 0x83, 0xC0, 0x03, 0xC9, 0xC3]);
    // CS:[0x00F0] constant
    code[0xF0..0xF4].copy_from_slice(&7u32.to_le_bytes());

    let run_one = |enable_jit: bool| {
        let memory = new_track7_memory();
        memory.write_slice(&code, GuestAddress(CS_BASE)).unwrap();
        memory
            .write_slice(
                &0x1111_0001u32.to_le_bytes(),
                GuestAddress(DS_BASE + 0x0104),
            )
            .unwrap();
        memory
            .write_slice(
                &0x2222_0002u32.to_le_bytes(),
                GuestAddress(SS_BASE + 0x07FC),
            )
            .unwrap();
        memory
            .write_slice(&5u32.to_le_bytes(), GuestAddress(ES_BASE + 0x0100))
            .unwrap();
        memory
            .write_slice(&13u32.to_le_bytes(), GuestAddress(FS_BASE + 0x0010))
            .unwrap();
        memory
            .write_slice(&19u32.to_le_bytes(), GuestAddress(GS_BASE + 0x0014))
            .unwrap();
        for (i, v) in [0xAA01u32, 0xBB02, 0xCC03, 0xDD04].into_iter().enumerate() {
            memory
                .write_slice(
                    &v.to_le_bytes(),
                    GuestAddress(DS_BASE + 0x0200 + (i as u64) * 4),
                )
                .unwrap();
        }

        let mut regs = Registers::default();
        regs.rip = 0;
        regs.rflags = 0x2;

        let mut sregs = SystemRegisters::default();
        sregs.cr0 = 0x21; // PE | NE
        sregs.cr4 = 0x620;
        sregs.efer = 0; // pure 32-bit protected mode with non-flat segments
        sregs.cs = make_segment(0x08, CS_BASE, 0xFFFF_FFFF, true, true);
        sregs.ds = make_segment(0x10, DS_BASE, 0xFFFF_FFFF, false, true);
        sregs.es = make_segment(0x18, ES_BASE, 0xFFFF_FFFF, false, true);
        sregs.ss = make_segment(0x20, SS_BASE, 0xFFFF_FFFF, false, true);
        sregs.fs = make_segment(0x28, FS_BASE, 0xFFFF_FFFF, false, true);
        sregs.gs = make_segment(0x30, GS_BASE, 0xFFFF_FFFF, false, true);

        let mut vcpu = X86_64Vcpu::new(0, memory.clone());
        vcpu.set_regs(&regs).unwrap();
        vcpu.set_sregs(&sregs).unwrap();
        vcpu.set_jit_mem(true);
        vcpu.set_jit_call(true);

        run_to_hlt(&mut vcpu, hlt_end, enable_jit);
        if enable_jit {
            assert!(
                vcpu.jit_region_count() > 0,
                "expected non-flat Mode32 hot loop to compile natively"
            );
        }

        let mut ds_slot = [0u8; 4];
        memory
            .read_slice(&mut ds_slot, GuestAddress(DS_BASE + 0x0180))
            .unwrap();
        let mut es_movs = [0u8; 16];
        memory
            .read_slice(&mut es_movs, GuestAddress(ES_BASE + 0x0300))
            .unwrap();
        let mut es_stos = [0u8; 12];
        memory
            .read_slice(&mut es_stos, GuestAddress(ES_BASE + 0x0340))
            .unwrap();
        (
            vcpu.get_regs().unwrap(),
            u32::from_le_bytes(ds_slot),
            es_movs,
            es_stos,
            vcpu.instruction_count(),
        )
    };

    let (d_regs, d_ds, d_movs, d_stos, d_insns) = run_one(false);
    let (j_regs, j_ds, j_movs, j_stos, j_insns) = run_one(true);

    assert_eq!(j_regs.rax, d_regs.rax, "EAX mismatch");
    assert_eq!(j_regs.rcx, d_regs.rcx, "ECX mismatch");
    assert_eq!(j_regs.rdx, 0x0A10, "LEA must ignore SS.base");
    assert_eq!(j_regs.rdx, d_regs.rdx, "EDX mismatch");
    assert_eq!(j_regs.rsp, d_regs.rsp, "ESP mismatch");
    assert_eq!(j_regs.rbp, d_regs.rbp, "EBP mismatch");
    assert_eq!(j_regs.rip, d_regs.rip, "EIP mismatch");
    assert_eq!(j_regs.rflags, d_regs.rflags, "EFLAGS mismatch");
    assert_eq!(j_ds, d_ds, "DS moffs write mismatch");
    assert_eq!(j_movs, d_movs, "ES REP MOVSD mismatch");
    assert_eq!(j_stos, d_stos, "ES REP STOSD mismatch");
    assert_eq!(j_insns, d_insns, "retired instruction count mismatch");
}

#[test]
fn track7_non_flat_mode32_smc_invalidates_cs_base_linear_page() {
    const CS_BASE: u64 = 0x10000;

    // Loop at CS:0x0000 (linear 0x10000), DS aliased to CS_BASE:
    //   xor eax, eax              (31 C0)
    //   mov ecx, 80               (B9 50 00 00 00)
    // loop:
    //   add eax, 1                (83 C0 01)  <-- imm8 patched to 5 when ecx == 20!
    //   cmp ecx, 20               (83 F9 14)
    //   jne skip                  (75 07)
    //   mov byte ptr [patch], 5   (C6 05 <disp32> 05)
    // skip:
    //   dec ecx                   (49)
    //   jnz loop                  (75 rel8)
    //   hlt                       (F4)
    let mut code = Vec::new();
    code.extend_from_slice(&[0x31, 0xC0]);
    code.extend_from_slice(&[0xB9, 80, 0, 0, 0]);
    let loop_off = code.len();
    let patch_imm_off = (loop_off + 2) as u32;
    code.extend_from_slice(&[0x83, 0xC0, 0x01]);
    code.extend_from_slice(&[0x83, 0xF9, 20]);
    code.extend_from_slice(&[0x75, 0x07]);
    code.extend_from_slice(&[0xC6, 0x05]);
    code.extend_from_slice(&patch_imm_off.to_le_bytes());
    code.push(0x05);
    code.push(0x49);
    let jnz_off = code.len();
    let jnz_rel = (loop_off as i8) - ((jnz_off + 2) as i8);
    code.extend_from_slice(&[0x75, jnz_rel as u8]);
    code.push(0xF4);
    let hlt_end = code.len() as u64;

    let run_one = |enable_jit: bool| {
        let memory = new_track7_memory();
        memory.write_slice(&code, GuestAddress(CS_BASE)).unwrap();

        let mut regs = Registers::default();
        regs.rip = 0;
        regs.rflags = 0x2;

        let mut sregs = SystemRegisters::default();
        sregs.cr0 = 0x21;
        sregs.cs = make_segment(0x08, CS_BASE, 0xFFFF_FFFF, true, true);
        sregs.ds = make_segment(0x10, CS_BASE, 0xFFFF_FFFF, false, true);
        sregs.es = make_segment(0x10, CS_BASE, 0xFFFF_FFFF, false, true);
        sregs.ss = make_segment(0x18, 0x20000, 0xFFFF_FFFF, false, true);

        let mut vcpu = X86_64Vcpu::new(0, memory.clone());
        vcpu.set_regs(&regs).unwrap();
        vcpu.set_sregs(&sregs).unwrap();
        vcpu.set_jit_mem(true);
        run_to_hlt(&mut vcpu, hlt_end, enable_jit);
        (vcpu.get_regs().unwrap(), vcpu.instruction_count())
    };

    let (d_regs, d_insns) = run_one(false);
    let (j_regs, j_insns) = run_one(true);
    // 61 iterations add 1 (ecx=80..=20), 19 iterations add 5 (ecx=19..=1) => 61 + 95 = 156.
    assert_eq!(d_regs.rax, 156);
    assert_eq!(j_regs.rax, d_regs.rax, "SMC across CS.base missed patch");
    assert_eq!(j_insns, d_insns, "retired instruction count mismatch");
}

#[test]
fn track7_real_mode16_modrm16_stack16_wrap_call_ret_string_match_direct() {
    const CS_SEG: u16 = 0x1000;
    const DS_SEG: u16 = 0x2000;
    const SS_SEG: u16 = 0x3000;
    const ES_SEG: u16 = 0x4000;
    const CS_BASE: u64 = (CS_SEG as u64) << 4;
    const DS_BASE: u64 = (DS_SEG as u64) << 4;
    const SS_BASE: u64 = (SS_SEG as u64) << 4;
    const ES_BASE: u64 = (ES_SEG as u64) << 4;

    // 16-bit Real Mode program @ CS:0x0000 (linear 0x10000):
    //   ESP starts at 0xDEAD_0004 (SS.DB = 0) so nested PUSH + CALL rel16 wraps
    //   16-bit SP across 0x0000 -> 0xFFFE -> 0xFFFC while preserving ESP[31:16] = 0xDEAD!
    let mut code = Vec::new();
    // Setup (16-bit operand size by default):
    code.extend_from_slice(&[0x31, 0xC0]); // xor ax, ax
    code.extend_from_slice(&[0x66, 0x31, 0xD2]); // xor edx, edx (66h -> 32-bit!)
    code.extend_from_slice(&[0xBB, 0x00, 0x01]); // mov bx, 0x0100
    code.extend_from_slice(&[0xBD, 0x00, 0x04]); // mov bp, 0x0400
    code.extend_from_slice(&[0xB9, 200, 0x00]); // mov cx, 200 (promotes both loop body and call-return site)

    let loop_off = code.len();
    code.push(0x50); // push ax (SP: 0x0004 -> 0x0002)
    code.push(0x53); // push bx (SP: 0x0002 -> 0x0000)
    code.push(0x51); // push cx (SP: 0x0000 -> 0xFFFE! wraps mod 2^16)
    code.extend_from_slice(&[0xBE, 0x10, 0x00]); // mov si, 0x0010
    code.extend_from_slice(&[0xBF, 0x20, 0x00]); // mov di, 0x0020
    code.extend_from_slice(&[0x03, 0x00]); // add ax, [bx + si] (16-bit ModR/M -> DS:0x0110)
    code.extend_from_slice(&[0x03, 0x43, 0x04]); // add ax, [bp + di + 4] (16-bit ModR/M -> SS:0x0424)
    code.extend_from_slice(&[0x03, 0x06, 0x30, 0x01]); // add ax, [0x0130] (16-bit disp16 -> DS:0x0130)
    code.extend_from_slice(&[0x26, 0x03, 0x07]); // add ax, es:[bx] (ES:0x0100)
    code.extend_from_slice(&[0x66, 0x81, 0xC2, 0x03, 0x00, 0x01, 0x00]); // add edx, 0x0001_0003 (66h)
    code.extend_from_slice(&[0x67, 0x03, 0x43, 0x08]); // add ax, [ebx + 8] (67h 32-bit addr -> DS:0x0108)
    code.extend_from_slice(&[0x8D, 0x73, 0x06]); // lea si, [bp + di + 6] (ignores SS.base -> 0x0426)
    code.extend_from_slice(&[0x01, 0xF0]); // add ax, si
    code.extend_from_slice(&[0xA3, 0x50, 0x01]); // mov [0x0150], ax (moffs16 -> DS:0x0150)

    // String ops in Real Mode (16-bit addr/op width): DS:[SI] -> ES:[DI]
    code.extend_from_slice(&[0xBE, 0x00, 0x02]); // mov si, 0x0200
    code.extend_from_slice(&[0xBF, 0x00, 0x03]); // mov di, 0x0300
    code.extend_from_slice(&[0xB9, 0x04, 0x00]); // mov cx, 4
    code.extend_from_slice(&[0xF3, 0xA5]); // rep movsw
    code.extend_from_slice(&[0xBF, 0x20, 0x03]); // mov di, 0x0320
    code.extend_from_slice(&[0xB9, 0x03, 0x00]); // mov cx, 3
    code.extend_from_slice(&[0xF3, 0xAB]); // rep stosw

    // 16-bit CALL rel16 + RET imm16 (push 1 word arg, call callee, callee does `ret 2`)
    code.push(0x53); // push bx (arg)
    let call_off = code.len();
    let helper_off: usize = 0x90;
    let call_rel = (helper_off as i16) - ((call_off + 3) as i16);
    code.push(0xE8);
    code.extend_from_slice(&call_rel.to_le_bytes());

    code.push(0x59); // pop cx (SP: 0xFFFE -> 0x0000!)
    code.push(0x5B); // pop bx (SP: 0x0000 -> 0x0002)
    code.push(0x5F); // pop di (SP: 0x0002 -> 0x0004)
    code.push(0x40); // inc ax (16-bit single-byte INC)
    code.push(0x49); // dec cx (16-bit single-byte DEC)
    let jnz_off = code.len();
    let jnz_rel = (loop_off as i8) - ((jnz_off + 2) as i8);
    code.extend_from_slice(&[0x75, jnz_rel as u8]);
    code.push(0xF4); // hlt
    let hlt_end = code.len() as u64;

    assert!(code.len() <= helper_off);
    code.resize(0xB0, 0x90);
    // Helper @ CS:0x0090: add ax, 5 (05 05 00); ret 2 (C2 02 00)
    code[helper_off..helper_off + 6].copy_from_slice(&[0x05, 0x05, 0x00, 0xC2, 0x02, 0x00]);

    let run_one = |enable_jit: bool| {
        let memory = new_track7_memory();
        memory.write_slice(&code, GuestAddress(CS_BASE)).unwrap();
        memory
            .write_slice(&0x0011u16.to_le_bytes(), GuestAddress(DS_BASE + 0x0110))
            .unwrap();
        memory
            .write_slice(&0x0022u16.to_le_bytes(), GuestAddress(SS_BASE + 0x0424))
            .unwrap();
        memory
            .write_slice(&0x0033u16.to_le_bytes(), GuestAddress(DS_BASE + 0x0130))
            .unwrap();
        memory
            .write_slice(&0x0044u16.to_le_bytes(), GuestAddress(ES_BASE + 0x0100))
            .unwrap();
        memory
            .write_slice(&0x0055u16.to_le_bytes(), GuestAddress(DS_BASE + 0x0108))
            .unwrap();
        for (i, v) in [0x1122u16, 0x3344, 0x5566, 0x7788].into_iter().enumerate() {
            memory
                .write_slice(
                    &v.to_le_bytes(),
                    GuestAddress(DS_BASE + 0x0200 + (i as u64) * 2),
                )
                .unwrap();
        }

        let mut regs = Registers::default();
        regs.rip = 0;
        regs.rsp = 0xDEAD_0004;
        regs.rflags = 0x2;

        let mut sregs = SystemRegisters::default();
        sregs.cr0 = 0x10; // Real Mode (PE = 0)
        sregs.cs = make_segment(CS_SEG, CS_BASE, 0xFFFF, true, false);
        sregs.ds = make_segment(DS_SEG, DS_BASE, 0xFFFF, false, false);
        sregs.ss = make_segment(SS_SEG, SS_BASE, 0xFFFF, false, false);
        sregs.es = make_segment(ES_SEG, ES_BASE, 0xFFFF, false, false);

        let mut vcpu = X86_64Vcpu::new(0, memory.clone());
        vcpu.set_regs(&regs).unwrap();
        vcpu.set_sregs(&sregs).unwrap();
        vcpu.set_jit_mem(true);
        vcpu.set_jit_call(true);

        run_to_hlt(&mut vcpu, hlt_end, enable_jit);
        if enable_jit {
            assert!(
                vcpu.jit_region_count() >= 2,
                "expected both Real Mode loop body and call-return site to compile natively (got {})",
                vcpu.jit_region_count()
            );
        }

        let mut ds_word = [0u8; 2];
        memory
            .read_slice(&mut ds_word, GuestAddress(DS_BASE + 0x0150))
            .unwrap();
        let mut es_movs = [0u8; 8];
        memory
            .read_slice(&mut es_movs, GuestAddress(ES_BASE + 0x0300))
            .unwrap();
        let mut es_stos = [0u8; 6];
        memory
            .read_slice(&mut es_stos, GuestAddress(ES_BASE + 0x0320))
            .unwrap();
        (
            vcpu.get_regs().unwrap(),
            u16::from_le_bytes(ds_word),
            es_movs,
            es_stos,
            vcpu.instruction_count(),
        )
    };

    let (d_regs, d_ds, d_movs, d_stos, d_insns) = run_one(false);
    let (j_regs, j_ds, j_movs, j_stos, j_insns) = run_one(true);

    assert_eq!(
        j_regs.rsp, 0xDEAD_0004,
        "16-bit SP wrap must preserve ESP[31:16]"
    );
    assert_eq!(j_regs.rax, d_regs.rax, "AX mismatch");
    assert_eq!(j_regs.rbx, d_regs.rbx, "BX mismatch");
    assert_eq!(j_regs.rcx, d_regs.rcx, "CX mismatch");
    assert_eq!(j_regs.rdx, d_regs.rdx, "66h EDX mismatch");
    assert_eq!(j_regs.rsp, d_regs.rsp, "ESP mismatch");
    assert_eq!(j_regs.rbp, d_regs.rbp, "BP mismatch");
    assert_eq!(j_regs.rsi, d_regs.rsi, "SI mismatch");
    assert_eq!(j_regs.rdi, d_regs.rdi, "DI mismatch");
    assert_eq!(j_regs.rip, d_regs.rip, "IP mismatch");
    assert_eq!(j_regs.rflags, d_regs.rflags, "FLAGS mismatch");
    assert_eq!(j_ds, d_ds, "DS moffs16 mismatch");
    assert_eq!(j_movs, d_movs, "ES REP MOVSW mismatch");
    assert_eq!(j_stos, d_stos, "ES REP STOSW mismatch");
    assert_eq!(j_insns, d_insns, "retired instruction count mismatch");
}

#[test]
fn track7_protected_mode16_and_mixed_cs32_ss16_match_direct() {
    // Part A: 16-bit Protected Mode (CR0.PE=1, !CS.L, !CS.DB, !SS.DB) with
    // PUSHA/POPA, LEAVE, LOOP, and indirect JMP r/m16.
    {
        const CS_BASE: u64 = 0x10000;
        const DS_BASE: u64 = 0x20000;
        const SS_BASE: u64 = 0x30000;

        let mut code = Vec::new();
        code.extend_from_slice(&[0x31, 0xC0]); // xor ax, ax
        code.extend_from_slice(&[0xB9, 70, 0x00]); // mov cx, 70
        let loop_off = code.len();
        code.push(0x60); // pusha (16-bit, SS:[SP])
        code.extend_from_slice(&[0x05, 0x03, 0x00]); // add ax, 3
        code.push(0x61); // popa (restores ax, cx, etc.)
        code.extend_from_slice(&[0x05, 0x02, 0x00]); // add ax, 2
        // Frame with LEAVE: push bp; mov bp, sp; add ax, 1; leave
        code.extend_from_slice(&[0x55, 0x89, 0xE5, 0x05, 0x01, 0x00, 0xC9]);
        // Indirect JMP [0x0100] -> cont_off
        let jmp_mem_patch_target = 0x0100u16;
        code.extend_from_slice(&[0xFF, 0x26]);
        code.extend_from_slice(&jmp_mem_patch_target.to_le_bytes());
        let cont_off = code.len() as u16;
        // Indirect JMP dx -> after_dx
        let mov_dx_imm_pos = code.len() + 1;
        code.extend_from_slice(&[0xBA, 0x00, 0x00]); // mov dx, after_dx
        code.extend_from_slice(&[0xFF, 0xE2]); // jmp dx
        let after_dx = code.len() as u16;
        code[mov_dx_imm_pos..mov_dx_imm_pos + 2].copy_from_slice(&after_dx.to_le_bytes());
        let loop_insn_off = code.len();
        let loop_rel = (loop_off as i8) - ((loop_insn_off + 2) as i8);
        code.extend_from_slice(&[0xE2, loop_rel as u8]); // loop loop_off
        code.push(0xF4); // hlt
        let hlt_end = code.len() as u64;

        let run_one = |enable_jit: bool| {
            let memory = new_track7_memory();
            memory.write_slice(&code, GuestAddress(CS_BASE)).unwrap();
            memory
                // FF /4 consumes only the low word of either target.
                .write_slice(
                    &(0xDEAD_0000u32 | u32::from(cont_off)).to_le_bytes(),
                    GuestAddress(DS_BASE + 0x0100),
                )
                .unwrap();

            let mut regs = Registers::default();
            regs.rip = 0;
            regs.rsp = 0xCAFE_0400;
            regs.rdx = 0xBEEF_0000;
            regs.rflags = 0x2;

            let mut sregs = SystemRegisters::default();
            sregs.cr0 = 0x21; // PE = 1
            sregs.cs = make_segment(0x08, CS_BASE, 0xFFFF, true, false);
            sregs.ds = make_segment(0x10, DS_BASE, 0xFFFF, false, false);
            sregs.ss = make_segment(0x18, SS_BASE, 0xFFFF, false, false);
            sregs.es = make_segment(0x10, DS_BASE, 0xFFFF, false, false);

            let mut vcpu = X86_64Vcpu::new(0, memory.clone());
            vcpu.set_regs(&regs).unwrap();
            vcpu.set_sregs(&sregs).unwrap();
            vcpu.set_jit_mem(true);
            run_to_hlt(&mut vcpu, hlt_end, enable_jit);
            if enable_jit {
                assert!(
                    vcpu.jit_region_count() > 0,
                    "expected 16-bit Protected Mode loop to compile natively"
                );
            }
            (vcpu.get_regs().unwrap(), vcpu.instruction_count())
        };

        let (d_regs, d_insns) = run_one(false);
        let (j_regs, j_insns) = run_one(true);
        assert_eq!(j_regs.rax, d_regs.rax, "Mode16 PM AX mismatch");
        assert_eq!(d_regs.rdx, 0xBEEF_0000 | u64::from(after_dx));
        assert_eq!(j_regs.rdx, d_regs.rdx, "Mode16 PM DX mismatch");
        assert_eq!(j_regs.rsp, 0xCAFE_0400, "Mode16 PM ESP[31:16] corrupted");
        assert_eq!(j_regs.rsp, d_regs.rsp, "Mode16 PM ESP mismatch");
        assert_eq!(j_regs.rbp, d_regs.rbp, "Mode16 PM EBP mismatch");
        assert_eq!(j_regs.rcx, d_regs.rcx, "Mode16 PM CX mismatch");
        assert_eq!(j_insns, d_insns, "Mode16 PM retired count mismatch");
    }

    // Part B: Mixed 32-bit code with 16-bit stack segment (CS.DB=1, SS.DB=0, SS.base=0x30000).
    {
        const CS_BASE: u64 = 0x10000;
        const SS_BASE: u64 = 0x30000;

        // 32-bit code pushing/popping 32-bit dwords onto a 16-bit wrapping SP:
        //   mov eax, 0x1234_5678      (B8 78 56 34 12)
        //   mov ecx, 80               (B9 50 00 00 00)
        // loop:
        //   push eax                  (50)  <- SP wraps 0x0002 -> 0xFFFE, ESP[31:16] = 0xBEEF!
        //   inc eax                   (40)
        //   pop ebx                   (5B)  <- SP wraps 0xFFFE -> 0x0002, ESP[31:16] = 0xBEEF!
        //   add edx, ebx              (01 DA)
        //   dec ecx                   (49)
        //   jnz loop                  (75 F8)
        //   hlt                       (F4)
        let code = [
            0xB8, 0x78, 0x56, 0x34, 0x12, 0xB9, 80, 0, 0, 0, 0x50, 0x40, 0x5B, 0x01, 0xDA, 0x49,
            0x75, 0xF8, 0xF4,
        ];
        let hlt_end = code.len() as u64;

        let run_one = |enable_jit: bool| {
            let memory = new_track7_memory();
            memory.write_slice(&code, GuestAddress(CS_BASE)).unwrap();

            let mut regs = Registers::default();
            regs.rip = 0;
            regs.rsp = 0xBEEF_0002;
            regs.rflags = 0x2;

            let mut sregs = SystemRegisters::default();
            sregs.cr0 = 0x21;
            sregs.cs = make_segment(0x08, CS_BASE, 0xFFFF_FFFF, true, true);
            sregs.ds = make_segment(0x10, 0x20000, 0xFFFF_FFFF, false, true);
            sregs.es = make_segment(0x10, 0x20000, 0xFFFF_FFFF, false, true);
            sregs.ss = make_segment(0x18, SS_BASE, 0xFFFF, false, false); // SS.DB = 0!

            let mut vcpu = X86_64Vcpu::new(0, memory.clone());
            vcpu.set_regs(&regs).unwrap();
            vcpu.set_sregs(&sregs).unwrap();
            vcpu.set_jit_mem(true);
            run_to_hlt(&mut vcpu, hlt_end, enable_jit);
            if enable_jit {
                assert!(
                    vcpu.jit_region_count() > 0,
                    "expected mixed CS.DB=1/SS.DB=0 loop to compile natively"
                );
            }
            (vcpu.get_regs().unwrap(), vcpu.instruction_count())
        };

        let (d_regs, d_insns) = run_one(false);
        let (j_regs, j_insns) = run_one(true);
        assert_eq!(
            j_regs.rsp, 0xBEEF_0002,
            "mixed SS.DB=0 must preserve ESP[31:16]"
        );
        assert_eq!(j_regs.rax, d_regs.rax);
        assert_eq!(j_regs.rbx, d_regs.rbx);
        assert_eq!(j_regs.rdx, d_regs.rdx);
        assert_eq!(j_insns, d_insns);
    }
}

#[test]
fn track7_distinct_cs_bases_same_ip_have_no_cache_collision() {
    const CS_A: u64 = 0x10000;
    const CS_B: u64 = 0x20000;

    // Two distinct Real Mode code segments both executing hot loops at IP=0x0000
    // and jumping between each other via architectural `JMP FAR ptr16:16` (`EA`):
    //   Seg A (0x1000:0000):
    //     0x00: add ax, 3           (05 03 00)
    //     0x03: dec cx              (49)
    //     0x04: jnz 0x00            (75 FA)
    //     0x06: dec bx              (4B)
    //     0x07: jz 0x11             (74 08)
    //     0x09: mov cx, 80          (B9 50 00)
    //     0x0C: jmp far 0x2000:0000 (EA 00 00 00 20)
    //     0x11: hlt                 (F4)
    //   Seg B (0x2000:0000):
    //     0x00: add ax, 7           (05 07 00)
    //     0x03: dec cx              (49)
    //     0x04: jnz 0x00            (75 FA)
    //     0x06: mov cx, 80          (B9 50 00)
    //     0x09: jmp far 0x1000:0000 (EA 00 00 00 10)
    let code_a = [
        0x05, 0x03, 0x00, 0x49, 0x75, 0xFA, 0x4B, 0x74, 0x08, 0xB9, 80, 0x00, 0xEA, 0x00, 0x00,
        0x00, 0x20, 0xF4,
    ];
    let code_b = [
        0x05, 0x07, 0x00, 0x49, 0x75, 0xFA, 0xB9, 80, 0x00, 0xEA, 0x00, 0x00, 0x00, 0x10,
    ];
    let hlt_end = code_a.len() as u64;

    let run_one = |enable_jit: bool| {
        let memory = new_track7_memory();
        memory.write_slice(&code_a, GuestAddress(CS_A)).unwrap();
        memory.write_slice(&code_b, GuestAddress(CS_B)).unwrap();

        let mut vcpu = X86_64Vcpu::new(0, memory.clone());
        vcpu.set_jit_mem(true);

        let mut sregs = SystemRegisters::default();
        sregs.cr0 = 0x10; // Real Mode
        sregs.cs = make_segment(0x1000, CS_A, 0xFFFF, true, false);
        sregs.ds = make_segment(0x3000, 0x30000, 0xFFFF, false, false);
        sregs.ss = make_segment(0x4000, 0x40000, 0xFFFF, false, false);
        sregs.es = make_segment(0x5000, 0x50000, 0xFFFF, false, false);
        vcpu.set_sregs(&sregs).unwrap();

        let mut regs = Registers::default();
        regs.rip = 0;
        regs.rbx = 2; // Seg A -> Seg B -> Seg A -> HLT
        regs.rcx = 80;
        regs.rflags = 0x2;
        vcpu.set_regs(&regs).unwrap();

        run_to_hlt(&mut vcpu, hlt_end, enable_jit);
        if enable_jit {
            assert_eq!(
                vcpu.jit_region_count(),
                2,
                "both CS=0x1000:0000 and CS=0x2000:0000 must stay cached simultaneously without collision"
            );
        }
        (vcpu.get_regs().unwrap(), vcpu.instruction_count())
    };

    let (d_regs, d_insns) = run_one(false);
    let (j_regs, j_insns) = run_one(true);
    // 80*3 + 80*7 + 80*3 = 1040
    assert_eq!(d_regs.rax, 1040);
    assert_eq!(j_regs.rax, d_regs.rax);
    assert_eq!(j_regs.rbx, d_regs.rbx);
    assert_eq!(j_regs.rcx, d_regs.rcx);
    assert_eq!(j_insns, d_insns);
}
