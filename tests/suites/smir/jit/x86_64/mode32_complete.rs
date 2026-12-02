//! Track 5B end-to-end native JIT runtime tests for complete flat 32-bit
//! protected / compatibility mode (`X86LiftMode::Mode32`):
//! - `67h` 16-bit addressing (`[bx+si]`, `[bp+di+disp8]`, `LEA`, `MOV moffs`, `XLAT`),
//! - `PUSHAD`/`POPAD`, `66h PUSHA`/`POPA`, BCD (`DAA`/`DAS`/`AAA`/`AAS`/`AAM`/`AAD`),
//!   `ARPL`, `BOUND` (in-bounds + `#BR` trap), `INTO` (`OF=0` + `#OF` trap),
//! - `REP MOVS/STOS/LODS/SCAS/CMPS` (32-bit default and `67h` 16-bit),
//! - `ENTER`/`LEAVE`/`PUSHFD`/`POPFD` (`W32` and `W16`),
//! - memory-indirect near `CALL dword ptr [mem]` (`FF /2`) with 4-byte target + `push32`,
//! - per-instruction fallback planning (`plan_x86_fallback_blocks`) in Mode32.

use super::*;
use rax::vm::vcpu::Segment;

fn flat32_seg(selector: u16, code: bool) -> Segment {
    Segment {
        base: 0,
        limit: 0xFFFF_FFFF,
        selector,
        type_: if code { 0xB } else { 0x3 },
        present: true,
        dpl: 0,
        db: true,
        s: true,
        l: false,
        g: true,
        avl: false,
        unusable: false,
    }
}

fn make_mode32(
    code: &[u8],
    entry: u64,
    esp: u64,
    extra_mem: &[(u64, &[u8])],
    init_regs: impl FnOnce(&mut Registers),
) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let region = MmapRegion::new(MEM_SIZE as usize).unwrap();
    let guest_region = GuestRegionMmap::new(region, GuestAddress(0)).unwrap();
    let memory = Arc::new(GuestMemoryMmap::from_regions(vec![guest_region]).unwrap());
    memory.write_slice(code, GuestAddress(entry)).unwrap();
    for &(addr, data) in extra_mem {
        memory.write_slice(data, GuestAddress(addr)).unwrap();
    }

    let mut regs = Registers::default();
    regs.rip = entry;
    regs.rsp = esp;
    regs.rflags = 0x2;
    init_regs(&mut regs);

    let mut sregs = SystemRegisters::default();
    sregs.cr0 = 0x21; // PE | NE
    sregs.cr4 = 0x620; // PAE | OSFXSR | OSXMMEXCPT
    sregs.efer = 0x500; // LME | LMA (compatibility mode)
    sregs.cs = flat32_seg(0x23, true);
    sregs.ds = flat32_seg(0x2B, false);
    sregs.es = flat32_seg(0x2B, false);
    sregs.ss = flat32_seg(0x2B, false);
    sregs.fs = flat32_seg(0x2B, false);
    sregs.gs = flat32_seg(0x2B, false);

    let mut vcpu = X86_64Vcpu::new(0, memory.clone());
    vcpu.set_regs(&regs).unwrap();
    vcpu.set_sregs(&sregs).unwrap();
    vcpu.set_jit_mem(true);
    vcpu.set_jit_call(true);
    (vcpu, memory)
}

fn run_direct_to_hlt(vcpu: &mut X86_64Vcpu, max_steps: usize) {
    for _ in 0..max_steps {
        if matches!(vcpu.step().unwrap(), Some(VcpuExit::Hlt)) {
            return;
        }
    }
    panic!("direct Mode32 vCPU did not hit HLT within {max_steps} steps");
}

fn run_jit_and_direct_parity(
    code: &[u8],
    entry: u64,
    esp: u64,
    extra_mem: &[(u64, &[u8])],
    init_regs: impl Fn(&mut Registers),
) -> (Registers, Arc<GuestMemoryMmap>, Arc<GuestMemoryMmap>, u64) {
    let (mut jit_vcpu, jit_mem) = make_mode32(code, entry, esp, extra_mem, &init_regs);
    let (mut dir_vcpu, dir_mem) = make_mode32(code, entry, esp, extra_mem, &init_regs);

    let hlt_end = entry + code.len() as u64;
    for _ in 0..64 {
        let exit = jit_vcpu.run().unwrap();
        assert!(matches!(exit, VcpuExit::Hlt), "expected Hlt, got {exit:?}");
        if jit_vcpu.get_regs().unwrap().rip == hlt_end {
            break;
        }
    }
    assert_eq!(
        jit_vcpu.get_regs().unwrap().rip,
        hlt_end,
        "JIT vCPU did not reach HLT within 64 timeslices"
    );
    let regions_compiled = jit_vcpu.jit_region_count();
    assert!(
        regions_compiled >= 1,
        "expected Mode32 program to compile natively (compiled={regions_compiled})"
    );

    run_direct_to_hlt(&mut dir_vcpu, 50_000);

    let jr = jit_vcpu.get_regs().unwrap();
    let dr = dir_vcpu.get_regs().unwrap();
    assert_eq!(jr.rax, dr.rax, "RAX mismatch");
    assert_eq!(jr.rcx, dr.rcx, "RCX mismatch");
    assert_eq!(jr.rdx, dr.rdx, "RDX mismatch");
    assert_eq!(jr.rbx, dr.rbx, "RBX mismatch");
    assert_eq!(jr.rsp, dr.rsp, "RSP mismatch");
    assert_eq!(jr.rbp, dr.rbp, "RBP mismatch");
    assert_eq!(jr.rsi, dr.rsi, "RSI mismatch");
    assert_eq!(jr.rdi, dr.rdi, "RDI mismatch");
    assert_eq!(jr.rflags & 0xCD5, dr.rflags & 0xCD5, "RFLAGS mismatch");
    assert_eq!(jr.rip, dr.rip, "RIP mismatch");
    assert_eq!(
        jit_vcpu.instruction_count(),
        dir_vcpu.instruction_count(),
        "retired instruction count mismatch"
    );
    (jr, jit_mem, dir_mem, regions_compiled as u64)
}

#[test]
fn mode32_jit_addr16_pusha_popa_bcd_arpl_bound_into_match_direct() {
    // Hot loop exercising: 67h 16-bit addressing ([bx+si] wraparound, [bp+di+4],
    // 67h LEA, 67h XLAT), PUSHAD/POPAD, 66h PUSHA/POPA, DAA/DAS/AAA/AAS/AAM/AAD,
    // ARPL, in-bounds BOUND, and OF=0 INTO.
    let mut code = Vec::new();
    // mov ecx, 80 (hot loop to trigger auto-JIT!)
    code.extend_from_slice(&[0xB9, 80, 0, 0, 0]);
    let loop_start = code.len();
    // 67 8B 00: mov eax, [bx+si] (BX=0xFFFF, SI=3 -> EA=0x0002 -> 0x11223344)
    code.extend_from_slice(&[0x67, 0x8B, 0x00]);
    // 67 03 43 04: add eax, [bp+di+4] (BP=0x40F0, DI=0x000C -> [0x4100]=0x00000005)
    code.extend_from_slice(&[0x67, 0x03, 0x43, 0x04]);
    // 67 8D 50 05: lea edx, [bx+si+5] (0x0007)
    code.extend_from_slice(&[0x67, 0x8D, 0x50, 0x05]);
    // 66 67 8D 53 04: lea dx, [bp+di+4] (DX=0x4100)
    code.extend_from_slice(&[0x66, 0x67, 0x8D, 0x53, 0x04]);
    // 60: PUSHAD; 31 C0: xor eax, eax; 61: POPAD (restores all regs!)
    code.extend_from_slice(&[0x60, 0x31, 0xC0, 0x61]);
    // 66 60: PUSHA; 66 31 ED: xor bp, bp; 66 61: POPA (restores low 16, keeps high 16 of EBP!)
    code.extend_from_slice(&[0x66, 0x60, 0x66, 0x31, 0xED, 0x66, 0x61]);
    // BCD chain on AL/AX:
    // add al, 0x29; daa; sub al, 0x15; das; aaa; aas; aam 10; aad 10
    code.extend_from_slice(&[
        0x04, 0x29, 0x27, 0x2C, 0x15, 0x2F, 0x37, 0x3F, 0xD4, 0x0A, 0xD5, 0x0A,
    ]);
    // ARPL dx, ax (63 C2)
    code.extend_from_slice(&[0x63, 0xC2]);
    // In-bounds BOUND eax, [0x4200] (bounds [-0x70000000, 0x70000000])
    code.extend_from_slice(&[0x62, 0x05, 0x00, 0x42, 0x00, 0x00]);
    // Clear OF via `test eax, eax` then `INTO` (CE) -> must fall through cleanly!
    code.extend_from_slice(&[0x85, 0xC0, 0xCE]);
    // dec ecx (49); jnz loop_start
    code.push(0x49);
    let rel = (loop_start as isize) - ((code.len() + 2) as isize);
    code.extend_from_slice(&[0x75, rel as i8 as u8]);
    // hlt
    code.push(0xF4);

    let mut bounds = [0u8; 8];
    bounds[0..4].copy_from_slice(&(-0x7000_0000i32).to_le_bytes());
    bounds[4..8].copy_from_slice(&0x7000_0000i32.to_le_bytes());
    let extra = [
        (0x0002u64, &0x0000_0015u32.to_le_bytes()[..]),
        (0x4100u64, &0x0000_0005u32.to_le_bytes()[..]),
        (0x4200u64, &bounds[..]),
    ];

    let (jr, _, _, _) = run_jit_and_direct_parity(&code, 0x2000, 0x8000, &extra, |r| {
        r.rbx = 0x1234_FFFF; // BX = 0xFFFF
        r.rbp = 0x5678_40F0; // BP = 0x40F0
        r.rsi = 0x9ABC_0003; // SI = 3
        r.rdi = 0xDEF0_000C; // DI = 0xC
    });
    assert_eq!(jr.rcx, 0);
    assert_eq!(jr.rsp, 0x8000);
    assert_eq!(jr.rbp, 0x5678_40F0);
}

#[test]
fn mode32_jit_string_ops_w32_and_w16_match_direct() {
    // Hot loop exercising Mode32 REP STOSD, REP MOVSB, REPNE SCASB, REPE CMPSB,
    // and 67h 16-bit REP MOVSB preserving upper 16 bits of ECX/ESI/EDI!
    let mut code = Vec::new();
    // mov ebx, 80 (outer loop counter)
    code.extend_from_slice(&[0xBB, 80, 0, 0, 0]);
    let loop_start = code.len();
    // 1. REP STOSD: fill 16 bytes at 0x5000 with 0xCAFEBABE
    code.extend_from_slice(&[0xB8, 0xBE, 0xBA, 0xFE, 0xCA]); // mov eax, 0xCAFEBABE
    code.extend_from_slice(&[0xBF, 0x00, 0x50, 0x00, 0x00]); // mov edi, 0x5000
    code.extend_from_slice(&[0xB9, 0x04, 0x00, 0x00, 0x00]); // mov ecx, 4
    code.extend_from_slice(&[0xF3, 0xAB]); // rep stosd
    // 2. 67h REP MOVSB: copy 8 bytes from [0x5000] to [0x5100] with upper 16 bits set!
    code.extend_from_slice(&[0xBE, 0x00, 0x50, 0xAA, 0xBB]); // mov esi, 0xBBAA5000
    code.extend_from_slice(&[0xBF, 0x00, 0x51, 0xCC, 0xDD]); // mov edi, 0xDDCC5100
    code.extend_from_slice(&[0xB9, 0x08, 0x00, 0xEE, 0xFF]); // mov ecx, 0xFFEE0008
    code.extend_from_slice(&[0x67, 0xF3, 0xA4]); // 67h rep movsb (high 16 bits MUST stay!)
    // 3. REPE CMPSB: compare 8 bytes at 0x5000 vs 0x5100 (equal!)
    code.extend_from_slice(&[0xBE, 0x00, 0x50, 0x00, 0x00]); // mov esi, 0x5000
    code.extend_from_slice(&[0xBF, 0x00, 0x51, 0x00, 0x00]); // mov edi, 0x5100
    code.extend_from_slice(&[0xB9, 0x08, 0x00, 0x00, 0x00]); // mov ecx, 8
    code.extend_from_slice(&[0xF3, 0xA6]); // repe cmpsb
    // 4. REPNE SCASB: scan [0x5100..0x5108] for 0xFE (found at byte 2!)
    code.extend_from_slice(&[0xB0, 0xFE]); // mov al, 0xFE
    code.extend_from_slice(&[0xBF, 0x00, 0x51, 0x00, 0x00]); // mov edi, 0x5100
    code.extend_from_slice(&[0xB9, 0x08, 0x00, 0x00, 0x00]); // mov ecx, 8
    code.extend_from_slice(&[0xF2, 0xAE]); // repne scasb
    // dec ebx (4B); jnz loop_start
    code.push(0x4B);
    let rel = (loop_start as isize) - ((code.len() + 2) as isize);
    code.extend_from_slice(&[0x75, rel as i8 as u8]);
    // Final 67h REP MOVSB check right before HLT so high 16 bits are directly observable!
    code.extend_from_slice(&[0xBE, 0x00, 0x50, 0x11, 0x22]); // esi = 0x22115000
    code.extend_from_slice(&[0xBF, 0x20, 0x51, 0x33, 0x44]); // edi = 0x44335120
    code.extend_from_slice(&[0xB9, 0x04, 0x00, 0x55, 0x66]); // ecx = 0x66550004
    code.extend_from_slice(&[0x67, 0xF3, 0xA4]);
    code.push(0xF4); // hlt

    let (jr, jit_mem, dir_mem, _) = run_jit_and_direct_parity(&code, 0x2000, 0x8000, &[], |_| {});
    assert_eq!(jr.rsi, 0x2211_5004);
    assert_eq!(jr.rdi, 0x4433_5124);
    assert_eq!(jr.rcx, 0x6655_0000);
    let mut jb = [0u8; 4];
    let mut db = [0u8; 4];
    jit_mem.read_slice(&mut jb, GuestAddress(0x5120)).unwrap();
    dir_mem.read_slice(&mut db, GuestAddress(0x5120)).unwrap();
    assert_eq!(jb, db);
    assert_eq!(u32::from_le_bytes(jb), 0xCAFE_BABE);
}

#[test]
fn mode32_jit_enter_leave_pushfd_popfd_w32_and_w16_match_direct() {
    // Hot loop exercising Mode32 ENTER (nesting 0 and 2), LEAVE, 66h LEAVE,
    // PUSHFD, POPFD, 66h PUSHF, and 66h POPF natively.
    let mut code = Vec::new();
    code.extend_from_slice(&[0xB9, 80, 0, 0, 0]); // mov ecx, 80
    let loop_start = code.len();
    // ENTER 16, 0 (C8 10 00 00) -> ENTER 8, 2 (C8 08 00 02) -> LEAVE (C9) -> LEAVE (C9)
    code.extend_from_slice(&[0xC8, 0x10, 0x00, 0x00]);
    code.extend_from_slice(&[0xC8, 0x08, 0x00, 0x02]);
    code.push(0xC9);
    code.push(0xC9);
    // PUSHFD (9C); stc (F9); POPFD (9D) -> restores CF=0!
    code.extend_from_slice(&[0xF8, 0x9C, 0xF9, 0x9D]); // clc; pushfd; stc; popfd
    // 66 PUSHF; stc; 66 POPF -> 16-bit flags roundtrip
    code.extend_from_slice(&[0x66, 0x9C, 0xF9, 0x66, 0x9D]);
    // add eax, 1 (83 C0 01); dec ecx (49); jnz loop_start
    code.extend_from_slice(&[0x83, 0xC0, 0x01, 0x49]);
    let rel = (loop_start as isize) - ((code.len() + 2) as isize);
    code.extend_from_slice(&[0x75, rel as i8 as u8]);
    code.push(0xF4); // hlt

    let (jr, _, _, _) = run_jit_and_direct_parity(&code, 0x2000, 0x9000, &[], |r| {
        r.rbp = 0x8F00;
        r.rax = 0;
    });
    assert_eq!(jr.rax, 80);
    assert_eq!(jr.rsp, 0x9000);
    assert_eq!(jr.rbp, 0x8F00);
    assert_eq!(jr.rflags & 1, 0); // CF restored to 0 by POPFD/POPF!
}

#[test]
fn mode32_jit_indirect_mem_call_w32_and_addr16_match_direct() {
    // Caller at 0x2000 loops 80 times calling callee at 0x3000 via BOTH:
    // - `FF 15 00 40 00 00` (`CALL dword ptr [0x4000]`)
    // - `67 FF 10` (`CALL dword ptr [bx+si]`, BX=0x3FFC, SI=4 -> [0x4000]=0x3000)
    // Callee at 0x3000: `add eax, 3; ret` (83 C0 03 C3).
    let callee = [0x83u8, 0xC0, 0x03, 0xC3];
    let fn_ptr = 0x0000_3000u32.to_le_bytes();

    let mut code = Vec::new();
    code.extend_from_slice(&[0xB9, 80, 0, 0, 0]); // mov ecx, 80
    let loop_start = code.len();
    code.extend_from_slice(&[0xFF, 0x15, 0x00, 0x40, 0x00, 0x00]); // call dword ptr [0x4000]
    code.extend_from_slice(&[0x67, 0xFF, 0x10]); // 67h call dword ptr [bx+si]
    code.push(0x49); // dec ecx
    let rel = (loop_start as isize) - ((code.len() + 2) as isize);
    code.extend_from_slice(&[0x75, rel as i8 as u8]);
    code.push(0xF4); // hlt

    let extra = [(0x3000u64, &callee[..]), (0x4000u64, &fn_ptr[..])];
    let (jr, _, _, _) = run_jit_and_direct_parity(&code, 0x2000, 0x8000, &extra, |r| {
        r.rax = 0;
        r.rbx = 0xDEAD_3FFC;
        r.rsi = 0xBEEF_0004;
    });
    assert_eq!(jr.rax, 80 * 6);
    assert_eq!(jr.rsp, 0x8000);
}

#[test]
fn mode32_jit_fallback_planner_isolates_system_op_and_preserves_parity() {
    // Hot Mode32 loop mixing native integer ALU with `SMSW dx` (`0F 01 E2`)
    // and `STMXCSR [0x4500]` (`0F AE 1D 00 45 00 00`). Neither is natively
    // lowered in Mode32, so `plan_x86_fallback_blocks` wraps only those
    // single-instruction blocks while the rest of the loop runs natively!
    let mut code = Vec::new();
    code.extend_from_slice(&[0xB9, 80, 0, 0, 0]); // mov ecx, 80
    let loop_start = code.len();
    code.extend_from_slice(&[0x0F, 0x01, 0xE2]); // smsw dx
    code.extend_from_slice(&[0x0F, 0xAE, 0x1D, 0x00, 0x45, 0x00, 0x00]); // stmxcsr [0x4500]
    code.extend_from_slice(&[0x0F, 0xB7, 0xD2]); // movzx edx, dx
    code.extend_from_slice(&[0x01, 0xD0]); // add eax, edx
    code.push(0x49); // dec ecx
    let rel = (loop_start as isize) - ((code.len() + 2) as isize);
    code.extend_from_slice(&[0x75, rel as i8 as u8]);
    code.push(0xF4); // hlt

    let (jr, jit_mem, dir_mem, _) = run_jit_and_direct_parity(&code, 0x2000, 0x8000, &[], |r| {
        r.rax = 0;
    });
    assert_eq!(jr.rax, 80 * 0x21); // CR0 = 0x21
    let mut jm = [0u8; 4];
    let mut dm = [0u8; 4];
    jit_mem.read_slice(&mut jm, GuestAddress(0x4500)).unwrap();
    dir_mem.read_slice(&mut dm, GuestAddress(0x4500)).unwrap();
    assert_eq!(jm, dm);
}

#[test]
fn mode32_jit_bound_and_into_traps_do_not_over_retire_on_deopt() {
    // Verify that when BOUND fails (out of bounds) or INTO triggers (OF=1)
    // inside a compiled Mode32 native region, execution deopts cleanly at the
    // trapping instruction's PC with exact retirement count (NOT over-retired!)
    // so direct replay delivers vector 5 (#BR) / vector 4 (#OF).
    let mut bounds = [0u8; 8];
    bounds[0..4].copy_from_slice(&0i32.to_le_bytes());
    bounds[4..8].copy_from_slice(&10i32.to_le_bytes());

    // 0x2000: add eax, 1 (83 C0 01); 0x2003: BOUND eax, [0x4200] (62 05 00 42 00 00); 0x2009: hlt (F4)
    let bound_code = [0x83, 0xC0, 0x01, 0x62, 0x05, 0x00, 0x42, 0x00, 0x00, 0xF4];
    let (mut vcpu, _) = make_mode32(&bound_code, 0x2000, 0x8000, &[(0x4200, &bounds)], |r| {
        r.rax = 10; // add eax, 1 -> 11 > upper bound 10 -> BOUND traps!
    });
    let err = format!(
        "{:#}",
        vcpu.run().expect_err("out-of-bounds BOUND must raise #BR")
    );
    assert!(
        err.contains("vector 5"),
        "expected vector 5 (#BR), got: {err}"
    );
    assert_eq!(vcpu.get_regs().unwrap().rax, 11);
    assert_eq!(vcpu.get_regs().unwrap().rip, 0x2003);
    assert_eq!(
        vcpu.instruction_count(),
        1,
        "BOUND trap must not over-retire"
    );

    // 0x2000: add al, 1 (04 01 -> 0x7F+1=0x80 sets OF=1); 0x2002: INTO (CE); 0x2003: hlt (F4)
    let into_code = [0x04, 0x01, 0xCE, 0xF4];
    let (mut vcpu, _) = make_mode32(&into_code, 0x2000, 0x8000, &[], |r| {
        r.rax = 0x7F;
    });
    let err = format!(
        "{:#}",
        vcpu.run().expect_err("INTO with OF=1 must raise INT 4")
    );
    assert!(
        err.contains("vector 4"),
        "expected vector 4 (#OF), got: {err}"
    );
    assert_eq!(vcpu.get_regs().unwrap().rax, 0x80);
    assert_eq!(
        vcpu.instruction_count(),
        1,
        "INTO trap must not over-retire before exception delivery"
    );
}
