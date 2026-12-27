//! Track E end-to-end JIT runtime tests: 32-bit compatibility / flat protected
//! mode (`X86LiftMode::Mode32`), 16-bit, virtual-8086 and non-flat mode gating,
//! and 64-bit `66h` near control-flow parity.

use super::*;
use rax::vm::vcpu::Segment;

fn flat32_segment(selector: u16, code: bool) -> Segment {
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

fn make_mode32_vcpu(code: &[u8], entry: u64, esp: u64) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let region = MmapRegion::new(MEM_SIZE as usize).unwrap();
    let guest_region = GuestRegionMmap::new(region, GuestAddress(0)).unwrap();
    let memory = Arc::new(GuestMemoryMmap::from_regions(vec![guest_region]).unwrap());
    memory.write_slice(code, GuestAddress(entry)).unwrap();

    let mut regs = Registers::default();
    regs.rip = entry;
    regs.rsp = esp;
    regs.rflags = 0x2;

    let mut sregs = SystemRegisters::default();
    sregs.cr0 = 0x21; // PE | NE
    sregs.cr4 = 0x620; // PAE | OSFXSR | OSXMMEXCPT
    sregs.efer = 0x500; // LME | LMA (compatibility mode)
    sregs.cs = flat32_segment(0x23, true);
    sregs.ds = flat32_segment(0x2B, false);
    sregs.es = flat32_segment(0x2B, false);
    sregs.ss = flat32_segment(0x2B, false);
    sregs.fs = flat32_segment(0x2B, false);
    sregs.gs = flat32_segment(0x2B, false);

    let mut vcpu = X86_64Vcpu::new(0, memory.clone());
    vcpu.set_regs(&regs).unwrap();
    vcpu.set_sregs(&sregs).unwrap();
    vcpu.set_jit_mem(true);
    vcpu.set_jit_call(true);
    (vcpu, memory)
}

#[test]
fn mode32_jit_executes_inc_dec_disp32_stack_lea_gs_wrap_call_and_matches_direct() {
    // 32-bit compatibility program at 0x2000:
    //   0x2000: mov ebp, esp            (89 E5)
    //   0x2002: xor eax, eax            (31 C0)
    //   0x2004: mov ecx, 80             (B9 50 00 00 00)
    //   loop @ 0x2009:
    //     push ecx                      (51)
    //     inc eax                       (40)              <- 32-bit single-byte INC!
    //     add al, 2                     (82 C0 02)        <- Mode32 Group-1 0x82!
    //     lea edx, [ebp - 4]            (8D 55 FC)        <- Mode32 state-backed LEA!
    //     mov [0x4000], eax             (89 05 00 40 00 00) <- absolute [disp32], NOT RIP-rel!
    //     add eax, [0x4000]             (03 05 00 40 00 00)
    //     add eax, gs:[0xFFFFFFFC]      (65 03 05 FC FF FF FF) <- 32-bit GS linear wrap!
    //     call helper @ 0x2040          (E8 ...)          <- 32-bit push32 callout!
    //     pop ecx                       (59)
    //     dec ecx                       (49)              <- 32-bit single-byte DEC!
    //     jnz loop                      (75 ...)
    //     hlt                           (F4)
    //   helper @ 0x2040:
    //     add eax, 7                    (83 C0 07)
    //     ret                           (C3)              <- 32-bit pop32!
    let mut code = Vec::new();
    code.extend_from_slice(&[0x89, 0xE5]); // mov ebp, esp
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
    code.extend_from_slice(&[0xB9, 80, 0, 0, 0]); // mov ecx, 80
    let loop_off = code.len();
    code.extend_from_slice(&[0x51]); // push ecx
    code.extend_from_slice(&[0x40]); // inc eax
    code.extend_from_slice(&[0x82, 0xC0, 0x02]); // add al, 2
    code.extend_from_slice(&[0x8D, 0x55, 0xFC]); // lea edx, [ebp - 4]
    code.extend_from_slice(&[0x89, 0x05, 0x00, 0x40, 0x00, 0x00]); // mov [0x4000], eax
    code.extend_from_slice(&[0x03, 0x05, 0x00, 0x40, 0x00, 0x00]); // add eax, [0x4000]
    code.extend_from_slice(&[0x65, 0x03, 0x05, 0xFC, 0xFF, 0xFF, 0xFF]); // add eax, gs:[-4]
    let call_off = code.len();
    let call_rel = (0x40i32) - ((call_off + 5) as i32);
    code.push(0xE8);
    code.extend_from_slice(&call_rel.to_le_bytes());
    code.extend_from_slice(&[0x59]); // pop ecx
    code.extend_from_slice(&[0x49]); // dec ecx
    let jnz_off = code.len();
    let jnz_rel = (loop_off as i8) - ((jnz_off + 2) as i8);
    code.extend_from_slice(&[0x75, jnz_rel as u8]);
    code.push(0xF4); // hlt
    let hlt_end = 0x2000 + code.len() as u64;
    code.resize(0x60, 0x90);

    // Helper @ offset 0x40 (guest 0x2040)
    code[0x40..0x44].copy_from_slice(&[0x83, 0xC0, 0x07, 0xC3]);

    let run_one = |enable_jit: bool| -> (Registers, u32, u64) {
        let (mut vcpu, memory) = make_mode32_vcpu(&code, 0x2000, 0x8000);
        // Set GS.base = 0x5000 so gs:[0xFFFFFFFC] wraps in 32-bit linear space to 0x4FFC!
        let mut sregs = vcpu.get_sregs().unwrap();
        sregs.gs.base = 0x5000;
        vcpu.set_sregs(&sregs).unwrap();
        memory
            .write_slice(&11u32.to_le_bytes(), GuestAddress(0x4FFC))
            .unwrap();

        if !enable_jit {
            // Execute purely via direct step() oracle.
            loop {
                if let Some(VcpuExit::Hlt) = vcpu.step().unwrap() {
                    break;
                }
            }
        } else {
            for _ in 0..1024 {
                let exit = vcpu.run().unwrap();
                assert!(matches!(exit, VcpuExit::Hlt), "unexpected exit: {exit:?}");
                if vcpu.current_pc() == hlt_end {
                    break;
                }
            }
            assert_eq!(vcpu.current_pc(), hlt_end, "did not reach HLT");
            assert!(
                vcpu.jit_region_count() > 0,
                "expected Mode32 hot loop to compile and execute natively in JIT"
            );
        }
        let mut slot = [0u8; 4];
        memory.read_slice(&mut slot, GuestAddress(0x4000)).unwrap();
        (
            vcpu.get_regs().unwrap(),
            u32::from_le_bytes(slot),
            vcpu.instruction_count(),
        )
    };

    let (direct_regs, direct_mem, direct_insns) = run_one(false);
    let (jit_regs, jit_mem, jit_insns) = run_one(true);

    assert_eq!(jit_regs.rax, direct_regs.rax, "EAX mismatch");
    assert_eq!(jit_regs.rcx, direct_regs.rcx, "ECX mismatch");
    assert_eq!(jit_regs.rdx, direct_regs.rdx, "EDX (LEA) mismatch");
    assert_eq!(jit_regs.rsp, direct_regs.rsp, "ESP mismatch");
    assert_eq!(jit_regs.rbp, direct_regs.rbp, "EBP mismatch");
    assert_eq!(jit_regs.rip, direct_regs.rip, "EIP mismatch");
    assert_eq!(jit_regs.rflags, direct_regs.rflags, "EFLAGS mismatch");
    assert_eq!(jit_mem, direct_mem, "[0x4000] memory mismatch");
    assert_eq!(
        jit_insns, direct_insns,
        "retired instruction count mismatch"
    );
}

#[test]
fn mode_gating_admits_16bit_non_flat_and_virtual_8086_code() {
    // Simple loop: dec cx/ecx (FF C9); jnz -4 (75 FC); hlt (F4)
    let code = [0xFF, 0xC9, 0x75, 0xFC, 0xF4];

    // 1. 16-bit real mode (CR0.PE=0, !CS.L) -> admitted by Mode16 JIT!
    {
        let (mut vcpu, _) = make_mode32_vcpu(&code, 0x2000, 0x8000);
        let mut sregs = vcpu.get_sregs().unwrap();
        sregs.cr0 = 0x10; // PE = 0
        sregs.cs.db = false;
        sregs.ss.db = false;
        vcpu.set_sregs(&sregs).unwrap();
        let mut regs = vcpu.get_regs().unwrap();
        regs.rcx = 80;
        vcpu.set_regs(&regs).unwrap();
        assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt));
        assert_eq!(vcpu.get_regs().unwrap().rcx, 0);
        assert!(
            vcpu.jit_region_count() > 0,
            "16-bit real mode hot loop should compile natively"
        );
    }

    // 2. 16-bit protected mode (CR0.PE=1, !CS.L, !CS.DB) -> admitted by Mode16 JIT!
    {
        let (mut vcpu, _) = make_mode32_vcpu(&code, 0x2000, 0x8000);
        let mut sregs = vcpu.get_sregs().unwrap();
        sregs.cs.db = false;
        vcpu.set_sregs(&sregs).unwrap();
        let mut regs = vcpu.get_regs().unwrap();
        regs.rcx = 80;
        vcpu.set_regs(&regs).unwrap();
        assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt));
        assert_eq!(vcpu.get_regs().unwrap().rcx, 0);
        assert!(
            vcpu.jit_region_count() > 0,
            "16-bit protected mode hot loop should compile natively"
        );
    }

    // 3. 16-bit stack segment (!SS.DB) in 32-bit code -> admitted by segmented Mode32 JIT!
    {
        let (mut vcpu, _) = make_mode32_vcpu(&code, 0x2000, 0x8000);
        let mut sregs = vcpu.get_sregs().unwrap();
        sregs.ss.db = false;
        vcpu.set_sregs(&sregs).unwrap();
        let mut regs = vcpu.get_regs().unwrap();
        regs.rcx = 80;
        vcpu.set_regs(&regs).unwrap();
        assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt));
        assert_eq!(vcpu.get_regs().unwrap().rcx, 0);
        assert!(
            vcpu.jit_region_count() > 0,
            "32-bit code with SS.DB=0 should compile natively"
        );
    }

    // 4. Non-flat data segment (DS.base != 0) in 32-bit mode -> admitted by segmented Mode32 JIT!
    {
        let (mut vcpu, _) = make_mode32_vcpu(&code, 0x2000, 0x8000);
        let mut sregs = vcpu.get_sregs().unwrap();
        sregs.ds.base = 0x1000;
        vcpu.set_sregs(&sregs).unwrap();
        let mut regs = vcpu.get_regs().unwrap();
        regs.rcx = 80;
        vcpu.set_regs(&regs).unwrap();
        assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt));
        assert_eq!(vcpu.get_regs().unwrap().rcx, 0);
        assert!(
            vcpu.jit_region_count() > 0,
            "non-flat DS.base Mode32 hot loop should compile natively"
        );
    }

    // 5. Virtual-8086 mode (RFLAGS.VM = 1), which has real-mode segments at CPL 3
    //    -> admitted by Mode16 JIT!
    {
        let (mut vcpu, _) = make_mode32_vcpu(&code, 0x2000, 0x8000);
        let mut sregs = vcpu.get_sregs().unwrap();
        sregs.efer = 0;
        let segment = |selector: u16, code| Segment {
            base: u64::from(selector) << 4,
            limit: 0xFFFF,
            type_: 3,
            dpl: 3,
            db: false,
            g: false,
            ..flat32_segment(selector, code)
        };
        sregs.cs = segment(0x200, true);
        sregs.ss = segment(0, false);
        sregs.ds = segment(0, false);
        sregs.es = segment(0, false);
        sregs.fs = segment(0, false);
        sregs.gs = segment(0, false);
        vcpu.set_sregs(&sregs).unwrap();
        let mut regs = vcpu.get_regs().unwrap();
        regs.rflags |= 1 << 17; // VM
        regs.rip = 0;
        regs.rcx = 80;
        vcpu.set_regs(&regs).unwrap();
        // HLT is privileged there, so the run ends in front of it.
        let run = vcpu.run_retirement_budget(160).unwrap();
        assert_eq!(run.retired, 160);
        let regs = vcpu.get_regs().unwrap();
        assert_eq!((regs.rcx, regs.rip), (0, 4));
        assert_ne!(regs.rflags & 1 << 17, 0);
        assert!(
            vcpu.jit_region_count() > 0,
            "virtual-8086 mode hot loop should compile natively"
        );
    }
}

#[test]
fn mode64_66h_near_jmp_matches_direct_interpreter() {
    // Place loop at 0x2000 (fits in 16-bit IP):
    //   0x2000: dec ecx      (FF C9)
    //   0x2002: 66 75 FB     (JNZ rel8 with 66h -> target 0x2000)
    //   0x2005: hlt          (F4)
    let code = [0xFF, 0xC9, 0x66, 0x75, 0xFB, 0xF4];
    let run_one = |jit: bool| -> Registers {
        let (mut vcpu, memory) = make_vcpu_mem(&[]);
        memory.write_slice(&code, GuestAddress(0x2000)).unwrap();
        let mut regs = vcpu.get_regs().unwrap();
        regs.rip = 0x2000;
        regs.rcx = 80;
        vcpu.set_regs(&regs).unwrap();
        if !jit {
            loop {
                if let Some(VcpuExit::Hlt) = vcpu.step().unwrap() {
                    break;
                }
            }
        } else {
            assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt));
            assert!(vcpu.jit_region_count() > 0);
        }
        vcpu.get_regs().unwrap()
    };

    let direct = run_one(false);
    let jit = run_one(true);
    assert_eq!(jit.rcx, direct.rcx);
    assert_eq!(jit.rip, direct.rip);
    assert_eq!(jit.rflags, direct.rflags);
}
