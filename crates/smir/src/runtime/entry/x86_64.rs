use super::{ExecMem, GuestRegs};
use crate::abi::x86_64::{X86_GUEST_EXIT_PC_OFFSET, X86_GUEST_TSC_FN_OFFSET, X86_STATE_PTR_AT_RBP};

// Hand-assembled `mov eax, 0x2a ; ret` — proves ExecMem (W^X map) and the
// enter_native trampoline marshal a result back out, independent of the
// lowerer. The lowerer-driven end-to-end paths live in
// tests/suites/differential/x86_64/fuzz.rs.
#[test]
fn exec_mem_runs_raw_block() {
    let code = [0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3];
    let mem = ExecMem::new(&code).expect("ExecMem map");
    let mut regs = GuestRegs::default();
    regs.rflags = 0x2;
    mem.run(0, &mut regs);
    assert_eq!(regs.gpr[0], 0x2a, "RAX should be 0x2a");
}

// RAX = RBX + RCX, exercising guest-GPR marshal IN as well as OUT.
//   lea eax,[rbx+rcx] won't preserve 64-bit; use: mov rax,rbx; add rax,rcx; ret
#[test]
fn exec_mem_marshals_inputs() {
    // 48 89 D8        mov rax, rbx
    // 48 01 C8        add rax, rcx
    // C3              ret
    let code = [0x48, 0x89, 0xD8, 0x48, 0x01, 0xC8, 0xC3];
    let mem = ExecMem::new(&code).expect("ExecMem map");
    let mut regs = GuestRegs::default();
    regs.gpr[3] = 40; // RBX
    regs.gpr[1] = 2; // RCX
    regs.rflags = 0x2;
    mem.run(0, &mut regs);
    assert_eq!(regs.gpr[0], 42, "RAX should be RBX+RCX");
}

#[test]
fn x86_entry_trampoline_merges_only_status_flags_into_guest_rflags() {
    // mov eax,0x7fffffff; add eax,1; ret. The ADD deterministically leaves
    // PF=AF=SF=OF=1 and CF=ZF=0. Host IF is always set in userspace and
    // cannot be cleared by POPFQ at CPL3, so exporting raw host RFLAGS
    // would incorrectly inject IF into the guest image.
    let code = [
        0xB8, 0xFF, 0xFF, 0xFF, 0x7F, // mov eax,0x7fffffff
        0x83, 0xC0, 0x01, // add eax,1
        0xC3, // ret
    ];
    let mem = ExecMem::new(&code).expect("ExecMem map");
    const STATUS: u64 = (1 << 0) | (1 << 2) | (1 << 4) | (1 << 6) | (1 << 7) | (1 << 11);
    const RESULT_STATUS: u64 = (1 << 2) | (1 << 4) | (1 << 7) | (1 << 11);
    const AC: u64 = 1 << 18;
    let initial = 0x2 | (1 << 0) | (1 << 6) | AC | (1 << 21);
    let mut regs = GuestRegs {
        rflags: initial,
        ..GuestRegs::default()
    };

    mem.run(0, &mut regs);

    assert_eq!(regs.rflags, (initial & !(STATUS | AC)) | RESULT_STATUS);
}

#[test]
fn x86_entry_trampoline_never_imports_guest_tf_nt_or_ac() {
    // Capture the actual host RFLAGS visible at native-block entry into the
    // otherwise-unused tsc_fn slot. The block uses the standard lowerer
    // prologue so [rbp+24] resolves the trampoline's GuestRegs pointer.
    let mut code = vec![
        0x55, // push rbp
        0x48,
        0x89,
        0xE5, // mov rbp,rsp
        0x50, // push rax
        0x9C, // pushfq
        0x59, // pop rcx
        0x48,
        0x8B,
        0x45,
        X86_STATE_PTR_AT_RBP as u8, // mov rax,[rbp+24]
        0x48,
        0x89,
        0x88, // mov [rax+disp32],rcx
    ];
    code.extend_from_slice(&(X86_GUEST_TSC_FN_OFFSET as u32).to_le_bytes());
    code.extend_from_slice(&[
        0x58, // pop rax
        0x48, 0x89, 0xEC, // mov rsp,rbp
        0x5D, // pop rbp
        0xC3, // ret
    ]);

    let mem = ExecMem::new(&code).expect("ExecMem map");
    let mut regs = GuestRegs::default();
    const TF: u64 = 1 << 8;
    const DF: u64 = 1 << 10;
    const NT: u64 = 1 << 14;
    const AC: u64 = 1 << 18;
    regs.rflags = 0x2 | TF | DF | NT | AC;
    regs.ac_flag = 1;
    mem.run(0, &mut regs);

    assert_eq!(regs.tsc_fn & (TF | NT | AC), 0);
    assert_ne!(
        regs.tsc_fn & DF,
        0,
        "guest DF remains a native semantic input"
    );
    assert_eq!(regs.ac_flag, 1, "guest AC shadow must survive host masking");
}

// General-exit stub: a block (with the lowerer's `push rbp; mov rbp,rsp`
// prologue) records its resume PC into exit_pc by loading the state pointer
// from the trampoline frame into a push/pop-saved
// scratch — no reserved guest register, runs under the existing trampoline.
#[test]
fn exec_mem_exit_pc_via_stub() {
    let mut code = vec![
        0x55, // push rbp
        0x48,
        0x89,
        0xE5, // mov rbp, rsp
        0x50, // push rax (scratch)
        0x48,
        0x8B,
        0x45,
        X86_STATE_PTR_AT_RBP as u8, // mov rax, [rbp+state_ptr]
        0xC7,
        0x80,
    ];
    code.extend_from_slice(&(X86_GUEST_EXIT_PC_OFFSET as u32).to_le_bytes());
    code.extend_from_slice(&0x1234_abcdu32.to_le_bytes());
    code.extend_from_slice(&[0xC7, 0x80]);
    code.extend_from_slice(&((X86_GUEST_EXIT_PC_OFFSET + 4) as u32).to_le_bytes());
    code.extend_from_slice(&0u32.to_le_bytes());
    code.extend_from_slice(&[
        0x58, // pop rax
        0x48, 0x89, 0xEC, // mov rsp, rbp
        0x5D, // pop rbp
        0xC3, // ret
    ]);
    let mem = ExecMem::new(&code).expect("ExecMem map");
    let mut regs = GuestRegs::default();
    regs.gpr[0] = 0xCAFE; // guest RAX must pass through (scratch restored)
    regs.rflags = 0x2;
    mem.run(0, &mut regs);
    assert_eq!(
        regs.exit_pc, 0x1234_abcd,
        "exit_pc recorded via frame state ptr"
    );
    assert_eq!(regs.gpr[0], 0xCAFE, "guest RAX restored after scratch use");
}
