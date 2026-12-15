//! IA-32e software interrupt and interrupt-return comparisons against KVM.

use super::{
    CODE_ADDR, CODE32_SELECTOR, CompareOpts, HLT, IDT_ADDR, INT_HANDLER_ADDR, assert_match, check,
    check_with_sregs, compat32_sregs, flags, regs, run_both_with_sregs, with_hlt, zero_scratch,
};

pub(super) fn install_idt(write: &mut dyn FnMut(u64, &[u8])) {
    let mut write_idt_gate = |vector: u8, handler: u64| {
        let mut gate = [0u8; 16];
        gate[0..2].copy_from_slice(&(handler as u16).to_le_bytes());
        gate[2..4].copy_from_slice(&0x08u16.to_le_bytes());
        gate[4] = 0;
        gate[5] = 0x8E; // present ring-0 64-bit interrupt gate
        gate[6..8].copy_from_slice(&((handler >> 16) as u16).to_le_bytes());
        gate[8..12].copy_from_slice(&((handler >> 32) as u32).to_le_bytes());
        write(IDT_ADDR + (vector as u64) * 16, &gate);
    };
    write_idt_gate(3, INT_HANDLER_ADDR);
    write_idt_gate(4, INT_HANDLER_ADDR);
    write_idt_gate(0x80, INT_HANDLER_ADDR);
    write(
        INT_HANDLER_ADDR,
        &[
            0x48, 0xFF, 0xC0, // inc rax
            0x48, 0xCF, // iretq
        ],
    );
}

#[test]
fn control_into_compat32_no_overflow_falls_through() {
    let sregs = compat32_sregs();
    let mut r = regs();
    r.rflags = flags::bits::CF | flags::bits::ZF;
    check_with_sregs(
        "into_compat32_no_overflow_falls_through",
        &with_hlt(vec![
            0xCE, // into
            0xB8, 0x78, 0x56, 0x34, 0x12, // mov eax, 0x12345678
        ]),
        r,
        &sregs,
    );
}

#[test]
fn control_into_compat32_overflow_returns_through_iretq() {
    // The 64-bit handler increments RAX. IRETQ must restore both the
    // interrupted OF and compatibility decoding (0x41 is INC ECX).
    let code = [
        0xB8, 0xFF, 0xFF, 0xFF, 0x7F, // mov eax,0x7fffffff
        0x83, 0xC0, 0x01, // add eax,1
        0xCE, // into
        0x0F, 0x90, 0xC2, // seto dl
        0x41, // inc ecx
        0xBB, 0x78, 0x56, 0x34, 0x12, // mov ebx,0x12345678
        HLT,
    ];
    let virtual_flags = flags::bits::VIF | flags::bits::VIP;
    let mut initial = regs();
    initial.rflags = virtual_flags;
    let Some((interp, kvm)) =
        run_both_with_sregs(&code, initial, zero_scratch(), &compat32_sregs())
    else {
        return;
    };
    assert_match(
        "into_compat32_iretq",
        &code,
        &interp,
        &kvm,
        CompareOpts {
            flag_mask: super::FLAG_MASK | virtual_flags,
            stack: true,
            ..CompareOpts::default()
        },
    );
    assert_eq!(kvm.regs.rflags & virtual_flags, virtual_flags);
    assert_eq!(kvm.regs.rax, 0x8000_0001);
    assert_eq!(kvm.regs.rdx & 0xFF, 1);
    assert_eq!((kvm.regs.rcx, kvm.regs.rbx), (1, 0x1234_5678));
}

#[test]
fn control_iretd_compat32_same_cpl_restores_frame() {
    let sregs = compat32_sregs();
    let target = CODE_ADDR + 22;
    let mut code = vec![
        0x68, 0x47, 0x02, 0x00, 0x00, // push restored EFLAGS
        0x68, // push CODE32_SELECTOR
    ];
    code.extend_from_slice(&(CODE32_SELECTOR as u32).to_le_bytes());
    code.push(0x68); // push target EIP
    code.extend_from_slice(&(target as u32).to_le_bytes());
    code.extend_from_slice(&[
        0xCF, // iretd
        0xB8, 0xEF, 0xBE, 0xAD, 0xDE, // fallback: mov eax, 0xdeadbeef
        HLT, 0xB8, 0xA5, 0x00, 0x00, 0x00, // target: mov eax, 0xa5
        HLT,
    ]);

    check_with_sregs("iretd_compat32_same_cpl", &code, regs(), &sregs);
}

#[test]
fn control_iretq_same_cpl_restores_frame() {
    let target = CODE_ADDR + 0x1C;
    let mut code = vec![
        0x6A, 0x10, // push 0x10 (SS)
        0x68, 0x00, 0x00, 0x02, 0x00, // push STACK_ADDR
        0x68, 0x47, 0x02, 0x00, 0x00, // push restored RFLAGS
        0x6A, 0x08, // push 0x08 (CS)
        0x48, 0xB8, // movabs rax, target
    ];
    code.extend_from_slice(&target.to_le_bytes());
    code.extend_from_slice(&[
        0x50, // push rax
        0x48, 0xCF, // iretq
        0xF4, // hlt fallback if IRETQ does not branch
        0xB8, 0x5A, 0x00, 0x00, 0x00, // target: mov eax, 0x5a
        0xF4, // hlt
    ]);

    check("iretq_same_cpl", &code, regs());
}

#[test]
fn control_software_interrupts_return_through_idt() {
    let mut r = regs();
    r.rax = 0x40;
    r.rflags = flags::bits::CF | flags::bits::ZF;
    check(
        "software_interrupt_idt_return",
        &with_hlt(vec![
            0xCC, // int3
            0xCD, 0x80, // int 0x80
        ]),
        r,
    );
}
