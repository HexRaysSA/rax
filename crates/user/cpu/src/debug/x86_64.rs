//! GDB register packets for x86 user processes.

use rax_contracts::VCpu;

pub fn pack_x86_user(cpu: &crate::x86_64::X86UserCpu) -> Vec<u8> {
    let regs = cpu.vcpu().get_regs().unwrap_or_default();
    let sregs = cpu.vcpu().get_sregs().unwrap_or_default();
    let mut out = Vec::with_capacity(164);
    for r in [
        regs.rax, regs.rbx, regs.rcx, regs.rdx, regs.rsi, regs.rdi, regs.rbp, regs.rsp, regs.r8,
        regs.r9, regs.r10, regs.r11, regs.r12, regs.r13, regs.r14, regs.r15, regs.rip,
    ] {
        out.extend_from_slice(&r.to_le_bytes());
    }
    out.extend_from_slice(&(regs.rflags as u32).to_le_bytes());
    for sel in [
        sregs.cs.selector,
        sregs.ss.selector,
        sregs.ds.selector,
        sregs.es.selector,
        sregs.fs.selector,
        sregs.gs.selector,
    ] {
        out.extend_from_slice(&u32::from(sel).to_le_bytes());
    }
    out
}

pub fn unpack_x86_user(cpu: &mut crate::x86_64::X86UserCpu, data: &[u8]) -> bool {
    if data.len() < 164 {
        return false;
    }
    let Ok(mut regs) = cpu.vcpu().get_regs() else {
        return false;
    };
    let read64 = |i: usize| u64::from_le_bytes(data[i * 8..(i + 1) * 8].try_into().unwrap());
    regs.rax = read64(0);
    regs.rbx = read64(1);
    regs.rcx = read64(2);
    regs.rdx = read64(3);
    regs.rsi = read64(4);
    regs.rdi = read64(5);
    regs.rbp = read64(6);
    regs.rsp = read64(7);
    regs.r8 = read64(8);
    regs.r9 = read64(9);
    regs.r10 = read64(10);
    regs.r11 = read64(11);
    regs.r12 = read64(12);
    regs.r13 = read64(13);
    regs.r14 = read64(14);
    regs.r15 = read64(15);
    regs.rip = read64(16);
    regs.rflags = u64::from(u32::from_le_bytes(data[136..140].try_into().unwrap()));
    cpu.vcpu_mut().set_regs(&regs).is_ok()
}
