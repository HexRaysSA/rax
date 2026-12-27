//! #AC in user mode (Intel SDM 086 Vol. 3A, 7.15, "Interrupt 17").

use super::*;

const AC: u64 = 1 << 18;

/// Turns alignment checks on, reads aligned data often enough for native code,
/// and then reads unaligned data at `UNALIGNED_LOAD`.
const PROGRAM: &[u8] = &[
    0x9C, // pushfq
    0x81, 0x0C, 0x24, 0x00, 0x00, 0x04, 0x00, // or dword ptr [rsp], 0x40000
    0x9D, // popfq
    0xB9, 0x88, 0x13, 0x00, 0x00, // mov ecx, 5000
    0x8B, 0x06, // mov eax, [rsi]
    0xFF, 0xC9, // dec ecx
    0x75, 0xFA, // jnz -6
    0x48, 0x83, 0xC6, 0x01, // add rsi, 1
    0xF3, 0x0F, 0x6F, 0x06, // movdqu xmm0, [rsi]
    0x8B, 0x06, // mov eax, [rsi]
    0x0F, 0x05, // syscall
];
const UNALIGNED_LOAD: u64 = CODE + 28;

fn program() -> Harness {
    let mut h = harness(PROGRAM);
    h.mem
        .write_slice(&[1, 2, 3, 4, 5, 6, 7, 8], GuestAddress(0x1000))
        .unwrap();
    h.vcpu.regs.rsi = DATA;
    h
}

#[test]
fn a_program_that_sets_ac_gets_alignment_checks() {
    let mut h = program();
    let event = run_event(&mut h);
    assert_eq!((event.vector, event.error_code), (17, Some(0)));
    assert_eq!(event.insn_rip, UNALIGNED_LOAD);
    let regs = h.vcpu.user_regs();
    assert_eq!(regs.rip, UNALIGNED_LOAD);
    assert_eq!(regs.rax, 0x0403_0201, "the unaligned load changes nothing");
    // MOVDQU itself has no alignment check.
    assert_eq!(regs.xmm[0][0], 0x0008_0706_0504_0302);
    assert_ne!(h.vcpu.user_rflags() & AC, 0);
}

#[test]
fn ac_has_no_effect_without_the_alignment_mask() {
    let mut h = program();
    assert!(h.vcpu.user_alignment_checks());
    h.vcpu.set_user_alignment_checks(false);
    assert!(matches!(run(&mut h.vcpu).unwrap(), VcpuExit::SystemCall));
    assert_eq!(h.vcpu.user_regs().rax, 0x0504_0302);
    assert_ne!(h.vcpu.user_rflags() & AC, 0);

    h.vcpu.set_user_alignment_checks(true);
    h.vcpu.user_regs_mut().rip = UNALIGNED_LOAD;
    assert_eq!(run_event(&mut h).vector, 17);
}
