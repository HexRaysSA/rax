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

/// "This instruction does not perform AC checks, and so will never deliver an AC
/// fault" (Intel SDM 086 Vol. 2C, VPGATHERDD with VEX and with EVEX, and
/// VPSCATTERDD). The aligned load puts the page into the tables of native code.
#[test]
fn gathers_and_scatters_have_no_alignment_checks() {
    const PROGRAM: &[u8] = &[
        0x9C, // pushfq
        0x81, 0x0C, 0x24, 0x00, 0x00, 0x04, 0x00, // or dword ptr [rsp], 0x40000
        0x9D, // popfq
        0xB8, 0xFF, 0xFF, 0xFF, 0xFF, // mov eax, -1
        0xB9, 0x88, 0x13, 0x00, 0x00, // mov ecx, 5000
        0xC5, 0xED, 0x76, 0xD2, // L: vpcmpeqd ymm2, ymm2, ymm2
        0xC4, 0xE2, 0x6D, 0x90, 0x04, 0x0E, // vpgatherdd ymm0, [rsi+ymm1], ymm2
        0xC5, 0xF8, 0x92, 0xC8, // kmovw k1, eax
        0x62, 0xF2, 0x7D, 0x49, 0x90, 0x1C, 0x0E, // vpgatherdd zmm3{k1}, [rsi+zmm1]
        0xC5, 0xF8, 0x92, 0xC8, // kmovw k1, eax
        0x62, 0xF2, 0x7D, 0x49, 0xA0, 0x1C, 0x0F, // vpscatterdd [rdi+zmm1]{k1}, zmm3
        0x8B, 0x16, // mov edx, [rsi]
        0xFF, 0xC9, // dec ecx
        0x75, 0xDC, // jnz L
        0x0F, 0x05, // syscall
    ];
    /// Distance of the elements from an aligned address.
    const DISTANCE: usize = 1;
    const SCATTERED: usize = 0x200;

    for runs_natively in [false, true] {
        let mut h = harness(PROGRAM);
        h.vcpu.set_jit_enabled(runs_natively);
        let bytes: Vec<u8> = (0..0x80).map(|index| 0xFF - index).collect();
        h.mem.write_slice(&bytes, GuestAddress(0x1000)).unwrap();
        (h.vcpu.regs.rsi, h.vcpu.regs.rdi) = (DATA, DATA + SCATTERED as u64);
        let pair = |index: u64| {
            let [low, high] = [index, index + 1].map(|index| 4 * index + DISTANCE as u64);
            low | high << 32
        };
        h.vcpu.regs.xmm[1] = [pair(0), pair(2)];
        h.vcpu.regs.ymm_high[1] = [pair(4), pair(6)];
        h.vcpu.regs.zmm_high[1] = [pair(8), pair(10), pair(12), pair(14)];

        let exit = run(&mut h.vcpu);
        assert!(
            matches!(exit, Ok(VcpuExit::SystemCall)),
            "native {runs_natively}: {exit:?}, {:?}",
            h.vcpu.take_user_trap()
        );
        assert_ne!(h.vcpu.user_rflags() & AC, 0);
        let regs = &h.vcpu.regs;
        let words = |parts: &[&[u64]]| -> Vec<u8> {
            let words = parts.iter().flat_map(|words| words.iter());
            words.flat_map(|word| word.to_le_bytes()).collect()
        };
        let short = words(&[&regs.xmm[0], &regs.ymm_high[0]]);
        assert_eq!(short, bytes[DISTANCE..DISTANCE + 32]);
        let long = words(&[&regs.xmm[3], &regs.ymm_high[3], &regs.zmm_high[3]]);
        assert_eq!(long, bytes[DISTANCE..DISTANCE + 64]);
        assert_eq!((regs.k[1], regs.xmm[2]), (0, [0; 2]));
        let mut scattered = [0; 64];
        let address = GuestAddress((0x1000 + SCATTERED + DISTANCE) as u64);
        h.mem.read_slice(&mut scattered, address).unwrap();
        assert_eq!(scattered[..], bytes[DISTANCE..DISTANCE + 64]);
    }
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
