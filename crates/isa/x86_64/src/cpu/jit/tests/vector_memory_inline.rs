//! Vector loads and stores through the inline TLB of 64-bit regions.

use super::super::profile::InsnClass;
use super::census::machine::{Machine, Mode};
use super::*;
use vm_memory::{Bytes, GuestAddress};

/// End of the mapped guest memory.
const LIMIT: u64 = 0x40_0000;

/// Rounding upwards and a recorded exception, which no host thread has. An
/// access must keep both.
const GUEST_MXCSR: u32 = 0x5F81;

const ACCESSES: &[(&str, &[u8])] = &[
    ("movups xmm1, [rbx]", &[0x0F, 0x10, 0x0B]),
    ("movdqu xmm9, [rbx]", &[0xF3, 0x44, 0x0F, 0x6F, 0x0B]),
    ("movups [rbx], xmm1", &[0x0F, 0x11, 0x0B]),
    ("movdqu [rbx], xmm12", &[0xF3, 0x44, 0x0F, 0x7F, 0x23]),
    ("movss xmm1, [rbx]", &[0xF3, 0x0F, 0x10, 0x0B]),
    ("movsd [rbx], xmm1", &[0xF2, 0x0F, 0x11, 0x0B]),
    ("movhps xmm1, [rbx]", &[0x0F, 0x16, 0x0B]),
    ("movlps [rbx], xmm1", &[0x0F, 0x13, 0x0B]),
    (
        "paddd xmm1, xmm2; movups xmm3, [rbx]",
        &[0x66, 0x0F, 0xFE, 0xCA, 0x0F, 0x10, 0x1B],
    ),
    ("addsd xmm1, [rbx]", &[0xF2, 0x0F, 0x58, 0x0B]),
    ("vmovups xmm1, [rbx]", &[0xC5, 0xF8, 0x10, 0x0B]),
    ("vmovdqu ymm9, [rbx]", &[0xC5, 0x7E, 0x6F, 0x0B]),
    ("vmovups [rbx], ymm1", &[0xC5, 0xFC, 0x11, 0x0B]),
    ("vmovdqu [rbx], xmm9", &[0xC5, 0x7A, 0x7F, 0x0B]),
    ("vmovss xmm1, [rbx]", &[0xC5, 0xFA, 0x10, 0x0B]),
    ("vmovsd [rbx], xmm1", &[0xC5, 0xFB, 0x11, 0x0B]),
    ("vpaddd ymm1, ymm2, [rbx]", &[0xC5, 0xED, 0xFE, 0x0B]),
    ("vaesenc xmm1, xmm2, [rbx]", &[0xC4, 0xE2, 0x69, 0xDC, 0x0B]),
    ("vpbroadcastb ymm1, [rbx]", &[0xC4, 0xE2, 0x7D, 0x78, 0x0B]),
    (
        "vextracti128 [rbx], ymm1, 1",
        &[0xC4, 0xE3, 0x7D, 0x39, 0x0B, 0x01],
    ),
    // Instructions that also change flags or a general-purpose register.
    ("comisd xmm1, [rbx]", &[0x66, 0x0F, 0x2F, 0x0B]),
    ("vucomiss xmm1, [rbx]", &[0xC5, 0xF8, 0x2E, 0x0B]),
    ("vptest ymm1, [rbx]", &[0xC4, 0xE2, 0x7D, 0x17, 0x0B]),
    ("cvtsd2si rax, [rbx]", &[0xF2, 0x48, 0x0F, 0x2D, 0x03]),
    ("cvttss2si esi, [rbx]", &[0xF3, 0x0F, 0x2C, 0x33]),
    ("cvttsd2si rsp, [rbx]", &[0xF2, 0x48, 0x0F, 0x2C, 0x23]),
    ("vcvtss2si rbp, [rbx]", &[0xC4, 0xE1, 0xFA, 0x2D, 0x2B]),
    ("vcvttsd2si rdi, [rbx]", &[0xC4, 0xE1, 0xFB, 0x2C, 0x3B]),
    ("vcvtsd2si r9d, [rbx]", &[0xC5, 0x7B, 0x2D, 0x0B]),
    // The operand overwrites its own address.
    ("cvttsd2si rbx, [rbx]", &[0xF2, 0x48, 0x0F, 0x2C, 0x1B]),
    (
        "vcvtsi2sd xmm1, xmm2, qword [rbx]",
        &[0xC4, 0xE1, 0xEB, 0x2A, 0x0B],
    ),
    ("vsqrtps xmm1, [rbx]", &[0xC5, 0xF8, 0x51, 0x0B]),
    (
        "vroundpd xmm1, [rbx], 1",
        &[0xC4, 0xE3, 0x79, 0x09, 0x0B, 0x01],
    ),
    ("vmovhps xmm1, xmm2, [rbx]", &[0xC5, 0xE8, 0x16, 0x0B]),
    ("vmovhps [rbx], xmm1", &[0xC5, 0xF8, 0x17, 0x0B]),
];

fn place(machine: &mut Machine, pc: u64, address: u64) {
    machine.reset_cpu();
    machine.cpu.regs.rip = pc;
    machine.cpu.regs.rbx = address;
    // CF, PF, AF, ZF, SF and OF survive the probe.
    machine.cpu.regs.rflags = 0x202 | 0x8D5;
    machine.cpu.mxcsr = GUEST_MXCSR;
    let bytes: Vec<u8> = (0..0x100u32).map(|n| (n * 13 + 5) as u8).collect();
    let start = (address & !0xF).saturating_sub(0x40);
    let len = (LIMIT - start).min(bytes.len() as u64) as usize;
    machine
        .memory
        .write_slice(&bytes[..len], GuestAddress(start))
        .unwrap();
}

fn state(machine: &mut Machine) -> String {
    machine.cpu.materialize_flags();
    let mut data = vec![0u8; 0x2000];
    machine
        .memory
        .read_slice(&mut data, GuestAddress(machine.mode.data()))
        .unwrap();
    let mut end = vec![0u8; 0x100];
    machine
        .memory
        .read_slice(&mut end, GuestAddress(LIMIT - 0x100))
        .unwrap();
    let cpu = &machine.cpu;
    format!("{:x?} {:x} {:x?} {:x?}", cpu.regs, cpu.mxcsr, data, end)
}

/// Run every access at the boundaries of a page and of RAM.
pub(super) fn assert_accesses_match(
    accesses: &[(&str, &[u8])],
    check_region: impl Fn(&str, &JitRegion, u64),
) {
    let data = Mode::Long.data();
    // Aligned, unaligned, the last bytes of a page, a page crossing, the last
    // bytes of RAM and an access that leaves RAM.
    let addresses = [
        data,
        data + 1,
        data + 0xFE0,
        data + 0xFF8,
        data + 0xFFF,
        LIMIT - 0x20,
        LIMIT - 4,
        LIMIT - 1,
    ];
    let mut native = Machine::new(Mode::Long);
    let mut direct = Machine::new(Mode::Long);
    for (what, access) in accesses {
        let mut code = access.to_vec();
        code.push(0xF4);
        let pc = native.load(&code);
        assert_eq!(direct.load(&code), pc);
        let region = native
            .cpu
            .jit_compile_region_with_options(true, true, None)
            .unwrap()
            .unwrap_or_else(|| panic!("{what}: region"));
        check_region(what, &region, pc);
        for address in addresses {
            // The first run may miss; the second one hits where the access
            // stays within a page of RAM.
            for run in 0..2 {
                place(&mut native, pc, address);
                place(&mut direct, pc, address);
                let before = native.cpu.insn_count;
                native.cpu.jit_run_region(&region);
                for _ in 0..native.cpu.insn_count - before {
                    assert!(matches!(direct.cpu.step(), Ok(None)), "{what}");
                }
                assert_eq!(
                    state(&mut native),
                    state(&mut direct),
                    "{what} at {address:#x}, run {run}"
                );
            }
        }
    }
}

#[test]
fn inline_vector_accesses_match_the_interpreter_at_page_and_ram_boundaries() {
    assert_accesses_match(ACCESSES, |what, region, pc| {
        assert_eq!(
            region.profile.class_at(pc),
            Some(InsnClass::Native),
            "{what}: the hot path calls no helper"
        );
    });
}

/// Accesses with the alignment in bytes that their operand needs.
const ALIGNED_ACCESSES: &[(&str, u64, &[u8])] = &[
    ("movaps xmm1, [rbx]", 16, &[0x0F, 0x28, 0x0B]),
    ("movdqa [rbx], xmm9", 16, &[0x66, 0x44, 0x0F, 0x7F, 0x0B]),
    ("movntps [rbx], xmm1", 16, &[0x0F, 0x2B, 0x0B]),
    ("addps xmm1, [rbx]", 16, &[0x0F, 0x58, 0x0B]),
    ("ptest xmm1, [rbx]", 16, &[0x66, 0x0F, 0x38, 0x17, 0x0B]),
    ("paddd xmm9, [rbx]", 16, &[0x66, 0x44, 0x0F, 0xFE, 0x0B]),
    ("pshufb xmm1, [rbx]", 16, &[0x66, 0x0F, 0x38, 0x00, 0x0B]),
    ("sha1nexte xmm1, [rbx]", 16, &[0x0F, 0x38, 0xC8, 0x0B]),
    ("vmovaps xmm1, [rbx]", 16, &[0xC5, 0xF8, 0x28, 0x0B]),
    ("vmovaps [rbx], ymm1", 32, &[0xC5, 0xFC, 0x29, 0x0B]),
    ("vmovntdqa ymm1, [rbx]", 32, &[0xC4, 0xE2, 0x7D, 0x2A, 0x0B]),
    (
        "vmovaps zmm1, [rbx]",
        64,
        &[0x62, 0xF1, 0x7C, 0x48, 0x28, 0x0B],
    ),
    (
        "vmovdqa64 [rbx]{k3}, zmm1",
        64,
        &[0x62, 0xF1, 0xFD, 0x4B, 0x7F, 0x0B],
    ),
];

#[test]
fn a_vector_access_to_an_unaligned_operand_goes_back_to_the_interpreter() {
    let data = Mode::Long.data();
    let mut native = Machine::new(Mode::Long);
    let mut direct = Machine::new(Mode::Long);
    for (what, alignment, access) in ALIGNED_ACCESSES {
        let mut code = access.to_vec();
        code.push(0xF4);
        let pc = native.load(&code);
        assert_eq!(direct.load(&code), pc);
        let region = native
            .cpu
            .jit_compile_region_with_options(true, true, None)
            .unwrap()
            .unwrap_or_else(|| panic!("{what}: region"));
        for offset in [0, 1, 8, 16, 32, 64, 0xFC0, 0xFF0, 0xFF8] {
            let aligned = offset % alignment == 0;
            for run in 0..2 {
                let what = format!("{what} at +{offset:#x}, run {run}");
                for machine in [&mut native, &mut direct] {
                    place(machine, pc, data + offset);
                    machine.cpu.regs.k[3] = 0xA5;
                }
                native.cpu.jit_run_region(&region);
                let next = pc + access.len() as u64;
                assert_eq!(
                    native.cpu.regs.rip,
                    if aligned { next } else { pc },
                    "{what}"
                );
                if aligned {
                    assert!(matches!(direct.cpu.step(), Ok(None)), "{what}");
                }
                assert_eq!(state(&mut native), state(&mut direct), "{what}");
                if !aligned {
                    let _ = direct.cpu.step();
                    assert_ne!(direct.cpu.regs.rip, next, "{what}: the interpreter faults");
                }
            }
        }
    }
}

#[test]
fn inline_vector_store_to_a_code_page_stops_in_front_of_the_store() {
    // The store address is warmed as data before the page holds code.
    let mut machine = Machine::new(Mode::Long);
    let store = [0x0F, 0x11, 0x0B, 0xF4]; // movups [rbx], xmm1; hlt
    let pc = machine.load(&store);
    let region = machine
        .cpu
        .jit_compile_region_with_options(true, true, None)
        .unwrap()
        .unwrap();
    let target = Mode::Long.data() + 0x1000;
    for _ in 0..2 {
        place(&mut machine, pc, target);
        machine.cpu.jit_run_region(&region);
        assert_eq!(machine.cpu.regs.rip, pc + 3);
    }

    // Execute a NOP in that page.
    machine
        .memory
        .write_slice(&[0x90], GuestAddress(target + 0x800))
        .unwrap();
    machine.cpu.regs.rip = target + 0x800;
    machine.cpu.step().unwrap();

    place(&mut machine, pc, target);
    machine
        .memory
        .write_slice(&[0x90], GuestAddress(target + 0x800))
        .unwrap();
    machine.cpu.jit_run_region(&region);
    assert_eq!(machine.cpu.regs.rip, pc, "the interpreter runs the store");
}
