//! Exceptions of vector instructions whose registers are not available. The
//! expected vectors follow from the tables that the module names.

use super::*;
use rax_core::error::Error;
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const CODE: u64 = 0x1000;
const CR0: u64 = 0x21;
const CR4: u64 = CR4_OSFXSR | CR4_OSXSAVE;
const XCR0: u64 = 0b1110_0111;
const GENERAL_PROTECTION: u8 = 13;

/// Control registers, and whether an x87 error is pending.
#[derive(Clone, Copy, Debug)]
struct State {
    cr0: u64,
    cr4: u64,
    xcr0: u64,
    pending: bool,
}

const ENABLED: State = State {
    cr0: CR0,
    cr4: CR4,
    xcr0: XCR0,
    pending: false,
};

fn cpu(insn: &[u8], state: State) -> X86_64Vcpu {
    let ranges = [(GuestAddress(0), 0x1_0000)];
    let memory = Arc::new(GuestMemoryMmap::<()>::from_ranges(&ranges).unwrap());
    memory.write_slice(insn, GuestAddress(CODE)).unwrap();
    let mut cpu = X86_64Vcpu::new(0, memory);
    cpu.set_vector_enable_checks(true);
    cpu.sregs.efer = (1 << 8) | (1 << 10);
    cpu.sregs.cs.l = true;
    cpu.sregs.cs.db = false;
    cpu.sregs.cr0 = state.cr0;
    cpu.sregs.cr4 = state.cr4;
    cpu.xcr0 = state.xcr0;
    cpu.regs.rip = CODE;
    cpu.regs.rsp = 0x7000;
    cpu.regs.rbx = 0x4000;
    if state.pending {
        // Invalid operation, not masked.
        cpu.fpu.control_word = 0x037E;
        cpu.fpu.status_word = 0x8081;
    }
    cpu
}

/// The exception that the CPU attempts to deliver, or 0.
fn step(cpu: &mut X86_64Vcpu) -> u8 {
    match cpu.step() {
        Ok(_) => 0,
        Err(Error::InvalidInstruction { .. }) => INVALID_OPCODE,
        Err(Error::GeneralProtection { .. }) => GENERAL_PROTECTION,
        Err(error) => {
            let text = error.to_string();
            [
                DEVICE_NOT_AVAILABLE,
                FLOATING_POINT_ERROR,
                GENERAL_PROTECTION,
            ]
            .into_iter()
            .find(|vector| text.contains(&format!("IDT entry {vector} not present")))
            .unwrap_or_else(|| panic!("{text}"))
        }
    }
}

/// Non-temporal moves need an operand that is aligned to its size (Intel SDM
/// Vol. 2, MOVNTPS, MOVNTPD, MOVNTDQ and MOVNTDQA).
#[test]
fn misaligned_non_temporal_moves_raise_general_protection() {
    for (name, insn, size) in [
        ("movntps [rbx], xmm0", &[0x0F, 0x2B, 0x03][..], 16),
        ("movntpd [rbx], xmm0", &[0x66, 0x0F, 0x2B, 0x03], 16),
        ("movntdq [rbx], xmm0", &[0x66, 0x0F, 0xE7, 0x03], 16),
        ("movntdqa xmm0, [rbx]", &[0x66, 0x0F, 0x38, 0x2A, 0x03], 16),
        ("vmovntps [rbx], xmm0", &[0xC5, 0xF8, 0x2B, 0x03], 16),
        ("vmovntps [rbx], ymm0", &[0xC5, 0xFC, 0x2B, 0x03], 32),
        ("vmovntdq [rbx], ymm0", &[0xC5, 0xFD, 0xE7, 0x03], 32),
        ("vmovntdqa ymm0, [rbx]", &[0xC4, 0xE2, 0x7D, 0x2A, 0x03], 32),
        (
            "evex vmovntps [rbx], xmm0",
            &[0x62, 0xF1, 0x7C, 0x08, 0x2B, 0x03],
            16,
        ),
        (
            "evex vmovntps [rbx], zmm0",
            &[0x62, 0xF1, 0x7C, 0x48, 0x2B, 0x03],
            64,
        ),
        (
            "evex vmovntdq [rbx], zmm0",
            &[0x62, 0xF1, 0x7D, 0x48, 0xE7, 0x03],
            64,
        ),
        (
            "evex vmovntdqa zmm0, [rbx]",
            &[0x62, 0xF2, 0x7D, 0x48, 0x2A, 0x03],
            64,
        ),
    ] {
        for (offset, expected) in [(0, 0), (1, 13), (size / 2, 13), (size, 0)] {
            let mut cpu = cpu(insn, ENABLED);
            cpu.regs.rbx += offset;
            assert_eq!(step(&mut cpu), expected, "{name} at offset {offset}");
        }
    }
}

#[test]
fn control_registers_select_the_exception() {
    let states = [
        ENABLED,
        State {
            cr0: CR0 | CR0_TS,
            ..ENABLED
        },
        State {
            cr0: CR0 | CR0_EM,
            ..ENABLED
        },
        State {
            cr0: CR0 | CR0_EM | CR0_TS,
            ..ENABLED
        },
        State {
            cr4: CR4_OSXSAVE,
            ..ENABLED
        },
        State {
            cr0: CR0 | CR0_TS,
            cr4: CR4_OSFXSR,
            ..ENABLED
        },
        State {
            xcr0: 0b011,
            ..ENABLED
        },
        State {
            xcr0: 0b111,
            ..ENABLED
        },
        State {
            pending: true,
            ..ENABLED
        },
    ];
    // The exception vector in each of the states, or zero.
    const MMX: [u8; 9] = [0, 7, 6, 6, 0, 7, 0, 0, 16];
    const MMX_AND_XMM: [u8; 9] = [0, 7, 6, 6, 6, 7, 0, 0, 16];
    const SSE: [u8; 9] = [0, 7, 6, 6, 6, 7, 0, 0, 0];
    const AVX: [u8; 9] = [0, 7, 0, 7, 0, 6, 6, 0, 0];
    const AVX512: [u8; 9] = [0, 7, 0, 7, 0, 6, 6, 6, 0];
    const GENERAL: [u8; 9] = [0; 9];
    // #UD precedes #NM.
    const NO_INSTRUCTION: [u8; 9] = [6; 9];

    for (expected, name, insn) in [
        (MMX, "paddb mm0, mm1", &[0x0F, 0xFC, 0xC1][..]),
        (MMX, "emms", &[0x0F, 0x77]),
        (MMX, "pshufb mm0, mm1", &[0x0F, 0x38, 0x00, 0xC1]),
        (MMX_AND_XMM, "cvtps2pi mm0, xmm1", &[0x0F, 0x2D, 0xC1]),
        (MMX_AND_XMM, "movdq2q mm0, xmm1", &[0xF2, 0x0F, 0xD6, 0xC1]),
        (SSE, "cvtpi2pd xmm0, [rbx]", &[0x66, 0x0F, 0x2A, 0x03]),
        (SSE, "addps xmm0, xmm1", &[0x0F, 0x58, 0xC1]),
        (SSE, "paddb xmm0, xmm1", &[0x66, 0x0F, 0xFC, 0xC1]),
        (SSE, "stmxcsr [rbx]", &[0x0F, 0xAE, 0x1B]),
        // STMXCSR ignores the prefixes that select no instruction.
        (SSE, "66 stmxcsr [rbx]", &[0x66, 0x0F, 0xAE, 0x1B]),
        (SSE, "f2 stmxcsr [rbx]", &[0xF2, 0x0F, 0xAE, 0x1B]),
        (SSE, "f3 stmxcsr [rbx]", &[0xF3, 0x0F, 0xAE, 0x1B]),
        (SSE, "aesenc xmm0, xmm1", &[0x66, 0x0F, 0x38, 0xDC, 0xC1]),
        (
            SSE,
            "roundsd xmm0, xmm1, 0",
            &[0x66, 0x0F, 0x3A, 0x0B, 0xC1, 0],
        ),
        (AVX, "vaddps xmm0, xmm0, xmm1", &[0xC5, 0xF8, 0x58, 0xC1]),
        (AVX, "vzeroupper", &[0xC5, 0xF8, 0x77]),
        (AVX512, "kaddw k0, k1, k1", &[0xC5, 0xF4, 0x4A, 0xC1]),
        (
            AVX512,
            "vaddps zmm0, zmm0, zmm1",
            &[0x62, 0xF1, 0x7C, 0x48, 0x58, 0xC1],
        ),
        (
            GENERAL,
            "andn eax, eax, ecx",
            &[0xC4, 0xE2, 0x78, 0xF2, 0xC1],
        ),
        (GENERAL, "crc32 eax, ecx", &[0xF2, 0x0F, 0x38, 0xF1, 0xC1]),
        (GENERAL, "movnti [rbx], eax", &[0x0F, 0xC3, 0x03]),
        (GENERAL, "sfence", &[0x0F, 0xAE, 0xF8]),
        (GENERAL, "prefetcht0 [rbx]", &[0x0F, 0x18, 0x0B]),
        (
            NO_INSTRUCTION,
            "66 sha1nexte",
            &[0x66, 0x0F, 0x38, 0xC8, 0xC1],
        ),
        (NO_INSTRUCTION, "vsm4key4", &[0xC4, 0xE2, 0x7A, 0xDA, 0xC1]),
        (
            NO_INSTRUCTION,
            "map 5 opcode 01",
            &[0x62, 0xF5, 0x7C, 0x48, 0x01, 0xC1],
        ),
    ] {
        for (state, vector) in states.into_iter().zip(expected) {
            let mut cpu = cpu(insn, state);
            assert_eq!(step(&mut cpu), vector, "{name} {state:x?}");
            let length = if vector == 0 { insn.len() as u64 } else { 0 };
            assert_eq!(cpu.regs.rip, CODE + length, "{name} {state:x?}");
        }
    }
}

#[test]
fn enable_checks_are_optional() {
    // vaddps zmm0, zmm0, zmm1 in front of any operating system.
    let state = State {
        cr4: 0,
        xcr0: 1,
        ..ENABLED
    };
    let insn = [0x62, 0xF1, 0x7C, 0x48, 0x58, 0xC1];
    let mut cpu = cpu(&insn, state);
    cpu.set_vector_enable_checks(false);
    assert_eq!(step(&mut cpu), 0);
    cpu.regs.rip = CODE;
    cpu.sregs.cr0 |= CR0_TS;
    assert_eq!(step(&mut cpu), DEVICE_NOT_AVAILABLE);
}

#[test]
fn a_pending_error_needs_native_reporting() {
    // paddb mm0, mm1
    let state = State {
        cr0: CR0 & !CR0_NE,
        pending: true,
        ..ENABLED
    };
    assert_eq!(step(&mut cpu(&[0x0F, 0xFC, 0xC1], state)), 0);
}
