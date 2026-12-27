//! Direct-execution regressions for encodings whose prefixes or opcode select
//! the operands, the operand size or the state that the instruction clears.

use crate::cpu::X86_64Vcpu;
use std::sync::Arc;
use vm_memory::{GuestAddress, GuestMemoryMmap};

const CODE: u64 = 0x1000;
const STACK: u64 = 0x2000;
const DATA: u64 = 0x3000;
const ZF: u64 = 1 << 6;
const STATUS: u64 = 0x8D5;

fn vcpu() -> X86_64Vcpu {
    let memory =
        Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x20000)]).unwrap());
    let mut vcpu = X86_64Vcpu::new(0, memory);
    vcpu.set_apx_enabled(true);
    vcpu.sregs.efer = 1 << 10;
    vcpu.sregs.cs.l = true;
    vcpu.sregs.cs.db = false;
    vcpu.regs.rbx = DATA;
    vcpu.regs.rsp = STACK;
    vcpu
}

/// A CPU in 32-bit mode.
fn vcpu32() -> X86_64Vcpu {
    let mut vcpu = vcpu();
    vcpu.sregs.cr0 |= 1;
    vcpu.sregs.efer = 0;
    vcpu.sregs.cs.l = false;
    vcpu.sregs.cs.db = true;
    vcpu
}

fn step(vcpu: &mut X86_64Vcpu, code: &[u8]) {
    step_at(vcpu, CODE, code);
}

fn write_code(vcpu: &mut X86_64Vcpu, start: u64, code: &[u8]) {
    for (address, &byte) in (start..).zip(code) {
        vcpu.write_mem(address, u64::from(byte), 1).unwrap();
    }
}

fn step_at(vcpu: &mut X86_64Vcpu, start: u64, code: &[u8]) {
    write_code(vcpu, start, code);
    vcpu.regs.rip = start;
    let exit = vcpu
        .step()
        .unwrap_or_else(|error| panic!("{code:02X?}: {error}"));
    assert!(exit.is_none(), "{code:02X?}: {exit:?}");
}

/// The processor reads 128 bits, although only the low half is the count (Intel
/// SDM Vol. 2B, PSRLW/PSRLD/PSRLQ).
#[test]
fn the_shift_count_in_memory_has_128_bits() {
    const END_OF_MEMORY: u64 = 0x20000;
    for code in [
        &[0xC5, 0xF1, 0xD2, 0x03][..],         // VPSRLD XMM0, XMM1, [RBX]
        &[0x62, 0xF1, 0x75, 0x08, 0xD2, 0x03], // the same with an EVEX prefix
    ] {
        for (distance, is_readable) in [(16, true), (8, false)] {
            let mut vcpu = vcpu();
            write_code(&mut vcpu, CODE, code);
            vcpu.regs.rip = CODE;
            vcpu.regs.rbx = END_OF_MEMORY - distance;
            assert_eq!(vcpu.step().is_ok(), is_readable, "{code:02X?}");
        }
    }
}

/// Fill registers 0 to 3 up to bit 511, with different values in each.
fn fill_vectors(vcpu: &mut X86_64Vcpu) {
    for register in 0..4 {
        let value = |lane: usize| 0x3F80_0001_3F80_0002 + ((register * 16 + lane) as u64) * 0x100;
        vcpu.regs.xmm[register] = [value(0), value(1)];
        vcpu.regs.ymm_high[register] = [value(2), value(3)];
        vcpu.regs.zmm_high[register] = [value(4), value(5), value(6), value(7)];
    }
}

/// In 32-bit code, the prefix 66 truncates the target of a taken branch to 16
/// bits, but not the address of the next instruction (Intel SDM Vol. 2, Jcc and
/// LOOP).
#[test]
fn operand_size_truncates_only_the_target_of_a_conditional_branch() {
    const HIGH: u64 = 0x1_8000;

    // Each branch is taken for the first pair of ECX and ZF.
    let cases: [(&[u8], [(u64, u64); 2]); 6] = [
        (&[0x66, 0x75, 0x10], [(5, 0), (5, ZF)]),
        (&[0x66, 0x0F, 0x85, 0x10, 0x00], [(5, 0), (5, ZF)]),
        (&[0x66, 0xE0, 0x10], [(5, 0), (1, 0)]),
        (&[0x66, 0xE1, 0x10], [(5, ZF), (5, 0)]),
        (&[0x66, 0xE2, 0x10], [(5, 0), (1, 0)]),
        (&[0x66, 0xE3, 0x10], [(0, 0), (5, 0)]),
    ];
    for (code, states) in cases {
        let next = HIGH + code.len() as u64;
        for ((ecx, zf), expected) in states.into_iter().zip([(next + 0x10) & 0xFFFF, next]) {
            let mut vcpu = vcpu32();
            vcpu.regs.rcx = ecx;
            vcpu.regs.rflags = 2 | zf;
            step_at(&mut vcpu, HIGH, code);
            assert_eq!(vcpu.regs.rip, expected, "{code:02X?} ECX={ecx} ZF={zf:#x}");

            // Without the prefix, both addresses keep their 32 bits.
            if code[1] != 0x0F {
                let mut vcpu = vcpu32();
                vcpu.regs.rcx = ecx;
                vcpu.regs.rflags = 2 | zf;
                step_at(&mut vcpu, HIGH, &code[1..]);
                let taken = expected != next;
                let expected = next - 1 + if taken { 0x10 } else { 0 };
                assert_eq!(vcpu.regs.rip, expected, "{:02X?}", &code[1..]);
            }
        }
    }
}

/// With REX2, byte registers 4 to 7 are SPL to DIL, and the fourth bit of a
/// register number in the opcode comes from the payload.
#[test]
fn rex2_selects_byte_registers_and_registers_in_the_opcode() {
    let cases: &[(&str, &[u8], fn(&X86_64Vcpu) -> u64, u64)] = &[
        (
            "mov al, spl",
            &[0xD5, 0x00, 0x88, 0xE0],
            |cpu| cpu.regs.rax,
            0x7700 | (STACK + 0x5A) & 0xFF,
        ),
        (
            "mov r16b, 0xA5",
            &[0xD5, 0x10, 0xB0, 0xA5],
            |cpu| cpu.regs.r16,
            0x11A5,
        ),
        (
            "mov r24, imm64",
            &[0xD5, 0x19, 0xB8, 8, 7, 6, 5, 4, 3, 2, 1],
            |cpu| cpu.regs.r24,
            0x0102_0304_0506_0708,
        ),
        (
            "xchg rax, r17",
            &[0xD5, 0x18, 0x91],
            |cpu| cpu.regs.r17,
            0x7788,
        ),
        (
            "setz spl",
            &[0xD5, 0x80, 0x94, 0xC4],
            |cpu| cpu.regs.rsp,
            STACK + 1,
        ),
        (
            "movzx eax, sil",
            &[0xD5, 0x80, 0xB6, 0xC6],
            |cpu| cpu.regs.rax,
            0x99,
        ),
        (
            "add spl, 1",
            &[0xD5, 0x00, 0x80, 0xC4, 0x01],
            |cpu| cpu.regs.rsp,
            STACK + 0x5B,
        ),
        (
            "test dil, dil",
            &[0xD5, 0x00, 0x84, 0xFF],
            |cpu| cpu.regs.rflags & ZF,
            ZF,
        ),
    ];
    for &(name, code, result, expected) in cases {
        let mut cpu = vcpu();
        cpu.regs.rax = 0x7788;
        cpu.regs.rbx = 0xBB00;
        cpu.regs.rdx = 0xAA00;
        cpu.regs.rsi = 0x1199;
        cpu.regs.rdi = 0x1100;
        cpu.regs.rsp = STACK + 0x5A;
        cpu.regs.r16 = 0x1100;
        cpu.regs.rflags |= ZF;
        step(&mut cpu, code);
        cpu.materialize_flags();
        assert_eq!(result(&cpu), expected, "{name}");
        assert_eq!(cpu.regs.rip, CODE + code.len() as u64, "{name}");
    }
}

/// The operand size of near branches is 64 bits in 64-bit mode (Intel SDM
/// Vol. 1, section 6.2.4), so prefix 66h changes neither the target nor the
/// stack.
#[test]
fn near_branches_ignore_the_operand_size_prefix_in_64_bit_mode() {
    const TARGET: u64 = 0x1_0000_4000;
    // The code, the change of RSP and the return address that it pushes.
    let cases: &[(&str, &[u8], i64, Option<u64>)] = &[
        ("ret", &[0x66, 0xC3], 8, None),
        ("ret 16", &[0x66, 0xC2, 16, 0], 24, None),
        ("jmp rax", &[0x66, 0xFF, 0xE0], 0, None),
        ("jmp [rbx]", &[0x66, 0xFF, 0x23], 0, None),
        ("call rax", &[0x66, 0xFF, 0xD0], -8, Some(CODE + 3)),
    ];
    for &(name, code, change, pushed) in cases {
        let mut cpu = vcpu();
        cpu.regs.rax = TARGET;
        cpu.write_mem(DATA, TARGET, 8).unwrap();
        cpu.write_mem(STACK, TARGET, 8).unwrap();
        step(&mut cpu, code);
        assert_eq!(cpu.regs.rip, TARGET, "{name}");
        assert_eq!(cpu.regs.rsp, STACK.wrapping_add_signed(change), "{name}");
        if let Some(address) = pushed {
            assert_eq!(cpu.read_mem(STACK - 8, 8).unwrap(), address, "{name}");
        }
    }
}

/// A VEX instruction clears the bits above its vector length even if the
/// result equals the old value of the destination.
#[test]
fn vex_instructions_clear_the_upper_bits_of_an_unchanged_register() {
    let cases: &[(&str, &[u8], bool)] = &[
        ("vmovaps xmm1, xmm1", &[0xC5, 0xF8, 0x28, 0xC9], false),
        ("vmovaps ymm1, ymm1", &[0xC5, 0xFC, 0x28, 0xC9], true),
        ("vorps xmm1, xmm1, xmm1", &[0xC5, 0xF0, 0x56, 0xC9], false),
        ("vorps ymm1, ymm1, ymm1", &[0xC5, 0xF4, 0x56, 0xC9], true),
        ("vmovdqu xmm1, [rbx]", &[0xC5, 0xFA, 0x6F, 0x0B], false),
        ("vmovdqu ymm1, [rbx]", &[0xC5, 0xFE, 0x6F, 0x0B], true),
    ];
    for &(name, code, wide) in cases {
        let mut cpu = vcpu();
        fill_vectors(&mut cpu);
        let before = cpu.regs.clone();
        for (address, quadword) in (DATA..)
            .step_by(8)
            .zip([before.xmm[1], before.ymm_high[1]].concat())
        {
            cpu.write_mem(address, quadword, 8).unwrap();
        }
        step(&mut cpu, code);
        assert_eq!(cpu.regs.xmm[1], before.xmm[1], "{name}");
        let high = if wide { before.ymm_high[1] } else { [0; 2] };
        assert_eq!(cpu.regs.ymm_high[1], high, "{name}");
        assert_eq!(cpu.regs.zmm_high[1], [0; 4], "{name}");
        assert_eq!(cpu.regs.zmm_high[0], before.zmm_high[0], "{name}");
        assert_eq!(cpu.regs.zmm_high[2], before.zmm_high[2], "{name}");
    }
}

/// The load and the store opcode of a register move name the destination in
/// different ModR/M fields.
#[test]
fn register_moves_with_a_store_opcode_write_the_rm_register() {
    for (name, code) in [
        ("movups xmm1, xmm0", &[0x0F, 0x11, 0xC1][..]),
        ("movaps xmm1, xmm0", &[0x0F, 0x29, 0xC1]),
        ("movdqa xmm1, xmm0", &[0x66, 0x0F, 0x7F, 0xC1]),
    ] {
        let mut cpu = vcpu();
        fill_vectors(&mut cpu);
        let before = cpu.regs.clone();
        step(&mut cpu, code);
        assert_eq!(cpu.regs.xmm[1], before.xmm[0], "{name}");
        assert_eq!(cpu.regs.xmm[0], before.xmm[0], "{name}");
        assert_eq!(cpu.regs.ymm_high[1], before.ymm_high[1], "{name}");
    }

    // vmovss xmm1, xmm2, xmm3 with ModRM.reg = 3 and ModRM.rm = 1.
    let mut cpu = vcpu();
    fill_vectors(&mut cpu);
    let before = cpu.regs.clone();
    step(&mut cpu, &[0xC5, 0xEA, 0x11, 0xD9]);
    let low = before.xmm[2][0] & !0xFFFF_FFFF | before.xmm[3][0] & 0xFFFF_FFFF;
    assert_eq!(cpu.regs.xmm[1], [low, before.xmm[2][1]]);
    assert_eq!(cpu.regs.xmm[3], before.xmm[3]);
}

#[test]
fn vmovlhps_reads_a_source_that_is_also_the_destination() {
    let mut cpu = vcpu();
    fill_vectors(&mut cpu);
    let before = cpu.regs.clone();
    // vmovlhps xmm1, xmm2, xmm1
    step(&mut cpu, &[0xC5, 0xE8, 0x16, 0xC9]);
    assert_eq!(cpu.regs.xmm[1], [before.xmm[2][0], before.xmm[1][0]]);
    assert_eq!(cpu.regs.ymm_high[1], [0; 2]);
}

/// Intel SDM Vol. 1, Table 14-17: the first NaN of multiplicand, multiplier and
/// addend is the result, quiet and with its own sign.
#[test]
fn fused_operations_return_the_first_nan_with_its_sign() {
    const ONE: u64 = 0x3F80_0000;
    const SIGNALING: u64 = 0x7F80_1234;
    const QUIET: u64 = 0x7FC0_5678;
    // Operands xmm1, xmm2 and xmm3 of xmm2 * xmm3 + xmm1.
    let cases = [
        ([QUIET, SIGNALING, ONE], 0x7FC0_1234),
        ([QUIET, ONE, SIGNALING], 0x7FC0_1234),
        ([SIGNALING, ONE, ONE], 0x7FC0_1234),
        ([SIGNALING, QUIET, SIGNALING], QUIET),
        // Zero times infinity.
        ([ONE, 0, 0x7F80_0000], 0xFFC0_0000),
    ];
    for (name, opcode) in [
        ("vfmadd231ss", 0xB9),
        ("vfmsub231ss", 0xBB),
        ("vfnmadd231ss", 0xBD),
        ("vfnmsub231ss", 0xBF),
    ] {
        for (operands, expected) in cases {
            let mut cpu = vcpu();
            for (register, operand) in (1..).zip(operands) {
                cpu.regs.xmm[register] = [operand, 0];
            }
            step(&mut cpu, &[0xC4, 0xE2, 0x69, opcode, 0xCB]);
            assert_eq!(cpu.regs.xmm[1][0], expected, "{name} {operands:x?}");
        }
    }
}

/// A fused operation rounds once. The exact sum is 2^-31 below the middle of two
/// binary16 numbers, which is lost in binary32.
#[test]
fn fused_fp16_operations_round_once() {
    // 2^-11 * (1 + 2^-10), 1 - 2^-10 and 1 + 2^-10.
    const FACTORS: [u64; 2] = [0x1001, 0x3BFE];
    const ADDEND: u64 = 0x3C01;
    for (name, code) in [
        ("vfmadd231ph", [0x62, 0xF6, 0x6D, 0x08, 0xB8, 0xCB]),
        ("vfmaddcph", [0x62, 0xF6, 0x6E, 0x08, 0x56, 0xCB]),
    ] {
        let mut cpu = vcpu();
        cpu.regs.xmm[1] = [ADDEND, 0];
        cpu.regs.xmm[2] = [FACTORS[0], 0];
        cpu.regs.xmm[3] = [FACTORS[1], 0];
        step(&mut cpu, &code);
        assert_eq!(cpu.regs.xmm[1], [ADDEND, 0], "{name}");
    }
}

/// A conversion of binary64 to binary16 rounds once as well.
#[test]
fn binary64_to_fp16_conversions_round_once() {
    // 2^-40 below and above the middle of two binary16 numbers.
    let middle = 1.0 + 2.0f64.powi(-10) + 2.0f64.powi(-11);
    let above_even = 1.0 + 2.0f64.powi(-11) + 2.0f64.powi(-40);
    for (value, expected) in [
        (middle - 2.0f64.powi(-40), 0x3C01),
        (-middle, 0xBC02),
        (above_even, 0x3C01),
        // The largest number, and the first one that rounds to infinity.
        (65520.0 - 2.0f64.powi(-30), 0x7BFF),
        (65520.0, 0x7C00),
        // Half of the smallest number.
        (2.0f64.powi(-25), 0),
        (2.0f64.powi(-25) + 2.0f64.powi(-60), 1),
    ] {
        for (name, code) in [
            ("vcvtsd2sh", [0x62, 0xF5, 0xEF, 0x08, 0x5A, 0xCB]),
            ("vcvtpd2ph", [0x62, 0xF5, 0xFD, 0x08, 0x5A, 0xCB]),
        ] {
            let mut cpu = vcpu();
            cpu.regs.xmm[3] = [value.to_bits(), 0];
            step(&mut cpu, &code);
            assert_eq!(cpu.regs.xmm[1][0] & 0xFFFF, expected, "{name} {value:e}");
        }
    }
}

/// `{nf}` double shifts change no flags, also not those of an instruction whose
/// flags are still pending.
#[test]
fn double_shifts_with_flag_suppression_keep_the_flags() {
    for (name, code, expected) in [
        (
            "{nf} shld eax, ecx, 4",
            [0x62, 0xF4, 0x7C, 0x0C, 0x24, 0xC8, 0x04],
            0x2345_678A,
        ),
        (
            "{nf} shrd eax, ecx, 4",
            [0x62, 0xF4, 0x7C, 0x0C, 0x2C, 0xC8, 0x04],
            0xF123_4567,
        ),
    ] {
        let mut cpu = vcpu();
        cpu.regs.rdx = 0x0F;
        // add dl, 1 sets only AF.
        step(&mut cpu, &[0x80, 0xC2, 0x01]);
        cpu.regs.rax = 0x1234_5678;
        cpu.regs.rcx = 0xABCD_EFFF;
        step(&mut cpu, &code);
        cpu.materialize_flags();
        assert_eq!(cpu.regs.rflags & STATUS, 1 << 4, "{name}");
        assert_eq!(cpu.regs.rax, expected, "{name}");
    }
}

/// Outside 64-bit mode, VEX.W and EVEX.W do not select a 64-bit general
/// register.
#[test]
fn w_bit_does_not_widen_general_registers_in_32_bit_mode() {
    let mut cpu = vcpu32();
    cpu.regs.rax = 0x1122_3344_5566_7788;
    for (name, code) in [
        ("vmovd xmm0, eax", &[0xC4, 0xE1, 0xF9, 0x6E, 0xC0][..]),
        ("vmovd xmm0, eax", &[0x62, 0xF1, 0xFD, 0x08, 0x6E, 0xC0]),
    ] {
        cpu.regs.xmm[0] = [u64::MAX; 2];
        step(&mut cpu, code);
        assert_eq!(cpu.regs.xmm[0], [0x5566_7788, 0], "{name}, {code:02X?}");
    }

    // Element 3 exists only for doublewords.
    cpu.regs.xmm[1] = [0x1111_1111_0000_0000, 0x3333_3333_2222_2222];
    step(&mut cpu, &[0xC4, 0xE3, 0xF9, 0x16, 0xC8, 0x03]);
    assert_eq!(cpu.regs.rax as u32, 0x3333_3333, "vpextrd eax, xmm1, 3");
    cpu.regs.rax = 0x4444_4444;
    step(&mut cpu, &[0xC4, 0xE3, 0xF1, 0x22, 0xC0, 0x03]);
    assert_eq!(
        cpu.regs.xmm[0],
        [0x1111_1111_0000_0000, 0x4444_4444_2222_2222],
        "vpinsrd xmm0, xmm1, eax, 3"
    );
}

/// Outside 64-bit mode, the prefix fields for registers 8 to 31 have no effect
/// (Intel SDM Vol. 2, sections 2.3.5.4 and 2.3.5.6, Table 2-41 and BLENDVPD).
/// EVEX.V' has to be 1, and vector index addresses have at least 32 bits.
#[test]
fn register_extension_fields_have_no_effect_in_32_bit_mode() {
    let cases: [(&str, &[&[u8]]); 4] = [
        (
            "vpaddd xmm0, xmm1, xmm2",
            &[
                &[0xC4, 0xE1, 0x71, 0xFE, 0xC2],
                &[0xC4, 0xC1, 0x71, 0xFE, 0xC2],
                &[0xC4, 0xE1, 0x31, 0xFE, 0xC2],
            ],
        ),
        (
            "vpaddd xmm0, xmm1, xmm2 with EVEX",
            &[
                &[0x62, 0xF1, 0x75, 0x08, 0xFE, 0xC2],
                &[0x62, 0xD1, 0x75, 0x08, 0xFE, 0xC2],
                &[0x62, 0xE1, 0x75, 0x08, 0xFE, 0xC2],
                &[0x62, 0xF1, 0x35, 0x08, 0xFE, 0xC2],
            ],
        ),
        (
            "vblendvps xmm0, xmm1, xmm2, xmm3",
            &[
                &[0xC4, 0xE3, 0x71, 0x4A, 0xC2, 0x30],
                &[0xC4, 0xE3, 0x71, 0x4A, 0xC2, 0xB0],
            ],
        ),
        (
            "vpblendvb xmm0, xmm1, xmm2, xmm3",
            &[
                &[0xC4, 0xE3, 0x71, 0x4C, 0xC2, 0x30],
                &[0xC4, 0xE3, 0x71, 0x4C, 0xC2, 0xB0],
            ],
        ),
    ];
    for (name, encodings) in cases {
        let results: Vec<_> = encodings
            .iter()
            .map(|code| {
                let mut cpu = vcpu32();
                fill_vectors(&mut cpu);
                cpu.regs.xmm[3] = [0x80FF_0000_0000_8080, 0x0000_0001_8000_0000];
                let sources = [cpu.regs.xmm[1], cpu.regs.xmm[2]];
                step(&mut cpu, code);
                assert!(!sources.contains(&cpu.regs.xmm[0]), "{name}, {code:02X?}");
                cpu.regs.xmm
            })
            .collect();
        for (code, result) in encodings.iter().zip(&results) {
            assert_eq!(result, &results[0], "{name}, {code:02X?}");
        }
    }

    let undefined: [(&str, &[u8]); 2] = [
        ("EVEX.V' is 0", &[0x62, 0xF1, 0x75, 0x00, 0xFE, 0xC2]),
        (
            "vpgatherdd with a 16-bit address",
            &[0x67, 0xC4, 0xE2, 0x71, 0x90, 0x04, 0x1B],
        ),
    ];
    for (name, code) in undefined {
        let mut cpu = vcpu32();
        for (address, &byte) in (CODE..).zip(code) {
            cpu.write_mem(address, byte.into(), 1).unwrap();
        }
        cpu.regs.rip = CODE;
        let error = cpu.step().expect_err(name);
        assert!(
            error.to_string().contains("IDT entry 6 not present"),
            "{name}: {error}"
        );
        assert_eq!(cpu.regs.rip, CODE, "{name}");
    }
}

/// The operand size of 16-bit code selects the 14-byte and 94-byte images of the
/// x87 state, and the prefix 66 the images of 28 and 108 bytes (Intel SDM Vol. 2,
/// FNSTENV and FNSAVE).
#[test]
fn x87_images_have_the_operand_size_of_the_code() {
    const FILL: u8 = 0xA5;
    const CONTROL: u16 = 0x0C7F;
    // fnstenv [bx], fldenv [bx], fnsave [bx], frstor [bx]
    let images: [([u8; 2], [u8; 2], usize, usize); 2] = [
        ([0xD9, 0x37], [0xD9, 0x27], 14, 28),
        ([0xDD, 0x37], [0xDD, 0x27], 94, 108),
    ];
    for (store, load, narrow, wide) in images {
        for (prefix, length) in [(&[][..], narrow), (&[0x66][..], wide)] {
            let mut cpu = vcpu32();
            cpu.sregs.cs.db = false;
            cpu.fpu.control_word = CONTROL;
            cpu.fpu.tag_word = 0;
            cpu.fpu.st = [[0x11; 10]; 8];
            for offset in 0..128 {
                cpu.write_mem(DATA + offset, FILL.into(), 1).unwrap();
            }
            step(&mut cpu, &[prefix, &store].concat());
            let written = (0..128u64)
                .rev()
                .find(|&offset| cpu.read_mem(DATA + offset, 1).unwrap() != u64::from(FILL));
            assert_eq!(
                written.map(|offset| offset as usize + 1),
                Some(length),
                "{store:02X?} {prefix:02X?}"
            );

            cpu.fpu.init();
            step(&mut cpu, &[prefix, &load].concat());
            assert_eq!(cpu.fpu.control_word, CONTROL, "{load:02X?} {prefix:02X?}");
            assert_eq!(cpu.fpu.tag_word, 0, "{load:02X?} {prefix:02X?}");
        }
    }
}

/// "FrameTemp := ESP" for a 32-bit operand, also with a 16-bit stack pointer,
/// which leaves the upper half of ESP alone (Intel SDM Vol. 2A, ENTER).
#[test]
fn enter_copies_the_stack_pointer_with_the_operand_size() {
    const UPPER_SP: u64 = 0x7654_0000;
    const UPPER_BP: u64 = 0x1234_0000;
    for (bytes, prefix) in [(4, &[][..]), (2, &[0x66])] {
        for nesting in [0, 1, 3] {
            let mut cpu = vcpu32();
            cpu.sregs.ss.db = false;
            cpu.regs.rsp = UPPER_SP | STACK;
            cpu.regs.rbp = UPPER_BP | (STACK + 0x100);
            step(&mut cpu, &[prefix, &[0xC8, 0x10, 0, nesting]].concat());

            let label = format!("{bytes} bytes, {nesting} levels");
            let frame = STACK - bytes;
            let last_push = frame - u64::from(nesting) * bytes;
            assert_eq!(cpu.regs.rsp, UPPER_SP | (last_push - 0x10), "{label}");
            let upper = if bytes == 4 { UPPER_SP } else { UPPER_BP };
            assert_eq!(cpu.regs.rbp, upper | frame, "{label}");
            if nesting != 0 {
                let pushed = cpu.read_mem(last_push, bytes as u8).unwrap();
                let expected = if bytes == 4 { UPPER_SP | frame } else { frame };
                assert_eq!(pushed, expected, "{label}");
            }
        }
    }
}

/// MOV SS and POP SS inhibit interrupts for one instruction, and LSS does not
/// (Intel SDM Vol. 3, 7.8.3).
#[test]
fn lss_does_not_inhibit_interrupts() {
    let cases: [(&str, &[u8], bool); 3] = [
        ("mov ss, ax", &[0x8E, 0xD0], true),
        ("pop ss", &[0x17], true),
        ("lss sp, [bx]", &[0x0F, 0xB2, 0x27], false),
    ];
    for (name, code, inhibits) in cases {
        let mut cpu = vcpu32();
        cpu.sregs.cr0 &= !1;
        cpu.sregs.cs.db = false;
        cpu.sregs.ss.db = false;
        cpu.regs.rax = 0x40;
        cpu.write_mem(STACK, 0x40, 2).unwrap();
        cpu.write_mem(DATA, 0x0040_0100, 4).unwrap();
        step(&mut cpu, code);
        assert_eq!(cpu.sregs.ss.base, 0x400, "{name}");
        assert_eq!(cpu.interrupt_inhibit, inhibits, "{name}");
    }
}

/// Components whose XSTATE_BV bit is clear get their initial state. MXCSR comes
/// from the area whenever SSE or AVX state is requested (Intel SDM Vol. 1,
/// section 13.8.1).
#[test]
fn xrstor_initializes_the_components_that_the_area_lacks() {
    const PKRU: u64 = 1 << 9;
    let mut cpu = vcpu();
    cpu.sregs.cr4 |= 1 << 9 | 1 << 18;
    cpu.xcr0 = 7 | PKRU;
    fill_vectors(&mut cpu);
    cpu.pkru = 0x5555_5554;
    cpu.fpu.control_word = 0x27F;
    cpu.fpu.tag_word = 0;
    for offset in (0..4096).step_by(8) {
        cpu.write_mem(DATA + offset, 0, 8).unwrap();
    }
    cpu.write_mem(DATA + 24, 0x3F80, 4).unwrap();
    cpu.regs.rax = cpu.xcr0;
    cpu.regs.rdx = 0;
    let untouched = cpu.regs.zmm_high;
    // xrstor [rbx]
    step(&mut cpu, &[0x0F, 0xAE, 0x2B]);
    assert_eq!(cpu.fpu.control_word, 0x37F);
    assert_eq!(cpu.fpu.tag_word, 0xFFFF);
    assert_eq!(cpu.regs.xmm, [[0; 2]; 16]);
    assert_eq!(cpu.regs.ymm_high, [[0; 2]; 16]);
    assert_eq!(cpu.regs.zmm_high, untouched);
    assert_eq!(cpu.mxcsr, 0x3F80);
    assert_eq!(cpu.pkru, 0);

    // The area holds PKRU at offset A80h. The other components keep their state
    // because the instruction does not request them.
    cpu.write_mem(DATA + 0xA80, 0xAAAA_AAA8, 4).unwrap();
    cpu.write_mem(DATA + 512, PKRU, 8).unwrap();
    cpu.regs.rax = PKRU;
    fill_vectors(&mut cpu);
    let vectors = cpu.regs.xmm;
    step(&mut cpu, &[0x0F, 0xAE, 0x2B]);
    assert_eq!(cpu.pkru, 0xAAAA_AAA8);
    assert_eq!(cpu.regs.xmm, vectors);
}
