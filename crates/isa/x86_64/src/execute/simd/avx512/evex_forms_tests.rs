//! Direct-execution regressions for single EVEX forms.

use std::sync::Arc;

use vm_memory::{GuestAddress, GuestMemoryMmap};

use super::{read_reg_bytes, write_vec_vl};
use crate::cpu::X86_64Vcpu;

const CODE: u64 = 0x1000;
const DATA: u64 = 0x3000;

fn vcpu() -> X86_64Vcpu {
    let memory =
        Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
    let mut vcpu = X86_64Vcpu::new(0, memory);
    vcpu.sregs.efer = 1 << 10;
    vcpu.sregs.cs.l = true;
    vcpu.sregs.cs.db = false;
    vcpu.regs.rbx = DATA;
    vcpu
}

fn step(vcpu: &mut X86_64Vcpu, code: &[u8]) {
    for (address, &byte) in (CODE..).zip(code) {
        vcpu.write_mem(address, byte.into(), 1).unwrap();
    }
    vcpu.regs.rip = CODE;
    assert!(vcpu.step().unwrap().is_none(), "{code:02X?}");
    assert_eq!(vcpu.regs.rip, CODE + code.len() as u64, "{code:02X?}");
}

fn set(vcpu: &mut X86_64Vcpu, register: u8, dword: impl Fn(u32) -> u32) {
    let mut bytes = [0u8; 64];
    for lane in 0..16 {
        bytes[lane * 4..lane * 4 + 4].copy_from_slice(&dword(lane as u32).to_le_bytes());
    }
    write_vec_vl(vcpu, register, 64, &bytes);
}

fn dwords(vcpu: &X86_64Vcpu, register: u8) -> [u32; 16] {
    let bytes = read_reg_bytes(vcpu, register, 64);
    std::array::from_fn(|lane| {
        u32::from_le_bytes(bytes[lane * 4..lane * 4 + 4].try_into().unwrap())
    })
}

#[test]
fn scalar_move_with_the_store_opcode_writes_the_rm_register() {
    for (opcode, destination, source) in [(0x10u8, 2, 1), (0x11, 1, 2)] {
        let mut vcpu = vcpu();
        set(&mut vcpu, 1, |lane| 0x100 + lane);
        set(&mut vcpu, 2, |lane| 0x200 + lane);
        set(&mut vcpu, 3, |lane| 0x300 + lane);
        // vmovss with vvvv = xmm3, ModRM.reg = xmm2 and ModRM.rm = xmm1.
        step(&mut vcpu, &[0x62, 0xF1, 0x66, 0x08, opcode, 0xD1]);
        let low = u32::from(source) * 0x100;
        let mut expected = [0; 16];
        expected[..4].copy_from_slice(&[low, 0x301, 0x302, 0x303]);
        assert_eq!(dwords(&vcpu, destination), expected, "opcode {opcode:#x}");
        let kept = std::array::from_fn(|lane| low + lane as u32);
        assert_eq!(dwords(&vcpu, source), kept, "opcode {opcode:#x}");
    }
}

#[test]
fn vcvtps2ph_rounds_by_its_immediate_and_records_status() {
    // 1 + 2^-13 lies between two half-precision values.
    const INEXACT: u32 = 0x3F80_0400;
    const PRECISION: u32 = 1 << 5;
    for (immediate, mxcsr, expected) in [
        (0u8, 0x1F80u32, 0x3C00u16),
        (1, 0x1F80, 0x3C00),
        (2, 0x1F80, 0x3C01),
        (3, 0x1F80, 0x3C00),
        (4, 0x1F80, 0x3C00),
        (4, 0x1F80 | (2 << 13), 0x3C01),
    ] {
        for sae in [false, true] {
            let mut vcpu = vcpu();
            vcpu.mxcsr = mxcsr;
            set(&mut vcpu, 2, |_| INEXACT);
            set(&mut vcpu, 1, |_| u32::MAX);
            // vcvtps2ph ymm1, zmm2, imm8. {sae} implies 512 bits.
            let last = if sae { 0x18 } else { 0x48 };
            step(&mut vcpu, &[0x62, 0xF3, 0x7D, last, 0x1D, 0xD1, immediate]);
            let mut lanes = [0; 16];
            lanes[..8].fill(u32::from(expected) * 0x1_0001);
            assert_eq!(dwords(&vcpu, 1), lanes, "immediate {immediate} sae {sae}");
            let status = if sae { 0 } else { PRECISION };
            assert_eq!(vcpu.mxcsr, mxcsr | status, "immediate {immediate}");
        }
    }
}

#[test]
fn vcvtps2ph_stores_only_the_selected_elements() {
    let mut vcpu = vcpu();
    vcpu.regs.k[1] = 0b1010;
    vcpu.write_mem(DATA, 0x1111_2222_3333_4444, 8).unwrap();
    set(&mut vcpu, 2, |_| 0x3F80_0000);
    // vcvtps2ph [rbx]{k1}, xmm2, 0
    step(&mut vcpu, &[0x62, 0xF3, 0x7D, 0x09, 0x1D, 0x13, 0]);
    assert_eq!(vcpu.read_mem(DATA, 8).unwrap(), 0x3C00_2222_3C00_4444);
}

#[test]
fn bf16_conversions_scale_and_repeat_a_broadcast_dword() {
    let mut vcpu = vcpu();
    vcpu.write_mem(DATA, 0x4000_0000_3F80_0000, 8).unwrap();
    set(&mut vcpu, 2, |_| 0x4080_0000);
    // vcvtneps2bf16 xmm1, dword ptr [rbx + 4]{1to4}
    step(&mut vcpu, &[0x62, 0xF2, 0x7E, 0x18, 0x72, 0x4B, 1]);
    let mut expected = [0; 16];
    expected[..2].fill(0x4000_4000);
    assert_eq!(dwords(&vcpu, 1), expected);
    // vcvtne2ps2bf16 xmm1, xmm2, dword ptr [rbx + 4]{1to4}
    step(&mut vcpu, &[0x62, 0xF2, 0x6F, 0x18, 0x72, 0x4B, 1]);
    expected[2..4].fill(0x4080_4080);
    assert_eq!(dwords(&vcpu, 1), expected);
}

#[test]
fn complex_products_keep_the_sign_of_a_zero() {
    // The first factor is -1 + 0i. The second one is zero, with a sign of the
    // imaginary part that makes the last term of the real part -0 as well.
    for (prefix, second) in [(0x6Eu8, 0u32), (0x6F, 0x8000_0000)] {
        let mut vcpu = vcpu();
        set(&mut vcpu, 2, |_| 0xBC00);
        set(&mut vcpu, 3, |_| second);
        // vfmulcph or vfcmulcph xmm1, xmm2, xmm3
        step(&mut vcpu, &[0x62, 0xF6, prefix, 0x08, 0xD6, 0xCB]);
        let mut expected = [0; 16];
        expected[..4].fill(0x8000);
        assert_eq!(dwords(&vcpu, 1), expected, "prefix {prefix:#x}");
    }
}

/// The tuple type Tuple1_4X scales an 8-bit displacement by 16.
#[test]
fn four_step_instructions_scale_their_displacement_by_the_operand_size() {
    // Four steps that each add 1 * 1, to zero.
    for (name, code, element, expected) in [
        (
            "v4fmaddps zmm1, zmm4+3, [rbx + 16]",
            [0x62, 0xF2, 0x5F, 0x48, 0x9A, 0x4B, 1],
            1.0f32.to_bits(),
            4.0f32.to_bits(),
        ),
        (
            "vp4dpwssd zmm1, zmm4+3, [rbx + 16]",
            [0x62, 0xF2, 0x5F, 0x48, 0x52, 0x4B, 1],
            1,
            4,
        ),
    ] {
        let mut vcpu = vcpu();
        vcpu.set_xeon_phi_avx512_enabled(true);
        for register in 4..8 {
            set(&mut vcpu, register, |_| element);
        }
        for lane in 0..4 {
            vcpu.write_mem(DATA + 16 + 4 * lane, element.into(), 4)
                .unwrap();
        }
        step(&mut vcpu, &code);
        assert_eq!(dwords(&vcpu, 1), [expected; 16], "{name}");
    }
}

#[test]
fn a_nan_operand_hides_the_denormal_status_of_a_comparison() {
    const DENORMAL: u32 = 1;
    for (nan, opcode, status) in [
        (0x7FC0_0000u32, 0x2Eu8, 0),
        (0x7FC0_0000, 0x2F, 1),
        (0x7F80_0001, 0x2E, 1),
    ] {
        let mut vcpu = vcpu();
        vcpu.mxcsr = 0x1F80;
        set(&mut vcpu, 1, |_| nan);
        set(&mut vcpu, 2, |_| DENORMAL);
        // vucomiss or vcomiss xmm1, xmm2
        step(&mut vcpu, &[0x62, 0xF1, 0x7C, 0x08, opcode, 0xCA]);
        assert_eq!(vcpu.mxcsr, 0x1F80 | status, "{nan:#x} opcode {opcode:#x}");
    }
}
