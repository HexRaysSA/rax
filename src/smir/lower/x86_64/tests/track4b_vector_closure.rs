//! Track 4B tests:
//! - Fixes for legacy 128-bit `F32` `MOVQ` (`0F 6F`) -> `MOVAPS` (`0F 28`) across
//!   `VAdd`/`VSub`/`VMax`/`VDiv`/`VMul` and destructive `dst == src2` aliasing;
//! - Full `I8`/`I16`/`I32`/`I64` unhinted VEX/EVEX `VAdd`/`VSub`/`VMax`;
//! - Non-AVX-512 AVX2 native lowering for `I64` `VMin`/`VMax`/`VMul`/`VUnary::Abs`/
//!   `VShift::Asr` and `I8` `VMul` across V128 and V256.

use super::*;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{
    ArchReg, FunctionId, ShiftOp, SrcOperand, VReg, VecElementType, VecUnaryOp, X86Reg,
};
use crate::smir::ir::{FunctionBuilder, Terminator};
use crate::smir::lower::SmirLowerer;
use crate::smir::lower::x86_64::avx10::X86HostVectorCaps;

fn xmm(n: u8) -> VReg {
    VReg::Arch(ArchReg::X86(X86Reg::Xmm(n)))
}

fn ymm(n: u8) -> VReg {
    VReg::Arch(ArchReg::X86(X86Reg::Ymm(n)))
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod exec_tests {
    use super::*;
    use crate::smir::lower::runtime::{ExecMem, GuestRegs, X86_VECTOR_STATE_YMM16};

    fn run_baseline(func: &crate::smir::ir::SmirFunction, regs: &mut GuestRegs) {
        let mut lowerer = X86_64Lowerer::new();
        lowerer.set_host_vector_caps(X86HostVectorCaps::baseline());
        let lowered = lowerer.lower_function(func).expect("lower function");
        let code = lowerer.finalize().expect("finalize");
        let exec = ExecMem::new(&code).expect("ExecMem");
        exec.run(lowered.entry_offset, regs);
    }

    fn pack_f32x4(v: [f32; 4]) -> [u64; 2] {
        let lo = (v[0].to_bits() as u64) | ((v[1].to_bits() as u64) << 32);
        let hi = (v[2].to_bits() as u64) | ((v[3].to_bits() as u64) << 32);
        [lo, hi]
    }

    fn unpack_f32x4(w: &[u64]) -> [f32; 4] {
        [
            f32::from_bits(w[0] as u32),
            f32::from_bits((w[0] >> 32) as u32),
            f32::from_bits(w[1] as u32),
            f32::from_bits((w[1] >> 32) as u32),
        ]
    }

    #[test]
    fn f32_non_aliased_and_dst_eq_src2_aliasing_live() {
        // Exercises all 5 fixed F32 non-aliased `dst != src1` paths (previously
        // miscompiled as MMX MOVQ 0F 6F!) AND destructive `dst == src2 && dst != src1`.
        let mut b = FunctionBuilder::new(FunctionId(10), 0x1000);
        // Non-aliased dst != src1 (all 4 f32 lanes must compute accurately, incl. upper 64 bits!)
        b.push_op(
            0x1000,
            OpKind::VAdd {
                dst: xmm(2),
                src1: xmm(0),
                src2: xmm(1),
                elem: VecElementType::F32,
                lanes: 4,
            },
        );
        b.push_op(
            0x1004,
            OpKind::VSub {
                dst: xmm(3),
                src1: xmm(0),
                src2: xmm(1),
                elem: VecElementType::F32,
                lanes: 4,
            },
        );
        b.push_op(
            0x1008,
            OpKind::VMax {
                dst: xmm(4),
                src1: xmm(0),
                src2: xmm(1),
                elem: VecElementType::F32,
                lanes: 4,
            },
        );
        b.push_op(
            0x100c,
            OpKind::VDiv {
                dst: xmm(5),
                src1: xmm(0),
                src2: xmm(1),
                elem: VecElementType::F32,
                lanes: 4,
            },
        );
        b.push_op(
            0x1010,
            OpKind::VMul {
                dst: xmm(6),
                src1: xmm(0),
                src2: xmm(1),
                elem: VecElementType::F32,
                lanes: 4,
            },
        );
        // Destructive dst == src2 && dst != src1 for non-commutative VSub & VDiv!
        b.push_op(
            0x1014,
            OpKind::VSub {
                dst: xmm(7),
                src1: xmm(0),
                src2: xmm(7),
                elem: VecElementType::F32,
                lanes: 4,
            },
        );
        b.push_op(
            0x1018,
            OpKind::VDiv {
                dst: xmm(8),
                src1: xmm(0),
                src2: xmm(8),
                elem: VecElementType::F32,
                lanes: 4,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });
        let func = b.finish();

        let mut regs = GuestRegs::default();
        regs.rflags = 0x8D5;
        regs.mxcsr = 0x1F80;
        regs.vector_active = X86_VECTOR_STATE_YMM16;
        let a = pack_f32x4([10.0, 20.0, 30.0, 40.0]);
        let c = pack_f32x4([2.0, 4.0, 5.0, 8.0]);
        regs.zmm[0][0..2].copy_from_slice(&a);
        regs.zmm[1][0..2].copy_from_slice(&c);
        regs.zmm[7][0..2].copy_from_slice(&c);
        regs.zmm[8][0..2].copy_from_slice(&c);
        // Poison destination registers to catch any partial/MMX overwrite.
        for r in 2..=6 {
            regs.zmm[r][0] = 0xDEAD_BEEF_CAFE_BABE;
            regs.zmm[r][1] = 0x1234_5678_9ABC_DEF0;
        }

        run_baseline(&func, &mut regs);

        assert_eq!(unpack_f32x4(&regs.zmm[2]), [12.0, 24.0, 35.0, 48.0]);
        assert_eq!(unpack_f32x4(&regs.zmm[3]), [8.0, 16.0, 25.0, 32.0]);
        assert_eq!(unpack_f32x4(&regs.zmm[4]), [10.0, 20.0, 30.0, 40.0]);
        assert_eq!(unpack_f32x4(&regs.zmm[5]), [5.0, 5.0, 6.0, 5.0]);
        assert_eq!(unpack_f32x4(&regs.zmm[6]), [20.0, 80.0, 150.0, 320.0]);
        assert_eq!(
            unpack_f32x4(&regs.zmm[7]),
            [8.0, 16.0, 25.0, 32.0],
            "VSub dst == src2 must compute src1 - src2, not 0"
        );
        assert_eq!(
            unpack_f32x4(&regs.zmm[8]),
            [5.0, 5.0, 6.0, 5.0],
            "VDiv dst == src2 must compute src1 / src2, not 1"
        );
        assert_eq!(regs.rflags, 0x8D5);
    }

    #[test]
    fn vadd_vsub_vmax_full_integer_v256_live() {
        let mut b = FunctionBuilder::new(FunctionId(11), 0x2000);
        // VAdd I8x32, I16x16, I64x4
        b.push_op(
            0x2000,
            OpKind::VAdd {
                dst: ymm(2),
                src1: ymm(0),
                src2: ymm(1),
                elem: VecElementType::I8,
                lanes: 32,
            },
        );
        b.push_op(
            0x2004,
            OpKind::VAdd {
                dst: ymm(3),
                src1: ymm(0),
                src2: ymm(1),
                elem: VecElementType::I16,
                lanes: 16,
            },
        );
        b.push_op(
            0x2008,
            OpKind::VAdd {
                dst: ymm(4),
                src1: ymm(0),
                src2: ymm(1),
                elem: VecElementType::I64,
                lanes: 4,
            },
        );
        // VSub I8x32, I16x16, I64x4
        b.push_op(
            0x200c,
            OpKind::VSub {
                dst: ymm(5),
                src1: ymm(0),
                src2: ymm(1),
                elem: VecElementType::I8,
                lanes: 32,
            },
        );
        b.push_op(
            0x2010,
            OpKind::VSub {
                dst: ymm(6),
                src1: ymm(0),
                src2: ymm(1),
                elem: VecElementType::I16,
                lanes: 16,
            },
        );
        b.push_op(
            0x2014,
            OpKind::VSub {
                dst: ymm(7),
                src1: ymm(0),
                src2: ymm(1),
                elem: VecElementType::I64,
                lanes: 4,
            },
        );
        // VMax unsigned I8x32, I16x16, I32x8, I64x4
        b.push_op(
            0x2018,
            OpKind::VMax {
                dst: ymm(8),
                src1: ymm(0),
                src2: ymm(1),
                elem: VecElementType::I8,
                lanes: 32,
            },
        );
        b.push_op(
            0x201c,
            OpKind::VMax {
                dst: ymm(9),
                src1: ymm(0),
                src2: ymm(1),
                elem: VecElementType::I16,
                lanes: 16,
            },
        );
        b.push_op(
            0x2020,
            OpKind::VMax {
                dst: ymm(10),
                src1: ymm(0),
                src2: ymm(1),
                elem: VecElementType::I32,
                lanes: 8,
            },
        );
        b.push_op(
            0x2024,
            OpKind::VMax {
                dst: ymm(11),
                src1: ymm(0),
                src2: ymm(1),
                elem: VecElementType::I64,
                lanes: 4,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });
        let func = b.finish();

        let a: [u64; 4] = [
            0xFF80_7F01_00FF_1020,
            0x8000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x7FFF_FFFF_FFFF_FFFF,
        ];
        let c: [u64; 4] = [
            0x0180_01FF_FF01_F0E0,
            0x7FFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFF,
            0x8000_0000_0000_0000,
        ];

        let mut regs = GuestRegs::default();
        regs.rflags = 0x246;
        regs.vector_active = X86_VECTOR_STATE_YMM16;
        regs.zmm[0][0..4].copy_from_slice(&a);
        regs.zmm[1][0..4].copy_from_slice(&c);

        run_baseline(&func, &mut regs);

        // Verify lane-by-lane against reference Rust arithmetic.
        let mut a_bytes = [0u8; 32];
        let mut c_bytes = [0u8; 32];
        for i in 0..4 {
            a_bytes[i * 8..(i + 1) * 8].copy_from_slice(&a[i].to_le_bytes());
            c_bytes[i * 8..(i + 1) * 8].copy_from_slice(&c[i].to_le_bytes());
        }
        let to_bytes = |z: &[u64; 8]| -> [u8; 32] {
            let mut out = [0u8; 32];
            for i in 0..4 {
                out[i * 8..(i + 1) * 8].copy_from_slice(&z[i].to_le_bytes());
            }
            out
        };

        let add8 = to_bytes(&regs.zmm[2]);
        let sub8 = to_bytes(&regs.zmm[5]);
        let max8 = to_bytes(&regs.zmm[8]);
        for i in 0..32 {
            assert_eq!(add8[i], a_bytes[i].wrapping_add(c_bytes[i]), "add8[{i}]");
            assert_eq!(sub8[i], a_bytes[i].wrapping_sub(c_bytes[i]), "sub8[{i}]");
            assert_eq!(max8[i], a_bytes[i].max(c_bytes[i]), "max8[{i}]");
        }
        let add16 = to_bytes(&regs.zmm[3]);
        let sub16 = to_bytes(&regs.zmm[6]);
        let max16 = to_bytes(&regs.zmm[9]);
        for i in 0..16 {
            let av = u16::from_le_bytes([a_bytes[2 * i], a_bytes[2 * i + 1]]);
            let cv = u16::from_le_bytes([c_bytes[2 * i], c_bytes[2 * i + 1]]);
            assert_eq!(
                u16::from_le_bytes([add16[2 * i], add16[2 * i + 1]]),
                av.wrapping_add(cv)
            );
            assert_eq!(
                u16::from_le_bytes([sub16[2 * i], sub16[2 * i + 1]]),
                av.wrapping_sub(cv)
            );
            assert_eq!(
                u16::from_le_bytes([max16[2 * i], max16[2 * i + 1]]),
                av.max(cv)
            );
        }
        let max32 = to_bytes(&regs.zmm[10]);
        for i in 0..8 {
            let av = u32::from_le_bytes(a_bytes[4 * i..4 * i + 4].try_into().unwrap());
            let cv = u32::from_le_bytes(c_bytes[4 * i..4 * i + 4].try_into().unwrap());
            assert_eq!(
                u32::from_le_bytes(max32[4 * i..4 * i + 4].try_into().unwrap()),
                av.max(cv)
            );
        }
        for i in 0..4 {
            assert_eq!(regs.zmm[4][i], a[i].wrapping_add(c[i]), "add64[{i}]");
            assert_eq!(regs.zmm[7][i], a[i].wrapping_sub(c[i]), "sub64[{i}]");
            assert_eq!(regs.zmm[11][i], a[i].max(c[i]), "max64u[{i}]");
        }
        assert_eq!(regs.rflags, 0x246);
    }

    #[test]
    fn non_avx512_avx2_i64_vmin_vmul_vabs_vasr_and_i8_vmul_live() {
        let mut b = FunctionBuilder::new(FunctionId(12), 0x3000);
        // VMin I64x4 signed & unsigned
        b.push_op(
            0x3000,
            OpKind::VMin {
                dst: ymm(2),
                src1: ymm(0),
                src2: ymm(1),
                elem: VecElementType::I64,
                lanes: 4,
                signed: true,
            },
        );
        b.push_op(
            0x3004,
            OpKind::VMin {
                dst: ymm(3),
                src1: ymm(0),
                src2: ymm(1),
                elem: VecElementType::I64,
                lanes: 4,
                signed: false,
            },
        );
        // VMul I8x32
        b.push_op(
            0x3008,
            OpKind::VMul {
                dst: ymm(4),
                src1: ymm(0),
                src2: ymm(1),
                elem: VecElementType::I8,
                lanes: 32,
            },
        );
        // VMul I64x4 (with dst == src1 aliasing on ymm(5)!)
        b.push_op(
            0x300c,
            OpKind::VMul {
                dst: ymm(5),
                src1: ymm(5),
                src2: ymm(1),
                elem: VecElementType::I64,
                lanes: 4,
            },
        );
        // VUnary::Abs I64x4 (in-place dst == src on ymm(6)!)
        b.push_op(
            0x3010,
            OpKind::VUnary {
                dst: ymm(6),
                src: ymm(6),
                elem: VecElementType::I64,
                lanes: 4,
                op: VecUnaryOp::Abs,
            },
        );
        // VShift::Asr I64x4 by 13 (distinct) and by 63 (in-place on ymm(8)!) and by 0 (ymm(9))
        b.push_op(
            0x3014,
            OpKind::VShift {
                dst: ymm(7),
                src: ymm(0),
                amount: SrcOperand::Imm(13),
                shift: ShiftOp::Asr,
                elem: VecElementType::I64,
                lanes: 4,
            },
        );
        b.push_op(
            0x3018,
            OpKind::VShift {
                dst: ymm(8),
                src: ymm(8),
                amount: SrcOperand::Imm(63),
                shift: ShiftOp::Asr,
                elem: VecElementType::I64,
                lanes: 4,
            },
        );
        b.push_op(
            0x301c,
            OpKind::VShift {
                dst: ymm(9),
                src: ymm(0),
                amount: SrcOperand::Imm(0),
                shift: ShiftOp::Asr,
                elem: VecElementType::I64,
                lanes: 4,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });
        let func = b.finish();

        let a: [u64; 4] = [
            0x8000_0000_0000_0000, // i64::MIN
            (-42i64) as u64,
            0x0000_0001_0000_0003,
            0x7FFF_FFFF_FFFF_FFFF, // i64::MAX
        ];
        let c: [u64; 4] = [
            0x7FFF_FFFF_FFFF_FFFF,
            42u64,
            0x0000_0002_0000_0005,
            0xFFFF_FFFF_FFFF_FFFF, // -1 / u64::MAX
        ];
        let sentinel: [u64; 4] = [0xA1A2_A3A4_A5A6_A7A8, 0xB1, 0xC2, 0xD3];

        let mut regs = GuestRegs::default();
        regs.rflags = 0x8D5;
        regs.vector_active = X86_VECTOR_STATE_YMM16;
        regs.zmm[0][0..4].copy_from_slice(&a);
        regs.zmm[1][0..4].copy_from_slice(&c);
        regs.zmm[5][0..4].copy_from_slice(&a);
        regs.zmm[6][0..4].copy_from_slice(&a);
        regs.zmm[8][0..4].copy_from_slice(&a);
        // Untouched YMM10..15 must remain intact despite internal scratch pushes/pops!
        for r in 10..16 {
            regs.zmm[r][0..4].copy_from_slice(&sentinel);
        }

        run_baseline(&func, &mut regs);

        let mut a_bytes = [0u8; 32];
        let mut c_bytes = [0u8; 32];
        let mut mul8_bytes = [0u8; 32];
        for i in 0..4 {
            a_bytes[i * 8..(i + 1) * 8].copy_from_slice(&a[i].to_le_bytes());
            c_bytes[i * 8..(i + 1) * 8].copy_from_slice(&c[i].to_le_bytes());
            mul8_bytes[i * 8..(i + 1) * 8].copy_from_slice(&regs.zmm[4][i].to_le_bytes());
        }
        for i in 0..32 {
            assert_eq!(
                mul8_bytes[i],
                a_bytes[i].wrapping_mul(c_bytes[i]),
                "mul8[{i}]"
            );
        }
        for i in 0..4 {
            assert_eq!(
                regs.zmm[2][i],
                (a[i] as i64).min(c[i] as i64) as u64,
                "vmin_s64[{i}]"
            );
            assert_eq!(regs.zmm[3][i], a[i].min(c[i]), "vmin_u64[{i}]");
            assert_eq!(regs.zmm[5][i], a[i].wrapping_mul(c[i]), "vmul64[{i}]");
            assert_eq!(
                regs.zmm[6][i],
                (a[i] as i64).wrapping_abs() as u64,
                "vabs64[{i}]"
            );
            assert_eq!(regs.zmm[7][i], ((a[i] as i64) >> 13) as u64, "vasr13[{i}]");
            assert_eq!(regs.zmm[8][i], ((a[i] as i64) >> 63) as u64, "vasr63[{i}]");
            assert_eq!(regs.zmm[9][i], a[i], "vasr0[{i}]");
        }
        assert_eq!(regs.zmm[0][0..4], a, "src1 YMM0 must not be clobbered");
        assert_eq!(regs.zmm[1][0..4], c, "src2 YMM1 must not be clobbered");
        for r in 10..16 {
            assert_eq!(regs.zmm[r][0..4], sentinel, "untouched YMM{r} must survive");
        }
        assert_eq!(regs.rflags, 0x8D5);
    }
}
