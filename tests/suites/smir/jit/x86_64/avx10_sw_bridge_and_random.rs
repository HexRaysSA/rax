//! Track 3B end-to-end verification tests for:
//! - Software `RDRAND`/`RDSEED` lowering when host caps are absent
//!   (`X86HostScalarCaps::baseline()`), across `W16`/`W32`/`W64` and ordinary +
//!   state-backed (`RSP`/`RBP`/`R16`) destinations.
//! - Host-adaptive AVX-512 / AVX10 / VNNI software bridge (`avx10/sw_bridge.rs`)
//!   running live under `set_jit_strict_host(true)` and `RAX_JIT_VERIFY=1` on
//!   non-AVX-512 x86-64 hosts with bit-exact `ZMM0..31`, `K0..7`, `MXCSR`, and
//!   `GPR` parity.

use super::*;
use rax::smir::interpret::{BlockResult, SmirInterpreter};
use rax::smir::ir::context::SmirContext;
use rax::smir::ir::memory::FlatMemory;
use rax::smir::ir::ops::{OpKind, SmirOp, X86SatFpFormat};
use rax::smir::ir::types::{
    ArchReg, Avx10FP16Op, BlockId, FpRoundMode, FunctionId, OpId, OpWidth, VReg, VecElementType,
    VecWidth, X86NarrowMode, X86Reg,
};
use rax::smir::ir::{SmirBlock, SmirFunction, Terminator};
use rax::smir::lower::runtime::{ExecMem, GuestRegs};
use rax::smir::lower::x86_64::avx10::{Avx10Lowerer, X86HostVectorCaps};
use rax::smir::lower::x86_64::{X86_64Lowerer, X86HostScalarCaps};
use rax::smir::lower::{CodeBuffer, SmirLowerer};

const CODE_ADDR: u64 = LOAD_ADDR;
const STACK_ADDR: u64 = 0x8000;

fn make_long_mode_vcpu(code: &[u8], entry: u64, rsp: u64) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let region = MmapRegion::new(MEM_SIZE as usize).unwrap();
    let guest_region = GuestRegionMmap::new(region, GuestAddress(0)).unwrap();
    let memory = Arc::new(GuestMemoryMmap::from_regions(vec![guest_region]).unwrap());
    memory.write_slice(code, GuestAddress(entry)).unwrap();

    let mut regs = Registers::default();
    regs.rip = entry;
    regs.rsp = rsp;
    regs.rflags = 0x2;

    let mut sregs = SystemRegisters::default();
    sregs.cr0 = 0x21; // PE | NE
    sregs.cr4 = 0x620 | (1 << 18); // PAE | OSFXSR | OSXMMEXCPT | OSXSAVE
    sregs.efer = 0x500; // LME | LMA
    sregs.cs.selector = 0x08;
    sregs.cs.l = true;
    sregs.cs.present = true;
    sregs.cs.s = true;
    sregs.cs.type_ = 0xB;
    sregs.ss.selector = 0x10;
    sregs.ss.present = true;
    sregs.ss.s = true;
    sregs.ss.type_ = 0x3;

    let mut vcpu = X86_64Vcpu::new(0, memory.clone());
    vcpu.set_regs(&regs).unwrap();
    vcpu.set_sregs(&sregs).unwrap();
    vcpu.set_jit_mem(true);
    vcpu.set_jit_call(true);
    (vcpu, memory)
}

fn step_direct_to_hlt(cpu: &mut X86_64Vcpu, max_steps: u64) {
    for _ in 0..max_steps {
        match cpu.step_with_faults().expect("direct step") {
            Some(VcpuExit::Hlt) => return,
            Some(other) => panic!("unexpected direct exit: {other:?}"),
            None => {}
        }
    }
    panic!("direct execution did not reach HLT within {max_steps} steps");
}

fn run_to_hlt(cpu: &mut X86_64Vcpu, hlt_end_pc: u64) {
    for _ in 0..10_000 {
        let exit = cpu.run().expect("jit run");
        assert!(matches!(exit, VcpuExit::Hlt), "unexpected exit: {exit:?}");
        if cpu.current_pc() == hlt_end_pc {
            return;
        }
    }
    panic!("JIT execution did not reach HLT end PC {hlt_end_pc:#x}");
}

fn emit_dec_ecx_jnz(code: &mut Vec<u8>, loop_off: usize) {
    code.extend_from_slice(&[0xFF, 0xC9]); // dec ecx
    let rel32 = (loop_off as i32) - (code.len() as i32 + 6);
    code.extend_from_slice(&[0x0F, 0x85]); // jnz rel32
    code.extend_from_slice(&rel32.to_le_bytes());
}

fn encode_avx10_op(op: &OpKind) -> Vec<u8> {
    let lowerer = Avx10Lowerer::new();
    let mut buf = CodeBuffer::new();
    lowerer
        .try_lower(op, &mut buf)
        .unwrap_or_else(|| panic!("Avx10Lowerer did not recognize {op:?}"))
        .unwrap_or_else(|e| panic!("Avx10Lowerer failed for {op:?}: {e:?}"));
    buf.as_slice().to_vec()
}

fn zmm(idx: u8) -> VReg {
    VReg::Arch(ArchReg::X86(X86Reg::Zmm(idx)))
}

fn ymm(idx: u8) -> VReg {
    VReg::Arch(ArchReg::X86(X86Reg::Ymm(idx)))
}

fn xmm(idx: u8) -> VReg {
    VReg::Arch(ArchReg::X86(X86Reg::Xmm(idx)))
}

fn kreg(idx: u8) -> VReg {
    VReg::Arch(ArchReg::X86(X86Reg::K(idx)))
}

fn assert_vector_state_eq(label: &str, actual: &X86_64Vcpu, expected: &X86_64Vcpu) {
    let a = actual.get_regs().unwrap();
    let e = expected.get_regs().unwrap();
    assert_eq!(a.rip, e.rip, "{label}: rip");
    assert_eq!(a.rcx, e.rcx, "{label}: rcx");
    assert_eq!(a.xmm, e.xmm, "{label}: xmm");
    assert_eq!(a.ymm_high, e.ymm_high, "{label}: ymm_high");
    assert_eq!(a.zmm_high, e.zmm_high, "{label}: zmm_high");
    assert_eq!(a.zmm_ext, e.zmm_ext, "{label}: zmm_ext");
    assert_eq!(a.k, e.k, "{label}: k");
    assert_eq!(actual.mxcsr(), expected.mxcsr(), "{label}: mxcsr");
}

#[test]
fn software_rdrand_rdseed_when_host_caps_absent() {
    const STATUS: u64 = 0x08D5;
    const NON_STATUS: u64 = 0x2 | (1 << 9) | (1 << 10);

    for seed in [false, true] {
        for width in [OpWidth::W16, OpWidth::W32, OpWidth::W64] {
            for (dst_idx, dst_reg) in [
                (0u8, X86Reg::Rax),
                (4u8, X86Reg::Rsp),
                (5u8, X86Reg::Rbp),
                (12u8, X86Reg::R12),
                (16u8, X86Reg::R16),
            ] {
                let mut func = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
                let mut block = SmirBlock::new(BlockId(0), 0x1000);
                block.push_op(SmirOp::new(
                    OpId(0),
                    0x1000,
                    OpKind::X86Random {
                        dst: VReg::Arch(ArchReg::X86(dst_reg)),
                        width,
                        seed,
                    },
                ));
                block.set_terminator(Terminator::Return { values: vec![] });
                func.blocks.push(block);

                let mut lowerer = X86_64Lowerer::new();
                lowerer.set_host_scalar_caps(X86HostScalarCaps::baseline());
                let lowered = lowerer
                    .lower_function(&func)
                    .expect("software X86Random must lower cleanly");
                let bytes = lowerer.finalize().expect("finalize");

                // Ensure no raw hardware RDRAND/RDSEED opcode (`0F C7`) was emitted.
                assert!(
                    !bytes.windows(2).any(|w| w == [0x0F, 0xC7]),
                    "baseline software X86Random must not emit hardware 0F C7"
                );

                let exec = ExecMem::new(&bytes).expect("ExecMem");
                let mut regs = GuestRegs::default();
                for i in 0..32usize {
                    regs.gpr[i] = 0xA5A5_5A5A_C3C3_3C3Cu64.rotate_left((i as u32) * 5);
                }
                regs.rflags = NON_STATUS | STATUS;
                let before = regs.gpr;

                exec.run(lowered.entry_offset, &mut regs);

                // Status flags: CF=1 on software entropy success, OF/SF/ZF/AF/PF=0.
                assert_eq!(
                    regs.rflags & STATUS,
                    1,
                    "seed={seed} width={width:?} dst={dst_idx}: expected CF=1 and OF/SF/ZF/AF/PF=0"
                );
                assert_eq!(
                    regs.rflags & !STATUS,
                    NON_STATUS,
                    "seed={seed} width={width:?} dst={dst_idx}: non-status RFLAGS clobbered"
                );

                for i in 0..32usize {
                    if i != usize::from(dst_idx) {
                        assert_eq!(
                            regs.gpr[i], before[i],
                            "seed={seed} width={width:?} dst={dst_idx}: clobbered GPR{i}"
                        );
                    }
                }
                match width {
                    OpWidth::W16 => assert_eq!(
                        regs.gpr[usize::from(dst_idx)] >> 16,
                        before[usize::from(dst_idx)] >> 16,
                        "W16 must preserve upper 48 bits"
                    ),
                    OpWidth::W32 => assert_eq!(
                        regs.gpr[usize::from(dst_idx)] >> 32,
                        0,
                        "W32 must zero-extend upper 32 bits"
                    ),
                    OpWidth::W64 => {}
                    OpWidth::W8 | OpWidth::W128 => unreachable!(),
                }
            }
        }
    }
}

#[test]
fn avx512_core_integer_ops_compile_strict_host_without_avx512() {
    let mut code = Vec::new();
    code.extend_from_slice(&[0xB9, 70, 0, 0, 0]); // mov ecx, 70
    let loop_off = code.len();

    // Mix native AVX2 with EVEX core integer AVX-512 ops (including ZMM16..31 & opmasks).
    code.extend_from_slice(&[0xC5, 0xFD, 0xFE, 0xC1]); // vpaddd ymm0, ymm0, ymm1
    let ops = vec![
        OpKind::X86TernaryLogic {
            dst: zmm(2),
            src1: zmm(2),
            src2: zmm(3),
            src3: zmm(17),
            mask: None,
            width: VecWidth::V512,
            elem: VecElementType::I32,
            imm: 0xCA,
            zeroing: false,
        },
        OpKind::VPopcnt {
            dst: zmm(4),
            src: zmm(2),
            mask: Some(kreg(2)),
            elem: VecElementType::I32,
            width: VecWidth::V512,
            zeroing: false,
        },
        OpKind::VLeadingZeros {
            dst: zmm(5),
            src: zmm(3),
            mask: Some(kreg(2)),
            elem: VecElementType::I32,
            width: VecWidth::V512,
            zeroing: true,
        },
        OpKind::VConflict {
            dst: zmm(6),
            src: zmm(4),
            mask: None,
            elem: VecElementType::I32,
            width: VecWidth::V512,
            zeroing: false,
        },
        OpKind::X86PackedRotate {
            dst: zmm(7),
            src: zmm(6),
            count: None,
            mask: None,
            amount: 5,
            width: VecWidth::V512,
            elem: VecElementType::I32,
            left: true,
            zeroing: false,
        },
        OpKind::X86PackedFunnelShift {
            dst: zmm(8),
            src: zmm(7),
            fill: zmm(2),
            count: None,
            mask: None,
            amount: 7,
            width: VecWidth::V512,
            elem: VecElementType::I32,
            left: true,
            zeroing: false,
        },
        OpKind::X86MultiShiftQB {
            dst: zmm(9),
            control: zmm(3),
            source: zmm(17),
            mask: None,
            width: VecWidth::V512,
            zeroing: false,
        },
        OpKind::VMultiplyAdd52 {
            dst: zmm(10),
            acc: zmm(10),
            src1: zmm(11),
            src2: zmm(12),
            mask: None,
            width: VecWidth::V512,
            high: false,
            zeroing: false,
        },
        OpKind::VDotProduct {
            dst: zmm(13),
            acc: zmm(13),
            src1: zmm(14),
            src2: zmm(15),
            mask: None,
            src_elem: VecElementType::I8,
            acc_elem: VecElementType::I32,
            width: VecWidth::V512,
            src1_unsigned: true,
            saturate: false,
            zeroing: false,
        },
        OpKind::VCompress {
            dst: zmm(18),
            src: zmm(2),
            mask: Some(kreg(2)),
            elem: VecElementType::I32,
            width: VecWidth::V512,
            zeroing: true,
        },
        OpKind::VExpand {
            dst: zmm(19),
            src: zmm(18),
            mask: Some(kreg(2)),
            elem: VecElementType::I32,
            width: VecWidth::V512,
            zeroing: false,
        },
        OpKind::X86NarrowInt {
            dst: xmm(20),
            src: zmm(2),
            mask: Some(kreg(2)),
            src_elem: VecElementType::I32,
            dst_elem: VecElementType::I8,
            width: VecWidth::V512,
            mode: X86NarrowMode::SignedSaturate,
            zeroing: false,
        },
        OpKind::VPermute {
            dst: zmm(21),
            src1: zmm(17),
            src2: None,
            indices: zmm(3),
            elem: VecElementType::I8,
            width: VecWidth::V512,
            overwrite_table: false,
        },
        OpKind::VShuffleBitQM {
            dst: kreg(3),
            src: zmm(2),
            indices: zmm(3),
            mask: Some(kreg(2)),
            width: VecWidth::V512,
        },
    ];
    for op in &ops {
        code.extend_from_slice(&encode_avx10_op(op));
    }
    emit_dec_ecx_jnz(&mut code, loop_off);
    let hlt_end_pc = CODE_ADDR + code.len() as u64 + 1;
    code.push(0xF4); // hlt

    let seed_regs = |vcpu: &mut X86_64Vcpu| {
        let mut regs = vcpu.get_regs().unwrap();
        for i in 0..16usize {
            let base = 0x1020_3040_5060_7080u64.wrapping_add((i as u64) * 0x0101_0203_0405_0607);
            regs.xmm[i] = [base, base.rotate_left(13)];
            regs.ymm_high[i] = [base.rotate_left(29), base.rotate_left(41)];
            regs.zmm_high[i] = [
                base.rotate_left(7),
                base.rotate_left(19),
                base.rotate_left(31),
                base.rotate_left(53),
            ];
            for w in 0..8usize {
                regs.zmm_ext[i][w] = base.rotate_left(((w as u32) * 9 + 3) & 63) ^ 0x55AA_33CC;
            }
        }
        regs.k[2] = 0xA55A_5AA5_C33C_F00F;
        regs.k[3] = 0x1234_5678_9ABC_DEF0;
        vcpu.set_regs(&regs).unwrap();
    };

    let (mut direct, _) = make_long_mode_vcpu(&code, CODE_ADDR, STACK_ADDR);
    seed_regs(&mut direct);
    step_direct_to_hlt(&mut direct, 20_000);
    assert_eq!(direct.get_regs().unwrap().rip, hlt_end_pc);

    let (mut jit, _) = make_long_mode_vcpu(&code, CODE_ADDR, STACK_ADDR);
    seed_regs(&mut jit);
    jit.set_jit_strict_host(true);
    run_to_hlt(&mut jit, hlt_end_pc);
    assert!(
        jit.jit_region_count() > 0,
        "AVX-512 core integer loop must compile natively via sw_bridge under strict_host"
    );
    assert_vector_state_eq("avx512_core_integer_sw_bridge", &jit, &direct);
}

#[test]
fn avx10_2_bf16_fp16_vminmax_vnni_and_sat_convert_compile_strict_host() {
    let mut code = Vec::new();
    code.extend_from_slice(&[0xB9, 70, 0, 0, 0]); // mov ecx, 70
    let loop_off = code.len();

    code.extend_from_slice(&[0xC5, 0xFD, 0xFE, 0xC1]); // vpaddd ymm0, ymm0, ymm1
    let ops = vec![
        OpKind::VMinMax {
            dst: zmm(2),
            src1: zmm(2),
            src2: zmm(3),
            mask: Some(kreg(2)),
            elem: VecElementType::F32,
            width: VecWidth::V512,
            imm: 0x01,
            scalar: false,
            suppress_exceptions: false,
            zeroing: false,
        },
        OpKind::VDotProductExt {
            dst: zmm(4),
            acc: zmm(4),
            src1: zmm(5),
            src2: zmm(6),
            mask: None,
            src_elem: VecElementType::I8,
            acc_elem: VecElementType::I32,
            width: VecWidth::V512,
            src1_signed: true,
            src2_signed: true,
            saturate: false,
            zeroing: false,
        },
        OpKind::VDotProductExt {
            dst: zmm(7),
            acc: zmm(7),
            src1: zmm(8),
            src2: zmm(9),
            mask: None,
            src_elem: VecElementType::I16,
            acc_elem: VecElementType::I32,
            width: VecWidth::V512,
            src1_signed: true,
            src2_signed: false,
            saturate: false,
            zeroing: false,
        },
        OpKind::VDotProductBF16 {
            dst: zmm(10),
            acc: zmm(10),
            src1: zmm(11),
            src2: zmm(12),
            mask: None,
            width: VecWidth::V512,
            zeroing: false,
        },
        OpKind::VCvtFP32ToBF16 {
            dst: ymm(13),
            src1: zmm(2),
            src2: None,
            mask: None,
            width: VecWidth::V512,
            zeroing: false,
        },
        OpKind::VFP16Arith {
            dst: zmm(14),
            src1: zmm(14),
            src2: zmm(15),
            mask: None,
            op: Avx10FP16Op::Add,
            round: FpRoundMode::Dynamic,
            width: VecWidth::V512,
            lanes: 32,
            zeroing: false,
        },
        OpKind::VCvtFpToIntSat {
            dst: zmm(18),
            src: zmm(2),
            mask: None,
            fp_elem: X86SatFpFormat::F32,
            int_elem: VecElementType::I8,
            signed: true,
            truncate: true,
            width: VecWidth::V512,
            round: FpRoundMode::RoundTowardZero,
            suppress_exceptions: false,
            zeroing: false,
        },
        OpKind::VCvtFpToIntSat {
            dst: zmm(19),
            src: zmm(3),
            mask: None,
            fp_elem: X86SatFpFormat::F32,
            int_elem: VecElementType::I32,
            signed: true,
            truncate: true,
            width: VecWidth::V512,
            round: FpRoundMode::RoundTowardZero,
            suppress_exceptions: false,
            zeroing: false,
        },
        OpKind::VCvtFpToIntSat {
            dst: zmm(20),
            src: zmm(14),
            mask: None,
            fp_elem: X86SatFpFormat::F64,
            int_elem: VecElementType::I64,
            signed: true,
            truncate: true,
            width: VecWidth::V512,
            round: FpRoundMode::RoundTowardZero,
            suppress_exceptions: false,
            zeroing: false,
        },
    ];
    for op in &ops {
        code.extend_from_slice(&encode_avx10_op(op));
    }
    emit_dec_ecx_jnz(&mut code, loop_off);
    let hlt_end_pc = CODE_ADDR + code.len() as u64 + 1;
    code.push(0xF4); // hlt

    let seed = |vcpu: &mut X86_64Vcpu, enable_avx10: bool| {
        vcpu.set_avx10_vminmax_enabled(enable_avx10);
        vcpu.set_avx10_media_enabled(enable_avx10);
        vcpu.set_avx10_sat_convert_enabled(enable_avx10);
        let mut regs = vcpu.get_regs().unwrap();
        let f = |v: f32| u64::from(v.to_bits());
        regs.xmm[0] = [0x0000_0001_0000_0002, 0x0000_0003_0000_0004];
        regs.xmm[1] = [0x0000_0010_0000_0020, 0x0000_0030_0000_0040];
        regs.xmm[2] = [f(-2.5) | (f(3.0) << 32), f(200.0) | (f(-300.0) << 32)];
        regs.ymm_high[2] = [f(1.25) | (f(-0.5) << 32), f(0.0) | (f(-0.0) << 32)];
        regs.zmm_high[2] = [
            f(42.5) | (f(-129.0) << 32),
            f(127.0) | (f(-128.0) << 32),
            f(0.25) | (f(8.5) << 32),
            f(-1.5) | (f(64.0) << 32),
        ];
        regs.xmm[3] = [f(1.5) | (f(-1.0) << 32), f(4.0) | (f(-2.0) << 32)];
        regs.ymm_high[3] = [f(2.0) | (f(-3.0) << 32), f(10.0) | (f(1.0e12) << 32)];
        regs.zmm_high[3] = [
            f(-1.0e12) | (f(5.5) << 32),
            f(0.5) | (f(-0.25) << 32),
            f(9.0) | (f(3.5) << 32),
            f(-4.0) | (f(7.25) << 32),
        ];
        for i in 4..10usize {
            let v = 0x0102_0304_0506_0708u64.wrapping_mul((i as u64) + 1);
            regs.xmm[i] = [v, !v];
            regs.ymm_high[i] = [v.rotate_left(17), v.rotate_right(11)];
            regs.zmm_high[i] = [v, v.rotate_left(5), v.rotate_left(11), v.rotate_left(23)];
        }
        // BF16 inputs (0x3F80 = 1.0, 0x4000 = 2.0)
        regs.xmm[11] = [0x3F80_4000_3F80_BF80, 0x4000_3F80_4040_3F80];
        regs.xmm[12] = [0x3F80_3F80_4000_3F80, 0xBF80_4000_3F80_3F80];
        // FP16 inputs (0x3C00 = 1.0, 0x3800 = 0.5, 0x4000 = 2.0)
        regs.xmm[14] = [0x3C00_3800_4000_3C00, 0x3C00_3C00_3800_3800];
        regs.xmm[15] = [0x3800_3800_3C00_3800, 0x3800_3C00_3C00_3800];
        regs.k[2] = 0xA55A;
        vcpu.set_regs(&regs).unwrap();
    };

    let (mut direct, _) = make_long_mode_vcpu(&code, CODE_ADDR, STACK_ADDR);
    seed(&mut direct, true);
    step_direct_to_hlt(&mut direct, 20_000);
    assert_eq!(direct.get_regs().unwrap().rip, hlt_end_pc);

    let (mut jit, _) = make_long_mode_vcpu(&code, CODE_ADDR, STACK_ADDR);
    seed(&mut jit, true);
    jit.set_jit_strict_host(true);
    run_to_hlt(&mut jit, hlt_end_pc);
    assert!(
        jit.jit_region_count() > 0,
        "AVX10.2 loop must compile natively via sw_bridge under strict_host"
    );
    assert_vector_state_eq("avx10_2_sw_bridge", &jit, &direct);

    // Guest feature toggle enforcement: disabling AVX10 must still preserve #UD at VMINMAXPS.
    let (mut disabled, _) = make_long_mode_vcpu(&code, CODE_ADDR, STACK_ADDR);
    seed(&mut disabled, false);
    disabled.set_jit_strict_host(true);
    let _ = disabled.jit_try_block().expect("disabled block");
    // Step up to VMINMAXPS (CODE_ADDR + 5 + 4 = CODE_ADDR + 9) and confirm #UD.
    while disabled.get_regs().unwrap().rip < CODE_ADDR + 9 {
        disabled.step().expect("step prelude");
    }
    assert_eq!(disabled.get_regs().unwrap().rip, CODE_ADDR + 9);
    let err = disabled
        .step()
        .expect_err("disabled AVX10.2 VMINMAXPS must #UD");
    assert!(
        format!("{err:?}").contains("IDT entry 6 not present"),
        "expected #UD (vector 6), got {err:?}"
    );

    // Also verify `X86ScalarFpToIntSat` via sw_bridge across ordinary + state-backed GPRs
    // (including RAX, RSP, RBP, R16) against canonical `SmirInterpreter`.
    for (dst_idx, dst_reg) in [
        (0u8, X86Reg::Rax),
        (4u8, X86Reg::Rsp),
        (5u8, X86Reg::Rbp),
        (16u8, X86Reg::R16),
    ] {
        for (elem, int_width, signed, bits) in [
            (
                VecElementType::F32,
                OpWidth::W32,
                true,
                1.0e20f32.to_bits() as u64,
            ),
            (
                VecElementType::F64,
                OpWidth::W64,
                false,
                (-5.5f64).to_bits(),
            ),
        ] {
            let kind = OpKind::X86ScalarFpToIntSat {
                dst: VReg::Arch(ArchReg::X86(dst_reg)),
                src: xmm(2),
                elem,
                int_width,
                signed,
                suppress_exceptions: false,
            };
            let mut func = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
            let mut block = SmirBlock::new(BlockId(0), 0x1000);
            block.push_op(SmirOp::new(OpId(0), 0x1000, kind.clone()));
            block.set_terminator(Terminator::Return { values: vec![] });
            func.blocks.push(block);

            // 1. Canonical SMIR interpreter
            let mut ctx = SmirContext::new_x86_64();
            if let rax::smir::ir::context::ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                x86.xmm[2][0] = bits;
                x86.mxcsr = 0x1F80;
                for i in 0..32usize {
                    x86.gpr[i] = 0x1111_2222_3333_4444u64.wrapping_add(i as u64);
                }
            }
            let mut flat = FlatMemory::new(0);
            let res = SmirInterpreter::new().execute_block(&mut ctx, &mut flat, &func.blocks[0]);
            assert!(matches!(res, BlockResult::Exit(_)));
            let (expected_gpr, expected_mxcsr) = match &ctx.arch_regs {
                rax::smir::ir::context::ArchRegState::X86_64(x86) => (x86.gpr, x86.mxcsr),
                _ => unreachable!(),
            };

            // 2. Native sw_bridge lowering + ExecMem::run
            let mut lowerer = X86_64Lowerer::new();
            lowerer.set_host_vector_caps(X86HostVectorCaps::baseline());
            lowerer.set_avx10_sw_bridge(true);
            let lowered = lowerer
                .lower_function(&func)
                .expect("sw_bridge X86ScalarFpToIntSat must lower");
            let bytes = lowerer.finalize().expect("finalize");
            let exec = ExecMem::new(&bytes).expect("ExecMem");

            let mut regs = GuestRegs::default();
            for i in 0..32usize {
                regs.gpr[i] = 0x1111_2222_3333_4444u64.wrapping_add(i as u64);
            }
            regs.zmm[2][0] = bits;
            regs.mxcsr = 0x1F80;
            regs.rflags = 0x2 | 0x8D5;
            exec.run(lowered.entry_offset, &mut regs);

            assert_eq!(
                regs.gpr[usize::from(dst_idx)],
                expected_gpr[usize::from(dst_idx)],
                "dst={dst_idx} elem={elem:?} width={int_width:?} signed={signed}"
            );
            for i in 0..32usize {
                if i != usize::from(dst_idx) {
                    assert_eq!(regs.gpr[i], expected_gpr[i], "untouched GPR{i}");
                }
            }
            assert_eq!(regs.mxcsr, expected_mxcsr, "MXCSR parity");
            assert_eq!(regs.rflags & 0x8D5, 0x8D5, "RFLAGS preserved");
        }
    }
}
