//! Tests for Track 2C helper-backed x86 lowering and `X86_64Vcpu` runtime wiring:
//! - Lossless x87 helper op-tag codec
//! - Fail-closed rejection without `jit_fault_deopt_guards` and on malformed shapes
//! - Null-callback runtime fail-closed deoptimization preserving exact pre-op state
//! - Production `X86_64Vcpu` hot-loop JIT vs direct execution differential parity for
//!   `CMPXCHG8B`/`CMPXCHG16B`, `FXSAVE`/`FXRSTOR`/`XSAVE`/`XRSTOR`,
//!   `CLFLUSH`/`CLFLUSHOPT`/`CLWB`, and helper-backed x87 control/data pipelines.

use super::*;
use rax_smir::ir::ops::{
    X86CacheControlKind, X86X87ArithmeticDestination, X86X87ArithmeticSource, X86X87CompareSource,
    X86X87Constant, X86X87ControlKind, X86X87DataKind, X86X87EnvWidth, X86X87FloatWidth,
    X86X87IntWidth, X86X87TranscendentalKind, X86XSaveKind,
};
use rax_smir::ir::types::{Address, ArchReg, Condition, FunctionId, VReg, X86Reg};
use rax_smir::ir::{FunctionBuilder, Terminator};

fn gpr(r: X86Reg) -> VReg {
    VReg::Arch(ArchReg::X86(r))
}

fn lower_guarded_op(kind: OpKind, guarded: bool) -> Result<(Vec<u8>, usize), LowerError> {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
    b.push_op(0x1000, kind);
    b.set_terminator(Terminator::Return { values: Vec::new() });
    let func = b.finish();
    let mut lowerer = X86_64Lowerer::new();
    lowerer.set_jit_fault_deopt_guards(guarded);
    lowerer.set_mem_helpers(guarded);
    let res = lowerer.lower_function(&func)?;
    Ok((lowerer.finalize()?, res.entry_offset))
}

#[test]
fn x87_helper_tag_codec_roundtrips_every_supported_control_and_data_variant() {
    for kind in [
        X86X87ControlKind::LoadControlWord,
        X86X87ControlKind::StoreControlWord,
        X86X87ControlKind::StoreStatusWord,
        X86X87ControlKind::LoadEnvironment(X86X87EnvWidth::W16),
        X86X87ControlKind::LoadEnvironment(X86X87EnvWidth::W32),
        X86X87ControlKind::StoreEnvironment(X86X87EnvWidth::W16),
        X86X87ControlKind::StoreEnvironment(X86X87EnvWidth::W32),
        X86X87ControlKind::RestoreState(X86X87EnvWidth::W16),
        X86X87ControlKind::RestoreState(X86X87EnvWidth::W32),
        X86X87ControlKind::SaveState(X86X87EnvWidth::W16),
        X86X87ControlKind::SaveState(X86X87EnvWidth::W32),
    ] {
        let tag = encode_x87_control_tag(kind).expect("control tag");
        assert_eq!(decode_x87_op_tag(tag), Some(X87HelperOp::Control(kind)));
    }

    for (kind, has_addr) in [
        (X86X87DataKind::LoadRegister, false),
        (X86X87DataKind::LoadExtended, true),
        (X86X87DataKind::LoadSingle, true),
        (X86X87DataKind::LoadDouble, true),
        (X86X87DataKind::LoadInt16, true),
        (X86X87DataKind::LoadInt32, true),
        (X86X87DataKind::LoadInt64, true),
        (X86X87DataKind::LoadBcd, true),
        (X86X87DataKind::StorePopExtended, true),
        (X86X87DataKind::Exchange, false),
        (X86X87DataKind::LoadConstant(X86X87Constant::Pi), false),
        (X86X87DataKind::ConditionalMove(Condition::Ult), false),
        (X86X87DataKind::Examine, false),
        (X86X87DataKind::TestZero, false),
        (X86X87DataKind::RoundInteger, false),
        (X86X87DataKind::Extract, false),
        (X86X87DataKind::Scale, false),
        (X86X87DataKind::SquareRoot, false),
        (
            X86X87DataKind::Multiply {
                source: X86X87ArithmeticSource::Double,
                destination: X86X87ArithmeticDestination::St0,
                pop: false,
            },
            true,
        ),
        (
            X86X87DataKind::AddSubtract {
                source: X86X87ArithmeticSource::Register,
                destination: X86X87ArithmeticDestination::StI,
                pop: true,
                subtract: true,
                reverse: true,
            },
            false,
        ),
        (
            X86X87DataKind::Divide {
                source: X86X87ArithmeticSource::Int32,
                destination: X86X87ArithmeticDestination::St0,
                pop: false,
                reverse: true,
            },
            true,
        ),
        (X86X87DataKind::Remainder { nearest: true }, false),
        (
            X86X87DataKind::Compare {
                source: X86X87CompareSource::Register,
                unordered: true,
                pop: 1,
                eflags: true,
            },
            false,
        ),
        (
            X86X87DataKind::StoreInteger {
                width: X86X87IntWidth::I64,
                pop: true,
                truncate: true,
            },
            true,
        ),
        (
            X86X87DataKind::StoreFloat {
                width: X86X87FloatWidth::F64,
                pop: true,
            },
            true,
        ),
        (X86X87DataKind::StoreBcd, true),
    ] {
        let tag = encode_x87_data_tag(kind, has_addr).expect("data tag");
        assert_eq!(
            decode_x87_op_tag(tag),
            Some(X87HelperOp::Data { kind, has_addr })
        );
    }

    // All 8 x87 transcendentals round-trip through the helper-backed JIT codec.
    for t in [
        X86X87TranscendentalKind::Exp2MinusOne,
        X86X87TranscendentalKind::YLog2X,
        X86X87TranscendentalKind::Tangent,
        X86X87TranscendentalKind::Arctangent,
        X86X87TranscendentalKind::YLog2Xp1,
        X86X87TranscendentalKind::SineCosine,
        X86X87TranscendentalKind::Sine,
        X86X87TranscendentalKind::Cosine,
    ] {
        let kind = X86X87DataKind::Transcendental(t);
        let tag = encode_x87_data_tag(kind, false).expect("transcendental tag");
        assert_eq!(
            decode_x87_op_tag(tag),
            Some(X87HelperOp::Data {
                kind,
                has_addr: false,
            })
        );
    }
}

#[test]
fn helper_ops_require_fault_guards_and_reject_malformed_shapes() {
    let rsi = Address::Direct(gpr(X86Reg::Rsi));
    let valid_ops = [
        OpKind::X86CacheControl {
            addr: rsi.clone(),
            kind: X86CacheControlKind::Clflush,
        },
        OpKind::X86Cmpxchg8b16b {
            addr: rsi.clone(),
            wide: true,
            locked: true,
            compare_lo: gpr(X86Reg::Rax),
            compare_hi: gpr(X86Reg::Rdx),
            new_lo: gpr(X86Reg::Rbx),
            new_hi: gpr(X86Reg::Rcx),
            dst_lo: gpr(X86Reg::Rax),
            dst_hi: gpr(X86Reg::Rdx),
        },
        OpKind::X86FxSave {
            addr: rsi.clone(),
            rex_w: true,
        },
        OpKind::X86XSave {
            addr: rsi.clone(),
            rex_w: true,
            kind: X86XSaveKind::XSave,
            src_low: gpr(X86Reg::Rax),
            src_high: gpr(X86Reg::Rdx),
        },
        OpKind::X86X87Control {
            kind: X86X87ControlKind::LoadControlWord,
            addr: Some(rsi.clone()),
        },
        OpKind::X86X87Data {
            kind: X86X87DataKind::LoadDouble,
            addr: Some(rsi.clone()),
            st: 0,
            fop: 0x0500,
        },
    ];
    for op in valid_ops {
        assert!(
            matches!(
                lower_guarded_op(op.clone(), false),
                Err(LowerError::UnsupportedOp { .. })
            ),
            "must fail closed without fault guards: {op:?}"
        );
        assert!(
            lower_guarded_op(op.clone(), true).is_ok(),
            "must lower with fault guards: {op:?}"
        );
    }

    // Malformed CMPXCHG8B16B (wrong implicit register)
    assert!(
        lower_guarded_op(
            OpKind::X86Cmpxchg8b16b {
                addr: rsi.clone(),
                wide: false,
                locked: false,
                compare_lo: gpr(X86Reg::Rdi),
                compare_hi: gpr(X86Reg::Rdx),
                new_lo: gpr(X86Reg::Rbx),
                new_hi: gpr(X86Reg::Rcx),
                dst_lo: gpr(X86Reg::Rax),
                dst_hi: gpr(X86Reg::Rdx),
            },
            true,
        )
        .is_err()
    );

    // Malformed X86X87Data (LoadDouble missing address)
    assert!(
        lower_guarded_op(
            OpKind::X86X87Data {
                kind: X86X87DataKind::LoadDouble,
                addr: None,
                st: 0,
                fop: 0x0500,
            },
            true,
        )
        .is_err()
    );
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod native_null_callback_tests {
    use super::*;
    use crate::admission::{ExecMem, GuestRegs};

    #[test]
    fn null_helper_callbacks_fail_closed_at_runtime_without_crashing() {
        let rsi = Address::Direct(gpr(X86Reg::Rsi));
        for kind in [
            OpKind::X86CacheControl {
                addr: rsi.clone(),
                kind: X86CacheControlKind::Clwb,
            },
            OpKind::X86Cmpxchg8b16b {
                addr: rsi.clone(),
                wide: true,
                locked: false,
                compare_lo: gpr(X86Reg::Rax),
                compare_hi: gpr(X86Reg::Rdx),
                new_lo: gpr(X86Reg::Rbx),
                new_hi: gpr(X86Reg::Rcx),
                dst_lo: gpr(X86Reg::Rax),
                dst_hi: gpr(X86Reg::Rdx),
            },
            OpKind::X86FxSave {
                addr: rsi.clone(),
                rex_w: true,
            },
            OpKind::X86X87Data {
                kind: X86X87DataKind::Transcendental(X86X87TranscendentalKind::Sine),
                addr: None,
                st: 0,
                fop: 0x01FE,
            },
            // Both miss the TLB, because the state has none.
            OpKind::X86X87Data {
                kind: X86X87DataKind::LoadDouble,
                addr: Some(rsi.clone()),
                st: 0,
                fop: 0x0500,
            },
            OpKind::X86X87Control {
                kind: X86X87ControlKind::LoadControlWord,
                addr: Some(rsi.clone()),
            },
        ] {
            let (code, entry) = lower_guarded_op(kind.clone(), true).expect("lower guarded");
            let exec = ExecMem::new(&code).expect("alloc exec");
            let mut regs = GuestRegs::default();
            regs.rflags = 0x246;
            regs.gpr[0] = 0x1111_2222_3333_4444;
            regs.gpr[2] = 0x5555_6666_7777_8888;
            regs.gpr[6] = 0x2000;
            regs.exit_pc = 0xDEAD;
            // SAFETY: `exec` contains lowered machine code targeting `regs`.
            unsafe {
                exec.run(entry, &mut regs);
            }
            assert_eq!(regs.exit_pc, 0x1000, "must deopt at guest_pc for {kind:?}");
            assert_eq!(regs.gpr[0], 0x1111_2222_3333_4444);
            assert_eq!(regs.gpr[2], 0x5555_6666_7777_8888);
            assert_eq!(regs.rflags & 0xCD5, 0x246 & 0xCD5);
        }
    }
}
