use super::*;

#[test]
fn x86_fp16_fma_metadata_tracks_sources_mask_destination_and_mxcsr_effects() {
    let dst = VReg::virt(0);
    let src1 = VReg::virt(1);
    let src2 = VReg::virt(2);
    let src3 = VReg::virt(3);
    let mask = VReg::virt(4);
    let dynamic = OpKind::X86FP16Fma {
        dst,
        src1,
        src2,
        src3,
        mask: Some(mask),
        kind: X86FmaKind::Add,
        order: X86FmaOrder::Order132,
        round: FpRoundMode::Dynamic,
        lanes: 8,
    };
    assert_eq!(dynamic.dests(), vec![dst]);
    assert_eq!(dynamic.source_vregs(), vec![src1, src2, src3, mask]);
    assert!(dynamic.has_side_effects());

    let embedded = OpKind::X86FP16Fma {
        dst,
        src1,
        src2,
        src3,
        mask: Some(mask),
        kind: X86FmaKind::Add,
        order: X86FmaOrder::Order132,
        round: FpRoundMode::RoundNearest,
        lanes: 8,
    };
    assert!(!embedded.has_side_effects());
}

#[test]
fn x86_fp16_complex_metadata_tracks_accumulator_merge_mask_and_mxcsr_status() {
    let dst = VReg::virt(0);
    let src1 = VReg::virt(1);
    let src2 = VReg::virt(2);
    let mask = VReg::virt(3);
    let accumulate = OpKind::X86FP16Complex {
        dst,
        src1,
        src2,
        mask: Some(mask),
        width: VecWidth::V512,
        pairs: 16,
        scalar: false,
        mask_zeroing: true,
        accumulate: true,
        conjugate: false,
        round: FpRoundMode::Dynamic,
    };
    assert_eq!(accumulate.dests(), vec![dst]);
    assert_eq!(accumulate.source_vregs(), vec![src1, src2, mask, dst]);
    assert!(accumulate.has_side_effects());

    let merge = OpKind::X86FP16Complex {
        dst,
        src1,
        src2,
        mask: Some(mask),
        width: VecWidth::V128,
        pairs: 1,
        scalar: true,
        mask_zeroing: false,
        accumulate: false,
        conjugate: true,
        round: FpRoundMode::RoundNearest,
    };
    assert_eq!(merge.source_vregs(), vec![src1, src2, mask, dst]);
    assert!(!merge.has_side_effects());

    let overwrite = OpKind::X86FP16Complex {
        dst,
        src1,
        src2,
        mask: None,
        width: VecWidth::V128,
        pairs: 4,
        scalar: false,
        mask_zeroing: false,
        accumulate: false,
        conjugate: false,
        round: FpRoundMode::RoundNearest,
    };
    assert_eq!(overwrite.source_vregs(), vec![src1, src2]);
    assert!(!overwrite.has_side_effects());
}

#[test]
fn x86_four_iteration_metadata_tracks_sources_accumulators_masks_and_side_effects() {
    let dst = VReg::virt(0);
    let src0 = VReg::virt(1);
    let src1 = VReg::virt(2);
    let src2 = VReg::virt(3);
    let src3 = VReg::virt(4);
    let mem = VReg::virt(5);
    let mask = VReg::virt(6);
    let op = OpKind::X86FourFma {
        dst,
        src0,
        src1,
        src2,
        src3,
        mem,
        mask: Some(mask),
        scalar: false,
        negate_product: false,
        mask_zeroing: true,
    };
    assert_eq!(op.dests(), vec![dst]);
    assert_eq!(
        op.source_vregs(),
        vec![dst, src0, src1, src2, src3, mem, mask]
    );
    assert!(op.has_side_effects());

    let base = VReg::virt(7);
    let predicated_tuple = OpKind::PredVLoad {
        dst: mem,
        cond: mask,
        addr: Address::reg(base),
        width: VecWidth::V128,
    };
    assert_eq!(predicated_tuple.dests(), vec![mem]);
    assert_eq!(predicated_tuple.source_vregs(), vec![mem, mask, base]);
    assert!(predicated_tuple.reads_memory());
    assert!(predicated_tuple.has_side_effects());

    let dot = OpKind::X86FourDotProduct {
        dst,
        src0,
        src1,
        src2,
        src3,
        mem,
        mask: Some(mask),
        saturating: true,
        mask_zeroing: false,
    };
    assert_eq!(dot.dests(), vec![dst]);
    assert_eq!(
        dot.source_vregs(),
        vec![dst, src0, src1, src2, src3, mem, mask]
    );
    assert!(!dot.reads_memory());
    assert!(!dot.has_side_effects());
}

#[test]
fn cas_pair_metadata_tracks_all_results_and_memory_effects() {
    let op = OpKind::CasPair {
        dst_lo: VReg::virt(0),
        dst_hi: VReg::virt(1),
        success: VReg::virt(2),
        addr: Address::Direct(VReg::virt(3)),
        expected_lo: VReg::virt(4),
        expected_hi: VReg::virt(5),
        new_lo: VReg::virt(6),
        new_hi: VReg::virt(7),
        order: MemoryOrder::SeqCst,
        failure_order: MemoryOrder::Acquire,
    };

    assert_eq!(
        op.dests(),
        vec![VReg::virt(0), VReg::virt(1), VReg::virt(2)]
    );
    assert_eq!(
        op.source_vregs(),
        vec![
            VReg::virt(3),
            VReg::virt(4),
            VReg::virt(5),
            VReg::virt(6),
            VReg::virt(7),
        ]
    );
    assert!(op.reads_memory());
    assert!(op.writes_memory());
    assert!(op.has_side_effects());
}

#[test]
fn x86_x87_control_metadata_tracks_hidden_state_and_memory_effects() {
    let rbx = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
    let init = OpKind::X86X87Control {
        kind: X86X87ControlKind::Init,
        addr: None,
    };
    assert!(init.has_side_effects());
    assert!(init.dests().is_empty());
    assert!(init.is_jit_safe());

    let clear = OpKind::X86X87Control {
        kind: X86X87ControlKind::ClearExceptions,
        addr: None,
    };
    assert!(clear.has_side_effects());
    assert!(clear.dests().is_empty());
    assert!(clear.is_jit_safe());

    let enter_mmx = OpKind::X86X87Control {
        kind: X86X87ControlKind::EnterMmx,
        addr: None,
    };
    assert!(enter_mmx.has_side_effects());
    assert!(enter_mmx.dests().is_empty());
    assert!(!enter_mmx.reads_memory());
    assert!(!enter_mmx.writes_memory());
    assert!(enter_mmx.is_jit_safe());

    let empty_mmx = OpKind::X86X87Control {
        kind: X86X87ControlKind::EmptyMmx,
        addr: None,
    };
    assert!(empty_mmx.has_side_effects());
    assert!(empty_mmx.dests().is_empty());
    assert!(!empty_mmx.reads_memory());
    assert!(!empty_mmx.writes_memory());
    assert!(empty_mmx.is_jit_safe());

    let status_ax = OpKind::X86X87Control {
        kind: X86X87ControlKind::StoreStatusAx,
        addr: None,
    };
    assert_eq!(
        status_ax.dests(),
        vec![VReg::Arch(ArchReg::X86(X86Reg::Rax))]
    );
    assert!(!status_ax.reads_memory());
    assert!(!status_ax.writes_memory());
    assert!(status_ax.is_jit_safe());

    let load = OpKind::X86X87Control {
        kind: X86X87ControlKind::LoadControlWord,
        addr: Some(Address::Direct(rbx)),
    };
    assert!(load.reads_memory());
    assert!(!load.writes_memory());
    assert!(load.has_side_effects());

    for kind in [
        X86X87ControlKind::LoadEnvironment(X86X87EnvWidth::W16),
        X86X87ControlKind::RestoreState(X86X87EnvWidth::W32),
    ] {
        let load = OpKind::X86X87Control {
            kind,
            addr: Some(Address::Direct(rbx)),
        };
        assert!(load.reads_memory());
        assert!(!load.writes_memory());
        assert!(load.has_side_effects());
        assert!(load.dests().is_empty());
    }

    for kind in [
        X86X87ControlKind::StoreControlWord,
        X86X87ControlKind::StoreStatusWord,
        X86X87ControlKind::StoreEnvironment(X86X87EnvWidth::W16),
        X86X87ControlKind::SaveState(X86X87EnvWidth::W32),
    ] {
        let store = OpKind::X86X87Control {
            kind,
            addr: Some(Address::Direct(rbx)),
        };
        assert!(!store.reads_memory());
        assert!(store.writes_memory());
        assert!(store.has_side_effects());
    }

    let load_extended = OpKind::X86X87Data {
        kind: X86X87DataKind::LoadExtended,
        addr: Some(Address::Direct(rbx)),
        st: 0,
        fop: 0x328,
    };
    assert!(load_extended.reads_memory());
    assert!(!load_extended.writes_memory());
    assert!(load_extended.has_side_effects());
    assert!(load_extended.dests().is_empty());

    for kind in [
        X86X87DataKind::LoadSingle,
        X86X87DataKind::LoadDouble,
        X86X87DataKind::LoadInt16,
        X86X87DataKind::LoadInt32,
        X86X87DataKind::LoadInt64,
        X86X87DataKind::LoadBcd,
    ] {
        let load = OpKind::X86X87Data {
            kind,
            addr: Some(Address::Direct(rbx)),
            st: 0,
            fop: 0,
        };
        assert!(load.reads_memory());
        assert!(!load.writes_memory());
        assert!(load.has_side_effects());
    }

    let compare_memory = OpKind::X86X87Data {
        kind: X86X87DataKind::Compare {
            source: X86X87CompareSource::Double,
            unordered: false,
            pop: 1,
            eflags: false,
        },
        addr: Some(Address::Direct(rbx)),
        st: 0,
        fop: 0,
    };
    assert!(compare_memory.reads_memory());
    assert!(!compare_memory.writes_memory());
    assert!(compare_memory.has_side_effects());

    let multiply_memory = OpKind::X86X87Data {
        kind: X86X87DataKind::Multiply {
            source: X86X87ArithmeticSource::Double,
            destination: X86X87ArithmeticDestination::St0,
            pop: false,
        },
        addr: Some(Address::Direct(rbx)),
        st: 0,
        fop: 0,
    };
    assert!(multiply_memory.reads_memory());
    assert!(!multiply_memory.writes_memory());
    assert!(multiply_memory.has_side_effects());

    let add_memory = OpKind::X86X87Data {
        kind: X86X87DataKind::AddSubtract {
            source: X86X87ArithmeticSource::Int32,
            destination: X86X87ArithmeticDestination::St0,
            pop: false,
            subtract: false,
            reverse: false,
        },
        addr: Some(Address::Direct(rbx)),
        st: 0,
        fop: 0,
    };
    assert!(add_memory.reads_memory());
    assert!(!add_memory.writes_memory());
    assert!(add_memory.has_side_effects());

    let divide_memory = OpKind::X86X87Data {
        kind: X86X87DataKind::Divide {
            source: X86X87ArithmeticSource::Single,
            destination: X86X87ArithmeticDestination::St0,
            pop: false,
            reverse: true,
        },
        addr: Some(Address::Direct(rbx)),
        st: 0,
        fop: 0,
    };
    assert!(divide_memory.reads_memory());
    assert!(!divide_memory.writes_memory());
    assert!(divide_memory.has_side_effects());

    let store_extended = OpKind::X86X87Data {
        kind: X86X87DataKind::StorePopExtended,
        addr: Some(Address::Direct(rbx)),
        st: 0,
        fop: 0x338,
    };
    assert!(!store_extended.reads_memory());
    assert!(store_extended.writes_memory());
    assert!(store_extended.has_side_effects());

    let store_integer = OpKind::X86X87Data {
        kind: X86X87DataKind::StoreInteger {
            width: X86X87IntWidth::I32,
            pop: true,
            truncate: false,
        },
        addr: Some(Address::Direct(rbx)),
        st: 0,
        fop: 0x318,
    };
    assert!(!store_integer.reads_memory());
    assert!(store_integer.writes_memory());
    assert!(store_integer.has_side_effects());

    let store_float = OpKind::X86X87Data {
        kind: X86X87DataKind::StoreFloat {
            width: X86X87FloatWidth::F64,
            pop: true,
        },
        addr: Some(Address::Direct(rbx)),
        st: 0,
        fop: 0x518,
    };
    assert!(!store_float.reads_memory());
    assert!(store_float.writes_memory());
    assert!(store_float.has_side_effects());

    let store_bcd = OpKind::X86X87Data {
        kind: X86X87DataKind::StoreBcd,
        addr: Some(Address::Direct(rbx)),
        st: 0,
        fop: 0x730,
    };
    assert!(!store_bcd.reads_memory());
    assert!(store_bcd.writes_memory());
    assert!(store_bcd.has_side_effects());

    for kind in [
        X86X87DataKind::LoadRegister,
        X86X87DataKind::StoreRegister,
        X86X87DataKind::StorePopRegister,
        X86X87DataKind::Exchange,
        X86X87DataKind::Free,
        X86X87DataKind::FreePop,
        X86X87DataKind::ChangeSign,
        X86X87DataKind::Absolute,
        X86X87DataKind::DecrementTop,
        X86X87DataKind::IncrementTop,
        X86X87DataKind::LoadConstant(X86X87Constant::Pi),
        X86X87DataKind::ConditionalMove(Condition::Eq),
        X86X87DataKind::Examine,
        X86X87DataKind::TestZero,
        X86X87DataKind::RoundInteger,
        X86X87DataKind::Extract,
        X86X87DataKind::Scale,
        X86X87DataKind::SquareRoot,
        X86X87DataKind::Multiply {
            source: X86X87ArithmeticSource::Register,
            destination: X86X87ArithmeticDestination::StI,
            pop: true,
        },
        X86X87DataKind::AddSubtract {
            source: X86X87ArithmeticSource::Register,
            destination: X86X87ArithmeticDestination::StI,
            pop: true,
            subtract: true,
            reverse: true,
        },
        X86X87DataKind::Divide {
            source: X86X87ArithmeticSource::Register,
            destination: X86X87ArithmeticDestination::StI,
            pop: true,
            reverse: false,
        },
        X86X87DataKind::Remainder { nearest: true },
        X86X87DataKind::Compare {
            source: X86X87CompareSource::Register,
            unordered: true,
            pop: 1,
            eflags: true,
        },
    ] {
        let register = OpKind::X86X87Data {
            kind,
            addr: None,
            st: 3,
            fop: 0x1C3,
        };
        assert!(!register.reads_memory());
        assert!(!register.writes_memory());
        assert!(register.has_side_effects());
        assert!(register.dests().is_empty());
    }

    let fxsave = OpKind::X86FxSave {
        addr: Address::Direct(rbx),
        rex_w: true,
    };
    assert!(!fxsave.reads_memory());
    assert!(fxsave.writes_memory());
    assert!(fxsave.has_side_effects());

    let fxrstor = OpKind::X86FxRstor {
        addr: Address::Direct(rbx),
        rex_w: false,
    };
    assert!(fxrstor.reads_memory());
    assert!(!fxrstor.writes_memory());
    assert!(fxrstor.has_side_effects());

    for kind in [
        X86XSaveKind::XSave,
        X86XSaveKind::XSaveOpt,
        X86XSaveKind::XSaveC,
        X86XSaveKind::XSaveS,
    ] {
        let xsave = OpKind::X86XSave {
            addr: Address::Direct(rbx),
            rex_w: true,
            kind,
            src_low: rbx,
            src_high: rbx,
        };
        assert!(xsave.dests().is_empty(), "{kind:?}");
        assert_eq!(
            xsave.reads_memory(),
            matches!(kind, X86XSaveKind::XSave | X86XSaveKind::XSaveOpt),
            "{kind:?}"
        );
        assert!(xsave.writes_memory(), "{kind:?}");
        assert!(xsave.has_side_effects(), "{kind:?}");
    }

    for supervisor in [false, true] {
        let xrstor = OpKind::X86XRstor {
            addr: Address::Direct(rbx),
            rex_w: false,
            supervisor,
            src_low: rbx,
            src_high: rbx,
        };
        assert!(xrstor.dests().is_empty());
        assert!(xrstor.reads_memory());
        assert!(!xrstor.writes_memory());
        assert!(xrstor.has_side_effects());
    }

    let cmpxchg = OpKind::X86Cmpxchg8b16b {
        addr: Address::Direct(rbx),
        wide: true,
        locked: true,
        compare_lo: rbx,
        compare_hi: rbx,
        new_lo: rbx,
        new_hi: rbx,
        dst_lo: rbx,
        dst_hi: rbx,
    };
    assert_eq!(cmpxchg.dests(), vec![rbx, rbx]);
    assert!(cmpxchg.reads_memory());
    assert!(cmpxchg.writes_memory());
    assert!(cmpxchg.has_side_effects());

    let random = OpKind::X86Random {
        dst: rbx,
        width: OpWidth::W64,
        seed: false,
    };
    assert_eq!(random.dests(), vec![rbx]);
    assert!(!random.reads_memory());
    assert!(!random.writes_memory());
    assert!(random.has_side_effects());

    let rdpid = OpKind::X86ReadPid { dst: rbx };
    assert_eq!(rdpid.dests(), vec![rbx]);
    assert!(!rdpid.reads_memory());
    assert!(!rdpid.writes_memory());
    assert!(!rdpid.has_side_effects());

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    let rdx = VReg::Arch(ArchReg::X86(X86Reg::Rdx));
    let xgetbv = OpKind::X86XGetBv {
        dst_low: rax,
        dst_high: rdx,
        selector: rcx,
    };
    assert_eq!(xgetbv.dests(), vec![rax, rdx]);
    assert!(xgetbv.has_side_effects());
    assert!(!xgetbv.reads_memory());
    assert!(!xgetbv.writes_memory());

    let xsetbv = OpKind::X86XSetBv {
        selector: rcx,
        src_low: rax,
        src_high: rdx,
    };
    assert!(xsetbv.dests().is_empty());
    assert!(xsetbv.has_side_effects());
    assert!(!xsetbv.reads_memory());
    assert!(!xsetbv.writes_memory());
}

#[test]
fn x86_three_d_now_metadata_tracks_atomic_destructive_operands() {
    let dst = VReg::virt(0);
    let src1 = VReg::virt(1);
    let src2 = VReg::virt(2);
    let op = OpKind::X86ThreeDNow {
        dst,
        src1,
        src2,
        kind: X86ThreeDNowKind::PfAcc,
    };

    assert_eq!(op.dests(), vec![dst]);
    assert_eq!(op.source_vregs(), vec![src1, src2]);
    assert!(!op.reads_memory());
    assert!(!op.writes_memory());
    assert!(!op.has_side_effects());
    assert!(!op.is_jit_safe());

    let unary = OpKind::X86ThreeDNow {
        dst,
        src1,
        src2,
        kind: X86ThreeDNowKind::PfRcp,
    };
    assert_eq!(unary.source_vregs(), vec![src2]);
}

#[test]
fn test_op_dests() {
    let op = OpKind::Add {
        dst: VReg::virt(0),
        src1: VReg::virt(1),
        src2: SrcOperand::imm(5),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    };
    assert_eq!(op.dests(), vec![VReg::virt(0)]);

    let op = OpKind::Store {
        src: VReg::virt(0),
        addr: Address::Absolute(0x1000),
        width: MemWidth::B8,
    };
    assert!(op.dests().is_empty());
    assert!(op.has_side_effects());
    assert!(op.writes_memory());
}

#[test]
fn x86_string_dests_are_kind_and_rep_precise() {
    let rax = VReg::virt(0);
    let rcx = VReg::virt(1);
    let rsi = VReg::virt(2);
    let rdi = VReg::virt(3);
    let make = |kind, rep| OpKind::X86String {
        kind,
        rep,
        accumulator: rax,
        src_index: rsi,
        dst_index: rdi,
        count: rcx,
        src_segment: None,
        width: MemWidth::B1,
        address_width: OpWidth::W64,
    };

    assert_eq!(
        make(X86StringKind::Movs, X86RepMode::None).dests(),
        vec![rsi, rdi]
    );
    assert_eq!(
        make(X86StringKind::Stos, X86RepMode::Rep).dests(),
        vec![rdi, rcx]
    );
    assert_eq!(
        make(X86StringKind::Lods, X86RepMode::Rep).dests(),
        vec![rax, rsi, rcx]
    );
    assert_eq!(
        make(X86StringKind::Scas, X86RepMode::None).dests(),
        vec![rdi]
    );
    assert_eq!(
        make(X86StringKind::Cmps, X86RepMode::Repe).dests(),
        vec![rsi, rdi, rcx]
    );
}

#[cfg(test)]
mod fp_status {
    use crate::ir::ops::*;
    use crate::ir::types::*;
    use crate::ir::types::{ArchReg, OpWidth, VReg, VecElementType, X86Reg};

    fn scalar_conversion(suppress_exceptions: bool) -> OpKind {
        OpKind::X86FpToInt {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
            src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
            elem: VecElementType::F32,
            int_width: OpWidth::W32,
            signed: true,
            truncate: false,
            round: FpRoundMode::Dynamic,
            suppress_exceptions,
        }
    }

    fn scalar_int_to_fp(
        elem: VecElementType,
        int_width: OpWidth,
        suppress_exceptions: bool,
    ) -> OpKind {
        OpKind::X86IntToFp {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
            merge: VReg::Arch(ArchReg::X86(X86Reg::Xmm(2))),
            src: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
            elem,
            int_width,
            signed: true,
            round: FpRoundMode::Dynamic,
            suppress_exceptions,
            zero_upper: true,
        }
    }

    fn scalar_fp_convert(
        from: VecElementType,
        to: VecElementType,
        suppress_exceptions: bool,
    ) -> OpKind {
        OpKind::X86FpConvert {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
            merge: VReg::Arch(ArchReg::X86(X86Reg::Xmm(2))),
            src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(3))),
            mask: None,
            from,
            to,
            mask_zeroing: false,
            round: FpRoundMode::Dynamic,
            suppress_exceptions,
            zero_upper: true,
        }
    }

    #[test]
    fn scalar_fp_to_int_is_side_effecting_exactly_without_sae() {
        assert!(scalar_conversion(false).has_side_effects());
        assert!(!scalar_conversion(true).has_side_effects());

        let mut invalid = scalar_conversion(true);
        let OpKind::X86FpToInt { round, .. } = &mut invalid else {
            unreachable!()
        };
        *round = FpRoundMode::RoundNearestTiesAway;
        assert!(invalid.has_side_effects(), "invalid IR must fail closed");
    }

    #[test]
    fn scalar_int_to_fp_classifies_status_exactness_and_invalid_ir() {
        assert!(scalar_int_to_fp(VecElementType::F32, OpWidth::W64, false).has_side_effects());
        assert!(scalar_int_to_fp(VecElementType::F16, OpWidth::W32, false).has_side_effects());
        assert!(!scalar_int_to_fp(VecElementType::F32, OpWidth::W64, true).has_side_effects());
        assert!(
            !scalar_int_to_fp(VecElementType::F64, OpWidth::W32, false).has_side_effects(),
            "binary64 exactly represents the complete 32-bit integer domain"
        );

        let mut invalid = scalar_int_to_fp(VecElementType::F64, OpWidth::W32, true);
        let OpKind::X86IntToFp { round, .. } = &mut invalid else {
            unreachable!()
        };
        *round = FpRoundMode::RoundNearestTiesAway;
        assert!(invalid.has_side_effects(), "invalid IR must fail closed");
    }

    #[test]
    fn scalar_fp_convert_classifies_status_sae_and_invalid_ir() {
        assert!(
            scalar_fp_convert(VecElementType::F16, VecElementType::F64, false).has_side_effects()
        );
        assert!(
            scalar_fp_convert(VecElementType::F64, VecElementType::F16, false).has_side_effects()
        );
        assert!(
            !scalar_fp_convert(VecElementType::F64, VecElementType::F32, true).has_side_effects()
        );

        let invalid_same = scalar_fp_convert(VecElementType::F32, VecElementType::F32, true);
        assert!(
            invalid_same.has_side_effects(),
            "invalid IR must fail closed"
        );
        let mut invalid_round = scalar_fp_convert(VecElementType::F64, VecElementType::F32, true);
        let OpKind::X86FpConvert { round, .. } = &mut invalid_round else {
            unreachable!()
        };
        *round = FpRoundMode::RoundNearestTiesAway;
        assert!(
            invalid_round.has_side_effects(),
            "invalid IR must fail closed"
        );
    }
}
