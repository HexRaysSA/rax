//! Optimizer contracts for AVX10.2 saturating-conversion effects.

use super::*;
use crate::ir::ops::X86SatFpFormat;

fn conversion(
    mask: Option<VReg>,
    zeroing: bool,
    suppress_exceptions: bool,
    width: VecWidth,
) -> OpKind {
    OpKind::VCvtFpToIntSat {
        dst: VReg::virt(2),
        src: VReg::virt(0),
        mask,
        fp_elem: X86SatFpFormat::F32,
        int_elem: VecElementType::I8,
        width,
        signed: true,
        truncate: true,
        round: FpRoundMode::RoundTowardZero,
        zeroing,
        suppress_exceptions,
    }
}

fn rounded_conversion(round: FpRoundMode, suppress_exceptions: bool, width: VecWidth) -> OpKind {
    OpKind::VCvtFpToIntSat {
        dst: VReg::virt(2),
        src: VReg::virt(0),
        mask: None,
        fp_elem: X86SatFpFormat::F32,
        int_elem: VecElementType::I8,
        width,
        signed: false,
        truncate: false,
        round,
        zeroing: false,
        suppress_exceptions,
    }
}

fn bf16_conversion(round: FpRoundMode) -> OpKind {
    OpKind::VCvtFpToIntSat {
        dst: VReg::virt(2),
        src: VReg::virt(0),
        mask: None,
        fp_elem: X86SatFpFormat::BF16,
        int_elem: VecElementType::I8,
        width: VecWidth::V128,
        signed: true,
        truncate: false,
        round,
        zeroing: false,
        suppress_exceptions: false,
    }
}

fn scalar_conversion(
    elem: VecElementType,
    int_width: OpWidth,
    suppress_exceptions: bool,
) -> OpKind {
    OpKind::X86ScalarFpToIntSat {
        dst: VReg::virt(2),
        src: VReg::virt(0),
        elem,
        int_width,
        signed: true,
        suppress_exceptions,
    }
}

#[test]
fn saturating_conversion_metadata_tracks_merge_mask_and_mxcsr_effects() {
    let merging = conversion(Some(VReg::virt(1)), false, false, VecWidth::V128);
    assert_eq!(merging.dests(), vec![VReg::virt(2)]);
    assert_eq!(
        merging.source_vregs(),
        vec![VReg::virt(0), VReg::virt(1), VReg::virt(2)]
    );
    assert!(merging.has_side_effects());
    assert!(!merging.is_jit_safe());
    assert!(!make_op(0, merging).is_jit_safe());

    let zeroing = conversion(Some(VReg::virt(1)), true, false, VecWidth::V128);
    assert_eq!(zeroing.source_vregs(), vec![VReg::virt(0), VReg::virt(1)]);
    assert!(zeroing.has_side_effects());

    let sae = conversion(Some(VReg::virt(1)), false, true, VecWidth::V512);
    assert!(!sae.has_side_effects());
    assert!(!sae.is_jit_safe());

    let narrowing_sae = OpKind::VCvtFpToIntSat {
        dst: VReg::virt(2),
        src: VReg::virt(0),
        mask: None,
        fp_elem: X86SatFpFormat::F64,
        int_elem: VecElementType::I32,
        width: VecWidth::V256,
        signed: true,
        truncate: true,
        round: FpRoundMode::RoundTowardZero,
        zeroing: false,
        suppress_exceptions: true,
    };
    assert!(!narrowing_sae.has_side_effects());

    let mut malformed_narrowing = narrowing_sae.clone();
    let OpKind::VCvtFpToIntSat { width, .. } = &mut malformed_narrowing else {
        unreachable!()
    };
    *width = VecWidth::V512;
    assert!(malformed_narrowing.has_side_effects());

    let malformed = conversion(None, true, true, VecWidth::V128);
    assert!(malformed.has_side_effects());

    let mxcsr_rounded = rounded_conversion(FpRoundMode::Dynamic, false, VecWidth::V128);
    assert!(mxcsr_rounded.has_side_effects());

    let embedded = rounded_conversion(FpRoundMode::RoundDown, true, VecWidth::V512);
    assert!(!embedded.has_side_effects());

    assert!(!bf16_conversion(FpRoundMode::RoundNearest).has_side_effects());
    assert!(bf16_conversion(FpRoundMode::Dynamic).has_side_effects());

    for malformed in [
        rounded_conversion(FpRoundMode::Dynamic, true, VecWidth::V512),
        rounded_conversion(FpRoundMode::RoundUp, false, VecWidth::V512),
        rounded_conversion(FpRoundMode::RoundNearest, true, VecWidth::V128),
        rounded_conversion(FpRoundMode::RoundNearestTiesAway, true, VecWidth::V512),
    ] {
        assert!(malformed.has_side_effects());
    }
}

#[test]
fn dce_preserves_status_and_malformed_boundaries_but_removes_dead_sae_result() {
    for operation in [
        conversion(None, false, false, VecWidth::V128),
        conversion(None, true, true, VecWidth::V128),
    ] {
        let mut block = SmirBlock::new(BlockId(0), 0x1000);
        block.push_op(make_op(0, operation));
        block.set_terminator(Terminator::Return { values: vec![] });
        assert_eq!(dead_code_elimination(&mut block), 0);
        assert_eq!(block.ops.len(), 1);
    }

    let mut sae = SmirBlock::new(BlockId(0), 0x1000);
    sae.push_op(make_op(0, conversion(None, false, true, VecWidth::V512)));
    sae.set_terminator(Terminator::Return { values: vec![] });
    assert_eq!(dead_code_elimination(&mut sae), 1);
    assert!(sae.ops.is_empty());

    let mut embedded = SmirBlock::new(BlockId(0), 0x1000);
    embedded.push_op(make_op(
        0,
        rounded_conversion(FpRoundMode::RoundDown, true, VecWidth::V512),
    ));
    embedded.set_terminator(Terminator::Return { values: vec![] });
    assert_eq!(dead_code_elimination(&mut embedded), 1);
    assert!(embedded.ops.is_empty());

    let mut bf16 = SmirBlock::new(BlockId(0), 0x1000);
    bf16.push_op(make_op(0, bf16_conversion(FpRoundMode::RoundNearest)));
    bf16.set_terminator(Terminator::Return { values: vec![] });
    assert_eq!(dead_code_elimination(&mut bf16), 1);
    assert!(bf16.ops.is_empty());
}

#[test]
fn scalar_saturation_metadata_and_dce_preserve_mxcsr_and_malformed_boundaries() {
    let ordinary = scalar_conversion(VecElementType::F32, OpWidth::W32, false);
    assert_eq!(ordinary.dests(), vec![VReg::virt(2)]);
    assert_eq!(ordinary.source_vregs(), vec![VReg::virt(0)]);
    assert!(ordinary.has_side_effects());
    assert!(!ordinary.is_jit_safe());
    assert!(!make_op(0, ordinary.clone()).is_jit_safe());

    let sae = scalar_conversion(VecElementType::F64, OpWidth::W64, true);
    assert!(!sae.has_side_effects());

    for malformed in [
        scalar_conversion(VecElementType::F16, OpWidth::W32, true),
        scalar_conversion(VecElementType::F32, OpWidth::W16, true),
    ] {
        assert!(malformed.has_side_effects());
    }

    let mut status = SmirBlock::new(BlockId(0), 0x1000);
    status.push_op(make_op(0, ordinary));
    status.set_terminator(Terminator::Return { values: vec![] });
    assert_eq!(dead_code_elimination(&mut status), 0);
    assert_eq!(status.ops.len(), 1);

    let mut dead_sae = SmirBlock::new(BlockId(0), 0x1000);
    dead_sae.push_op(make_op(0, sae));
    dead_sae.set_terminator(Terminator::Return { values: vec![] });
    assert_eq!(dead_code_elimination(&mut dead_sae), 1);
    assert!(dead_sae.ops.is_empty());

    let mut malformed = SmirBlock::new(BlockId(0), 0x1000);
    malformed.push_op(make_op(
        0,
        scalar_conversion(VecElementType::F16, OpWidth::W32, true),
    ));
    malformed.set_terminator(Terminator::Return { values: vec![] });
    assert_eq!(dead_code_elimination(&mut malformed), 0);
    assert_eq!(malformed.ops.len(), 1);
}
