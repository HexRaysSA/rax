//! Control-register profiles and the additional register writes of raw stack forms.
use super::*;

/// V60's exception table introduces the bound check in V61. V62
/// is the first public RAX profile with C16/C17 (LLVM FrameLimit/Key).
pub(crate) fn has_frame_registers(isa: HexagonIsa) -> bool {
    isa_at_least(isa, HexagonIsa::V62)
}

/// V68 Table 8-15. An enabled overflow is precise in User and Guest modes.
pub(crate) const FRAME_OVERFLOW: u8 = 0x27;

pub(super) fn check_operand(op: &DecodedOp, isa: HexagonIsa) -> Result<(), OpcodeRestriction> {
    use Opcode::*;
    let control = match op.opcode {
        A2_tfrcrr | A4_tfrcpp => field_u8(op, b's'),
        A2_tfrrcr | A4_tfrpcp => field_u8(op, b'd'),
        L2_deallocframe | L4_return | L4_return_t | L4_return_f | L4_return_tnew_pt
        | L4_return_tnew_pnt | L4_return_fnew_pt | L4_return_fnew_pnt => {
            if op.word & 1 != 0 {
                return Err(OpcodeRestriction::FramePair);
            }
            None
        }
        _ => None,
    };
    if matches!(control, Some(14 | 15)) && !isa_at_least(isa, HexagonIsa::V55) {
        return Err(OpcodeRestriction::CycleCounter);
    }
    if matches!(control, Some(30 | 31)) && !isa_at_least(isa, HexagonIsa::V62) {
        return Err(OpcodeRestriction::Qtimer);
    }
    if matches!(control, Some(18 | 19)) && !crate::isa::hexagon::counters::supported(isa) {
        return Err(OpcodeRestriction::PacketCounter);
    }
    if matches!(control, Some(16 | 17)) && !has_frame_registers(isa) {
        return Err(OpcodeRestriction::FrameRegister);
    }
    Ok(())
}

/// V68 pp.270,272,329. Allocation also writes FP and deallocation
/// also writes SP. A raw explicit result can select that same register.
pub(crate) fn duplicate_frame_write(insn: &DecodedInsn) -> Option<u8> {
    match insn {
        DecodedInsn::AllocFrame { base: 30, .. } => Some(30),
        DecodedInsn::DeallocFrame { dst: Some(28), .. }
        | DecodedInsn::DeallocReturn { dst: Some(28), .. } => Some(29),
        _ => None,
    }
}
