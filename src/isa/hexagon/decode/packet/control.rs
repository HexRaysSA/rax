//! V69 Tables 2-2 and §11.2. The transfer diagram on p.202 omits
//! later control registers, which have individual revision gates here.
use super::*;

pub(super) fn check_operand(op: &DecodedOp, isa: HexagonIsa) -> Result<(), OpcodeRestriction> {
    use Opcode::*;
    let (read, pair) = match op.opcode {
        A2_tfrcrr => (true, false),
        A2_tfrrcr => (false, false),
        A4_tfrcpp => (true, true),
        A4_tfrpcp => (false, true),
        _ => return Ok(()),
    };
    // These four TypeCR encodings have the same two five-bit fields.
    // Validate the pair bases before exposing either field to a consumer.
    let src = ((op.word >> 16) & 31) as u8;
    let dst = (op.word & 31) as u8;
    if op.word & 0x3fe0 != 0 || (pair && (src | dst) & 1 != 0) {
        return Err(OpcodeRestriction::ControlEncoding);
    }
    let index = if read { src } else { dst };
    match index {
        14 | 15 if !isa_at_least(isa, HexagonIsa::V55) => Err(OpcodeRestriction::CycleCounter),
        16 | 17 if !frames::has_frame_registers(isa) => Err(OpcodeRestriction::FrameRegister),
        18 | 19 if !crate::isa::hexagon::counters::supported(isa) => {
            Err(OpcodeRestriction::PacketCounter)
        }
        20..=29 => Err(OpcodeRestriction::ReservedControl { index, read }),
        30 | 31 if !isa_at_least(isa, HexagonIsa::V62) => Err(OpcodeRestriction::Qtimer),
        _ => Ok(()),
    }
}
