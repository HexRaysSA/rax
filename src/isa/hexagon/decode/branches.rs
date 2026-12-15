//! JR words with a 32-bit target in Rs. Register-versus-zero tests with
//! a PC-relative target belong to the direct jump group.

use super::{DecodedInsn, DecodedOp, HexagonIsa, Opcode, field_u8, pred_cond};

/// In V5x pp.239 and 248, bit 12 of an old-predicate jump is unused.
/// V60 assigns it a direction hint. The source fields are identical and
/// .new encodings have their own hint bit on every supported revision.
pub(super) fn for_revision(opcode: Opcode, isa: HexagonIsa) -> Opcode {
    use Opcode::*;
    if !matches!(isa, HexagonIsa::V4 | HexagonIsa::V5 | HexagonIsa::V55) {
        return opcode;
    }
    match opcode {
        J2_jumptpt => J2_jumpt,
        J2_jumpfpt => J2_jumpf,
        J2_jumprtpt => J2_jumprt,
        J2_jumprfpt => J2_jumprf,
        _ => opcode,
    }
}

pub(super) fn indirect(decoded: &DecodedOp) -> Option<DecodedInsn> {
    use Opcode::*;
    let src = field_u8(decoded, b's')?;
    let (sense, pred_new) = match decoded.opcode {
        // V69 §8.8 and p.204 give hintjr an empty architectural operation.
        J4_hintjumpr => return Some(DecodedInsn::HintJumpReg { src }),
        J2_jumpr | J2_jumprh => return Some(DecodedInsn::JumpReg { src }),
        J2_callr | J2_callrh => return Some(DecodedInsn::CallReg { src, pred: None }),
        J2_callrt | J2_callrf => {
            let pred = field_u8(decoded, b'u')?;
            let sense = decoded.opcode == J2_callrt;
            return Some(DecodedInsn::CallReg {
                src,
                pred: Some(pred_cond(pred, sense, false)),
            });
        }
        J2_jumprt | J2_jumprtpt => (true, false),
        J2_jumprf | J2_jumprfpt => (false, false),
        J2_jumprtnew | J2_jumprtnewpt => (true, true),
        J2_jumprfnew | J2_jumprfnewpt => (false, true),
        _ => return None,
    };
    Some(DecodedInsn::JumpRegCond {
        src,
        pred: field_u8(decoded, b'u')?,
        sense,
        pred_new,
    })
}
