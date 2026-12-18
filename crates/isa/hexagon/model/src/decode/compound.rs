//! V68 §§8.5–8.6. A compound word contains one transfer or compare
//! and one PC-relative jump. Only the branch displacement is extendable.

use super::*;

pub(super) fn transfer(decoded: &DecodedOp, immext: Option<u32>) -> Option<(DecodedInsn, bool)> {
    let dst = subreg(field_u8(decoded, b'd')?);
    let value = match decoded.opcode {
        Opcode::J4_jumpseti => JumpSetSrc::Imm(decode_field_uimm(decoded, b'I', None)?.0),
        Opcode::J4_jumpsetr => JumpSetSrc::Reg(subreg(field_u8(decoded, b's')?)),
        _ => return None,
    };
    let (offset, used) = decode_field_scaled_simm(decoded, b'i', immext, 2)?;
    Some((DecodedInsn::JumpSet { dst, value, offset }, used))
}

pub(super) fn compare(
    decoded: &DecodedOp,
    name: &str,
    immext: Option<u32>,
) -> Option<(DecodedInsn, bool)> {
    // name == "J4_<cmp>_<cond>_jump[nv]_<hint>"
    let body = name.strip_prefix("J4_")?;
    // Split off the hint (last segment, "_t" or "_nt"): no architectural effect.
    let body = body
        .strip_suffix("_t")
        .or_else(|| body.strip_suffix("_nt"))?;
    let new_value = body.ends_with("_jumpnv");
    let core = body
        .strip_suffix("_jumpnv")
        .or_else(|| body.strip_suffix("_jump"))?;
    // core == "<cmp>_<cond>"; cond is the final "_<tp0|fp0|tp1|fp1|t|f>".
    let (cmp, cond) = core.rsplit_once('_')?;

    // Taken sense + predicate-to-write from the condition segment.
    let (sense, write_pred) = match cond {
        "tp0" => (true, Some(0u8)),
        "fp0" => (false, Some(0u8)),
        "tp1" => (true, Some(1u8)),
        "fp1" => (false, Some(1u8)),
        "t" => (true, None),
        "f" => (false, None),
        _ => return None,
    };

    // Only the branch offset (`ri`) is imm-extensible (`fIMMEXT(riV)`); the
    // compare immediate `#u5` is a fixed 5-bit field and is never extended.
    let (offset, used) = decode_field_scaled_simm(decoded, b'i', immext, 2)?;
    // A _jumpnv source is a three-bit producer distance. Its other
    // register, when present, is a full five-bit Rt. Only predicate-writing
    // compound compares use Table 10-3 for each source independently.
    let src = field_u8(decoded, b's')?;
    let rhs = field_u8(decoded, b't').unwrap_or(0);
    let (src1, src2) = if new_value {
        (src, rhs)
    } else {
        (subreg(src), subreg(rhs))
    };

    let kind = match cmp {
        "cmpeq" => CmpJumpKind::Eq,
        "cmpgt" => CmpJumpKind::Gt,
        "cmpgtu" => CmpJumpKind::Gtu,
        "cmplt" => CmpJumpKind::Lt,
        "cmpltu" => CmpJumpKind::Ltu,
        "cmpeqn1" => CmpJumpKind::EqN1,
        "cmpgtn1" => CmpJumpKind::GtN1,
        "tstbit0" => CmpJumpKind::TstBit0,
        "cmpeqi" => CmpJumpKind::EqImm(decode_field_uimm(decoded, b'I', None)?.0 as i32),
        "cmpgti" => CmpJumpKind::GtImm(decode_field_uimm(decoded, b'I', None)?.0 as i32),
        "cmpgtui" => CmpJumpKind::GtuImm(decode_field_uimm(decoded, b'I', None)?.0),
        _ => return None,
    };

    Some((
        DecodedInsn::CompoundCmpJump {
            kind,
            src1,
            src2,
            write_pred,
            sense,
            new_value,
            offset,
        },
        used,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use opcode::{ENCODINGS_BY_ICLASS, ENCODINGS_MISC};
    #[test]
    fn j4_sources_distinguish_compact_fields_from_new_value_and_full_rt() {
        let regs = [0u8, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23];
        let mut counts = [0usize; 3];
        for enc in ENCODINGS_BY_ICLASS
            .into_iter()
            .flatten()
            .chain(ENCODINGS_MISC)
        {
            let name = opcode::opcode_name(enc.opcode);
            if !name.starts_with("J4_") || !name.contains("_jump") || name.starts_with("J4_jumpset")
            {
                continue;
            }
            let word = enc.value | 0xc000;
            if name.contains("_jumpnv_") {
                counts[2] += 1;
                // The encoded value 2 always names the previous producer.
                // A register compare takes a five-bit second input.
                let rt = opcode::decode_word(word).unwrap().field(b't').is_some();
                for index in 0..if rt { 32 } else { 1 } {
                    let insn = decode(word | (2 << 16) | (index << 8), None, HexagonIsa::V68).insn;
                    assert!(
                        matches!(insn,DecodedInsn::CompoundCmpJump{new_value:true,src1:2,src2,write_pred:None,..} if src2==index as u8),
                        "{name} {index} {insn:?}"
                    );
                }
            } else {
                let rt = opcode::decode_word(word).unwrap().field(b't').is_some();
                counts[usize::from(rt)] += 1;
                for (s, &rs) in regs.iter().enumerate() {
                    for (t, &rt) in regs.iter().take(if rt { 16 } else { 1 }).enumerate() {
                        let insn = decode(
                            word | ((s as u32) << 16) | ((t as u32) << 8),
                            None,
                            HexagonIsa::V68,
                        )
                        .insn;
                        assert!(
                            matches!(insn,DecodedInsn::CompoundCmpJump{new_value:false,src1,src2,write_pred:Some(_),..} if (src1,src2)==(rs,rt)),
                            "{name} {rs} {rt} {insn:?}"
                        );
                    }
                }
            }
        }
        assert_eq!(counts, [48, 24, 44]);
    }
}
