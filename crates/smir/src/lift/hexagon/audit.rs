//! Construct complete packets for the scalar lifting census. This checks
//! coverage of the imported encodings, not numerical correctness.
use super::{HexagonLifter, LiftContext, LiftError, SmirLifter, SourceArch};
use rax_core::guest::HexagonIsa;
use rax_model_hexagon::decode::{
    DecodedInsn, new_predicate_source, packet_word, predicate_producer, scalar_new_field,
};
use rax_model_hexagon::opcode::{
    self, ENCODINGS_BY_ICLASS, ENCODINGS_MISC, EncClass, Encoding, Opcode,
};

/// Lift an isolated decoded slot for inspecting its effects before packet
/// validation and writeback. Use `SmirLifter::lift_insn` for executable packets.
pub fn lift_decoded_slot(
    insn: &DecodedInsn,
    addr: u64,
    ctx: &mut LiftContext,
) -> Result<(Vec<crate::ir::ops::SmirOp>, crate::lift::ControlFlow), LiftError> {
    HexagonLifter::default_isa().lift_insn_inner(insn, addr, ctx)
}

/// Iterate over full-width scalar encodings for lift and execution audits.
pub fn encodings() -> impl Iterator<Item = &'static Encoding> {
    ENCODINGS_BY_ICLASS
        .into_iter()
        .flatten()
        .chain(ENCODINGS_MISC)
        .filter(|enc| enc.class == EncClass::Normal)
}

/// Supply the prefix and producer words required to exercise one encoding.
pub fn packet(enc: &Encoding, isa: HexagonIsa) -> Result<Vec<u32>, String> {
    let mut word = enc.value | 0xc000;
    if enc.opcode == Opcode::A4_ext {
        return Ok(vec![enc.value | 0x4000, 0x7800_c000]); // R0=##0
    }

    let prefix = enc
        .opcode
        .extension_field()
        .and_then(|(_, mandatory)| mandatory.then_some(0));
    // Use the canonical operands to discover dependencies before setting
    // the encoded instruction distance. Unavailable revisions must go
    // through the real lifting entry point for their rejection reason.
    let Ok((decoded, _)) = packet_word(word, prefix, isa) else {
        return Ok(vec![word]);
    };
    let mut words = Vec::with_capacity(4);
    if let Some(index) = new_predicate_source(&decoded.insn)
        && predicate_producer(&decoded.insn) != Some(index)
    {
        words.push(0xf201_4200 | index as u32); // Pn=cmp.eq(R1,R2)
    }
    if scalar_new_field(&decoded.insn).is_some() {
        // Nt for stores, Ns for new-value jumps. Prefixes do not count
        // towards distance. Set the middle of the three bits to encode
        // one preceding instruction (V69 §10.10).
        let letter = if matches!(decoded.insn, DecodedInsn::CompoundCmpJump { .. }) {
            b's'
        } else {
            b't'
        };
        let bit = opcode::decode_word(word)
            .and_then(|op| {
                op.fields
                    .iter()
                    .find(|f| f.letter == letter && f.bits.len() == 3)
            })
            .ok_or("missing three-bit scalar new-value operand")?
            .bits[1];
        word |= 1 << bit;
        words.push(0x7800_407c); // R28=#3, distinct from R0 address/data operands
    }
    if prefix.is_some() {
        words.push(0x0000_4000);
    }
    words.push(word);
    Ok(words)
}

fn probe(enc: &Encoding, isa: HexagonIsa) -> Result<(), String> {
    let mut lifter = HexagonLifter::new(isa);
    let mut ctx = LiftContext::new(SourceArch::Hexagon);
    for (index, word) in packet(enc, isa)?.into_iter().enumerate() {
        lifter
            .lift_insn(0x1000 + 4 * index as u64, &word.to_le_bytes(), &mut ctx)
            .map_err(|error| match error {
                LiftError::Unsupported { mnemonic, .. } => mnemonic,
                other => other.to_string(),
            })?;
    }
    Ok(())
}

impl HexagonLifter {
    /// Probe each full-width scalar opcode on V68, including its required
    /// prefix, predicate source, GPR source or extender consumer. Returns
    /// failed lifts including instructions introduced after V68.
    pub fn audit_unlifted_scalar() -> Vec<(&'static str, String)> {
        let mut out: Vec<_> = encodings()
            .filter_map(|enc| {
                probe(enc, HexagonIsa::V68)
                    .err()
                    .map(|reason| (opcode::opcode_name(enc.opcode), reason))
            })
            .collect();
        out.sort_unstable_by_key(|(name, _)| *name);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use HexagonIsa::*;

    #[test]
    fn complete_scalar_lifting_inventory_for_each_public_profile() {
        let mut profiles = [0; 10];
        let mut required = [0; 4];
        for enc in encodings() {
            for (i, isa) in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69]
                .into_iter()
                .enumerate()
            {
                let name = opcode::opcode_name(enc.opcode);
                let result = probe(enc, isa);
                let hinted = matches!(
                    enc.opcode,
                    Opcode::J2_jumptpt
                        | Opcode::J2_jumpfpt
                        | Opcode::J2_jumprtpt
                        | Opcode::J2_jumprfpt
                );
                if !hinted
                    && opcode::opcode_min_version(enc.opcode)
                        > [4, 5, 55, 60, 62, 65, 66, 67, 68, 69][i]
                {
                    assert!(
                        result.is_err_and(|reason| reason.contains("requires V")),
                        "{isa:?} {name}"
                    );
                    continue;
                }
                assert_eq!(result, Ok(()), "{isa:?} {name}");
                profiles[i] += 1;
                if isa == V69 {
                    let words = packet(enc, isa).unwrap();
                    let guard = words.first() == Some(&0xf201_4200);
                    let data = words.contains(&0x7800_407c);
                    required[0] += usize::from(guard);
                    required[1] += usize::from(data);
                    required[2] += usize::from(guard && data);
                    required[3] += usize::from(words.len() == 4);
                }
            }
        }
        assert_eq!(
            profiles,
            [1469, 1536, 1537, 1549, 1555, 1556, 1560, 1586, 1594, 1594]
        );
        // Independent source-syntax inventory: 230 .new predicate reads,
        // including 72 self-contained J4 compares, and 122 Nt/Ns uses.
        assert_eq!(required, [158, 122, 24, 6]);
    }
}
