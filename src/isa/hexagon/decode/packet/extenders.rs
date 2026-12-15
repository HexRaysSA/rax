//! V69 §§10.3, 10.9. A prefix is immediate, local to the packet, and
//! names one field even if the instruction carries several immediates.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Violation {
    Missing,
    Unexpected,
    NonAdjacent,
    Terminal,
}

impl Violation {
    pub(crate) fn warning(self) -> &'static str {
        match self {
            Self::Missing => "missing_constant_extender",
            Self::Unexpected => "unexpected_constant_extender",
            Self::NonAdjacent => "nonadjacent_constant_extender",
            Self::Terminal => "terminal_constant_extender",
        }
    }

    pub(crate) fn diagnostic(self) -> &'static str {
        match self {
            Self::Missing => "address requires a constant extender",
            Self::Unexpected => "instruction does not accept a constant extender",
            Self::NonAdjacent => "nonadjacent constant extender",
            Self::Terminal => "constant extender cannot end a packet",
        }
    }
}

impl PacketRules {
    /// SMIR accepts separate (address, word) calls. Only the exact next
    /// address can consume a prefix, including wrap at 0xffff_fffc.
    pub(crate) fn prefix_at(
        &self,
        packet_pc: u32,
        address: u32,
    ) -> Result<Option<u32>, OpcodeRestriction> {
        if self.extended.is_some() && packet_pc.wrapping_add(u32::from(self.words) * 4) != address {
            return Err(OpcodeRestriction::Extension(Violation::NonAdjacent));
        }
        Ok(self.extended)
    }
}

impl DecodedOp {
    /// The assembler must emit zeros here. Linked programs can contain
    /// overlapping operand bits. The prefix always supplies bits 31:6.
    pub(crate) fn extension_overlap(&self) -> bool {
        opcode::extension_field(self.opcode)
            .and_then(|(letter, _)| self.field(letter))
            .is_some_and(|field| field.value > 0x3f)
    }

    pub(in super::super) fn extension_operand(
        &self,
        prefix: Option<u32>,
    ) -> Result<bool, OpcodeRestriction> {
        use OpcodeRestriction::Extension;
        if self.opcode == Opcode::A4_ext {
            if (self.word >> 14) & 3 == 3 {
                return Err(Extension(Violation::Terminal));
            }
            if prefix.is_some() {
                return Err(Extension(Violation::Unexpected));
            }
        }
        let Some((_, required)) = opcode::extension_field(self.opcode) else {
            // PacketRules diagnoses disallowed prefixes after any more
            // specific SYSTEM or guest-register grouping violation.
            return Ok(false);
        };
        if prefix.is_none() && required {
            return Err(Extension(Violation::Missing));
        }
        Ok(prefix.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use HexagonIsa::*;

    #[test]
    fn every_normal_operand_admits_its_declared_prefix_and_uses_the_low_six_bits() {
        let mut totals = [0; 4];
        let mut overlap_checks = 0;
        for enc in opcode::ENCODINGS_BY_ICLASS
            .iter()
            .flat_map(|group| group.iter())
            .chain(opcode::ENCODINGS_MISC)
        {
            let code = enc.opcode;
            if opcode::opcode_min_version(code) > 69 {
                continue;
            }
            let word = enc.value
                | if code == Opcode::A4_ext {
                    0x4000
                } else {
                    0xc000
                };
            let Some((letter, mandatory)) = opcode::extension_field(code) else {
                assert!(decode(word, Some(0), V69).opcode.is_none(), "{code:?}");
                continue;
            };
            totals[usize::from(letter == b'I') * 2 + usize::from(mandatory)] += 1;
            let fields = opcode::decode_word(word).unwrap().fields;
            let bits = fields.iter().find(|f| f.letter == letter).unwrap().bits;
            assert!(bits.len() >= 6);
            let low = bits
                .iter()
                .rev()
                .take(6)
                .fold(0u32, |mask, bit| mask | (1 << bit));
            for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
                if isa_version(isa) < opcode::opcode_min_version(code) {
                    continue;
                }
                let bare = packet_word(word, None, isa);
                if mandatory {
                    assert!(
                        matches!(bare, Err(OpcodeRestriction::Extension(Violation::Missing))),
                        "{isa:?} {code:?}"
                    );
                } else {
                    assert!(!bare.unwrap().0.used_ext);
                }
                for prefix in [0, 0x03ff_ffff] {
                    let decoded = packet_word(word | low, Some(prefix), isa).unwrap().0;
                    assert!(decoded.used_ext, "{isa:?} {code:?}");
                }
                for bit in bits.iter().rev().skip(6) {
                    let changed = word | (1 << bit);
                    assert!(
                        opcode::decode_word(changed).unwrap().extension_overlap(),
                        "{isa:?} {code:?} {changed:#x}"
                    );
                    assert!(packet_word(changed, Some(0), isa).unwrap().0.used_ext);
                    overlap_checks += 1;
                }
            }
        }
        // Excludes the two duplex fields SA1_seti and SA1_addi.
        assert_eq!(totals, [307, 56, 16, 40]);
        assert!(overlap_checks > 0);
    }
}
