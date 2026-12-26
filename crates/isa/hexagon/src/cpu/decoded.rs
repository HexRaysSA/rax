//! Decoded instruction words of a processor. Every packet needs each of them
//! twice, for its admission and for its execution.
use crate::decode::{DecodedInsn, DecodedWord, OpcodeRestriction, packet_word};
use crate::opcode::Opcode;
use rax_core::guest::HexagonIsa;

const ENTRIES: usize = 512;

/// All inputs and results of `packet_word` besides the revision, which a
/// processor never changes.
#[derive(Clone, Copy)]
struct Entry {
    word: u32,
    prefix: Option<u32>,
    insn: DecodedInsn,
    used_ext: bool,
    opcode: Option<Opcode>,
    result: Option<u8>,
}

/// A direct-mapped table, allocated by the first lookup.
#[derive(Default)]
pub(super) struct DecodedWords(Vec<Option<Entry>>);

impl DecodedWords {
    /// The same as `packet_word`.
    pub(super) fn get(
        &mut self,
        word: u32,
        prefix: Option<u32>,
        isa: HexagonIsa,
    ) -> Result<(DecodedWord, Option<u8>), OpcodeRestriction> {
        if self.0.is_empty() {
            self.0.resize(ENTRIES, None);
        }
        let hash = word.wrapping_mul(0x9e37_79b1) >> (u32::BITS - ENTRIES.ilog2());
        let slot = &mut self.0[hash as usize];
        if let Some(entry) = slot
            && (entry.word, entry.prefix) == (word, prefix)
        {
            let decoded = DecodedWord {
                insn: entry.insn,
                used_ext: entry.used_ext,
                opcode: entry.opcode,
            };
            return Ok((decoded, entry.result));
        }
        let (decoded, result) = packet_word(word, prefix, isa)?;
        *slot = Some(Entry {
            word,
            prefix,
            insn: decoded.insn,
            used_ext: decoded.used_ext,
            opcode: decoded.opcode,
            result,
        });
        Ok((decoded, result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_returns_what_the_decoder_returns() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for isa in [HexagonIsa::V5, HexagonIsa::V69] {
            let mut table = DecodedWords::default();
            for _ in 0..40_000 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                // Few enough words that many of them repeat and collide.
                let word = (state as u32 & 0x1f00_c0e7).wrapping_mul(0x11);
                let prefix = (state >> 40 & 1 != 0).then_some((state >> 32) as u32 & 0x40);
                let expected = packet_word(word, prefix, isa);
                let decoded = table.get(word, prefix, isa);
                let text =
                    |result: Result<(DecodedWord, Option<u8>), OpcodeRestriction>| match result {
                        Ok((decoded, result)) => format!(
                            "{:?} {} {:?} {result:?}",
                            decoded.insn, decoded.used_ext, decoded.opcode
                        ),
                        Err(error) => error.to_string(),
                    };
                assert_eq!(text(decoded), text(expected), "{word:#010x} {prefix:x?}");
            }
        }
    }
}
