//! Control transfers to USR, including the low half of C9:8.
//! V5x Table 2-6 and V69 Table 2-3. Internal sticky-bit updates are
//! distinct from guest writes of the complete control register.
use crate::config::HexagonIsa;

/// PFA reports a prefetch in progress. Software cannot start or stop one
/// by assigning a value to USR.
pub(crate) const PFA: u32 = 1 << 31;

pub(crate) fn writable(isa: HexagonIsa) -> u32 {
    const OVF: u32 = 1;
    const LPCFG: u32 = 0x3 << 8;
    const COUNT_MODES: u32 = 0x7 << 10;
    const HFD_HFI: u32 = 0xf << 13;
    const HFIL2: u32 = 0x3 << 18;
    const FP: u32 = (0x1f << 25) | (3 << 22) | (0x1f << 1);
    let common = OVF | LPCFG | HFD_HFI;
    match isa {
        // V5x §1.5 introduces the FP fields. Keep the pre-V60
        // prefetch layout on V4, which predates the available table.
        HexagonIsa::V4 => common | HFIL2,
        HexagonIsa::V5 | HexagonIsa::V55 => common | HFIL2 | FP,
        _ => common | COUNT_MODES | FP,
    }
}

pub(crate) fn readable(isa: HexagonIsa) -> u32 {
    writable(isa) | PFA
}

#[cfg(test)]
mod tests {
    use crate::{
        config::HexagonIsa::V69,
        isa::hexagon::{
            decode::{PacketRules, packet_word},
            opcode,
        },
    };
    #[test]
    fn all_scalar_overflow_writers_exclude_a_whole_usr_transfer() {
        let mut tested = 0;
        for encoding in opcode::ENCODINGS_BY_ICLASS
            .iter()
            .flat_map(|group| group.iter())
        {
            if !opcode::writes_overflow(encoding.opcode) {
                continue;
            }
            // The checked LLVM inventory independently validates the set.
            // Decode each representative to ensure the actual selector
            // reaches the packet checker with the expected opcode.
            let word = encoding.value | 0xc000;
            let (decoded, _) = packet_word(word, None, V69).unwrap();
            assert_eq!(decoded.opcode, Some(encoding.opcode));
            for transfer in [0x6224_c008, 0x6324_c008] {
                for [first, last] in [[word, transfer], [transfer, word]] {
                    let mut packet = PacketRules::default();
                    for (n, raw) in [first & !0x8000, last].into_iter().enumerate() {
                        let (op, _) = packet_word(raw, None, V69).unwrap();
                        assert!(packet.word(raw));
                        assert_eq!(
                            packet.accept(&op.insn, op.opcode, V69),
                            n == 0,
                            "{:?} {first:x} {last:x}",
                            encoding.opcode
                        );
                    }
                }
            }
            tested += 1;
        }
        assert_eq!(tested, 203);
    }
}
