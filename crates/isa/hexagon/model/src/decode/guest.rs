//! V4+ TypeCR transfers. LLVM 22.1.8 HexagonDepInstrInfo.td G4_tfrg*.
//! The user-mode opcode table has no guest register class. Keep all five
//! register bits here. The execution profile determines which Gs exist.
use super::packet::OpcodeRestriction;
use super::{DecodedInsn, DecodedWord};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GuestTransfer {
    pub guest: u8,
    pub gpr: u8,
    pub pair: bool,
    pub to_guest: bool,
}

impl GuestTransfer {
    /// Packet-entry values for a GPR-to-guest transfer. Pair alignment
    /// and the five-bit register indices were checked by decode.
    pub fn source(self, r: &[u32; 32]) -> [u32; 2] {
        let first = usize::from(self.gpr);
        [r[first], if self.pair { r[first + 1] } else { 0 }]
    }

    pub fn opcode(self) -> &'static str {
        match (self.to_guest, self.pair) {
            (false, false) => "G4_tfrgcrr",
            (false, true) => "G4_tfrgcpp",
            (true, false) => "G4_tfrgrcr",
            (true, true) => "G4_tfrgpcp",
        }
    }

    pub fn operands(self) -> (u8, u8) {
        if self.to_guest {
            (self.gpr, self.guest)
        } else {
            (self.guest, self.gpr)
        }
    }

    pub(super) fn decode(word: u32) -> Result<Option<Self>, OpcodeRestriction> {
        let (to_guest, pair) = match word & 0xffe0_0000 {
            0x6a20_0000 => (false, false),
            0x6820_0000 => (false, true),
            0x6200_0000 => (true, false),
            0x6300_0000 => (true, true),
            _ => return Ok(None),
        };
        let src = ((word >> 16) & 31) as u8;
        let dst = (word & 31) as u8;
        if word & 0x3fe0 != 0 || (pair && (src | dst) & 1 != 0) {
            return Err(OpcodeRestriction::ReservedGuest);
        }
        let (guest, gpr) = if to_guest { (dst, src) } else { (src, dst) };
        Ok(Some(Self {
            guest,
            gpr,
            pair,
            to_guest,
        }))
    }

    pub(super) fn decoded(self) -> (DecodedWord, Option<u8>) {
        // Only a scalar general register qualifies as an Nt.new producer.
        (
            DecodedWord {
                insn: DecodedInsn::GuestTransfer(self),
                used_ext: false,
                opcode: None,
            },
            (!self.to_guest && !self.pair).then_some(self.gpr),
        )
    }
}

#[cfg(all(test, feature = "decoder"))]
mod tests {
    use super::super::{HexagonIsa::*, packet_word};
    use super::*;

    #[test]
    fn g4_register_file_fields_and_reserved_combinations() {
        for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
            for (base, store, pair) in [
                (0x6a20_c000u32, false, false),
                (0x6820_c000, false, true),
                (0x6200_c000, true, false),
                (0x6300_c000, true, true),
            ] {
                for src in 0..32u8 {
                    for dst in 0..32u8 {
                        let word = base | u32::from(src) << 16 | u32::from(dst);
                        let decoded = packet_word(word, None, isa);
                        if pair && (src % 2 != 0 || dst % 2 != 0) {
                            assert!(matches!(decoded, Err(OpcodeRestriction::ReservedGuest)));
                            continue;
                        }
                        let (op, producer) = decoded.unwrap();
                        let DecodedInsn::GuestTransfer(access) = op.insn else {
                            panic!("{word:08x}")
                        };
                        assert_eq!((access.to_guest, access.pair), (store, pair));
                        assert_eq!(
                            (access.guest, access.gpr),
                            if store { (dst, src) } else { (src, dst) }
                        );
                        assert_eq!(producer, (!store && !pair).then_some(dst));
                    }
                }
                for bit in 5..=13 {
                    assert!(matches!(
                        packet_word(base | 1 << bit, None, isa),
                        Err(OpcodeRestriction::ReservedGuest)
                    ));
                }
            }
        }
    }
}
