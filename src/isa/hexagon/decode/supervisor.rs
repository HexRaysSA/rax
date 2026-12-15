//! V69 PRM pp.312 and 346–347. S-register availability is a property
//! of the processor, distinct from the seven-bit instruction field.
use super::packet::OpcodeRestriction;
use super::{DecodedInsn, DecodedWord};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SupervisorOperation {
    Read,
    Write,
    Swap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SupervisorTransfer {
    pub operation: SupervisorOperation,
    pub system: u8,
    pub gpr: u8,
    pub pair: bool,
}

impl SupervisorTransfer {
    pub(crate) fn opcode(self) -> &'static str {
        use SupervisorOperation::*;
        match (self.operation, self.pair) {
            (Read, false) => "Y2_tfrscrr",
            (Read, true) => "Y4_tfrscpp",
            (Write, false) => "Y2_tfrsrcr",
            (Write, true) => "Y4_tfrspcp",
            (Swap, false) if self.system == 0 => "Y2_crswap0",
            (Swap, false) => "Y4_crswap1",
            (Swap, true) => "Y4_crswap10",
        }
    }

    pub(crate) fn writes_gpr(self) -> bool {
        self.operation != SupervisorOperation::Write
    }

    pub(super) fn decode(word: u32) -> Result<Option<Self>, OpcodeRestriction> {
        use SupervisorOperation::*;
        // Dash fields in the encoding diagrams are unused. In particular
        // bit 21 belongs to neither the source R index nor the S destination.
        let rx = ((word >> 16) & 31) as u8;
        let (operation, system, gpr, pair) = match word {
            _ if word & 0xff80_0000 == 0x6e80_0000 => {
                (Read, ((word >> 16) & 127) as u8, (word & 31) as u8, false)
            }
            _ if word & 0xff80_0000 == 0x6f00_0000 => {
                (Read, ((word >> 16) & 127) as u8, (word & 31) as u8, true)
            }
            _ if word & 0xffc0_0000 == 0x6700_0000 => (Write, (word & 127) as u8, rx, false),
            _ if word & 0xffc0_0000 == 0x6d00_0000 => (Write, (word & 127) as u8, rx, true),
            _ if word & 0xffe0_0000 == 0x6500_0000 => (Swap, 0, rx, false),
            _ if word & 0xffe0_0000 == 0x6520_0000 => (Swap, 1, rx, false),
            _ if word & 0xffc0_001f == 0x6d80_0000 => (Swap, 0, rx, true),
            _ => return Ok(None),
        };
        if pair && (gpr | system) & 1 != 0 {
            return Err(OpcodeRestriction::ReservedSupervisor);
        }
        Ok(Some(Self {
            operation,
            system,
            gpr,
            pair,
        }))
    }

    pub(super) fn decoded(self) -> (DecodedWord, Option<u8>) {
        // Only a single GPR result can be forwarded to Nt.new.
        (
            DecodedWord {
                insn: DecodedInsn::SupervisorTransfer(self),
                opcode: None,
                used_ext: false,
            },
            (self.writes_gpr() && !self.pair).then_some(self.gpr),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::{HexagonIsa::*, packet_word};
    use super::*;

    #[test]
    fn transfer_fields_pair_alignment_unused_bits_and_new_value_source() {
        use SupervisorOperation::*;
        for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
            for (base, ignored, operation, pair) in [
                (0x6e80_c000, 0x0000_3fe0, Read, false),
                (0x6f00_c000, 0x0000_3fe0, Read, true),
                (0x6700_c000, 0x0020_3f80, Write, false),
                (0x6d00_c000, 0x0020_3f80, Write, true),
                (0x6500_c000, 0x0000_3fff, Swap, false),
                (0x6520_c000, 0x0000_3fff, Swap, false),
                (0x6d80_c000, 0x0020_3fe0, Swap, true),
            ] {
                for gpr in 0..32u8 {
                    let is_swap = operation == Swap;
                    for system in 0..if is_swap { 1 } else { 128u8 } {
                        let fields = if operation == Read {
                            (u32::from(system) << 16) | u32::from(gpr)
                        } else {
                            (u32::from(gpr) << 16) | u32::from(system)
                        };
                        for unused in [0, ignored] {
                            let word = base | fields | unused;
                            let result = packet_word(word, None, isa);
                            if pair && (gpr | system) & 1 != 0 {
                                assert!(matches!(
                                    result,
                                    Err(OpcodeRestriction::ReservedSupervisor)
                                ));
                                continue;
                            }
                            let (decoded, source) = result.unwrap();
                            let DecodedInsn::SupervisorTransfer(actual) = decoded.insn else {
                                panic!("{isa:?} {word:08x}");
                            };
                            let expected = if base == 0x6520_c000 { 1 } else { system };
                            assert_eq!(
                                (actual.operation, actual.gpr, actual.system, actual.pair),
                                (operation, gpr, expected, pair)
                            );
                            assert_eq!(source, (!pair && operation != Write).then_some(gpr));
                            assert!(!decoded.used_ext);
                        }
                    }
                }
            }
        }
        for low in 1..32 {
            assert_eq!(SupervisorTransfer::decode(0x6d80_c000 | low).unwrap(), None);
        }
    }
}
