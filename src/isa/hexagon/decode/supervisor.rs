//! V69 PRM pp.312 and 346–347. S-register availability is a property
//! of the processor, distinct from the seven-bit instruction field.
use super::packet::OpcodeRestriction;
use super::{DecodedInsn, DecodedWord};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SupervisorOperation {
    Read,
    Write,
    Swap,
    Interrupt(InterruptOperation),
    SetPriority { predicate: u8 },
}

/// For reads, the transfer's GPR is the destination. The source selector
/// is carried here. For writes the transfer's GPR supplies the mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterruptOperation {
    Raise,
    Cancel,
    Disable,
    Enable,
    Assign,
    ReadAssignment { src: u8 },
    ReadMask { thread: u8 },
    WriteMask { predicate: u8 },
}

impl InterruptOperation {
    fn opcode(self) -> &'static str {
        use InterruptOperation::*;
        match self {
            Raise => "Y2_swi",
            Cancel => "Y2_cswi",
            Disable => "Y4_siad",
            Enable => "Y2_ciad",
            Assign => "Y2_iassignw",
            ReadAssignment { .. } => "Y2_iassignr",
            ReadMask { .. } => "Y2_getimask",
            WriteMask { .. } => "Y2_setimask",
        }
    }

    pub(crate) fn returns_gpr(self) -> bool {
        matches!(self, Self::ReadAssignment { .. } | Self::ReadMask { .. })
    }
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
            (Interrupt(op), _) => op.opcode(),
            (SetPriority { .. }, _) => "Y2_setprio",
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
        match self.operation {
            SupervisorOperation::Write | SupervisorOperation::SetPriority { .. } => false,
            SupervisorOperation::Interrupt(op) => op.returns_gpr(),
            _ => true,
        }
    }

    /// These instructions address the per-thread IMASK or priority
    /// bank independently of the issuing hardware thread.
    pub(crate) fn addresses_threads(self) -> bool {
        use InterruptOperation::*;
        matches!(
            self.operation,
            SupervisorOperation::SetPriority { .. }
                | SupervisorOperation::Interrupt(
                    Assign | ReadAssignment { .. } | ReadMask { .. } | WriteMask { .. }
                )
        )
    }

    pub(crate) fn writes_system(self) -> bool {
        self.operation == SupervisorOperation::Swap || !self.writes_gpr()
    }

    pub(super) fn decode(word: u32) -> Result<Option<Self>, OpcodeRestriction> {
        use SupervisorOperation::*;
        // Dash fields in the encoding diagrams are unused. In particular
        // bit 21 belongs to neither the source R index nor the S destination.
        let rx = ((word >> 16) & 31) as u8;
        use InterruptOperation::*;
        let rd = (word & 31) as u8;
        let (operation, system, gpr, pair) = match word {
            _ if word & 0xffe0_00e0 == 0x6400_0000 => (Interrupt(Raise), 101, rx, false),
            _ if word & 0xffe0_00e0 == 0x6400_0020 => (Interrupt(Cancel), 101, rx, false),
            _ if word & 0xffe0_00e0 == 0x6400_0040 => (Interrupt(Assign), 10, rx, false),
            _ if word & 0xffe0_00e0 == 0x6400_0060 => (Interrupt(Enable), 102, rx, false),
            _ if word & 0xffe0_00e0 == 0x6480_0060 => (Interrupt(Disable), 102, rx, false),
            _ if word & 0xffe0_00e0 == 0x6480_0020 => (
                SetPriority {
                    predicate: ((word >> 8) & 3) as u8,
                },
                2,
                rx,
                false,
            ),
            _ if word & 0xffe0_00e0 == 0x6480_0000 => (
                Interrupt(WriteMask {
                    predicate: ((word >> 8) & 3) as u8,
                }),
                10,
                rx,
                false,
            ),
            _ if word & 0xffe0_0000 == 0x6660_0000 => {
                (Interrupt(ReadAssignment { src: rx }), 10, rd, false)
            }
            _ if word & 0xffe0_0000 == 0x6600_0000 => {
                (Interrupt(ReadMask { thread: rx }), 10, rd, false)
            }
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
    fn interrupt_fields_ignore_only_the_documented_dash_bits() {
        for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
            for (base, ignored, name, returns) in [
                (0x6400_c000, 0x3f1f, "Y2_swi", false),
                (0x6400_c020, 0x3f1f, "Y2_cswi", false),
                (0x6400_c060, 0x3f1f, "Y2_ciad", false),
                (0x6480_c060, 0x3f1f, "Y4_siad", false),
                (0x6400_c040, 0x3f1f, "Y2_iassignw", false),
                (0x6660_c01e, 0x3fe0, "Y2_iassignr", true),
                (0x6600_c01e, 0x3fe0, "Y2_getimask", true),
                (0x6480_c300, 0x3c1f, "Y2_setimask", false),
            ] {
                for src in 0..32 {
                    let word = base | (src << 16);
                    let (plain, forward) = packet_word(word, None, isa).unwrap();
                    let DecodedInsn::SupervisorTransfer(op) = plain.insn else {
                        panic!("{word:x}");
                    };
                    assert_eq!(op.opcode(), name);
                    assert_eq!(forward, returns.then_some(30));
                    assert_eq!(op.gpr, if returns { 30 } else { src as u8 });
                    assert_eq!(
                        SupervisorTransfer::decode(word | ignored).unwrap(),
                        Some(op)
                    );
                    assert!(!plain.used_ext);
                }
            }
        }
    }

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
