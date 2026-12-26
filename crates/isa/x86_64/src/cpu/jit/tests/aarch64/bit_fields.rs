//! BEXTR, PDEP and PEXT against their definitions in the Intel SDM Vol. 2.

use super::super::census::machine::Mode;
use super::Pair;

const CODE: u64 = 0x10_0000;
/// Distance between two programs.
const SLOT: u64 = 0x40;

/// Every status flag set, and only the reserved bit.
const FLAGS: [u64; 2] = [0x8D7, 0x2];

/// Offsets and lengths of fields around the operand sizes.
const POSITIONS: [u64; 10] = [0, 1, 31, 32, 33, 63, 64, 65, 128, 255];

const PATTERNS: [u64; 10] = [
    0,
    1,
    !0,
    !1,
    1 << 63,
    0xFFFF_FFFF,
    0xFFFF_FFFF_0000_0000,
    0x7F7F_7F7F_7F7F_7F7F,
    0xAAAA_AAAA_AAAA_AAAA,
    0x0123_4567_89AB_CDEF,
];

#[derive(Clone, Copy, Debug)]
enum Operation {
    /// The other operand has the start of the field and its length.
    Extract,
    /// The other operand is the mask.
    Deposit,
    Gather,
}

impl Operation {
    /// `op destination, RBX, RCX` with operands of `bits` bits.
    fn encode(self, bits: u32, destination: u8) -> [u8; 5] {
        let wide = u8::from(bits == 64) << 7;
        let vex = |register: u8, prefix: u8| wide | (!register & 0xF) << 3 | prefix;
        let modrm = |rm: u8| 0xC0 | destination << 3 | rm;
        let (rbx, rcx) = (3, 1);
        match self {
            Self::Extract => [0xC4, 0xE2, vex(rcx, 0), 0xF7, modrm(rbx)],
            Self::Deposit => [0xC4, 0xE2, vex(rbx, 3), 0xF5, modrm(rcx)],
            Self::Gather => [0xC4, 0xE2, vex(rbx, 2), 0xF5, modrm(rcx)],
        }
    }

    fn result(self, bits: u32, source: u64, other: u64) -> u64 {
        let bit = |value: u64, index: u64| index < u64::from(bits) && value >> index & 1 != 0;
        let selected = (0..u64::from(bits)).filter(|&index| bit(other, index));
        let mut result = 0;
        match self {
            Self::Extract => {
                let (start, length) = (other & 0xFF, other >> 8 & 0xFF);
                for index in (0..length).filter(|index| bit(source, start + index)) {
                    result |= 1 << index;
                }
            }
            Self::Deposit => {
                for (index, position) in (0..).zip(selected) {
                    result |= u64::from(bit(source, index)) << position;
                }
            }
            Self::Gather => {
                for (index, position) in (0..).zip(selected) {
                    result |= u64::from(bit(source, position)) << index;
                }
            }
        }
        result
    }

    fn other_operands(self) -> Vec<u64> {
        match self {
            // Bits above 15 mean nothing.
            Self::Extract => POSITIONS
                .iter()
                .flat_map(|start| POSITIONS.map(|length| start | length << 8 | 0xA5 << 16))
                .collect(),
            Self::Deposit | Self::Gather => PATTERNS.to_vec(),
        }
    }
}

#[test]
fn native_bit_fields_match_their_definitions() {
    let mut pair = Pair::new(Mode::Long);
    // The interpreter repeats the instructions of a verified run.
    pair.native.cpu.jit_host.verify = false;
    let mut pc = CODE;
    for operation in [Operation::Extract, Operation::Deposit, Operation::Gather] {
        for bits in [32, 64] {
            // RAX, and the registers of both sources.
            for destination in [0, 3, 1] {
                pair.load(pc, &operation.encode(bits, destination));
                for source in PATTERNS {
                    for other in operation.other_operands() {
                        for flags in FLAGS {
                            let label = format!(
                                "{operation:?} of {bits} bits to register {destination}: \
                                 {source:#x}, {other:#x}, flags {flags:#x}"
                            );
                            pair.both(|machine| {
                                let regs = &mut machine.cpu.regs;
                                (regs.rip, regs.rflags) = (pc, flags);
                                (regs.rax, regs.rbx, regs.rcx) = (!0, source, other);
                            });
                            pair.assert_agrees(1, &label);
                            let regs = &pair.native.cpu.regs;
                            let found = [regs.rax, regs.rcx, 0, regs.rbx][destination as usize];
                            let expected = operation.result(bits, source, other);
                            assert_eq!(found, expected, "{label}");
                        }
                    }
                }
                pc += SLOT;
            }
        }
    }
    assert_eq!(pair.native.cpu.jit_host.interpreter_calls, 0);
    let interpreted = pair.native.cpu.interpreted;
    assert_eq!(interpreted, 0, "instructions outside native code");
}
