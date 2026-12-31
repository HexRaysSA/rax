//! A64 instructions that an AArch64 host executes in their original encoding.

use crate::ir::types::{ArchReg, ArmReg, VReg};

/// How an instruction uses the only general-purpose register that it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GeneralField {
    /// `Rn`, which the instruction reads.
    Source,
    /// `Rd`, which the instruction writes.
    Destination,
}

/// One allocated A64 instruction without memory access, exception or control
/// flow: Advanced SIMD and scalar floating-point data processing, `RMIF`,
/// `SETF8` or `SETF16`.
///
/// The host executes `raw` with the guest's vector registers, `NZCV`, `FPCR` and
/// `FPSR` in its own registers, so results, NaN payloads and status bits are
/// those of the architecture. Only a general-purpose register may be renamed.
/// Whoever creates the operation has to know that `raw` is allocated and that
/// the host implements it, because the host raises an undefined-instruction
/// exception otherwise. The lowerer for x86-64 hosts translates some encodings
/// and rejects the others. The SMIR interpreter does not support the operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArmHostOp {
    pub raw: u32,
    /// The general-purpose register that the instruction reads or writes.
    /// `None` if it names none, or `XZR`.
    pub general: Option<VReg>,
}

const fn matches(raw: u32, mask: u32, value: u32) -> bool {
    raw & mask == value
}

/// Scalar floating-point and Advanced SIMD data processing.
fn is_vector_class(raw: u32) -> bool {
    matches(raw, 0x0e00_0000, 0x0e00_0000)
}

/// `RMIF`, `SETF8` and `SETF16`.
fn is_flag_class(raw: u32) -> bool {
    matches(raw, 0xffe0_7c10, 0xba00_0400) || matches(raw, 0xffff_bc1f, 0x3a00_080d)
}

fn general_field(raw: u32) -> Option<GeneralField> {
    use GeneralField::{Destination, Source};
    if is_flag_class(raw) {
        return Some(Source);
    }
    // Conversions between floating point and integer or fixed point, and FMOV.
    if matches(raw, 0x7f20_fc00, 0x1e20_0000) || matches(raw, 0x7f20_0000, 0x1e00_0000) {
        let from_general = matches!((raw >> 16) & 7, 0b010 | 0b011 | 0b111);
        return Some(if from_general { Source } else { Destination });
    }
    // Advanced SIMD copy: DUP and INS read, SMOV and UMOV write.
    if matches(raw, 0xbfe0_8400, 0x0e00_0400) {
        return match (raw >> 11) & 15 {
            0b0001 | 0b0011 => Some(Source),
            0b0101 | 0b0111 => Some(Destination),
            _ => None,
        };
    }
    None
}

fn vector(number: u32) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::V((number & 31) as u8)))
}

fn status() -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::Fpsr))
}

impl ArmHostOp {
    /// The operation for `raw`, or `None` if it is not in a class that this
    /// operation represents. The caller checks allocation and host support.
    pub fn decode(raw: u32) -> Option<Self> {
        if !is_vector_class(raw) && !is_flag_class(raw) {
            return None;
        }
        let number = match general_field(raw) {
            Some(GeneralField::Source) => Some(raw >> 5 & 31),
            Some(GeneralField::Destination) => Some(raw & 31),
            None => None,
        };
        Some(Self {
            raw,
            general: number
                .filter(|&number| number != 31)
                .map(|number| VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8)))),
        })
    }

    /// The word with `register` in place of the general-purpose register.
    /// `None` if the operation names no register that can be replaced.
    pub fn with_general(self, register: u8) -> Option<u32> {
        let shift = match general_field(self.raw)? {
            GeneralField::Source => 5,
            GeneralField::Destination => 0,
        };
        (register < 31).then(|| self.raw & !(31 << shift) | u32::from(register) << shift)
    }

    /// Whether the instruction writes the general-purpose register that it names.
    pub fn writes_general(self) -> bool {
        general_field(self.raw) == Some(GeneralField::Destination)
    }

    /// Whether the operands are those of `raw`, apart from renaming.
    pub fn valid(self) -> bool {
        Self::decode(self.raw)
            .is_some_and(|decoded| decoded.general.is_some() == self.general.is_some())
    }

    /// Registers that the instruction may read. `Rd` counts, because many
    /// instructions merge into it, and so do fields that are not registers in
    /// some instructions.
    pub(crate) fn sources(self) -> Vec<VReg> {
        let mut registers = Vec::new();
        if general_field(self.raw) == Some(GeneralField::Source) {
            registers.extend(self.general);
        }
        if !is_vector_class(self.raw) {
            return registers;
        }
        let first = self.raw >> 5;
        registers.extend([self.raw, first, self.raw >> 10, self.raw >> 16].map(vector));
        // TBL and TBX read up to four consecutive table registers.
        if matches(self.raw, 0xbfe0_8c00, 0x0e00_0000) {
            registers.extend((1..4).map(|offset| vector(first + offset)));
        }
        registers.push(VReg::Arch(ArchReg::Arm(ArmReg::Fpcr)));
        registers.push(status());
        registers
    }

    /// Registers that the instruction may write. All of them are also sources,
    /// except a general-purpose register, which is always written completely.
    pub(crate) fn destinations(self) -> Vec<VReg> {
        if !is_vector_class(self.raw) {
            return Vec::new();
        }
        let result = match general_field(self.raw) {
            Some(GeneralField::Destination) => self.general,
            _ => Some(vector(self.raw)),
        };
        result.into_iter().chain([status()]).collect()
    }

    /// Whether the instruction can write the condition flags.
    pub fn writes_flags(self) -> bool {
        is_flag_class(self.raw)
            // FCMP, FCMPE, FCCMP, FCCMPE and FJCVTZS.
            || matches(self.raw, 0xff20_fc07, 0x1e20_2000)
            || matches(self.raw, 0xff20_0c00, 0x1e20_0400)
            || matches(self.raw, 0xffff_fc00, 0x1e7e_0000)
    }

    /// Whether the instruction writes all four condition flags.
    pub(crate) fn replaces_flags(self) -> bool {
        self.writes_flags() && !is_flag_class(self.raw)
    }

    /// Whether the instruction reads the condition flags.
    pub(crate) fn reads_flags(self) -> bool {
        // FCCMP, FCCMPE and FCSEL. RMIF, SETF8 and SETF16 keep some flags.
        is_flag_class(self.raw)
            || matches(self.raw, 0xff20_0c00, 0x1e20_0400)
            || matches(self.raw, 0xff20_0c00, 0x1e20_0c00)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn general(number: u8) -> Option<VReg> {
        Some(VReg::Arch(ArchReg::Arm(ArmReg::X(number))))
    }

    #[test]
    fn general_registers_are_found_and_renamed() {
        // (word, register read, register written, the word with X20 instead)
        let cases = [
            (0x9e67_0041, general(2), None, 0x9e67_0281), // fmov d1, x2
            (0x9e66_0022, None, general(2), 0x9e66_0034), // fmov x2, d1
            (0x1e22_0041, general(2), None, 0x1e22_0281), // scvtf s1, w2
            (0x1e78_0022, None, general(2), 0x1e78_0034), // fcvtzs w2, d1
            (0x9e42_e041, general(2), None, 0x9e42_e281), // scvtf d1, x2, #8
            (0x9e58_e022, None, general(2), 0x9e58_e034), // fcvtzs x2, d1, #8
            (0x4e08_0c41, general(2), None, 0x4e08_0e81), // dup v1.2d, x2
            (0x4e18_1c41, general(2), None, 0x4e18_1e81), // ins v1.d[1], x2
            (0x4e18_3c22, None, general(2), 0x4e18_3c34), // umov x2, v1.d[1]
            (0x4e04_2c22, None, general(2), 0x4e04_2c34), // smov x2, v1.s[0]
            (0xba01_0441, general(2), None, 0xba01_0681), // rmif x2, #2, #1
            (0x3a00_084d, general(2), None, 0x3a00_0a8d), // setf8 w2
        ];
        for (raw, read, written, renamed) in cases {
            let operation = ArmHostOp::decode(raw).unwrap();
            let is_general =
                |register: &VReg| matches!(register, VReg::Arch(ArchReg::Arm(ArmReg::X(_))));
            let sources = operation.sources().into_iter().find(is_general);
            let destinations = operation.destinations().into_iter().find(is_general);
            assert_eq!(sources, read, "{raw:#010x}");
            assert_eq!(destinations, written, "{raw:#010x}");
            assert_eq!(operation.with_general(20), Some(renamed), "{raw:#010x}");
            assert!(operation.valid(), "{raw:#010x}");
        }
    }

    #[test]
    fn the_zero_register_and_vectors_are_not_renamed() {
        // scvtf d0, xzr; fadd v0.4s, v1.4s, v2.4s; dup v0.4s, v1.s[1].
        for raw in [0x9e62_03e0, 0x4e22_d420, 0x4e0c_0420] {
            assert_eq!(ArmHostOp::decode(raw).unwrap().general, None, "{raw:#010x}");
        }
        // ldr q0, [x0]; add x0, x0, #1; ld1 {v0.16b}, [x0].
        for raw in [0x3dc0_0000, 0x9100_0400, 0x4c40_7000] {
            assert_eq!(ArmHostOp::decode(raw), None, "{raw:#010x}");
        }
    }

    #[test]
    fn flag_effects_follow_the_instruction() {
        // (word, reads, writes, replaces)
        let cases = [
            (0x1e62_2020, false, true, true),   // fcmp d1, d2
            (0x1e62_0420, true, true, true),    // fccmp d1, d2, #0, eq
            (0x1e62_0c20, true, false, false),  // fcsel d0, d1, d2, eq
            (0x1e7e_0020, false, true, true),   // fjcvtzs w0, d1
            (0xba01_0441, true, true, false),   // rmif x2, #2, #1
            (0x1e62_2820, false, false, false), // fadd d0, d1, d2
        ];
        for (raw, reads, writes, replaces) in cases {
            let operation = ArmHostOp::decode(raw).unwrap();
            let effects = (
                operation.reads_flags(),
                operation.writes_flags(),
                operation.replaces_flags(),
            );
            assert_eq!(effects, (reads, writes, replaces), "{raw:#010x}");
        }
    }
}
