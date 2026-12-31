//! Forms of the VEX maps.

use rax_model_x86_64::simd::register_fields::vex_vvvv_is_unused;

const PS: u8 = 0;
const SS: u8 = 2;
const SD: u8 = 3;

/// Fields of a VEX prefix with its opcode and the ModR/M byte, if there is one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VexForm {
    pub map: u8,
    /// Mandatory prefix: none, 66, F3 or F2.
    pub pp: u8,
    pub w: bool,
    /// VEX.L: 256-bit operands.
    pub wide: bool,
    /// Register that VEX.vvvv selects.
    pub vvvv: u8,
    pub opcode: u8,
    pub modrm: u8,
    /// Extensions of ModRM.reg and ModRM.rm, each 0 or 8.
    pub reg_high: u8,
    pub rm_high: u8,
}

impl VexForm {
    fn has_memory_operand(&self) -> bool {
        self.modrm >> 6 != 3
    }

    fn reg(&self) -> u8 {
        self.reg_high | ((self.modrm >> 3) & 7)
    }

    fn rm(&self) -> u8 {
        self.rm_high | (self.modrm & 7)
    }

    /// Whether the handlers accept a form that the instruction set reserves.
    ///
    /// Intel SDM Vol. 2, opcode tables of the listed instructions. The handlers
    /// check the other fields themselves.
    pub(crate) fn is_reserved(&self) -> bool {
        if self.vvvv != 0 && vex_vvvv_is_unused(self.map, self.pp, self.opcode, self.modrm) {
            return true;
        }
        match self.map {
            1 => match self.opcode {
                // UNPCKLPS/PD, UNPCKHPS/PD, ANDPS/PD to XORPS/PD have no scalar forms.
                0x14 | 0x15 | 0x54..=0x57 => matches!(self.pp, SS | SD),
                // Shift groups 12 to 14 and PMOVMSKB have register operands only.
                0x71..=0x73 | 0xD7 => self.has_memory_operand(),
                // VLDMXCSR and VSTMXCSR are VEX.LZ.
                0xAE => self.pp == PS && self.wide,
                _ => false,
            },
            // VPERMILPS/PD, VPERMPS, VBROADCASTSS/SD/F128, VMASKMOVPS/PD, VPERMD,
            // VPBROADCASTD/Q/I128 and VPBROADCASTB/W are VEX.W0.
            2 => {
                self.w
                    && matches!(
                        self.opcode,
                        0x0C | 0x0D
                            | 0x16
                            | 0x18..=0x1A
                            | 0x2C..=0x2F
                            | 0x36
                            | 0x58..=0x5A
                            | 0x78
                            | 0x79
                    )
            }
            3 => match self.opcode {
                // VPERM2F128 and VPERM2I128 are VEX.256.W0.
                0x06 | 0x46 => self.w || !self.wide,
                // VPERMILPS/PD, VBLENDVPS/PD and VPBLENDVB are VEX.W0.
                0x04 | 0x05 | 0x4A..=0x4C => self.w,
                _ => false,
            },
            _ => false,
        }
    }

    /// A gather keeps the elements that it loaded before a fault.
    pub(crate) fn is_gather(&self) -> bool {
        self.map == 2 && matches!(self.opcode, 0x90..=0x93)
    }

    /// Vector registers that the instruction writes, one bit per register.
    ///
    /// Every VEX instruction with a vector destination clears the destination
    /// above its vector length (Intel SDM Vol. 1, 14.1.3), whatever the value
    /// in the lower part is.
    pub(crate) fn written_vectors(&self) -> u16 {
        let reg = 1 << self.reg();
        let rm = 1 << self.rm();
        match (self.map, self.opcode) {
            // Stores and their register forms.
            (1, 0x11 | 0x29 | 0x7F | 0xD6) => {
                if self.has_memory_operand() {
                    0
                } else {
                    rm
                }
            }
            (1, 0x13 | 0x17 | 0x2B | 0xE7) => 0,
            // VMOVQ xmm, xmm/m64 shares its opcode with VMOVD/VMOVQ r/m, xmm.
            (1, 0x7E) => {
                if self.pp == SS {
                    reg
                } else {
                    0
                }
            }
            // Conversions to a GPR, comparisons that set flags and mask moves.
            (1, 0x2C..=0x2F | 0x50 | 0xAE | 0xC5 | 0xD7 | 0xF7) => 0,
            // Operations on opmask registers.
            (1, 0x41..=0x4B | 0x90..=0x93 | 0x98 | 0x99) => 0,
            (1, 0x71..=0x73) => 1 << self.vvvv,
            // VZEROUPPER and VZEROALL clear these bits themselves, because the
            // number of registers depends on the mode.
            (1, 0x77) => 0,
            // VTESTPS/PD, VPTEST, masked stores and the scalar instructions.
            (2, 0x0E | 0x0F | 0x17 | 0x2E | 0x2F | 0x8E | 0xE0..=0xF7) => 0,
            // A gather also clears its mask register.
            (2, 0x90..=0x93) => reg | (1 << self.vvvv),
            // Extractions to memory or a GPR, opmask shifts, string comparisons
            // that return an index, and RORX.
            (3, 0x14..=0x17 | 0x30..=0x33 | 0x61 | 0x63 | 0xF0) => 0,
            (3, 0x19 | 0x1D | 0x39) => {
                if self.has_memory_operand() {
                    0
                } else {
                    rm
                }
            }
            // VPCMPESTRM and VPCMPISTRM return their mask in XMM0.
            (3, 0x60 | 0x62) => 1,
            _ => reg,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form(map: u8, pp: u8, opcode: u8, modrm: u8) -> VexForm {
        VexForm {
            map,
            pp,
            w: false,
            wide: true,
            vvvv: 9,
            opcode,
            modrm,
            reg_high: 8,
            rm_high: 0,
        }
    }

    #[test]
    fn stores_and_register_moves_name_their_destination() {
        // reg = 8 + 2, rm = 5
        for (map, pp, opcode, register, memory) in [
            (1, 0, 0x28, 1 << 10, 1 << 10),
            (1, 0, 0x29, 1 << 5, 0),
            (1, 2, 0x11, 1 << 5, 0),
            (1, 1, 0x7F, 1 << 5, 0),
            (1, 1, 0xD6, 1 << 5, 0),
            (1, 2, 0x7E, 1 << 10, 1 << 10),
            (1, 1, 0x7E, 0, 0),
            (3, 1, 0x39, 1 << 5, 0),
            (2, 1, 0x40, 1 << 10, 1 << 10),
            (2, 1, 0x92, (1 << 10) | (1 << 9), (1 << 10) | (1 << 9)),
        ] {
            let written = form(map, pp, opcode, 0xD5).written_vectors();
            assert_eq!(written, register, "map {map} opcode {opcode:#x} /r");
            let written = form(map, pp, opcode, 0x15).written_vectors();
            assert_eq!(written, memory, "map {map} opcode {opcode:#x} /m");
        }
        assert_eq!(form(1, 1, 0x72, 0xD5).written_vectors(), 1 << 9);
        assert_eq!(form(1, 0, 0x77, 0).written_vectors(), 0);
    }

    #[test]
    fn vvvv_without_an_operand_has_to_be_clear() {
        // VMOVAPS, VPBROADCASTD and RORX.
        for (map, pp, opcode) in [(1, 0, 0x28), (2, 1, 0x58), (3, 3, 0xF0)] {
            let used = form(map, pp, opcode, 0xC0);
            assert!(used.is_reserved(), "map {map} opcode {opcode:#x}");
            assert!(!VexForm { vvvv: 0, ..used }.is_reserved());
        }
        assert!(!form(1, 0, 0x58, 0xC0).is_reserved());
    }

    #[test]
    fn reserved_fields_are_limited_to_their_instructions() {
        let form = |map, pp, opcode, modrm| VexForm {
            vvvv: 0,
            ..form(map, pp, opcode, modrm)
        };
        let wide = |map, opcode| VexForm {
            w: true,
            ..form(map, 1, opcode, 0xC0)
        };
        assert!(wide(2, 0x58).is_reserved());
        assert!(!wide(2, 0x47).is_reserved());
        assert!(wide(3, 0x4C).is_reserved());
        assert!(!wide(3, 0x00).is_reserved());
        assert!(form(1, 3, 0x54, 0xC0).is_reserved());
        assert!(!form(1, 1, 0x54, 0xC0).is_reserved());
        assert!(form(1, 1, 0x71, 0x10).is_reserved());
        assert!(!form(1, 1, 0x71, 0xD0).is_reserved());
        let narrow = VexForm {
            wide: false,
            ..form(3, 1, 0x46, 0xC0)
        };
        assert!(narrow.is_reserved());
        assert!(!form(3, 1, 0x46, 0xC0).is_reserved());
    }
}
