//! Loads and stores of consecutive elements.
//!
//! Native code only gets to the steps of an access if one page of the guest that
//! is ordinary memory holds all of it. A load can then read inactive elements
//! too, because nothing notices that, and no first-fault or non-fault load
//! changes FFR. A store has to leave them alone.

use super::builder::*;
use super::*;
use rax_smir::ir::ops::ArmSequenceAccess;
use rax_smir::ir::types::{Address, ArchReg, ArmReg, DispSize, VReg};

fn x(number: u32) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8)))
}

/// How an instruction addresses its memory.
pub(super) enum Offset {
    /// A multiple of this many bytes, which bits [19:16] give with a sign.
    Vectors(i64),
    /// Xm, scaled by the size of the elements in memory. `XZR` is reserved.
    Register,
    /// As [`Self::Register`], but with `XZR`.
    RegisterOrZero,
}

/// The size, the size in memory and the sign of the elements for the `dtype`
/// field of a load.
pub(super) fn element_type(dtype: u32) -> (u32, u32, bool) {
    // Types that would be narrower than their memory are the signed ones.
    match dtype {
        0b0100 => (3, 2, true),
        0b1000 => (3, 1, true),
        0b1001 => (2, 1, true),
        0b1100 => (3, 0, true),
        0b1101 => (2, 0, true),
        0b1110 => (1, 0, true),
        _ => (dtype & 3, dtype >> 2, false),
    }
}

impl Builder {
    /// The base register, which can be SP.
    pub(super) fn base(&self) -> VReg {
        match self.zn() {
            31 => VReg::Arch(ArchReg::Arm(ArmReg::Sp)),
            number => x(number),
        }
    }

    /// Declare the memory of the instruction. `None` if it is reserved.
    pub(super) fn consecutive_access(
        &mut self,
        offset: Offset,
        memory_size: u32,
        bytes: u32,
        stores: bool,
    ) -> Option<()> {
        let base = self.base();
        let displaced = |offset| Address::BaseOffset {
            base,
            offset,
            disp_size: DispSize::Auto,
        };
        let address = match offset {
            Offset::Vectors(unit) => {
                let count = (self.field(16, 4) << 28) as i32 >> 28;
                displaced(i64::from(count) * unit)
            }
            Offset::Register if self.zm() == 31 => return None,
            Offset::RegisterOrZero if self.zm() == 31 => displaced(0),
            Offset::Register | Offset::RegisterOrZero => Address::BaseIndexScale {
                base: Some(base),
                index: x(self.zm()),
                scale: 1 << memory_size,
                disp: 0,
                disp_size: DispSize::Auto,
            },
        };
        self.set_access(ArmSequenceAccess {
            address,
            bytes,
            stores,
            tags: false,
        });
        Some(())
    }

    /// `opcode` with `Rt`, at the host address.
    pub(super) fn access_memory(&mut self, opcode: u32, rt: u32, stores: bool) {
        if stores {
            self.reads(rt);
        } else {
            self.writes(rt);
        }
        self.general(opcode | G2 << 5 | rt, RN);
    }

    /// `LDP` or `STP` of two whole registers, at the host address.
    pub(super) fn access_pair(&mut self, first: u32, second: u32, stores: bool) {
        const STP: u32 = 0xad00_0000;
        const LOAD: u32 = 1 << 22;
        let opcode = if stores {
            self.reads(second);
            STP
        } else {
            self.writes(second);
            STP | LOAD
        };
        self.access_memory(opcode | second << 10, first, stores);
    }

    /// `LDR` and `STR` of `1 << size` bytes, with bit 22 for loads.
    pub(super) fn scalar_transfer(size: u32) -> u32 {
        match size {
            4 => 0x3d80_0000,
            size => 0x3d00_0000 | size << 30,
        }
    }

    /// Major opcodes 0x84, 0x85, 0xa4 and 0xa5.
    pub(super) fn load(&mut self) -> Option<()> {
        if self.field(25, 7) == 0b1000010 {
            return self.load_and_replicate();
        }
        if self.field(25, 7) != 0b1010010 {
            return None;
        }
        let (dtype, memory) = (self.field(21, 4), self.field(23, 2));
        let registers = self.field(21, 2) + 1;
        let immediate = self.field(20, 1) == 0;
        match self.field(13, 3) {
            // LD1RQ, which loads 16 bytes. Other lengths are of FEAT_F64MM.
            0b000 | 0b001 if self.field(21, 2) == 0 => {
                let offset = if self.field(13, 1) != 0 {
                    if !immediate {
                        return None;
                    }
                    Offset::Vectors(16)
                } else {
                    Offset::Register
                };
                self.load_elements(offset, memory, memory, false)
            }
            0b010 | 0b011 => {
                let (size, memory, signed) = element_type(dtype);
                let is_first_fault = self.field(13, 1) != 0;
                let offset = if is_first_fault {
                    Offset::RegisterOrZero
                } else {
                    Offset::Register
                };
                self.load_elements(offset, size, memory, signed)
            }
            // LD1 and LDNF1.
            0b101 => {
                let (size, memory, signed) = element_type(dtype);
                let bytes = 16 >> (size - memory);
                self.load_elements(Offset::Vectors(bytes), size, memory, signed)
            }
            // LDNT1 and LD2 to LD4.
            0b110 => self.load_structures(Offset::Register, memory, registers),
            0b111 if immediate => {
                let unit = 16 * i64::from(registers);
                self.load_structures(Offset::Vectors(unit), memory, registers)
            }
            _ => None,
        }
    }

    fn load_elements(
        &mut self,
        offset: Offset,
        size: u32,
        memory: u32,
        signed: bool,
    ) -> Option<()> {
        const LOAD: u32 = 1 << 22;
        let zd = self.zd();
        let bytes = 16 >> (size - memory);
        self.consecutive_access(offset, memory, bytes, false)?;
        self.access_memory(Self::scalar_transfer(bytes.ilog2()) | LOAD, zd, false);
        self.extend(zd, memory, size, signed);
        let mask = self.mask(size);
        self.three(AND, zd, zd, mask);
        Some(())
    }

    /// Extend the lowest elements of `register`.
    pub(super) fn extend(&mut self, register: u32, from: u32, to: u32, signed: bool) {
        const USHLL: u32 = 0x2f00_a400;
        let opcode = USHLL & !(u32::from(signed) << 29);
        for size in from..to {
            self.shift_left(opcode, size, register, register, 0);
        }
    }

    /// `LD1R`.
    fn load_and_replicate(&mut self) -> Option<()> {
        const LOAD: u32 = 1 << 22;
        const LD1R: u32 = 0x4d40_c000;
        if self.field(22, 1) == 0 || self.field(15, 1) == 0 {
            return None;
        }
        let dtype = self.field(23, 2) << 2 | self.field(13, 2);
        let (size, memory, signed) = element_type(dtype);
        let zd = self.zd();
        self.set_access(ArmSequenceAccess {
            address: Address::BaseOffset {
                base: self.base(),
                offset: i64::from(self.field(16, 6) << memory),
                disp_size: DispSize::Auto,
            },
            bytes: 1 << memory,
            stores: false,
            tags: false,
        });
        if size == memory {
            self.access_memory(LD1R | size << 10, zd, false);
        } else {
            self.access_memory(Self::scalar_transfer(memory) | LOAD, zd, false);
            self.extend(zd, memory, size, signed);
            let copies = self.duplicate(size, zd, 0);
            self.copy(zd, copies);
        }
        let mask = self.mask(size);
        self.three(AND, zd, zd, mask);
        Some(())
    }

    /// `LD1`, `LD2`, `LD3` or `LD4` of Advanced SIMD for whole registers, with
    /// bit 22 for loads.
    fn structure_transfer(size: u32, registers: u32) -> u32 {
        let opcode = match registers {
            1 => 0x4c00_7000,
            2 => 0x4c00_8000,
            3 => 0x4c00_4000,
            _ => 0x4c00_0000,
        };
        opcode | size << 10
    }

    fn load_structures(&mut self, offset: Offset, size: u32, registers: u32) -> Option<()> {
        const LOAD: u32 = 1 << 22;
        let zd = self.zd();
        self.consecutive_access(offset, size, 16 * registers, false)?;
        let opcode = Self::structure_transfer(size, registers) | LOAD;
        self.access_memory(opcode, zd, false);
        let mask = self.mask(size);
        for register in (zd..zd + registers).map(|number| number & 31) {
            self.three(AND, register, register, mask);
        }
        Some(())
    }

    /// Major opcodes 0xe4 and 0xe5.
    pub(super) fn store(&mut self) -> Option<()> {
        let (memory, size) = (self.field(23, 2), self.field(21, 2));
        let registers = size + 1;
        let first_form = self.field(20, 1) == 0;
        match self.field(13, 3) {
            0b010 => self.store_elements(Offset::Register, size, memory),
            0b111 if first_form => {
                let bytes = 16 >> size.checked_sub(memory)?;
                self.store_elements(Offset::Vectors(bytes), size, memory)
            }
            // STNT1 and ST2 to ST4.
            0b011 => self.store_structures(Offset::Register, memory, registers),
            0b111 => {
                let unit = 16 * i64::from(registers);
                self.store_structures(Offset::Vectors(unit), memory, registers)
            }
            _ => None,
        }
    }

    fn store_elements(&mut self, offset: Offset, size: u32, memory: u32) -> Option<()> {
        const UZP1: u32 = 0x4e00_1800;
        let zt = self.zd();
        let bytes = 16 >> size.checked_sub(memory)?;
        self.consecutive_access(offset, memory, bytes, true)?;
        if size >= 2 {
            self.store_active_elements(size, memory, &[zt]);
            return Some(());
        }
        self.require_all_active(self.pg(), size);
        let mut stored = zt;
        if memory != size {
            // Only bytes of halfwords.
            stored = self.binary(UZP1, zt, zt);
        }
        self.access_memory(Self::scalar_transfer(bytes.ilog2()), stored, true);
        Some(())
    }

    /// Store the whole vector if all of its elements are active, which have 4 or 8
    /// bytes, and else each one that is. The vector is in one register, or in two
    /// halves.
    pub(super) fn store_active_elements(&mut self, size: u32, memory: u32, halves: &[u32]) {
        const TBZ: u32 = 0x3600_0000;
        const CBNZ: u32 = 0x3500_0000;
        const B: u32 = 0x1400_0000;
        const ADD_IMMEDIATE: u32 = 0x9100_0000;
        // Branches count instructions from their own position.
        const SKIP_ONE: u32 = 2;
        const SKIP_TWO: u32 = 3;
        let elements_of_half = 16 >> size;
        let elements = elements_of_half * halves.len() as u32;
        self.load_predicate(G0, self.pg());
        if size == memory {
            self.inactive_elements(G1, G0, size);
            self.general(CBNZ | SKIP_TWO << 5 | G1, RD);
            match *halves {
                [lower, upper] => self.access_pair(lower, upper, true),
                _ => self.access_memory(Self::scalar_transfer(4), halves[0], true),
            }
            self.general(B | 3 * elements, 0);
        }
        for index in 0..elements {
            let active = index << size;
            self.general(TBZ | active << 19 | SKIP_ONE << 5 | G0, RD);
            let half = halves[(index / elements_of_half) as usize];
            let lane = index % elements_of_half << (size - memory);
            self.access_memory(Self::lane_store(memory, lane), half, true);
            if index + 1 != elements {
                self.general(ADD_IMMEDIATE | 1 << memory << 10 | G2 << 5 | G2, RD | RN);
            }
        }
    }

    /// `ST1` of one element, with bit 22 for `LD1`.
    pub(super) fn lane_store(size: u32, index: u32) -> u32 {
        const ST1: u32 = 0x0d00_0000;
        // The index is in Q, S and the size bits, from the most significant one.
        let bytes = index << size;
        let (q, s, low) = (bytes >> 3 & 1, bytes >> 2 & 1, bytes & 3);
        let opcode = match size {
            0 => 0b000,
            1 => 0b010,
            _ => 0b100,
        };
        let low = if size == 3 { 1 } else { low };
        ST1 | q << 30 | opcode << 13 | s << 12 | low << 10
    }

    fn store_structures(&mut self, offset: Offset, size: u32, registers: u32) -> Option<()> {
        let zt = self.zd();
        self.consecutive_access(offset, size, 16 * registers, true)?;
        self.require_all_active(self.pg(), size);
        for register in (zt..zt + registers).map(|number| number & 31) {
            self.reads(register);
        }
        self.access_memory(Self::structure_transfer(size, registers), zt, true);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_stores_have_their_encodings() {
        for (size, index, expected) in [
            (0, 5, 0x0d00_1400),  // st1 {v0.b}[5], [x0]
            (0, 12, 0x4d00_1000), // st1 {v0.b}[12], [x0]
            (1, 3, 0x0d00_5800),  // st1 {v0.h}[3], [x0]
            (2, 3, 0x4d00_9000),  // st1 {v0.s}[3], [x0]
            (3, 1, 0x4d00_8400),  // st1 {v0.d}[1], [x0]
        ] {
            let actual = Builder::lane_store(size, index);
            assert_eq!(actual, expected, "{size}, {index}: {actual:#010x}");
        }
    }

    #[test]
    fn load_types_have_two_sizes_and_a_sign() {
        for (dtype, expected) in [
            (0b0000, (0, 0, false)), // LD1B .B
            (0b0011, (3, 0, false)), // LD1B .D
            (0b0100, (3, 2, true)),  // LD1SW .D
            (0b0111, (3, 1, false)), // LD1H .D
            (0b1010, (2, 2, false)), // LD1W .S
            (0b1110, (1, 0, true)),  // LD1SB .H
            (0b1111, (3, 3, false)), // LD1D .D
        ] {
            assert_eq!(element_type(dtype), expected, "{dtype:#06b}");
        }
    }
}
