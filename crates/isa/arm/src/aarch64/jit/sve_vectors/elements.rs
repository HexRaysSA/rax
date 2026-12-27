//! Gathers and scatters: loads and stores whose elements each have an address.
//!
//! Native code finds the host address of every active element before it changes
//! anything. If one of them is not in the TLB, the runtime executes the whole
//! instruction. So no first-fault load changes FFR in native code.

use super::builder::*;
use super::*;
use rax_smir::ir::ops::{ArmElementAccess, ArmStep};
use rax_smir::ir::types::{ArchReg, ArmReg, VReg};

const SP: VReg = VReg::Arch(ArchReg::Arm(ArmReg::Sp));

/// `option` of `ADD (extended register)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Extension {
    Uxtw = 0b010,
    Uxtx = 0b011,
    Sxtw = 0b110,
}

impl Extension {
    fn apply(self, value: u64) -> u64 {
        match self {
            Self::Uxtw => u64::from(value as u32),
            Self::Uxtx => value,
            Self::Sxtw => value as i32 as u64,
        }
    }

    fn of_word(signed: bool) -> Self {
        if signed { Self::Sxtw } else { Self::Uxtw }
    }
}

/// The address of an element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Addressing {
    /// Xn or SP, plus an element of Zm, extended and shifted left by `scale`.
    Offsets { extension: Extension, scale: u32 },
    /// An element of Zn plus this number of bytes.
    Immediate(u32),
    /// An element of Zn plus Xm.
    Register,
}

/// The memory of a gather or scatter. Sizes are logarithms of bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ElementAccess {
    /// Of the elements of the vector: 2 or 3.
    size: u32,
    /// Of the elements in memory.
    memory: u32,
    signed: bool,
    stores: bool,
    addressing: Addressing,
}

impl ElementAccess {
    /// The classes "SVE Memory - 32-bit Gather and Unsized Contiguous", "- 64-bit
    /// Gather" and the scatters of "- Store" in Arm DDI 0602.
    fn decode(word: u32) -> Option<Self> {
        let bit = |number: u32| word >> number & 1 != 0;
        let memory = word >> 23 & 3;
        let form = word >> 21 & 3;
        let immediate = Addressing::Immediate((word >> 16 & 31) << memory);
        let offsets = |extension: Extension| Addressing::Offsets {
            extension,
            scale: if bit(21) { memory } else { 0 },
        };
        let is_reserved_scale = bit(21) && memory == 0;

        let (size, stores, unsigned, addressing) = match word >> 25 {
            0b1000010 => {
                let (unsigned, addressing) = if !bit(15) {
                    if is_reserved_scale {
                        return None;
                    }
                    (bit(14), offsets(Extension::of_word(bit(22))))
                } else if form == 0b01 {
                    (bit(14), immediate)
                } else if form == 0b00 && !bit(14) {
                    // LDNT1, where bit 13 has the place of bit 14.
                    (bit(13), Addressing::Register)
                } else {
                    return None;
                };
                (2, false, unsigned, addressing)
            }
            0b1100010 => {
                let addressing = if !bit(15) || bit(22) {
                    if is_reserved_scale {
                        return None;
                    }
                    let extension = if bit(15) {
                        Extension::Uxtx
                    } else {
                        Extension::of_word(bit(22))
                    };
                    offsets(extension)
                } else if form == 0b01 {
                    immediate
                } else if !bit(13) {
                    Addressing::Register
                } else {
                    return None;
                };
                (3, false, bit(14), addressing)
            }
            0b1110010 => {
                let is_word = bit(22);
                let (size, addressing) = match word >> 13 & 7 {
                    0b101 if is_word => (3 - (form & 1), immediate),
                    0b101 if is_reserved_scale => return None,
                    0b101 => (3, offsets(Extension::Uxtx)),
                    0b100 | 0b110 if is_reserved_scale => return None,
                    0b100 | 0b110 => {
                        let size = if is_word { 2 } else { 3 };
                        (size, offsets(Extension::of_word(bit(14))))
                    }
                    0b001 if !bit(21) => (if is_word { 2 } else { 3 }, Addressing::Register),
                    _ => return None,
                };
                (size, true, true, addressing)
            }
            _ => return None,
        };
        // An element is not wider in memory, nor does one of its size have a sign.
        let is_reserved_type = memory > size || memory == size && !unsigned;
        (!is_reserved_type).then_some(Self {
            size,
            memory,
            signed: !unsigned,
            stores,
            addressing,
        })
    }

    fn count(self) -> u32 {
        16 >> self.size
    }
}

impl Builder {
    pub(super) fn gather_or_scatter(&mut self) -> Option<()> {
        let access = ElementAccess::decode(self.word)?;
        self.set_elements(ArmElementAccess {
            bytes: 1 << access.memory,
            stores: access.stores,
        });
        self.load_predicate(G0, self.pg());
        match access.addressing {
            Addressing::Offsets { .. } => self.fetch(G1, self.zn(), SP),
            Addressing::Register => self.fetch(G1, self.zm(), VReg::Imm(0)),
            Addressing::Immediate(_) => {}
        }
        if access.stores {
            self.scatter(access);
        } else {
            self.gather(access);
        }
        Some(())
    }

    /// Put the host address of an element in [`G2`].
    fn locate(&mut self, access: ElementAccess, index: u32) {
        const ADD_EXTENDED: u32 = 0x8b20_0000;
        const ADD_IMMEDIATE: u32 = 0x9100_0000;
        let vector = match access.addressing {
            Addressing::Offsets { .. } => self.zm(),
            Addressing::Immediate(_) | Addressing::Register => self.zn(),
        };
        self.element_to_general(access.size, G2, vector, index);
        let add = |extension: Extension, scale: u32| {
            let extended = G2 << 16 | (extension as u32) << 13 | scale << 10;
            ADD_EXTENDED | extended | G1 << 5 | G2
        };
        match access.addressing {
            Addressing::Offsets { extension, scale } => {
                self.general(add(extension, scale), RD | RN | RM);
            }
            Addressing::Register => self.general(add(Extension::Uxtx, 0), RD | RN | RM),
            Addressing::Immediate(0) => {}
            Addressing::Immediate(offset) => {
                self.general(ADD_IMMEDIATE | offset << 10 | G2 << 5 | G2, RD | RN);
            }
        }
        self.step(ArmStep::Locate);
    }

    fn gather(&mut self, access: ElementAccess) {
        const LOAD: u32 = 1 << 22;
        let (size, memory) = (access.size, access.memory);
        let loaded = self.constant(0);
        for index in 0..access.count() {
            self.if_active(size, index, |builder| {
                builder.locate(access, index);
                let lane = Self::lane_store(memory, index << (size - memory));
                builder.access_memory(lane | LOAD, loaded, false);
            });
        }
        if access.signed {
            let extension = (8 << size) - (8 << memory);
            self.shift_left(SHL, size, loaded, loaded, extension);
            self.shift_right(SSHR, size, loaded, loaded, extension);
        }
        self.copy(self.zd(), loaded);
    }

    /// Find all elements, and store them in their order then, because the last
    /// one of those at the same address counts.
    fn scatter(&mut self, access: ElementAccess) {
        let (size, memory, zt) = (access.size, access.memory, self.zd());
        let addresses: Vec<u32> = (0..access.count() / 2).map(|_| self.temporary()).collect();
        let place = |index: u32| (addresses[index as usize / 2], index % 2);
        for index in 0..access.count() {
            let (vector, half) = place(index);
            self.if_active(size, index, |builder| {
                builder.locate(access, index);
                builder.general_to_element(3, vector, half, G2);
            });
        }
        for index in 0..access.count() {
            let (vector, half) = place(index);
            self.if_active(size, index, |builder| {
                builder.element_to_general(3, G2, vector, half);
                let lane = Self::lane_store(memory, index << (size - memory));
                builder.access_memory(lane, zt, true);
            });
        }
    }
}

/// What a gather or scatter accesses.
pub(in crate::aarch64::jit) struct AccessedElements {
    /// Of the active elements.
    addresses: [Option<u64>; 4],
    bytes: usize,
    stores: bool,
}

impl AArch64Cpu {
    /// The memory of `word`, or `None` if it is no gather or scatter.
    pub(in crate::aarch64::jit) fn accessed_elements(&self, word: u32) -> Option<AccessedElements> {
        let access = ElementAccess::decode(word)?;
        let register = |low: u32| (word >> low & 31) as u8;
        let element = |vector: u8, index: usize| {
            let bits = 8 << access.size;
            let value = self.v[usize::from(vector)] >> (index * bits);
            value as u64 & (u64::MAX >> (64 - bits))
        };
        let address = |index: usize| match access.addressing {
            Addressing::Offsets { extension, scale } => {
                let base = match register(5) {
                    31 => self.current_sp(),
                    number => self.get_x(number),
                };
                let offset = extension.apply(element(register(16), index));
                base.wrapping_add(offset << scale)
            }
            Addressing::Immediate(offset) => {
                element(register(5), index).wrapping_add(u64::from(offset))
            }
            Addressing::Register => {
                element(register(5), index).wrapping_add(self.get_x(register(16)))
            }
        };
        let predicate = self.sve_p[(word >> 10 & 7) as usize];
        let is_active = |index: usize| predicate >> (index << access.size) & 1 != 0;
        let count = access.count() as usize;
        Some(AccessedElements {
            addresses: std::array::from_fn(|index| {
                (index < count && is_active(index)).then(|| address(index))
            }),
            bytes: 1 << access.memory,
            stores: access.stores,
        })
    }

    /// Let the next native access find the pages of `elements`.
    pub(in crate::aarch64::jit) fn jit_cache_elements(&mut self, elements: &AccessedElements) {
        for address in elements.addresses.into_iter().flatten() {
            self.jit_cache_missed_pages(address, elements.bytes, elements.stores);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn offsets(extension: Extension, scale: u32) -> Addressing {
        Addressing::Offsets { extension, scale }
    }

    #[test]
    fn every_class_has_its_addresses_and_sizes() {
        use Addressing::{Immediate, Register};
        use Extension::{Sxtw, Uxtw, Uxtx};

        let load = |size, memory, signed, addressing| ElementAccess {
            size,
            memory,
            signed,
            stores: false,
            addressing,
        };
        let store = |size, memory, addressing| ElementAccess {
            stores: true,
            ..load(size, memory, false, addressing)
        };
        for (word, expected) in [
            // ld1b {z0.s}, p1/z, [x1, z2.s, uxtw]
            (0x8402_4420, load(2, 0, false, offsets(Uxtw, 0))),
            // ld1sh {z0.s}, p1/z, [x1, z2.s, sxtw #1]
            (0x84e2_0420, load(2, 1, true, offsets(Sxtw, 1))),
            // ldff1w {z0.s}, p1/z, [x1, z2.s, uxtw #2]
            (0x8522_6420, load(2, 2, false, offsets(Uxtw, 2))),
            // ld1h {z0.s}, p1/z, [z1.s, #6]
            (0x84a3_c420, load(2, 1, false, Immediate(6))),
            // ldnt1sb {z0.s}, p1/z, [z1.s, x2]
            (0x8402_8420, load(2, 0, true, Register)),
            // ldnt1w {z0.s}, p1/z, [z1.s, x2]
            (0x8502_a420, load(2, 2, false, Register)),
            // ld1w {z0.d}, p1/z, [x1, z2.d, sxtw #2]
            (0xc562_4420, load(3, 2, false, offsets(Sxtw, 2))),
            // ld1d {z0.d}, p1/z, [x1, z2.d]
            (0xc5c2_c420, load(3, 3, false, offsets(Uxtx, 0))),
            // ldff1sw {z0.d}, p1/z, [x1, z2.d, lsl #2]
            (0xc562_a420, load(3, 2, true, offsets(Uxtx, 2))),
            // ld1d {z0.d}, p1/z, [z1.d, #248]
            (0xc5bf_c420, load(3, 3, false, Immediate(248))),
            // ldnt1d {z0.d}, p1/z, [z1.d, x2]
            (0xc582_c420, load(3, 3, false, Register)),
            // st1b {z0.s}, p1, [x1, z2.s, sxtw]
            (0xe442_c420, store(2, 0, offsets(Sxtw, 0))),
            // st1h {z0.d}, p1, [x1, z2.d, uxtw #1]
            (0xe4a2_8420, store(3, 1, offsets(Uxtw, 1))),
            // st1d {z0.d}, p1, [x1, z2.d, lsl #3]
            (0xe5a2_a420, store(3, 3, offsets(Uxtx, 3))),
            // st1w {z0.d}, p1, [z1.d, #4]
            (0xe541_a420, store(3, 2, Immediate(4))),
            // st1w {z0.s}, p1, [z1.s, #4]
            (0xe561_a420, store(2, 2, Immediate(4))),
            // stnt1b {z0.s}, p1, [z1.s, x2]
            (0xe442_2420, store(2, 0, Register)),
            // stnt1d {z0.d}, p1, [z1.d, x2]
            (0xe582_2420, store(3, 3, Register)),
        ] {
            assert_eq!(ElementAccess::decode(word), Some(expected), "{word:#010x}");
        }
    }

    #[test]
    fn other_instructions_have_no_elements() {
        for word in [
            0x8422_4420, // prfw pldl1keep, p1, [x1, z2.s, uxtw #2]
            0x8440_8420, // ld1rb {z0.b}, p1/z, [x1]
            0x8580_4020, // ldr z0, [x1]
            0xa402_4420, // ld1b {z0.b}, p1/z, [x1, x2]
            0xc402_a420, // ld1q {z0.q}, p1/z, [z1.d, x2]
            0xc462_8420, // prfb pldl1keep, p1, [x1, z2.d]
            0xc402_e420, // prfb pldl1keep, p1, [z1.d, #2]
            0xe402_4420, // st1b {z0.b}, p1, [x1, x2]
            0xe422_2420, // st1q {z0.q}, p1, [z1.d, x2]
            0xe580_4020, // str z0, [x1]
        ] {
            assert_eq!(ElementAccess::decode(word), None, "{word:#010x}");
        }
    }
}
