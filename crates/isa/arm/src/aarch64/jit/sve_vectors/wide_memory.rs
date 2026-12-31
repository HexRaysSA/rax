//! Loads and stores of vectors of 256 bits.
//!
//! As for the instructions in `memory`, one page of the guest holds all bytes of
//! an access. The upper half of a register is a field of the CPU, so an access is
//! two transfers of 16 bytes or less at one host address.

use super::builder::*;
use super::memory::{Offset, element_type};
use super::wide::upper_field;
use super::*;
use rax_smir::ir::ops::{ArmSequenceAccess, ArmStep};
use rax_smir::ir::types::{Address, DispSize};

const VECTOR_BYTES: u32 = 32;

const LOAD: u32 = 1 << 22;
const USHLL: u32 = 0x2f00_a400;
/// The variant of an instruction for the upper half of a register.
const SECOND_HALF: u32 = 1 << 30;
const UNSIGNED: u32 = 1 << 29;

impl Builder {
    /// `LDR` and `STR` of a vector register, and `LD1` and `ST1` with an immediate.
    pub(super) fn wide_access(&mut self) -> Option<()> {
        match (self.word & 0xffc0_e000, self.word & 0xfe10_e000) {
            (0x8580_4000, _) => self.wide_register(false),
            (0xe580_4000, _) => self.wide_register(true),
            (_, 0xa400_a000) => return self.wide_load(),
            (_, 0xe400_e000) => return self.wide_store(),
            _ => return None,
        }
        Some(())
    }

    /// Copy the upper half of Z`number` to a temporary.
    pub(super) fn load_upper(&mut self, vector: u32, number: u32) {
        self.step(ArmStep::LoadVector {
            vector: vector as u8,
            field: upper_field(number),
        });
    }

    pub(super) fn store_upper(&mut self, vector: u32, number: u32) {
        self.step(ArmStep::StoreVector {
            vector: vector as u8,
            field: upper_field(number),
        });
    }

    fn wide_register(&mut self, stores: bool) {
        let count = (self.field(16, 6) << 3 | self.field(10, 3)) << 23;
        self.set_access(ArmSequenceAccess {
            address: Address::BaseOffset {
                base: self.base(),
                offset: i64::from(count as i32 >> 23) * i64::from(VECTOR_BYTES),
                disp_size: DispSize::Auto,
            },
            bytes: VECTOR_BYTES,
            stores,
            tags: false,
        });
        let zt = self.zd();
        let upper = self.temporary();
        if stores {
            self.load_upper(upper, zt);
            self.access_pair(zt, upper, true);
        } else {
            self.access_pair(zt, upper, false);
            self.store_upper(upper, zt);
        }
    }

    fn wide_load(&mut self) -> Option<()> {
        let (size, memory, signed) = element_type(self.field(21, 4));
        let bytes = VECTOR_BYTES >> (size - memory);
        self.consecutive_access(Offset::Vectors(bytes.into()), memory, bytes, false)?;
        let zt = self.zd();
        let upper = self.temporary();
        if size == memory {
            self.access_pair(zt, upper, false);
        } else {
            let opcode = Self::scalar_transfer(bytes.ilog2()) | LOAD;
            self.access_memory(opcode, zt, false);
            // The last extension fills both halves.
            self.extend(zt, memory, size - 1, signed);
            let extension = if signed { USHLL & !UNSIGNED } else { USHLL };
            self.shift_left(extension | SECOND_HALF, size - 1, upper, zt, 0);
            self.shift_left(extension, size - 1, zt, zt, 0);
        }
        let [lower_mask, upper_mask] = self.wide_masks(size);
        self.three(AND, zt, zt, lower_mask);
        self.three(AND, upper, upper, upper_mask);
        self.store_upper(upper, zt);
        Some(())
    }

    fn wide_store(&mut self) -> Option<()> {
        let (memory, size) = (self.field(23, 2), self.field(21, 2));
        let bytes = VECTOR_BYTES >> size.checked_sub(memory)?;
        self.consecutive_access(Offset::Vectors(bytes.into()), memory, bytes, true)?;
        let zt = self.zd();
        let upper = self.temporary();
        self.load_upper(upper, zt);
        if size >= 2 {
            self.store_active_elements(size, memory, &[zt, upper]);
            return Some(());
        }
        self.require_all_active(self.pg(), size);
        if memory == size {
            self.access_pair(zt, upper, true);
        } else {
            // Only bytes of halfwords.
            let stored = self.binary(UZP1, zt, upper);
            self.access_memory(Self::scalar_transfer(4), stored, true);
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::ir::ops::ArmSequence;

    fn sequence(word: u32) -> ArmSequence {
        let mut builder = Builder::with_wide_vectors(word);
        builder.wide_access().unwrap();
        let sequence = builder.finish().unwrap();
        assert!(sequence.valid(), "{word:#010x}");
        sequence
    }

    fn words(steps: &[ArmStep]) -> Vec<u32> {
        let words = steps.iter().filter_map(|step| match *step {
            ArmStep::Instruction { word, .. } => Some(word),
            _ => None,
        });
        words.collect()
    }

    #[test]
    fn one_lookup_serves_both_halves() {
        for (word, bytes, offset, stores) in [
            (0x8580_4001, 32, 0, false),  // ldr z1, [x0]
            (0xe5bf_5c01, 32, -32, true), // str z1, [x0, #-1, mul vl]
            (0xa542_a001, 32, 64, false), // ld1w {z1.s}, p0/z, [x0, #2, mul vl]
            (0xa46f_a001, 4, -4, false),  // ld1b {z1.d}, p0/z, [x0, #-1, mul vl]
            (0xe541_e001, 32, 32, true),  // st1w {z1.s}, p0, [x0, #1, mul vl]
            (0xe421_e001, 16, 16, true),  // st1b {z1.h}, p0, [x0, #1, mul vl]
        ] {
            let access = sequence(word).access.unwrap();
            let Address::BaseOffset { offset: actual, .. } = access.address else {
                panic!("{word:#010x}: {:?}", access.address);
            };
            assert_eq!(
                (access.bytes, actual, access.stores),
                (bytes, offset, stores),
                "{word:#010x}"
            );
        }
    }

    #[test]
    fn the_last_extension_fills_both_halves() {
        // ld1sb {z1.s}, p0/z, [x0]
        let sequence = sequence(0xa5a0_a001);
        assert_eq!(
            words(&sequence.steps)[..4],
            [
                0xfd40_0041, // ldr d1, [<2>]
                0x0f08_a421, // sshll v1.8h, v1.8b, #0
                0x4f10_a43f, // sshll2 v31.4s, v1.8h, #0
                0x0f10_a421, // sshll v1.4s, v1.4h, #0
            ]
        );
    }

    #[test]
    fn stores_of_bytes_need_all_32_bits_of_the_predicate() {
        // st1b {z1.b}, p0, [x0]
        let bytes = sequence(0xe400_e001);
        assert!(bytes.requires_zero.is_some());
        assert_eq!(words(&bytes.checks), [0x2a20_03e0]); // mvn <0>, <0>
        assert_eq!(words(&bytes.steps), [0xad00_7c41]); // stp q1, q31, [<2>]
        // st1d {z1.d}, p0, [x0]
        let doublewords = sequence(0xe5e0_e001);
        assert!(doublewords.requires_zero.is_none());
        let stores = words(&doublewords.steps);
        let lanes = stores
            .iter()
            .filter(|&&word| word & 0xbfff_ffc0 == 0x0d00_8440);
        assert_eq!(lanes.count(), 4);
    }
}
