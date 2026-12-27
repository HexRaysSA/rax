//! Command interface of the parallel NOR flash.
//!
//! The model decodes the unlock cycles and answers identification reads. The
//! board owns the array contents and serves them in read-array mode.

const NOR_MANUFACTURER_ID: u16 = 0x00bf;
const NOR_DEVICE_ID: u16 = 0x273f;

#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum NorMode {
    ReadArray,
    Autoselect,
    CfiQuery,
}

impl Default for NorMode {
    fn default() -> Self {
        NorMode::ReadArray
    }
}

#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct S5lNor {
    mode: NorMode,
    pub(super) unlock_step: u8,
}

impl S5lNor {
    /// Whether reads return the array contents.
    pub fn reads_array(&self) -> bool {
        self.mode == NorMode::ReadArray
    }

    /// Fill `buf` from `offset` when an identification mode is active.
    ///
    /// Returns `false` in read-array mode and leaves `buf` unchanged.
    pub fn read_identification(&self, offset: u32, buf: &mut [u8]) -> bool {
        let byte_at = match self.mode {
            NorMode::ReadArray => return false,
            NorMode::Autoselect => Self::autoselect_byte,
            NorMode::CfiQuery => Self::cfi_query_byte,
        };
        for (i, b) in buf.iter_mut().enumerate() {
            *b = byte_at(offset + i as u32);
        }
        true
    }

    pub fn write(&mut self, offset: u32, data: &[u8]) {
        let mut raw = [0u8; 4];
        let n = data.len().min(raw.len());
        raw[..n].copy_from_slice(&data[..n]);
        let value = u32::from_le_bytes(raw);
        let command = (value & 0xff) as u8;
        let offset = offset & !1;

        if command == 0xf0 || value == 0xffff {
            self.mode = NorMode::ReadArray;
            self.unlock_step = 0;
            return;
        }

        match self.unlock_step {
            0 if Self::is_unlock0(offset) && command == 0xaa => {
                self.unlock_step = 1;
            }
            1 if Self::is_unlock1(offset) && command == 0x55 => {
                self.unlock_step = 2;
            }
            2 if Self::is_unlock0(offset) => {
                self.mode = match command {
                    0x90 => NorMode::Autoselect,
                    0x98 => NorMode::CfiQuery,
                    _ => NorMode::ReadArray,
                };
                self.unlock_step = 0;
            }
            _ => {
                self.unlock_step = 0;
            }
        }
    }

    fn is_unlock0(offset: u32) -> bool {
        matches!(offset, 0x0aaa | 0xaaaa)
    }

    fn is_unlock1(offset: u32) -> bool {
        matches!(offset, 0x0554 | 0x5554)
    }

    fn autoselect_byte(offset: u32) -> u8 {
        let halfword = match offset & !1 {
            0x0 => NOR_MANUFACTURER_ID,
            0x2 => NOR_DEVICE_ID,
            0x4 => 0,
            _ => 0xffff,
        };
        halfword.to_le_bytes()[(offset & 1) as usize]
    }

    fn cfi_query_byte(offset: u32) -> u8 {
        let word_addr = offset >> 1;
        let value = match word_addr {
            0x10 => b'Q' as u16,
            0x11 => b'R' as u16,
            0x12 => b'Y' as u16,
            0x13 => 0x0002, // AMD/Fujitsu command set.
            0x14 => 0x0000,
            0x15 => 0x0040, // Primary extended table address.
            0x16 => 0x0000,
            0x27 => 20, // 1 MiB device size.
            0x2c => 0,  // One erase-region descriptor follows.
            0x2d => 0xff,
            0x2e => 0x00,
            0x2f => 0x10, // 4 KiB sectors.
            0x30 => 0x00,
            _ => 0xffff,
        };
        value.to_le_bytes()[(offset & 1) as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn halfwords<const N: usize>(nor: &S5lNor, offset: u32) -> Option<[u16; N]> {
        let mut bytes = vec![0xcc; N * 2];
        if !nor.read_identification(offset, &mut bytes) {
            assert!(bytes.iter().all(|&byte| byte == 0xcc));
            return None;
        }
        Some(std::array::from_fn(|i| {
            u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]])
        }))
    }

    /// The first two cycles of a command at halfword addresses 0x555 and 0x2aa.
    fn unlock(nor: &mut S5lNor) {
        nor.write(0x555 << 1, &[0xaa, 0]);
        nor.write(0x2aa << 1, &[0x55, 0]);
    }

    #[test]
    fn autoselect_reports_the_ids_until_reset() {
        let mut nor = S5lNor::default();
        assert_eq!(halfwords::<1>(&nor, 0), None);

        unlock(&mut nor);
        assert_eq!(halfwords::<1>(&nor, 0), None);
        nor.write(0x555 << 1, &[0x90, 0]);
        assert_eq!(halfwords(&nor, 0), Some([0x00bf, 0x273f]));

        nor.write(0, &[0xf0, 0]);
        assert_eq!(halfwords::<1>(&nor, 0), None);
    }

    /// JESD68 places the string "QRY" at halfword 0x10 and stores the device
    /// size at halfword 0x27 as a power of two.
    #[test]
    fn cfi_query_reports_the_identification_string_and_size() {
        let mut nor = S5lNor::default();
        unlock(&mut nor);
        nor.write(0x555 << 1, &[0x98, 0]);
        assert_eq!(halfwords(&nor, 0x10 << 1), Some([0x51, 0x52, 0x59]));
        assert_eq!(halfwords(&nor, 0x27 << 1), Some([20]));
    }

    #[test]
    fn a_wrong_unlock_cycle_restarts_the_sequence() {
        let mut nor = S5lNor::default();
        nor.write(0x555 << 1, &[0xaa, 0]);
        nor.write(0x555 << 1, &[0x55, 0]);
        nor.write(0x555 << 1, &[0x90, 0]);
        assert_eq!(halfwords::<1>(&nor, 0), None);
    }
}
