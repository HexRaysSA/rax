//! Little-endian memory at one range of addresses, for tests.

use super::{ArmMemory, MemoryError};

/// Simple flat memory for testing.
pub struct FlatMemory {
    data: Vec<u8>,
    base: u32,
}

impl FlatMemory {
    pub fn new(size: usize, base: u32) -> Self {
        FlatMemory {
            data: vec![0; size],
            base,
        }
    }

    fn translate(&self, addr: u32) -> Option<usize> {
        let offset = addr.checked_sub(self.base)? as usize;
        (offset < self.data.len()).then_some(offset)
    }
}

impl ArmMemory for FlatMemory {
    fn write_jazelle_words(&mut self, words: &[(u32, u32)]) -> Result<(), (u32, MemoryError)> {
        for &(addr, _) in words {
            if self
                .translate(addr)
                .is_none_or(|off| self.data.len() - off < 4)
            {
                return Err((addr, MemoryError::OutOfBounds(addr)));
            }
        }
        for &(addr, value) in words {
            self.write_word(addr, value).map_err(|e| (addr, e))?;
        }
        Ok(())
    }

    fn read_word(&self, addr: u32) -> Result<u32, MemoryError> {
        let offset = self.translate(addr).ok_or(MemoryError::OutOfBounds(addr))?;
        if offset + 4 > self.data.len() {
            return Err(MemoryError::OutOfBounds(addr));
        }
        Ok(u32::from_le_bytes([
            self.data[offset],
            self.data[offset + 1],
            self.data[offset + 2],
            self.data[offset + 3],
        ]))
    }

    fn write_word(&mut self, addr: u32, value: u32) -> Result<(), MemoryError> {
        let offset = self.translate(addr).ok_or(MemoryError::OutOfBounds(addr))?;
        if offset + 4 > self.data.len() {
            return Err(MemoryError::OutOfBounds(addr));
        }
        let bytes = value.to_le_bytes();
        self.data[offset..offset + 4].copy_from_slice(&bytes);
        Ok(())
    }

    fn read_halfword(&self, addr: u32) -> Result<u16, MemoryError> {
        let offset = self.translate(addr).ok_or(MemoryError::OutOfBounds(addr))?;
        if offset + 2 > self.data.len() {
            return Err(MemoryError::OutOfBounds(addr));
        }
        Ok(u16::from_le_bytes([
            self.data[offset],
            self.data[offset + 1],
        ]))
    }

    fn write_halfword(&mut self, addr: u32, value: u16) -> Result<(), MemoryError> {
        let offset = self.translate(addr).ok_or(MemoryError::OutOfBounds(addr))?;
        if offset + 2 > self.data.len() {
            return Err(MemoryError::OutOfBounds(addr));
        }
        let bytes = value.to_le_bytes();
        self.data[offset..offset + 2].copy_from_slice(&bytes);
        Ok(())
    }

    fn read_byte(&self, addr: u32) -> Result<u8, MemoryError> {
        let offset = self.translate(addr).ok_or(MemoryError::OutOfBounds(addr))?;
        Ok(self.data[offset])
    }

    fn write_byte(&mut self, addr: u32, value: u8) -> Result<(), MemoryError> {
        let offset = self.translate(addr).ok_or(MemoryError::OutOfBounds(addr))?;
        self.data[offset] = value;
        Ok(())
    }
}
