//! Register contents of a context.

use crate::wire::{Cursor, FormatError, Result};
use std::collections::HashMap;

/// The cells of a context. A cell that was never recorded is not known.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Registers {
    pub(super) cells: Vec<u64>,
    known: Vec<bool>,
}

impl Registers {
    pub fn new(cells: usize) -> Self {
        Self {
            cells: vec![0; cells],
            known: vec![false; cells],
        }
    }

    pub fn get(&self, cell: u16) -> Option<u64> {
        let cell = usize::from(cell);
        self.known[cell].then(|| self.cells[cell])
    }

    pub fn set(&mut self, cell: u16, value: u64) {
        self.cells[usize::from(cell)] = value;
        self.known[usize::from(cell)] = true;
    }

    pub(super) fn is_known(&self, cell: u16) -> bool {
        self.known[usize::from(cell)]
    }

    /// The replay keeps the contents elsewhere while it runs.
    #[inline]
    pub(super) fn mark_known(&mut self, cell: u16) {
        self.known[usize::from(cell)] = true;
    }

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        for group in self.known.chunks(8) {
            let bits = group.iter().enumerate();
            out.push(bits.fold(0, |byte, (bit, known)| byte | u8::from(*known) << bit));
        }
        for (value, _) in self.cells.iter().zip(&self.known).filter(|cell| *cell.1) {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }

    pub(super) fn decode(cursor: &mut Cursor<'_>, cells: usize) -> Result<Self> {
        let bits = cursor.take(cells.div_ceil(8))?;
        let mut registers = Self::new(cells);
        for cell in 0..bits.len() * 8 {
            if bits[cell / 8] >> (cell % 8) & 1 == 0 {
                continue;
            }
            if cell >= cells {
                return Err(FormatError::Invalid(
                    "state of a register that does not exist",
                ));
            }
            registers.set(cell as u16, cursor.u64()?);
        }
        Ok(registers)
    }
}

/// The contexts of a lane while a chunk is walked.
///
/// The chunk stores the registers of a context where it runs for the first
/// time in the chunk.
#[derive(Clone, Debug)]
pub(super) struct Contexts {
    pub active: u64,
    /// Registers of the active context.
    pub registers: Registers,
    waiting: HashMap<u64, Registers>,
}

impl Contexts {
    pub fn new(active: u64, registers: Registers) -> Self {
        Self {
            active,
            registers,
            waiting: HashMap::new(),
        }
    }

    /// Continues `context`. `first` supplies the registers of a context that
    /// has not run yet.
    pub fn switch(
        &mut self,
        context: u64,
        first: impl FnOnce() -> Result<Registers>,
    ) -> Result<()> {
        if context == self.active {
            return Ok(());
        }
        let registers = match self.waiting.remove(&context) {
            Some(registers) => registers,
            None => first()?,
        };
        let previous = std::mem::replace(&mut self.registers, registers);
        self.waiting.insert(self.active, previous);
        self.active = context;
        Ok(())
    }

    /// Ends the walk and returns the registers of every context that ran.
    pub fn into_all(mut self) -> HashMap<u64, Registers> {
        self.waiting.insert(self.active, self.registers);
        self.waiting
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registers_round_trip_with_unknown_cells() {
        let mut registers = Registers::new(11);
        registers.set(0, 7);
        registers.set(10, u64::MAX);
        let mut bytes = Vec::new();
        registers.encode(&mut bytes);
        let mut cursor = Cursor::new(&bytes);
        assert_eq!(Registers::decode(&mut cursor, 11), Ok(registers));
        cursor.finish().unwrap();
        // Bits beyond the last cell must be clear.
        bytes[1] |= 0x80;
        assert!(Registers::decode(&mut Cursor::new(&bytes), 11).is_err());
    }

    #[test]
    fn contexts_keep_their_registers() {
        let fresh = || Ok(Registers::new(1));
        let mut contexts = Contexts::new(1, Registers::new(1));
        contexts.registers.set(0, 5);
        contexts.switch(2, fresh).unwrap();
        assert_eq!(contexts.registers.get(0), None);
        contexts.registers.set(0, 6);
        contexts.switch(1, fresh).unwrap();
        assert_eq!(contexts.registers.get(0), Some(5));
        let all = contexts.into_all();
        assert_eq!(all[&2].get(0), Some(6));
    }
}
