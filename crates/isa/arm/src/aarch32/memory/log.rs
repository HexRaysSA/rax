//! Tells an owner that observes execution what the interpreter loads and stores,
//! see [`rax_memory::log`].

use rax_core::attempt::Flush;
use rax_memory::log::AccessLog;
use rax_model_arm::common::sysreg::Cp15Encoding;

use super::tlb::EndedTranslations;
use crate::aarch32::cpu::{ArmMemory, MemoryError};

/// The memory of an [`Executor`](crate::aarch32::execute::instructions::Executor).
/// It adds each successful access to the [log](ArmMemory::access_log), if that is
/// on. The addresses are those of the guest, before the translation by the FCSE
/// and the MMU.
pub struct Logged<'a, M>(pub(crate) &'a mut M);

impl<M: ArmMemory> Logged<'_, M> {
    #[inline(always)]
    fn active_log(&self) -> Option<&AccessLog> {
        self.0.access_log().filter(|log| log.is_on())
    }

    /// Log an access of `size` bytes, at most four.
    #[inline(always)]
    fn log(&self, is_write: bool, address: u32, size: u8, value: u32) {
        if let Some(log) = self.active_log() {
            self.log_words(log, is_write, address, size, value.into());
        }
    }

    /// Log an access of a single word of `size` bytes, or of two words. `value`
    /// has the first of these in its low half.
    #[inline(never)]
    fn log_words(&self, log: &AccessLog, is_write: bool, address: u32, size: u8, value: u64) {
        // The log has the bytes in the order of the memory.
        let in_memory = |word: u32, size: u8| match self.0.is_big_endian() {
            true => u64::from(word.swap_bytes() >> (32 - 8 * u32::from(size))),
            false => u64::from(word),
        };
        let value = match size {
            8 => in_memory(value as u32, 4) | in_memory((value >> 32) as u32, 4) << 32,
            _ => in_memory(value as u32, size),
        };
        log.word_shared(is_write, address.into(), size, value);
    }

    /// Log that a write to the CP15 register `enc` has `ended` these translations.
    /// The interpreter itself keeps none. `process` is the process ID of the FCSE.
    pub(crate) fn log_cp15_write(&self, enc: Cp15Encoding, ended: EndedTranslations, process: u32) {
        let Some(log) = self.active_log() else {
            return;
        };
        let flush = match (enc.crn, enc.op1, enc.crm, enc.op2) {
            // The process ID moves the lowest addresses, and TTBCR decides which
            // table an address belongs to.
            (13, 0, 0, 0) | (2, 0, 0, 2) => Flush::All,
            _ => match ended {
                EndedTranslations::None => return,
                // The operand is an address behind the FCSE.
                EndedTranslations::Address(address) if process == 0 => {
                    Flush::Page(u64::from(address & !0xfff))
                }
                EndedTranslations::Space(_) => Flush::Private,
                EndedTranslations::Address(_) | EndedTranslations::All => Flush::All,
            },
        };
        log.flush(flush);
    }
}

impl<M: ArmMemory> ArmMemory for Logged<'_, M> {
    fn set_user_access(&mut self, user: bool) {
        self.0.set_user_access(user);
    }

    #[inline]
    fn read_word(&self, addr: u32) -> Result<u32, MemoryError> {
        let value = self.0.read_word(addr)?;
        self.log(false, addr, 4, value);
        Ok(value)
    }

    #[inline]
    fn write_word(&mut self, addr: u32, value: u32) -> Result<(), MemoryError> {
        self.0.write_word(addr, value)?;
        self.log(true, addr, 4, value);
        Ok(())
    }

    fn write_jazelle_words(&mut self, words: &[(u32, u32)]) -> Result<(), (u32, MemoryError)> {
        self.0.write_jazelle_words(words)?;
        for &(addr, value) in words {
            self.log(true, addr, 4, value);
        }
        Ok(())
    }

    #[inline]
    fn read_halfword(&self, addr: u32) -> Result<u16, MemoryError> {
        let value = self.0.read_halfword(addr)?;
        self.log(false, addr, 2, value.into());
        Ok(value)
    }

    #[inline]
    fn write_halfword(&mut self, addr: u32, value: u16) -> Result<(), MemoryError> {
        self.0.write_halfword(addr, value)?;
        self.log(true, addr, 2, value.into());
        Ok(())
    }

    #[inline]
    fn read_byte(&self, addr: u32) -> Result<u8, MemoryError> {
        let value = self.0.read_byte(addr)?;
        self.log(false, addr, 1, value.into());
        Ok(value)
    }

    /// This is part of the instruction, and the log does not have it.
    #[inline]
    fn fetch_byte(&self, addr: u32) -> Result<u8, MemoryError> {
        self.0.fetch_byte(addr)
    }

    #[inline]
    fn write_byte(&mut self, addr: u32, value: u8) -> Result<(), MemoryError> {
        self.0.write_byte(addr, value)?;
        self.log(true, addr, 1, value.into());
        Ok(())
    }

    fn load_exclusive(&mut self, addr: u32, size: u8) -> Option<Result<u64, MemoryError>> {
        let result = self.0.load_exclusive(addr, size)?;
        if let (Ok(value), Some(log)) = (&result, self.active_log()) {
            self.log_words(log, false, addr, size, *value);
        }
        Some(result)
    }

    fn store_exclusive(
        &mut self,
        addr: u32,
        size: u8,
        value: u64,
    ) -> Option<Result<bool, MemoryError>> {
        let result = self.0.store_exclusive(addr, size, value)?;
        if let (Ok(true), Some(log)) = (&result, self.active_log()) {
            self.log_words(log, true, addr, size, value);
        }
        Some(result)
    }

    fn clear_exclusive(&mut self) {
        self.0.clear_exclusive();
    }

    fn atomic_swap_byte(&mut self, addr: u32, value: u8) -> Result<u8, MemoryError> {
        let old = self.0.atomic_swap_byte(addr, value)?;
        self.log(false, addr, 1, old.into());
        self.log(true, addr, 1, value.into());
        Ok(old)
    }

    fn atomic_swap_word(&mut self, addr: u32, value: u32) -> Result<u32, MemoryError> {
        let old = self.0.atomic_swap_word(addr, value)?;
        self.log(false, addr, 4, old);
        self.log(true, addr, 4, value);
        Ok(old)
    }

    #[inline]
    fn allows_unaligned(&self) -> bool {
        self.0.allows_unaligned()
    }

    #[inline]
    fn linux_user_unaligned_fixup(&self) -> bool {
        self.0.linux_user_unaligned_fixup()
    }

    #[inline]
    fn access_log(&self) -> Option<&AccessLog> {
        self.0.access_log()
    }

    #[inline]
    fn is_big_endian(&self) -> bool {
        self.0.is_big_endian()
    }
}
