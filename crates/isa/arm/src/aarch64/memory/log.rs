//! Tells an owner that observes execution what the interpreter loads and stores,
//! see [`rax_memory::log`].
//!
//! The log has the addresses that the CPU translates: a top byte that
//! translation ignores is not part of them.

use rax_memory::log::AccessLog;

use crate::aarch64::cpu::AArch64Cpu;

impl AArch64Cpu {
    /// The accesses of the instructions that the interpreter executes. Native
    /// code does not write to the log.
    pub fn access_log(&mut self) -> &mut AccessLog {
        &mut self.access_log
    }

    /// Log an access of `width` bytes, at most eight. `value` has them in the
    /// byte order of the memory, as the functions of `ArmMemory` do.
    #[inline(always)]
    pub(in crate::aarch64) fn log_value(&self, write: bool, va: u64, width: usize, value: u64) {
        if self.access_log.is_on() {
            self.log_value_now(write, va, width, value);
        }
    }

    #[inline(never)]
    fn log_value_now(&self, write: bool, va: u64, width: usize, value: u64) {
        let value = match self.memory.is_big_endian() {
            true => value.swap_bytes() >> (64 - 8 * width),
            false => value,
        };
        let address = self.effective_data_address(va, self.current_el);
        self.access_log
            .word_shared(write, address, width as u8, value);
    }

    /// Log an access of any size, whose bytes are in the order of the memory.
    pub(in crate::aarch64) fn log_bytes(&self, write: bool, va: u64, bytes: &[u8]) {
        if self.access_log.is_on() {
            let address = self.effective_data_address(va, self.current_el);
            self.access_log.add_shared(write, address, bytes);
        }
    }

    /// Run `access`, which touches memory without a load or a store of the
    /// guest.
    pub(in crate::aarch64) fn without_log<T>(&mut self, access: impl FnOnce(&mut Self) -> T) -> T {
        let is_on = self.access_log.is_on();
        self.access_log.set(false);
        let result = access(self);
        self.access_log.set(is_on);
        result
    }
}
