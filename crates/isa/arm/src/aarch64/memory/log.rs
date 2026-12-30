//! Tells an owner that observes execution what the interpreter loads and stores,
//! see [`rax_memory::log`].
//!
//! The log has the addresses that the CPU translates: a top byte that
//! translation ignores is not part of them.

use rax_core::attempt::Flush;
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

    /// Log the operation `TLBI` that is encoded as `SYS #op1, C8, C<crm>, #op2`
    /// with this `operand`. The interpreter itself keeps no translations.
    pub(in crate::aarch64) fn log_tlbi(&mut self, op1: u8, crm: u8, op2: u8, operand: u64) {
        // The operations of EL1 for a page or an address space, but not those for
        // a range. Above EL1, they can be for tables that are not in use.
        let is_specific = self.current_el == 1 && op1 == 0 && matches!(crm, 1 | 3 | 7);
        let flush = match op2 {
            2 if is_specific => Flush::Private,
            1 | 3 | 5 | 7 if is_specific => {
                // Bits 43:0 are bits 55:12 of the address, whose last one selects
                // the table base register.
                Flush::Page((((operand << 20) as i64) >> 8) as u64)
            }
            _ => Flush::All,
        };
        self.access_log.flush(flush);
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
