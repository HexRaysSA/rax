//! Describes the instructions that the interpreter attempts, see
//! [`rax_core::attempt`].

use super::*;
use crate::decode::metadata;

impl X86_64Vcpu {
    /// The linear address of the instruction at CS:RIP.
    pub(super) fn linear_rip(&self) -> u64 {
        let cs = &self.sregs.cs;
        let base = if cs.l { 0 } else { cs.base };
        self.segment_linear(base, self.regs.rip)
    }

    /// Whether RIP is the linear address of the instruction.
    pub(super) fn has_flat_code(&self) -> bool {
        self.sregs.cs.l || self.sregs.cs.base == 0
    }

    /// The CPU is about to fetch the instruction at CS:RIP.
    #[inline(always)]
    pub(super) fn begin_attempt(&mut self) {
        if self.attempts.is_on() {
            let cs = &self.sregs.cs;
            let mode = match (cs.l, cs.db) {
                (true, _) => 64,
                (false, true) => 32,
                (false, false) => 16,
            };
            self.attempts.begin(self.linear_rip(), mode);
        }
    }

    /// The current instruction has returned `result` after it has read `length`
    /// bytes of code. If it has retired, these are all its bytes.
    #[inline(always)]
    pub(super) fn end_attempt(&mut self, length: usize, result: &Result<Option<VcpuExit>>) {
        if self.attempts.is_on() && result.is_ok() && !self.instruction_faulted {
            debug_assert!(self.attempted_length().is_none_or(|exact| exact == length));
            self.attempts.trim(length);
        }
    }

    /// The current instruction has faulted, perhaps before it has read all its
    /// bytes.
    #[cold]
    pub(super) fn end_faulted_attempt(&mut self) {
        if let Some(length) = self.attempted_length() {
            self.attempts.trim(length);
        }
    }

    /// Length of the last attempted instruction, if the bytes at its address
    /// are a complete one.
    fn attempted_length(&self) -> Option<usize> {
        let last = self.attempts.last()?;
        let decoded = metadata::decode(last.mode.into(), last.address, last.code());
        decoded.ok().map(|instruction| instruction.size as usize)
    }
}
