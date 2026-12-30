//! Describes the instructions that the interpreter attempts, see
//! [`rax_core::attempt`].

use super::*;
use crate::decode::metadata;
use rax_core::attempt::{Domain, Moment, Notice, Tables};
use rax_core::registers::copy_vectors;

const CR0_PG: u64 = 1 << 31;
const CR4_PAE: u64 = 1 << 5;
const CR4_PCIDE: u64 = 1 << 17;
const EFER_LMA: u64 = 1 << 10;

/// The page tables that these registers select.
fn tables(sregs: &SystemRegisters) -> Option<Tables> {
    (sregs.cr0 & CR0_PG != 0).then(|| {
        let is_long = sregs.efer & EFER_LMA != 0;
        let mask = match (is_long, sregs.cr4 & CR4_PAE != 0) {
            (true, _) => 0x000f_ffff_ffff_f000,
            // Four entries of the first table are its own 32 bytes.
            (false, true) => 0xffff_ffe0,
            (false, false) => 0xffff_f000,
        };
        let has_tag = is_long && sregs.cr4 & CR4_PCIDE != 0;
        Tables {
            root: sregs.cr3 & mask,
            upper: 0,
            tag: if has_tag { sregs.cr3 & 0xfff } else { 0 },
        }
    })
}

impl X86_64Vcpu {
    /// Tells the log what the CPU does besides the current instruction.
    pub(crate) fn notice(&mut self, notice: Notice) {
        self.attempts.notice(notice);
    }

    /// The linear address of the instruction at CS:RIP.
    pub(crate) fn linear_rip(&self) -> u64 {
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
            let address = self.linear_rip();
            let domain = self.attempt_domain();
            self.attempts.begin(address, mode, || domain);
            self.note_registers(Moment::Before);
            self.mmu.access_log().begin();
        }
    }

    /// The privilege and the tables with which the CPU runs its next instruction.
    pub(super) fn attempt_domain(&self) -> Domain {
        Domain {
            privilege: self.cpl(),
            tables: tables(&self.sregs),
        }
    }

    /// The CPU begins to deliver an event. This ends the current instruction,
    /// if there is one.
    pub(crate) fn interrupt_attempt(&mut self) {
        if self.attempts.is_on() {
            self.note_registers(Moment::Interrupted);
            self.mmu.access_log().leave();
        }
    }

    /// Gives the log the registers of this moment, if it wants them.
    #[inline(always)]
    fn note_registers(&mut self, moment: Moment) {
        if let Some(mut cells) = self.attempts.wants_registers(moment) {
            self.copy_registers(&mut cells);
            self.attempts.set_registers(moment, cells);
        }
    }

    /// Copies the registers in the order of [`rax_core::registers::x86_64`].
    pub(super) fn copy_registers(&self, cells: &mut [u64]) {
        let regs = &self.regs;
        let scalars = [
            regs.rax,
            regs.rcx,
            regs.rdx,
            regs.rbx,
            regs.rsp,
            regs.rbp,
            regs.rsi,
            regs.rdi,
            regs.r8,
            regs.r9,
            regs.r10,
            regs.r11,
            regs.r12,
            regs.r13,
            regs.r14,
            regs.r15,
            self.compute_materialized_rflags() & !flags::bits::RF,
            self.sregs.fs.base,
            self.sregs.gs.base,
        ];
        let count = scalars.len().min(cells.len());
        let (cells, vectors) = cells.split_at_mut(count);
        cells.copy_from_slice(&scalars[..count]);
        if !vectors.is_empty() {
            let halves = regs.xmm.iter().zip(&regs.ymm_high);
            let whole = halves.map(|(low, high)| [low[0], low[1], high[0], high[1]]);
            copy_vectors(vectors, whole);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_paging_mode_selects_the_bits_of_cr3() {
        let sregs = |cr0, cr4, efer| SystemRegisters {
            cr0,
            cr3: 0xfff0_1234_5678_9abc,
            cr4,
            efer,
            ..Default::default()
        };
        let table = |root, tag| Tables {
            root,
            upper: 0,
            tag,
        };
        assert_eq!(tables(&sregs(1, CR4_PAE, EFER_LMA)), None);
        let expect = |cr4, efer, expected| {
            assert_eq!(tables(&sregs(CR0_PG | 1, cr4, efer)), Some(expected));
        };
        expect(0, 0, table(0x5678_9000, 0));
        expect(CR4_PAE, 0, table(0x5678_9aa0, 0));
        // Only long mode has identifiers.
        expect(CR4_PAE | CR4_PCIDE, 0, table(0x5678_9aa0, 0));
        expect(CR4_PAE, EFER_LMA, table(0x1234_5678_9000, 0));
        expect(
            CR4_PAE | CR4_PCIDE,
            EFER_LMA,
            table(0x1234_5678_9000, 0xabc),
        );
    }
}
