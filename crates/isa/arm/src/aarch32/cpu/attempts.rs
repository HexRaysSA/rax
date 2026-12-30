//! Describes the instructions that the interpreter attempts, see
//! [`rax_core::attempt`].

use super::{Armv7Cpu, ProcessorMode};
use rax_core::attempt::{Domain, JAZELLE, Moment, THUMB, Tables};
use rax_core::registers::aarch32::{CPSR, D0};
use rax_core::registers::copy_vectors;

/// TTBCR: the tables have long descriptors.
const EAE: u32 = 1 << 31;
/// TTBCR with [`EAE`]: the ASID is that of TTBR1.
const A1: u32 = 1 << 22;
/// TTBCR without [`EAE`]: how the addresses are divided between the two tables.
/// With zero, TTBR1 is not used.
const N: u32 = 7;

impl Armv7Cpu {
    /// Tell the log that the instruction at the PC is about to be fetched.
    #[inline(always)]
    pub fn begin_attempt(&mut self) {
        let mode = match (self.cpsr.j, self.cpsr.t) {
            (true, _) => JAZELLE,
            (false, true) => THUMB,
            (false, false) => 0,
        };
        if self.attempts.is_on() {
            let domain = self.domain();
            self.attempts
                .begin(u64::from(self.regs[15]), mode, || domain);
            self.note_registers(Moment::Before);
        }
    }

    /// The CPU takes an exception, which ends the current instruction if there
    /// is one.
    pub(in crate::aarch32) fn interrupt_attempt(&mut self) {
        self.note_registers(Moment::Interrupted);
    }

    /// Give the log the registers of this moment, if it wants them.
    #[inline(always)]
    fn note_registers(&mut self, moment: Moment) {
        if let Some(mut cells) = self.attempts.wants_registers(moment) {
            self.copy_registers(&mut cells);
            self.attempts.set_registers(moment, cells);
        }
    }

    /// Copy the registers in the order of [`rax_core::registers::aarch32`].
    pub fn copy_registers(&self, cells: &mut [u64]) {
        let mut scalars = [0; D0 as usize];
        for (cell, register) in scalars.iter_mut().zip(&self.regs[..15]) {
            *cell = u64::from(*register);
        }
        scalars[usize::from(CPSR)] = u64::from(self.cpsr.to_u32());
        let count = scalars.len().min(cells.len());
        let (cells, vectors) = cells.split_at_mut(count);
        cells.copy_from_slice(&scalars[..count]);
        copy_vectors(vectors, self.vfp.dregs.iter().map(|value| [*value]));
    }

    /// The mode of the CPU and its translation tables.
    pub fn domain(&self) -> Domain {
        // Hyp mode has tables of its own, which nothing here describes.
        let is_hyp = self.cpsr.mode == ProcessorMode::Hyp as u8;
        let is_enabled = self.cp15.sctlr.m() && !is_hyp;
        Domain {
            privilege: self.cpsr.mode,
            tables: is_enabled.then(|| self.tables()),
        }
    }

    fn tables(&self) -> Tables {
        let cp15 = &self.cp15;
        let (first, second) = (cp15.ttbr0, cp15.ttbr1);
        // The lower bits are attributes of the table walk.
        if cp15.ttbcr & EAE != 0 {
            let owner = if cp15.ttbcr & A1 != 0 { second } else { first };
            let table = |base: u64| base & 0xff_ffff_ffe0;
            return Tables {
                root: table(first),
                upper: table(second),
                tag: owner >> 48 & 0xff,
            };
        }
        let table = |base: u64| base & 0xffff_ff80;
        Tables {
            root: table(first),
            upper: if cp15.ttbcr & N != 0 {
                table(second)
            } else {
                0
            },
            tag: u64::from(cp15.contextidr & 0xff),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aarch32::system::cp15::Sctlr;
    use rax_core::registers::aarch32::CELLS;

    #[test]
    fn the_registers_of_an_attempt_end_with_an_exception() {
        let mut cpu = Armv7Cpu::new();
        cpu.attempts.set(true);
        cpu.attempts.watch_registers(CELLS);
        for (register, value) in cpu.regs.iter_mut().zip(1..) {
            *register = value;
        }
        for (register, value) in cpu.vfp.dregs.iter_mut().zip(101..) {
            *register = value;
        }
        cpu.begin_attempt();
        let status = u64::from(cpu.cpsr.to_u32());
        let row = |first: u64| [first].into_iter().chain(2..=15).chain([status]);
        let expected: Vec<u64> = row(1).chain(101..133).collect();
        assert_eq!(cpu.attempts.registers_before(), expected);
        cpu.regs[0] = 50;
        cpu.interrupt_attempt();
        // The exception uses another stack pointer.
        cpu.regs[13] = 60;
        let expected: Vec<u64> = row(50).chain(101..133).collect();
        assert_eq!(cpu.attempts.registers_after(), Some(&expected[..]));
    }

    #[test]
    fn the_descriptor_format_selects_the_table_and_the_asid() {
        let mut cpu = Armv7Cpu::new();
        cpu.cp15.ttbr0 = 0x0012_0000_8000_404a;
        cpu.cp15.ttbr1 = 0x0034_0000_9000_806a;
        cpu.cp15.contextidr = 0x5678;
        let supervisor = ProcessorMode::Supervisor as u8;
        let mut expect = |ttbcr, expected| {
            cpu.cp15.ttbcr = ttbcr;
            let domain = cpu.domain();
            assert_eq!((domain.privilege, domain.tables), (supervisor, expected));
            cpu.cp15.sctlr = Sctlr::from_bits(1);
        };
        expect(0, None);
        let tables = |root, upper, tag| Some(Tables { root, upper, tag });
        expect(0, tables(0x8000_4000, 0, 0x78));
        expect(2, tables(0x8000_4000, 0x9000_8000, 0x78));
        expect(EAE, tables(0x8000_4040, 0x9000_8060, 0x12));
        expect(EAE | A1, tables(0x8000_4040, 0x9000_8060, 0x34));
    }
}
