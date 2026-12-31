//! Reports of loads that expected a wrong host address, see [`ExpectedDistances`]
//! and [`Aarch64GuestRegs::distances`].

use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::runtime::distances::ExpectedDistances;

use crate::cpu::X86_64Vcpu;

/// The lookups in a hash table of 50 pages in order gain 7 % although they have a
/// mistake in 300 instructions, and those in 50 scattered pages lose as much.
pub(super) const INSNS_PER_MISTAKE: u64 = 128;

impl X86_64Vcpu {
    /// Look at the mistakes that native code has counted in `registers`.
    #[inline]
    pub(super) fn jit_look_at_distances(&mut self, registers: &mut Aarch64GuestRegs) {
        let mistakes = registers.page_changes_left.wrapping_neg();
        if mistakes < ExpectedDistances::MISTAKES_PER_REPORT {
            return;
        }
        registers.page_changes_left = 0;
        if let Some(stats) = &mut self.jit_host.stats {
            stats.count_mistakes(mistakes);
        }
        if self.jit_host.distances.report(mistakes, self.insn_count) {
            self.jit_translations = Default::default();
            self.clear_jit_lookup_tables();
        }
    }

    /// Mistakes since the last report.
    #[cfg(test)]
    pub(in crate::cpu) fn jit_distance_mistakes(&self) -> u64 {
        let context = self.jit_host.context.as_ref();
        context.map_or(0, |context| context.regs.page_changes_left.wrapping_neg())
    }
}
