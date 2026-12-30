//! Tells an owner that observes execution what the interpreter loads and stores,
//! see [`rax_memory::log`].
//!
//! A hart delivers traps without memory accesses, so all of a step belong to its
//! instruction.

use rax_core::attempt::{Flush, Frame, PAGE_BITS, Reach};
use rax_memory::log::AccessLog;
use rax_model_riscv::{Insn, Op, Priv};

use super::Access;
use crate::cpu::RiscVCpu;

impl RiscVCpu {
    /// The accesses of the instructions that [`step`](Self::step) executes.
    /// Native code does not write to the log. The hart keeps no translations: it
    /// uses a changed page table entry at once, also if the guest does not fence
    /// it.
    pub fn access_log(&mut self) -> &mut AccessLog {
        &mut self.access_log
    }

    /// Where the page of a data access to `address` is, regardless of the rights
    /// of the hart. Returns `None` if the page is not mapped.
    pub fn find_frame(&self, address: u64) -> Option<Frame> {
        let (number, reach) = match self.active_translation(Access::Load) {
            Some(state) => state.locate(self.mem.as_ref(), address)?,
            None => (address >> PAGE_BITS, Reach::Root),
        };
        Some(Frame {
            number,
            reach,
            is_device: false,
        })
    }

    /// Log which translations `insn` fences.
    pub(crate) fn log_fence(&mut self, insn: &Insn) {
        let is_supervisor_fence = matches!(insn.op, Op::SfenceVma | Op::SinvalVma);
        let flush = if is_supervisor_fence && insn.rs1 != 0 {
            Flush::Page(self.x(insn.rs1))
        } else if is_supervisor_fence && insn.rs2 != 0 {
            Flush::Private
        } else {
            Flush::All
        };
        self.access_log.flush(flush);
    }

    /// Tell the log when addresses of machine mode have another meaning. Its
    /// instructions are never translated, so [`Self::domain`] does not show that
    /// MPRV selects the page tables of another mode for its data.
    #[inline(always)]
    pub(crate) fn log_data_tables(&mut self) {
        if self.access_log.is_on() && self.priv_ == Priv::Machine {
            let tables = self.active_translation(Access::Load);
            let tables = tables.map(|translation| translation.tables());
            if tables != self.machine_data_tables {
                self.machine_data_tables = tables;
                self.access_log.flush(Flush::All);
            }
        }
    }
}
