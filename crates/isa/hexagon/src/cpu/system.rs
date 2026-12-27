//! System instructions without a packet transaction: transfers of guest,
//! supervisor and counter registers, and commands for the caches, the
//! translation buffer, the interrupts, the hardware threads and the DMA
//! engine. Such an instruction reads its registers before it changes
//! anything, and it either raises its exception first or has none. The
//! transaction repeats an instruction that was refused here.
use super::*;
use crate::decode::{PacketRules, SystemOperation};
use crate::hardware::Hardware;
use crate::{clocks, counters, fp};
use hardware::CacheAction;
use std::sync::atomic::{Ordering, fence};

/// State at the start of the packet that its retirement needs.
struct Entry {
    pc: u32,
    status: u32,
    packets: u64,
    counter: counters::Policy,
}

impl HexagonVcpu {
    /// Execute an instruction that is alone in its packet. None means that
    /// nothing has changed. Otherwise the packet has retired, with an exit
    /// if the hardware thread stops or waits.
    pub(super) fn execute_system(
        &mut self,
        insn: DecodedInsn,
        opcode: Option<Opcode>,
        word: u32,
    ) -> Option<Option<VcpuExit>> {
        let mut rules = PacketRules::default();
        if !rules.word(word)
            || !rules.accept(&insn, opcode, self._isa)
            || rules.predicate_error().is_some()
            || !self.admit_alone(insn, opcode)
        {
            self.effects.supervisor = None;
            self.effects.cache = None;
            return None;
        }
        let c = &self.regs.c;
        let entry = Entry {
            pc: self.regs.pc(),
            status: self.regs.usr(),
            packets: u64::from(c[18]) | u64::from(c[19]) << 32,
            counter: self.packet_counter(),
        };
        let mut new_r = [None; 32];
        let mut new_p = [None; 4];
        let mut branch = None;
        // V69 HVX section 3.7: All threads see the packets of a thread in
        // their order.
        let shared = self.shares_memory();
        if shared {
            fence(Ordering::SeqCst);
        }
        let result =
            self.execute_aligned_insn(insn, entry.pc, None, &mut new_r, &mut new_p, &mut branch);
        // Several matching entries of the translation buffer raise their
        // exception behind the packet.
        if !matches!(result, Ok(None)) || *self.effects.multiple.get_mut() {
            self.discard_packet();
            return None;
        }
        debug_assert!(branch.is_none());
        if shared {
            fence(Ordering::SeqCst);
        }
        let trace = self.effects.trace.take();
        if let Some(trace) = trace {
            self.debugger.trace.publish(trace, entry.pc, &self.regs.r);
        }
        for (index, value) in new_r.into_iter().enumerate() {
            if let Some(value) = value {
                self.regs.r[index] = value;
            }
        }
        for (index, value) in new_p.into_iter().enumerate() {
            if let Some(value) = value {
                self.regs.set_predicate(index, value);
            }
        }
        self.set_pc(entry.pc.wrapping_add(4));
        Some(self.retire_system(&entry))
    }

    /// Repeat the admission of the transaction. False for an instruction that
    /// is not one of these, that raises an exception, that waits for a lock,
    /// or that has to do some work of the DMA engine first.
    fn admit_alone(&mut self, insn: DecodedInsn, opcode: Option<Opcode>) -> bool {
        match insn {
            DecodedInsn::System(operation) => {
                let ready = match operation {
                    SystemOperation::MemoryCopy {
                        destination,
                        source,
                        modifier,
                    } => {
                        let (r, c) = (&self.regs.r, &self.regs.c);
                        let [to, from] = [destination, source].map(|index| r[usize::from(index)]);
                        let length = c[6 + usize::from(modifier)];
                        let pc = self.regs.pc();
                        self.hardware()
                            .and_then(|hw| hw.memory_copy_plan(pc, to, from, length).ok())
                            .is_some_and(|plan| !plan.multiple)
                    }
                    SystemOperation::Dma(operation) => self.dma.is_ready(operation.command),
                    SystemOperation::Tlb(operation) => self
                        .hardware()
                        .is_some_and(|hw| !hw.lock_busy(operation.command)),
                    _ => true,
                };
                ready && self.admit_system(operation)
            }
            DecodedInsn::SupervisorTransfer(access) => self.admit_supervisor(access),
            DecodedInsn::GuestTransfer(access) => match (self.hardware(), &self.hvm) {
                (Some(hw), _) => hw.check_guest_register(access.guest).is_ok(),
                (None, Some(vm)) => vm.check_guest_register(access.guest).is_ok(),
                (None, None) => false,
            },
            DecodedInsn::TfrCrR { .. }
            | DecodedInsn::TfrCrRPair { .. }
            | DecodedInsn::TfrRrCr { .. }
            | DecodedInsn::TfrRrCrPair { .. }
            | DecodedInsn::Trace(_) => true,
            _ => matches!(opcode, Some(Opcode::Y2_icinva | Opcode::Y2_isync)),
        }
    }

    /// Publish what the instruction left in the effects of the packet.
    fn retire_system(&mut self, entry: &Entry) -> Option<VcpuExit> {
        if let Some((access, values)) = self.effects.guest_write {
            for half in 0..=u8::from(access.pair) {
                let (index, value) = (access.guest + half, values[usize::from(half)]);
                if let Some(hw) = self.hardware.as_deref_mut() {
                    hw.write_guest(index, value);
                } else if let Some(vm) = &mut self.hvm {
                    vm.events.record[usize::from(index)] = value;
                }
            }
        }
        if let Some(vm) = &mut self.hvm {
            vm.retire();
        }
        if let Some(next) = self.effects.dma {
            self.dma = next;
        }
        if let Some(action) = self.effects.cache {
            self.retire_cache(action);
        }
        if let Some(hw) = self.hardware.as_deref_mut() {
            let config = hw.read(18);
            let context = hw.vector_index();
            let vectors = hw.hvx_enabled();
            if let Some(transfer) = self.effects.supervisor {
                transfer.publish(hw);
            }
            if let Some(change) = self.effects.tlb {
                hw.publish_tlb(change);
            }
            let starts_global = self.effects.cache.is_some_and(CacheAction::starts_global);
            hw.retire(config, starts_global);
            hw.project_clocks(&mut self.regs.c);
            if context != hw.vector_index() {
                if vectors {
                    hw.seed_vectors(context, &self.regs);
                }
                hw.select_vectors(hw.vector_index(), &mut self.regs);
            }
        } else {
            self.clocks
                .advance_registers(self._isa, &mut self.regs.c, clocks::PACKET_CYCLES);
        }
        self.packets = self.packets.wrapping_add(1);
        self.fp_trap_enables = fp::retire_enables(
            self.fp_trap_enables,
            entry.status,
            self.regs.usr(),
            self.effects.isync,
        );
        if counters::supported(self._isa) {
            let writes = self.effects.packet_count_write;
            let count = (entry.counter).retire(entry.packets, entry.status, false, writes);
            self.regs.c[18] = count as u32;
            self.regs.c[19] = (count >> 32) as u32;
        }
        let thread = self.effects.thread;
        self.discard_packet();
        let (command, mask) = thread?;
        let hw = self.hardware.as_deref_mut()?;
        if hw.select_threads(command, mask) {
            self.retire_thread(command);
            if self.hardware().is_some_and(Hardware::idle) {
                return Some(VcpuExit::Hlt);
            }
        }
        None
    }
}
