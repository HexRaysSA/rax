//! System calls, services, returns from exceptions, locked accesses and
//! accesses without a translation, without a packet transaction. Regions stop
//! at them more often than at any other packet.
use super::*;
use crate::decode::MemWidth;
use crate::hardware::Event as MonitorEvent;
use crate::hvm::events::{Event, Resume};
use crate::indexed::VMEM_ADDRESS_ERROR;
use crate::memory_access::{Target, width_bytes};
use crate::{clocks, counters};
use rax_core::error::MemoryAccessKind;
use std::sync::atomic::{Ordering, fence};

impl HexagonVcpu {
    /// Execute the packet at the PC if it only has one of these instructions,
    /// or another system instruction. None means that nothing has changed, and
    /// that the packet needs the transaction. Otherwise the packet has
    /// retired, with an exit if the hardware thread stops or waits. `words`
    /// are what a fetch would return, and regions are allowed.
    pub(crate) fn execute_alone(&mut self, words: &[Option<u32>; 4]) -> Option<Option<VcpuExit>> {
        let [Some(word), None, None, None] = *words else {
            return None;
        };
        // V68 PRM section 10.5. The decoder ignores the parse field, but a word
        // with two instructions can equal one of these in all other bits.
        const LAST_WORD: u32 = 0b11 << 14;
        if word & LAST_WORD != LAST_WORD || self.event_due() {
            return None;
        }
        let (decoded, _) = self.decoded_words.get(word, None, self._isa).ok()?;
        let (insn, opcode) = (decoded.insn, decoded.opcode);
        if !isa_supports_insn(self._isa, &insn, opcode) {
            return None;
        }
        if self.access_locked(insn) {
            self.set_pc(self.regs.pc().wrapping_add(4));
            self.retire_region_packets(1);
            return Some(None);
        }
        // A packet belongs to the mode in which it was issued.
        let counter = self.packet_counter();
        let exception = if self.hardware.is_some() {
            self.deliver_to_monitor(insn)
        } else {
            self.serve_guest(insn)
        };
        let Some(exception) = exception else {
            return self.execute_system(insn, opcode, word);
        };
        self.packets = self.packets.wrapping_add(1);
        if counters::supported(self._isa) {
            let c = &mut self.regs.c;
            let entry = u64::from(c[18]) | u64::from(c[19]) << 32;
            let count = counter.retire(entry, c[8], exception, [None; 2]);
            c[18] = count as u32;
            c[19] = (count >> 32) as u32;
        }
        // The saved return address and the PC of the wait both name the next
        // packet.
        let waits = self.hvm.as_ref().is_some_and(|vm| vm.interrupts.waiting);
        Some(waits.then_some(VcpuExit::Hlt))
    }

    /// Raise the exception of a scalar load or store that has no translation.
    /// It is the first one of the packet at the PC that fails, and nothing
    /// else can stop this packet. None means that nothing has changed, and
    /// that the packet needs the transaction. Otherwise the exit is there if
    /// the hardware thread waits.
    pub(crate) fn raise_access_fault(
        &mut self,
        address: u32,
        access: MemoryAccessKind,
        width: MemWidth,
    ) -> Option<Option<VcpuExit>> {
        if address % width_bytes(width) != 0 || self.event_due() {
            return None;
        }
        let translated = self.scalar_address(address, access, width);
        // The transaction finds out by itself whether several entries match.
        *self.effects.multiple.get_mut() = false;
        let Err(Error::PageFault { vaddr, error_code }) = translated else {
            return None;
        };
        // This exception reports no address.
        if error_code == u64::from(VMEM_ADDRESS_ERROR) {
            return None;
        }
        let pc = self.regs.pc();
        if let Some(hw) = self.hardware.as_deref_mut() {
            let event = MonitorEvent::address(error_code as u8, vaddr as u32);
            if hw.defer_miss(event, pc) {
                return Some(Some(VcpuExit::Hlt));
            }
            self.monitor.clear();
            let handler = hw.enter_event(event, pc);
            self.set_pc(handler);
            return Some(None);
        }
        let vm = self.hvm.as_mut().filter(|vm| vm.events.has_handlers())?;
        let event = Event::Exception {
            cause: error_code as u16,
            address: Some(vaddr as u32),
        };
        match vm.dispatch(event, pc, &mut self.regs.r) {
            Resume::Transfer(handler) => {
                self.set_pc(handler);
                Some(None)
            }
            _ => Some(Some(VcpuExit::Shutdown)),
        }
    }

    /// Execute a load-locked or a store-conditional instruction. False if it
    /// is another one or raises an exception.
    fn access_locked(&mut self, insn: DecodedInsn) -> bool {
        let (base, width, access) = match insn {
            DecodedInsn::LoadLocked { base, width, .. } => (base, width, MemoryAccessKind::Read),
            DecodedInsn::StoreCond {
                base,
                width,
                success_pred: Some(_),
                ..
            } => (base, width, MemoryAccessKind::Write),
            _ => return false,
        };
        let address = self.regs.r[usize::from(base)];
        if address % width_bytes(width) != 0 || self.translated_twice(address, access) {
            return false;
        }
        // V69 HVX section 3.7: All threads see the packets of a thread in
        // their order.
        let shared = self.shares_memory();
        if shared {
            fence(Ordering::SeqCst);
        }
        match insn {
            DecodedInsn::LoadLocked { dst, .. } => {
                let Ok(value) = self.load_locked_value(address, width) else {
                    return false;
                };
                let dst = usize::from(dst);
                if width == MemWidth::Double {
                    self.regs.r[dst & !1] = value as u32;
                    self.regs.r[dst | 1] = (value >> 32) as u32;
                } else {
                    self.regs.r[dst] = value as u32;
                }
            }
            DecodedInsn::StoreCond {
                src,
                success_pred: Some(predicate),
                ..
            } => {
                let Ok(success) = self.store_conditional(address, width, src) else {
                    return false;
                };
                let value = if success { 0xff } else { 0 };
                self.regs.set_predicate(predicate.into(), value);
            }
            _ => return false,
        }
        if shared {
            fence(Ordering::SeqCst);
        }
        true
    }

    /// Whether several entries of the translation buffer of a Monitor match.
    /// Such an access completes, but it raises an exception behind its packet.
    fn translated_twice(&self, address: u32, access: MemoryAccessKind) -> bool {
        self.hardware()
            .filter(|hw| hw.mmu_enabled())
            .and_then(|hw| {
                let pc = self.regs.pc();
                hw.translate(address, access, pc, Target::Exclusive).ok()
            })
            .is_some_and(|hit| hit.multiple)
    }

    /// Returns whether the packet counts as an exception, or None if it needs
    /// the transaction.
    fn deliver_to_monitor(&mut self, insn: DecodedInsn) -> Option<bool> {
        let pc = self.regs.pc();
        let hw = self.hardware.as_deref_mut()?;
        let trap = |register, number| Some(MonitorEvent::Trap { register, number });
        let event = match insn {
            DecodedInsn::Rte if hw.monitor() => None,
            // A nested trap is an exception of the packet itself.
            _ if hw.exception_active() => return None,
            DecodedInsn::Trap0 { imm } => trap(None, imm),
            DecodedInsn::Trap1 { reg, imm } => trap(Some(reg), imm),
            _ => return None,
        };
        let exception = event.is_some() && counters::exception(Some(hw), true, event, false);
        let config = hw.read(18);
        let context = hw.vector_index();
        let target = if let Some(event) = event {
            let delivery = hw.deliver(event, pc, &mut self.regs.r);
            if delivery.entered_handler {
                self.monitor.clear();
            }
            delivery.target
        } else {
            let target = hw.read(3);
            hw.return_from_exception(hw.read(6));
            target
        };
        debug_assert_eq!(hw.vector_index(), context);
        hw.retire(config, false);
        hw.project_clocks(&mut self.regs.c);
        self.set_pc(target);
        Some(exception)
    }

    /// The same for a virtual machine.
    fn serve_guest(&mut self, insn: DecodedInsn) -> Option<bool> {
        let next = self.regs.pc().wrapping_add(4);
        let vm = self.hvm.as_mut()?;
        let resume = match insn {
            DecodedInsn::Trap0 { imm } if vm.events.has_handlers() => {
                vm.dispatch(Event::Trap(imm), next, &mut self.regs.r)
            }
            // The only processor of a machine ends it with this service.
            DecodedInsn::Trap1 { reg: 0, imm: 19 } if vm.cluster.0.is_none() => return None,
            // An error leaves everything as it was.
            DecodedInsn::Trap1 {
                reg: 0,
                imm: number @ 13,
            } => {
                let (mut vm, mut r) = (vm.clone(), self.regs.r);
                let resume = vm.service(0, number, &mut r, |at, bytes| {
                    self.read_packet_ram(at.into(), bytes).is_ok()
                });
                let resume = resume.ok()?;
                (self.hvm, self.regs.r) = (Some(vm), r);
                resume
            }
            DecodedInsn::Trap1 { reg: 0, imm } => {
                vm.service(0, imm, &mut self.regs.r, |_, _| false).ok()?
            }
            _ => return None,
        };
        // Section 9.6: vmclrmap and vmcache return after the old copies are
        // purged from the virtual machine, which includes its other processors.
        if matches!(insn, DecodedInsn::Trap1 { imm: 10 | 13, .. }) {
            self.end_old_translations();
        }
        let vm = self.hvm.as_mut()?;
        vm.retire();
        self.clocks
            .advance_registers(self._isa, &mut self.regs.c, clocks::PACKET_CYCLES);
        self.set_pc(match resume {
            Resume::Transfer(target) => target,
            _ => next,
        });
        Some(true)
    }
}
