//! System calls, services, returns from exceptions and locked accesses without
//! a packet transaction. Regions stop at them more often than at any other
//! packet.
use super::*;
use crate::decode::MemWidth;
use crate::hardware::Event as MonitorEvent;
use crate::hvm::events::{Event, Resume};
use crate::memory_access::{Target, width_bytes};
use crate::{clocks, counters};
use rax_core::error::MemoryAccessKind;
use std::sync::atomic::{Ordering, fence};

/// Services of a virtual machine that only change registers, the controller,
/// the clock or the memory map. The others look at memory, wait, or start and
/// stop processors.
const SERVICES: u32 = 0b0111_0010_1100_1000_0011_1111;

impl HexagonVcpu {
    /// Execute the packet at the PC if it only has one of these instructions.
    /// False means that nothing has changed, and that the packet needs the
    /// transaction. `words` are what a fetch would return, and regions are
    /// allowed.
    pub(crate) fn execute_alone(&mut self, words: &[Option<u32>; 4]) -> bool {
        let [Some(word), None, None, None] = *words else {
            return false;
        };
        // V68 PRM section 10.5. The decoder ignores the parse field, but a word
        // with two instructions can equal one of these in all other bits.
        const LAST_WORD: u32 = 0b11 << 14;
        if word & LAST_WORD != LAST_WORD || self.event_due() {
            return false;
        }
        let Ok((decoded, _)) = self.decoded_words.get(word, None, self._isa) else {
            return false;
        };
        let insn = decoded.insn;
        if !isa_supports_insn(self._isa, &insn, decoded.opcode) {
            return false;
        }
        if self.access_locked(insn) {
            self.set_pc(self.regs.pc().wrapping_add(4));
            self.retire_region_packets(1);
            return true;
        }
        // A packet belongs to the mode in which it was issued.
        let counter = self.packet_counter();
        let exception = if self.hardware.is_some() {
            self.deliver_to_monitor(insn)
        } else {
            self.serve_guest(insn)
        };
        let Some(exception) = exception else {
            return false;
        };
        self.packets = self.packets.wrapping_add(1);
        if counters::supported(self._isa) {
            let c = &mut self.regs.c;
            let entry = u64::from(c[18]) | u64::from(c[19]) << 32;
            let count = counter.retire(entry, c[8], exception, [None; 2]);
            c[18] = count as u32;
            c[19] = (count >> 32) as u32;
        }
        true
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
            DecodedInsn::Trap1 { reg: 0, imm }
                if !vm.user && SERVICES.checked_shr(imm.into()).unwrap_or(0) & 1 != 0 =>
            {
                // An error leaves everything as it was.
                vm.service(0, imm, &mut self.regs.r, |_, _| false).ok()?
            }
            _ => return None,
        };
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
