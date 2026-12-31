//! Packet-visible RAM, register, reservation and MMIO commit boundaries.

mod checkpoint;

use super::*;
use crate::execute::semantics::merge_predicate;
use crate::{counters, fp, indexed::VMEM_ADDRESS_ERROR, memory_access::external_limit, status};
use rax_devices_hexagon::comet_timer::CometTimer;
use rax_memory::reservations;
use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{Ordering, fence};

struct MemoryWrite {
    address: u64,
    data: Vec<u8>,
}

struct FinishedPacket {
    exit: Option<VcpuExit>,
}

#[derive(Default)]
pub(crate) struct PacketEffects {
    /// An overlapping JTLB hit becomes visible only after a successful packet.
    pub(crate) multiple: std::sync::atomic::AtomicBool,
    /// Retained across MMIO exits until every packet effect is published.
    pub(crate) floating_point: bool,
    pub(crate) packet_count_write: [Option<u32>; 2],
    pub(crate) software_trap: bool,
    /// Solo instruction. No MMIO or other slot can suspend this packet.
    pub(crate) isync: bool,
    /// ISDB stops are solo and cannot straddle a device request.
    pub(crate) breakpoint: bool,
    /// The trace instruction reads the saved packet-entry image at commit.
    pub(crate) trace: Option<crate::HexagonTraceInstruction>,
    pub(super) rte: bool,
    pub(crate) hardware_trap: Option<crate::hardware::Event>,
    pub(crate) thread: Option<(crate::decode::ThreadCommand, Option<u32>)>,
    pub(crate) supervisor: Option<crate::hardware::Transfer>,
    pub(super) dma_retry: bool,
    pub(crate) dma: Option<crate::HexagonDma>,
    pub(crate) cache: Option<hardware::CacheAction>,
    pub(crate) tlb: Option<crate::hardware::tlb::Change>,
    pub(crate) guest_write: Option<(crate::decode::GuestTransfer, [u32; 2])>,
    /// A suspended packet must resume the same instructions that passed admission.
    pub(super) admitted_words: [Option<u32>; 4],
    pub(crate) paired_gather: bool,
    /// Number of final writes that are deferred element additions.
    pub(crate) scatter_adds: u8,
    pub(crate) initial: Option<Box<HexagonRegisters>>,
    /// Shared S and translation inputs captured only on the first I/O suspension.
    pub(super) issued: Option<Box<crate::HexagonHardware>>,
    writes: Mutex<Vec<MemoryWrite>>,
    pub(crate) outputs: VecDeque<VcpuExit>,
    finished: Option<FinishedPacket>,
}

/// Addresses and old bytes of stores.
pub(super) type StoreLog = Mutex<Vec<(u64, Vec<u8>)>>;

impl HexagonVcpu {
    /// Ordinary reads and the public register API observe packet-entry state.
    pub(crate) fn old_regs(&self) -> &HexagonRegisters {
        self.effects.initial.as_deref().unwrap_or(&self.regs)
    }

    /// Set the User-mode PKTCOUNT grant between packets. None selects
    /// the board default (granted on flat CPUs, denied to hosted User code).
    pub fn set_user_packet_count_access(&mut self, allow: Option<bool>) -> Result<()> {
        if self.effects.initial.is_some() {
            return Err(Error::Emulator(
                "cannot change PKTCOUNT grant during a packet".into(),
            ));
        }
        self.user_packet_count_access = allow;
        Ok(())
    }

    /// Independently override the board defaults for reading UPCYCLE
    /// and UTIMER from User mode. A grant never changes clock progress.
    pub fn set_user_clock_access(
        &mut self,
        upcycle: Option<bool>,
        utimer: Option<bool>,
    ) -> Result<()> {
        if self.effects.initial.is_some() {
            return Err(Error::Emulator(
                "cannot change clock access during a packet".into(),
            ));
        }
        self.clocks.user_upcycle = upcycle;
        self.clocks.user_utimer = utimer;
        Ok(())
    }

    pub(crate) fn packet_counter(&self) -> counters::Policy {
        counters::Policy::new(
            self.hvm.as_ref(),
            self.hardware(),
            self.user_packet_count_access,
        )
    }

    /// Whether the program can see this control register. A counter without
    /// the permission reads as zero.
    pub(crate) fn control_visible(&self, index: usize) -> bool {
        match index {
            14 | 15 => {
                self.hardware().is_none_or(|hw| hw.cycle_access())
                    && self.clocks.accessible(self.hvm.as_ref(), false)
            }
            18 | 19 => self.packet_counter().accessible,
            30 | 31 => self.clocks.accessible(self.hvm.as_ref(), true),
            _ => true,
        }
    }

    pub(crate) fn read_packet_control(&self, index: usize) -> u32 {
        if index == 8 {
            return self.old_regs().usr() & status::readable(self._isa);
        }
        if self.control_visible(index) {
            self.old_regs().control(index)
        } else {
            0
        }
    }

    pub(crate) fn write_packet_control(
        &mut self,
        index: usize,
        value: u32,
        predicates: &mut [Option<u8>; 4],
    ) {
        if index == 4 {
            for byte in 0..4 {
                merge_predicate(predicates, byte as u8, (value >> (byte * 8)) as u8);
            }
        } else if index == 8 {
            self.regs.c[8] =
                (self.old_regs().usr() & status::PFA) | (value & status::writable(self._isa));
        } else if matches!(index, 18 | 19) {
            self.effects.packet_count_write[index - 18] = Some(value);
        } else if !matches!(index, 9 | 14 | 15 | 30 | 31) {
            // UPCYCLE and UTIMER are hardware-maintained, including
            // when a raw transfer names an entire pair.
            // V68 §2.2.1. A write to PC, including the high half of
            // C9:8, cannot redirect this packet or change its link.
            self.regs.set_control(index, value);
        }
    }

    pub(crate) fn require_ram_span(&self, address: u64, size: usize) -> Result<()> {
        let start = address;
        let end = start + size as u64;
        if self.hvm.is_some() {
            let base = u64::from(rax_devices_hexagon::comet_timer::BASE);
            if start < base + 0x1000 && end > base {
                return Err(Error::Emulator("Comet timer is not RAM".into()));
            }
        }
        if self
            .issued_hardware()
            .is_some_and(|hw| hw.devices.is_some())
            && rax_devices_hexagon::subsystem::extent(address, size) < size
        {
            return Err(Error::Emulator("Monitor peripheral is not RAM".into()));
        }
        if external_limit(address).is_none_or(|length| length < size) {
            return Err(Error::Emulator(
                "Hexagon bulk/implicit MMIO access is not supported".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn read_packet_ram(&self, address: u64, data: &mut [u8]) -> Result<()> {
        self.require_ram_span(address, data.len())?;
        self.monitor
            .read_protected(&self.mem, address, data)
            .map_err(Error::from)
    }

    /// V68 section 5.5: a slot-0 load after a slot-1 store receives its
    /// overlapping bytes (:mem_noshuf). Scatter-add also sees prior increments.
    /// Ordinary load-before-store packets have no preceding writes to forward.
    pub(crate) fn read_packet_data(&self, address: u64, data: &mut [u8]) -> Result<()> {
        self.read_packet_ram(address, data)?;
        for write in self
            .effects
            .writes
            .lock()
            .expect("Hexagon store log")
            .iter()
        {
            for (index, byte) in data.iter_mut().enumerate() {
                let location = address + index as u64;
                if let Some(offset) = location.checked_sub(write.address)
                    && let Some(value) = write.data.get(offset as usize)
                {
                    *byte = *value;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn stage_device(&self, address: u32, data: [u8; 4]) {
        debug_assert!(self.effects.initial.is_some());
        self.effects
            .writes
            .lock()
            .expect("Hexagon store log")
            .push(MemoryWrite {
                address: address.into(),
                data: data.to_vec(),
            });
    }

    // A later slot sees the device's masked value and CLEAR side effects,
    // never a byte overlay of the raw store. Reads have no side effects.
    pub(crate) fn packet_device_read(&self, hw: &crate::HexagonHardware, at: u64) -> u32 {
        let writes = self.effects.writes.lock().expect("Hexagon store log");
        let mut shadow = None;
        for w in writes.iter().filter(|w| hw.device_word(w.address)) {
            let state = shadow.get_or_insert_with(|| hw.clone());
            state.write_device(
                w.address,
                u32::from_le_bytes(w.data.as_slice().try_into().expect("device word")),
            );
        }
        shadow
            .as_ref()
            .unwrap_or(hw)
            .read_device(at)
            .expect("mapped Monitor port")
    }

    pub(crate) fn packet_timer(&self, mut timer: CometTimer) -> CometTimer {
        for write in self
            .effects
            .writes
            .lock()
            .expect("Hexagon store log")
            .iter()
        {
            if CometTimer::word(write.address as u32) {
                timer.write(
                    write.address as u32,
                    write.data.as_slice().try_into().expect("timer word"),
                );
            }
        }
        timer
    }

    /// Keep the bytes in front of a store that does not wait for the end of a
    /// packet, if somebody wants to take it back.
    pub(crate) fn note_store(&self, address: u64, bytes: usize) {
        let Some(log) = &self.store_log else {
            return;
        };
        let mut data = vec![0; bytes];
        let read = self.monitor.read_protected(&self.mem, address, &mut data);
        if read.is_ok() {
            let mut log = log.lock().expect("Hexagon store log");
            log.push((address, data));
        }
    }

    pub(crate) fn write_packet_memory(&self, address: u64, data: &[u8]) -> Result<()> {
        self.require_ram_span(address, data.len())?;
        // A fault after an MMIO output would be too late to cancel it.
        reservations::preflight_write(&self.mem, address, data.len())?;
        if self.effects.initial.is_some() {
            self.effects
                .writes
                .lock()
                .expect("Hexagon store log")
                .push(MemoryWrite {
                    address,
                    data: data.to_vec(),
                });
        } else {
            self.note_store(address, data.len());
            self.monitor
                .write(&self.mem, address, data)
                .map_err(Error::from)?;
        }
        Ok(())
    }

    pub(crate) fn stage_scatter_add(&mut self, address: u64, addend: &[u8]) -> Result<()> {
        self.buffer_increment(address, addend)?;
        self.effects.scatter_adds += 1;
        Ok(())
    }

    pub(crate) fn buffer_increment(&self, address: u64, addend: &[u8]) -> Result<()> {
        // Scatter is terminal. Its contributions form a suffix of the
        // write log and are applied to live RAM only at packet publication.
        self.require_ram_span(address, addend.len())?;
        reservations::preflight_read(&self.mem, address, addend.len())?;
        self.write_packet_memory(address, addend)
    }

    /// Whether other CPUs or devices can access the memory at the same time.
    /// Without any, this CPU and its monitor have the only references.
    pub(crate) fn shares_memory(&self) -> bool {
        // Devices only hold the domain, and CPUs with another map of the same
        // RAM have another one.
        Arc::strong_count(&self.domain) > 2 || self.domain.has_several_monitors()
    }

    /// Add to an element of a scatter that `buffer_increment` accepted.
    pub(crate) fn publish_increment(&self, address: u64, addend: &[u8]) -> Result<()> {
        let mut bytes = [0; 8];
        bytes[..addend.len()].copy_from_slice(addend);
        let (size, addend) = (addend.len() as u8, u64::from_le_bytes(bytes));
        self.monitor
            .atomic_add(&self.mem, address, size, addend)
            .map_err(|error| Error::Emulator(format!("scatter addition: {error:?}")))
    }

    /// Keep the registers at the packet boundary. The image of the previous
    /// packet provides the allocation.
    fn save_registers(&mut self) {
        let mut entry = self.spare_registers.take().unwrap_or_default();
        let HexagonRegisters { r, p, c, v, q } = &self.regs;
        entry.r = *r;
        entry.p = *p;
        entry.c = *c;
        entry.v = *v;
        entry.q = *q;
        self.effects.initial = Some(entry);
    }

    /// Drop buffered vector results. This leaves their values alone, which are
    /// larger than all other state of a packet.
    pub(super) fn clear_vector_writes(&mut self) {
        for write in self.new_v.iter_mut().chain(&mut self.new_v_tmp) {
            *write = None;
        }
        for write in &mut self.new_q {
            *write = None;
        }
        self.gather_tmp = None;
        self.vector_store_source = None;
    }

    pub(super) fn discard_packet(&mut self) {
        if let Some(registers) = self.effects.initial.take() {
            self.spare_registers = Some(registers);
        }
        // The lock of the store log has an allocation on some hosts.
        let mut writes = std::mem::take(&mut self.effects.writes);
        writes.get_mut().expect("Hexagon store log").clear();
        self.effects = PacketEffects {
            writes,
            ..Default::default()
        };
        self.pending_packet = None;
        self.pending_mmio = None;
        self.packet_producers.clear();
        self.clear_vector_writes();
    }

    fn abort_packet(&mut self) {
        if let Some(registers) = self.effects.initial.as_deref_mut() {
            std::mem::swap(&mut self.regs, registers);
        }
        self.discard_packet();
    }

    fn complete_packet_outputs(&mut self) -> Result<Option<VcpuExit>> {
        if let Some(output) = self.effects.outputs.pop_front() {
            return Ok(Some(output));
        }
        let finished = self.effects.finished.take().expect("finished packet");
        // All accesses have succeeded and all store ranges were validated
        // against the same immutable RAM map. No instruction can fault after
        // the first externally delivered MMIO write.
        let writes = std::mem::take(self.effects.writes.get_mut().expect("Hexagon store log"));
        let split = writes.len() - usize::from(self.effects.scatter_adds);
        // V69 HVX section 3.7: All threads see the packets of a thread in
        // their order.
        let shared = self.shares_memory();
        if shared {
            fence(Ordering::SeqCst);
        }
        let mut timer = self.hvm.as_ref().map(|vm| vm.time.timer);
        for (index, write) in writes.iter().enumerate() {
            if let Some(hw) = self
                .hardware
                .as_deref_mut()
                .filter(|hw| hw.device_word(write.address))
            {
                let value =
                    u32::from_le_bytes(write.data.as_slice().try_into().expect("device word"));
                hw.write_device(write.address, value);
                continue;
            }
            if let Some(timer) = timer.as_mut()
                && CometTimer::word(write.address as u32)
            {
                timer.write(
                    write.address as u32,
                    write.data.as_slice().try_into().expect("timer word"),
                );
                continue;
            }
            let result = if index < split {
                self.monitor
                    .write(&self.mem, write.address, &write.data)
                    .map_err(Error::from)
            } else {
                self.publish_increment(write.address, &write.data)
            };
            if let Err(error) = result {
                self.abort_packet();
                return Err(error);
            }
        }
        if shared && !writes.is_empty() {
            fence(Ordering::SeqCst);
        }
        if let Some((write, values)) = self.effects.guest_write {
            for half in 0..=u8::from(write.pair) {
                let index = write.guest + half;
                let value = values[half as usize];
                if let Some(hw) = self.hardware.as_deref_mut() {
                    hw.write_guest(index, value);
                } else {
                    self.hvm.as_mut().expect("admitted G4").events.record[index as usize] = value;
                }
            }
        }
        if let (Some(vm), Some(timer)) = (&mut self.hvm, timer) {
            vm.time.timer = timer;
            vm.retire();
        }
        // Sample before an SSR write or RTE can change privilege. Real
        // traps and virtual services resolve their own event at retirement.
        let step =
            !self.effects.software_trap && self.hardware().is_some_and(|hw| hw.single_step());
        let multiple = *self.effects.multiple.get_mut();
        let counter = self.packet_counter();
        let exception = counters::exception(
            self.hardware(),
            self.effects.software_trap,
            self.effects.hardware_trap,
            multiple,
        );
        if let Some(next) = self.effects.dma {
            self.dma = next;
        }
        if let Some(action) = self.effects.cache {
            self.retire_cache(action);
        }
        if self.hardware.is_some() {
            self.retire_hardware();
        } else {
            self.clocks.advance_registers(
                self._isa,
                &mut self.regs.c,
                crate::clocks::PACKET_CYCLES,
            );
        }
        self.packets = self.packets.wrapping_add(1);
        self.log_retired_packet();
        self.fp_trap_enables = fp::retire_enables(
            self.fp_trap_enables,
            self.old_regs().usr(),
            self.regs.usr(),
            self.effects.isync,
        );
        let fp_trap =
            self.effects.floating_point && fp::trap_pending(self.regs.usr(), self.fp_trap_enables);
        if counters::supported(self._isa) {
            let old = self.old_regs();
            let entry = u64::from(old.c[18]) | (u64::from(old.c[19]) << 32);
            let count = counter.retire(
                entry,
                old.usr(),
                fp_trap || exception,
                self.effects.packet_count_write,
            );
            self.regs.c[18] = count as u32;
            self.regs.c[19] = (count >> 32) as u32;
        }
        if let Some(trace) = self.effects.trace {
            let inputs = self.old_regs();
            self.debugger.trace.publish(trace, inputs.pc(), &inputs.r);
        }
        let debug_exit = self
            .effects
            .breakpoint
            .then(|| self.debugger.stop(self.old_regs().pc()));
        if fp_trap && self.hardware.is_some() && debug_exit.is_none() {
            // Hardware records the address of the last word even for a
            // taken branch. Count encoded words, including extenders, once
            // per duplex. The admission record survives MMIO suspension.
            let last = self
                .effects
                .admitted_words
                .iter()
                .rposition(Option::is_some)
                .expect("hardware FP packet passed admission");
            let pc = self.old_regs().pc().wrapping_add(last as u32 * 4);
            self.regs.set_pc(pc);
        }
        let thread = self.effects.thread;
        self.discard_packet();
        if let Some((command, mask)) = thread
            && self
                .hardware
                .as_deref_mut()
                .is_some_and(|hw| hw.select_threads(command, mask))
        {
            use crate::decode::ThreadCommand;
            // Software reset and NMI take precedence over a duplicate
            // translation. An exception prevents entering an idle state.
            let redirect = matches!(command, ThreadCommand::Start | ThreadCommand::Nmi);
            if redirect || !multiple {
                self.retire_thread(command);
                if self.hardware().is_some_and(|hw| hw.idle()) {
                    return Ok(Some(VcpuExit::Hlt));
                }
                if redirect {
                    return Ok(None);
                }
            }
        }
        if let Some(exit) = debug_exit {
            return Ok(Some(exit));
        }
        if fp_trap {
            return Ok(Some(VcpuExit::Exception(fp::FP_TRAP)));
        }
        if multiple {
            return Ok(Some(VcpuExit::Exception(0x44)));
        }
        if step {
            return Ok(Some(VcpuExit::Exception(
                crate::hardware::Event::SINGLE_STEP,
            )));
        }
        Ok(finished.exit)
    }

    pub(crate) fn step_packet_atomic(&mut self) -> Result<Option<VcpuExit>> {
        if self.effects.finished.is_some() {
            return self.complete_packet_outputs();
        }
        if let Some(pending) = &self.pending_mmio {
            // A short/missing completion cannot execute the remainder using
            // an invented value or lose the outstanding device request.
            return Ok(Some(VcpuExit::MmioRead {
                addr: pending.addr as u64,
                size: pending.size,
            }));
        }
        if self.effects.initial.is_none() {
            self.dma_tick();
            self.save_registers();
        }
        let exit = match self.step_packet() {
            Ok(exit) => exit,
            Err(Error::PageFault { error_code, .. })
                if self.hardware.is_none() && error_code == u64::from(VMEM_ADDRESS_ERROR) =>
            {
                // VMEM reports a precise packet exception, like a bad
                // indexed region. Cancel all earlier writes below.
                Some(VcpuExit::Exception(VMEM_ADDRESS_ERROR))
            }
            Err(error) => {
                self.abort_packet();
                return Err(error);
            }
        };
        // A precise slot exception cancels the entire packet, including
        // buffered stores, MMIO requests and any earlier status changes.
        // A hardware lock wait has not acquired ownership. Leave the
        // PC, packet count and old state intact for a retry.
        if self.effects.dma_retry
            || matches!(exit, Some(VcpuExit::Exception(_)))
            || (self.hardware.is_some() && matches!(exit, Some(VcpuExit::Hlt)))
        {
            self.abort_packet();
            return Ok(exit);
        }
        if self.pending_packet.is_some() {
            return Ok(exit);
        }
        // Completed registers remain private behind old_regs() while queued
        // MMIO writes are acknowledged. Avoid copying the full vector file.
        self.effects.finished = Some(FinishedPacket { exit });
        self.complete_packet_outputs()
    }
}
