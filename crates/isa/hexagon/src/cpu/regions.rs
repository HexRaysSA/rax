//! Conditions for native code over several packets, and the retirement of
//! its packets.
use super::*;
use crate::clocks::Profile;
use crate::{counters, fp};
use rax_memory::reservations;
use rax_smir::lower::cross::hexagon::region::{Counter, Timer};
use vm_memory::{GuestMemory, GuestMemoryRegion};

impl HexagonVcpu {
    /// Whether a run of packets can retire without the checks of the packet
    /// transaction. Everything tested here only changes between regions.
    ///
    /// Threads of a core need its lock for the whole run.
    pub(crate) fn regions_allowed(&self) -> bool {
        #[cfg(feature = "debug")]
        if self.debugger.stepping || !self.debugger.breakpoints.is_empty() {
            return false;
        }
        self.hardware().is_none_or(|hw| hw.only_counts_packets())
            && (self.core.is_none() || self.holds_core)
            && self.effects.initial.is_none()
            && self.hvm.as_ref().is_none_or(|vm| !vm.events.stopped)
    }

    /// The FP traps in effect, as in the bits 25 to 29 of USR. Regions leave
    /// both the enables and a change that waits for an `isync` as they are.
    pub(crate) fn fp_traps(&self) -> u8 {
        self.fp_trap_enables
            .unwrap_or_else(|| fp::programmed_enables(self.regs.usr()))
    }

    /// Advance the clocks and counters by packets that had no exception and
    /// did not access any of them. `counted` is what they add to PKTCOUNT. The
    /// caller stops at `packets_until_timer`.
    pub(crate) fn retire_region_packets(&mut self, count: u64, counted: u64) {
        if count == 0 {
            return;
        }
        if let Some(hw) = self.hardware.as_deref_mut() {
            hw.retire_packets(count);
            hw.project_clocks(&mut self.regs.c);
        } else {
            self.clocks.advance_registers(
                self._isa,
                &mut self.regs.c,
                count * crate::clocks::PACKET_CYCLES,
            );
        }
        self.packets = self.packets.wrapping_add(count);
        if counted != 0 {
            self.set_packet_count(self.packet_count().wrapping_add(counted));
        }
        if let Some(vm) = &mut self.hvm {
            vm.retire_packets(count);
        }
    }

    /// PKTCOUNT, also without the permission to read it.
    pub(crate) fn packet_count(&self) -> u64 {
        u64::from(self.regs.c[18]) | u64::from(self.regs.c[19]) << 32
    }

    pub(crate) fn set_packet_count(&mut self, value: u64) {
        self.regs.c[18] = value as u32;
        self.regs.c[19] = (value >> 32) as u32;
    }

    /// What a packet without an exception adds to PKTCOUNT.
    pub(crate) fn packet_count_step(&self) -> u64 {
        if !counters::supported(self._isa) {
            return 0;
        }
        // One retirement shows whether the current mode counts packets.
        self.packet_counter()
            .retire(0, self.regs.usr(), false, [None; 2])
    }

    /// Value of a counter that the next packet reads, and what each packet
    /// adds to it. Both stay as they are without the permission.
    pub(crate) fn region_counter(&self, counter: Counter) -> (u64, u32) {
        const PACKET_CYCLES: u32 = crate::clocks::PACKET_CYCLES as u32;
        let control = |low: usize, step: u32| {
            let pair = [low, low + 1].map(|index| u64::from(self.read_packet_control(index)));
            let step = if self.control_visible(low) { step } else { 0 };
            (pair[0] | pair[1] << 32, step)
        };
        match (counter, self.hardware()) {
            (Counter::Time, _) => {
                let time = self.hvm.as_ref().map_or(0, |vm| vm.timestamp());
                (time, PACKET_CYCLES)
            }
            (Counter::UpCycle, Some(hw)) => control(14, hw.pcycle_step()),
            (Counter::UpCycle, None) => match Profile::for_isa(self._isa) {
                Profile::None => control(14, 0),
                Profile::Cycle | Profile::CycleAndTimer => control(14, PACKET_CYCLES),
            },
            (Counter::PktCount, _) => control(18, self.packet_count_step() as u32),
            (Counter::PCycle, Some(hw)) => (hw.pcycle(), hw.pcycle_step()),
            // Only a Monitor can read it.
            (Counter::PCycle, None) => (0, 0),
            (Counter::Timer, _) => unreachable!("`region_timer` has the timer"),
        }
    }

    /// The same for UTIMER.
    pub(crate) fn region_timer(&self) -> Timer {
        if !self.control_visible(30) {
            return Timer::HIDDEN;
        }
        let pair = |low: usize| u64::from(self.regs.c[low]) | u64::from(self.regs.c[low + 1]) << 32;
        let count = pair(30);
        let rate = match self.hardware() {
            Some(hw) => hw.timer_rate(),
            None => Some((self.clocks).timer_rate(Profile::for_isa(self._isa), pair(14))),
        };
        match rate {
            Some(rate) => Timer {
                count,
                mask: rate.mask,
                rate: rate.rate,
                phase: rate.phase,
                period: rate.period,
            },
            None => Timer {
                count,
                mask: u64::MAX,
                ..Timer::HIDDEN
            },
        }
    }

    /// Whether the poll in front of the next packet delivers an interrupt.
    fn interrupt_due(&self) -> bool {
        self.hvm.as_ref().is_some_and(|vm| vm.interrupt_due())
            || self.hardware().is_some_and(|hw| hw.interrupt_due())
    }

    /// Whether the packet transaction has other work in front of the next
    /// packet, which is an interrupt or a step of the DMA engine.
    pub(crate) fn event_due(&self) -> bool {
        self.interrupt_due() || self.packets_until_dma() == 0
    }

    /// Packets that can retire before `event_due` can change by itself.
    pub(crate) fn packets_until_event(&self) -> u64 {
        self.packets_until_timer().min(self.packets_until_dma())
    }

    /// Packets that can retire before a poll sees the next timer interrupt.
    fn packets_until_timer(&self) -> u64 {
        if let Some(vm) = &self.hvm {
            vm.packets_until_timer()
        } else if let Some(hw) = self.hardware() {
            hw.packets_until_timer()
        } else {
            u64::MAX
        }
    }

    /// Whether HVX packets can run without an exception from the Monitor.
    pub(crate) fn vectors_enabled(&self) -> bool {
        self.hardware()
            .is_none_or(|hw| hw.hvx_enabled() && hw.mmu_enabled())
    }

    /// Copy vector results to the context that the Monitor selected.
    pub(crate) fn retire_region_vectors(&mut self) {
        if let Some(hw) = self.hardware.as_deref_mut()
            && hw.hvx_enabled()
        {
            hw.seed_vectors(hw.vector_index(), &self.regs);
        }
    }

    /// Whether no other CPU can access the memory while this one runs. The
    /// owners of `monitors` wait in the meantime.
    pub(crate) fn has_private_memory<'a>(
        &'a self,
        monitors: impl Iterator<Item = &'a Monitor> + Clone,
    ) -> bool {
        let own = std::iter::once(&self.monitor);
        self.domain.has_only_monitors(own.chain(monitors))
    }

    /// Whether another CPU can exist for the memory. A CPU that looks at this
    /// number again notices a new one without the locks of the memory.
    pub(crate) fn memory_users(&self) -> usize {
        Arc::strong_count(&self.domain) + self.domain.registrations()
    }

    /// Whether a CPU accesses some of the memory through another map. The
    /// directory of code pages does not learn of its stores.
    pub(crate) fn has_foreign_stores(&self) -> bool {
        self.domain.has_monitors_of_other_views()
    }

    /// Whether stores to a page may bypass the reservation monitors and the
    /// write watches. A CPU with `shared` memory asks between
    /// `Monitor::begin_direct_stores` and `Monitor::end_direct_stores`.
    pub(crate) fn permits_direct_stores(&self, host: usize, shared: bool) -> bool {
        if shared && !self.shares_core() {
            self.monitor.admits_direct_stores(host)
        } else {
            !reservations::write_watches_active() && !self.domain.has_page_reservation(host)
        }
    }

    /// Get all stores of other CPUs to the page at `host` reported. Those
    /// before happen before what this CPU does next. Returns after no other
    /// CPU can use a pointer that it had to the page.
    pub(crate) fn end_direct_stores_to(&self, host: usize) {
        for region in self.mem.iter() {
            let offset = host.wrapping_sub(region.as_ptr() as usize);
            if offset < region.len() as usize {
                let address = region.start_addr().0 + offset as u64;
                self.monitor.end_direct_stores_to(address);
                return;
            }
        }
    }
}
