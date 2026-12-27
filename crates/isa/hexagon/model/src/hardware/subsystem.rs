//! The V66G/V68N board shares one reference clock and interrupt
//! controller across all hardware threads. The smaller standalone sim
//! has no attached peripherals.
use super::{Hardware, IPEND, MODECTL, ThreadState};
use crate::memory_access::Target;
use rax_core::error::MemoryAccessKind;
use rax_devices_hexagon::subsystem::{self, Signal, TimerRate};

const TIMER_LO: u8 = 56;
const TIMER_HI: u8 = 57;
const VID: u8 = 21;

impl Hardware {
    pub fn timer(&self) -> u64 {
        u64::from(self.get(TIMER_LO)) | (u64::from(self.get(TIMER_HI)) << 32)
    }

    pub fn device_word(&self, physical: u64) -> bool {
        self.devices.is_some() && subsystem::contains(physical)
    }

    /// Check the *translated* device, including aliases in RAM-like TLB
    /// entries. Keep a 36-bit address until after port selection.
    pub fn device_extent(
        &self,
        physical: u64,
        len: usize,
        target: Target,
        access: MemoryAccessKind,
    ) -> Result<usize, u8> {
        if target == Target::InstructionProbe {
            return Ok(len);
        }
        self.check_vtcm_access(physical, target, access)?;
        let Some(devices) = self.devices.as_deref() else {
            return Ok(len);
        };
        let available = subsystem::extent(physical, len);
        if available != 0 {
            return Ok(available);
        }
        if target.vector() {
            return Err(0x26);
        }
        if target != Target::ScalarWord
            || access == MemoryAccessKind::Fetch
            || !devices.allowed(physical, access == MemoryAccessKind::Write)
        {
            return Err(0x01);
        }
        Ok(4)
    }

    pub fn read_device(&self, physical: u64) -> Option<u32> {
        self.devices
            .as_deref()?
            .read(physical, self.timer(), [self.get(VID), self.get(VID + 1)])
    }

    pub fn write_device(&mut self, physical: u64, value: u32) {
        let now = self.timer();
        let signal = self
            .devices
            .as_deref_mut()
            .expect("attached Monitor device")
            .write(physical, value, now);
        self.latch(signal);
    }

    fn latch(&mut self, signal: Option<Signal>) {
        if let Some(Signal { irq, group }) = signal {
            let reg = VID + group / 2;
            let shift = (group & 1) * 16;
            self.set(
                reg,
                (self.get(reg) & !(0x3ff << shift)) | (u32::from(irq) << shift),
            );
            // Group n pulses first-level input n+2 independently of
            // thread-local interrupt masks and the current issue owner.
            self.set(IPEND, self.get(IPEND) | (4 << group));
        }
    }

    pub(super) fn acknowledge(&mut self, cleared: u32) {
        let signal = self
            .devices
            .as_deref_mut()
            .and_then(|d| d.acknowledge(cleared));
        self.latch(signal);
    }

    pub(super) fn advance_timer(&mut self, packets: u128) {
        let now = self.timer();
        let Some(devices) = self.devices.as_deref_mut() else {
            return;
        };
        let (next, signal) = devices.tick(now, packets);
        self.set(TIMER_LO, next as u32);
        self.set(TIMER_HI, (next >> 32) as u32);
        self.latch(signal);
    }

    /// How packets advance UTIMER, or None if nothing does.
    pub fn timer_rate(&self) -> Option<TimerRate> {
        self.devices.as_deref().map(|devices| devices.timer_rate())
    }

    /// Whether UTIMER has bits from the host that its hardware does not have.
    /// The next packet clears them.
    pub(super) fn timer_overflows(&self) -> bool {
        self.timer_rate()
            .is_some_and(|rate| self.timer() & !rate.mask != 0)
    }

    /// Packets until a timer output can raise a line, at least one. The poll
    /// before the packet after them can be the first to take the interrupt.
    pub fn packets_until_timer(&self) -> u64 {
        self.devices
            .as_deref()
            .and_then(|devices| devices.next_output(self.timer()))
            .map_or(u64::MAX, |packets| {
                u64::try_from(packets).unwrap_or(u64::MAX).max(1)
            })
    }

    pub(super) fn poll_wait_timer(&mut self, lines: u32) {
        if self.thread_state() != ThreadState::Waiting || lines == 0 {
            return;
        }
        // An executing peer already drives this clock. When every live
        // thread waits, jump directly to a deadline capable of waking us.
        let mode = self.get(MODECTL);
        if mode & self.thread_mask() & !(mode >> 16) != 0 {
            return;
        }
        if let Some(delta) = self
            .devices
            .as_deref()
            .and_then(|d| d.wake_after(self.timer(), lines))
        {
            self.advance_timer(delta);
        }
    }
}
