// =============================================================================
// LCD controller (register file + framebuffer base)
// =============================================================================

/// S5L8900 LCD controller. Mostly a register file; the window-1 framebuffer
/// base (`0x60`) points at the BGRA framebuffer the display scans out.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct S5lLcd {
    #[serde(
        serialize_with = "crate::checkpoint::checkpoint_serde::serialize_array",
        deserialize_with = "crate::checkpoint::checkpoint_serde::array::<u32, _, 1024>"
    )]
    pub(super) regs: [u32; 0x400],
    /// Periodic vsync/refresh interrupt level (raised by `tick`).
    pub(super) irq: bool,
    pub(super) tick_acc: u64,
}

impl S5lLcd {
    pub fn new() -> Self {
        S5lLcd {
            regs: [0; 0x400],
            irq: false,
            tick_acc: 0,
        }
    }

    /// Ticks between two vsync IRQs.
    const REFRESH_TICKS: u64 = 200_000;

    /// Advance the refresh timer; raise the vsync IRQ roughly periodically.
    /// Returns true when this call raised a fresh IRQ level.
    pub fn tick(&mut self, n: u64) -> bool {
        if self.irq {
            return false;
        }
        self.tick_acc = self.tick_acc.wrapping_add(n);
        if self.tick_acc >= Self::REFRESH_TICKS {
            self.tick_acc = 0;
            self.irq = true;
            return true;
        }
        false
    }

    /// The largest number of ticks that does not raise the vsync IRQ. A
    /// pending IRQ stops the refresh timer.
    pub fn ticks_before_refresh(&self) -> u64 {
        if self.irq {
            return u64::MAX;
        }
        Self::REFRESH_TICKS.saturating_sub(self.tick_acc.saturating_add(1))
    }

    pub fn irq_pending(&self) -> bool {
        self.irq
    }

    pub fn framebuffer_base(&self) -> u32 {
        self.regs[0x60 >> 2]
    }

    pub fn read(&self, offset: u32) -> u32 {
        let idx = (offset >> 2) as usize;
        self.regs.get(idx).copied().unwrap_or(0)
    }

    pub fn write(&mut self, offset: u32, value: u32) {
        let idx = (offset >> 2) as usize;
        if idx < self.regs.len() {
            self.regs[idx] = value;
        }
        // Writing the interrupt-ack register (0x18) lowers the vsync IRQ.
        if offset == 0x18 {
            self.irq = false;
        }
    }
}

impl Default for S5lLcd {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::S5lLcd;

    #[test]
    fn the_refresh_bound_ends_one_tick_before_the_interrupt() {
        for ticks in [0, 1, 199_998, 199_999] {
            let mut lcd = S5lLcd::new();
            assert!(!lcd.tick(ticks));
            let quiet = lcd.ticks_before_refresh();
            assert_eq!(quiet, 199_999 - ticks);
            assert!(!lcd.clone().tick(quiet));
            assert!(lcd.tick(quiet + 1));
            assert_eq!(lcd.ticks_before_refresh(), u64::MAX);
        }
    }
}
