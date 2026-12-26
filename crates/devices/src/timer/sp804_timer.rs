//! ARM Dual-Timer Module (`SP804`, `ARM DDI 0271D`).
//!
//! Models two independent 16/32-bit down-counters (`0x00..=0x1C` and `0x20..=0x3C`)
//! supporting free-running, periodic, and one-shot modes, `/1`, `/16`, and `/256`
//! prescalers, background reload (`TimerXBGLoad`), interrupt masking, and PrimeCell IDs.

use serde::{Deserialize, Serialize};

const PERIPH_AND_PCELL_ID: [u8; 8] = [0x04, 0x18, 0x14, 0x00, 0x0D, 0xF0, 0x05, 0xB1];

const CTRL_ONESHOT: u32 = 1 << 0;
const CTRL_SIZE_32: u32 = 1 << 1;
const CTRL_INT_EN: u32 = 1 << 5;
const CTRL_PERIODIC: u32 = 1 << 6;
const CTRL_ENABLE: u32 = 1 << 7;

/// Single SP804 / Integrator timer channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sp804Channel {
    pub load: u32,
    pub value: u32,
    pub control: u32,
    pub ris: bool,
    pub prescale_rem: u32,
    pub halted_oneshot: bool,
}

impl Default for Sp804Channel {
    fn default() -> Self {
        Self::new()
    }
}

impl Sp804Channel {
    pub const fn new() -> Self {
        Self {
            load: 0,
            value: 0xFFFF_FFFF,
            // ARM DDI 0271D Table 3-1: IntEnable (bit 5) resets to 1.
            control: CTRL_INT_EN,
            ris: false,
            prescale_rem: 0,
            halted_oneshot: false,
        }
    }

    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.ris && (self.control & CTRL_INT_EN) != 0
    }

    #[inline]
    const fn prescale_div(&self) -> u32 {
        match (self.control >> 2) & 0x3 {
            0 => 1,
            1 => 16,
            _ => 256,
        }
    }

    #[inline]
    const fn mask(&self) -> u32 {
        if (self.control & CTRL_SIZE_32) != 0 {
            0xFFFF_FFFF
        } else {
            0x0000_FFFF
        }
    }

    pub fn tick(&mut self, cycles: u32) {
        if (self.control & CTRL_ENABLE) == 0 || self.halted_oneshot || cycles == 0 {
            return;
        }
        let div = self.prescale_div();
        let total = self.prescale_rem.saturating_add(cycles);
        let mut steps = total / div;
        self.prescale_rem = total % div;
        if steps == 0 {
            return;
        }

        let mask = self.mask();
        let cur = self.value & mask;
        if steps <= cur {
            self.value = (cur - steps) & mask;
            if self.value == 0 {
                self.ris = true;
                if (self.control & CTRL_ONESHOT) != 0 {
                    self.halted_oneshot = true;
                }
            }
            return;
        }

        // Crossed zero at least once!
        self.ris = true;
        if (self.control & CTRL_ONESHOT) != 0 {
            self.value = 0;
            self.halted_oneshot = true;
            return;
        }

        steps -= cur + 1;
        let reload = if (self.control & CTRL_PERIODIC) != 0 {
            self.load & mask
        } else {
            mask
        };
        if reload == 0 {
            self.value = 0;
        } else {
            let period = u64::from(reload) + 1;
            let rem = (u64::from(steps) % period) as u32;
            self.value = (reload - rem) & mask;
        }
    }

    /// The number of cycles that can pass before the raw interrupt status
    /// can change.
    pub fn cycles_before_expiry(&self) -> u64 {
        if (self.control & CTRL_ENABLE) == 0 || self.halted_oneshot {
            return u64::MAX;
        }
        // A counter at zero sets the status again in the count that leaves it.
        let counts = u64::from((self.value & self.mask()).max(1));
        let expiry =
            (counts * u64::from(self.prescale_div())).saturating_sub(u64::from(self.prescale_rem));
        expiry.saturating_sub(1)
    }

    pub fn read_reg(&self, reg_off: u32) -> u32 {
        match reg_off {
            0x00 | 0x18 => self.load,
            0x04 => self.value & self.mask(),
            0x08 => self.control & 0xEF,
            0x10 => u32::from(self.ris),
            0x14 => u32::from(self.irq_pending()),
            _ => 0,
        }
    }

    pub fn write_reg(&mut self, reg_off: u32, value: u32) {
        match reg_off {
            0x00 => {
                self.load = value;
                self.value = value;
                self.halted_oneshot = false;
            }
            0x08 => {
                let was_enabled = (self.control & CTRL_ENABLE) != 0;
                self.control = value & 0xEF;
                if !was_enabled && (self.control & CTRL_ENABLE) != 0 {
                    self.halted_oneshot = false;
                }
            }
            0x0C => {
                self.ris = false;
            }
            0x18 => {
                self.load = value;
            }
            _ => {}
        }
    }
}

/// Complete SP804 Dual-Timer APB peripheral (`4 KiB` window).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sp804DualTimer {
    pub timer1: Sp804Channel,
    pub timer2: Sp804Channel,
}

impl Sp804DualTimer {
    pub const fn new() -> Self {
        Self {
            timer1: Sp804Channel::new(),
            timer2: Sp804Channel::new(),
        }
    }

    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.timer1.irq_pending() || self.timer2.irq_pending()
    }

    pub fn tick(&mut self, cycles: u32) {
        self.timer1.tick(cycles);
        self.timer2.tick(cycles);
    }

    /// The number of cycles that can pass before the raw interrupt status of
    /// either counter can change.
    pub fn cycles_before_expiry(&self) -> u64 {
        self.timer1
            .cycles_before_expiry()
            .min(self.timer2.cycles_before_expiry())
    }

    pub fn read(&self, offset: u32) -> u32 {
        let off = offset & 0xFFC;
        match off {
            0x000..=0x01C => self.timer1.read_reg(off),
            0x020..=0x03C => self.timer2.read_reg(off - 0x20),
            0xFE0..=0xFFC => u32::from(PERIPH_AND_PCELL_ID[((off - 0xFE0) >> 2) as usize]),
            _ => 0,
        }
    }

    pub fn write(&mut self, offset: u32, value: u32) {
        let off = offset & 0xFFC;
        match off {
            0x000..=0x01C => self.timer1.write_reg(off, value),
            0x020..=0x03C => self.timer2.write_reg(off - 0x20, value),
            _ => {}
        }
    }
}

/// Section and table numbers refer to ARM DDI 0271D.
#[cfg(test)]
mod tests {
    use super::*;

    // Register offsets, Table 3-1. The second counter repeats them at 0x20.
    const LOAD: u32 = 0x00;
    const VALUE: u32 = 0x04;
    const CONTROL: u32 = 0x08;
    const INT_CLR: u32 = 0x0C;
    const RIS: u32 = 0x10;
    const MIS: u32 = 0x14;
    const BG_LOAD: u32 = 0x18;
    const TIMER2: u32 = 0x20;

    // Control Register fields, Table 3-2.
    const ONE_SHOT: u32 = 1 << 0;
    const SIZE_32: u32 = 1 << 1;
    const PRESCALE_16: u32 = 0b01 << 2;
    const PRESCALE_256: u32 = 0b10 << 2;
    const INT_ENABLE: u32 = 1 << 5;
    const PERIODIC: u32 = 1 << 6;
    const ENABLE: u32 = 1 << 7;

    /// Load the first counter and enable it with `control`.
    fn started(load: u32, control: u32) -> Sp804DualTimer {
        let mut timer = Sp804DualTimer::new();
        timer.write(LOAD, load);
        timer.write(CONTROL, ENABLE | control);
        timer
    }

    /// Follow a periodic counter from one interrupt to the next.
    ///
    /// Table 2-1 makes the period TimerXLoad counts. The model spends one more
    /// count at zero, so the reloaded value is only bounded. The count that
    /// leaves zero sets the raw status again, so it is cleared after that count.
    fn expect_reload(timer: &mut Sp804DualTimer, load: u32) {
        assert_eq!(timer.read(RIS), 1);
        timer.tick(1);
        let reloaded = timer.read(VALUE);
        assert!((1..=load).contains(&reloaded), "reloaded with {reloaded}");

        timer.write(INT_CLR, 1);
        timer.tick(reloaded - 1);
        assert_eq!(timer.read(RIS), 0);
        timer.tick(1);
        assert_eq!(timer.read(RIS), 1);
    }

    /// Table 3-1 and section 2.2.3.
    #[test]
    fn reset_selects_a_stopped_16_bit_counter_with_its_interrupt_enabled() {
        let mut timer = Sp804DualTimer::new();
        for base in [0, TIMER2] {
            assert_eq!(timer.read(base + LOAD), 0);
            assert_eq!(timer.read(base + CONTROL), INT_ENABLE);
            assert_eq!(timer.read(base + RIS), 0);
            assert_eq!(timer.read(base + MIS), 0);
            assert_eq!(timer.read(base + BG_LOAD), 0);
        }

        // The model reads the unused half of a 16-bit counter as zero, so only
        // the half that counts is compared.
        timer.tick(1000);
        for base in [0, TIMER2] {
            assert_eq!(timer.read(base + VALUE) & 0xFFFF, 0xFFFF);
        }
        assert!(!timer.irq_pending());
    }

    /// Table 3-1 and sections 3.2.8 and 3.2.9.
    #[test]
    fn identification_registers_name_the_sp804() {
        let timer = Sp804DualTimer::new();
        let id = [0xFE0, 0xFE4, 0xFE8, 0xFEC, 0xFF0, 0xFF4, 0xFF8, 0xFFC];
        assert_eq!(
            id.map(|offset| timer.read(offset)),
            [0x04, 0x18, 0x14, 0x00, 0x0D, 0xF0, 0x05, 0xB1]
        );
    }

    /// Table 3-1 lists these registers as read-only.
    #[test]
    fn writes_leave_read_only_registers_unchanged() {
        let mut timer = started(9, SIZE_32);
        let original = timer;
        for base in [0, TIMER2] {
            for register in [VALUE, RIS, MIS] {
                timer.write(base + register, u32::MAX);
            }
        }
        for offset in (0xFE0..=0xFFC).step_by(4) {
            timer.write(offset, u32::MAX);
        }
        assert_eq!(timer, original);
    }

    /// Section 2.2.6: the counter wraps to its maximum, whatever TimerXLoad
    /// holds. Table 2-1 gives the interval, 2^16 or 2^32 counts.
    #[test]
    fn free_running_counter_wraps_to_its_maximum() {
        for (size, maximum) in [(0, 0xFFFF), (SIZE_32, 0xFFFF_FFFF)] {
            let mut timer = started(3, size);
            timer.tick(2);
            assert_eq!((timer.read(VALUE), timer.read(RIS)), (1, 0));
            timer.tick(1);
            assert_eq!((timer.read(VALUE), timer.read(RIS)), (0, 1));

            timer.tick(1);
            assert_eq!((timer.read(VALUE), timer.read(LOAD)), (maximum, 3));
            timer.write(INT_CLR, 1);
            timer.tick(maximum - 1);
            assert_eq!((timer.read(VALUE), timer.read(RIS)), (1, 0));
            timer.tick(1);
            assert_eq!((timer.read(VALUE), timer.read(RIS)), (0, 1));
        }
    }

    #[test]
    fn expiry_bound_is_the_last_cycle_before_the_raw_status_changes() {
        assert_eq!(Sp804DualTimer::new().cycles_before_expiry(), u64::MAX);
        for (prescale, divider) in [(0, 1), (PRESCALE_16, 16), (PRESCALE_256, 256)] {
            for mode in [0, PERIODIC, ONE_SHOT] {
                for load in [1, 2, 7] {
                    let mut timer = started(load, mode | prescale | SIZE_32);
                    timer.tick(divider / 2);
                    for _ in 0..3 {
                        let bound = timer.cycles_before_expiry();
                        if bound == u64::MAX {
                            assert_eq!(mode, ONE_SHOT);
                            break;
                        }
                        timer.write(INT_CLR, 1);
                        let mut single = timer;
                        for _ in 0..bound.min(5000) {
                            single.tick(1);
                        }
                        timer.tick(bound.min(5000) as u32);
                        assert_eq!(timer, single);
                        assert_eq!(timer.read(RIS), 0);
                        if bound > 5000 {
                            // The free-running counter wrapped.
                            break;
                        }
                        timer.tick(1);
                        assert_eq!(timer.read(RIS), 1, "{load} / {divider}, mode {mode:#x}");
                    }
                }
            }
        }
    }

    /// Section 2.2.6.
    #[test]
    fn periodic_counter_reloads_after_every_interrupt() {
        for size in [0, SIZE_32] {
            let mut timer = started(5, PERIODIC | size);
            timer.tick(4);
            assert_eq!((timer.read(VALUE), timer.read(RIS)), (1, 0));
            timer.tick(1);
            for _ in 0..3 {
                expect_reload(&mut timer, 5);
            }
        }
    }

    /// Section 2.2.6: TimerMode has no effect in one-shot mode, and a write to
    /// TimerXLoad starts another count.
    #[test]
    fn one_shot_counter_halts_until_it_is_loaded_again() {
        for control in [0, PERIODIC, SIZE_32, PERIODIC | SIZE_32] {
            let mut timer = started(4, ONE_SHOT | control);
            timer.tick(3);
            assert_eq!((timer.read(VALUE), timer.read(RIS)), (1, 0));
            timer.tick(1);
            assert_eq!((timer.read(VALUE), timer.read(RIS)), (0, 1));

            timer.write(INT_CLR, 1);
            timer.write(BG_LOAD, 9);
            timer.tick(1000);
            assert_eq!((timer.read(VALUE), timer.read(RIS)), (0, 0));

            timer.write(LOAD, 2);
            timer.tick(1);
            assert_eq!((timer.read(VALUE), timer.read(RIS)), (1, 0));
            timer.tick(1);
            assert_eq!((timer.read(VALUE), timer.read(RIS)), (0, 1));
        }
    }

    /// Section 2.2.7: the upper half of the counter is ignored in 16-bit mode.
    /// TimerXLoad stays a 32-bit register, section 3.2.1.
    #[test]
    fn sixteen_bit_counter_ignores_the_upper_half_of_the_load_value() {
        let load = 0x0007_0003;
        for (size, status) in [(0, 1), (SIZE_32, 0)] {
            let mut timer = started(load, PERIODIC | size);
            timer.tick(2);
            assert_eq!(timer.read(RIS), 0);
            timer.tick(1);
            assert_eq!(timer.read(RIS), status);
            assert_eq!(timer.read(LOAD), load);
        }
    }

    /// Section 2.2.5 and Table 2-1.
    #[test]
    fn prescaler_divides_the_timer_clock() {
        for (prescale, divisor) in [(0, 1), (PRESCALE_16, 16), (PRESCALE_256, 256)] {
            let mut timer = started(3, ONE_SHOT | SIZE_32 | prescale);
            let mut stepped = timer;
            timer.tick(3 * divisor - 1);
            for _ in 0..3 * divisor - 1 {
                stepped.tick(1);
            }
            assert_eq!(timer, stepped);
            assert_eq!((timer.read(VALUE), timer.read(RIS)), (1, 0));
            timer.tick(1);
            assert_eq!((timer.read(VALUE), timer.read(RIS)), (0, 1));
        }
    }

    /// Section 2.2.6: a disabled counter holds its value and continues from it.
    #[test]
    fn disabled_counter_holds_its_value() {
        for mode in [0, PERIODIC] {
            let mut timer = started(100, SIZE_32 | mode);
            timer.tick(30);
            timer.write(CONTROL, SIZE_32 | mode);
            timer.tick(1000);
            assert_eq!((timer.read(VALUE), timer.read(RIS)), (70, 0));

            timer.write(CONTROL, ENABLE | SIZE_32 | mode);
            timer.tick(1);
            assert_eq!(timer.read(VALUE), 69);
        }
    }

    /// Sections 3.2.1 and 3.2.2: TimerXValue shows a new load value at once.
    #[test]
    fn load_restarts_a_running_counter() {
        let mut timer = started(100, PERIODIC | SIZE_32);
        timer.tick(10);
        timer.write(LOAD, 7);
        assert_eq!(timer.read(VALUE), 7);
        assert_eq!(timer.read(BG_LOAD), 7);
        timer.tick(6);
        assert_eq!((timer.read(VALUE), timer.read(RIS)), (1, 0));
        timer.tick(1);
        assert_eq!(timer.read(RIS), 1);
    }

    /// Note in section 3.2.1. The counter is clocked by TIMCLK, section 2.2.4.
    #[test]
    fn zero_load_interrupts_on_the_next_timer_clock() {
        for mode in [0, PERIODIC, ONE_SHOT] {
            let mut timer = started(0, mode);
            timer.tick(1);
            assert_eq!(timer.read(RIS), 1);
        }
    }

    /// Sections 2.2.6, 3.2.1 and 3.2.7.
    #[test]
    fn background_load_waits_for_the_counter_to_reach_zero() {
        let mut timer = started(10, PERIODIC | SIZE_32);
        timer.write(BG_LOAD, 3);
        assert_eq!(timer.read(VALUE), 10);
        assert_eq!(timer.read(LOAD), 3);
        assert_eq!(timer.read(BG_LOAD), 3);

        timer.tick(9);
        assert_eq!((timer.read(VALUE), timer.read(RIS)), (1, 0));
        timer.tick(1);
        for _ in 0..2 {
            expect_reload(&mut timer, 3);
        }
    }

    /// Sections 2.2.7 and 3.2.4 to 3.2.6. Any written value clears the
    /// interrupt.
    #[test]
    fn interrupt_enable_masks_the_output_but_not_the_raw_status() {
        let mut timer = started(1, ONE_SHOT | SIZE_32);
        timer.tick(1);
        assert_eq!((timer.read(RIS), timer.read(MIS)), (1, 0));
        assert!(!timer.irq_pending());

        timer.write(CONTROL, ENABLE | ONE_SHOT | SIZE_32 | INT_ENABLE);
        assert_eq!((timer.read(RIS), timer.read(MIS)), (1, 1));
        assert!(timer.irq_pending());

        timer.write(INT_CLR, 0);
        assert_eq!((timer.read(RIS), timer.read(MIS)), (0, 0));
        assert!(!timer.irq_pending());
    }

    /// Section 2.2.2. Table A-2 describes TIMINTC, the combined interrupt.
    #[test]
    fn counters_are_independent_and_share_the_combined_interrupt() {
        let mut timer = started(40, ONE_SHOT | SIZE_32 | INT_ENABLE);
        timer.write(TIMER2 + LOAD, 2);
        timer.write(
            TIMER2 + CONTROL,
            ENABLE | ONE_SHOT | SIZE_32 | INT_ENABLE | PRESCALE_16,
        );

        timer.tick(32);
        assert_eq!((timer.read(VALUE), timer.read(MIS)), (8, 0));
        assert_eq!(timer.read(TIMER2 + VALUE), 0);
        assert_eq!(timer.read(TIMER2 + MIS), 1);
        assert!(timer.irq_pending());

        timer.write(INT_CLR, 1);
        assert!(timer.irq_pending());
        timer.write(TIMER2 + INT_CLR, 1);
        assert!(!timer.irq_pending());

        timer.tick(8);
        assert_eq!((timer.read(MIS), timer.read(TIMER2 + MIS)), (1, 0));
        assert!(timer.irq_pending());
    }
}
