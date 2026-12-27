//! QCT QTimer on the Hexagon Monitor board. QEMU 20c0565,
//! hw/timer/qct-qtimer.c and hw/hexagon/hex-subsys.c.
use super::TimerRate;
use serde::{Deserialize, Serialize};

pub(super) const MASK: u64 = (1 << 56) - 1;
const HALF: u64 = 1 << 55;
const VERSION: u32 = 0x2002_0000;
// One issue takes three cycles at the model's 600 MHz processor rate.
// A 19.2 MHz reference therefore advances by 12/125 tick per packet.
const PACKETS_PER_SECOND: u64 = 600_000_000 / 3;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Frame {
    access: u32,
    pl0_access: u32,
    compare: u64,
    control: u32,
    status: bool,
}

impl Default for Frame {
    fn default() -> Self {
        Self {
            access: 0x3f,
            pl0_access: 0,
            compare: 0,
            control: 0,
            status: false,
        }
    }
}

impl Frame {
    fn can_access(&self, reg: u32, write: bool) -> bool {
        match reg {
            0 | 4 => !write && self.access & 1 != 0,
            0x10 => !write && self.access & 4 != 0,
            0x14 => true,
            0x20 | 0x24 | 0x28 | 0x2c => self.access & 32 != 0,
            0xfd0 => !write,
            _ => false,
        }
    }

    fn read(&self, reg: u32, now: u64) -> u32 {
        match reg {
            0 => now as u32,
            4 => (now >> 32) as u32,
            0x14 => self.pl0_access,
            0x20 => self.compare as u32,
            0x24 => (self.compare >> 32) as u32,
            0x28 => self.compare.wrapping_sub(now) as u32,
            0x2c => self.control | (u32::from(self.status) << 2),
            0xfd0 => VERSION,
            _ => 0,
        }
    }

    fn write(&mut self, reg: u32, value: u32, now: u64) {
        match reg {
            0x14 => self.pl0_access = value,
            0x20 => self.compare = (self.compare & !0xffff_ffff) | u64::from(value),
            0x24 => self.compare = (self.compare & 0xffff_ffff) | ((u64::from(value) << 32) & MASK),
            0x28 => self.compare = now.wrapping_add_signed(i64::from(value as i32)) & MASK,
            0x2c => self.control = value & !4,
            _ => return,
        }
        if matches!(reg, 0x20 | 0x24 | 0x28) {
            self.status = false;
        }
        self.poll(now);
    }

    fn poll(&mut self, now: u64) {
        // The hardware comparison subtracts modulo 2^56 and tests the
        // sign of the 56-bit result, including across counter wrap.
        if self.control & 1 != 0 && (now.wrapping_sub(self.compare) & MASK) < HALF {
            self.status = true;
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Timer {
    frequency: u32,
    secure: u8,
    phase: u32,
    frames: [Frame; 3],
}

impl Default for Timer {
    fn default() -> Self {
        Self {
            frequency: 19_200_000,
            secure: 7,
            phase: 0,
            frames: Default::default(),
        }
    }
}

impl Timer {
    pub(super) fn valid(&self) -> bool {
        self.frequency != 0
            && u64::from(self.phase) < PACKETS_PER_SECOND
            && self
                .frames
                .iter()
                .all(|f| f.compare <= MASK && f.control & 4 == 0)
    }

    pub(super) fn reseed(&mut self) {
        self.phase = 0;
    }

    pub(super) fn access_read(&self, reg: u32) -> u32 {
        match reg {
            0 => self.frequency,
            4 => self.secure.into(),
            8 => 0x111, // three implemented frames, one view each
            0x40 | 0x44 | 0x48 => self.frames[((reg - 0x40) / 4) as usize].access,
            0xfd0 => VERSION,
            _ => 0,
        }
    }

    pub(super) fn access_write(&mut self, reg: u32, value: u32) {
        match reg {
            0 if value != 0 => self.frequency = value,
            4 if value <= 255 => self.secure = value as u8,
            0x40 | 0x44 | 0x48 => self.frames[((reg - 0x40) / 4) as usize].access = value,
            _ => {}
        }
    }

    pub(super) fn allowed(&self, offset: u32, write: bool) -> bool {
        self.frames[(offset >> 12) as usize].can_access(offset & 0xfff, write)
    }

    pub(super) fn read(&self, offset: u32, now: u64) -> u32 {
        if offset & 0xfff == 0x10 {
            self.frequency
        } else {
            self.frames[(offset >> 12) as usize].read(offset & 0xfff, now)
        }
    }

    pub(super) fn write(&mut self, offset: u32, value: u32, now: u64) {
        self.frames[(offset >> 12) as usize].write(offset & 0xfff, value, now);
    }

    pub(super) fn outputs(&self) -> [bool; 3] {
        self.frames
            .each_ref()
            .map(|f| f.control & 3 == 1 && f.status)
    }

    pub(super) fn advance(&mut self, now: u64, packets: u128) -> u64 {
        // A sleeping processor may wait up to 2^55 reference ticks at
        // a programmed 1 Hz rate. Keep this product wider than 64 bits.
        let total = u128::from(self.phase) + packets * u128::from(self.frequency);
        let divisor = u128::from(PACKETS_PER_SECOND);
        self.phase = (total % divisor) as u32;
        let next = now.wrapping_add((total / divisor) as u64) & MASK;
        for f in &mut self.frames {
            f.poll(next);
        }
        next
    }

    pub(super) fn rate(&self) -> TimerRate {
        TimerRate {
            rate: self.frequency,
            phase: self.phase,
            period: PACKETS_PER_SECOND as u32,
            mask: MASK,
        }
    }

    pub(super) fn wake_after(&self, now: u64, enabled: impl Fn(usize) -> bool) -> Option<u128> {
        self.frames
            .iter()
            .enumerate()
            .filter_map(|(i, f)| {
                if f.control & 3 != 1 || f.status || !enabled(i) {
                    return None;
                }
                let ticks = f.compare.wrapping_sub(now) & MASK;
                if ticks == 0 || ticks > HALF {
                    return Some(1);
                }
                let units =
                    u128::from(ticks) * u128::from(PACKETS_PER_SECOND) - u128::from(self.phase);
                Some(units.div_ceil(u128::from(self.frequency)))
            })
            .min()
    }
}
