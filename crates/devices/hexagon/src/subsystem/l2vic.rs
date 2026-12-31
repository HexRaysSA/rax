//! Hexagon V66G/V68N second-level interrupt controller. The routing
//! fields are packed by quarter of a 32-source word, then by source.
//! QEMU 20c0565, hw/intc/hex-l2vic.c.
use serde::{Deserialize, Serialize};

const WORDS: usize = 32;
type Bitmap = [u32; WORDS];

#[derive(Default, Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Controller {
    enable: Bitmap,
    edge: Bitmap,
    pending: Bitmap,
    route: [Bitmap; 4],
    // The entire controller has one active request. VID retains the
    // last delivered vector in each group after acknowledgement.
    active: Option<u16>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Signal {
    pub group: u8,
    pub irq: u16,
}

fn bit(irq: u16) -> (usize, u32) {
    (usize::from(irq >> 5), 1 << (irq & 31))
}

impl Controller {
    pub(super) fn valid(&self) -> bool {
        self.active.is_none_or(|irq| usize::from(irq) < WORDS * 32)
    }

    fn group(&self, irq: u16) -> u8 {
        let routes = self.route[usize::from(irq >> 3 & 3)][usize::from(irq >> 5)];
        let field = (routes >> (4 * (irq & 7))) as u8 & 15;
        if (8..12).contains(&field) {
            field & 3
        } else {
            0
        }
    }

    pub(super) fn can_signal(&self, irq: u16, lines: u32) -> bool {
        let (word, mask) = bit(irq);
        self.active.is_none()
            && self.enable[word] & mask != 0
            && lines & (4 << self.group(irq)) != 0
    }

    pub(super) fn signal(&mut self, irq: u16, high: bool) {
        let (word, mask) = bit(irq);
        if high {
            self.pending[word] |= mask;
        } else if self.edge[word] & mask == 0 {
            self.pending[word] &= !mask;
        }
    }

    /// The first word with enabled requests, and these requests.
    fn ready(&self) -> Option<(usize, u32)> {
        self.enable
            .iter()
            .zip(&self.pending)
            .map(|(enable, pending)| enable & pending)
            .enumerate()
            .find(|&(_, ready)| ready != 0)
    }

    /// Lines whose acknowledgement signals another request at once.
    pub(super) fn successor_lines(&self) -> u32 {
        match self.active {
            Some(active) if self.ready().is_some() => 4 << self.group(active),
            _ => 0,
        }
    }

    pub(super) fn next(&mut self) -> Option<Signal> {
        if self.active.is_some() {
            return None;
        }
        let (word, ready) = self.ready()?;
        let irq = (word * 32) as u16 + ready.trailing_zeros() as u16;
        let mask = 1 << (irq & 31);
        self.pending[word] &= !mask;
        self.enable[word] &= !(self.edge[word] & mask);
        self.active = Some(irq);
        Some(Signal {
            irq,
            group: self.group(irq),
        })
    }

    pub(super) fn acknowledge(&mut self, cleared: u32) -> Option<Signal> {
        let active = self.active?;
        if cleared & (4 << self.group(active)) == 0 {
            return None;
        }
        self.active = None;
        self.next()
    }

    pub(super) fn read(&self, offset: u32, vid: [u32; 2]) -> u32 {
        let word = (offset as usize >> 2) & 31;
        match offset {
            0..=0xc => (vid[word / 2] >> (16 * (word & 1))) & 0x3ff,
            0x100..=0x17f => self.enable[word],
            0x280..=0x2ff => self.edge[word],
            0x380..=0x3ff => self
                .active
                .map(bit)
                .filter(|&(slot, _)| slot == word)
                .map_or(0, |(_, mask)| mask),
            0x500..=0x57f => self.pending[word],
            0x600..=0x7ff => self.route[((offset - 0x600) >> 7) as usize][word],
            _ => 0,
        }
    }

    pub(super) fn write(&mut self, offset: u32, value: u32) -> Option<Signal> {
        let word = (offset as usize >> 2) & 31;
        match offset {
            0x100..=0x17f => self.enable[word] = value,
            0x180..=0x1ff => self.enable[word] &= !value,
            0x200..=0x27f => self.enable[word] |= value,
            0x280..=0x2ff => self.edge[word] = value,
            0x400..=0x47f => {
                if self.active.is_some_and(|irq| {
                    let (slot, mask) = bit(irq);
                    slot == word && value & mask != 0
                }) {
                    self.active = None;
                }
            }
            0x480..=0x4ff => self.pending[word] |= value & self.edge[word],
            0x500..=0x57f => self.pending[word] = value,
            0x600..=0x7ff => self.route[((offset - 0x600) >> 7) as usize][word] = value,
            _ => return None,
        }
        self.next()
    }

    pub(super) fn fast(&mut self, value: u32) -> Option<Signal> {
        let (word, mask) = bit((value & 0x3ff) as u16);
        let base = match value >> 16 & 3 {
            0 => 0x200,
            1 => 0x180,
            2 => 0x480,
            _ => return None,
        };
        self.write(base + word as u32 * 4, mask)
    }
}
