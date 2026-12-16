//! Single-thread software-managed JTLB. V69 PRM pp.318–319,344–345.
//! The sim configuration has 128 entries. Its index wrap and physical
//! page descriptor follow Qualcomm hex_mmu.c and hexagon_tlb.c.
mod translation;
use super::{Hardware, SYSCFG};
use crate::isa::hexagon::decode::TlbCommand;
use serde::{Deserialize, Serialize};

const VALID: u64 = 1 << 63;
const GLOBAL: u64 = 1 << 62;
const MISS: u32 = 0x8000_0000;
const MULTIPLE: u32 = u32::MAX;
const VPN: u32 = 0x000f_ffff;
pub(super) const TLB_LOCK: u32 = 1 << 11;
const K0_LOCK: u32 = 1 << 12;
pub(super) const LOCK_MASK: u32 = TLB_LOCK | K0_LOCK;
pub(super) const COUNT: u32 = 128;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Tlb {
    banks: [[u64; 32]; 4],
}

/// No partially executed command can change the TLB or the lock bits.
/// Only the GPR result is visible to the native continuation.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Change {
    Write { slot: u8, value: u64 },
    Invalidate { asid: u8 },
    Lock { mask: u32, acquire: bool },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Reply {
    pub value: u64,
    pub change: Option<Change>,
}

fn asid(key: u32) -> u8 {
    ((key >> 20) & 0x7f) as u8
}

fn slot(index: u32) -> u8 {
    (index & (COUNT - 1)) as u8
}

#[derive(Clone, Copy)]
struct Entry(u64);
impl Entry {
    fn valid(self) -> bool {
        self.0 & VALID != 0
    }
    fn global(self) -> bool {
        self.0 & GLOBAL != 0
    }
    fn key(self) -> u32 {
        (self.0 >> 32) as u32
    }
    fn asid(self) -> u8 {
        asid(self.key())
    }

    // One PPD marker bit per factor of four, starting at 4 KiB.
    // The overlap instructions leave PPD[5:0]==0 undefined. Follow
    // the simulator for those inputs, including a zero PPD (4 KiB).
    fn page_shift(self) -> u32 {
        let ppd = self.0 & 0x00ff_ffff;
        let ordinal = if ppd == 0 {
            0
        } else {
            ppd.trailing_zeros().min(12)
        };
        12 + ordinal * 2
    }

    fn accepts(self, key: u32) -> bool {
        self.valid() && (self.global() || self.asid() == asid(key))
    }

    fn contains(self, key: u32, shift: u32) -> bool {
        // Both page origins are aligned down to the larger page.
        // Compare page numbers without forming an overflowing end VA.
        ((self.key() ^ key) & VPN) >> (shift - 12) == 0
    }

    fn matches(self, key: u32) -> bool {
        self.accepts(key) && self.contains(key, self.page_shift())
    }

    fn overlaps(self, candidate: Self) -> bool {
        // Only a resident's V and G matter. Candidate V is forced to 1,
        // G to 0 for comparison. CTLBW stores the original bits.
        self.accepts(candidate.key())
            && self.contains(
                candidate.key(),
                self.page_shift().max(candidate.page_shift()),
            )
    }
}

impl Tlb {
    fn cell(&mut self, slot: u8) -> &mut u64 {
        &mut self.banks[usize::from(slot >> 5)][usize::from(slot & 31)]
    }

    fn read(&self, index: u32) -> u64 {
        let slot = slot(index);
        self.banks[usize::from(slot >> 5)][usize::from(slot & 31)]
    }

    fn entries(&self) -> impl Iterator<Item = Entry> + '_ {
        self.banks.iter().flatten().copied().map(Entry)
    }

    fn probe(&self, key: u32) -> u32 {
        self.entries()
            .position(|e| e.matches(key))
            .map_or(MISS, |n| n as u32)
    }

    fn overlap(&self, value: u64) -> u32 {
        let mut hits = self
            .entries()
            .enumerate()
            .filter(|(_, e)| e.overlaps(Entry(value)));
        let Some((index, _)) = hits.next() else {
            return MISS;
        };
        if hits.next().is_some() {
            MULTIPLE
        } else {
            index as u32
        }
    }
}

impl Hardware {
    /// Read back an entry using the same wrap as TLBR.
    pub fn tlb_entry(&self, index: u32) -> u64 {
        self.system.tlb.read(index)
    }

    pub(crate) fn lock_busy(&self, command: TlbCommand) -> bool {
        let mask = match command {
            TlbCommand::AcquireTlb => TLB_LOCK,
            TlbCommand::AcquireK0 => K0_LOCK,
            _ => return false,
        };
        self.get(SYSCFG) & mask != 0
    }

    pub(crate) fn request_tlb(&self, command: TlbCommand, arg: u32, entry: u64) -> Reply {
        use TlbCommand::*;
        let mut value = 0;
        let change = match command {
            Read => {
                value = self.system.tlb.read(arg);
                None
            }
            Probe => {
                value = u64::from(self.system.tlb.probe(arg));
                None
            }
            Write => Some(Change::Write {
                slot: slot(arg),
                value: entry,
            }),
            InvalidateAsid => Some(Change::Invalidate { asid: asid(arg) }),
            ConditionalWrite | Overlap => {
                let found = self.system.tlb.overlap(entry);
                value = u64::from(found);
                (command == ConditionalWrite && found == MISS).then_some(Change::Write {
                    slot: slot(arg),
                    value: entry,
                })
            }
            AcquireTlb | ReleaseTlb | AcquireK0 | ReleaseK0 => Some(Change::Lock {
                mask: if matches!(command, AcquireTlb | ReleaseTlb) {
                    TLB_LOCK
                } else {
                    K0_LOCK
                },
                acquire: matches!(command, AcquireTlb | AcquireK0),
            }),
        };
        Reply { value, change }
    }

    pub(crate) fn publish_tlb(&mut self, change: Change) {
        match change {
            Change::Write { slot, value } => *self.system.tlb.cell(slot) = value,
            Change::Invalidate { asid } => {
                for raw in self.system.tlb.banks.iter_mut().flatten() {
                    let entry = Entry(*raw);
                    if !entry.global() && entry.asid() == asid {
                        *raw &= !VALID;
                    }
                }
            }
            Change::Lock { mask, acquire } => {
                let config = self.get(SYSCFG);
                self.set(
                    SYSCFG,
                    if acquire {
                        config | mask
                    } else {
                        config & !mask
                    },
                );
            }
        }
    }
}
