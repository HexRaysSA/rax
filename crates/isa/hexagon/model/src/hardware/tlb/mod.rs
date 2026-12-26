//! Software-managed JTLB shared by all processor threads. V69 PRM pp.318–319,344–345.
//! The sim configuration has 128 entries. Its index wrap and physical
//! page descriptor follow Qualcomm hex_mmu.c and hexagon_tlb.c.
mod translation;
use super::{Hardware, version::Version};
use crate::decode::TlbCommand;
use serde::{Deserialize, Serialize};

const VALID: u64 = 1 << 63;
const GLOBAL: u64 = 1 << 62;
const MISS: u32 = 0x8000_0000;
const MULTIPLE: u32 = u32::MAX;
const VPN: u32 = 0x000f_ffff;
pub(super) const TLB_LOCK: u32 = 1 << 11;
pub(super) const K0_LOCK: u32 = 1 << 12;
pub(super) const LOCK_MASK: u32 = TLB_LOCK | K0_LOCK;
pub(super) const COUNT: u32 = 128;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Tlb {
    banks: [[u64; 32]; 4],
    #[serde(skip, default = "Version::next")]
    pub(super) version: Version,
}

/// No partially executed command can change the TLB or the lock bits.
/// Only the GPR result is visible to the native continuation.
#[derive(Clone, Copy, Debug)]
pub enum Change {
    Write { slot: u8, value: u64 },
    Invalidate { asid: u8 },
    Lock { mask: u32, acquire: bool },
}

#[derive(Clone, Copy, Debug)]
pub struct Reply {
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

    // PPD[9:0] contains one marker bit per factor of four, starting
    // at 4 KiB. Higher bits still contribute to the physical address.
    // Follow the reference simulator for the empty size field.
    fn page_shift(self) -> u32 {
        let markers = self.0 & 0x3ff;
        if markers == 0 {
            return 12;
        }
        12 + 2 * markers.trailing_zeros()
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
    fn write(&mut self, slot: u8, value: u64) {
        self.banks[usize::from(slot >> 5)][usize::from(slot & 31)] = value;
        self.version = Version::next();
    }

    fn invalidate(&mut self, asid: u8) {
        for raw in self.banks.iter_mut().flatten() {
            let entry = Entry(*raw);
            if !entry.global() && entry.asid() == asid {
                *raw &= !VALID;
            }
        }
        self.version = Version::next();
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

    pub fn request_tlb(&self, command: TlbCommand, arg: u32, entry: u64) -> Reply {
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

    pub fn publish_tlb(&mut self, change: Change) {
        match change {
            Change::Write { slot, value } => self.system.tlb.write(slot, value),
            Change::Invalidate { asid } => self.system.tlb.invalidate(asid),
            Change::Lock { mask, acquire } => self.publish_lock(mask, acquire),
        }
    }
}
