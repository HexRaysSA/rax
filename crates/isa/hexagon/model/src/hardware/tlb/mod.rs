//! Software-managed JTLB shared by all processor threads. V69 PRM pp.318–319,344–345.
//! The sim configuration has 128 entries. Its index wrap and physical
//! page descriptor follow Qualcomm hex_mmu.c and hexagon_tlb.c.
mod keys;
mod translation;
use super::{Hardware, version::Version};
use crate::decode::TlbCommand;
use keys::Keys;
use serde::{Deserialize, Serialize};
use std::ops::RangeInclusive;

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
#[serde(from = "Banks")]
pub(super) struct Tlb {
    banks: [[u64; 32]; 4],
    #[serde(skip)]
    pub(super) version: Version,
    /// Follows from the entries.
    #[serde(skip)]
    keys: Keys,
}

/// What a checkpoint has of the translation buffer.
#[derive(Deserialize)]
#[serde(rename = "Tlb")]
struct Banks {
    banks: [[u64; 32]; 4],
}

impl From<Banks> for Tlb {
    fn from(Banks { banks }: Banks) -> Self {
        Self {
            banks,
            version: Version::next(),
            keys: Keys::new(banks.iter().flatten().copied().map(Entry)),
        }
    }
}

/// The entries at the time when something was derived from translations.
#[derive(Clone, Debug, Default)]
pub struct KnownEntries([[u64; 32]; 4]);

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

    /// Bits of a key that have to equal the ones of this entry. None if it
    /// translates nothing.
    fn compared(self) -> Option<u32> {
        let pages = VPN >> (self.page_shift() - 12) << (self.page_shift() - 12);
        let space = if self.global() { 0 } else { 0x7f << 20 };
        self.valid().then_some(space | pages)
    }

    /// First and last address of its page.
    fn addresses(self) -> RangeInclusive<u32> {
        let offset = u32::MAX >> (32 - self.page_shift());
        let first = (self.key() & VPN) << 12 & !offset;
        first..=first | offset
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
        self.keys.set(slot.into(), Entry(value));
        self.version = Version::next();
    }

    fn invalidate(&mut self, asid: u8) {
        for (index, raw) in self.banks.iter_mut().flatten().enumerate() {
            let entry = Entry(*raw);
            if !entry.global() && entry.asid() == asid {
                *raw &= !VALID;
                self.keys.set(index, Entry(*raw));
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

    /// Entries that translate the page of the key.
    fn matching(&self, key: u32) -> impl Iterator<Item = Entry> + '_ {
        let entries = self.banks.as_flattened();
        self.keys.matching(key).map(|index| Entry(entries[index]))
    }

    fn probe(&self, key: u32) -> u32 {
        let first = self.keys.matching(key).next();
        first.map_or(MISS, |index| index as u32)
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

    /// Bring a copy of the entries up to date. `changed` gets the pages whose
    /// translation in the address space `asid` can differ from the one that
    /// the old entries gave. All other addresses translate as before, or miss
    /// as before.
    pub fn update_known_entries(
        &self,
        known: &mut KnownEntries,
        asid: u8,
        mut changed: impl FnMut(RangeInclusive<u32>),
    ) {
        let entries = self.system.tlb.banks.as_flattened();
        for (old, &new) in known.0.as_flattened_mut().iter_mut().zip(entries) {
            if *old == new {
                continue;
            }
            let key = u32::from(asid) << 20;
            for entry in [std::mem::replace(old, new), new].map(Entry) {
                if entry.accepts(key) {
                    changed(entry.addresses());
                }
            }
        }
    }

    pub fn publish_tlb(&mut self, change: Change) {
        match change {
            Change::Write { slot, value } => self.system.tlb.write(slot, value),
            Change::Invalidate { asid } => self.system.tlb.invalidate(asid),
            Change::Lock { mask, acquire } => self.publish_lock(mask, acquire),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::HexagonCore;
    use rax_core::guest::HexagonIsa;

    const VALID_ENTRY: u64 = VALID | 0xf7 << 24;

    /// An entry for 4 KiB, or 4 KiB times a power of four.
    fn entry(page: u64, power: u32, asid: u64) -> u64 {
        VALID_ENTRY | asid << 52 | page << 32 | 1 << power
    }

    /// The entries that translate a page, by the definition of their fields.
    fn searched(tlb: &Tlb, key: u32) -> Vec<usize> {
        let is_match = |(index, entry): (usize, Entry)| {
            let page = entry.contains(key, entry.page_shift());
            (entry.accepts(key) && page).then_some(index)
        };
        tlb.entries().enumerate().filter_map(is_match).collect()
    }

    #[test]
    fn the_search_finds_every_entry_of_a_page_in_order() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut tlb = Tlb::default();
        assert_eq!(tlb.probe(0), MISS);
        let mut found = [0; 3];
        for turn in 0..4000 {
            // Few pages and address spaces, so that several entries match.
            // Others have no marker of their size, or are not valid.
            let raw = random();
            let markers = [raw & 0x3ff, 1 << (raw % 10), 1, 0][(raw >> 12) as usize & 3];
            let key = (raw >> 20 & 3) << 52 | (raw >> 24 & 0xf_0033) << 32;
            let value = raw & 0xc000_0000_ff00_0000 | key | markers;
            tlb.write((raw >> 56) as u8 & 127, value);
            if turn % 500 == 499 {
                tlb.invalidate((raw >> 20 & 3) as u8);
            }
            // A guest can set the other bits of the operand of TLBP.
            let key = random() as u32 & 0xf83f_0033;
            let expected = searched(&tlb, key);
            assert_eq!(tlb.keys.matching(key).collect::<Vec<_>>(), expected);
            let first = expected.first().map_or(MISS, |&index| index as u32);
            assert_eq!(tlb.probe(key), first);
            found[expected.len().min(2)] += 1;
        }
        assert!(found.iter().all(|&count| count > 100), "{found:?}");
        let banks = tlb.banks;
        assert_eq!(Tlb::from(Banks { banks }).keys, tlb.keys);
    }

    #[test]
    fn a_copy_of_the_entries_reports_the_pages_of_every_change() {
        let core = HexagonCore::new(HexagonIsa::V68, 1).unwrap();
        let mut hw = core.hardware(0).unwrap();
        let mut known = KnownEntries::default();
        let mut write = |slot, value, asid| {
            hw.publish_tlb(Change::Write { slot, value });
            let mut pages = Vec::new();
            hw.update_known_entries(&mut known, asid, |addresses| pages.push(addresses));
            pages
        };
        let page = 0x1234_5000..=0x1234_5fff;
        assert_eq!(write(7, entry(0x1_2345, 0, 3), 3), [page.clone()]);
        // The same entry again, and one that keeps the page.
        assert!(write(7, entry(0x1_2345, 0, 3), 3).is_empty());
        let read_only = entry(0x1_2345, 0, 3) & !(1 << 30);
        assert_eq!(write(7, read_only, 3), [page.clone(), page.clone()]);
        // A larger page in its place. Its address is rounded down.
        let large = 0x1000_0000..=0x1fff_ffff;
        assert_eq!(write(7, entry(0x1_2345, 8, 3), 3), [page, large.clone()]);
        // Entries of other address spaces do not matter, unless they are
        // global or replace one of this address space.
        assert!(write(127, entry(0x2_0000, 0, 5), 3).is_empty());
        let global = GLOBAL | entry(0xf_ffff, 0, 5);
        assert_eq!(write(127, global, 3), [0xffff_f000..=u32::MAX]);
        assert_eq!(write(7, entry(0x1_2345, 0, 5), 3), [large]);
        let largest = 0x4000_0000..=0x7fff_ffff;
        assert_eq!(write(0, entry(0x4_0000, 9, 3), 3), [largest.clone()]);

        // An invalidated address space only loses its own entries.
        hw.publish_tlb(Change::Invalidate { asid: 3 });
        let mut pages = Vec::new();
        hw.update_known_entries(&mut known, 3, |addresses| pages.push(addresses));
        assert_eq!(pages, [largest]);
        for (index, &entry) in (0..).zip(known.0.as_flattened()) {
            assert_eq!(entry, hw.tlb_entry(index));
        }
    }
}
