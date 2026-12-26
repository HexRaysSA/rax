//! Instruction-side state shared by vCPU issue and SMIR. Always check
//! translation before consulting a line. A fill precedes instruction
//! admission and survives an exception in the packet it supplied.
use super::{Array, Hardware, IcacheCommand, Layout, VALID, Version};
use crate::hardware::{SSR, SYSCFG};
use crate::memory_access::Target;
use rax_core::error::MemoryAccessKind;

pub struct Fetch {
    pub multiple: bool,
    physical: u64,
    source: Source,
}

enum Source {
    Cached(u32),
    Bypass,
    Fill { key: u16, tag: u32 },
}

pub struct Fill {
    key: u16,
    tag: u32,
    physical: u64,
    words: [u32; 8],
}

/// Result of the translation of a fetch.
#[derive(Clone, Copy)]
struct Place {
    physical: u64,
    global: bool,
    cacheable: bool,
}

enum Lookup<'a> {
    Cached(&'a [u32; 8]),
    Bypass,
    Fill { key: u16, tag: u32 },
}

/// Translation of the fetches from a 4 KiB page. It is valid until a change
/// of the translation buffer, SSR or SYSCFG.
pub struct InstructionPage {
    address: u32,
    place: Place,
}

/// What fetches from a line of 32 bytes find.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstructionLine {
    /// Words in the instruction cache.
    Cached([u32; 8]),
    /// The words at this physical address, which the cache does not hold and
    /// a fetch does not fill.
    Memory(u64),
    /// The next fetch fills the line.
    Absent,
}

impl Fetch {
    /// The callback is restricted to side-effect-free RAM. If a
    /// short backing region cannot supply the entire line, demand
    /// only the selected word and leave the array unchanged.
    pub fn read<E>(
        self,
        big_endian: bool,
        mut read: impl FnMut(u64, &mut [u8]) -> Result<(), E>,
    ) -> Result<(u32, Option<Fill>), E> {
        let decode = if big_endian {
            u32::from_be_bytes
        } else {
            u32::from_le_bytes
        };
        match self.source {
            Source::Cached(word) => return Ok((word, None)),
            Source::Fill { key, tag } => {
                let physical = self.physical & !31;
                let mut bytes = [0; 32];
                if read(physical, &mut bytes).is_ok() {
                    let words = std::array::from_fn(|i| {
                        decode(bytes[4 * i..4 * i + 4].try_into().unwrap())
                    });
                    let word = words[((self.physical >> 2) & 7) as usize];
                    return Ok((
                        word,
                        Some(Fill {
                            key,
                            tag,
                            physical,
                            words,
                        }),
                    ));
                }
            }
            Source::Bypass => {}
        }
        let mut bytes = [0; 4];
        read(self.physical, &mut bytes)?;
        Ok((decode(bytes), None))
    }
}

impl Layout {
    fn virtual_tags(&self) -> bool {
        !matches!(self.0, 0x65..=0x68)
    }

    fn ways(&self) -> u16 {
        match self.0 {
            0x65 | 0x66 | 0x69 => 4,
            _ => 2,
        }
    }

    fn fetch_tag(&self, address: u32, physical: u64, asid: u32, global: bool) -> u32 {
        // V62 and V69 specify VA[31:12], G and ASID. For the opaque
        // layouts the board exposes the physical bits above the set.
        let payload = if self.virtual_tags() {
            (address >> 12) | if global { 1 << 27 } else { asid << 20 }
        } else {
            (physical >> if self.ways() == 4 { 13 } else { 14 }) as u32 & 0x00ff_ffff
        };
        self.tag(payload | 0x4000_0000)
    }
}

impl Array {
    fn origin(&self, key: u16) -> Option<u64> {
        self.origins
            .binary_search_by_key(&key, |row| row.0)
            .ok()
            .map(|pos| self.origins[pos].1)
    }

    pub(super) fn remove_origin(&mut self, key: u16) {
        if let Ok(i) = self.origins.binary_search_by_key(&key, |row| row.0) {
            self.origins.remove(i);
            self.version = Version::next();
        }
    }

    fn set_origin(&mut self, key: u16, physical: u64) {
        match self.origins.binary_search_by_key(&key, |row| row.0) {
            Ok(pos) => self.origins[pos].1 = physical,
            Err(pos) => self.origins.insert(pos, (key, physical)),
        }
        self.version = Version::next();
    }

    pub fn has_demand(&self, revision: u8) -> bool {
        let layout = Layout(revision);
        !self.origins.is_empty()
            || self.lines.iter().any(|line| {
                line.data != [0; 8]
                    && (revision < 0x66
                        || line.key != layout.key(IcacheCommand::WriteData, line.key.into()))
            })
    }

    pub(super) fn valid_origins(&self, layout: &Layout) -> bool {
        self.origins.len() <= self.lines.len()
            && self.origins.windows(2).all(|pair| pair[0].0 < pair[1].0)
            && self.origins.iter().all(|&(key, pa)| {
                pa < (1u64 << 36)
                    && pa & 31 == 0
                    && pa & 0xfe0 == u64::from(key & 0xfe0)
                    && self.get(key).is_some_and(|line| {
                        line.tag & 3 == VALID
                            && if layout.virtual_tags() {
                                // Set bits above the page offset must agree with the VA.
                                let mask = layout.key(IcacheCommand::WriteTag, u32::MAX) & !0xfff;
                                ((line.tag << 8) as u16 ^ key) & mask == 0
                                    && (line.tag >> 31 == 0 || line.tag & 0x7f00_0000 == 0)
                            } else {
                                line.tag == layout.fetch_tag(0, pa, 0, false)
                            }
                    })
            })
    }
}

impl Hardware {
    /// Return the decoded-endian word visible on an instruction cache
    /// hit without filling a line or modifying event state. A lifter may
    /// use this in preference to backing RAM after a code write. None
    /// includes unaligned, untranslated, denied and uncacheable addresses
    /// as well as misses. Execution still checks every fetch.
    pub fn cached_instruction_word(&self, address: u32) -> Option<u32> {
        if address & 3 != 0 || !self.instruction_cache_enabled() {
            return None;
        }
        match self.instruction_fetch(address, address).ok()?.source {
            Source::Cached(word) => Some(word),
            _ => None,
        }
    }

    pub fn instruction_cache_enabled(&self) -> bool {
        self.get(SYSCFG) & 2 != 0
    }

    pub fn instruction_fetch(&self, address: u32, packet_pc: u32) -> Result<Fetch, u8> {
        let (place, multiple, _) = self.instruction_place(address, 4, packet_pc)?;
        let source = match self.instruction_lookup(address, place) {
            Lookup::Cached(words) => Source::Cached(words[((address >> 2) & 7) as usize]),
            Lookup::Bypass => Source::Bypass,
            Lookup::Fill { key, tag } => Source::Fill { key, tag },
        };
        Ok(Fetch {
            multiple,
            physical: place.physical,
            source,
        })
    }

    /// Translate all fetches from a 4 KiB page. None if one of them raises
    /// an exception.
    pub fn instruction_page(&self, address: u32) -> Option<InstructionPage> {
        const BYTES: usize = 4096;
        let address = address & !(BYTES as u32 - 1);
        let (place, multiple, remaining) = self.instruction_place(address, BYTES, address).ok()?;
        (!multiple && remaining >= BYTES).then_some(InstructionPage { address, place })
    }

    /// Source of the instructions in the line of `address`, which is in the
    /// given page.
    pub fn instruction_line(&self, address: u32, page: &InstructionPage) -> InstructionLine {
        debug_assert_eq!(address & !0xfff, page.address);
        let line = address & !31;
        let place = Place {
            physical: page.place.physical + u64::from(line - page.address),
            ..page.place
        };
        match self.instruction_lookup(line, place) {
            Lookup::Cached(words) => InstructionLine::Cached(*words),
            Lookup::Bypass => InstructionLine::Memory(place.physical),
            Lookup::Fill { .. } => InstructionLine::Absent,
        }
    }

    /// Translate a fetch of `bytes`. Also returns whether several entries
    /// match, and the number of bytes with this translation.
    fn instruction_place(
        &self,
        address: u32,
        bytes: usize,
        packet_pc: u32,
    ) -> Result<(Place, bool, usize), u8> {
        let access = MemoryAccessKind::Fetch;
        if self.mmu_enabled() {
            let hit = self.translate(address, access, packet_pc, Target::Ordinary)?;
            let place = Place {
                physical: hit.physical,
                global: hit.global,
                cacheable: matches!(hit.cache, 0 | 1 | 5 | 7),
            };
            Ok((place, hit.multiple, hit.remaining))
        } else {
            let physical = u64::from(address);
            let remaining = self.device_extent(physical, bytes, Target::Ordinary, access)?;
            let place = Place {
                physical,
                global: true,
                cacheable: true,
            };
            Ok((place, false, remaining))
        }
    }

    fn instruction_lookup(&self, address: u32, place: Place) -> Lookup<'_> {
        let Place {
            physical,
            global,
            cacheable,
        } = place;
        if !cacheable || !self.instruction_cache_enabled() {
            return Lookup::Bypass;
        }
        let layout = Layout(self.get(29) as u8);
        let asid = (self.get(SSR) >> 8) & 127;
        let wanted = layout.fetch_tag(address, physical, asid, global);
        let set = layout.key(IcacheCommand::WriteTag, address & !31);
        let mut empty = None;
        let mut victim = None;
        for way in 0..layout.ways() {
            let key = set | way;
            let Some(line) = self.icache.get(key) else {
                empty.get_or_insert(key);
                continue;
            };
            let tag = line.tag;
            if tag & VALID != 0 {
                let matches = if layout.virtual_tags() {
                    ((tag ^ wanted) & 0x00ff_fff0) == 0
                        && (tag >> 31 != 0 || (tag >> 24) & 127 == asid)
                } else {
                    // The exposed tag can omit high PA bits. Never use a
                    // fill from a different physical line on that basis.
                    (tag & !1) == wanted
                        && self
                            .icache
                            .origin(key)
                            .is_none_or(|pa| pa == physical & !31)
                };
                if matches {
                    return Lookup::Cached(&line.data);
                }
            }
            if tag & 1 == 0 {
                if tag & VALID == 0 {
                    empty.get_or_insert(key);
                }
                victim.get_or_insert(key);
            }
        }
        // The board chooses the first unreserved invalid way, then the
        // first unreserved victim. An entirely reserved set bypasses.
        match empty.or(victim) {
            Some(key) => Lookup::Fill { key, tag: wanted },
            None => Lookup::Bypass,
        }
    }

    pub fn publish_fill(&mut self, fill: Fill) {
        self.icache.update(fill.key, |line| {
            line.tag = fill.tag;
            line.data = fill.words;
        });
        self.icache.set_origin(fill.key, fill.physical);
    }
}
