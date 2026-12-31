//! Reads guest instructions ahead of execution and detects later changes.

use std::sync::Arc;
use std::sync::atomic::{AtomicU16, AtomicU64, Ordering};

use rax_core::stops::StopRanges;
use rax_model_riscv::decode::decode_with_parcel_fetch;
use rax_model_riscv::{Insn, Memory, RiscVConfig, Trap, cause};

use super::tlb::{MappedPage, PAGE_OFFSET, PAGE_SIZE};
use crate::memory::{Mapped, Sv39};

/// One page that instructions are read from.
#[derive(Clone, Copy)]
struct CodePage {
    virtual_page: u64,
    physical_page: u64,
    /// Size of the page table entry that maps the page.
    size_log2: u32,
    is_global: bool,
    /// Direct view of the page, or null to read through the bus.
    host: *const u8,
}

/// The pages of a reader. Most regions have one or two. They need no allocation,
/// because an exit looks them up while native code runs.
#[derive(Default)]
struct CodePages {
    near: [Option<CodePage>; 2],
    others: Vec<CodePage>,
}

impl CodePages {
    fn push(&mut self, page: CodePage) {
        match self.near.iter_mut().find(|slot| slot.is_none()) {
            Some(slot) => *slot = Some(page),
            None => self.others.push(page),
        }
    }

    fn iter(&self) -> impl Iterator<Item = &CodePage> + Clone {
        self.near.iter().flatten().chain(&self.others)
    }

    fn find(&self, virtual_page: u64) -> Option<CodePage> {
        self.iter()
            .find(|page| page.virtual_page == virtual_page)
            .copied()
    }
}

/// Resolves and reads instruction parcels without architectural effects: no
/// page table update, no fault record and no device access.
pub(super) struct CodeReader<'a> {
    memory: &'a dyn Memory,
    fetch: Option<Sv39>,
    pages: CodePages,
    stops: Option<Arc<StopRanges>>,
}

impl<'a> CodeReader<'a> {
    pub fn new(memory: &'a dyn Memory, fetch: Option<Sv39>) -> Self {
        Self {
            memory,
            fetch,
            pages: CodePages::default(),
            stops: None,
        }
    }

    /// Do not decode the instructions at `stops`.
    pub fn stopping_at(mut self, stops: Arc<StopRanges>) -> Self {
        self.stops = Some(stops);
        self
    }

    fn stops_at(&self, address: u64) -> bool {
        self.stops
            .as_ref()
            .is_some_and(|stops| stops.contains(address))
    }

    /// Physical address of `address`, when its page can hold compiled code.
    pub fn physical(&mut self, address: u64) -> Option<u64> {
        self.page(address)
            .map(|page| page.physical_page | (address & PAGE_OFFSET))
    }

    /// Host address of the page of `address` for watching it, or null.
    pub fn host_page(&mut self, address: u64) -> *const u8 {
        self.page(address)
            .map_or(std::ptr::null(), |page| page.host)
    }

    fn page(&mut self, address: u64) -> Option<CodePage> {
        let virtual_page = address & !PAGE_OFFSET;
        if let Some(page) = self.pages.find(virtual_page) {
            return Some(page);
        }
        // A host pointer bypasses the memory, so it has to admit the page first.
        let mapped = match self.fetch {
            Some(state) => {
                let mapped = state.inspect_accessed(self.memory, virtual_page)?;
                let parcel = mapped.physical | (address & PAGE_OFFSET & !1);
                self.memory
                    .read_translated_fetch(parcel, &mut [0; 2])
                    .ok()?;
                mapped
            }
            None => {
                self.memory.probe_fetch(address & !1).ok()?;
                Mapped::untranslated(virtual_page)
            }
        };
        let physical_page = mapped.physical;
        let host = self
            .memory
            .jit_ram_page_host_ptr(physical_page, false)
            .filter(|host| host.cast::<u16>().is_aligned())
            .map_or(std::ptr::null(), |host| host.cast_const());
        // Stores of other harts to a page without a host address are not
        // reported. Instruction fetch may ignore them until FENCE.I.
        let page = CodePage {
            virtual_page,
            physical_page,
            size_log2: mapped.size_log2,
            is_global: mapped.is_global,
            host,
        };
        self.pages.push(page);
        Some(page)
    }

    /// Every translated page that was resolved.
    pub fn translated_pages(&self) -> impl Iterator<Item = MappedPage> + Clone + '_ {
        let is_translated = self.fetch.is_some();
        self.pages
            .iter()
            .filter(move |_| is_translated)
            .map(|page| MappedPage {
                address: page.virtual_page,
                size_log2: page.size_log2,
                is_global: page.is_global,
            })
    }

    fn parcel(&mut self, address: u64) -> Option<u16> {
        let page = self.page(address)?;
        let offset = address & PAGE_OFFSET;
        if page.host.is_null() {
            let physical = page.physical_page | offset;
            if self.fetch.is_none() {
                return self.memory.probe_fetch(physical).ok();
            }
            let mut bytes = [0; 2];
            self.memory
                .read_translated_fetch(physical, &mut bytes)
                .ok()?;
            return Some(u16::from_le_bytes(bytes));
        }
        // SAFETY: `jit_ram_page_host_ptr` returns a pointer to 4096 bytes that
        // stay valid while the memory is borrowed. `page` checked that it is
        // even, and so is `address`, so the parcel is aligned and inside the
        // page. Other harts can write the page, so the read is atomic.
        let parcel = unsafe {
            AtomicU16::from_ptr(page.host.add(offset as usize).cast_mut().cast())
                .load(Ordering::Relaxed)
        };
        Some(u16::from_le(parcel))
    }

    /// Whether memory holds `bytes` at `address`. They are parcels of one page.
    fn holds(&mut self, address: u64, bytes: &[u8]) -> bool {
        let Some(page) = self.page(address) else {
            return false;
        };
        let offset = (address & PAGE_OFFSET) as usize;
        debug_assert!(offset + bytes.len() <= PAGE_SIZE as usize);
        if page.host.is_null() {
            return (address..)
                .step_by(2)
                .zip(bytes.chunks_exact(2))
                .all(|(address, parcel)| self.parcel(address) == Some(parcel_value(parcel)));
        }
        let is_aligned = (page.host as usize + offset).is_multiple_of(size_of::<u64>());
        let (words, parcels) = bytes.split_at(if is_aligned { bytes.len() & !7 } else { 0 });
        // SAFETY: `jit_ram_page_host_ptr` returns a pointer to 4096 bytes that
        // stay valid while the memory is borrowed, and the range is inside the
        // page. `is_aligned` covers the words, and `page` checked that the page
        // is even, as `address` is. Other harts can write the page, so the
        // reads are atomic.
        unsafe {
            let start = page.host.add(offset);
            words.chunks_exact(8).enumerate().all(|(index, word)| {
                let host = start.add(8 * index).cast_mut().cast();
                let known = u64::from_ne_bytes(word.try_into().unwrap_or_default());
                AtomicU64::from_ptr(host).load(Ordering::Relaxed) == known
            }) && parcels.chunks_exact(2).enumerate().all(|(index, parcel)| {
                let host = start.add(words.len() + 2 * index).cast_mut().cast();
                let value = AtomicU16::from_ptr(host).load(Ordering::Relaxed);
                u16::from_le(value) == parcel_value(parcel)
            })
        }
    }

    /// Decode the instruction at `address`, or return `None` when execution
    /// has to fetch it.
    pub fn instruction(&mut self, config: &RiscVConfig, address: u64) -> Option<Insn> {
        let alignment = if config.isa.c { 0b1 } else { 0b11 };
        if address & alignment != 0 || self.stops_at(address) {
            return None;
        }
        decode_with_parcel_fetch(address, config.xlen, &config.isa, |parcel| {
            // Any error stops the decoder; it is never delivered.
            self.parcel(parcel).ok_or(Trap {
                cause: cause::INSTR_ACCESS_FAULT,
                tval: parcel,
            })
        })
        .ok()
    }
}

fn parcel_value(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}

/// Consecutive instruction bytes within one page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SourceRun {
    pub address: u64,
    pub bytes: Vec<u8>,
}

impl SourceRun {
    /// Whether memory holds the bytes.
    pub fn matches(&self, reader: &mut CodeReader<'_>) -> bool {
        reader.holds(self.address, &self.bytes)
    }
}

/// The instruction bytes that a region was compiled from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Source {
    pub runs: Vec<SourceRun>,
}

impl Source {
    /// Record the bytes that `instructions` were decoded from. They are sorted
    /// by address.
    ///
    /// Another hart can write the code at any time, so memory is not read a
    /// second time: a later comparison would then accept code that was compiled
    /// from other bytes. Returns `None` if overlapping instructions were decoded
    /// before and after such a write.
    pub fn capture<'i>(instructions: impl Iterator<Item = (u64, &'i Insn)>) -> Option<Self> {
        let mut source = Self::default();
        for (address, insn) in instructions {
            let bytes = insn.raw.to_le_bytes();
            let parcels = bytes[..usize::from(insn.len)].chunks_exact(2);
            for (offset, parcel) in (0..).step_by(2).zip(parcels) {
                source.push(address.wrapping_add(offset), parcel)?;
            }
        }
        Some(source)
    }

    fn push(&mut self, address: u64, parcel: &[u8]) -> Option<()> {
        if let Some(run) = self.runs.last_mut() {
            let offset = address.wrapping_sub(run.address) as usize;
            // Instructions can overlap, so the parcel may already be present.
            if let Some(known) = run.bytes.get(offset..) {
                if !known.is_empty() {
                    return known.starts_with(parcel).then_some(());
                }
                if address & PAGE_OFFSET != 0 {
                    run.bytes.extend_from_slice(parcel);
                    return Some(());
                }
            }
        }
        self.runs.push(SourceRun {
            address,
            bytes: parcel.to_vec(),
        });
        Some(())
    }

    /// Whether memory holds the same instructions.
    pub fn matches(&self, reader: &mut CodeReader<'_>) -> bool {
        self.runs.iter().all(|run| run.matches(reader))
    }

    /// Physical address of every run.
    pub fn locate(&self, reader: &mut CodeReader<'_>) -> Option<Box<[u64]>> {
        let runs = self.runs.iter();
        runs.map(|run| reader.physical(run.address)).collect()
    }
}

/// The 64-byte granules of a page that a byte range touches.
pub(super) fn granules(physical: u64, size: usize) -> u64 {
    let first = (physical & PAGE_OFFSET) >> 6;
    let last = ((physical & PAGE_OFFSET) + size.max(1) as u64 - 1).min(PAGE_SIZE - 1) >> 6;
    (u64::MAX >> (63 - (last - first))) << first
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_model_riscv::FlatMemory;

    #[test]
    fn granules_cover_every_byte_of_a_range() {
        assert_eq!(granules(0x1000, 1), 1);
        assert_eq!(granules(0x103f, 2), 0b11);
        assert_eq!(granules(0x1fff, 1), 1 << 63);
        assert_eq!(granules(0x1ff8, 64), 1 << 63);
        assert_eq!(granules(0x1000, 4096), u64::MAX);
    }

    #[test]
    fn source_splits_at_pages_and_notices_changed_bytes() {
        let config = RiscVConfig::rv64gc();
        let mut memory = FlatMemory::new(0, 0x3000);
        memory.write_u32(0x1ffe, 0x0010_0093).unwrap(); // addi x1, x0, 1
        let mut reader = CodeReader::new(&memory, None);
        let insn = reader.instruction(&config, 0x1ffe).unwrap();
        assert_eq!((insn.raw, insn.len), (0x0010_0093, 4));
        let overlapping = reader.instruction(&config, 0x2000).unwrap();
        assert_eq!((overlapping.raw, overlapping.len), (0x0010, 2));
        let instructions = [(0x1ffe, &insn), (0x2000, &overlapping)];
        let source = Source::capture(instructions.into_iter()).unwrap();
        let runs: Vec<_> = source
            .runs
            .iter()
            .map(|run| (run.address, run.bytes.len()))
            .collect();
        assert_eq!(runs, [(0x1ffe, 2), (0x2000, 2)]);
        assert!(source.matches(&mut reader));

        memory.write_u16(0x2000, 0x0020).unwrap();
        let mut reader = CodeReader::new(&memory, None);
        assert_eq!(
            source.locate(&mut reader).as_deref(),
            Some(&[0x1ffe, 0x2000][..])
        );
        assert!(!source.matches(&mut reader));

        // The instructions disagree about the parcel that they share.
        let changed = reader.instruction(&config, 0x2000).unwrap();
        let instructions = [(0x1ffe, &insn), (0x2000, &changed)];
        assert_eq!(Source::capture(instructions.into_iter()), None);
    }

    #[test]
    fn a_comparison_notices_every_changed_byte() {
        for start in [0x1000u64, 0x1002, 0x1004, 0x1006] {
            for size in (2..=40).step_by(2) {
                let mut memory = FlatMemory::new(0, 0x3000);
                let bytes: Vec<u8> = (1..=size).collect();
                memory.write(start, &bytes).unwrap();
                let run = SourceRun {
                    address: start,
                    bytes,
                };
                assert!(run.matches(&mut CodeReader::new(&memory, None)));
                for offset in 0..u64::from(size) {
                    let mut byte = [0];
                    memory.read(start + offset, &mut byte).unwrap();
                    memory.write(start + offset, &[!byte[0]]).unwrap();
                    assert!(!run.matches(&mut CodeReader::new(&memory, None)));
                    memory.write(start + offset, &byte).unwrap();
                }
                memory.write(start - 1, &[0xff]).unwrap();
                memory.write(start + u64::from(size), &[0xff]).unwrap();
                assert!(run.matches(&mut CodeReader::new(&memory, None)));
            }
        }
    }
}
