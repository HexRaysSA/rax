//! Program bytes that native code was compiled from.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use rax_model_ebpf::INSN_SIZE;
use rax_smir::hash::FastHashMap;
use rax_smir::ir::memory::MemoryError;
use rax_smir::lift::MemoryReader;

use crate::memory::{EbpfMemory, FixedText, HostRegion, MemoryView};

const SLOT: u64 = INSN_SIZE as u64;

/// Bytes the lifter fetches at once; a chunk has one bit per slot.
const CHUNK: u64 = 64 * SLOT;

/// Instruction slots `[start, end)` and their contents.
#[derive(Debug)]
pub(super) struct Segment {
    pub start: u64,
    pub bytes: Vec<u8>,
}

impl Segment {
    fn end(&self) -> u64 {
        self.start + self.bytes.len() as u64
    }
}

struct Chunk {
    /// Slots that could be fetched.
    readable: u64,
    bytes: [u8; CHUNK as usize],
}

struct Source<'a> {
    memory: &'a mut dyn EbpfMemory,
    text: Option<(u64, u64)>,
    chunks: FastHashMap<u64, Chunk>,
}

/// Fetches instructions for the lifter and keeps what it saw, so that every
/// read of a slot returns the same bytes and the cache can check them later.
pub(super) struct ProgramReader<'a> {
    source: Mutex<Source<'a>>,
}

// SAFETY: `MemoryReader` requires both bounds, but the reader lives inside one
// compilation, which calls it from the thread that holds the memory borrow and
// never hands it to another one.
unsafe impl Send for ProgramReader<'_> {}
// SAFETY: as above; the mutex also serializes every use of the borrow.
unsafe impl Sync for ProgramReader<'_> {}

impl Source<'_> {
    fn is_text(&self, start: u64, len: u64) -> bool {
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        self.text
            .is_none_or(|(text_start, text_end)| start >= text_start && end <= text_end)
    }

    fn fetch_chunk(&mut self, base: u64) -> Chunk {
        let mut chunk = Chunk {
            readable: 0,
            bytes: [0; CHUNK as usize],
        };
        if self.is_text(base, CHUNK) && self.memory.fetch_bytes(base, &mut chunk.bytes).is_ok() {
            chunk.readable = u64::MAX;
            return chunk;
        }
        for (index, slot) in chunk.bytes.chunks_exact_mut(INSN_SIZE).enumerate() {
            let address = base + index as u64 * SLOT;
            if self.is_text(address, SLOT) && self.memory.fetch_bytes(address, slot).is_ok() {
                chunk.readable |= 1 << index;
            }
        }
        chunk
    }

    fn slot(&mut self, address: u64) -> Option<[u8; INSN_SIZE]> {
        let base = address & !(CHUNK - 1);
        if !self.chunks.contains_key(&base) {
            let chunk = self.fetch_chunk(base);
            self.chunks.insert(base, chunk);
        }
        let chunk = &self.chunks[&base];
        let index = (address - base) / SLOT;
        let start = index as usize * INSN_SIZE;
        let bytes = chunk.bytes[start..start + INSN_SIZE].try_into().ok()?;
        (chunk.readable >> index & 1 != 0).then_some(bytes)
    }
}

impl<'a> ProgramReader<'a> {
    pub fn new(memory: &'a mut dyn EbpfMemory, text: Option<(u64, u64)>) -> Self {
        Self {
            source: Mutex::new(Source {
                memory,
                text,
                chunks: FastHashMap::default(),
            }),
        }
    }

    fn source(&self) -> std::sync::MutexGuard<'_, Source<'a>> {
        self.source
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Add the readable slots of `ranges` to `slots`.
    pub fn collect(&self, ranges: &[(u64, u64)], slots: &mut BTreeMap<u64, [u8; INSN_SIZE]>) {
        let mut source = self.source();
        for &(start, end) in ranges {
            for address in (start..end).step_by(INSN_SIZE) {
                if let Some(bytes) = source.slot(address) {
                    slots.insert(address, bytes);
                }
            }
        }
    }
}

impl MemoryReader for ProgramReader<'_> {
    fn read(&self, addr: u64, size: usize) -> Result<Vec<u8>, MemoryError> {
        let error = MemoryError::OutOfBounds { addr };
        if addr % SLOT != 0 || size % INSN_SIZE != 0 || addr.checked_add(size as u64).is_none() {
            return Err(error);
        }
        let mut source = self.source();
        let mut bytes = Vec::with_capacity(size);
        for offset in (0..size as u64).step_by(INSN_SIZE) {
            match source.slot(addr + offset) {
                Some(slot) => bytes.extend_from_slice(&slot),
                None => return Err(error),
            }
        }
        Ok(bytes)
    }
}

/// Every slot that some native code depends on.
#[derive(Debug, Default)]
pub(super) struct CompiledProgram {
    slots: BTreeMap<u64, [u8; INSN_SIZE]>,
    segments: Vec<Segment>,
    /// Bounds of `segments`.
    ranges: Vec<(u64, u64)>,
    /// Changes with the ranges.
    version: u64,
    /// The unchangeable text that was last found to hold the program.
    text: Option<FixedText>,
}

/// Whether the bytes at guest address `start` are `expected`, without the
/// memory interface. Returns `None` when `view` does not show them.
///
/// # Safety
///
/// `view` has to describe a memory that the caller holds exclusively.
unsafe fn holds(view: &MemoryView, start: u64, expected: &[u8]) -> Option<bool> {
    const WORD: usize = size_of::<u64>();
    if view.text.is_some() {
        return None;
    }
    let len = expected.len() as u64;
    let offset = |region: &HostRegion| {
        let offset = start.checked_sub(region.guest())?;
        (offset <= region.len() && len <= region.len() - offset).then_some(offset as usize)
    };
    let region = view
        .regions
        .iter()
        .find(|&region| offset(region).is_some())?;
    // SAFETY: the region is valid for reads, and the offset is inside.
    let host = unsafe { region.host().add(offset(region)?) };
    if view.shared.is_none() {
        // SAFETY: the region holds `len` bytes from here on, and nothing
        // writes to them during the caller's exclusive borrow.
        let current = unsafe { std::slice::from_raw_parts(host, expected.len()) };
        return Some(current == expected);
    }
    let (blocks, rest) = expected.as_chunks::<BLOCK>();
    let (rest, bytes) = rest.as_chunks::<WORD>();
    if !host.cast::<AtomicU64>().is_aligned() || !bytes.is_empty() {
        return None;
    }
    // SAFETY: the region holds all blocks from here on.
    let mut difference = unsafe { differing_bits(host, blocks) };
    // SAFETY: the offset is at most the length of `expected`.
    let words = unsafe { host.add(size_of_val(blocks)) }.cast::<AtomicU64>();
    for (index, word) in rest.iter().enumerate() {
        // SAFETY: the region holds as many aligned words, and other threads
        // write to shared RAM with atomic operations only.
        let current = unsafe { &*words.add(index) }.load(Ordering::Relaxed);
        difference |= current ^ u64::from_ne_bytes(*word);
    }
    Some(difference == 0)
}

/// Bytes that [`differing_bits`] compares at once. Each helper call on shared
/// RAM compares the whole program, and atomic loads of single words take
/// longer.
const BLOCK: usize = 64;

/// Zero if the bytes at `host` equal `expected`. Other threads can write to
/// them at the same time.
///
/// # Safety
///
/// `host` must be valid for reads of all blocks and aligned to eight bytes.
unsafe fn differing_bits(host: *const u8, expected: &[[u8; BLOCK]]) -> u64 {
    if expected.is_empty() {
        return 0;
    }
    // Each block adds one operation to the chain through the accumulated
    // difference, whose latency would otherwise limit the loop.
    let difference: u64;
    // SAFETY: the loop reads `expected.len()` blocks from both addresses,
    // which the caller and the slice permit. It writes no memory. Machine
    // instructions may read what other threads write. Each byte that they
    // load was in memory during the loop, and that is all the result needs.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!(
            "movi v0.2d, #0",
            "2:",
            "ldp q1, q2, [{host}], #32",
            "ldp q3, q4, [{host}], #32",
            "ldp q5, q6, [{expected}], #32",
            "ldp q7, q16, [{expected}], #32",
            "eor v1.16b, v1.16b, v5.16b",
            "eor v2.16b, v2.16b, v6.16b",
            "eor v3.16b, v3.16b, v7.16b",
            "eor v4.16b, v4.16b, v16.16b",
            "orr v1.16b, v1.16b, v2.16b",
            "orr v3.16b, v3.16b, v4.16b",
            "orr v1.16b, v1.16b, v3.16b",
            "orr v0.16b, v0.16b, v1.16b",
            "subs {blocks}, {blocks}, #1",
            "b.ne 2b",
            "umaxp v0.4s, v0.4s, v0.4s",
            "fmov {difference}, d0",
            host = inout(reg) host => _,
            expected = inout(reg) expected.as_ptr() => _,
            blocks = inout(reg) expected.len() => _,
            difference = lateout(reg) difference,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _,
            out("v5") _, out("v6") _, out("v7") _, out("v16") _,
            options(nostack, readonly),
        );
    }
    // SAFETY: as above.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::asm!(
            "pxor {all}, {all}",
            "2:",
            "movdqu {a}, [{host}]",
            "movdqu {b}, [{host} + 16]",
            "movdqu {c}, [{expected}]",
            "movdqu {d}, [{expected} + 16]",
            "pxor {a}, {c}",
            "pxor {b}, {d}",
            "por {a}, {b}",
            "movdqu {b}, [{host} + 32]",
            "movdqu {e}, [{host} + 48]",
            "movdqu {c}, [{expected} + 32]",
            "movdqu {d}, [{expected} + 48]",
            "pxor {b}, {c}",
            "pxor {e}, {d}",
            "por {b}, {e}",
            "por {a}, {b}",
            "por {all}, {a}",
            "add {host}, 64",
            "add {expected}, 64",
            "dec {blocks}",
            "jnz 2b",
            "movq {host}, {all}",
            "psrldq {all}, 8",
            "movq {difference}, {all}",
            "or {difference}, {host}",
            all = out(xmm_reg) _,
            a = out(xmm_reg) _,
            b = out(xmm_reg) _,
            c = out(xmm_reg) _,
            d = out(xmm_reg) _,
            e = out(xmm_reg) _,
            host = inout(reg) host => _,
            expected = inout(reg) expected.as_ptr() => _,
            blocks = inout(reg) expected.len() => _,
            difference = lateout(reg) difference,
            options(nostack, readonly),
        );
    }
    difference
}

impl CompiledProgram {
    /// Add the slots that the compilation behind `reader` used.
    pub fn extend(&mut self, reader: &ProgramReader<'_>, ranges: &[(u64, u64)]) {
        self.version += 1;
        reader.collect(ranges, &mut self.slots);
        self.segments.clear();
        for (&address, bytes) in &self.slots {
            match self.segments.last_mut() {
                Some(segment) if segment.end() == address => {
                    segment.bytes.extend_from_slice(bytes);
                }
                _ => self.segments.push(Segment {
                    start: address,
                    bytes: bytes.to_vec(),
                }),
            }
        }
        self.ranges = self
            .segments
            .iter()
            .map(|segment| (segment.start, segment.end()))
            .collect();
    }

    pub fn clear(&mut self) {
        self.version += 1;
        self.slots.clear();
        self.segments.clear();
        self.ranges.clear();
        self.text = None;
    }

    /// Guest ranges `[start, end)`, ascending and disjoint.
    pub fn ranges(&self) -> &[(u64, u64)] {
        &self.ranges
    }

    /// The ranges that a store can change in the memory that `view` describes.
    pub fn writable_ranges(&self, view: &MemoryView) -> &[(u64, u64)] {
        match view.text {
            Some(_) => &[],
            None => &self.ranges,
        }
    }

    /// Number that changes whenever the ranges do.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Whether `memory`, which `view` describes, still holds the program.
    pub fn matches(&mut self, view: &MemoryView, memory: &mut dyn EbpfMemory) -> bool {
        if view.text.is_some() && self.text == view.text {
            return true;
        }
        let matches = self.is_unchanged(view, memory);
        if matches {
            self.text.clone_from(&view.text);
        }
        matches
    }

    /// [`Self::matches`] after code ran that can own another handle of RAM.
    pub fn is_unchanged(&self, view: &MemoryView, memory: &mut dyn EbpfMemory) -> bool {
        self.segments
            .iter()
            .all(|segment| holds_segment(view, memory, segment))
    }
}

fn holds_segment(view: &MemoryView, memory: &mut dyn EbpfMemory, segment: &Segment) -> bool {
    const PIECE: usize = 1024;
    // SAFETY: `view` describes `memory`, which is borrowed exclusively.
    if let Some(same) = unsafe { holds(view, segment.start, &segment.bytes) } {
        return same;
    }
    let mut current = [0; PIECE];
    let addresses = (segment.start..).step_by(PIECE);
    let mut pieces = segment.bytes.chunks(PIECE).zip(addresses);
    pieces.all(|(expected, address)| {
        let current = &mut current[..expected.len()];
        memory.fetch_bytes(address, current).is_ok() && current == expected
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_memory::{GuestAddress, GuestMemoryMmap};

    fn ram() -> GuestMemoryMmap {
        let mut ram = GuestMemoryMmap::from_ranges(&[(GuestAddress(0x1000), 0x1000)]).unwrap();
        for index in 0..0x200u64 {
            ram.write_bytes(0x1000 + index * 8, &index.to_le_bytes())
                .unwrap();
        }
        ram
    }

    #[test]
    fn reads_stay_inside_the_text() {
        let mut ram = ram();
        let reader = ProgramReader::new(&mut ram, Some((0x1010, 0x1028)));
        assert_eq!(reader.read(0x1010, 8).unwrap(), 2u64.to_le_bytes());
        assert_eq!(reader.read(0x1018, 16).unwrap().len(), 16);
        for (address, size) in [(0x1008, 8), (0x1020, 16), (0x1028, 8), (0x1014, 8)] {
            assert!(reader.read(address, size).is_err(), "{address:#x}");
        }
        assert!(reader.read(u64::MAX - 7, 16).is_err());
    }

    #[test]
    fn reads_stop_at_the_end_of_memory() {
        let mut ram = ram();
        let reader = ProgramReader::new(&mut ram, None);
        assert!(reader.read(0x1ff8, 8).is_ok());
        assert!(reader.read(0x1ff8, 16).is_err());
        assert!(reader.read(0x0ff8, 8).is_err());
    }

    #[test]
    fn segments_join_touching_ranges_and_detect_changes() {
        let mut ram = ram();
        let mut program = CompiledProgram::default();
        {
            let reader = ProgramReader::new(&mut ram, None);
            program.extend(&reader, &[(0x1000, 0x1010), (0x1100, 0x1108)]);
            program.extend(&reader, &[(0x1010, 0x1018), (0x1ff8, 0x2008)]);
        }
        let expected = [(0x1000, 0x1018), (0x1100, 0x1108), (0x1ff8, 0x2000)];
        assert_eq!(program.ranges(), expected);
        // With and without the host addresses of the memory.
        let mut shown = MemoryView::default();
        assert!(ram.native_view(&mut shown));
        let private = MemoryView {
            shared: None,
            ..shown.clone()
        };
        let views = [shown, private, MemoryView::default()];
        let mut check = |ram: &mut GuestMemoryMmap, expected: bool| {
            for view in &views {
                assert_eq!(program.matches(view, ram), expected);
                assert_eq!(program.is_unchanged(view, ram), expected);
            }
        };
        check(&mut ram, true);
        ram.write_bytes(0x1018, &[0xff]).unwrap();
        check(&mut ram, true);
        ram.write_bytes(0x1107, &[0xff]).unwrap();
        check(&mut ram, false);
        let version = program.version();
        program.clear();
        assert_ne!(program.version(), version);
        assert!(program.ranges().is_empty() && program.matches(&views[0], &mut ram));
    }

    /// Two whole blocks and some words, so that every byte of a block and of
    /// the rest differs once.
    #[test]
    fn a_change_of_any_byte_of_shared_memory_is_found() {
        const TEXT: usize = 2 * BLOCK + 6 * size_of::<u64>();
        let mut ram = ram();
        let mut program = CompiledProgram::default();
        let reader = ProgramReader::new(&mut ram, None);
        program.extend(&reader, &[(0x1008, 0x1008 + TEXT as u64)]);
        let mut view = MemoryView::default();
        assert!(ram.native_view(&mut view));
        assert!(view.shared.is_some());
        for offset in 0..TEXT {
            let address = 0x1008 + offset as u64;
            let mut byte = [0];
            ram.read_bytes(address, &mut byte).unwrap();
            ram.write_bytes(address, &[byte[0] ^ 1 << (offset % 8)])
                .unwrap();
            assert!(!program.matches(&view, &mut ram), "byte {offset}");
            ram.write_bytes(address, &byte).unwrap();
            assert!(program.matches(&view, &mut ram), "byte {offset}");
        }
    }

    #[test]
    fn a_known_text_needs_no_comparison() {
        let mut ram = ram();
        let mut program = CompiledProgram::default();
        program.extend(&ProgramReader::new(&mut ram, None), &[(0x1000, 0x1010)]);
        let view = |text: &FixedText| MemoryView {
            text: Some(text.clone()),
            ..MemoryView::default()
        };
        let (first, second) = (view(&FixedText::new()), view(&FixedText::new()));
        assert!(program.matches(&first, &mut ram));
        // Only a memory that breaks its promise shows that nothing is read.
        ram.write_bytes(0x1000, &[0xff]).unwrap();
        assert!(program.matches(&first, &mut ram));
        assert!(!program.matches(&second, &mut ram));
    }
}
