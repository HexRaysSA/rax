//! Guest code that a native region was compiled from.

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;

use rax_smir::ir::SmirFunction;

const PAGE_SIZE: u64 = 0x1000;

/// Contiguous guest code of a region in one page.
struct Range {
    /// Position of the page in [`JitRegion::source_pages`].
    ///
    /// [`JitRegion::source_pages`]: super::JitRegion::source_pages
    page: usize,
    /// Distance of the code from the start of the page.
    offset: u64,
    code: Box<[u8]>,
}

/// Every byte of guest code that a region contains, so that the CPU can compare
/// it with the memory. Bytes that the compiler has read without translating
/// them do not count.
#[derive(Default)]
pub(in crate::cpu) struct RegionSource {
    ranges: Box<[Range]>,
    /// One more than the number of the comparison that has confirmed the code
    /// last, or zero. Only the CPU of the region uses it.
    confirmed: AtomicU64,
}

impl RegionSource {
    /// Collect the instructions of `function`, whose addresses are `base` below
    /// their linear addresses. These wrap at 4 GiB if `mode32` is set.
    /// `pages` are the pages of the instructions.
    pub(super) fn collect(function: &SmirFunction, base: u64, mode32: bool, pages: &[u64]) -> Self {
        let mask = if mode32 { 0xFFFF_FFFF } else { u64::MAX };
        let mut instructions: Vec<(u64, &[u8])> = function
            .x86_instruction_bytes
            .iter()
            .map(|(&(_, pc), code)| (pc.wrapping_add(base) & mask, code.as_slice()))
            .collect();
        instructions.sort_unstable();
        instructions.dedup();

        // Instructions overlap if a branch leads into the middle of another one.
        let mut ranges: Vec<(u64, Vec<u8>)> = Vec::new();
        for (address, code) in instructions {
            match ranges.last_mut() {
                Some((start, known)) if address - *start <= known.len() as u64 => {
                    let common = known.len() - (address - *start) as usize;
                    known.extend_from_slice(code.get(common..).unwrap_or_default());
                }
                _ => ranges.push((address, code.to_vec())),
            }
        }
        let parts = ranges
            .iter()
            .flat_map(|(address, code)| split_at_pages(*address, code))
            .filter_map(|(address, code)| {
                Some(Range {
                    page: pages.binary_search(&(address & !(PAGE_SIZE - 1))).ok()?,
                    offset: address % PAGE_SIZE,
                    code: code.into(),
                })
            });
        Self {
            ranges: parts.collect(),
            confirmed: AtomicU64::new(0),
        }
    }

    /// Whether `holds` confirms all code. It receives the position of a page,
    /// a distance from its start and the code there. One positive answer is
    /// enough for each `comparison` that has a number.
    pub(in crate::cpu) fn is_confirmed(
        &self,
        comparison: Option<u32>,
        holds: impl Fn(usize, u64, &[u8]) -> bool,
    ) -> bool {
        let comparison = comparison.map_or(0, |number| u64::from(number) + 1);
        if comparison != 0 && self.confirmed.load(Relaxed) == comparison {
            return true;
        }
        let is_confirmed = self
            .ranges
            .iter()
            .all(|range| holds(range.page, range.offset, &range.code));
        self.confirmed
            .store(if is_confirmed { comparison } else { 0 }, Relaxed);
        is_confirmed
    }

    /// Number of bytes of guest code.
    #[cfg(target_arch = "x86_64")]
    pub(in crate::cpu) fn len(&self) -> usize {
        self.ranges.iter().map(|range| range.code.len()).sum()
    }

    /// Require a comparison, because the code lies in other physical pages.
    pub(in crate::cpu) fn move_to_other_pages(&self) {
        self.confirmed.store(0, Relaxed);
    }
}

/// The parts of `code` at `address` in each page.
fn split_at_pages(address: u64, mut code: &[u8]) -> impl Iterator<Item = (u64, &[u8])> {
    let mut address = address;
    std::iter::from_fn(move || {
        let space = (PAGE_SIZE - address % PAGE_SIZE) as usize;
        let (part, rest) = code.split_at(code.len().min(space));
        let start = address;
        address = address.wrapping_add(part.len() as u64);
        code = rest;
        (!part.is_empty()).then_some((start, part))
    })
}

#[cfg(test)]
mod tests {
    use rax_smir::ir::types::{BlockId, FunctionId};
    use rax_smir::ir::{SmirFunction, X86InstructionBytes};

    use super::*;

    /// Ranges of the source of `instructions` as linear addresses and code.
    fn ranges(instructions: &[(u64, &[u8])], base: u64, pages: &[u64]) -> Vec<(u64, Vec<u8>)> {
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0);
        for (&(pc, code), block) in instructions.iter().zip(0..) {
            let code = X86InstructionBytes::new(code).unwrap();
            let key = (BlockId(block), pc);
            function.x86_instruction_bytes.insert(key, code);
        }
        let source = RegionSource::collect(&function, base, true, pages);
        let found = source.ranges.iter();
        found
            .map(|range| (pages[range.page] + range.offset, range.code.to_vec()))
            .collect()
    }

    #[test]
    fn neighbours_and_overlapping_instructions_form_one_range() {
        let instructions: [(u64, &[u8]); 4] = [
            (0x1004, &[5, 6]),
            (0x1000, &[1, 2, 3, 4]),
            (0x1002, &[3, 4, 5, 6, 7]),
            (0x1010, &[8]),
        ];
        assert_eq!(
            ranges(&instructions, 0, &[0x1000]),
            [(0x1000, vec![1, 2, 3, 4, 5, 6, 7]), (0x1010, vec![8])]
        );
    }

    #[test]
    fn ranges_end_with_their_page() {
        let instructions: [(u64, &[u8]); 2] = [(0x0FFD, &[1, 2, 3, 4, 5]), (0x1002, &[6])];
        assert_eq!(
            ranges(&instructions, 0x1000, &[0x1000, 0x2000]),
            [(0x1FFD, vec![1, 2, 3]), (0x2000, vec![4, 5, 6])]
        );
    }

    /// One answer is enough for a numbered comparison, unless the code moves.
    #[test]
    fn a_numbered_comparison_happens_once() {
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0);
        let code = X86InstructionBytes::new(&[1, 2]).unwrap();
        let key = (BlockId(0), 0x1000);
        function.x86_instruction_bytes.insert(key, code);
        let source = RegionSource::collect(&function, 0, false, &[0x1000]);
        let confirms = |comparison, answer| source.is_confirmed(comparison, |_, _, _| answer);

        assert!(!confirms(Some(0), false));
        assert!(confirms(Some(0), true));
        assert!(confirms(Some(0), false));
        assert!(!confirms(Some(1), false));
        assert!(confirms(Some(1), true));
        assert!(!confirms(None, false));
        assert!(confirms(None, true));
        assert!(!confirms(None, false));
        assert!(confirms(Some(1), true));
        source.move_to_other_pages();
        assert!(!confirms(Some(1), false));
    }

    #[test]
    fn code_segments_wrap_at_4_gib() {
        let instructions: [(u64, &[u8]); 1] = [(0x1800, &[1, 2])];
        assert_eq!(
            ranges(&instructions, 0xFFFF_F000, &[0]),
            [(0x800, vec![1, 2])]
        );
    }
}
