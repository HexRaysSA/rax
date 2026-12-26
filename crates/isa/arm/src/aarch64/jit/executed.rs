//! Which instructions have been executed, and where branches to a register led.
//!
//! The interpreter runs an address many times before it becomes a region. By
//! then it has seen the paths that matter. A region leaves the other ones out,
//! which are mostly error handling, and ends where a branch leads to them. If
//! one of them becomes hot later, it gets a region of its own.
//!
//! A region also contains the usual targets of its branches to a register, such
//! as the function behind a pointer or a stub of the dynamic linker. The branch
//! compares the register with their addresses first.

use super::*;
use rax_smir::hash::FastHashMap;

/// Pages with a record. Reaching the limit forgets them all.
const PAGE_LIMIT: usize = 1 << 14;
/// Branches with a record. Reaching the limit forgets them all.
const BRANCH_LIMIT: usize = 1 << 14;
/// Targets that the record of a branch tells apart.
const TARGETS: usize = 4;
/// Bits for the instructions of a page of 4 KiB.
type PageWords = [u64; 16];

/// The targets of a branch to a register.
#[derive(Clone, Copy, Debug, Default)]
struct BranchTargets {
    executions: u32,
    /// The first targets and how often the branch led there.
    targets: [(u64, u32); TARGETS],
}

impl BranchTargets {
    fn insert(&mut self, target: u64) {
        self.executions = self.executions.saturating_add(1);
        let known = self
            .targets
            .iter_mut()
            .find(|(address, count)| *count == 0 || *address == target);
        if let Some((address, count)) = known {
            *address = target;
            *count = count.saturating_add(1);
        }
    }
}

/// The virtual addresses of executed instructions, for all address spaces.
///
/// An instruction that native code executes belongs to a region, so it was
/// recorded before.
#[derive(Default)]
pub(crate) struct ExecutedCode {
    /// Position in `words` by page number.
    pages: FastHashMap<u64, usize>,
    words: Vec<PageWords>,
    /// The entry of `pages` that was used last.
    last: Option<(u64, usize)>,
    branches: FastHashMap<u64, BranchTargets>,
}

impl ExecutedCode {
    fn bit(pc: u64) -> (usize, u64) {
        ((pc >> 8 & 15) as usize, 1 << (pc >> 2 & 63))
    }

    /// Record the instruction at `pc`.
    #[inline]
    pub(super) fn insert(&mut self, pc: u64) {
        let page = pc >> 12;
        let index = match self.last {
            Some((last, index)) if last == page => index,
            _ => self.select(page),
        };
        let (word, bit) = Self::bit(pc);
        self.words[index][word] |= bit;
    }

    fn select(&mut self, page: u64) -> usize {
        if self.words.len() == PAGE_LIMIT && !self.pages.contains_key(&page) {
            self.pages.clear();
            self.words.clear();
        }
        let words = &mut self.words;
        let index = *self.pages.entry(page).or_insert_with(|| {
            words.push([0; 16]);
            words.len() - 1
        });
        self.last = Some((page, index));
        index
    }

    /// Record the instructions of `ranges`, which another CPU has executed.
    pub(super) fn insert_ranges(&mut self, ranges: &[(u64, u64)]) {
        for &(start, end) in ranges {
            for pc in (start..end).step_by(4) {
                self.insert(pc);
            }
        }
    }

    pub(super) fn contains(&self, pc: u64) -> bool {
        let (word, bit) = Self::bit(pc);
        let page = self.pages.get(&(pc >> 12));
        page.is_some_and(|&index| self.words[index][word] & bit != 0)
    }

    /// Record that the branch to a register at `pc` led to `target`.
    fn insert_branch(&mut self, pc: u64, target: u64) {
        if self.branches.len() == BRANCH_LIMIT && !self.branches.contains_key(&pc) {
            self.branches.clear();
        }
        self.branches.entry(pc).or_default().insert(target);
    }

    /// Where the branch to a register at `pc` leads at least every fourth time,
    /// the most frequent target first.
    pub(super) fn usual_targets(&self, pc: u64) -> Vec<u64> {
        let Some(branch) = self.branches.get(&pc) else {
            return Vec::new();
        };
        let is_usual = |&(_, count): &(u64, u32)| count > (branch.executions - 1) / 4;
        let mut usual: Vec<_> = branch.targets.iter().copied().filter(is_usual).collect();
        usual.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
        usual.into_iter().map(|(target, _)| target).collect()
    }
}

impl AArch64Cpu {
    /// Record that the interpreter has executed the branch to a register
    /// `raw` before `next`. Returns are left out: they lead to their callers.
    #[inline]
    pub(in crate::aarch64) fn jit_record_branch(&mut self, raw: u32, next: u64) {
        /// `opc[2:1]`, which is 0 for `BR` and `BLR` only, with and without
        /// authentication.
        const RETURNS: u32 = 0b11 << 22;
        if raw & RETURNS == 0 {
            let target = self.pc;
            let pc = next.wrapping_sub(4);
            self.jit.executed.insert_branch(pc, target);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_recorded_instructions_are_executed() {
        let mut code = ExecutedCode::default();
        assert!(!code.contains(0));
        let base = 0xffff_8000_8001_0000;
        code.insert(base + 0xffc);
        code.insert(base + 0x1000);
        code.insert(base);
        code.insert_ranges(&[(base + 0x100, base + 0x108), (base + 0x1ffc, base + 0x2004)]);
        let recorded = (base..base + 0x3000)
            .step_by(4)
            .filter(|&pc| code.contains(pc))
            .map(|pc| pc - base);
        let expected = [0, 0x100, 0x104, 0xffc, 0x1000, 0x1ffc, 0x2000];
        assert_eq!(recorded.collect::<Vec<_>>(), expected);
    }

    #[test]
    fn the_record_is_bounded() {
        let mut code = ExecutedCode::default();
        for page in 0..=PAGE_LIMIT as u64 {
            code.insert(page << 12);
        }
        assert!(code.contains((PAGE_LIMIT as u64) << 12));
        assert!(!code.contains(0));
        assert_eq!(code.words.len(), 1);

        for branch in 0..=BRANCH_LIMIT as u64 {
            code.insert_branch(4 * branch, 0x1000);
        }
        assert_eq!(code.usual_targets(4 * BRANCH_LIMIT as u64), [0x1000]);
        assert!(code.usual_targets(0).is_empty());
        assert_eq!(code.branches.len(), 1);
    }

    #[test]
    fn usual_targets_are_a_quarter_of_the_executions() {
        let mut code = ExecutedCode::default();
        assert!(code.usual_targets(0x100).is_empty());
        let record = |code: &mut ExecutedCode, target: u64, count: usize| {
            (0..count).for_each(|_| code.insert_branch(0x100, target));
        };
        record(&mut code, 0x1000, 1);
        assert_eq!(code.usual_targets(0x100), [0x1000]);
        record(&mut code, 0x2000, 2);
        assert_eq!(code.usual_targets(0x100), [0x2000, 0x1000]);
        record(&mut code, 0x3000, 5);
        assert_eq!(code.usual_targets(0x100), [0x3000, 0x2000]);
        // There is no place for the fifth target.
        record(&mut code, 0x4000, 1);
        record(&mut code, 0x5000, 100);
        assert!(code.usual_targets(0x100).is_empty());
    }
}
