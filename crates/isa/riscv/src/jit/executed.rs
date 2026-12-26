//! Which code a hart has executed, and where its indirect jumps went.
//!
//! The interpreter executes code several times before it is compiled. The side
//! of a branch that it never reached, such as the handling of an error, is
//! probably cold. A region leaves that side out, which saves its compilation.
//! When the hart gets there often after all, the code becomes a region of its
//! own.
//!
//! The targets of a call through a pointer or of a jump through a table are not
//! part of the code. A region contains the ones that were observed often, and
//! generated code compares the target with them.

/// Addresses that are distinguished, one for every two bytes.
const POSITIONS: usize = 1 << 20;
/// Jumps whose targets are kept at the same time.
const JUMPS: usize = 1 << 10;
/// Targets of one jump that are counted at the same time.
const COUNTED_TARGETS: usize = 6;

/// Set of the addresses at which a hart executed instructions. Addresses with
/// the same remainder modulo 2 MiB share an element, so it can also report code
/// that was not executed.
#[derive(Debug, Default)]
pub(super) struct Executed {
    /// Empty until the first address is added.
    bits: Vec<u64>,
    /// Empty until the first jump is observed. The PC of a jump selects the
    /// element, and another jump there takes its place.
    jumps: Vec<ObservedJump>,
}

/// Targets of the indirect jump at `pc`.
#[derive(Clone, Debug, Default)]
struct ObservedJump {
    pc: u64,
    /// What the interpreter executed.
    interpreted: TargetCounts,
    /// Samples of the jumps that left a region. Its code does not contain these
    /// targets, so they say nothing about the ones that it contains.
    left: TargetCounts,
}

/// How often a jump had which target.
#[derive(Clone, Debug, Default)]
struct TargetCounts {
    total: u32,
    /// Targets and their counts. An unused element has the count 0.
    targets: [(u64, u32); COUNTED_TARGETS],
}

impl TargetCounts {
    fn add(&mut self, target: u64) {
        self.total = self.total.saturating_add(1);
        let known = self
            .targets
            .iter_mut()
            .find(|(address, count)| *address == target && *count != 0);
        if let Some((_, count)) = known {
            *count = count.saturating_add(1);
            return;
        }
        // A jump with more targets keeps the frequent ones.
        if let Some(rarest) = self.targets.iter_mut().min_by_key(|(_, count)| *count)
            && rarest.1 <= 1
        {
            *rarest = (target, 1);
        }
    }

    /// The targets with at least a sixteenth of the count, the most frequent one
    /// first. There are none when they are less than half of it, because leaving
    /// the region costs more after comparisons that failed.
    fn frequent(&self) -> impl Iterator<Item = u64> {
        let total = u64::from(self.total);
        let mut targets: Vec<_> = self
            .targets
            .iter()
            .copied()
            .filter(|(_, count)| *count != 0 && u64::from(*count) * 16 >= total)
            .collect();
        targets.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
        let covered: u64 = targets.iter().map(|&(_, count)| u64::from(count)).sum();
        if covered * 2 < total {
            targets.clear();
        }
        targets.into_iter().map(|(target, _)| target)
    }
}

fn position(pc: u64) -> (usize, u64) {
    let position = (pc >> 1) as usize % POSITIONS;
    (position / 64, 1 << (position % 64))
}

fn jump_index(pc: u64) -> usize {
    (pc >> 1) as usize % JUMPS
}

impl Executed {
    pub fn insert(&mut self, pc: u64) {
        if self.bits.is_empty() {
            self.bits = vec![0; POSITIONS / 64];
        }
        let (word, bit) = position(pc);
        self.bits[word] |= bit;
    }

    pub fn contains(&self, pc: u64) -> bool {
        let (word, bit) = position(pc);
        self.bits.get(word).is_some_and(|bits| bits & bit != 0)
    }

    fn jump(&mut self, pc: u64) -> &mut ObservedJump {
        if self.jumps.is_empty() {
            self.jumps = vec![ObservedJump::default(); JUMPS];
        }
        let jump = &mut self.jumps[jump_index(pc)];
        if jump.pc != pc {
            *jump = ObservedJump {
                pc,
                ..ObservedJump::default()
            };
        }
        jump
    }

    /// Note that the interpreter executed the indirect jump at `pc`, which went
    /// to `target`.
    pub fn observe_jump(&mut self, pc: u64, target: u64) {
        self.jump(pc).interpreted.add(target);
    }

    /// Note that the indirect jump at `pc` left its region for `target`.
    pub fn observe_exit(&mut self, pc: u64, target: u64) {
        self.jump(pc).left.add(target);
    }

    /// Where the indirect jump at `pc` usually goes, the most frequent target
    /// first. Empty when nothing is known or no few targets dominate.
    pub fn jump_targets(&self, pc: u64) -> Vec<u64> {
        let Some(jump) = self.jumps.get(jump_index(pc)).filter(|jump| jump.pc == pc) else {
            return Vec::new();
        };
        let mut targets: Vec<_> = jump.interpreted.frequent().collect();
        for target in jump.left.frequent() {
            if !targets.contains(&target) {
                targets.push(target);
            }
        }
        targets
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_added_addresses_were_executed() {
        let mut executed = Executed::default();
        assert!(!executed.contains(0));
        for pc in [0, 2, 0x7e, 0x8000_0082, u64::MAX - 1] {
            assert!(!executed.contains(pc), "{pc:#x}");
            executed.insert(pc);
            assert!(executed.contains(pc), "{pc:#x}");
        }
        for pc in [4, 0x7c, 0x80, 0x8000_0080, 0x8000_0084, u64::MAX - 3] {
            assert!(!executed.contains(pc), "{pc:#x}");
        }
    }

    #[test]
    fn frequent_targets_of_a_jump_come_first() {
        const JUMP: u64 = 0x8000_0010;
        let mut executed = Executed::default();
        assert!(executed.jump_targets(JUMP).is_empty());
        assert!(executed.jump_targets(0).is_empty());
        for target in [0x20, 0x40, 0x40, 0x60, 0x40, 0x60] {
            executed.observe_jump(JUMP, target);
        }
        assert_eq!(executed.jump_targets(JUMP), [0x40, 0x60, 0x20]);
        // A rare target is not worth a comparison.
        for _ in 0..12 {
            executed.observe_jump(JUMP, 0x40);
        }
        assert_eq!(executed.jump_targets(JUMP), [0x40, 0x60]);
        // Another jump of the same element starts anew.
        let other = JUMP + 2 * JUMPS as u64;
        assert!(executed.jump_targets(other).is_empty());
        executed.observe_jump(other, 0x80);
        assert_eq!(executed.jump_targets(other), [0x80]);
        assert!(executed.jump_targets(JUMP).is_empty());
    }

    #[test]
    fn a_jump_with_many_targets_has_none_that_is_frequent() {
        const JUMP: u64 = 0x1000;
        let mut executed = Executed::default();
        for n in 0..64 {
            executed.observe_jump(JUMP, 0x2000 + 16 * (n % 32));
        }
        assert!(executed.jump_targets(JUMP).is_empty());
        // A frequent one is found among the others.
        for n in 0..256 {
            let rare = 0x2000 + 16 * (n % 32);
            executed.observe_jump(JUMP, if n % 4 == 0 { rare } else { 0x3000 });
        }
        assert_eq!(executed.jump_targets(JUMP), [0x3000]);
    }

    #[test]
    fn targets_outside_the_region_do_not_replace_the_ones_inside() {
        const JUMP: u64 = 0x1000;
        let mut executed = Executed::default();
        for target in [0x20, 0x20, 0x40] {
            executed.observe_jump(JUMP, target);
        }
        for _ in 0..1000 {
            executed.observe_exit(JUMP, 0x60);
        }
        assert_eq!(executed.jump_targets(JUMP), [0x20, 0x40, 0x60]);
    }
}
