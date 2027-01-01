//! Frames that follow each other, for pages that do.
//!
//! Native code can use one address translation for a table or a loop that reaches
//! several pages if their frames follow each other. The order in which a program first
//! touches its pages has nothing to do with that. So the first page of a [`GROUP`] gets
//! a stretch of frames for the whole group, and the others find theirs in it.
//!
//! A stretch costs no host memory until its pages are touched, except for the frames that
//! share a larger host page with a touched one. It comes from the lower half of an arena,
//! so that extents and small arenas keep their room, and only while there are few recycled
//! frames, so that a program that frees memory gets the same frames again.

use std::collections::HashMap;
use std::ops::Range;

use super::{ArenaState, FrameArena, MmError, PAGE_SIZE};

/// Bytes of guest memory whose frames follow each other.
const GROUP: u64 = 64 << 10;

/// Most recycled frames with which a group gets new ones.
const FEW_FRAMES: usize = (GROUP / PAGE_SIZE) as usize;

/// The frames of groups with a page that nobody has touched.
#[derive(Clone, Debug, Default)]
pub(super) struct Neighbours {
    /// By the number of the group.
    groups: HashMap<u64, Stretch>,
}

#[derive(Clone, Copy, Debug)]
struct Stretch {
    base: u64,
    /// Bit set of the frames that no page has.
    free: u16,
}

/// Number of the group of a page and the position of the page in it.
fn place(page: u64) -> (u64, u32) {
    (page / GROUP, (page % GROUP / PAGE_SIZE) as u32)
}

impl Neighbours {
    /// The frame that waits for `page`.
    fn frame(&self, page: u64) -> Option<u64> {
        let (group, index) = place(page);
        let stretch = self.groups.get(&group)?;
        (stretch.free >> index & 1 != 0).then_some(stretch.base + u64::from(index) * PAGE_SIZE)
    }

    /// The frame of `page` has an owner now.
    fn take(&mut self, page: u64) {
        let (group, index) = place(page);
        if let Some(stretch) = self.groups.get_mut(&group) {
            stretch.free &= !(1 << index);
            if stretch.free == 0 {
                self.groups.remove(&group);
            }
        }
    }

    /// Give up all frames that nobody has. They have never had an owner.
    pub(super) fn release(&mut self) -> Vec<u64> {
        let mut frames: Vec<u64> = self
            .groups
            .drain()
            .flat_map(|(_, stretch)| {
                (0..u16::BITS)
                    .filter(move |index| stretch.free >> index & 1 != 0)
                    .map(move |index| stretch.base + u64::from(index) * PAGE_SIZE)
            })
            .collect();
        // The order of a hash map is random.
        frames.sort_unstable();
        frames
    }
}

impl FrameArena {
    /// Allocates a zero-filled frame for the page at the guest address `page`. It
    /// follows the frame of the page in front of it if that is possible.
    pub fn alloc_page(&self, page: u64) -> Result<u64, MmError> {
        debug_assert_eq!(page % PAGE_SIZE, 0);
        if self.available() {
            let mut state = self.state.lock().unwrap();
            let has_group = state.neighbours.groups.contains_key(&place(page).0);
            if state.free.len() <= FEW_FRAMES && !has_group {
                self.reserve_group(&mut state, page);
            }
            if let Some(frame) = state.neighbours.frame(page) {
                self.prepare_storage(frame)?;
                state.neighbours.take(page);
                state.in_use += 1;
                return Ok(frame);
            }
        }
        self.alloc_zeroed()
    }

    /// Let the next frames without an owner wait for the pages in the group of `page`.
    fn reserve_group(&self, state: &mut ArenaState, page: u64) {
        let frames = |range: Range<u64>| range.step_by(PAGE_SIZE as usize);
        let limit = (self.size / 2).min(state.top);
        let mut stretches = (state.bump.next_multiple_of(GROUP)..limit).step_by(GROUP as usize);
        let base = stretches
            .find(|&base| !frames(base..base + GROUP).any(|frame| self.is_reserved(frame)));
        let Some(base) = base.filter(|base| base + GROUP <= limit) else {
            return;
        };
        let skipped = frames(state.bump..base).filter(|&frame| !self.is_reserved(frame));
        state.free.extend(skipped);
        state.bump = base + GROUP;
        let stretch = Stretch {
            base,
            free: u16::MAX,
        };
        state.neighbours.groups.insert(place(page).0, stretch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: u64 = PAGE_SIZE;

    fn arena(pages: u64, reserved: &[(u64, u64)]) -> FrameArena {
        FrameArena::new(pages * P, reserved).unwrap()
    }

    #[test]
    fn pages_of_a_group_have_neighbouring_frames_in_any_order_of_their_use() {
        let arena = arena(256, &[]);
        let (table, stack) = (0x40_0000, 0x7000_0000);
        let mut frames = HashMap::new();
        for index in [3, 0, 15, 2, 1, 14] {
            for start in [table, stack] {
                let page = start + index * P;
                frames.insert(page, arena.alloc_page(page).unwrap());
            }
        }
        for start in [table, stack] {
            for index in [0, 1, 2, 3, 14, 15] {
                let expected = frames[&start] + index * P;
                assert_eq!(frames[&(start + index * P)], expected, "{start:#x} {index}");
            }
        }
        assert_eq!(arena.frames_in_use(), 12);
    }

    #[test]
    fn a_group_steps_over_reserved_frames() {
        let arena = arena(256, &[(P, P), (33 * P, 2 * P)]);
        for (page, frame) in [(0, 16), (GROUP, 48), (P, 17), (GROUP + P, 49)] {
            assert_eq!(arena.alloc_page(page).unwrap(), frame * P, "{page:#x}");
        }
    }

    #[test]
    fn a_frame_has_one_owner() {
        let arena = arena(256, &[(20 * P, P)]);
        let mut frames = std::collections::HashSet::new();
        for round in 0..3 {
            // Groups with a page each, the same pages again, and frames without a page.
            for group in 0..5 {
                let page = group * GROUP + round % 2 * P;
                assert!(frames.insert(arena.alloc_page(page).unwrap()));
                assert!(frames.insert(arena.alloc_zeroed().unwrap()));
            }
        }
        assert!(!frames.contains(&(20 * P)), "a reserved frame");
        assert_eq!(arena.frames_in_use(), 30);
    }

    /// The guest can use every frame, also those that wait for a page.
    #[test]
    fn an_arena_without_other_frames_gives_up_the_waiting_ones() {
        let arena = arena(64, &[]);
        let mut frames = std::collections::HashSet::new();
        for group in 0..4 {
            assert!(frames.insert(arena.alloc_page(group * GROUP).unwrap()));
        }
        while let Ok(frame) = arena.alloc_zeroed() {
            assert!(frames.insert(frame), "{frame:#x} twice");
        }
        assert_eq!(frames.len(), 64);
        assert!(arena.alloc_page(0).is_err());
        arena.free_all(frames.into_iter().collect());
        assert_eq!(arena.frames_in_use(), 0);
        assert!(arena.alloc_page(0).is_ok());
    }

    #[test]
    fn a_program_that_frees_its_memory_gets_the_same_frames_again() {
        let arena = arena(1024, &[]);
        let mut highest = 0;
        for round in 0..64 {
            let pages = (0..32).map(|index| (round * 64 + index) * P);
            let frames: Vec<u64> = pages.map(|page| arena.alloc_page(page).unwrap()).collect();
            if round == 0 {
                highest = *frames.iter().max().unwrap();
            }
            assert!(frames.iter().all(|&frame| frame <= highest + 2 * GROUP));
            arena.free_all(frames);
        }
    }

    #[test]
    fn a_recycled_frame_is_zero_again() {
        let arena = arena(64, &[]);
        let frame = arena.alloc_page(0).unwrap();
        arena.write(frame, &[0xA5; P as usize]);
        arena.free(frame);
        for page in 0..63 {
            let frame = arena.alloc_page(page * P).unwrap();
            let mut bytes = [1; P as usize];
            arena.read(frame, &mut bytes);
            assert_eq!(bytes, [0; P as usize], "{page}");
        }
    }
}
