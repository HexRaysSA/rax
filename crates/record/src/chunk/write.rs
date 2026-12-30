//! Writes the streams of a chunk.

use super::catalog::NONE;
use super::encode::PageUse;
use super::event::Event;
use super::fit::Fitting;
use super::{LONG_CHOICE, VALUE_CLASSES, stream};
use crate::column;
use crate::page::PageBuilder;
use crate::wire::{put_signed, put_varint};
use std::cmp::Reverse;

/// Gaps between page numbers, with the uses of the page in the low bits.
pub(crate) fn put_pages(pages: &[PageUse]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut next = 0;
    for page in pages {
        put_varint(&mut bytes, (page.number - next) << 2 | u64::from(page.uses));
        next = page.number + 1;
    }
    bytes
}

/// A group that follows another one.
#[derive(Clone, Copy, Debug)]
struct Follower {
    group: u32,
    count: u32,
    /// The next follower of the same group, or [`NONE`].
    next: u32,
    /// Its place in the order of their frequency, or [`NONE`] if it is the only
    /// one.
    choice: u32,
}

/// The first two followers of a group and their positions. Most branches have no
/// others.
#[derive(Clone, Copy, Debug)]
struct Branch {
    groups: [u32; 2],
    at: [u32; 2],
}

const NO_BRANCH: Branch = Branch {
    groups: [NONE; 2],
    at: [NONE; 2],
};

/// The transitions between the groups of a path.
#[derive(Debug, Default)]
pub(super) struct Followers {
    all: Vec<Follower>,
    /// One for each group.
    branches: Vec<Branch>,
    /// For every transition, the position of the follower.
    taken: Vec<u32>,
}

impl Followers {
    fn count(&mut self, groups: usize, path: &[u32]) {
        self.all.clear();
        self.branches.clear();
        self.branches.resize(groups, NO_BRANCH);
        self.taken.clear();
        let mut taken = std::mem::take(&mut self.taken);
        taken.extend(path.windows(2).map(|pair| {
            let branch = &self.branches[pair[0] as usize];
            let is_second = branch.groups[0] != pair[1];
            let at = if branch.groups[usize::from(is_second)] == pair[1] {
                branch.at[usize::from(is_second)]
            } else {
                self.find(pair[0], pair[1])
            };
            self.all[at as usize].count += 1;
            at
        }));
        self.taken = taken;
    }

    /// Finds or adds a follower that is not one of the first two.
    fn find(&mut self, from: u32, to: u32) -> u32 {
        let branch = &mut self.branches[from as usize];
        let new = self.all.len() as u32;
        let follower = Follower {
            group: to,
            count: 0,
            next: NONE,
            choice: NONE,
        };
        if let Some(free) = branch.at.iter().position(|at| *at == NONE) {
            self.all.push(follower);
            branch.groups[free] = to;
            branch.at[free] = new;
            if free == 1 {
                self.all[branch.at[0] as usize].next = new;
            }
            return new;
        }
        // The others follow the second one, the latest first.
        let second = branch.at[1] as usize;
        let (mut previous, mut at) = (second, self.all[second].next);
        while at != NONE && self.all[at as usize].group != to {
            (previous, at) = (at as usize, self.all[at as usize].next);
        }
        if at == NONE {
            at = new;
            self.all.push(follower);
        } else {
            self.all[previous].next = self.all[at as usize].next;
        }
        self.all[at as usize].next = self.all[second].next;
        self.all[second].next = at;
        at
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Random;
    use std::collections::HashMap;

    #[test]
    fn every_transition_is_counted_once() {
        let mut random = Random(3);
        let mut followers = Followers::default();
        for groups in [1, 2, 3, 40] {
            let path: Vec<u32> = (0..2000)
                .map(|_| (random.below(groups) * random.below(3) / 2) as u32)
                .collect();
            followers.count(groups, &path);
            let mut counts: HashMap<(u32, u32), u32> = HashMap::new();
            for (pair, at) in path.windows(2).zip(&followers.taken) {
                *counts.entry((pair[0], pair[1])).or_default() += 1;
                assert_eq!(followers.all[*at as usize].group, pair[1]);
            }
            let mut listed = HashMap::new();
            for (from, branch) in (0..).zip(&followers.branches) {
                let mut at = branch.at[0];
                while at != NONE {
                    let follower = &followers.all[at as usize];
                    let before = listed.insert((from, follower.group), follower.count);
                    assert_eq!(before, None);
                    at = follower.next;
                }
            }
            assert_eq!(listed, counts);
        }
    }
}

/// Writes the sequence of groups. `order` has the groups in the order of their
/// forms and `local` the position of each group in it.
#[inline(never)]
pub(super) fn put_path(
    page: &mut PageBuilder,
    followers: &mut Followers,
    order: &[(u32, u32)],
    local: &[u32],
    path: &[u32],
) {
    let mut ids = Vec::new();
    let mut next = 0;
    put_varint(&mut ids, order.len() as u64);
    for (form, _) in order {
        put_varint(&mut ids, u64::from(form - next));
        next = form + 1;
    }
    page.stream(stream::FORMS, ids);

    followers.count(order.len(), path);
    let mut edges = Vec::new();
    let mut list: Vec<(Reverse<u32>, u32, u32)> = Vec::new();
    for (from, (_, group)) in order.iter().enumerate() {
        list.clear();
        let mut at = followers.branches[*group as usize].at[0];
        while at != NONE {
            let follower = &followers.all[at as usize];
            let to = local[follower.group as usize];
            list.push((Reverse(follower.count), to, at));
            at = follower.next;
        }
        list.sort_unstable();
        match list[..] {
            [] => put_varint(&mut edges, 0),
            [(_, to, _)] if to as usize == from + 1 => put_varint(&mut edges, 0),
            _ => {
                put_varint(&mut edges, list.len() as u64);
                for (choice, (_, to, at)) in (0..).zip(&list) {
                    put_signed(&mut edges, i64::from(*to) - from as i64);
                    if list.len() > 1 {
                        followers.all[*at as usize].choice = choice;
                    }
                }
            }
        }
    }
    page.stream(stream::EDGES, edges);
    let mut choices = Vec::new();
    for at in &followers.taken {
        let choice = followers.all[*at as usize].choice;
        if choice < u32::from(LONG_CHOICE) {
            choices.push(choice as u8);
        } else if choice != NONE {
            choices.push(LONG_CHOICE);
            put_varint(&mut choices, u64::from(choice - u32::from(LONG_CHOICE)));
        }
    }
    page.stream(stream::CHOICES, choices);
}

pub(crate) fn put_events(page: &mut PageBuilder, events: &[(u32, Event)]) {
    let mut positions = Vec::new();
    let mut codes = Vec::new();
    let mut data = Vec::new();
    let mut previous = 0;
    for (position, event) in events {
        put_varint(&mut positions, u64::from(position - previous));
        previous = *position;
        let start = data.len();
        event.encode(&mut data);
        put_varint(&mut codes, u64::from(event.code()));
        put_varint(&mut codes, (data.len() - start) as u64);
    }
    page.stream(stream::EVENT_POSITIONS, positions);
    page.stream(stream::EVENT_CODES, codes);
    page.stream(stream::EVENT_DATA, data);
}

/// Writes the values that the rules do not reproduce.
#[inline(never)]
pub(super) fn put_values(page: &mut PageBuilder, fitting: &Fitting, order: &[(u32, u32)]) {
    let mut directory = Vec::new();
    let mut positions = Vec::new();
    let mut values: [Vec<u8>; VALUE_CLASSES] = Default::default();
    let mut column_values = Vec::new();
    let mut skipped = 0;
    for (_, group) in order {
        let fit = &fitting.fits[*group as usize];
        let mut next = 0;
        for column in &fitting.columns[fit.columns.clone()] {
            let (value, misses) = (usize::from(column.value), &column.misses);
            put_varint(&mut directory, (skipped + value - next) as u64);
            (skipped, next) = (0, value + 1);
            fitting
                .trial
                .stored(&fitting.rows, &fit.block, value, misses, &mut column_values);
            let out = &mut values[usize::from(column.class)];
            let start = out.len();
            directory.push(column::encode(&column_values, out) as u8);
            put_varint(&mut directory, column_values.len() as u64);
            put_varint(&mut directory, (out.len() - start) as u64);
            if !column.has_rule {
                continue;
            }
            let others = fitting.trial.others(misses);
            put_varint(&mut directory, others.len() as u64);
            let mut next = 0;
            for position in others {
                put_varint(&mut positions, u64::from(position - next));
                next = position + 1;
            }
        }
        skipped += fit.values - next;
    }
    page.stream(stream::COLUMNS, directory);
    page.stream(stream::POSITIONS, positions);
    for (class, bytes) in values.into_iter().enumerate() {
        page.stream(stream::VALUES + class as u16, bytes);
    }
}
