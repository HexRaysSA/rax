//! The changes of the mode and of the address translation that native code
//! makes itself.
//!
//! The state after such a change is a function of the state before it and of the
//! value that is written, so the runtime learns a [link](A32StateLink) whenever
//! it goes from one state to another that differs in nothing else. The link
//! holds as long as both states have their views with the same tables, which
//! [`Views::generation`](super::views::Views::generation) tells.

use super::config::{Fingerprint, TranslationState};
use rax_smir::abi::aarch32::links::{A32_LINKED_STATUS, A32Change, A32LinkTable, A32StateLink};
use rax_smir::abi::aarch32::region::A32TranslationTable;

/// Bits of an [origin](Links::origin) for the number of the state. The two bits
/// below have the change.
const NUMBER_BITS: u32 = 10;
const NUMBER_SHIFT: u32 = 2;
const EPOCH_SHIFT: u32 = NUMBER_SHIFT + NUMBER_BITS;
/// States that are told apart in one epoch.
const STATE_LIMIT: usize = 1 << NUMBER_BITS;
const EPOCH_LIMIT: u32 = 1 << (u32::BITS - EPOCH_SHIFT);

/// A table without translations. It takes the place of the tables that an open
/// reservation closes and of those that do not exist.
pub(super) struct ClosedTable(Box<A32TranslationTable>);

impl ClosedTable {
    pub(super) fn table(&self) -> *const A32TranslationTable {
        &*self.0
    }
}

impl Default for ClosedTable {
    fn default() -> Self {
        ClosedTable(Box::new(A32TranslationTable::EMPTY))
    }
}

/// A state of the CPU that native code runs in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct LinkedState {
    pub(super) fingerprint: Fingerprint,
    pub(super) context: usize,
    /// The index of its view.
    pub(super) view: usize,
    pub(super) translation: TranslationState,
}

/// The links between the states of one CPU.
pub(super) struct Links {
    table: Box<A32LinkTable>,
    /// Is part of each origin, so that the links from an earlier epoch are not
    /// found any more.
    epoch: u32,
    /// The generation of the views in this epoch.
    generation: u64,
    states: Vec<LinkedState>,
    /// The number of the state that was selected last.
    current: Option<usize>,
}

// SAFETY: only the pointers of `table` keep `Links` from being `Send`. The tables
// they lead to are owned by the same cache through boxes, so they do not move and
// go to the other thread with it. Only the native code of this cache follows them.
unsafe impl Send for Links {}
// SAFETY: a shared reference to `Links` follows none of these pointers. It gives
// their addresses at most, and native code needs the exclusive reference of the
// cache.
unsafe impl Sync for Links {}

impl Default for Links {
    fn default() -> Self {
        Links {
            table: Box::new(A32LinkTable::EMPTY),
            // No origin of an epoch is zero.
            epoch: 1,
            generation: 0,
            states: Vec::new(),
            current: None,
        }
    }
}

impl Links {
    pub(super) fn table(&self) -> *const A32LinkTable {
        &*self.table
    }

    /// The current state for native code, as the origin of links. `None` stands
    /// for one without any.
    pub(super) fn origin(&self) -> Option<u32> {
        Some(self.origin_of(self.current?))
    }

    fn origin_of(&self, number: usize) -> u32 {
        self.epoch << EPOCH_SHIFT | (number as u32) << NUMBER_SHIFT
    }

    pub(super) fn generation(&self) -> u64 {
        self.generation
    }

    /// Makes the state with this origin the current one, because native code has
    /// gone there.
    pub(super) fn follow(&mut self, origin: u32) -> Option<LinkedState> {
        let number = (origin >> NUMBER_SHIFT) as usize % STATE_LIMIT;
        if origin != self.origin_of(number) {
            return None;
        }
        let state = *self.states.get(number)?;
        self.current = Some(number);
        Some(state)
    }

    /// Whether `state` is the current one and has not changed its tables.
    pub(super) fn is_current(&self, state: &LinkedState, generation: u64) -> bool {
        let known = self.current.and_then(|current| self.states.get(current));
        self.generation == generation && known == Some(state)
    }

    /// Makes `state` the current one. If one change leads there from the state
    /// before it, returns the key of the link. `status` is the CPSR.
    pub(super) fn select(
        &mut self,
        state: LinkedState,
        generation: u64,
        status: u32,
    ) -> Option<u64> {
        if self.generation != generation || self.states.len() >= STATE_LIMIT {
            self.begin_epoch();
            self.generation = generation;
        }
        let known = self.states.iter().position(|known| *known == state);
        let number = known.unwrap_or_else(|| {
            self.states.push(state);
            self.states.len() - 1
        });
        let previous = self.current.replace(number)?;
        let (change, value) = change_between(&self.states[previous], &state, status)?;
        Some(A32StateLink::key(self.origin_of(previous), change, value))
    }

    /// Has no state as the current one, because native code cannot leave it by
    /// a link.
    pub(super) fn forget_current(&mut self) {
        self.current = None;
    }

    /// Makes `link` the first of its set. The one that was there becomes the
    /// second, unless it is the same or from an earlier epoch.
    pub(super) fn install(&mut self, link: A32StateLink) {
        let epoch = self.epoch;
        let is_live = |link: &A32StateLink| (link.key >> 32) as u32 >> EPOCH_SHIFT == epoch;
        let [first, second] = &mut self.table.sets[A32LinkTable::set(link.key)];
        if first.key != link.key && is_live(first) {
            *second = *first;
        }
        *first = link;
    }

    fn begin_epoch(&mut self) {
        self.states.clear();
        self.current = None;
        self.epoch += 1;
        if self.epoch == EPOCH_LIMIT {
            self.epoch = 1;
            *self.table = A32LinkTable::EMPTY;
        }
    }
}

/// The change that leads from `first` to `second`, whose CPSR is `status`, and
/// its value. Native code writes no other register at the same time.
fn change_between(
    first: &LinkedState,
    second: &LinkedState,
    status: u32,
) -> Option<(A32Change, u32)> {
    /// CPSR.M and CPSR.E.
    const MODE_AND_ORDER: u32 = 0x21f;
    if first.translation == second.translation {
        let value = status & A32_LINKED_STATUS;
        let is_plain = value & !MODE_AND_ORDER == 0;
        let is_same_cpu = first.fingerprint.differs_in_mode_only(&second.fingerprint);
        return (is_plain && is_same_cpu).then_some((A32Change::Mode, value));
    }
    if first.fingerprint != second.fingerprint {
        return None;
    }
    let [before, after] = [first.translation, second.translation];
    let written = [
        (
            A32Change::DomainAccess,
            TranslationState {
                dacr: after.dacr,
                ..before
            },
            u64::from(after.dacr),
        ),
        (
            A32Change::TranslationTable,
            TranslationState {
                ttbr: [after.ttbr[0], before.ttbr[1]],
                ..before
            },
            after.ttbr[0],
        ),
        (
            A32Change::ContextId,
            TranslationState {
                context_id: after.context_id,
                ..before
            },
            u64::from(after.context_id),
        ),
    ];
    written.into_iter().find_map(|(change, state, value)| {
        // Native code clears the upper half of TTBR0.
        let value = u32::try_from(value).ok()?;
        (state == after).then_some((change, value))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aarch32::cpu::Armv7Cpu;

    fn state(mode: u8, dacr: u32) -> LinkedState {
        let mut cpu = Armv7Cpu::new();
        cpu.cpsr.mode = mode;
        LinkedState {
            fingerprint: Fingerprint::of_cpu(&cpu, false),
            context: 0,
            view: 0,
            translation: TranslationState {
                dacr,
                ..TranslationState::default()
            },
        }
    }

    #[test]
    fn a_link_leads_to_a_state_that_differs_in_one_thing() {
        let mut links = Links::default();
        let [user, supervisor] = [0x10, 0x13];
        assert_eq!(
            links.select(state(user, 1), 0, 0x10),
            None,
            "the first state"
        );
        let from_user = links.origin().expect("a state");
        let key = links.select(state(supervisor, 1), 0, 0x8000_0193);
        assert_eq!(
            key,
            Some(A32StateLink::key(from_user, A32Change::Mode, 0x13))
        );
        let from_supervisor = links.origin().expect("a state");
        let key = links.select(state(supervisor, 5), 0, 0x13);
        let expected = A32StateLink::key(from_supervisor, A32Change::DomainAccess, 5);
        assert_eq!(key, Some(expected));
        assert_eq!(links.select(state(user, 1), 0, 0x10), None, "two changes");
        assert_eq!(links.origin(), Some(from_user));
        assert_eq!(links.follow(from_supervisor), Some(state(supervisor, 1)));
        assert_eq!(links.origin(), Some(from_supervisor));

        // The state of an IT block is part of the jump target, not of the key.
        let key = links.select(state(user, 1), 0, 0x0200_0030);
        let expected = A32StateLink::key(from_supervisor, A32Change::Mode, 0x10);
        assert_eq!(key, Some(expected));

        // The CPU executes nothing with CPSR.IL.
        let status = 1 << 20 | 0x13;
        assert_eq!(links.select(state(supervisor, 1), 0, status), None);
    }

    #[test]
    fn other_tables_end_all_links() {
        let mut links = Links::default();
        links.select(state(0x10, 1), 0, 0x10);
        let before = links.origin().expect("a state");
        assert!(links.is_current(&state(0x10, 1), 0));
        assert!(!links.is_current(&state(0x10, 1), 1));
        assert_eq!(links.select(state(0x13, 1), 1, 0x13), None);
        assert_eq!(links.follow(before), None);
        assert_ne!(links.origin(), Some(before));
        assert_ne!(links.origin(), None);
    }

    #[test]
    fn epochs_that_come_again_find_no_old_link() {
        let mut links = Links {
            epoch: EPOCH_LIMIT - 1,
            ..Links::default()
        };
        links.install(A32StateLink {
            key: 7,
            ..A32StateLink::EMPTY
        });
        links.begin_epoch();
        assert_eq!(links.epoch, 1);
        let mut sets = links.table.sets.iter().flatten();
        assert!(sets.all(|link| link.key == u64::MAX));
    }

    #[test]
    fn a_set_has_the_last_two_links() {
        let mut links = Links::default();
        links.select(state(0x13, 1), 0, 0x13);
        let origin = links.origin().expect("a state");
        let key = |value| A32StateLink::key(origin, A32Change::DomainAccess, value);
        let set = A32LinkTable::set(key(0));
        let mut same_set = (1..).filter(|&value| A32LinkTable::set(key(value)) == set);
        let keys = [0, same_set.next().unwrap(), same_set.next().unwrap()].map(key);
        let mut install = |key| {
            links.install(A32StateLink {
                key,
                ..A32StateLink::EMPTY
            });
            links.table.sets[set].map(|link| link.key)
        };
        assert_eq!(install(keys[0]), [keys[0], u64::MAX]);
        assert_eq!(install(keys[1]), [keys[1], keys[0]]);
        assert_eq!(install(keys[1]), [keys[1], keys[0]]);
        assert_eq!(install(keys[0]), [keys[0], keys[1]]);
        assert_eq!(install(keys[2]), [keys[2], keys[0]]);
        links.begin_epoch();
        let later = A32StateLink::key(links.origin_of(0), A32Change::Mode, 0x13);
        links.install(A32StateLink {
            key: later,
            ..A32StateLink::EMPTY
        });
        let sets = &links.table.sets;
        assert_eq!(sets[A32LinkTable::set(later)][0].key, later);
    }

    #[test]
    fn states_beyond_the_limit_begin_an_epoch() {
        let mut links = Links::default();
        for number in 0..STATE_LIMIT as u32 + 1 {
            links.select(state(0x13, number), 0, 0x13);
            let origin = links.origin().expect("a state");
            assert_eq!(links.follow(origin), Some(state(0x13, number)));
        }
        assert_eq!(links.states.len(), 1);
    }
}
