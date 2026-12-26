//! The [copies](super::copies) of extension registers at each point of the
//! code.
//!
//! The register file in memory is always current, because every result is
//! stored there at once. So an exit or a call of the runtime needs no other
//! step, and a copy only saves the load that would follow.
//!
//! A host emitter keeps a [`CopyState`] beside its code. The state knows
//! what each host register for copies holds, here and at each label. It emits
//! nothing. Where the code has to load a copy first, it returns [`Fill`]s,
//! which the emitter has to place in their order.

use super::copies::{Access, Assignment, BlockCopies, View, ViewSet};
use super::emit::Label;

/// What a host register holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Copy {
    pub view: View,
    /// The bits above the view are zero.
    pub is_extended: bool,
}

impl Copy {
    /// Nothing is above a Q register.
    fn new(view: View, is_extended: bool) -> Self {
        Copy {
            view,
            is_extended: is_extended || view.words == 4,
        }
    }

    /// Whether code that relies on `other` can use this copy.
    fn serves_as(self, other: Copy) -> bool {
        self.view == other.view && self.is_extended >= other.is_extended
    }
}

/// A load of the host register `slot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Fill {
    pub slot: usize,
    pub view: View,
    /// The slot with another copy of the view, whose whole host register
    /// moves. Otherwise the view comes from memory and is extended by zeros.
    pub source: Option<usize>,
}

/// The loads after a call of the runtime.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ServiceFills {
    /// For both ways to go on.
    pub shared: Vec<Fill>,
    /// The further ones for starting over, and for going on.
    pub retry: Vec<Fill>,
    pub resume: Vec<Fill>,
}

type Slots<const N: usize> = [Option<Copy>; N];

/// The copies that both have in the same host registers.
fn common<const N: usize>(a: &Slots<N>, b: &Slots<N>) -> Slots<N> {
    let mut slots = *a;
    for (slot, other) in slots.iter_mut().zip(b) {
        *slot = match (*slot, *other) {
            (Some(a), Some(b)) if a.view == b.view => {
                Some(Copy::new(a.view, a.is_extended && b.is_extended))
            }
            _ => None,
        };
    }
    slots
}

/// What is known about the code at a label.
#[derive(Clone)]
struct LabelCopies<const N: usize> {
    /// The copies that the code relies on once the label is bound. Before,
    /// those that all jumps to it have in common.
    slots: Option<Slots<N>>,
    is_bound: bool,
    plan: Option<BlockCopies>,
}

impl<const N: usize> LabelCopies<N> {
    const UNKNOWN: Self = LabelCopies {
        slots: None,
        is_bound: false,
        plan: None,
    };

    /// The copies that the plan of a block wants at its start.
    fn planned_entry(&self) -> Option<Slots<N>> {
        let entry = self.plan.as_ref()?.entry.as_ref()?;
        let mut slots = [None; N];
        for &(index, view) in entry {
            slots[index] = Some(Copy::new(view, false));
        }
        Some(slots)
    }
}

/// The copies at the current point of the code in `N` host registers.
pub(super) struct CopyState<const N: usize> {
    slots: Slots<N>,
    /// The time of the last use of each host register.
    used: [u32; N],
    time: u32,
    /// The operands of the current instruction.
    is_operand: [bool; N],
    /// The host registers of the copies for the loops around the code.
    homes: Assignment,
    labels: Vec<LabelCopies<N>>,
    accesses: Vec<Access>,
}

impl<const N: usize> CopyState<N> {
    pub fn new() -> Self {
        CopyState {
            slots: [None; N],
            used: [0; N],
            time: 0,
            is_operand: [false; N],
            homes: Assignment::new(),
            labels: Vec::new(),
            accesses: Vec::new(),
        }
    }

    fn label(&mut self, label: Label) -> &mut LabelCopies<N> {
        if self.labels.len() <= label.0 {
            self.labels.resize(label.0 + 1, LabelCopies::UNKNOWN);
        }
        &mut self.labels[label.0]
    }

    /// Starts an instruction, whose operands can use any host register.
    pub fn begin_operands(&mut self) {
        self.is_operand = [false; N];
    }

    /// Notes a read of the register file for the plan.
    pub fn note_read(&mut self, view: View) {
        self.accesses.push(Access::Read(view));
    }

    /// The accesses since the last call.
    pub fn take_accesses(&mut self) -> Vec<Access> {
        std::mem::take(&mut self.accesses)
    }

    /// What a host register holds.
    pub fn get(&self, slot: usize) -> Option<Copy> {
        self.slots[slot]
    }

    /// The slot with a copy of `view` alone.
    pub fn exactly(&self, view: View) -> Option<usize> {
        self.slots
            .iter()
            .position(|slot| slot.is_some_and(|copy| copy.view == view))
    }

    /// The slot with a copy of `view`, or of a larger register that starts
    /// with it.
    pub fn holding(&self, view: View) -> Option<usize> {
        self.exactly(view).or_else(|| {
            self.slots.iter().position(|slot| {
                slot.is_some_and(|copy| copy.view.first == view.first && copy.view.contains(view))
            })
        })
    }

    /// The slot with words that contain `view` as one of the elements of its
    /// size. A list of S registers that starts with an odd one has the D
    /// registers in it across its elements.
    pub fn containing(&self, view: View) -> Option<(usize, View)> {
        self.slots.iter().enumerate().find_map(|(index, slot)| {
            let copy = slot.filter(|copy| {
                copy.view.contains(view) && (view.first - copy.view.first) % view.words == 0
            })?;
            Some((index, copy.view))
        })
    }

    /// Frees a host register for `view`: the one that the loops around have
    /// it in, or the one that has not been used for the longest time.
    pub fn allocate(&mut self, view: View) -> usize {
        let home = self
            .homes
            .iter()
            .find(|&&(slot, known)| known == view && !self.is_operand[slot]);
        let index = match home {
            Some(&(slot, _)) => slot,
            None => {
                let is_home = |index| self.homes.iter().any(|&(slot, _)| slot == index);
                // An instruction has far fewer operands than there are slots.
                (0..N)
                    .filter(|&index| !self.is_operand[index])
                    .min_by_key(|&index| {
                        (
                            is_home(index),
                            self.slots[index].is_some(),
                            self.used[index],
                        )
                    })
                    .unwrap_or(0)
            }
        };
        self.slots[index] = None;
        self.touch(index);
        index
    }

    /// Makes a slot the one used last.
    pub fn touch(&mut self, slot: usize) {
        self.time += 1;
        self.used[slot] = self.time;
    }

    /// Keeps a slot until the result of the current instruction.
    pub fn hold(&mut self, slot: usize) {
        self.touch(slot);
        self.is_operand[slot] = true;
    }

    /// Notes that a slot that [`Self::allocate`] has given has a copy of
    /// `view`, extended by zeros.
    pub fn loaded(&mut self, slot: usize, view: View) {
        self.slots[slot] = Some(Copy::new(view, true));
    }

    /// The slot for the copy of a result: `updated` if it has the old value
    /// of `view`, or another one that has it, or a free one. The operands are
    /// no longer needed.
    pub fn place_result(&mut self, view: View, updated: Option<usize>) -> usize {
        self.begin_operands();
        let has_view = |&slot: &usize| self.slots[slot].is_some_and(|copy| copy.view == view);
        match updated.filter(has_view).or_else(|| self.exactly(view)) {
            Some(slot) => {
                self.touch(slot);
                slot
            }
            None => self.allocate(view),
        }
    }

    /// Notes that `slot` has the new value of `view`, which is in memory.
    pub fn finish_result(&mut self, slot: usize, view: View, is_extended: bool) {
        self.accesses.push(Access::Write(view));
        self.invalidate(view, Some(slot));
        self.slots[slot] = Some(Copy::new(view, is_extended));
    }

    /// Ends the copies that share a word with `view`, which the code has
    /// written in memory only.
    pub fn written(&mut self, view: View) {
        self.accesses.push(Access::Write(view));
        self.invalidate(view, None);
    }

    /// Forgets the copies that share a word with `view`, except for `kept`.
    fn invalidate(&mut self, view: View, kept: Option<usize>) {
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if Some(index) != kept && slot.is_some_and(|copy| copy.view.overlaps(view)) {
                *slot = None;
            }
        }
    }

    /// Ends all copies, because the code has called the runtime or uses the
    /// host registers for something else.
    pub fn lose_all(&mut self) {
        self.accesses.push(Access::Runtime);
        self.slots = [None; N];
    }

    /// Gives the block at `label` its plan.
    pub fn plan(&mut self, label: Label, plan: BlockCopies) {
        self.label(label).plan = Some(plan);
    }

    /// Whether the code at a bound label relies on copies.
    pub fn relies_on_copies(&self, label: Label) -> bool {
        self.labels
            .get(label.0)
            .and_then(|label| label.slots.as_ref())
            .is_some_and(|slots| slots.iter().any(Option::is_some))
    }

    /// The loads that a jump to `label` needs before it.
    pub fn provide(&mut self, label: Label) -> Vec<Fill> {
        let current = self.slots;
        let target = self.label(label);
        let required = if target.is_bound {
            target.slots
        } else {
            target.planned_entry()
        };
        match required {
            Some(required) => self.load(&required),
            None => {
                let shared = target
                    .slots
                    .map_or(current, |slots| common(&slots, &current));
                target.slots = Some(shared);
                Vec::new()
            }
        }
    }

    /// Declares that a jump to `label` provides no copies.
    pub fn provide_nothing(&mut self, label: Label) {
        self.label(label).slots = Some([None; N]);
    }

    /// Starts the code at `label`, which has not been bound yet. Returns the
    /// loads for the preceding code, which runs into it if it
    /// `falls_through`.
    pub fn arrive(&mut self, label: Label, falls_through: bool) -> Vec<Fill> {
        let target = self.label(label);
        let entry = target.planned_entry();
        let plan = target.plan.clone();
        let from_jumps = target.slots;
        let mut fills = Vec::new();
        if let Some(entry) = entry {
            if falls_through {
                fills = self.load(&entry);
            }
            self.slots = entry;
        } else {
            let current = self.slots;
            self.slots = match from_jumps {
                Some(slots) if falls_through => common(&slots, &current),
                Some(slots) => slots,
                None if falls_through => current,
                None => [None; N],
            };
        }
        if let Some(plan) = plan {
            if let Some(live) = plan.live {
                self.drop_unused(&live);
            }
            self.homes = plan.homes;
        }
        self.rely(label);
        fills
    }

    /// Lets the code at `label`, which is here, rely on the current copies.
    pub fn rely(&mut self, label: Label) {
        let slots = self.slots;
        let target = self.label(label);
        target.slots = Some(slots);
        target.is_bound = true;
    }

    /// The loads after a call of the runtime that has ended all copies, for
    /// the code at two bound labels.
    pub fn after_service(&mut self, retry: Label, resume: Label) -> ServiceFills {
        let mut slots = |label| self.label(label).slots.unwrap_or([None; N]);
        let (at_retry, at_resume) = (slots(retry), slots(resume));
        let at_both = common(&at_retry, &at_resume);
        self.slots = [None; N];
        let shared = self.load(&at_both);
        let retry = self.load(&at_retry);
        self.slots = at_both;
        let resume = self.load(&at_resume);
        ServiceFills {
            shared,
            retry,
            resume,
        }
    }

    /// Forgets the copies that the code from here on does not read.
    fn drop_unused(&mut self, live: &ViewSet) {
        for slot in &mut self.slots {
            *slot = slot.filter(|copy| live.overlaps(copy.view));
        }
    }

    /// The loads of the `required` copies that are not in their host
    /// registers.
    fn load(&mut self, required: &Slots<N>) -> Vec<Fill> {
        let mut fills = Vec::new();
        for (slot, wanted) in required.iter().enumerate() {
            let Some(wanted) = *wanted else {
                continue;
            };
            let serves = |slot: &Option<Copy>| slot.is_some_and(|copy| copy.serves_as(wanted));
            if serves(&self.slots[slot]) {
                continue;
            }
            fills.push(Fill {
                slot,
                view: wanted.view,
                source: self.slots.iter().position(serves),
            });
            self.slots[slot] = Some(wanted);
        }
        fills
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S1: View = View { first: 1, words: 1 };
    const D0: View = View { first: 0, words: 2 };
    const D1: View = View { first: 2, words: 2 };
    const D2: View = View { first: 4, words: 2 };
    const Q0: View = View { first: 0, words: 4 };

    /// Puts the result of an instruction into a slot.
    fn write<const N: usize>(state: &mut CopyState<N>, view: View, is_extended: bool) -> usize {
        let slot = state.place_result(view, None);
        state.finish_result(slot, view, is_extended);
        slot
    }

    #[test]
    fn a_result_replaces_the_copies_of_its_words() {
        let mut state = CopyState::<4>::new();
        write(&mut state, D0, false);
        write(&mut state, D1, false);
        assert_eq!(state.containing(S1).unwrap().1, D0);
        write(&mut state, Q0, false);
        assert_eq!((state.exactly(D0), state.exactly(D1)), (None, None));
        let q0 = state.exactly(Q0).unwrap();
        assert!(state.get(q0).unwrap().is_extended);
        assert_eq!(state.holding(D0), Some(q0));
        assert_eq!(state.holding(D1), None);
        assert_eq!(state.containing(D1), Some((q0, Q0)));
        write(&mut state, S1, true);
        assert_eq!(state.containing(D0), None);
        state.written(D0);
        assert_eq!(state.exactly(S1), None);
        use Access::Write;
        let expected = [Write(D0), Write(D1), Write(Q0), Write(S1), Write(D0)];
        assert_eq!(state.take_accesses(), expected);
    }

    #[test]
    fn a_register_across_the_elements_of_a_list_is_not_in_its_copy() {
        let mut state = CopyState::<4>::new();
        let list = View { first: 1, words: 4 };
        write(&mut state, list, true);
        assert_eq!((state.holding(D1), state.containing(D1)), (None, None));
        let s2 = View { first: 2, words: 1 };
        assert_eq!(state.containing(s2).unwrap().1, list);
    }

    #[test]
    fn the_oldest_copy_makes_room() {
        let mut state = CopyState::<2>::new();
        let d0 = write(&mut state, D0, true);
        write(&mut state, D1, true);
        assert_eq!(write(&mut state, D2, true), d0);
        // An operand stays until the result.
        state.hold(state.exactly(D1).unwrap());
        assert_eq!(state.allocate(D0), d0);
        assert!(state.exactly(D1).is_some());
        // The code of an update has the result in the place of the old value.
        assert_eq!(state.place_result(D1, Some(1)), 1);
    }

    #[test]
    fn paths_that_join_have_their_common_copies() {
        let mut state = CopyState::<4>::new();
        let join = Label(0);
        let d0 = write(&mut state, D0, true);
        let d1 = write(&mut state, D1, true);
        assert_eq!(state.provide(join), []);
        state.written(D1);
        write(&mut state, D0, false);
        assert_eq!(state.arrive(join, true), []);
        assert_eq!(state.get(d1), None);
        let expected = Copy {
            view: D0,
            is_extended: false,
        };
        assert_eq!(state.get(d0), Some(expected));

        // A jump back loads what the code at the label relies on.
        state.lose_all();
        let from_memory = Fill {
            slot: d0,
            view: D0,
            source: None,
        };
        assert_eq!(state.provide(join), [from_memory]);
        assert!(state.relies_on_copies(join));

        // Code that only jumps lead to has their copies alone.
        let empty = Label(1);
        state.provide_nothing(empty);
        assert_eq!(state.arrive(empty, false), []);
        assert_eq!(state.exactly(D0), None);
        assert!(!state.relies_on_copies(empty));
    }

    #[test]
    fn a_loop_gets_the_copies_of_its_plan() {
        let mut state = CopyState::<4>::new();
        let start = Label(0);
        let entry = vec![(1, D0), (3, D1)];
        let plan = BlockCopies {
            entry: Some(entry.clone()),
            live: None,
            homes: entry,
        };
        state.plan(start, plan);
        let d1 = write(&mut state, D1, true);
        assert_eq!(d1, 0);
        let fill = |slot, view, source| Fill { slot, view, source };
        let expected = [fill(1, D0, None), fill(3, D1, Some(d1))];
        assert_eq!(state.arrive(start, true), expected);
        // The result goes where the loop starts with it.
        assert_eq!(write(&mut state, D0, false), 1);
        assert_eq!(state.provide(start), []);
    }

    #[test]
    fn the_runtime_leaves_no_copies() {
        let mut state = CopyState::<4>::new();
        let (retry, resume) = (Label(0), Label(1));
        let d0 = write(&mut state, D0, true);
        let d1 = write(&mut state, D1, true);
        state.rely(retry);
        state.written(D1);
        let d2 = write(&mut state, D2, true);
        state.rely(resume);
        let fill = |slot, view| Fill {
            slot,
            view,
            source: None,
        };
        let expected = ServiceFills {
            shared: vec![fill(d0, D0)],
            retry: vec![fill(d1, D1)],
            resume: vec![fill(d2, D2)],
        };
        assert_eq!(state.after_service(retry, resume), expected);
    }
}
