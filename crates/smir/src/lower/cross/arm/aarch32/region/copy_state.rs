//! The [copies](super::copies) of extension registers at each point of the
//! code.
//!
//! Each word of the register file is current in memory, unless a copy with it
//! is ahead. Such a copy has to be stored before the runtime or the code after
//! the region sees the memory, before the code itself reads the word there and
//! before the copy ends. A write that covers the whole copy needs no store. All
//! copies of a word have its current value.
//!
//! A host emitter keeps a [`CopyState`] beside its code. The state knows
//! what each host register for copies holds, here and at each label. It emits
//! nothing. Where the code has to store or load a copy first, it returns
//! [`Store`]s and [`Fill`]s, which the emitter has to place in their order.
//!
//! What the code before a label provides is only known once the label is there.
//! So each jump to it goes to a label of its own at first. [`CopyState::arrive`]
//! decides which copies remain, and whether a jump has to store others on its
//! way.

use super::copies::{Access, Assignment, BlockCopies, View, ViewSet};
use super::emit::Label;

/// What a host register holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Copy {
    pub view: View,
    /// The bits above the view are zero.
    pub is_extended: bool,
    /// The register file in memory can have an older value.
    pub is_ahead: bool,
}

impl Copy {
    /// Nothing is above a Q register.
    fn new(view: View, is_extended: bool, is_ahead: bool) -> Self {
        Copy {
            view,
            is_extended: is_extended || view.words == 4,
            is_ahead,
        }
    }

    /// Whether code that relies on `other` can use the value of this copy.
    fn serves_as(self, other: Copy) -> bool {
        self.view == other.view && self.is_extended >= other.is_extended
    }

    /// Whether a move of the whole host register makes the copy `other`.
    fn starts_with(self, other: Copy) -> bool {
        let is_start = self.view.first == other.view.first && self.view.contains(other.view);
        self.serves_as(other) || is_start && !other.is_extended
    }
}

/// A store of the host register `slot` to the place of `view` in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Store {
    pub slot: usize,
    pub view: View,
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

/// The code between two points with different copies.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Transition {
    /// Come before all fills.
    pub stores: Vec<Store>,
    pub fills: Vec<Fill>,
}

impl Transition {
    pub fn is_empty(&self) -> bool {
        self.stores.is_empty() && self.fills.is_empty()
    }
}

impl From<Vec<Store>> for Transition {
    fn from(stores: Vec<Store>) -> Self {
        Transition {
            stores,
            fills: Vec::new(),
        }
    }
}

/// What the emitter has to do at a label.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Arrival {
    /// For the preceding code, if it runs into the label.
    pub transition: Transition,
    /// The labels of jumps that lead straight here.
    pub here: Vec<Label>,
    /// The labels of jumps that have to store copies on their way.
    pub detours: Vec<(Label, Vec<Store>)>,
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
            (Some(a), Some(b)) if a.view == b.view => Some(Copy::new(
                a.view,
                a.is_extended && b.is_extended,
                a.is_ahead || b.is_ahead,
            )),
            _ => None,
        };
    }
    slots
}

/// The stores of the copies in `slots` that are ahead, except for those that
/// are also in `kept`.
fn stores_of_others<const N: usize>(slots: &Slots<N>, kept: &Slots<N>) -> Vec<Store> {
    let is_kept = |slot: usize, copy: Copy| {
        kept[slot].is_some_and(|other| other.view == copy.view && other.is_ahead)
    };
    slots
        .iter()
        .enumerate()
        .filter_map(|(slot, copy)| {
            let copy = copy.filter(|copy| copy.is_ahead && !is_kept(slot, *copy))?;
            let view = copy.view;
            Some(Store { slot, view })
        })
        .collect()
}

/// What is known about the code at a label.
#[derive(Clone)]
struct LabelCopies<const N: usize> {
    /// The copies that the code relies on once the label is bound. Before,
    /// those that all jumps straight to it have in common.
    slots: Option<Slots<N>>,
    is_bound: bool,
    plan: Option<BlockCopies>,
    /// The other jumps to a label that has not been bound yet: a label for each
    /// and the copies there.
    jumps: Vec<(Label, Slots<N>)>,
}

impl<const N: usize> LabelCopies<N> {
    const UNKNOWN: Self = LabelCopies {
        slots: None,
        is_bound: false,
        plan: None,
        jumps: Vec::new(),
    };

    /// The copies that the plan of a block wants at its start.
    fn planned_entry(&self) -> Option<Slots<N>> {
        let plan = self.plan.as_ref()?;
        let mut slots = [None; N];
        for &(index, view) in plan.entry.as_ref()? {
            slots[index] = Some(Copy::new(view, false, plan.can_be_ahead(view)));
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
    /// The number of the block that the code belongs to.
    block: usize,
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
            block: 0,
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
    /// it in, or the one that has not been used for the longest time. The store
    /// has to come before the code changes the register.
    pub fn allocate(&mut self, view: View) -> (usize, Option<Store>) {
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
        let displaced = self.slots[index].take().filter(|copy| copy.is_ahead);
        self.touch(index);
        let store = displaced.map(|copy| Store {
            slot: index,
            view: copy.view,
        });
        (index, store)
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
        self.slots[slot] = Some(Copy::new(view, true, false));
    }

    /// The stores before the code reads `view` in memory.
    pub fn settle(&mut self, view: View) -> Vec<Store> {
        self.settle_if(|copy| copy.view.overlaps(view))
    }

    /// The stores before the runtime or the code after the region reads the
    /// memory.
    pub fn settle_all(&mut self) -> Vec<Store> {
        self.settle_if(|_| true)
    }

    fn settle_if(&mut self, is_wanted: impl Fn(Copy) -> bool) -> Vec<Store> {
        let mut stores = Vec::new();
        for (slot, copy) in self.slots.iter_mut().enumerate() {
            if let Some(copy) = copy
                && copy.is_ahead
                && is_wanted(*copy)
            {
                copy.is_ahead = false;
                let view = copy.view;
                stores.push(Store { slot, view });
            }
        }
        stores
    }

    /// The stores with which code at this point can leave for the runtime,
    /// while the code after it keeps its copies.
    pub fn ahead(&self) -> Vec<Store> {
        stores_of_others(&self.slots, &[None; N])
    }

    /// The stores before the code writes `view`: those of the copies that also
    /// have other words. Of a register whose upper half the code writes, the
    /// lower half remains.
    pub fn make_room(&mut self, view: View) -> Vec<Store> {
        for slot in self.slots.iter_mut() {
            let Some(copy) = slot.filter(|copy| copy.is_ahead) else {
                continue;
            };
            if let Some((lower, upper)) = copy.view.halves()
                && upper == view
            {
                *slot = Some(Copy::new(lower, false, true));
            }
        }
        self.settle_if(|copy| copy.view.overlaps(view) && !view.contains(copy.view))
    }

    /// Whether a copy shares a word with `view`.
    pub fn touches(&self, view: View) -> bool {
        let shares_word = |copy: Copy| copy.view.overlaps(view);
        self.slots.iter().any(|copy| copy.is_some_and(shares_word))
    }

    /// Ends the copies of registers in `view`, all of which the code is about to
    /// write.
    pub fn discard(&mut self, view: View) {
        for slot in &mut self.slots {
            *slot = slot.filter(|copy| !view.contains(copy.view));
        }
    }

    /// The slot for the copy of a result: `updated` if it has the old value
    /// of `view` or is free, or another one that has the old value, or a free
    /// one. The operands are no longer needed.
    pub fn place_result(&mut self, view: View, updated: Option<usize>) -> (usize, Option<Store>) {
        self.begin_operands();
        self.place(view, updated)
    }

    /// The slot for the second result of an instruction that also writes the
    /// slot `first`.
    pub fn place_second_result(&mut self, view: View, first: usize) -> (usize, Option<Store>) {
        self.begin_operands();
        self.hold(first);
        self.place(view, None)
    }

    fn place(&mut self, view: View, updated: Option<usize>) -> (usize, Option<Store>) {
        let can_have_view = |&slot: &usize| self.slots[slot].is_none_or(|copy| copy.view == view);
        match updated.filter(can_have_view).or_else(|| self.exactly(view)) {
            Some(slot) => {
                self.touch(slot);
                (slot, None)
            }
            None => self.allocate(view),
        }
    }

    /// Notes that `slot` has the new value of `view`. The value is also in
    /// memory unless the copy `is_ahead`.
    pub fn finish_result(&mut self, slot: usize, view: View, is_extended: bool, is_ahead: bool) {
        self.accesses.push(Access::Write(view));
        self.invalidate(view, Some(slot));
        self.slots[slot] = Some(Copy::new(view, is_extended, is_ahead));
    }

    /// Ends the copies that share a word with `view`, which the code has
    /// written in memory only.
    pub fn written(&mut self, view: View) {
        self.accesses.push(Access::Write(view));
        self.invalidate(view, None);
    }

    /// The slots of the copies with a word of which the code writes a part. It
    /// has to do that in all of them, and in memory if there are none.
    pub fn update(&mut self, word: View) -> Vec<usize> {
        self.accesses.push(Access::Update(word));
        let mut slots = Vec::new();
        let mut is_ahead = false;
        for (slot, copy) in self.slots.iter().enumerate() {
            if let Some(copy) = copy.filter(|copy| copy.view.contains(word)) {
                slots.push(slot);
                is_ahead |= copy.is_ahead;
            }
        }
        if !is_ahead
            && let Some(&first) = slots.first()
            && let Some(copy) = &mut self.slots[first]
        {
            copy.is_ahead = true;
        }
        slots
    }

    /// Forgets the copies that share a word with `view`, except for `kept`.
    fn invalidate(&mut self, view: View, kept: Option<usize>) {
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if Some(index) != kept && slot.is_some_and(|copy| copy.view.overlaps(view)) {
                debug_assert!(slot.is_none_or(|c| !c.is_ahead || view.contains(c.view)));
                *slot = None;
            }
        }
    }

    /// Ends all copies, because the code has called the runtime or uses the
    /// host registers for something else. The memory has to be current.
    pub fn lose_all(&mut self) {
        debug_assert!(self.ahead().is_empty());
        self.accesses.push(Access::Runtime);
        self.slots = [None; N];
    }

    /// Starts code that no preceding code runs into and that has no copies.
    pub fn start_over(&mut self) {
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

    /// Whether it is not known yet what the code at `label` relies on. Then a
    /// jump there can keep all copies. [`Self::note_jump`] takes it.
    pub fn is_undecided(&mut self, label: Label) -> bool {
        let target = self.label(label);
        !target.is_bound && target.planned_entry().is_none()
    }

    /// Whether a jump to `label` from here most likely starts the next iteration
    /// of a loop.
    pub fn is_likely(&mut self, label: Label) -> bool {
        let block = self.block;
        let plan = &self.label(label).plan;
        plan.as_ref()
            .is_some_and(|plan| plan.repeated_by == Some(block))
    }

    /// The code for a jump to `label` on a way of its own, while the code
    /// after the jump keeps its copies.
    pub fn provide_aside(&mut self, label: Label) -> Transition {
        let slots = self.slots;
        let transition = self.provide(label);
        self.slots = slots;
        transition
    }

    /// Notes a jump from here to a label that [is
    /// undecided](Self::is_undecided). It goes to the label `jump`, which
    /// [`Self::arrive`] places.
    pub fn note_jump(&mut self, label: Label, jump: Label) {
        let current = self.slots;
        self.label(label).jumps.push((jump, current));
    }

    /// The code that a jump straight to `label` needs before it.
    pub fn provide(&mut self, label: Label) -> Transition {
        let target = self.label(label);
        let required = if target.is_bound {
            target.slots
        } else {
            target.planned_entry()
        };
        if let Some(required) = required {
            return self.change_to(&required);
        }
        let stores = self.settle_all();
        let current = self.slots;
        let target = self.label(label);
        target.slots = Some(
            target
                .slots
                .map_or(current, |slots| common(&slots, &current)),
        );
        stores.into()
    }

    /// Declares that a jump to `label` provides no copies. None may be ahead
    /// there.
    pub fn provide_nothing(&mut self, label: Label) {
        self.label(label).slots = Some([None; N]);
    }

    /// Starts the code at `label`, which has not been bound yet. The preceding
    /// code runs into it if it `falls_through`.
    pub fn arrive(&mut self, label: Label, falls_through: bool) -> Arrival {
        let current = self.slots;
        let target = self.label(label);
        let entry = target.planned_entry();
        let plan = target.plan.clone();
        let jumps = std::mem::take(&mut target.jumps);
        let from_direct_jumps = target.slots;
        let mut arrival = Arrival::default();
        if let Some(entry) = entry {
            debug_assert!(jumps.is_empty());
            if falls_through {
                arrival.transition = self.change_to(&entry);
            }
            self.slots = entry;
        } else {
            let slots = jumps
                .iter()
                .map(|(_, slots)| *slots)
                .chain(from_direct_jumps)
                .chain(falls_through.then_some(current))
                .reduce(|a, b| common(&a, &b))
                .unwrap_or([None; N]);
            if falls_through {
                arrival.transition.stores = stores_of_others(&current, &slots);
            }
            for (jump, before) in jumps {
                let stores = stores_of_others(&before, &slots);
                if stores.is_empty() {
                    arrival.here.push(jump);
                } else {
                    arrival.detours.push((jump, stores));
                }
            }
            self.slots = slots;
        }
        if let Some(plan) = plan {
            if let Some(live) = plan.live {
                self.drop_unused(&live);
            }
            self.homes = plan.homes;
            self.block = plan.index;
        }
        self.rely(label);
        arrival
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
        self.slots = [None; N];
        let shared = self.change_to(&common(&at_retry, &at_resume)).fills;
        let loaded = self.slots;
        let retry = self.change_to(&at_retry).fills;
        self.slots = loaded;
        let resume = self.change_to(&at_resume).fills;
        ServiceFills {
            shared,
            retry,
            resume,
        }
    }

    /// Forgets the copies that the code from here on does not read, unless they
    /// are ahead.
    fn drop_unused(&mut self, live: &ViewSet) {
        for slot in &mut self.slots {
            *slot = slot.filter(|copy| copy.is_ahead || live.overlaps(copy.view));
        }
    }

    /// The code after which the `required` copies are in their host registers
    /// and no others are ahead.
    fn change_to(&mut self, required: &Slots<N>) -> Transition {
        let is_served = |slot: usize, copy: Copy| {
            required[slot].is_some_and(|wanted| copy.serves_as(wanted) && wanted.is_ahead)
        };
        let mut stores = Vec::new();
        for (slot, copy) in self.slots.iter_mut().enumerate() {
            if let Some(copy) = copy
                && copy.is_ahead
                && !is_served(slot, *copy)
            {
                copy.is_ahead = false;
                let view = copy.view;
                stores.push(Store { slot, view });
            }
        }
        let mut fills = Vec::new();
        for (slot, wanted) in required.iter().enumerate() {
            let Some(wanted) = *wanted else {
                continue;
            };
            if self.slots[slot].is_some_and(|copy| copy.serves_as(wanted)) {
                continue;
            }
            let source = self
                .slots
                .iter()
                .position(|copy| copy.is_some_and(|copy| copy.starts_with(wanted)));
            let view = wanted.view;
            if source.is_none() {
                stores.extend(self.settle(view));
            }
            fills.push(Fill { slot, view, source });
            self.slots[slot] = Some(Copy {
                is_ahead: false,
                ..wanted
            });
        }
        Transition { stores, fills }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S0: View = View { first: 0, words: 1 };
    const S1: View = View { first: 1, words: 1 };
    const D0: View = View { first: 0, words: 2 };
    const D1: View = View { first: 2, words: 2 };
    const D2: View = View { first: 4, words: 2 };
    const Q0: View = View { first: 0, words: 4 };

    /// Puts the result of an instruction into a slot and into memory.
    fn write<const N: usize>(state: &mut CopyState<N>, view: View, is_extended: bool) -> usize {
        assert_eq!(state.make_room(view), []);
        let (slot, store) = state.place_result(view, None);
        assert_eq!(store, None);
        state.finish_result(slot, view, is_extended, false);
        slot
    }

    /// Puts the result of an instruction into a slot only.
    fn write_ahead<const N: usize>(state: &mut CopyState<N>, view: View) -> (usize, Vec<Store>) {
        let mut stores = state.make_room(view);
        let (slot, store) = state.place_result(view, None);
        stores.extend(store);
        state.finish_result(slot, view, true, true);
        (slot, stores)
    }

    fn store(slot: usize, view: View) -> Store {
        Store { slot, view }
    }

    fn only_fills(fills: Vec<Fill>) -> Transition {
        Transition {
            stores: Vec::new(),
            fills,
        }
    }

    /// Starts the code at `label`, before which no copy has to be stored.
    fn arrive<const N: usize>(
        state: &mut CopyState<N>,
        label: Label,
        falls_through: bool,
    ) -> Vec<Fill> {
        let arrival = state.arrive(label, falls_through);
        assert_eq!(arrival.transition.stores, []);
        assert_eq!((arrival.here, arrival.detours), (vec![], vec![]));
        arrival.transition.fills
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
        assert_eq!(state.allocate(D0), (d0, None));
        assert!(state.exactly(D1).is_some());
        // The code of an update has the result in the place of the old value.
        assert_eq!(state.place_result(D1, Some(1)), (1, None));
    }

    #[test]
    fn two_results_of_an_instruction_have_different_places() {
        let mut state = CopyState::<2>::new();
        // The loop has the second register where the first one goes now.
        state.homes = vec![(0, D1), (1, D2)];
        let first = write(&mut state, D0, true);
        assert_eq!(first, 0);
        assert_eq!(state.place_second_result(D1, first), (1, None));
    }

    #[test]
    fn a_copy_that_is_ahead_is_stored_before_it_ends() {
        let mut state = CopyState::<2>::new();
        let (d0, stores) = write_ahead(&mut state, D0);
        assert_eq!(stores, []);
        // The new value needs no store of the old one.
        assert_eq!(write_ahead(&mut state, D0), (d0, vec![]));
        assert_eq!(state.ahead(), [store(d0, D0)]);
        let (d1, _) = write_ahead(&mut state, D1);
        // The new copy takes the place of the oldest one.
        assert_eq!(write_ahead(&mut state, D2), (d0, vec![store(d0, D0)]));
        assert_eq!(state.settle(D0), []);
        assert_eq!(state.settle(Q0), [store(d1, D1)]);
        assert_eq!(state.settle_all(), [store(d0, D2)]);
        assert_eq!(state.settle_all(), []);
        state.lose_all();
    }

    #[test]
    fn a_write_of_a_part_keeps_the_rest() {
        let mut state = CopyState::<4>::new();
        let (q0, _) = write_ahead(&mut state, Q0);
        // The lower half stays where it is.
        let (d1, stores) = write_ahead(&mut state, D1);
        assert_eq!(stores, []);
        assert_eq!(state.ahead(), [store(q0, D0), store(d1, D1)]);
        assert!(!state.get(q0).unwrap().is_extended);
        // A register whose lower half changes goes to memory.
        let (s0, stores) = write_ahead(&mut state, S0);
        assert_eq!(stores, [store(q0, D0)]);
        assert_eq!(state.ahead(), [store(d1, D1), store(s0, S0)]);
        // The whole register replaces its parts.
        let (q0, stores) = write_ahead(&mut state, Q0);
        assert_eq!(stores, []);
        assert_eq!(state.ahead(), [store(q0, Q0)]);
    }

    #[test]
    fn a_part_of_a_word_changes_in_all_copies() {
        let mut state = CopyState::<4>::new();
        assert!(state.update(S0).is_empty());
        let (d0, _) = write_ahead(&mut state, D0);
        let (q0, _) = state.allocate(Q0);
        state.loaded(q0, Q0);
        assert_eq!(state.update(S1), [d0, q0]);
        assert_eq!(state.ahead(), [store(d0, D0)]);
        assert_eq!(state.settle_all(), [store(d0, D0)]);
        assert_eq!(state.update(S1), [d0, q0]);
        assert_eq!(state.ahead(), [store(d0, D0)]);
    }

    #[test]
    fn paths_that_join_have_their_common_copies() {
        let mut state = CopyState::<4>::new();
        let join = Label(0);
        let d0 = write(&mut state, D0, true);
        let d1 = write(&mut state, D1, true);
        assert_eq!(state.provide(join), Transition::default());
        state.written(D1);
        write(&mut state, D0, false);
        assert_eq!(arrive(&mut state, join, true), []);
        assert_eq!(state.get(d1), None);
        assert_eq!(state.get(d0), Some(Copy::new(D0, false, false)));

        // A jump back loads what the code at the label relies on.
        state.lose_all();
        let from_memory = Fill {
            slot: d0,
            view: D0,
            source: None,
        };
        assert_eq!(state.provide(join), only_fills(vec![from_memory]));
        assert!(state.relies_on_copies(join));

        // Code that only jumps lead to has their copies alone.
        let empty = Label(1);
        state.provide_nothing(empty);
        assert_eq!(arrive(&mut state, empty, false), []);
        assert_eq!(state.exactly(D0), None);
        assert!(!state.relies_on_copies(empty));
    }

    #[test]
    fn a_jump_stores_what_the_other_paths_do_not_have() {
        let mut state = CopyState::<4>::new();
        let (join, jump, other) = (Label(0), Label(1), Label(2));
        let (d0, _) = write_ahead(&mut state, D0);
        let (d1, _) = write_ahead(&mut state, D1);
        assert!(state.is_undecided(join));
        state.note_jump(join, jump);
        let (d2, _) = write_ahead(&mut state, D2);
        state.note_jump(join, other);
        // This path has a new value of D0 and none of D1 in a host register.
        write_ahead(&mut state, D0);
        assert_eq!(state.settle(D1), [store(d1, D1)]);
        state.written(D1);
        let arrival = state.arrive(join, true);
        let expected = Arrival {
            transition: Transition {
                stores: vec![store(d2, D2)],
                fills: vec![],
            },
            here: vec![],
            detours: vec![
                (jump, vec![store(d1, D1)]),
                (other, vec![store(d1, D1), store(d2, D2)]),
            ],
        };
        assert_eq!(arrival, expected);
        assert_eq!(state.ahead(), [store(d0, D0)]);
        assert!(!state.is_undecided(join));

        // Code that one jump leads to keeps all of its copies.
        let (end, jump) = (Label(3), Label(4));
        state.note_jump(end, jump);
        state.settle_all();
        let arrival = state.arrive(end, false);
        assert_eq!(arrival.here, [jump]);
        assert_eq!(state.ahead(), [store(d0, D0)]);
    }

    fn plan_of_loop(entry: Assignment) -> BlockCopies {
        BlockCopies {
            entry: Some(entry.clone()),
            homes: entry,
            repeated_by: Some(1),
            ..BlockCopies::default()
        }
    }

    #[test]
    fn a_jump_can_make_its_changes_on_the_way() {
        let mut state = CopyState::<4>::new();
        let (start, end) = (Label(0), Label(1));
        state.plan(start, plan_of_loop(vec![(1, D0)]));
        let last = BlockCopies {
            index: 1,
            ..BlockCopies::default()
        };
        state.plan(end, last);
        let (d1, _) = write_ahead(&mut state, D1);
        let expected = Transition {
            stores: vec![store(d1, D1)],
            fills: vec![Fill {
                slot: 1,
                view: D0,
                source: None,
            }],
        };
        assert!(!state.is_likely(start));
        assert_eq!(state.provide_aside(start), expected);
        // The code after the jump goes on with its copies.
        assert_eq!(state.ahead(), [store(d1, D1)]);
        assert_eq!(state.exactly(D0), None);
        state.arrive(end, true);
        assert!(state.is_likely(start) && !state.is_likely(end));
        assert_eq!(state.provide(start), expected);
        assert_eq!(state.ahead(), []);
    }

    #[test]
    fn a_loop_gets_the_copies_of_its_plan() {
        let mut state = CopyState::<4>::new();
        let start = Label(0);
        state.plan(start, plan_of_loop(vec![(1, D0), (3, D1)]));
        assert!(!state.is_undecided(start));
        let d1 = write(&mut state, D1, true);
        assert_eq!(d1, 0);
        let fill = |slot, view, source| Fill { slot, view, source };
        let expected = [fill(1, D0, None), fill(3, D1, Some(d1))];
        assert_eq!(arrive(&mut state, start, true), expected);
        // The result goes where the loop starts with it.
        assert_eq!(write(&mut state, D0, false), 1);
        assert_eq!(state.provide(start), Transition::default());

        // The loop does not know that a copy is ahead.
        write_ahead(&mut state, D0);
        let transition = state.provide(start);
        assert_eq!(transition.stores, [store(1, D0)]);
        assert_eq!(transition.fills, []);
    }

    #[test]
    fn a_register_in_memory_is_current_before_its_load() {
        let mut state = CopyState::<4>::new();
        let start = Label(0);
        state.plan(start, plan_of_loop(vec![(0, Q0)]));
        write_ahead(&mut state, S0);
        let (d1, _) = write_ahead(&mut state, D1);
        let transition = state.provide(start);
        assert_eq!(transition.stores, [store(0, S0), store(d1, D1)]);
        let from_memory = Fill {
            slot: 0,
            view: Q0,
            source: None,
        };
        assert_eq!(transition.fills, [from_memory]);
        // The lower half of a register is at its start.
        let start = Label(1);
        state.plan(start, plan_of_loop(vec![(2, D0)]));
        let from_register = Fill {
            slot: 2,
            view: D0,
            source: Some(0),
        };
        assert_eq!(state.provide(start), only_fills(vec![from_register]));
    }

    #[test]
    fn the_runtime_leaves_no_copies() {
        let mut state = CopyState::<4>::new();
        let (retry, resume) = (Label(0), Label(1));
        let d0 = write(&mut state, D0, true);
        let (d1, _) = write_ahead(&mut state, D1);
        state.rely(retry);
        let (_, stores) = write_ahead(&mut state, D1);
        assert_eq!(stores, []);
        state.settle(D1);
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
