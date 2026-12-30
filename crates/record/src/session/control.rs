//! Which instructions a recording contains.
//!
//! All threads and all forked processes of a recording share one [`Control`].
//! An instruction of any selected context can begin or end a window, which
//! then holds for all of them.

use super::layout::Match;
use super::plan::{Plan, Point, Points};
use super::usage::Timer;
use crate::file::EndReason;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// The low byte of [`Control::state`].
const PHASE: u64 = 0xff;
/// No window is open.
const WAITING: u64 = 0;
const OPEN: u64 = 1;
/// There will be no more windows. The next byte holds the reason.
const OVER: u64 = 2;
/// Position of the number of windows that have begun.
const WINDOWS: u32 = 16;

/// Counts instructions of the current window. The upper bits hold the number
/// of the window, so that a thread that is late cannot change the count of
/// the next one, and nobody has to reset the counter in between.
#[derive(Debug, Default)]
#[repr(transparent)]
struct Counter(AtomicU64);

impl Counter {
    /// Bits of the count, which are enough for months of recording.
    const COUNT: u32 = 44;

    /// Changes the count in `window` and returns the new one. A window starts
    /// with zero. Nothing changes if `change` returns `None`, or if the
    /// counter belongs to a later window already.
    fn update(&self, window: u64, change: impl Fn(u64) -> Option<u64>) -> Option<u64> {
        let window = window << Self::COUNT;
        let result = self
            .0
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |word| {
                let count = word & !(u64::MAX << Self::COUNT);
                let age = window.wrapping_sub(word - count) as i64;
                let count = match age {
                    0 => count,
                    1.. => 0,
                    _ => return None,
                };
                Some(window | change(count)?)
            });
        change(match result {
            Ok(word) if (word ^ window) >> Self::COUNT == 0 => word ^ window,
            Ok(_) => 0,
            Err(_) => return None,
        })
    }
}

/// The place of an instruction in a recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    /// No window is open.
    Outside,
    /// The instruction runs during this window, but it is not selected.
    Excluded(u64),
    Inside(u64),
    /// Nothing will be recorded any more.
    Over,
}

/// State that all threads and processes of a recording share. All bytes zero
/// is the initial state.
#[derive(Debug, Default)]
#[repr(C)]
pub(super) struct Control {
    state: AtomicU64,
    /// Instructions that retired before the first window.
    waited: AtomicU64,
    /// Recorded instructions that have begun, without those that ended early.
    begun: Counter,
    /// Recorded instructions that have retired.
    retired: Counter,
    /// Number for the next chunk.
    pub epoch: AtomicU64,
    /// Bytes of the file that are valid.
    pub end: AtomicU64,
    /// Pages of the file, and those that open lanes still need.
    pub pages: AtomicU64,
    /// Bytes that open lanes still need for their last pages.
    pub reserved: AtomicU64,
    /// Instructions of finished lanes.
    pub instructions: AtomicU64,
    /// Instructions that finished lanes have left out.
    pub omitted: AtomicU64,
    /// Number for the next lane.
    pub lanes: AtomicU32,
    /// Time spent on compressing and writing.
    pub encoding: Timer,
    /// Time that guest threads have waited for that.
    pub waiting: Timer,
    /// Processes that can still write to the file.
    pub processes: AtomicU32,
    /// Whether the module to which offsets refer was found, see
    /// [`Self::found`].
    module: AtomicU32,
}

impl Control {
    /// Decides about the instruction at `address`, which a selected context
    /// is about to run. [`Verdict::Inside`] has to be followed by
    /// [`Self::retire`] or [`Self::give_back`].
    pub fn begin(&self, plan: &Plan, points: &Points, address: u64) -> Verdict {
        loop {
            let state = self.state.load(Ordering::Acquire);
            match state & PHASE {
                OPEN if points.end == Point::At(address) => {
                    self.close(plan, state, EndReason::EndAddress);
                }
                OPEN => return self.admit(plan, points, state, address),
                WAITING => {
                    let begins = match points.start {
                        Point::Always => true,
                        Point::At(start) => start == address,
                        Point::Never => false,
                    };
                    if !begins || self.delay(plan) != 0 {
                        return Verdict::Outside;
                    }
                    let open = ((state >> WINDOWS) + 1) << WINDOWS | OPEN;
                    if self.change(state, open) {
                        // The end address does not apply to this instruction.
                        return self.admit(plan, points, open, address);
                    }
                }
                _ => return Verdict::Over,
            }
        }
    }

    fn admit(&self, plan: &Plan, points: &Points, state: u64, address: u64) -> Verdict {
        let window = (state >> WINDOWS) - 1;
        let has_room = |limit| {
            let begin = |begun: u64| (begun < limit).then_some(begun + 1);
            self.begun.update(state >> WINDOWS, begin).is_some()
        };
        // Without room, other threads run the last instructions of the window
        // now.
        match points.covers(address) && plan.limit.is_none_or(has_room) {
            true => Verdict::Inside(window),
            false => Verdict::Excluded(window),
        }
    }

    /// The verdict about an instruction of a context that is not selected.
    pub fn observe(&self) -> Verdict {
        let state = self.state.load(Ordering::Acquire);
        match state & PHASE {
            OPEN => Verdict::Excluded((state >> WINDOWS) - 1),
            OVER => Verdict::Over,
            _ => Verdict::Outside,
        }
    }

    /// Counts a recorded instruction of `window` that has retired.
    #[inline]
    pub fn retire(&self, plan: &Plan, window: u64) {
        if plan.limit.is_some()
            && self.retired.update(window + 1, |retired| Some(retired + 1)) == plan.limit
        {
            let state = (window + 1) << WINDOWS | OPEN;
            self.close(plan, state, EndReason::InstructionLimit);
        }
    }

    /// A recorded instruction of `window` did not retire, so it does not
    /// count.
    pub fn give_back(&self, plan: &Plan, window: u64) {
        if plan.limit.is_some() {
            self.begun.update(window + 1, |begun| begun.checked_sub(1));
        }
    }

    /// Counts instructions that retired outside of every window.
    #[inline]
    pub fn wait(&self, plan: &Plan, count: u64) {
        if self.delay(plan) != 0 {
            self.waited.fetch_add(count, Ordering::Relaxed);
        }
    }

    /// Instructions that have to retire before the first window can begin.
    #[inline]
    pub fn delay(&self, plan: &Plan) -> u64 {
        let waited = self.waited.load(Ordering::Relaxed);
        plan.start_after.saturating_sub(waited)
    }

    /// Ends the window that is open in `state`, if that is still the state.
    fn close(&self, plan: &Plan, state: u64, reason: EndReason) {
        let windows = state >> WINDOWS;
        let is_last = plan.max_windows.is_some_and(|most| windows >= most);
        let next = match (plan.repeat, is_last) {
            (true, false) => windows << WINDOWS | WAITING,
            (true, true) => over(windows, EndReason::WindowLimit),
            (false, _) => over(windows, reason),
        };
        // Otherwise another thread has ended the window.
        self.change(state, next);
    }

    /// Ends the recording for all threads and processes.
    pub fn stop(&self, reason: EndReason) {
        let _ = self
            .state
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                (state & PHASE != OVER).then(|| over(state >> WINDOWS, reason))
            });
    }

    /// Ends the recording because its file is full. This replaces an earlier
    /// reason, since instructions from before that end are missing.
    pub fn overrun(&self) {
        let failed = EndReason::Failed as u8;
        let _ = self
            .state
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                let has_failed = state & PHASE == OVER && (state >> 8) as u8 == failed;
                (!has_failed).then(|| over(state >> WINDOWS, EndReason::SizeLimit))
            });
    }

    /// Why the recording is over, if it is.
    pub fn reason(&self) -> Option<EndReason> {
        let state = self.state.load(Ordering::Acquire);
        let code = (state >> 8) as u8;
        (state & PHASE == OVER)
            .then(|| {
                EndReason::ALL
                    .into_iter()
                    .find(|reason| *reason as u8 == code)
            })
            .flatten()
    }

    /// Remembers what a process knows about the module to which offsets refer.
    pub fn found(&self, module: Match) {
        let known = match module {
            Match::None => return,
            Match::One(_) => 1,
            Match::Several(_) => 2,
        };
        if self.module.load(Ordering::Relaxed) < known {
            self.module.fetch_max(known, Ordering::Relaxed);
        }
    }

    /// Something that the user should know about the module `name`.
    pub fn advice(&self, name: &str) -> Option<String> {
        match self.module.load(Ordering::Relaxed) {
            0 => Some(format!("no module with the name `{name}` was loaded")),
            1 => None,
            _ => Some(format!(
                "several modules have the name `{name}`; offsets refer to the one that was \
                 loaded first, and a path selects another one"
            )),
        }
    }

    /// Number of windows that have begun.
    pub fn windows(&self) -> u64 {
        self.state.load(Ordering::Acquire) >> WINDOWS
    }

    fn change(&self, from: u64, to: u64) -> bool {
        self.state
            .compare_exchange(from, to, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }
}

fn over(windows: u64, reason: EndReason) -> u64 {
    windows << WINDOWS | (reason as u64) << 8 | OVER
}

#[cfg(test)]
mod tests {
    use super::super::plan::Place;
    use super::*;

    /// Runs instructions that all retire. Returns the window of each, or a
    /// dot for those outside, a minus sign for excluded ones and an
    /// exclamation mark after the end.
    fn run(control: &Control, plan: &Plan, addresses: &[u64]) -> String {
        let points = plan.points(None);
        let step = |address: &u64| match control.begin(plan, &points, *address) {
            Verdict::Inside(window) => {
                control.retire(plan, window);
                char::from_digit(window as u32, 36).unwrap()
            }
            Verdict::Outside => {
                control.wait(plan, 1);
                '.'
            }
            Verdict::Excluded(_) => '-',
            Verdict::Over => '!',
        };
        addresses.iter().map(step).collect()
    }

    fn check(plan: Plan, addresses: &[u64], expected: &str, reason: Option<EndReason>) {
        let control = Control::default();
        assert_eq!(run(&control, &plan, addresses), expected, "{plan:?}");
        assert_eq!(control.reason(), reason, "{plan:?}");
    }

    const LOOP: [u64; 9] = [0, 1, 2, 3, 1, 2, 3, 1, 4];

    fn at(address: u64) -> Option<Place> {
        Some(Place::Address(address))
    }

    #[test]
    fn a_plan_without_conditions_records_everything() {
        check(Plan::default(), &LOOP, "000000000", None);
    }

    #[test]
    fn the_start_is_inclusive_and_the_end_exclusive() {
        let plan = Plan {
            start: at(1),
            end: at(3),
            ..Plan::default()
        };
        check(plan, &LOOP, ".00!!!!!!", Some(EndReason::EndAddress));
    }

    #[test]
    fn an_end_without_a_start_spares_the_first_instruction() {
        let plan = Plan {
            end: at(0),
            ..Plan::default()
        };
        check(plan.clone(), &LOOP, "000000000", None);
        check(plan, &[0, 1, 0, 1], "00!!", Some(EndReason::EndAddress));
    }

    #[test]
    fn equal_addresses_enclose_one_round() {
        let mut plan = Plan {
            start: at(1),
            end: at(1),
            ..Plan::default()
        };
        check(
            plan.clone(),
            &LOOP,
            ".000!!!!!",
            Some(EndReason::EndAddress),
        );
        // The instruction that ends a window begins the next one.
        plan.repeat = true;
        check(plan.clone(), &LOOP, ".00011122", None);
        plan.max_windows = Some(2);
        check(plan, &LOOP, ".000111!!", Some(EndReason::WindowLimit));
    }

    #[test]
    fn limits_hold_for_each_window() {
        let mut plan = Plan {
            limit: Some(1),
            ..Plan::default()
        };
        check(
            plan.clone(),
            &LOOP,
            "0!!!!!!!!",
            Some(EndReason::InstructionLimit),
        );
        plan.start = at(1);
        plan.repeat = true;
        plan.limit = Some(2);
        check(plan.clone(), &LOOP, ".00.11.22", None);
        plan.end = at(2);
        check(plan, &LOOP, ".0..1..22", None);
    }

    #[test]
    fn counting_precedes_the_start_address() {
        let mut plan = Plan {
            start_after: 2,
            ..Plan::default()
        };
        check(plan.clone(), &LOOP, "..0000000", None);
        plan.start = at(1);
        check(plan.clone(), &LOOP, "....00000", None);
        // It applies only once.
        plan.end = at(2);
        plan.repeat = true;
        check(plan, &LOOP, "....0..11", None);
    }

    #[test]
    fn ranges_exclude_instructions_without_ending_the_window() {
        let mut plan = Plan {
            start: at(1),
            limit: Some(3),
            ranges: vec!["2:4".parse().unwrap(), "4:5".parse().unwrap()],
            ..Plan::default()
        };
        check(
            plan.clone(),
            &LOOP,
            ".-00-0!!!",
            Some(EndReason::InstructionLimit),
        );
        plan.start = at(9);
        check(plan, &LOOP, ".........", None);
    }

    #[test]
    fn instructions_that_do_not_retire_are_free() {
        let plan = Plan {
            limit: Some(1),
            ..Plan::default()
        };
        let (control, points) = (Control::default(), plan.points(None));
        for _ in 0..3 {
            assert_eq!(control.begin(&plan, &points, 0), Verdict::Inside(0));
            // The only instruction of the window is under way.
            assert_eq!(control.begin(&plan, &points, 0), Verdict::Excluded(0));
            control.give_back(&plan, 0);
        }
        assert_eq!(control.begin(&plan, &points, 0), Verdict::Inside(0));
        control.retire(&plan, 0);
        assert_eq!(control.begin(&plan, &points, 0), Verdict::Over);
    }

    #[test]
    fn the_first_reason_to_stop_stays() {
        let control = Control::default();
        assert_eq!(control.observe(), Verdict::Outside);
        assert_eq!(run(&control, &Plan::default(), &[0]), "0");
        assert_eq!(control.observe(), Verdict::Excluded(0));
        control.stop(EndReason::Cancelled);
        control.stop(EndReason::Failed);
        assert_eq!(control.reason(), Some(EndReason::Cancelled));
        assert_eq!((control.observe(), control.windows()), (Verdict::Over, 1));
    }

    #[test]
    fn threads_share_an_exact_limit() {
        // Short windows, so that threads are often late.
        const WINDOWS: usize = 5000;
        const LIMIT: u64 = 13;
        let plan = Plan {
            limit: Some(LIMIT),
            repeat: true,
            max_windows: Some(WINDOWS as u64),
            ..Plan::default()
        };
        let (control, points) = (Control::default(), plan.points(None));
        let worker = || {
            let mut counts = [0; WINDOWS];
            let mut has_faulted = false;
            loop {
                match control.begin(&plan, &points, 0) {
                    Verdict::Inside(window) => {
                        counts[window as usize] += 1;
                        // Some instructions fault instead.
                        match counts[window as usize] % 7 {
                            0 if !std::mem::replace(&mut has_faulted, true) => {
                                counts[window as usize] -= 1;
                                control.give_back(&plan, window);
                            }
                            _ => {
                                has_faulted = false;
                                control.retire(&plan, window);
                            }
                        }
                    }
                    Verdict::Over => return counts,
                    _ => std::hint::spin_loop(),
                }
            }
        };
        let mut total = [0; WINDOWS];
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..4).map(|_| scope.spawn(worker)).collect();
            for worker in workers {
                let counts = worker.join().unwrap();
                total.iter_mut().zip(counts).for_each(|(sum, n)| *sum += n);
            }
        });
        assert_eq!(total, [LIMIT; WINDOWS]);
        assert_eq!(control.reason(), Some(EndReason::WindowLimit));
    }
}
