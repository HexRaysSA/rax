//! Guest addresses of native code, for `RAX_JIT_DUMP`.
//!
//! The lowerers note where the code of each guest instruction starts. The notes
//! belong to the function that the thread lowers, and the owner of the finished
//! code takes them. Without the variable, a note is one test of a flag.

use std::cell::RefCell;
use std::sync::OnceLock;

/// What the code behind an offset does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Position {
    /// It executes the guest instruction at this address.
    Instruction(u64),
    /// It runs rarely: slow paths, exits, entries and shared routines.
    Cold,
}

thread_local! {
    static NOTES: RefCell<Vec<(usize, Position)>> = const { RefCell::new(Vec::new()) };
}

fn is_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RAX_JIT_DUMP").is_some())
}

/// The code from `offset` on does what `position` says.
#[inline]
pub fn note(offset: usize, position: Position) {
    if is_enabled() {
        NOTES.with_borrow_mut(|notes| add(notes, offset, position));
    }
}

/// The notes for the code that the thread lowered last, by ascending offset.
#[cfg(feature = "jit")]
pub(crate) fn take() -> Vec<(usize, Position)> {
    NOTES.take()
}

fn add(notes: &mut Vec<(usize, Position)>, offset: usize, position: Position) {
    // A lowerer that starts again, or takes code back, emits it anew.
    while notes.last().is_some_and(|&(last, _)| last >= offset) {
        notes.pop();
    }
    if notes.last().is_none_or(|&(_, last)| last != position) {
        notes.push((offset, position));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_note_replaces_those_of_code_that_was_taken_back() {
        let mut notes = Vec::new();
        for (offset, pc) in [(0, 0x10), (8, 0x14), (20, 0x18), (8, 0x20), (12, 0x20)] {
            add(&mut notes, offset, Position::Instruction(pc));
        }
        add(&mut notes, 16, Position::Cold);
        let expected = [
            (0, Position::Instruction(0x10)),
            (8, Position::Instruction(0x20)),
            (16, Position::Cold),
        ];
        assert_eq!(notes, expected);
        add(&mut notes, 0, Position::Cold);
        assert_eq!(notes, [(0, Position::Cold)]);
    }
}
