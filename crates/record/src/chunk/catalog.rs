//! The forms of a lane as the encoder needs them.

use super::capture::Shape;
use crate::arch::Class;
use crate::form::Slot;
use crate::learn::Template;
use crate::rule::Rule;
use std::ops::Range;

/// Stands for a form or a group that does not exist.
pub(super) const NONE: u32 = u32::MAX;

/// Register cells, of which the first 128 are quick to look up.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CellSet([u64; 2]);

impl CellSet {
    pub fn of(cells: &[u16]) -> Self {
        let mut set = Self::default();
        cells.iter().for_each(|cell| set.insert(*cell));
        set
    }

    pub fn insert(&mut self, cell: u16) {
        if let Some(word) = self.0.get_mut(usize::from(cell / 64)) {
            *word |= 1 << (cell % 64);
        }
    }

    /// Whether the cell was inserted. Larger cells are never found.
    #[inline]
    pub fn contains(&self, cell: u16) -> bool {
        let word = self.0.get(usize::from(cell / 64));
        word.is_some_and(|word| word >> (cell % 64) & 1 != 0)
    }
}

/// A value of a form as the walks and the writer see it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Value {
    /// The register cell that it is.
    pub cell: Option<u16>,
    /// Position among all words that the instruction reads and writes.
    pub word: u8,
    /// See [`super::value_class`].
    pub class: u8,
    /// Bits that exist.
    pub mask: u64,
}

/// The values of a form in the order of [`crate::form::slots`].
pub(super) fn values<'a>(
    shape: Shape,
    cells: &'a [u16],
    classes: &'a [Class],
) -> impl Iterator<Item = (Slot, Value)> + 'a {
    let mut words = 0;
    let accesses = (0u8..)
        .zip(shape.accesses())
        .flat_map(move |(access, shape)| {
            let first = words;
            words += shape.lanes() as u8;
            let address = Value {
                cell: None,
                word: 0,
                class: 0,
                mask: u64::MAX,
            };
            let data = (0..shape.lanes() as u8).map(move |lane| {
                let size = u32::from(shape.lane_size(lane.into()));
                let value = Value {
                    cell: None,
                    word: first + lane,
                    class: 1 + u8::from(shape.write),
                    mask: u64::MAX >> (64 - 8 * size),
                };
                (Slot::Data { access, lane }, value)
            });
            std::iter::once((Slot::Address { access }, address)).chain(data)
        });
    accesses.chain(cells.iter().map(|cell| {
        let value = Value {
            cell: Some(*cell),
            word: 0,
            class: 3 + classes[usize::from(*cell)] as u8,
            mask: u64::MAX,
        };
        (Slot::Cell(*cell), value)
    }))
}

/// Where the parts of a form are.
#[derive(Clone, Copy, Debug)]
struct Entry {
    /// First of its values in `rules`, `templates` and `attempts`.
    values: u32,
    /// First of the cells that its rules read, which the cells that it changes
    /// follow.
    cells: u32,
    count: u16,
    inputs: u16,
    changed: u16,
    /// Some rule often failed, so that the next chunk should look for a better
    /// one.
    doubtful: bool,
    set: CellSet,
}

/// All forms of a lane. Their parts are next to each other, because a chunk
/// needs those of thousands.
#[derive(Clone, Debug, Default)]
pub(super) struct Catalog {
    entries: Vec<Entry>,
    cells: Vec<u16>,
    pub rules: Vec<Rule>,
    pub templates: Vec<Option<Template>>,
    /// How often a better rule was looked for.
    pub attempts: Vec<u8>,
}

impl Catalog {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    fn entry(&self, form: u32) -> &Entry {
        &self.entries[form as usize]
    }

    /// Positions of the values of a form in the lists.
    pub fn values(&self, form: u32) -> Range<usize> {
        let entry = self.entry(form);
        let first = entry.values as usize;
        first..first + usize::from(entry.count)
    }

    /// The cells that the rules of a form read, and those that it changes.
    pub fn cells(&self, form: u32) -> (&[u16], &[u16]) {
        let entry = self.entry(form);
        let (inputs, changed) = (usize::from(entry.inputs), usize::from(entry.changed));
        self.cells[entry.cells as usize..][..inputs + changed].split_at(inputs)
    }

    /// The cells that a form changes.
    pub fn changed_set(&self, form: u32) -> CellSet {
        self.entry(form).set
    }

    pub fn is_doubtful(&self, form: u32) -> bool {
        self.entry(form).doubtful
    }

    pub fn set_doubtful(&mut self, form: u32, doubtful: bool) {
        self.entries[form as usize].doubtful = doubtful;
    }

    /// Adds a form and returns its number. `rules` has the rule of each value,
    /// its template and the attempts to find a better one.
    pub fn add(
        &mut self,
        inputs: &[u16],
        changed: &[u16],
        rules: impl Iterator<Item = (Rule, Option<Template>, u8)>,
    ) -> u32 {
        let entry = Entry {
            values: self.rules.len() as u32,
            cells: self.cells.len() as u32,
            count: 0,
            inputs: inputs.len() as u16,
            changed: changed.len() as u16,
            doubtful: false,
            set: CellSet::of(changed),
        };
        self.cells.extend_from_slice(inputs);
        self.cells.extend_from_slice(changed);
        for (rule, template, attempts) in rules {
            self.rules.push(rule);
            self.templates.push(template);
            self.attempts.push(attempts);
        }
        let count = (self.rules.len() - entry.values as usize) as u16;
        self.entries.push(Entry { count, ..entry });
        self.entries.len() as u32 - 1
    }
}

#[cfg(test)]
mod tests {
    use super::super::value_class;
    use super::*;
    use crate::arch::Architecture;
    use crate::form::{AccessShape, slots};

    #[test]
    fn values_follow_the_slots_of_a_form() {
        let classes = Architecture::x86_64().classes();
        // Two reads of 32 and 3 bytes and a write of 12 bytes.
        let shape = Shape(u64::from_le_bytes([32, 3, 0x8c, 0, 0, 0, 0, 0]));
        let accesses: Vec<AccessShape> = shape.accesses().collect();
        let cells = [3, 16, 19];
        let found: Vec<(Slot, Value)> = values(shape, &cells, &classes).collect();
        assert!(
            found
                .iter()
                .map(|value| value.0)
                .eq(slots(&accesses, &cells))
        );
        for (slot, value) in &found {
            assert_eq!(
                usize::from(value.class),
                value_class(*slot, &accesses, &classes)
            );
        }
        let data = found
            .iter()
            .filter(|value| matches!(value.0, Slot::Data { .. }));
        let data: Vec<(u8, u64)> = data.map(|(_, value)| (value.word, value.mask)).collect();
        let full = u64::MAX;
        let expected = [full, full, full, full, 0xff_ffff, full, 0xffff_ffff];
        assert!(data.into_iter().eq((0..7).zip(expected)));
    }

    #[test]
    fn the_parts_of_forms_stay_apart() {
        let mut catalog = Catalog::default();
        let rules = |count: u64| (0..count).map(|at| (Rule::constant(at), None, at as u8));
        assert_eq!(catalog.add(&[1, 2], &[7], rules(3)), 0);
        assert_eq!(catalog.add(&[], &[130, 5], rules(2)), 1);
        assert_eq!(catalog.len(), 2);
        assert_eq!(catalog.cells(0), (&[1, 2][..], &[7][..]));
        assert_eq!(catalog.cells(1), (&[][..], &[130, 5][..]));
        assert_eq!((catalog.values(0), catalog.values(1)), (0..3, 3..5));
        let set = catalog.changed_set(1);
        assert!(set.contains(5) && !set.contains(7) && !set.contains(130));
    }
}
