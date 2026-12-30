//! First walk over a capture: which static instructions ran with which
//! accesses, and what did they change that their forms do not have?

use super::capture::{Capture, Shape};
use super::catalog::{Catalog, CellSet, NONE};
use crate::wire::{FormatError, Result};
use std::collections::HashMap;

/// Executions of one static instruction with one access shape.
#[derive(Clone, Copy, Debug)]
pub(super) struct Group {
    pub site: u32,
    /// The form that the group used before, or [`NONE`].
    pub form: u32,
    pub shape: Shape,
    pub count: u32,
    /// Position in [`Survey::novelties`], or [`NONE`].
    novelty: u32,
    cells: CellSet,
}

/// What a group does that its form does not describe.
#[derive(Debug)]
pub(super) struct Novelty {
    pub group: u32,
    /// Cells of the form, followed by cells that the form lacks.
    pub cells: Vec<u16>,
    /// Cells of the form.
    pub old: usize,
    /// First execution that did something new.
    pub since: u32,
}

#[derive(Debug, Default)]
pub(super) struct Survey {
    pub groups: Vec<Group>,
    /// Group of every instruction.
    pub path: Vec<u32>,
    pub novelties: Vec<Novelty>,
    /// Groups whose form should get better rules.
    pub doubtful: Vec<u32>,
    /// Instructions that change a cell for the first time in their group.
    pub changes: Vec<(u32, u16)>,
}

/// The form that a static instruction has with some shape, and its group in the
/// capture with the number `capture`.
#[derive(Clone, Copy, Debug)]
struct Use {
    shape: Shape,
    form: u32,
    group: u32,
    capture: u32,
}

const UNUSED: Use = Use {
    shape: Shape(0),
    form: NONE,
    group: NONE,
    capture: 0,
};

/// The forms of all static instructions.
#[derive(Clone, Debug, Default)]
pub(super) struct Uses {
    /// The shape that each instruction had last.
    latest: Vec<Use>,
    /// All other shapes.
    others: HashMap<(u32, Shape), Use>,
    /// Number of the current capture, from one.
    capture: u32,
}

impl Uses {
    /// Starts a capture. `sites` static instructions were announced so far.
    fn start(&mut self, sites: usize) {
        self.latest.resize(sites, UNUSED);
        self.capture += 1;
    }

    /// Makes `shape` the latest one of `site`.
    #[cold]
    fn change(&mut self, site: u32, shape: Shape) {
        let next = self.others.remove(&(site, shape));
        let next = next.unwrap_or(Use { shape, ..UNUSED });
        let previous = std::mem::replace(&mut self.latest[site as usize], next);
        if previous.group != NONE {
            self.others.insert((site, previous.shape), previous);
        }
    }

    /// Sets the form of an instruction that the capture has.
    pub fn set(&mut self, site: u32, shape: Shape, form: u32) {
        let latest = &mut self.latest[site as usize];
        if latest.shape == shape {
            latest.form = form;
        } else if let Some(other) = self.others.get_mut(&(site, shape)) {
            other.form = form;
        }
    }
}

impl Survey {
    /// Groups the instructions of a capture. `cells` is the number of register
    /// cells and `sites` that of the static instructions so far.
    #[inline(never)]
    pub fn run(
        &mut self,
        capture: &Capture,
        uses: &mut Uses,
        catalog: &Catalog,
        cells: usize,
        sites: usize,
    ) -> Result<()> {
        self.groups.clear();
        self.path.clear();
        self.novelties.clear();
        self.doubtful.clear();
        self.changes.clear();
        self.path.reserve(capture.len());
        uses.start(sites);
        let mut next = 0;
        let instructions = capture.sites.iter().zip(&capture.shapes);
        for ((site, shape), changes) in instructions.zip(&capture.changes) {
            let mut used = *uses
                .latest
                .get(*site as usize)
                .ok_or(FormatError::Invalid("instruction that was not announced"))?;
            if used.shape != *shape || used.capture != uses.capture {
                if used.shape != *shape {
                    uses.change(*site, *shape);
                }
                let latest = &mut uses.latest[*site as usize];
                if latest.capture != uses.capture {
                    latest.capture = uses.capture;
                    latest.group = self.add(*site, *shape, latest.form, catalog);
                }
                used = *latest;
            }
            let changed = &capture.cells[next..next + usize::from(*changes)];
            next += changed.len();
            let group = &mut self.groups[used.group as usize];
            let is_known = |known, cell: &u16| known & group.cells.contains(*cell);
            if changed.iter().fold(true, is_known) {
                group.count += 1;
            } else {
                self.add_cells(used.group, changed, cells, catalog)?;
                self.groups[used.group as usize].count += 1;
            }
            self.path.push(used.group);
        }
        Ok(())
    }

    fn add(&mut self, site: u32, shape: Shape, form: u32, catalog: &Catalog) -> u32 {
        let number = self.groups.len() as u32;
        let cells = match form {
            NONE => CellSet::default(),
            _ => catalog.changed_set(form),
        };
        self.groups.push(Group {
            site,
            form,
            shape,
            count: 0,
            novelty: NONE,
            cells,
        });
        if form == NONE {
            self.novelty(number, &[]);
        } else if catalog.is_doubtful(form) {
            self.doubtful.push(number);
        }
        number
    }

    /// Returns what is new about a group.
    fn novelty(&mut self, number: u32, old: &[u16]) -> &mut Novelty {
        let group = &mut self.groups[number as usize];
        if group.novelty == NONE {
            group.novelty = self.novelties.len() as u32;
            self.novelties.push(Novelty {
                group: number,
                cells: old.to_vec(),
                old: old.len(),
                since: group.count,
            });
        }
        &mut self.novelties[group.novelty as usize]
    }

    /// Adds the cells that the next instruction changes to its group.
    #[cold]
    fn add_cells(
        &mut self,
        number: u32,
        changed: &[u16],
        cells: usize,
        catalog: &Catalog,
    ) -> Result<()> {
        let form = self.groups[number as usize].form;
        let old = match form {
            NONE => &[][..],
            _ => catalog.cells(form).1,
        };
        let instruction = self.path.len() as u32;
        for cell in changed {
            let group = &self.groups[number as usize];
            let is_known = match group.novelty {
                NONE => old.contains(cell),
                novelty => self.novelties[novelty as usize].cells.contains(cell),
            };
            if is_known {
                continue;
            }
            if usize::from(*cell) >= cells {
                return Err(FormatError::Invalid("change of a register without a state"));
            }
            self.novelty(number, old).cells.push(*cell);
            self.groups[number as usize].cells.insert(*cell);
            self.changes.push((instruction, *cell));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Adds an instruction with a read of `size` bytes, or without any.
    fn run(capture: &mut Capture, site: u32, size: u8, cells: &[u16]) {
        if size > 0 {
            capture.access_word(false, 0, size, 0);
        }
        cells.iter().for_each(|cell| capture.cell(*cell, 0));
        capture.finish(site);
    }

    #[test]
    fn every_shape_keeps_its_form() {
        let (mut survey, mut uses) = (Survey::default(), Uses::default());
        let mut catalog = Catalog::default();
        let mut capture = Capture::default();
        for size in [1, 2, 1, 4, 2, 1] {
            run(&mut capture, 0, size, &[]);
        }
        survey.run(&capture, &mut uses, &catalog, 8, 2).unwrap();
        assert_eq!(survey.path, [0, 1, 0, 2, 1, 0]);
        assert_eq!(
            survey.groups.iter().map(|group| group.count).sum::<u32>(),
            6
        );
        assert_eq!(survey.novelties.len(), 3);
        for group in &survey.groups {
            let form = catalog.add(&[], &[], std::iter::empty());
            uses.set(group.site, group.shape, form);
        }
        let mut capture = Capture::default();
        for size in [4, 0, 2, 1] {
            run(&mut capture, 0, size, &[]);
        }
        survey.run(&capture, &mut uses, &catalog, 8, 2).unwrap();
        let forms: Vec<u32> = survey.groups.iter().map(|group| group.form).collect();
        assert_eq!(forms, [2, NONE, 1, 0]);
        assert_eq!(survey.novelties.len(), 1);
    }

    #[test]
    fn new_cells_follow_those_of_the_form() {
        let (mut survey, mut uses) = (Survey::default(), Uses::default());
        let mut catalog = Catalog::default();
        let mut capture = Capture::default();
        run(&mut capture, 0, 0, &[5, 200]);
        survey.run(&capture, &mut uses, &catalog, 300, 1).unwrap();
        assert_eq!(survey.novelties[0].cells, [5, 200]);
        assert_eq!(survey.changes, [(0, 5), (0, 200)]);
        let form = catalog.add(&[], &[5, 200], std::iter::empty());
        uses.set(0, Shape(0), form);
        let mut capture = Capture::default();
        for cells in [&[5][..], &[200], &[], &[7, 200], &[7, 1], &[5]] {
            run(&mut capture, 0, 0, cells);
        }
        survey.run(&capture, &mut uses, &catalog, 300, 1).unwrap();
        let [novelty] = &survey.novelties[..] else {
            panic!("{survey:?}");
        };
        assert_eq!((novelty.old, novelty.since), (2, 3));
        assert_eq!(novelty.cells, [5, 200, 7, 1]);
        assert_eq!(survey.changes, [(3, 7), (4, 1)]);
        assert!(survey.run(&capture, &mut uses, &catalog, 7, 1).is_err());
    }
}
