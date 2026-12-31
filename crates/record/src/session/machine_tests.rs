//! These tests play a machine with two CPUs, translation tables and devices, and
//! compare its memory with what a recording says about it.

use super::state_tests::{Noise, record_state};
use super::tests::Test;
use super::*;
use crate::audit::{audit, states};
use crate::chunk::Event;
use crate::file::{Capabilities, Profile, Recording};
use crate::page::PageKind;
use crate::system::{PAGE_BITS, Page, Reach, Tables};
use rax_core::attempt::Frame;

const PAGE: u64 = 1 << PAGE_BITS;
/// Page frames of the memory. The first one has the translation tables.
pub(crate) const FRAMES: u64 = 8;
/// A device answers here.
const DEVICE: u64 = 0xfee00;
/// Virtual pages that the guest uses. The last ones are the same for all tables,
/// and those in front of them belong to the upper table.
pub(crate) const PAGES: u64 = 12;
const ROOTS: usize = 3;

/// Where each virtual page is.
type View = [Option<Page>; PAGES as usize];

/// What an instruction has found.
struct Found {
    context: u64,
    memory: Vec<u8>,
    /// Where the pages were when the CPUs last forgot them, and where the tables
    /// put them. Until the CPUs forget them again, both can be right.
    views: [View; 2],
    /// An address in a page that must be known.
    code: Option<u64>,
}

struct Machine {
    noise: Noise,
    /// Whether the instructions are in all pages, and tell it.
    has_code: bool,
    memory: Vec<u8>,
    /// The frames of the pages for each root.
    tables: [[Option<u64>; PAGES as usize]; ROOTS],
    /// A page that is not in the tables any more, but that the CPUs still use:
    /// its root, its number and its frame.
    old: Option<(usize, u64, Option<u64>)>,
    /// The current CPU, and the root that each one uses.
    cpu: usize,
    roots: [usize; 2],
    found: Vec<Found>,
}

fn reach(page: u64) -> Reach {
    match page {
        0..=7 => Reach::Root,
        8 | 9 => Reach::Upper,
        _ => Reach::Everywhere,
    }
}

impl Translation for Machine {
    fn tables(&self) -> Option<Tables> {
        let root = self.roots[self.cpu] as u64;
        Some(Tables {
            root: root * 0x100,
            upper: 0x900,
            tag: root,
        })
    }

    fn find(&self, address: u64) -> Option<Frame> {
        let page = address >> PAGE_BITS;
        let number = self.tables[self.roots[self.cpu]][page as usize]?;
        Some(Frame {
            number,
            reach: reach(page),
            is_device: number == DEVICE,
        })
    }
}

impl GuestMemory for Machine {
    fn extents(&self) -> Vec<Extent> {
        vec![Extent {
            start: 0,
            end: FRAMES * PAGE,
            is_zero: false,
        }]
    }

    fn read(&self, address: u64, bytes: &mut [u8]) -> bool {
        bytes.copy_from_slice(&self.memory[address as usize..][..bytes.len()]);
        true
    }
}

impl Machine {
    fn new(seed: u64) -> Self {
        let mut noise = Noise(seed);
        let memory = (0..FRAMES * PAGE).map(|_| noise.next() as u8).collect();
        let mut machine = Self {
            noise,
            has_code: false,
            memory,
            tables: [[None; PAGES as usize]; ROOTS],
            old: None,
            cpu: 0,
            roots: [0, 1],
            found: Vec::new(),
        };
        for page in 0..PAGES {
            for root in 0..ROOTS {
                let frame = machine.frame();
                machine.map(root, page, frame);
            }
        }
        machine
    }

    /// A frame for a page, or none.
    fn frame(&mut self) -> Option<u64> {
        match self.noise.below(12) {
            0 => None,
            1 => Some(DEVICE),
            _ => Some(1 + self.noise.below(FRAMES - 1)),
        }
    }

    fn map(&mut self, root: usize, page: u64, frame: Option<u64>) {
        match reach(page) {
            Reach::Root => self.tables[root][page as usize] = frame,
            _ => self
                .tables
                .iter_mut()
                .for_each(|table| table[page as usize] = frame),
        }
    }

    /// The frame that the CPU uses for a page.
    fn used(&self, page: u64) -> Option<u64> {
        let root = self.roots[self.cpu];
        match self.old {
            Some((old, number, frame))
                if number == page && (old == root || reach(page) != Reach::Root) =>
            {
                frame
            }
            _ => self.tables[root][page as usize],
        }
    }

    fn views(&self) -> [View; 2] {
        let page = |frame| Page {
            frame,
            is_device: frame == DEVICE,
        };
        let table = &self.tables[self.roots[self.cpu]];
        [
            std::array::from_fn(|number| self.used(number as u64).map(page)),
            std::array::from_fn(|number| table[number].map(page)),
        ]
    }

    /// An address for `length` bytes in pages that the guest can use now. It
    /// does not use a page that it has moved.
    fn place(&mut self, length: u64) -> u64 {
        loop {
            let address = self.noise.below(PAGES * PAGE - length);
            let pages = [address, address + length - 1].map(|address| address >> PAGE_BITS);
            let is_usable = |page: u64| {
                let is_old = self.old.is_some_and(|old| old.1 == page);
                let is_gone = self.tables[self.roots[self.cpu]][page as usize].is_none();
                self.used(page).is_some() && (!is_old || is_gone)
            };
            if pages.into_iter().all(is_usable) {
                return address;
            }
        }
    }

    fn physical(&self, address: u64) -> Option<usize> {
        let frame = self.used(address >> PAGE_BITS).unwrap();
        (frame != DEVICE).then_some((frame * PAGE + address % PAGE) as usize)
    }

    fn read(&mut self, address: u64, length: u64) -> Vec<u8> {
        let read = |address| match self.physical(address) {
            Some(place) => self.memory[place],
            None => self.noise.next() as u8,
        };
        (address..address + length).map(read).collect()
    }

    fn write(&mut self, address: u64, bytes: &[u8]) {
        for (address, byte) in (address..).zip(bytes) {
            if let Some(place) = self.physical(address) {
                self.memory[place] = *byte;
            }
        }
    }

    fn bytes(&mut self, length: u64) -> Vec<u8> {
        (0..length).map(|_| self.noise.next() as u8).collect()
    }

    /// The CPUs forget what `flush` says.
    fn flush(&mut self, flush: Flush) {
        self.old = self.old.filter(|(_, page, _)| match flush {
            Flush::All => false,
            Flush::Private => reach(*page) != Reach::Root,
            Flush::Page(address) => address >> PAGE_BITS != *page,
        });
    }

    fn step(&mut self) {
        let kind = self.noise.below(6);
        let domain = Domain {
            privilege: 0,
            tables: self.tables(),
        };
        let here = Here {
            isa: Isa::Riscv64,
            address: match self.has_code {
                true => self.place(4),
                false => 0x100 + 4 * kind,
            },
            mode: 0,
            code: None,
            domain: Some(&domain),
        };
        let mut found = Found {
            context: self.cpu as u64,
            memory: self.memory.clone(),
            views: self.views(),
            code: None,
        };
        let mut accesses = Vec::new();
        let mut flushes = Vec::new();
        let mut entry = None;
        match kind {
            // Loads and stores, some of them in two pages.
            0 | 1 => {
                let length = 1 + self.noise.below(100);
                let address = self.place(length);
                accesses.push((false, address, self.read(address, length)));
            }
            2 | 3 => {
                // The CPU notes in its table that it uses the page.
                let status = self.bytes(8);
                let place = self.noise.below(PAGE / 8) * 8;
                self.memory[place as usize..place as usize + 8].copy_from_slice(&status);
                // This is in front of what the instruction does.
                found.memory.clone_from(&self.memory);
                entry = Some((place, status));
                let length = 1 + self.noise.below(16);
                let bytes = self.bytes(length);
                let address = self.place(length);
                self.write(address, &bytes);
                accesses.push((true, address, bytes));
            }
            4 if self.old.is_none() => {
                let root = self.noise.below(ROOTS as u64) as usize;
                let page = self.noise.below(PAGES);
                // It does not move its own page.
                let code = [here.address, here.address + 3].map(|address| address >> PAGE_BITS);
                if !self.has_code || !code.contains(&page) {
                    self.old = Some((root, page, self.tables[root][page as usize]));
                    let frame = self.frame();
                    self.map(root, page, frame);
                }
            }
            4 => {
                let (_, page, _) = self.old.unwrap();
                let flush = match self.noise.below(3) {
                    0 => Flush::All,
                    1 => Flush::Private,
                    _ => Flush::Page(page << PAGE_BITS),
                };
                flushes.push(flush);
                self.flush(flush);
            }
            _ => {
                self.roots[self.cpu] = self.noise.below(ROOTS as u64) as usize;
                flushes.push(Flush::Private);
                self.flush(Flush::Private);
            }
        }
        // An instruction that selects other tables cannot tell where its page is.
        let is_there = self.find(here.address).is_some() && self.tables() == domain.tables;
        found.code = Some(here.address).filter(|_| self.has_code && is_there);
        let mut step = begin(here, |_| 4).expect("the recording goes on");
        if step.is_recorded() {
            self.found.push(found);
        }
        // Only this kind of instruction changes the tables here.
        step.find_pages(kind == 4, self);
        if self.has_code {
            step.use_code(here.address, 4, self);
        }
        for (address, bytes) in entry {
            step.stored(address, &bytes);
        }
        for (is_write, address, bytes) in &accesses {
            step.use_pages(*is_write, *address, bytes.len() as u64, self);
        }
        step.before(|cells| cells.fill(0));
        for (is_write, address, bytes) in accesses {
            step.bytes(is_write, address, &bytes);
        }
        step.after(|cells| cells.fill(0));
        if step.settle(None, &flushes, self) {
            checkpoint(self, || {
                vec![SystemRegister {
                    name: "root".into(),
                    bytes: vec![self.roots[self.cpu] as u8],
                }]
            });
        }
    }

    /// Something happens between two instructions.
    fn interrupt(&mut self) {
        let length = 1 + self.noise.below(64);
        let bytes = self.bytes(length);
        let place = self.noise.below(FRAMES * PAGE - length);
        let range = place as usize..(place + length) as usize;
        match self.noise.below(12) {
            0..=3 => {
                self.cpu = 1 - self.cpu;
                enter(Context {
                    number: self.cpu as u64,
                    ..Context::default()
                });
            }
            4..=6 => {
                let address = self.place(length);
                self.write(address, &bytes);
                delivered(address, &bytes, self);
            }
            7..=9 => {
                self.memory[range].copy_from_slice(&bytes);
                stored(place, length, |now| {
                    now.copy_from_slice(&bytes);
                    true
                });
            }
            10 => {
                self.memory[range].copy_from_slice(&bytes);
                stored(place, length, |_| false);
            }
            _ => {
                self.memory[range].copy_from_slice(&bytes);
                stored(0, u64::MAX, |_| unreachable!());
            }
        }
    }
}

/// Compares the recording with the machine. Returns how many bytes and pages it
/// knew.
fn compare(bytes: &[u8], machine: &Machine) -> (u64, u64) {
    let recording = Recording::open(bytes).unwrap();
    recording.verify(|_| true).unwrap();
    let (mut known, mut pages, mut count) = (0, 0, 0);
    states(&recording, &recording.lanes[0], |state| {
        let position = state.position();
        let found = &machine.found[position as usize];
        assert_eq!(state.context(), found.context);
        for (address, expected) in (0..).zip(&found.memory) {
            if let Some(byte) = state.physical_byte(address) {
                assert_eq!(byte, *expected, "{address:x} at {position}");
                known += 1;
            }
        }
        if let Some(address) = found.code {
            let ends = [address, address + 3];
            let is_known = ends.map(|address| state.page(address).is_some());
            assert_eq!(is_known, [true; 2], "{address:x} at {position}");
        }
        for number in 0..PAGES {
            let address = number << PAGE_BITS;
            let Some(page) = state.page(address) else {
                assert_eq!(state.byte(address), None);
                continue;
            };
            let is_there = |view: &View| view[number as usize] == Some(page);
            assert!(
                found.views.iter().any(is_there),
                "page {number} at {position}: {page:?}, not {:?}",
                found.views.map(|view| view[number as usize])
            );
            let place = page.frame << PAGE_BITS | 5;
            let expected = match page.is_device {
                true => None,
                false => state.physical_byte(place),
            };
            assert_eq!(state.byte(address + 5), expected);
            pages += 1;
        }
        count += 1;
    })
    .unwrap();
    assert_eq!(count, machine.found.len());
    let audit = audit(&recording).unwrap().unwrap();
    assert_eq!((audit.contradictions, audit.first), (0, None));
    assert!(audit.known > 0);
    (known, pages)
}

fn record_machine(settings: &mut Settings) {
    record_state(settings);
    settings.sources = settings.sources.with(Capabilities::TRANSLATIONS);
    settings.reports = Capabilities::DOMAINS;
    settings.chunk_instructions = 100;
}

fn play(change: impl Fn(&mut Settings), seed: u64, steps: usize) -> (Vec<u8>, Machine) {
    play_on(Machine::new(seed), change, steps)
}

fn play_on(
    mut machine: Machine,
    change: impl Fn(&mut Settings),
    steps: usize,
) -> (Vec<u8>, Machine) {
    let test = Test::with_lanes("machine-state", LaneKind::Machine, |settings| {
        record_machine(settings);
        change(settings);
    });
    enter(Context::default());
    for _ in 0..steps {
        machine.step();
        if machine.noise.below(8) == 0 {
            machine.interrupt();
        }
    }
    detach().unwrap().unwrap();
    (test.read(), machine)
}

/// A recording of the machine for other readers.
pub(crate) fn recording(seed: u64) -> Vec<u8> {
    let (bytes, machine) = play(|_| {}, seed, 600);
    compare(&bytes, &machine);
    bytes
}

fn run(change: impl Fn(&mut Settings), seed: u64) -> (u64, u64) {
    let (bytes, machine) = play(change, seed, 1500);
    compare(&bytes, &machine)
}

#[test]
fn memory_and_pages_are_those_of_the_machine() {
    for seed in 1..=4 {
        let (known, pages) = run(|_| {}, seed);
        assert!(known > 200_000 && pages > 2000, "{known} {pages}");
    }
}

#[test]
fn the_pages_of_instructions_are_known() {
    for seed in 21..=24 {
        let mut machine = Machine::new(seed);
        machine.has_code = true;
        let (bytes, machine) = play_on(machine, |_| {}, 1500);
        let (known, pages) = compare(&bytes, &machine);
        assert!(known > 200_000 && pages > 2000, "{known} {pages}");
        let codes = machine.found.iter().filter(|found| found.code.is_some());
        assert!(codes.count() > 1000);
    }
}

#[test]
fn nothing_is_known_about_what_other_cpus_do() {
    let (known, pages) = run(|settings| settings.filter.contexts = vec![0], 5);
    assert!(known > 10_000 && pages > 500, "{known} {pages}");
    let ranges = |settings: &mut Settings| {
        settings.plan.ranges = vec!["0x104:0x118".parse().unwrap()];
    };
    let (known, pages) = run(ranges, 6);
    assert!(known > 10_000 && pages > 500, "{known} {pages}");
}

/// A recording with checkpoints for other readers.
pub(crate) fn recording_with_checkpoints(seed: u64) -> Vec<u8> {
    let change = |settings: &mut Settings| settings.profile = Profile::Full;
    let (bytes, machine) = play(change, seed, 300);
    compare(&bytes, &machine);
    bytes
}

/// The system registers in a recording, as pairs of a CPU and a value.
fn registers(recording: &Recording<'_>) -> Vec<(u64, u64)> {
    let lane = &recording.lanes[0];
    let mut found = Vec::new();
    for number in 0..lane.chunks() {
        for (at, event) in recording.chunk(lane, number).unwrap().events {
            let Event::Other { code, payload } = event else {
                continue;
            };
            if let Some(SystemEvent::Registers { context, registers }) =
                SystemEvent::decode(code, &payload).unwrap()
            {
                assert_eq!(registers[0].name, "root");
                // They follow the first instruction of the CPU.
                assert!(number != 0 || at != 0);
                found.push((context, registers[0].bytes[0].into()));
            }
        }
    }
    found
}

#[test]
fn a_checkpoint_has_the_whole_memory() {
    for (seed, repeats) in [(11, false), (12, true), (13, true)] {
        let change = |settings: &mut Settings| {
            settings.profile = Profile::Full;
            settings.repeats_checkpoints = repeats;
        };
        let (bytes, machine) = play(change, seed, 1500);
        compare(&bytes, &machine);
        let recording = Recording::open(&bytes).unwrap();
        let mut complete = 0;
        states(&recording, &recording.lanes[0], |state| {
            let mut places = 0..FRAMES * PAGE;
            let is_complete = places.all(|address| state.physical_byte(address).is_some());
            // Nothing is known in front of the first instruction.
            assert!(state.position() != 1 || is_complete);
            assert!(state.position() != 0 || !is_complete);
            complete += u64::from(is_complete);
        })
        .unwrap();
        let found = registers(&recording);
        if repeats {
            // Some of the changes have no contents, which only lasts until the
            // next checkpoint.
            assert!(complete > 100, "{complete}");
            assert!(audit(&recording).unwrap().unwrap().compared > 100_000);
            assert!(found.len() > 20, "{found:?}");
        } else {
            let cpus: Vec<u64> = found.iter().map(|found| found.0).collect();
            assert_eq!(cpus, [0, 1]);
        }
    }
}

#[test]
fn cpus_without_memory_have_system_registers() {
    let change = |settings: &mut Settings| {
        settings.profile = Profile::Full;
        settings.sources = Capabilities::REGISTERS;
    };
    let test = Test::with_lanes("machine-registers", LaneKind::Machine, |settings| {
        record_machine(settings);
        change(settings);
    });
    let mut machine = Machine::new(8);
    enter(Context::default());
    for _ in 0..50 {
        machine.step();
        machine.interrupt();
    }
    detach().unwrap().unwrap();
    let bytes = test.read();
    let recording = Recording::open(&bytes).unwrap();
    assert_eq!(registers(&recording).len(), 2);
    let missing = Capabilities::CHECKPOINTS;
    assert!(!recording.config.capabilities.contains(missing));
    let mut pages = recording.directory.pages.iter();
    assert!(pages.all(|page| page.kind != PageKind::Contents as u8));
}

#[test]
fn a_profile_without_memory_has_no_pages() {
    let test = Test::with_lanes("machine-plain", LaneKind::Machine, |settings| {
        record_machine(settings);
        settings.without = vec![Feature::Memory];
    });
    let mut machine = Machine::new(7);
    enter(Context::default());
    for _ in 0..100 {
        machine.step();
        machine.interrupt();
    }
    detach().unwrap().unwrap();
    let bytes = test.read();
    let recording = Recording::open(&bytes).unwrap();
    let missing = Capabilities::TRANSLATIONS;
    assert!(!recording.config.capabilities.contains(missing));
    states(&recording, &recording.lanes[0], |state| {
        assert_eq!((state.page(0), state.physical_byte(0)), (None, None));
    })
    .unwrap();
    let chunk = recording.chunk(&recording.lanes[0], 0).unwrap();
    use crate::system::code;
    let codes = [code::TRANSLATED, code::STORED];
    let is_page = |event: &(u32, crate::chunk::Event)| codes.contains(&event.1.code());
    assert!(!chunk.events.iter().any(is_page));
}
