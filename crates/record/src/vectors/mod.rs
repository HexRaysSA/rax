//! Recordings that every reader has to understand in the same way.
//!
//! `tests/fixtures/record/vectors.txt` lists what a reader must find in the
//! files next to it. Its lines are:
//!
//! * `whole FILE DIGEST`: the digest of the transcript of the file.
//! * `cut FILE LENGTH OUTCOME`: the same for the first bytes of the file.
//! * `flip FILE PAGE OFFSET MASK OUTCOME`: the same after `MASK` was applied
//!   to one byte of a page and the digest of the page was corrected. The page
//!   after the last one is the directory.
//!
//! * `state FILE LANE INSTRUCTION ADDRESS LENGTH OUTCOME`,
//!   `physical FILE LANE INSTRUCTION ADDRESS LENGTH OUTCOME` and
//!   `pages FILE LANE INSTRUCTION ADDRESS COUNT OUTCOME`: what an instruction
//!   finds, see [`state`].
//!
//! An outcome is the first 16 digits of the digest, or `error` when the
//! recording must be rejected.

mod memory;
mod system;

use crate::arch::{Architecture, Isa};
use crate::chunk::{CONTEXTS, Capture, Chunk, Event, Outcome, PageUse, Registers, UNKNOWN_CONTEXT};
use crate::file::{Capabilities, Config, EndReason, LaneEnd, LaneStart, LaneWriter};
use crate::file::{FOOTER, Profile, Recording, Writer};
use crate::flow::classify;
use crate::form::{self, AccessShape, Flow, Form, Site, Slot, UNKNOWN_MODE, slots};
use crate::page::{Compression, PAGE_HEADER, Page};
use crate::rule::{Extend, FlagLayout, IMMEDIATE, OPS, Op, Rule, Shift, Width, evaluate};
use crate::session::machine_tests;
use crate::shadow::{READ, WRITTEN};
use crate::system::PAGE_BITS;
use crate::testing::{Guest, Random, straight_chunk};
use crate::wire::put_varint;
use crate::{audit, transcript};
use rax_core::guest::ArchKind;
use rax_digest::Sha256;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::PathBuf;

fn folder() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/record")
}

fn hex(digest: &[u8]) -> String {
    let mut text = String::new();
    for byte in digest {
        write!(text, "{byte:02x}").unwrap();
    }
    text
}

fn outcome(file: &[u8]) -> String {
    match Recording::open(file).and_then(|recording| transcript::digest(&recording)) {
        Ok(digest) => hex(&digest[..8]),
        Err(_) => "error".into(),
    }
}

/// The digest of what an instruction finds. A value that is not known counts as
/// 0, and each other one as 1 and its contents. The values are:
///
/// * `state`: after the context of the instruction, all cells, and the bytes from
///   an address on.
/// * `physical`: the bytes from a physical address on.
/// * `pages`: the frames of the pages from an address on, whose contents are the
///   number and 1 if a device answers there.
fn state(file: &[u8], kind: &str, lane: usize, place: [u64; 3]) -> String {
    fn put<const N: usize>(found: &mut Vec<u8>, value: Option<[u8; N]>) {
        found.push(value.is_some().into());
        found.extend(value.into_iter().flatten());
    }
    let [instruction, address, count] = place;
    let recording = Recording::open(file).unwrap();
    let cells = recording.config.architecture.cells as u16;
    let mut found = Vec::new();
    audit::states(&recording, &recording.lanes[lane], |state| {
        if state.position() != instruction {
            return;
        }
        let places = (0..count).map(|index| address + index);
        match kind {
            "state" => {
                put_varint(&mut found, state.context());
                let registers = state.registers();
                for cell in 0..cells {
                    put(&mut found, registers.get(cell).map(u64::to_le_bytes));
                }
                places.for_each(|place| put(&mut found, state.byte(place).map(|byte| [byte])));
            }
            "physical" => {
                let bytes = places.map(|place| state.physical_byte(place));
                bytes.for_each(|byte| put(&mut found, byte.map(|byte| [byte])));
            }
            "pages" => {
                for number in 0..count {
                    let page = state.page(address + (number << PAGE_BITS));
                    put(&mut found, page.map(|page| page.frame.to_le_bytes()));
                    found.extend(page.map(|page| u8::from(page.is_device)));
                }
            }
            kind => panic!("unknown vector {kind}"),
        }
    })
    .unwrap();
    assert!(!found.is_empty(), "there is no instruction {instruction}");
    let mut digest = Sha256::new();
    digest.update(&found);
    hex(&digest.finalize()[..8])
}

/// Offset and length of every page, the last of which is the directory.
fn places(file: &[u8]) -> Vec<(usize, usize)> {
    let directory = Recording::open(file).unwrap().directory;
    let pages = directory.pages.iter();
    let mut places: Vec<(usize, usize)> = pages
        .map(|page| (page.offset as usize, page.length as usize))
        .collect();
    let end = directory.end as usize;
    places.push((end, file.len() - FOOTER - end));
    places
}

/// Changes a byte of a page and corrects the digest of the page.
fn flip(file: &[u8], page: usize, offset: usize, mask: u8) -> Vec<u8> {
    let (start, length) = places(file)[page];
    let mut file = file.to_vec();
    let page = &mut file[start..start + length];
    page[offset] ^= mask;
    let mut digest = Sha256::new();
    digest.update(&page[..32]);
    digest.update(&page[PAGE_HEADER..]);
    page[32..PAGE_HEADER].copy_from_slice(&digest.finalize());
    file
}

fn check(line: &str) {
    let fields: Vec<&str> = line.split(' ').collect();
    let file = std::fs::read(folder().join(fields[1])).unwrap();
    let number = |field: usize| fields[field].parse::<usize>().unwrap();
    let found = match fields[0] {
        "whole" => {
            let recording = Recording::open(&file).unwrap();
            recording.verify(|_| true).unwrap();
            hex(&transcript::digest(&recording).unwrap())
        }
        "cut" => outcome(&file[..number(2)]),
        "flip" => outcome(&flip(&file, number(2), number(3), number(4) as u8)),
        kind => {
            let place = [3, 4, 5].map(|field| number(field) as u64);
            state(&file, kind, number(2), place)
        }
    };
    assert_eq!(&found, fields.last().unwrap(), "{line}");
}

#[test]
fn recordings_are_read_as_specified() {
    let list = std::fs::read_to_string(folder().join("vectors.txt")).unwrap();
    let lines: Vec<&str> = list.lines().collect();
    std::thread::scope(|scope| {
        for part in lines.chunks(lines.len().div_ceil(8)) {
            scope.spawn(|| part.iter().for_each(|line| check(line)));
        }
    });
    let count = |kind: &str| lines.iter().filter(|line| line.starts_with(kind)).count();
    assert!(count("whole ") >= 7 && count("cut ") >= 40 && count("flip ") >= 1000);
    assert!(count("state ") >= 100 && count("physical ") >= 50 && count("pages ") >= 50);
}

#[test]
fn the_index_has_the_bytes_of_a_page() {
    let file = std::fs::read(folder().join("memory.rxt")).unwrap();
    let recording = Recording::open(&file).unwrap();
    let audit = audit::audit(&recording).unwrap().unwrap();
    assert!(audit.known > 1000 && audit.contradictions == 0, "{audit:?}");
    let index = &recording.index(&recording.lanes[0]).unwrap()[0];
    let lists = index.pages.iter().flat_map(|page| {
        let chunks = page.reads.union(&page.writes).len();
        (0..chunks).map(|chunk| page.spans.get(chunk).len())
    });
    let lists: Vec<usize> = lists.collect();
    assert!(lists.iter().any(|spans| *spans > 5), "{lists:?}");
    assert!(lists.iter().any(|spans| *spans == 4), "{lists:?}");
}

#[test]
fn contents_agree_with_the_instructions() {
    for name in ["contents.rxt", "checkpoints.rxt"] {
        let file = std::fs::read(folder().join(name)).unwrap();
        let recording = Recording::open(&file).unwrap();
        let audit = audit::audit(&recording).unwrap().unwrap();
        assert_eq!(audit.contradictions, 0, "{name}: {audit:?}");
        assert!(audit.known > 500, "{name}: {audit:?}");
    }
}

#[test]
fn a_replay_knows_only_what_was_observed() {
    let file = std::fs::read(folder().join("partial.rxt")).unwrap();
    let recording = Recording::open(&file).unwrap();
    let lane = &recording.lanes[0];
    let forms = recording.forms(lane).unwrap();
    let chunk = recording.chunk(lane, 0).unwrap();
    let architecture = &recording.config.architecture;
    let mut replay = chunk.replay(&forms, architecture).unwrap();
    replay.run_to(chunk.instructions).unwrap();
    assert_eq!(replay.context(), UNKNOWN_CONTEXT);
    let registers = replay.registers();
    let known =
        (0..architecture.cells as u16).filter_map(|cell| Some((cell, registers.get(cell)?)));
    assert_eq!(known.collect::<Vec<_>>(), [(0, 0x5004), (1, 9), (3, 6)]);
    let memory: Vec<Option<u8>> = (0x5ffa..0x6002).map(|at| replay.memory(at)).collect();
    let bytes = [0xff, 0x33, 0xff, 0x44].map(Some);
    assert_eq!(memory[..4], bytes);
    assert_eq!(memory[4..], [None, Some(0x55), Some(0x22), None]);
}

/// Records a guest in two lanes, the second separated from the first.
fn guest(
    architecture: Architecture,
    seed: u64,
    chunks: usize,
    instructions: usize,
    compression: Compression,
) -> Vec<u8> {
    let mut guest = Guest::new(architecture.clone(), seed, 40);
    guest.quiet = 25;
    let config = Config {
        architecture: architecture.clone(),
        profile: Profile::Standard,
        capabilities: Capabilities::REGISTERS.with(Capabilities::READS),
        chunk_instructions: instructions as u32,
        properties: vec![("program".into(), "synthetic guest".into())],
    };
    let mut writer = Writer::new(Vec::new(), &config, compression).unwrap();
    let (mut lane, pages) = LaneWriter::new(1, "main", &architecture, compression).unwrap();
    writer.append(&pages).unwrap();
    let mut capture = Capture::default();
    guest.introduce(&mut capture);
    let mut epoch = 0;
    let mut child = None;
    for number in 0..chunks {
        if number == chunks * 2 / 3 {
            let (next, pages) = lane.clone().separate(2, "child").unwrap();
            writer.append(&pages).unwrap();
            let end = lane.finish(EndReason::GuestExit, Some(12), "status 3");
            writer.append(&end.unwrap()).unwrap();
            child = Some(next);
            lane = child.clone().unwrap();
        }
        guest.run(instructions, &mut capture);
        guest.jump();
        let pages = lane.write(std::mem::take(&mut capture), epoch).unwrap();
        writer.append(&pages).unwrap();
        epoch += 3;
    }
    assert!(child.is_some());
    let end = lane.finish(EndReason::InstructionLimit, None, "");
    writer.append(&end.unwrap()).unwrap();
    writer.finish().unwrap().0
}

/// Values at which operations change their behaviour, and others.
fn interesting(random: &mut Random) -> u64 {
    let edges = [
        0,
        1,
        0x7f,
        0x80,
        0xff,
        0x7fff,
        0x8000,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        1 << 63,
        u64::MAX >> 1,
        u64::MAX,
        1.5f64.to_bits(),
        (-3.25e10f64).to_bits(),
        u64::from(0.75f32.to_bits()) << 32 | u64::from((-2.5f32).to_bits()),
    ];
    match random.below(4) {
        0 | 1 => random.pick(&edges),
        2 => random.next() >> random.below(64),
        _ => random.next(),
    }
}

/// A rule for `op` that can use the operands below `limit`.
fn rule(random: &mut Random, op: Op, width: Width, limit: usize) -> Rule {
    let shape = op.shape();
    let float = shape.float;
    let mut rule = Rule {
        op,
        ..Rule::default()
    };
    if shape.x {
        rule.x = random.below(limit) as u16;
        rule.extend_x = match float {
            true => Extend::None,
            false => random.pick(&Extend::ALL),
        };
    }
    if shape.x || op == Op::Condition {
        rule.width = if float { Width::W64 } else { width };
    }
    let mut constant = shape.constant || matches!(op, Op::Add | Op::Sub);
    if shape.y {
        rule.y = random.below(limit) as u16;
        if random.below(4) == 0 {
            rule.y = IMMEDIATE;
            constant = true;
        } else if !float && random.next() & 1 == 0 {
            rule.extend_y = random.pick(&Extend::ALL);
            rule.shift_y = Shift {
                kind: random.below(4) as u8,
                amount: random.below(64) as u8,
            };
        }
    }
    if shape.z {
        rule.z = random.below(limit) as u16;
    }
    if constant {
        rule.constant = interesting(random);
    }
    rule
}

/// A recording whose values all come from rules. Every operation occurs with
/// every width.
fn rules(architecture: Architecture, seed: u64) -> Vec<u8> {
    let mut random = Random(seed);
    let cells = architecture.cells;
    let layout: FlagLayout = architecture.flag_layout();
    let mut state: Vec<u64> = (0..cells).map(|_| interesting(&mut random)).collect();
    let mut initial = Registers::new(cells);
    for (cell, value) in state.iter().enumerate() {
        initial.set(cell as u16, *value);
    }
    let mut forms = Vec::new();
    let mut events = Vec::new();
    let mut address = 0x1_0000;
    for number in 0..(usize::from(OPS) - 2) * Width::ALL.len() * 4 {
        if number % 8 == 0 {
            let changes = (0..6).map(|_| (random.below(cells) as u16, interesting(&mut random)));
            let changes: Vec<(u16, u64)> = changes.collect();
            for (cell, value) in &changes {
                state[usize::from(*cell)] = *value;
            }
            events.push((number as u32, Event::Registers(changes)));
        }
        let op = Op::from_code((2 + number % (usize::from(OPS) - 2)) as u8).unwrap();
        let width = Width::ALL[number / (usize::from(OPS) - 2) % Width::ALL.len()];
        let size = 1 + random.below(20) as u8;
        let access = |write| AccessShape { write, size };
        // The second access reads what the first one has written.
        let accesses = match random.below(3) {
            0 => vec![access(true)],
            1 => vec![access(true), access(false)],
            _ => Vec::new(),
        };
        let first = random.below(cells) as u16;
        let second = (usize::from(first) + 1 + random.below(cells - 1)) % cells;
        let written = vec![first, second as u16];
        let flags = architecture
            .flags
            .map_or(0, |cell| state[usize::from(cell)]);
        let mut operands = state.clone();
        let mut rules = Vec::new();
        for slot in slots(&accesses, &written) {
            let (old, mask) = match slot {
                Slot::Data { access, lane } => {
                    let size = accesses[usize::from(access)].lane_size(lane.into());
                    (0, u64::MAX >> (64 - 8 * u32::from(size)))
                }
                Slot::Cell(cell) => (state[usize::from(cell)], u64::MAX),
                Slot::Address { .. } => (0, u64::MAX),
            };
            let rule = match slot {
                Slot::Address { access: 0 } => Rule {
                    extend_x: Extend::Zero16,
                    ..Rule::copy(random.below(cells) as u16, 0x100)
                },
                Slot::Address { .. } => Rule::copy(cells as u16, 0),
                Slot::Data { access: 1, .. } => Rule {
                    op: Op::Memory,
                    ..Rule::default()
                },
                _ => rule(&mut random, op, width, operands.len()),
            };
            rules.push(rule);
            operands.push(match slot {
                Slot::Data { access: 1, lane } => operands[cells + 1 + usize::from(lane)],
                _ => evaluate(&rule, &operands, old, flags, layout) & mask,
            });
        }
        let results = operands.len() - written.len();
        for (cell, value) in written.iter().zip(&operands[results..]) {
            state[usize::from(*cell)] = *value;
        }
        let bytes = vec![op as u8, width as u8];
        forms.push(Form {
            site: Site {
                address,
                mode: 1,
                flow: Flow::Sequential,
                bytes,
            },
            accesses,
            cells: written,
            rules,
        });
        address += 2;
    }
    straight(architecture, 0, &initial, &forms, &events)
}

/// The memory pages that a chunk uses, and whether memory may have changed that
/// they leave out.
fn used_pages(page: &[u8], forms: &[Form], architecture: &Architecture) -> (Vec<PageUse>, bool) {
    let mut pages = BTreeMap::new();
    let mut barrier = false;
    let mut add = |write: bool, address: u64, length: u64| {
        let end = address + length.saturating_sub(1);
        for page in address >> 12..=end >> 12 {
            *pages.entry(page).or_insert(0) |= if write { WRITTEN } else { READ };
        }
    };
    let chunk = Chunk::parse(Page::parse(page).unwrap(), architecture).unwrap();
    for (_, event) in &chunk.events {
        match event {
            Event::UnknownTransfer { length, .. } if *length >= 1 << 20 => barrier = true,
            Event::UnknownTransfer {
                write,
                address,
                length,
            } => add(*write, *address, *length),
            event => assert!(matches!(event, Event::Registers(_)), "{event:?}"),
        }
    }
    let mut replay = chunk.replay(forms, architecture).unwrap();
    while let Some(step) = replay.step().unwrap() {
        let form = &forms[step.position as usize];
        for (slot, value) in form.slots().iter().zip(step.values) {
            if let Slot::Address { access } = slot {
                let shape = form.accesses[usize::from(*access)];
                add(shape.write, *value, shape.size.into());
            }
        }
    }
    let pages = pages.into_iter().map(|(number, uses)| PageUse {
        number,
        uses,
        spans: Vec::new(),
    });
    (pages.collect(), barrier)
}

/// A recording that runs each form once and stores no values.
fn straight(
    architecture: Architecture,
    context: u64,
    registers: &Registers,
    forms: &[Form],
    events: &[(u32, Event)],
) -> Vec<u8> {
    let config = Config {
        architecture,
        profile: Profile::Full,
        capabilities: Capabilities::default(),
        chunk_instructions: forms.len() as u32,
        properties: Vec::new(),
    };
    let compression = Compression::Balanced;
    let mut writer = Writer::new(Vec::new(), &config, compression).unwrap();
    let end = LaneEnd {
        reason: EndReason::Completed,
        instructions: forms.len() as u64,
        forms: forms.len() as u64,
        chunks: 1,
        omitted: Some(0),
        detail: String::new(),
    };
    // Only a replay tells which memory the rules use.
    let chunk = |pages: &[PageUse], barrier| {
        straight_chunk(forms.len(), context, registers, events, pages, barrier)
    };
    let draft = chunk(&[], false).seal(compression).unwrap();
    let (used, barrier) = used_pages(&draft, forms, &config.architecture);
    let pages = [
        LaneStart::default().encode(0),
        form::encode(0, 0, forms),
        chunk(&used, barrier),
        end.encode(0),
    ];
    for page in pages {
        writer.append(&[page.seal(compression).unwrap()]).unwrap();
    }
    writer.finish().unwrap().0
}

/// What a source can tell that saw only a part of the execution: registers that
/// are unknown until an instruction sets them, accesses without their contents,
/// and neither the mode nor the context.
fn partial() -> Vec<u8> {
    let architecture = Architecture::x86_64();
    let mut registers = Registers::new(architecture.cells);
    registers.set(3, 0x5000);
    let constant = |constant| Rule {
        op: Op::Const,
        constant,
        ..Rule::default()
    };
    let add = |x, constant| Rule {
        op: Op::Add,
        x,
        y: IMMEDIATE,
        constant,
        ..Rule::default()
    };
    let write = |size| AccessShape { write: true, size };
    // Accesses, changed cells and the rules of their values. An unknown cell
    // counts as zero when a rule uses it.
    let works = [
        (vec![write(16)], Vec::new(), {
            vec![constant(0x5ff8), constant(!0), constant(0x1122)]
        }),
        (Vec::new(), vec![0], vec![add(3, 4)]),
        (Vec::new(), vec![1, 3], vec![add(2, 9), constant(6)]),
        (vec![write(1)], Vec::new(), {
            vec![constant(0x5ffb), constant(0x33)]
        }),
        (vec![write(1)], Vec::new(), {
            vec![constant(0x5ffd), constant(0x44)]
        }),
        (vec![write(1)], Vec::new(), {
            vec![constant(0x5fff), constant(0x55)]
        }),
    ];
    let forms = works
        .into_iter()
        .enumerate()
        .map(|(index, (accesses, cells, rules))| Form {
            site: Site {
                address: 0x1000 + index as u64,
                mode: UNKNOWN_MODE,
                flow: Flow::Unknown,
                bytes: Vec::new(),
            },
            accesses,
            cells,
            rules,
        });
    let forms: Vec<Form> = forms.collect();
    let unknown = |write, address, length| Event::UnknownTransfer {
        write,
        address,
        length,
    };
    let events = [
        (3, unknown(false, 0x5ffc, 1)),
        (4, unknown(true, 0x5ffe, 1)),
        (5, unknown(true, 0x6000, 0)),
        (5, unknown(true, 0x6001, 0x10_0000)),
    ];
    straight(architecture, UNKNOWN_CONTEXT, &registers, &forms, &events)
}

/// Records only the instructions of several CPUs of an architecture whose
/// registers are not described. The numbers of the contexts are spread over the
/// whole range.
fn contexts(seed: u64) -> Vec<u8> {
    let architecture = Architecture::of(ArchKind::CortexM);
    let sites: [(u64, &[u8]); 4] = [
        (0x40, &[0x01, 0x38]),             // subs r0, #1
        (0x42, &[0xfd, 0xd1]),             // bne 40
        (0x44, &[0x00, 0xdf]),             // svc #0
        (0x46, &[0xd0, 0xe9, 0x00, 0x23]), // ldrd r2, r3, [r0]
    ];
    let numbers = [0, 7, 1 << 32, 1 << 32 | 7, CONTEXTS - 1];
    let config = Config {
        architecture: architecture.clone(),
        profile: Profile::Instructions,
        capabilities: Capabilities::INSTRUCTION_BYTES,
        chunk_instructions: 100,
        properties: Vec::new(),
    };
    let compression = Compression::Balanced;
    let mut writer = Writer::new(Vec::new(), &config, compression).unwrap();
    let start = LaneWriter::new(0, "machine", &architecture, compression);
    let (mut lane, pages) = start.unwrap();
    writer.append(&pages).unwrap();
    let mut random = Random(seed);
    let mut capture = Capture::default();
    for (address, bytes) in sites {
        capture.site(Site {
            address,
            mode: 0,
            flow: classify(Isa::CortexM, 0, bytes),
            bytes: bytes.to_vec(),
        });
    }
    for epoch in 0..3 {
        while capture.len() < 100 {
            if random.below(8) == 0 {
                let context = random.pick(&numbers);
                capture.event(Event::Switch { context });
            }
            let site = random.below(sites.len());
            if site == 3 {
                capture.event(Event::Outcome(Outcome::Faulted));
            }
            capture.finish(site as u32);
        }
        let pages = lane.write(std::mem::take(&mut capture), epoch).unwrap();
        writer.append(&pages).unwrap();
    }
    let end = lane.finish(EndReason::Cancelled, Some(0), "");
    writer.append(&end.unwrap()).unwrap();
    writer.finish().unwrap().0
}

/// Lists a file and some of its beginnings.
fn list_file(name: &str, file: &[u8], random: &mut Random, list: &mut String) {
    let recording = Recording::open(file).unwrap();
    let digest = transcript::digest(&recording).unwrap();
    writeln!(list, "whole {name} {}", hex(&digest)).unwrap();
    for _ in 0..8 {
        let length = random.below(file.len());
        let found = outcome(&file[..length]);
        writeln!(list, "cut {name} {length} {found}").unwrap();
    }
}

/// Lists `count` changes to a file.
fn list_changes(name: &str, file: &[u8], count: u32, random: &mut Random, list: &mut String) {
    let places = places(file);
    for number in 0..count {
        let page = match number % 10 {
            0 => places.len() - 1,
            _ => random.below(places.len()),
        };
        let length = places[page].1;
        let offset = match random.below(12) {
            0 => 4 + random.below(28),
            _ if length == PAGE_HEADER => 4,
            _ => PAGE_HEADER + random.below(length - PAGE_HEADER),
        };
        let mask = match random.next() & 1 {
            0 => 1 << random.below(8),
            _ => 1 + random.below(255) as u8,
        };
        let found = outcome(&flip(file, page, offset, mask));
        writeln!(list, "flip {name} {page} {offset} {mask} {found}").unwrap();
    }
}

/// Lists what an instruction of the first lane finds, see [`state`].
fn list_state(name: &str, file: &[u8], kind: &str, place: [u64; 3], list: &mut String) {
    list_lane_state(name, file, (kind, 0), place, list);
}

fn list_lane_state(
    name: &str,
    file: &[u8],
    (kind, lane): (&str, usize),
    place: [u64; 3],
    list: &mut String,
) {
    let found = state(file, kind, lane, place);
    let [instruction, address, count] = place;
    writeln!(
        list,
        "{kind} {name} {lane} {instruction} {address} {count} {found}"
    )
    .unwrap();
}

/// Lists what instructions of a machine find.
fn list_machine(name: &str, file: &[u8], random: &mut Random, list: &mut String) {
    let recording = Recording::open(file).unwrap();
    let count = recording.lanes[0].end.as_ref().unwrap().instructions;
    for _ in 0..60 {
        let instruction = random.next() % count;
        let address = random.next() % (machine_tests::PAGES << PAGE_BITS);
        let length = 1 + random.next() % 200;
        let place = [instruction, address, length];
        list_state(name, file, "state", place, list);
        let address = random.next() % (machine_tests::FRAMES << PAGE_BITS);
        let place = [instruction, address, length];
        list_state(name, file, "physical", place, list);
        let place = [instruction, 0, machine_tests::PAGES + 1];
        list_state(name, file, "pages", place, list);
    }
}

/// Writes the list and the files that do not exist yet. A recording of an
/// older writer must stay readable, so delete files only for a new version of
/// the format. New files belong at the end, where they do not change the lines
/// of the others.
#[test]
#[ignore = "replaces the vectors"]
fn write_vectors() {
    use Compression::{Archive, Balanced, Fast, None};
    fn keep<const N: usize>(files: [(&str, Vec<u8>); N]) -> [(&str, Vec<u8>); N] {
        files.map(|(name, new)| {
            let path = folder().join(name);
            let file = std::fs::read(&path).unwrap_or(new);
            std::fs::write(path, &file).unwrap();
            (name, file)
        })
    }
    std::fs::create_dir_all(folder()).unwrap();
    let files = keep([
        (
            "x86_64.rxt",
            guest(Architecture::x86_64(), 1, 9, 400, Balanced),
        ),
        (
            "aarch64.rxt",
            guest(Architecture::aarch64(), 2, 9, 90, None),
        ),
        (
            "riscv64.rxt",
            guest(Architecture::riscv64(), 3, 9, 60, None),
        ),
        (
            "aarch32.rxt",
            guest(Architecture::aarch32(), 4, 6, 70, None),
        ),
        (
            "groups.rxt",
            guest(Architecture::riscv64(), 5, 400, 7, Archive),
        ),
        ("rules-x86.rxt", rules(Architecture::x86_64(), 6)),
        ("rules-arm.rxt", rules(Architecture::aarch64(), 7)),
        ("rules-plain.rxt", rules(Architecture::riscv64(), 8)),
        ("fast.rxt", guest(Architecture::aarch64(), 9, 3, 500, Fast)),
    ]);
    let mut random = Random(99);
    let mut list = String::new();
    for (name, file) in &files {
        list_file(name, file, &mut random, &mut list);
    }
    for (name, file) in &files[1..4] {
        list_changes(name, file, 500, &mut random, &mut list);
    }
    for (name, file) in &keep([("contexts.rxt", contexts(10)), ("partial.rxt", partial())]) {
        list_file(name, file, &mut random, &mut list);
        list_changes(name, file, 200, &mut random, &mut list);
    }
    let files = [
        ("programs.rxt", system::programs()),
        ("machine.rxt", system::machine()),
    ];
    for (name, file) in &keep(files) {
        list_file(name, file, &mut random, &mut list);
        list_changes(name, file, 50, &mut random, &mut list);
    }
    for (name, file) in &keep([("memory.rxt", memory::memory(11))]) {
        list_file(name, file, &mut random, &mut list);
        list_changes(name, file, 200, &mut random, &mut list);
        for _ in 0..200 {
            let instruction = random.next() % 2000;
            let place = random.pick(&[0x7fa0, 0x8000, 0x2_0400, 0x3_0000, 0x3_0fc0]);
            let address = place + random.next() % 64;
            let length = 1 + random.next() % 40;
            list_state(
                name,
                file,
                "state",
                [instruction, address, length],
                &mut list,
            );
        }
    }
    for (name, file) in &keep([("paged.rxt", machine_tests::recording(12))]) {
        list_file(name, file, &mut random, &mut list);
        list_changes(name, file, 100, &mut random, &mut list);
        list_machine(name, file, &mut random, &mut list);
    }
    for (name, file) in &keep([("contents.rxt", memory::contents(13))]) {
        list_file(name, file, &mut random, &mut list);
        list_changes(name, file, 200, &mut random, &mut list);
        for _ in 0..200 {
            let lane = random.below(2);
            let instruction = random.next() % [1000, 500][lane];
            let places = [0x7fa0, 0x8000, 0x1_dfe0, 0x2_0400, 0x3_0000, 1 << 32];
            let address = random.pick(&places) + random.next() % 64;
            let place = [instruction, address, 1 + random.next() % 40];
            list_lane_state(name, file, ("state", lane), place, &mut list);
        }
    }
    let file = machine_tests::recording_with_checkpoints(14);
    for (name, file) in &keep([("checkpoints.rxt", file)]) {
        list_file(name, file, &mut random, &mut list);
        list_changes(name, file, 100, &mut random, &mut list);
        list_machine(name, file, &mut random, &mut list);
    }
    std::fs::write(folder().join("vectors.txt"), list).unwrap();
}
