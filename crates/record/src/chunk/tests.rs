use super::*;
use crate::arch::Architecture;
use crate::form::{self, Form, Slot};
use crate::page::{Compression, Page};
use crate::spans::{Bits, from_bits};
use crate::testing::{Entry, Guest, Random};
use std::collections::BTreeMap;
use std::iter;

/// Compares a chunk with the log of the guest.
fn check(chunk: &Chunk<'_>, forms: &[Form], architecture: &Architecture, log: &[Entry]) {
    assert_eq!(chunk.instructions as usize, log.len());
    let mut replay = chunk.replay(forms, architecture).unwrap();
    for (index, entry) in log.iter().enumerate() {
        replay.prepare().unwrap();
        assert_eq!(
            (replay.context(), replay.window()),
            (entry.context, entry.window)
        );
        let registers = replay.registers().clone();
        for (cell, value) in entry.before.iter().enumerate() {
            assert_eq!(
                registers.get(cell as u16),
                Some(*value),
                "cell {cell} at {index}"
            );
        }
        for (address, byte) in &entry.memory {
            // The replay may not know a byte, but it must never be wrong.
            if let Some(known) = replay.memory(*address) {
                assert_eq!(known, *byte, "memory {address:#x} at {index}");
            }
        }
        let step = replay.step().unwrap().unwrap();
        let form = &forms[chunk.forms[step.form as usize] as usize];
        assert_eq!(form.site.address, entry.address);
        let mut accesses: Vec<(bool, u64, Vec<u8>)> = Vec::new();
        for (slot, value) in form.slots().into_iter().zip(step.values) {
            match slot {
                Slot::Address { access } => {
                    let write = form.accesses[usize::from(access)].write;
                    accesses.push((write, *value, Vec::new()));
                }
                Slot::Data { access, lane } => {
                    let size = form.accesses[usize::from(access)].lane_size(lane.into());
                    let bytes = &value.to_le_bytes()[..usize::from(size)];
                    accesses[usize::from(access)].2.extend_from_slice(bytes);
                }
                Slot::Cell(cell) => {
                    let changed = entry.changes.iter().rfind(|change| change.0 == cell);
                    let after = changed.map_or(entry.before[usize::from(cell)], |change| change.1);
                    assert_eq!(*value, after, "new value of cell {cell} at {index}");
                }
            }
        }
        for (cell, _) in &entry.changes {
            assert!(form.cells.contains(cell));
        }
        let transferred = chunk.events.iter().any(|(position, event)| {
            let transfer = matches!(event, Event::Transfer { .. } | Event::KnownTransfer { .. });
            *position as usize == index && transfer
        });
        if !transferred {
            assert_eq!(accesses, entry.accesses);
        }
    }
    assert!(replay.step().unwrap().is_none());
    replay.finish().unwrap();
}

/// The pages as the log and the events tell them, with the uses of `pages`.
fn used_pages(chunk: &Chunk<'_>, log: &[Entry], pages: &[PageUse]) -> Vec<PageUse> {
    let mut used: BTreeMap<u64, Bits> = BTreeMap::new();
    let mut add = |address: u64, length: u64| {
        for offset in 0..length {
            let address = address.wrapping_add(offset);
            let bits = used.entry(address >> 12).or_insert([0; 64]);
            bits[address as usize % 4096 / 64] |= 1 << (address % 64);
        }
    };
    for (_, address, bytes) in log.iter().flat_map(|entry| &entry.accesses) {
        add(*address, bytes.len() as u64);
    }
    for (_, event) in &chunk.events {
        match event {
            Event::Memory { address, bytes } => add(*address, bytes.len() as u64),
            Event::MemoryUnknown { address, length } if *length < 1 << 20 => {
                add(*address, *length);
            }
            _ => {}
        }
    }
    let uses = pages.iter().map(|page| page.uses).chain(iter::repeat(0));
    let used = used.iter().zip(uses).map(|((number, bits), uses)| PageUse {
        number: *number,
        uses,
        spans: from_bits(bits),
    });
    used.collect()
}

struct Recorded {
    architecture: Architecture,
    forms: Vec<Form>,
    pages: Vec<Vec<u8>>,
}

/// Records `lengths` as chunks and checks each of them.
fn record(mut guest: Guest, lengths: &[usize]) -> Recorded {
    let architecture = guest.architecture.clone();
    let mut encoder = Encoder::new(0, &architecture);
    let mut forms = Vec::new();
    let mut pages = Vec::new();
    let mut base = 0;
    for (number, length) in lengths.iter().enumerate() {
        let mut capture = Capture::default();
        if number == 0 {
            guest.introduce(&mut capture);
        }
        let log = guest.run(*length, &mut capture);
        guest.jump();
        let encoded = encoder.encode(capture, number as u64).unwrap();
        if let Some(code) = encoded.code {
            let code = code.seal(Compression::None).unwrap();
            let code = Page::parse(&code).unwrap();
            assert_eq!(code.header.base, forms.len() as u64);
            forms.extend(form::decode(&code, architecture.cells).unwrap());
        }
        let page = encoded.chunk.seal(Compression::Fast).unwrap();
        let chunk = Chunk::parse(Page::parse(&page).unwrap(), &architecture).unwrap();
        assert_eq!((chunk.base(), chunk.epoch), (base, number as u64));
        let mut summary = encoded.summary;
        assert_eq!(summary.pages, used_pages(&chunk, &log, &summary.pages));
        summary.pages.iter_mut().for_each(|page| page.spans.clear());
        assert_eq!(chunk.summary(), Ok(summary));
        check(&chunk, &forms, &architecture, &log);
        base += *length as u64;
        pages.push(page);
    }
    assert_eq!(
        (encoder.instructions(), encoder.forms()),
        (base, forms.len())
    );
    Recorded {
        architecture,
        forms,
        pages,
    }
}

#[test]
fn recorded_execution_is_restored_exactly() {
    let architectures = [
        Architecture::x86_64(),
        Architecture::aarch64(),
        Architecture::riscv64(),
        Architecture::aarch32(),
    ];
    std::thread::scope(|scope| {
        for (seed, architecture) in architectures.into_iter().cycle().take(12).enumerate() {
            scope.spawn(move || {
                let mut guest = Guest::new(architecture, seed as u64, 150);
                guest.quiet = [0, 10, 200][seed % 3];
                record(guest, &[1500, 0, 1, 700, 2000]);
            });
        }
    });
}

#[test]
fn a_dispatcher_with_many_targets_is_restored() {
    // One instruction with more followers than a choice fits in one byte.
    let architecture = Architecture::riscv64();
    let mut capture = Capture::default();
    capture.event(Event::Registers(vec![(0, 0)]));
    let mut random = Random(3);
    let mut expected = Vec::new();
    for site in 0..700u32 {
        capture.site(form::Site {
            address: u64::from(site) * 4,
            bytes: vec![site as u8; 4],
            ..form::Site::default()
        });
    }
    for _ in 0..5000 {
        let target = 1 + random.below(699) as u32;
        for site in [0, target] {
            capture.finish(site);
            expected.push(u64::from(site) * 4);
        }
    }
    let encoded = Encoder::new(0, &architecture).encode(capture, 0).unwrap();
    let code = encoded.code.unwrap().seal(Compression::None).unwrap();
    let forms = form::decode(&Page::parse(&code).unwrap(), architecture.cells).unwrap();
    let page = encoded.chunk.seal(Compression::None).unwrap();
    let chunk = Chunk::parse(Page::parse(&page).unwrap(), &architecture).unwrap();
    let path = chunk.path().unwrap();
    let form = |local: &u32| &forms[chunk.forms[*local as usize] as usize];
    let addresses: Vec<u64> = path.iter().map(|local| form(local).site.address).collect();
    assert_eq!(addresses, expected);
}

#[test]
fn replay_can_stop_and_continue_anywhere() {
    let recorded = record(Guest::new(Architecture::aarch64(), 77, 60), &[900]);
    let page = Page::parse(&recorded.pages[0]).unwrap();
    let chunk = Chunk::parse(page, &recorded.architecture).unwrap();
    let mut slow = chunk
        .replay(&recorded.forms, &recorded.architecture)
        .unwrap();
    for position in (0..=900).step_by(45) {
        let mut fast = chunk
            .replay(&recorded.forms, &recorded.architecture)
            .unwrap();
        fast.run_to(position).unwrap();
        slow.run_to(position).unwrap();
        assert_eq!(fast.registers(), slow.registers());
        assert_eq!(fast.position(), position);
    }
    assert!(slow.run_to(901).is_err());
}

#[test]
fn unusable_captures_are_errors() {
    let architecture = Architecture::x86_64();
    // A change of a register whose value was never given.
    let mut capture = Capture::default();
    capture.site(form::Site::default());
    capture.cell(3, 1);
    capture.finish(0);
    assert!(Encoder::new(0, &architecture).encode(capture, 0).is_err());
    // An instruction that was not announced.
    let mut capture = Capture::default();
    capture.finish(0);
    assert!(Encoder::new(0, &architecture).encode(capture, 0).is_err());
    // A register that does not exist.
    let mut capture = Capture::default();
    capture.event(Event::Registers(vec![(architecture.cells as u16, 0)]));
    assert!(Encoder::new(0, &architecture).encode(capture, 0).is_err());
}

/// Damaged streams must lead to errors or to wrong values, never to a panic or
/// an endless loop. The digest that protects a page is not checked here.
#[test]
fn damaged_chunks_do_not_panic() {
    let mut guest = Guest::new(Architecture::x86_64(), 5, 40);
    guest.quiet = 20;
    let recorded = record(guest, &[300]);
    let bytes = {
        // Uncompressed streams, so that damage reaches the decoder.
        let page = Page::parse(&recorded.pages[0]).unwrap();
        let mut copy = crate::page::PageBuilder::new(crate::page::PageKind::Chunk, 0, 0);
        for (id, _, _) in page.sizes() {
            copy.stream(id, page.stream(id).unwrap().into_owned());
        }
        copy.seal(Compression::None).unwrap()
    };
    let attempt = |bytes: &[u8]| -> crate::Result<()> {
        let chunk = Chunk::parse(Page::parse(bytes)?, &recorded.architecture)?;
        chunk.summary()?;
        chunk.columns(&recorded.forms)?;
        let mut replay = chunk.replay(&recorded.forms, &recorded.architecture)?;
        while replay.step()?.is_some() {}
        replay.finish()
    };
    attempt(&bytes).unwrap();
    let mut random = Random(11);
    let mut errors = 0;
    for _ in 0..20_000 {
        let mut damaged = bytes.clone();
        for _ in 0..1 + random.below(3) {
            let at = random.below(damaged.len());
            damaged[at] = random.next() as u8;
        }
        errors += usize::from(attempt(&damaged).is_err());
    }
    // The rest changed only values.
    assert!(errors > 5000, "{errors} errors");
}
