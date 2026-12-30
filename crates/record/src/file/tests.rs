use super::*;
use crate::arch::Architecture;
use crate::chunk::Capture;
use crate::page::{Compression, FILE_HEADER, PAGE_HEADER, PageBuilder, PageKind};
use crate::testing::{Entry, Guest};
use crate::wire::FormatError;

fn config(architecture: Architecture) -> Config {
    Config {
        architecture,
        profile: Profile::Standard,
        capabilities: Capabilities::REGISTERS,
        chunk_instructions: 50,
        properties: Vec::new(),
    }
}

/// Records two lanes that alternate, the second separated from the first.
/// Returns the file and the log of each lane.
fn sample(chunks: usize) -> (Vec<u8>, Vec<Entry>, Vec<Entry>) {
    let architecture = Architecture::aarch64();
    let mut guest = Guest::new(architecture.clone(), 42, 80);
    guest.quiet = 60;
    let config = config(architecture.clone());
    let mut writer = Writer::new(Vec::new(), &config, Compression::Fast).unwrap();
    let (mut lane, pages) = LaneWriter::new(1, "main", &architecture, Compression::Fast).unwrap();
    writer.append(&pages).unwrap();
    let mut logs = (Vec::new(), Vec::new());
    let mut capture = Capture::default();
    guest.introduce(&mut capture);
    let mut epoch = 0;
    for _ in 0..chunks {
        logs.0.extend(guest.run(50, &mut capture));
        writer
            .append(&lane.write(std::mem::take(&mut capture), epoch).unwrap())
            .unwrap();
        epoch += 1;
        guest.jump();
    }
    let (mut child, pages) = lane.clone().separate(2, "child").unwrap();
    writer.append(&pages).unwrap();
    // Both lanes know the instructions that the first one has announced, so
    // the guest goes on in one of them after the other.
    for number in 0..6 {
        logs.1.extend(guest.run(50, &mut capture));
        writer
            .append(&child.write(std::mem::take(&mut capture), epoch).unwrap())
            .unwrap();
        epoch += 1;
        if number == 2 {
            let pages = lane
                .clone()
                .finish(EndReason::GuestExit, Some(12), "status 3")
                .unwrap();
            writer.append(&pages).unwrap();
        }
    }
    let pages = child.finish(EndReason::InstructionLimit, None, "").unwrap();
    writer.append(&pages).unwrap();
    let length = writer.length();
    let (file, directory) = writer.finish().unwrap();
    assert_eq!(directory.end, length);
    (file, logs.0, logs.1)
}

fn addresses(recording: &Recording<'_>, lane: u32) -> Vec<u64> {
    let lane = recording.lane(lane).unwrap();
    let forms = recording.forms(lane).unwrap();
    let mut addresses = Vec::new();
    for number in 0..lane.chunks() {
        let chunk = recording.chunk(lane, number).unwrap();
        assert_eq!(lane.base(number), Some(addresses.len() as u64));
        for local in chunk.path().unwrap() {
            let form = &forms[chunk.forms[local as usize] as usize];
            addresses.push(form.site.address);
        }
    }
    addresses
}

fn logged(log: &[Entry]) -> Vec<u64> {
    log.iter().map(|entry| entry.address).collect()
}

#[test]
fn a_finished_recording_is_read_through_its_directory() {
    let (file, first, second) = sample(300);
    let recording = Recording::open(&file).unwrap();
    assert!(recording.directory.finished && recording.is_complete());
    assert_eq!(addresses(&recording, 1), logged(&first));
    assert_eq!(addresses(&recording, 2), logged(&second));
    let mut last = 0;
    recording
        .verify(|done| {
            assert!(done > last);
            last = done;
            true
        })
        .unwrap();
    assert_eq!(last as usize, first.len() + second.len());

    let main = recording.lane(1).unwrap();
    let end = main.end.as_ref().unwrap();
    assert_eq!((end.reason, end.omitted), (EndReason::GuestExit, Some(12)));
    assert_eq!(
        (end.instructions, end.detail.as_str()),
        (15_000, "status 3")
    );
    let child = recording.lane(2).unwrap();
    let origin = child.start.origin.unwrap();
    assert_eq!((origin.lane, origin.instruction), (1, 15_000));

    // Counts from the index are those of the log.
    let forms = recording.forms(main).unwrap();
    let index = recording.index(main).unwrap();
    assert_eq!(index.len(), 2);
    for address in logged(&first[..200]) {
        let expected = first
            .iter()
            .filter(|entry| entry.address == address)
            .count();
        let matching =
            (0..forms.len() as u32).filter(|form| forms[*form as usize].site.address == address);
        let counted: u64 = matching
            .flat_map(|form| index.iter().filter_map(move |group| group.form(form)))
            .map(|entry| entry.0)
            .sum();
        assert_eq!(counted, expected as u64);
    }
    assert_eq!(main.chunk_of(0), Some(0));
    assert_eq!(main.chunk_of(49), Some(0));
    assert_eq!(main.chunk_of(50), Some(1));
}

#[test]
fn an_interrupted_recording_keeps_its_prefix() {
    let (file, first, _) = sample(20);
    let whole = Recording::open(&file).unwrap();
    let ends: Vec<u64> = whole
        .directory
        .pages
        .iter()
        .map(|page| page.offset + page.length)
        .collect();
    for cut in [
        ends[0],
        ends[1],
        ends[4],
        ends[4] + 1,
        ends[5] + 70,
        ends[9] - 1,
    ] {
        let recording = Recording::open(&file[..cut as usize]).unwrap();
        assert!(!recording.directory.finished);
        let kept = ends.iter().filter(|end| **end <= cut).count();
        assert_eq!(recording.directory.pages, whole.directory.pages[..kept]);
        assert!(!recording.is_complete());
        if let Some(lane) = recording.lanes.first() {
            let found = addresses(&recording, lane.id);
            assert_eq!(found, logged(&first)[..found.len()]);
            recording.verify(|_| true).unwrap();
        }
    }
    // Without the footer everything is still there.
    let recording = Recording::open(&file[..file.len() - 1]).unwrap();
    assert!(recording.is_complete() && !recording.directory.finished);
    assert_eq!(recording.directory.identity, whole.directory.identity);
    assert_eq!(addresses(&recording, 1), logged(&first));
    // The configuration is the least that a recording needs.
    assert!(Recording::open(&file[..ends[0] as usize - 1]).is_err());
    assert!(Recording::open(&file[..5]).is_err());
}

#[test]
fn a_torn_last_page_is_dropped() {
    let (file, ..) = sample(20);
    let whole = Recording::open(&file).unwrap();
    let page = whole.directory.pages[8];
    let mut torn = file[..(page.offset + page.length) as usize].to_vec();
    let start = page.offset as usize + PAGE_HEADER;
    torn[start..].fill(0);
    let recording = Recording::open(&torn).unwrap();
    assert_eq!(recording.directory.pages, whole.directory.pages[..8]);
    recording.verify(|_| true).unwrap();
}

#[test]
fn damage_is_reported_with_its_place() {
    let (file, ..) = sample(5);
    let recording = Recording::open(&file).unwrap();
    for page in recording
        .directory
        .pages
        .iter()
        .filter(|page| page.kind == PageKind::Chunk as u8)
    {
        let mut damaged = file.clone();
        damaged[(page.offset + page.length) as usize - 1] ^= 1;
        let recording = Recording::open(&damaged).unwrap();
        let error = recording.verify(|_| true);
        assert_eq!(
            error,
            Err(FormatError::Digest {
                offset: page.offset
            })
        );
    }
    let cancelled = recording.verify(|_| false);
    assert!(matches!(cancelled, Err(FormatError::Io(_))));
}

#[test]
fn an_identity_belongs_to_its_pages() {
    let (file, ..) = sample(3);
    let mut directory = Recording::open(&file).unwrap().directory;
    directory.identity[0] ^= 1;
    let mut forged = file[..directory.end as usize].to_vec();
    forged.extend(directory.encode().unwrap());
    let recording = Recording::open(&forged).unwrap();
    assert!(recording.directory.finished);
    let error = recording.verify(|_| true);
    assert_eq!(error, Err(FormatError::Invalid("identity of a recording")));
}

#[test]
fn unknown_pages_are_skipped_unless_they_matter() {
    let (file, ..) = sample(3);
    let recording = Recording::open(&file).unwrap();
    let last = recording.directory.pages.last().unwrap();
    let mut page = PageBuilder::new(PageKind::Lane, 9, 0);
    page.stream(1, vec![1]);
    let page = page.seal(Compression::None).unwrap();
    for (mandatory, accepted) in [(1, false), (0, true)] {
        let mut newer = file[..last.offset as usize].to_vec();
        let mut page = page.clone();
        page[4] = 99;
        page[5] = mandatory;
        let mut digest = rax_digest::Sha256::new();
        digest.update(&page[..32]);
        digest.update(&page[PAGE_HEADER..]);
        page[32..64].copy_from_slice(&digest.finalize());
        newer.extend(page);
        let opened = Recording::open(&newer);
        assert_eq!(opened.is_ok(), accepted, "{opened:?}");
    }
}

#[test]
fn an_empty_recording_says_why() {
    let architecture = Architecture::x86_64();
    let mut writer = Writer::new(
        Vec::new(),
        &config(architecture.clone()),
        Compression::Balanced,
    )
    .unwrap();
    let (lane, pages) = LaneWriter::new(0, "", &architecture, Compression::Balanced).unwrap();
    writer.append(&pages).unwrap();
    let detail = "0x401000 was not reached";
    writer
        .append(
            &lane
                .finish(EndReason::NeverTriggered, Some(1 << 33), detail)
                .unwrap(),
        )
        .unwrap();
    let (file, _) = writer.finish().unwrap();
    let recording = Recording::open(&file).unwrap();
    assert!(recording.is_complete());
    let end = recording.lanes[0].end.as_ref().unwrap();
    assert_eq!(
        (end.reason, end.instructions),
        (EndReason::NeverTriggered, 0)
    );
    assert_eq!(end.detail, detail);
    recording.verify(|_| true).unwrap();
    assert!(file.len() < 1000 && file.len() > FILE_HEADER);
}
