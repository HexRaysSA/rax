//! Region-level analysis of a `.raxtrace` file.
//!
//! The output groups touched pages into contiguous regions, classifies each
//! region from its access pattern, and attributes writes to the code pages
//! that issued them. The classifications are heuristics, not declarations:
//! they are named so that a reader can check the evidence in the same report.

use rax_core::time::{Duration, Instant};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

use super::{
    ARCH_X86_64, HEADER_LEN, MAGIC, RECORD_LEN, TAG_EXEC, TAG_MAP, TAG_READ, TAG_SNAPSHOT,
    TAG_WRITE, VERSION,
};

mod render;

#[cfg(test)]
mod tests;

const PAGE: u64 = 4096;
const PAGE_MASK: u64 = PAGE - 1;
const WRITE_SIZE_BUCKETS: usize = 9;
const MAX_SAMPLES: usize = 16;
const MAX_WRITERS: usize = 8;
const MAX_TARGETS: usize = 8;
/// Ceiling on tracked instruction addresses (about 100 MiB at capacity).
const MAX_INSTR: usize = 1 << 21;
/// Ceiling on tracked page-to-page execution edges.
const MAX_EDGES: usize = 1 << 20;
/// Instruction addresses sampled for the hot-run ranking.
const HOT_ADDRESSES: usize = 4096;
/// Bytes within which two sampled addresses belong to one straight-line run.
const RUN_GAP: u64 = 24;

/// Analysis and rendering options.
#[derive(Clone, Debug)]
pub struct Options {
    /// Regions shown in the table (the rest are summarised).
    pub top: usize,
    /// Show every region.
    pub all: bool,
    /// Hide regions with fewer writes than this.
    pub min_writes: u64,
    /// Detailed region containing this address.
    pub region: Option<u64>,
    /// Detailed page containing this address.
    pub page: Option<u64>,
    /// Print the address-space character map.
    pub show_map: bool,
    /// Write a JSON report here.
    pub json: Option<std::path::PathBuf>,
    /// Print parse progress on stderr.
    pub progress: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            top: 40,
            all: false,
            min_writes: 0,
            region: None,
            page: None,
            show_map: true,
            json: None,
            progress: false,
        }
    }
}

/// One contiguous region of touched pages.
#[derive(Clone, Debug, Default)]
pub struct Region {
    pub start: u64,
    pub end: u64,
    pub pages: u64,
    pub reads: u64,
    pub writes: u64,
    pub execs: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub write_sizes: [u64; WRITE_SIZE_BUCKETS],
    pub read_sizes: [u64; WRITE_SIZE_BUCKETS],
    pub zero_writes: u64,
    pub map_name: String,
    pub first_perms: u8,
    pub last_perms: u8,
    pub first_write_seq: Option<u64>,
    pub first_exec_seq: Option<u64>,
    pub last_exec_seq: Option<u64>,
    pub distinct_writers: usize,
    pub writers: Vec<(u64, u64)>,
    pub distinct_readers: usize,
    pub readers: Vec<(u64, u64)>,
    pub labels: Vec<&'static str>,
    pub pointer_percent: f32,
    pub write_coverage: f32,
    pub kind: &'static str,
    pub kind_id: u8,
}

/// Aggregate counts.
#[derive(Clone, Debug, Default)]
pub struct Totals {
    pub accesses: u64,
    pub reads: u64,
    pub writes: u64,
    pub execs: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub pages_touched: u64,
    pub pages_executed: u64,
    pub pages_written: u64,
    pub pages_self_modifying: u64,
    pub snapshots: u64,
    pub trace_bytes: u64,
}

/// The result of analysing one trace.
pub struct Report {
    pub totals: Totals,
    pub findings: Vec<String>,
    pub regions: Vec<Region>,
    pages: BTreeMap<u64, PageStats>,
    snapshots: Vec<Snapshot>,
    instr: HashMap<u64, u64>,
    instr_dropped: u64,
    edges: HashMap<(u64, u64), u64>,
    arch: u32,
    pub trace_path: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Code,
    SelfMod,
    Bytecode,
    PointerData,
    ReadData,
    WrittenData,
    Context,
    Stack,
    Heap,
    Other,
}

impl Kind {
    fn label(self) -> &'static str {
        match self {
            Kind::Code => "executable code",
            Kind::SelfMod => "self-modifying code",
            Kind::Bytecode => "opcode stream",
            Kind::PointerData => "pointer / dispatch table",
            Kind::ReadData => "read-only data",
            Kind::WrittenData => "written data",
            Kind::Context => "multi-writer context",
            Kind::Stack => "stack",
            Kind::Heap => "heap",
            Kind::Other => "other",
        }
    }

    fn order(self) -> u8 {
        match self {
            Kind::Code => 0,
            Kind::SelfMod => 1,
            Kind::Bytecode => 2,
            Kind::PointerData => 3,
            Kind::Context => 4,
            Kind::Stack => 5,
            Kind::Heap => 6,
            Kind::WrittenData => 7,
            Kind::ReadData => 8,
            Kind::Other => 9,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct PageStats {
    reads: u64,
    writes: u64,
    execs: u64,
    bytes_read: u64,
    bytes_written: u64,
    write_sizes: [u64; WRITE_SIZE_BUCKETS],
    read_sizes: [u64; WRITE_SIZE_BUCKETS],
    zero_writes: u64,
    first: u64,
    last: u64,
    first_read: Option<u64>,
    first_write: Option<u64>,
    last_write: Option<u64>,
    first_exec: Option<u64>,
    last_exec: Option<u64>,
    writes_after_exec: u64,
    writes_before_exec: u64,
    write_coverage: u64,
    exec_coverage: u64,
    writers: [(u64, u64); MAX_WRITERS],
    writer_len: usize,
    distinct_writers: usize,
    readers: [(u64, u64); MAX_WRITERS],
    reader_len: usize,
    distinct_readers: usize,
    read_samples: [u64; MAX_SAMPLES],
    write_samples: [u64; MAX_SAMPLES],
    read_sample_len: usize,
    write_sample_len: usize,
    read_sample_total: u64,
    write_sample_total: u64,
    pointer_reads: u64,
    pointer_writes: u64,
    last_value: u64,
}

impl PageStats {
    fn note_reader(&mut self, source_page: u64) {
        for i in 0..self.reader_len {
            if self.readers[i].0 == source_page {
                self.readers[i].1 += 1;
                return;
            }
        }
        if self.reader_len < MAX_WRITERS {
            self.readers[self.reader_len] = (source_page, 1);
            self.reader_len += 1;
            self.distinct_readers += 1;
        } else {
            self.distinct_readers += 1;
        }
    }

    fn note_writer(&mut self, source_page: u64) {
        for i in 0..self.writer_len {
            if self.writers[i].0 == source_page {
                self.writers[i].1 += 1;
                return;
            }
        }
        if self.writer_len < MAX_WRITERS {
            self.writers[self.writer_len] = (source_page, 1);
            self.writer_len += 1;
            self.distinct_writers += 1;
        } else {
            // Track the count even when the table is full; the top entries are
            // still meaningful, and `distinct_writers` stays a lower bound.
            self.distinct_writers += 1;
        }
    }
}

#[derive(Clone, Debug, Default)]
struct SrcStats {
    writes: u64,
    targets: [(u64, u64); MAX_TARGETS],
    target_len: usize,
}

impl SrcStats {
    fn note_target(&mut self, page: u64) {
        for i in 0..self.target_len {
            if self.targets[i].0 == page {
                self.targets[i].1 += 1;
                return;
            }
        }
        if self.target_len < MAX_TARGETS {
            self.targets[self.target_len] = (page, 1);
            self.target_len += 1;
        }
    }
}

#[derive(Clone, Debug)]
struct MapRange {
    end: u64,
    perms: u8,
    name: String,
}

#[derive(Clone, Debug, Default)]
struct Snapshot {
    ranges: BTreeMap<u64, MapRange>,
}

impl Snapshot {
    fn get(&self, addr: u64) -> Option<&MapRange> {
        self.ranges
            .range(..=addr)
            .next_back()
            .map(|(_, range)| range)
            .filter(|range| addr < range.end)
    }
}

struct Analyzer {
    seq: u64,
    pages: BTreeMap<u64, PageStats>,
    srcs: HashMap<u64, SrcStats>,
    snapshots: Vec<Snapshot>,
    current_maps: BTreeMap<u64, MapRange>,
    /// Fetch counts per instruction address (heap-adjacent code is rare, so
    /// the map stays near the number of distinct executed instructions).
    instr: HashMap<u64, u64>,
    /// Executions of instructions not tracked because the table was full.
    instr_dropped: u64,
    /// Page-to-page execution edges, recorded when control changes page.
    edges: HashMap<(u64, u64), u64>,
    /// Page of the previous executed instruction per actor (`vcpu_id`/`tid`),
    /// for [`Self::edges`] without fabricating cross-thread control-flow edges.
    last_exec_page: HashMap<u32, u64>,
    totals: Totals,
    header_ok: bool,
    arch: u32,
}

/// Reads `path` and renders the requested report. A JSON output is written as
/// a side effect when requested.
pub fn run(path: &Path, opts: &Options) -> io::Result<String> {
    let report = analyze_path_with_progress(path, opts.progress)?;
    if let Some(json) = &opts.json {
        std::fs::write(json, report.to_json())?;
    }
    Ok(report.render(opts))
}

/// Parses and analyses a trace file.
pub fn analyze_path(path: &Path) -> io::Result<Report> {
    analyze_path_with_progress(path, false)
}

/// Parses and analyses a trace file, optionally reporting progress on stderr.
///
/// A multi-gigabyte capture takes minutes to parse, so an interactive run can
/// show how far it has read and how fast.
pub fn analyze_path_with_progress(path: &Path, progress: bool) -> io::Result<Report> {
    let file = File::open(path)?;
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut meter = Progress::new(progress, len);
    let mut report = analyze_stream(&mut reader, &mut meter)?;
    meter.finish(len);
    report.totals.trace_bytes = len;
    report.trace_path = path.display().to_string();
    Ok(report)
}

/// Parses and analyses a trace stream.
pub fn analyze_reader<R: Read>(reader: &mut R) -> io::Result<Report> {
    let mut meter = Progress::new(false, 0);
    analyze_stream(reader, &mut meter)
}

fn analyze_stream<R: Read>(reader: &mut R, meter: &mut Progress) -> io::Result<Report> {
    let mut header = [0u8; HEADER_LEN];
    reader.read_exact(&mut header)?;
    let mut analyzer = Analyzer {
        seq: 0,
        pages: BTreeMap::new(),
        srcs: HashMap::new(),
        snapshots: Vec::new(),
        current_maps: BTreeMap::new(),
        instr: HashMap::new(),
        instr_dropped: 0,
        edges: HashMap::new(),
        last_exec_page: HashMap::new(),
        totals: Totals::default(),
        header_ok: header[..8] == MAGIC[..],
        arch: u32::from_le_bytes(header[12..16].try_into().unwrap()),
    };
    if !analyzer.header_ok {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a rax memory trace (bad magic)",
        ));
    }
    let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
    if version != VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported rax memory trace version {version}"),
        ));
    }
    if analyzer.arch != ARCH_X86_64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported trace architecture {}", analyzer.arch),
        ));
    }

    let mut record = [0u8; RECORD_LEN];
    loop {
        match reader.read_exact(&mut record) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(error) => return Err(error),
        }
        let tag = record[0];
        let aux = record[1];
        let name_len = u16::from_le_bytes([record[2], record[3]]) as usize;
        let a = u64::from_le_bytes(record[4..12].try_into().unwrap());
        let b = u64::from_le_bytes(record[12..20].try_into().unwrap());
        let c = u64::from_le_bytes(record[20..28].try_into().unwrap());
        let actor_id = u32::from_le_bytes(record[28..32].try_into().unwrap());
        let mut name = Vec::new();
        if name_len > 0 {
            name.resize(name_len, 0);
            reader.read_exact(&mut name)?;
        }
        meter.advance(RECORD_LEN as u64 + name_len as u64);
        match tag {
            TAG_READ => analyzer.access(a, b, aux, c, false),
            TAG_WRITE => analyzer.access(a, b, aux, c, true),
            TAG_EXEC => analyzer.exec(a, aux, actor_id),
            TAG_SNAPSHOT => analyzer.begin_snapshot(),
            TAG_MAP => {
                let start = a;
                let end = b;
                if end > start {
                    analyzer.current_maps.insert(
                        start,
                        MapRange {
                            end,
                            perms: aux,
                            name: String::from_utf8_lossy(&name).into_owned(),
                        },
                    );
                }
            }
            _ => {}
        }
    }
    analyzer.finish_snapshot();
    analyzer.finish()
}

/// Throttled parse progress for long captures.
///
/// There is no per-record clock: the meter only looks at the wall clock after
/// a fixed amount of input, so a fast small trace never pays for it.
struct Progress {
    enabled: bool,
    tty: bool,
    /// Total capture size, when known. Zero suppresses the percentage.
    total: u64,
    consumed: u64,
    next_check: u64,
    next_report: Option<Instant>,
    /// Bytes per report, chosen so a report appears at most every few seconds.
    stride: u64,
    printed: bool,
}

impl Progress {
    fn new(enabled: bool, total: u64) -> Self {
        Self {
            enabled,
            tty: std::io::IsTerminal::is_terminal(&std::io::stderr()),
            total,
            consumed: 0,
            next_check: 0,
            next_report: None,
            stride: 8 << 20,
            printed: false,
        }
    }

    #[inline]
    fn advance(&mut self, bytes: u64) {
        if !self.enabled {
            return;
        }
        self.consumed += bytes;
        if self.consumed < self.next_check {
            return;
        }
        // Back off when records are small: 8 MiB is a lot of records, but a
        // report every 8 MiB is noisy on a slow host, so time gates it.
        self.next_check = self.consumed + self.stride;
        let now = Instant::now();
        let due = match self.next_report {
            Some(at) => now >= at,
            None => {
                self.next_report = Some(now + Duration::from_secs(2));
                false
            }
        };
        if !due {
            return;
        }
        self.next_report = Some(now + Duration::from_secs(2));
        self.print(now);
    }

    fn print(&mut self, _now: Instant) {
        let percent = if self.total > 0 {
            (self.consumed as f64 / self.total as f64 * 100.0).min(100.0)
        } else {
            0.0
        };
        let line = if self.total > 0 {
            format!(
                "parsed {} of {} ({:.0}%)",
                bytes(self.consumed),
                bytes(self.total),
                percent
            )
        } else {
            format!("parsed {}", bytes(self.consumed))
        };
        if self.tty {
            eprint!("\r[{line}]");
        } else {
            eprintln!("[rax-trace-map] {line}");
        }
        self.printed = true;
    }

    fn finish(&mut self, total: u64) {
        if !self.enabled {
            return;
        }
        if !self.printed {
            return;
        }
        let line = if total > 0 {
            format!("parsed {} of {}", bytes(total), bytes(total))
        } else {
            format!("parsed {}", bytes(self.consumed))
        };
        if self.tty {
            eprintln!("\r[{line}]");
        } else {
            eprintln!("[rax-trace-map] {line}");
        }
    }
}

impl Analyzer {
    fn begin_snapshot(&mut self) {
        self.finish_snapshot();
        self.current_maps.clear();
    }

    fn finish_snapshot(&mut self) {
        if self.current_maps.is_empty() {
            return;
        }
        self.snapshots.push(Snapshot {
            ranges: std::mem::take(&mut self.current_maps),
        });
    }

    fn access(&mut self, addr: u64, value: u64, size: u8, rip: u64, write: bool) {
        self.seq += 1;
        self.totals.accesses += 1;
        let page = addr / PAGE;
        let offset = addr & PAGE_MASK;
        let stats = self.pages.entry(page).or_default();
        stats.first = if stats.first == 0 {
            self.seq
        } else {
            stats.first
        };
        stats.last = self.seq;
        stats.last_value = value;
        if write {
            self.totals.writes += 1;
            self.totals.bytes_written += u64::from(size);
            stats.writes += 1;
            stats.bytes_written += u64::from(size);
            stats.write_sizes[size_index(size)] += 1;
            if value == 0 {
                stats.zero_writes += 1;
            }
            stats.first_write.get_or_insert(self.seq);
            stats.last_write = Some(self.seq);
            if stats.first_exec.is_some() {
                stats.writes_after_exec += 1;
            } else {
                stats.writes_before_exec += 1;
            }
            mark_coverage(&mut stats.write_coverage, offset, size);
            if stats.write_sample_total % 16 == 0 {
                if stats.write_sample_len < MAX_SAMPLES {
                    stats.write_samples[stats.write_sample_len] = value;
                    stats.write_sample_len += 1;
                }
            }
            stats.write_sample_total += 1;
            let source_page = rip / PAGE;
            if rip != 0 {
                stats.note_writer(source_page);
                self.srcs.entry(source_page).or_default().writes += 1;
                self.srcs.entry(source_page).or_default().note_target(page);
            }
        } else {
            self.totals.reads += 1;
            self.totals.bytes_read += u64::from(size);
            stats.reads += 1;
            stats.bytes_read += u64::from(size);
            stats.read_sizes[size_index(size)] += 1;
            stats.first_read.get_or_insert(self.seq);
            let source_page = rip / PAGE;
            if rip != 0 {
                stats.note_reader(source_page);
            }
            if stats.first_write.is_none() && stats.first_exec.is_none() {
                // first touch is a read; nothing to do, kept for clarity
            }
            if stats.read_sample_total % 16 == 0 {
                if stats.read_sample_len < MAX_SAMPLES {
                    stats.read_samples[stats.read_sample_len] = value;
                    stats.read_sample_len += 1;
                }
            }
            stats.read_sample_total += 1;
        }
    }

    fn exec(&mut self, addr: u64, size: u8, actor_id: u32) {
        self.seq += 1;
        self.totals.accesses += 1;
        self.totals.execs += 1;
        let page = addr / PAGE;
        let offset = addr & PAGE_MASK;
        let stats = self.pages.entry(page).or_default();
        stats.first = if stats.first == 0 {
            self.seq
        } else {
            stats.first
        };
        stats.last = self.seq;
        stats.execs += 1;
        stats.first_exec.get_or_insert(self.seq);
        stats.last_exec = Some(self.seq);
        mark_coverage(&mut stats.exec_coverage, offset, size.max(1));
        if let Some(count) = self.instr.get_mut(&addr) {
            *count += 1;
        } else if self.instr.len() < MAX_INSTR {
            self.instr.insert(addr, 1);
        } else {
            self.instr_dropped += 1;
        }
        // Control flow between pages, tracked per actor (`vcpu_id`/`tid`) so
        // interleaved multi-vCPU/multi-thread streams never fabricate false
        // cross-thread CFG edges.
        if self.last_exec_page.get(&actor_id).copied() != Some(page) {
            if let Some(previous) = self.last_exec_page.insert(actor_id, page) {
                let edge = (previous, page);
                if let Some(count) = self.edges.get_mut(&edge) {
                    *count += 1;
                } else if self.edges.len() < MAX_EDGES {
                    self.edges.insert(edge, 1);
                }
            }
        }
    }

    fn finish(mut self) -> io::Result<Report> {
        let exec_pages: BTreeSet<u64> = self
            .pages
            .iter()
            .filter(|(_, p)| p.execs > 0)
            .map(|(page, _)| *page)
            .collect();
        let exec_lookup = |value: u64| exec_pages.contains(&(value / PAGE));

        for stats in self.pages.values_mut() {
            for i in 0..stats.read_sample_len {
                if exec_lookup(stats.read_samples[i]) {
                    stats.pointer_reads += 1;
                }
            }
            for i in 0..stats.write_sample_len {
                if exec_lookup(stats.write_samples[i]) {
                    stats.pointer_writes += 1;
                }
            }
        }

        self.totals.pages_touched = self.pages.len() as u64;
        self.totals.pages_executed = self.pages.values().filter(|p| p.execs > 0).count() as u64;
        self.totals.pages_written = self.pages.values().filter(|p| p.writes > 0).count() as u64;
        self.totals.pages_self_modifying = self
            .pages
            .values()
            .filter(|p| p.execs > 0 && p.writes > 0)
            .count() as u64;
        self.totals.snapshots = self.snapshots.len() as u64;

        let final_map = self.snapshots.last().cloned().unwrap_or_default();
        let first_map = self.snapshots.first().cloned().unwrap_or_default();
        let regions = self.build_regions(&final_map, &first_map, &exec_lookup);
        let mut findings = findings(&regions, &self.totals);
        findings.extend(handler_findings(&self.pages, &self.srcs, &final_map));
        Ok(Report {
            totals: self.totals,
            findings,
            regions,
            pages: self.pages,
            snapshots: self.snapshots,
            instr: self.instr,
            instr_dropped: self.instr_dropped,
            edges: self.edges,
            arch: self.arch,
            trace_path: String::new(),
        })
    }

    fn build_regions(
        &self,
        final_map: &Snapshot,
        first_map: &Snapshot,
        _exec_lookup: &dyn Fn(u64) -> bool,
    ) -> Vec<Region> {
        struct Group {
            start: u64,
            end: u64,
            kind: Kind,
            map_name: String,
            pages: Vec<u64>,
        }
        let mut groups: Vec<Group> = Vec::new();
        let mut previous: Option<(u64, Kind, String)> = None;
        for (&page, stats) in &self.pages {
            let name = final_map
                .get(page * PAGE)
                .map(|m| m.name.clone())
                .unwrap_or_default();
            let kind = page_kind(stats, &name);
            let continues = previous
                .as_ref()
                .is_some_and(|(prev, prev_kind, prev_name)| {
                    *prev + 1 == page && *prev_kind == kind && *prev_name == name
                });
            if continues {
                let group = groups.last_mut().unwrap();
                group.end = (page + 1) * PAGE;
                group.pages.push(page);
            } else {
                groups.push(Group {
                    start: page * PAGE,
                    end: (page + 1) * PAGE,
                    kind,
                    map_name: name.clone(),
                    pages: vec![page],
                });
            }
            previous = Some((page, kind, name));
        }

        let mut regions = Vec::new();
        for group in groups {
            let mut region = Region {
                start: group.start,
                end: group.end,
                pages: group.pages.len() as u64,
                map_name: group.map_name.clone(),
                kind: group.kind.label(),
                kind_id: group.kind.order(),
                ..Default::default()
            };
            let first = first_map.get(group.start);
            let last = final_map.get(group.start);
            region.first_perms = first.map(|m| m.perms).unwrap_or(0);
            region.last_perms = last.map(|m| m.perms).unwrap_or(0);
            let mut coverage = 0u64;
            let mut sample_reads = 0u64;
            let mut sample_writes = 0u64;
            let mut pointer_hits = 0u64;
            let mut writer_pages: HashMap<u64, u64> = HashMap::new();
            let mut reader_pages: HashMap<u64, u64> = HashMap::new();
            for page in &group.pages {
                let stats = &self.pages[page];
                region.reads += stats.reads;
                region.writes += stats.writes;
                region.execs += stats.execs;
                region.bytes_read += stats.bytes_read;
                region.bytes_written += stats.bytes_written;
                region.zero_writes += stats.zero_writes;
                for (i, count) in stats.write_sizes.iter().enumerate() {
                    region.write_sizes[i] += count;
                    region.read_sizes[i] += stats.read_sizes[i];
                }
                region.first_write_seq = min_opt(region.first_write_seq, stats.first_write);
                region.first_exec_seq = min_opt(region.first_exec_seq, stats.first_exec);
                region.last_exec_seq = max_opt(region.last_exec_seq, stats.last_exec);
                coverage |= stats.write_coverage;
                sample_reads += stats.read_sample_len as u64;
                sample_writes += stats.write_sample_len as u64;
                pointer_hits += stats.pointer_reads + stats.pointer_writes;
                for &(writer, count) in &stats.writers[..stats.writer_len] {
                    *writer_pages.entry(writer).or_default() += count;
                }
                for &(reader, count) in &stats.readers[..stats.reader_len] {
                    *reader_pages.entry(reader).or_default() += count;
                }
            }
            region.distinct_writers = writer_pages.len();
            let mut writers: Vec<(u64, u64)> = writer_pages.into_iter().collect();
            writers.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
            writers.truncate(6);
            region.writers = writers;
            region.distinct_readers = reader_pages.len();
            let mut readers: Vec<(u64, u64)> = reader_pages.into_iter().collect();
            readers.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
            readers.truncate(6);
            region.readers = readers;
            region.pointer_percent = if sample_reads + sample_writes > 0 {
                pointer_hits as f32 * 100.0 / (sample_reads + sample_writes) as f32
            } else {
                0.0
            };
            let written_bytes = region.pages * PAGE;
            region.write_coverage =
                (coverage.count_ones() as f32 * 64.0 * 100.0 / written_bytes as f32).min(100.0);
            region.labels = labels(&region, &group.kind);
            regions.push(region);
        }

        regions.sort_by(|a, b| {
            let a_key = (a.kind_id, std::cmp::Reverse(a.execs + a.writes));
            let b_key = (b.kind_id, std::cmp::Reverse(b.execs + b.writes));
            a_key.cmp(&b_key)
        });
        regions
    }
}

fn min_opt(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

fn max_opt(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    }
}

fn page_kind(stats: &PageStats, name: &str) -> Kind {
    let exec = stats.execs > 0;
    let write = stats.writes > 0;
    let read = stats.reads > 0;
    let pointer = if stats.read_sample_len + stats.write_sample_len > 0 {
        (stats.pointer_reads + stats.pointer_writes) as f32
            / (stats.read_sample_len + stats.write_sample_len) as f32
    } else {
        0.0
    };
    if exec && write {
        Kind::SelfMod
    } else if exec {
        Kind::Code
    } else if is_stack(name) {
        Kind::Stack
    } else if is_heap(name) {
        Kind::Heap
    } else if write {
        if stats.distinct_writers >= 2
            && stats.writes >= 16
            && (stats.write_sizes[3] + stats.write_sizes[4..8].iter().sum::<u64>()) * 2
                >= stats.writes
        {
            Kind::Context
        } else {
            Kind::WrittenData
        }
    } else if read {
        if opcode_stream(stats) {
            Kind::Bytecode
        } else if pointer >= 0.25 {
            Kind::PointerData
        } else {
            Kind::ReadData
        }
    } else {
        Kind::Other
    }
}

/// A page consumed mostly as one-byte reads by several code pages looks like
/// a VM opcode stream: the dispatcher fetches handlers, and the handlers read
/// opcode/displacement bytes from a compact data page.
fn opcode_stream(stats: &PageStats) -> bool {
    if stats.writes != 0 || stats.execs != 0 || stats.reads < 512 {
        return false;
    }
    if stats.distinct_readers < 2 {
        return false;
    }
    let one_byte = stats.read_sizes[0];
    if one_byte * 10 < stats.reads * 8 {
        return false;
    }
    let sampled = stats.read_sample_len + stats.write_sample_len;
    let pointer = if sampled > 0 {
        (stats.pointer_reads + stats.pointer_writes) as f32 / sampled as f32
    } else {
        0.0
    };
    pointer < 0.2
}

fn labels(region: &Region, kind: &Kind) -> Vec<&'static str> {
    let mut out = Vec::new();
    match kind {
        Kind::Code => out.push("executed, never written"),
        Kind::SelfMod => {
            if let (Some(w), Some(x)) = (region.first_write_seq, region.first_exec_seq) {
                if w < x {
                    out.push("written before first execution (unpacked)");
                } else {
                    out.push("written after first execution (patched)");
                }
            }
            out.push("executed and written");
        }
        Kind::Bytecode => out.push("one-byte reads from multiple code pages"),
        Kind::PointerData => out.push("read values point into executable pages"),
        Kind::Context => out.push("many code pages write this region"),
        Kind::Stack => out.push("map name identifies a stack"),
        Kind::Heap => out.push("map name identifies a heap"),
        Kind::WrittenData => out.push("written, never executed"),
        Kind::ReadData => out.push("read, never written or executed"),
        Kind::Other => out.push("touched without a data or fetch access"),
    }
    if region.zero_writes > 0 && region.writes > 0 {
        out.push("contains zero-valued writes");
    }
    if region.write_sizes[3] > 0 {
        out.push("8-byte stores");
    }
    if region.write_sizes[4] + region.write_sizes[5] + region.write_sizes[6] > 0 {
        out.push("vector stores");
    }
    out
}

impl Region {
    // The stable `kind_id` set at construction orders regions by kind.
}

fn findings(regions: &[Region], totals: &Totals) -> Vec<String> {
    let mut out = Vec::new();
    let code: Vec<&Region> = regions
        .iter()
        .filter(|r| r.kind == "executable code")
        .collect();
    if let Some(biggest) = code.iter().max_by_key(|r| r.execs) {
        out.push(format!(
            "largest executable region: {} ({} pages, {} fetches, {} writes){}",
            range(biggest.start, biggest.end),
            biggest.pages,
            count(biggest.execs),
            count(biggest.writes),
            name_suffix(&biggest.map_name)
        ));
    }
    let self_mod: Vec<&Region> = regions
        .iter()
        .filter(|r| r.kind == "self-modifying code")
        .collect();
    for region in self_mod.iter().take(4) {
        out.push(format!(
            "self-modifying/unpacking candidate: {} ({} writes, first write {}, first fetch {})",
            range(region.start, region.end),
            count(region.writes),
            seq(region.first_write_seq),
            seq(region.first_exec_seq)
        ));
    }
    for region in regions
        .iter()
        .filter(|r| r.kind == "pointer / dispatch table")
        .take(4)
    {
        out.push(format!(
            "pointer/dispatch table candidate: {} ({:.0}% of sampled values point into executable pages)",
            range(region.start, region.end),
            region.pointer_percent
        ));
    }
    for region in regions
        .iter()
        .filter(|r| r.kind == "multi-writer context")
        .take(4)
    {
        out.push(format!(
            "writable context candidate: {} ({} writes from {} code pages, {:.0}% byte coverage)",
            range(region.start, region.end),
            count(region.writes),
            region.distinct_writers,
            region.write_coverage
        ));
    }
    for region in regions.iter().filter(|r| r.kind == "opcode stream").take(4) {
        out.push(format!(
            "opcode-stream candidate: {} ({} single-byte reads from {} code pages)",
            range(region.start, region.end),
            count(region.read_sizes[0]),
            region.distinct_readers
        ));
    }
    if totals.pages_self_modifying > 0 {
        out.push(format!(
            "{} page(s) were both executed and written; those pages hold unpackers or patches",
            totals.pages_self_modifying
        ));
    }
    out
}

fn opcode_regions<'a>(report: &'a Report) -> Vec<&'a Region> {
    report
        .regions
        .iter()
        .filter(|region| region.kind_id == 2)
        .collect()
}

fn opcode_readers(report: &Report, regions: &[&Region]) -> Vec<(u64, u64)> {
    let mut counts: HashMap<u64, u64> = HashMap::new();
    for region in regions {
        for page in region.start / PAGE..region.end / PAGE {
            if let Some(stats) = report.pages.get(&page) {
                for &(source, count) in &stats.readers[..stats.reader_len] {
                    *counts.entry(source).or_default() += count;
                }
            }
        }
    }
    let mut readers: Vec<(u64, u64)> = counts.into_iter().collect();
    readers.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
    readers
}

fn handler_findings(
    pages: &BTreeMap<u64, PageStats>,
    srcs: &HashMap<u64, SrcStats>,
    map: &Snapshot,
) -> Vec<String> {
    let mut candidates: Vec<(&u64, &SrcStats)> = srcs
        .iter()
        .filter(|(page, src)| {
            src.writes >= 32 && pages.get(page).is_some_and(|stats| stats.execs > 0)
        })
        .collect();
    candidates.sort_by_key(|(_, src)| std::cmp::Reverse(src.writes));
    let mut out = Vec::new();
    for (page, src) in candidates.into_iter().take(6) {
        // A handler's busiest target is often the stack. Prefer its busiest
        // target that looks like a context, a pointer table, or code: those are
        // the writes that identify a virtual machine's handler set.
        let mut best: Option<(u64, u64, Kind)> = None;
        for &(target, count) in &src.targets[..src.target_len] {
            let name = map
                .get(target * PAGE)
                .map(|m| m.name.as_str())
                .unwrap_or("");
            let kind = pages
                .get(&target)
                .map(|stats| page_kind(stats, name))
                .unwrap_or(Kind::Other);
            if !matches!(kind, Kind::PointerData | Kind::Context | Kind::SelfMod) {
                continue;
            }
            if best.is_none_or(|(_, best_count, _)| count > best_count) {
                best = Some((target, count, kind));
            }
        }
        let Some((target, count, kind)) = best else {
            continue;
        };
        let what = match kind {
            Kind::PointerData => "writes a pointer table",
            Kind::Context => "writes a shared context",
            Kind::Stack => "writes the stack",
            Kind::Heap => "writes the heap",
            Kind::SelfMod => "writes executable code",
            _ => "writes data",
        };
        out.push(format!(
            "handler candidate: {:#x} {what} at {} ({} of {} writes, {} distinct target page(s))",
            page * PAGE,
            range(target * PAGE, (target + 1) * PAGE),
            count,
            src.writes,
            src.target_len
        ));
    }
    out
}

fn name_suffix(name: &str) -> String {
    if name.is_empty() {
        String::new()
    } else {
        format!(" [{name}]")
    }
}

fn is_stack(name: &str) -> bool {
    name.contains("stack")
}

fn is_heap(name: &str) -> bool {
    name.contains("heap")
}

fn mark_coverage(mask: &mut u64, offset: u64, size: u8) {
    if size == 0 {
        return;
    }
    let first = (offset / 64).min(63);
    let last = ((offset + u64::from(size) - 1) / 64).min(63);
    for bit in first..=last {
        *mask |= 1u64 << bit;
    }
}

fn size_index(size: u8) -> usize {
    match size {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        16 => 4,
        32 => 5,
        64 => 6,
        128 => 7,
        _ => 8,
    }
}

fn range(start: u64, end: u64) -> String {
    format!("{start:#x}-{end:#x}")
}

fn seq(value: Option<u64>) -> String {
    value.map_or_else(|| "never".to_string(), |v| format!("#{v}"))
}

fn count(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.2}B", n as f64 / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

fn bytes(n: u64) -> String {
    if n >= 1 << 30 {
        format!("{:.2} GiB", n as f64 / (1u64 << 30) as f64)
    } else if n >= 1 << 20 {
        format!("{:.2} MiB", n as f64 / (1u64 << 20) as f64)
    } else if n >= 1 << 10 {
        format!("{:.1} KiB", n as f64 / 1024.0)
    } else {
        format!("{n} B")
    }
}

fn perms(bits: u8) -> String {
    format!(
        "{}{}{}",
        if bits & 1 != 0 { 'r' } else { '-' },
        if bits & 2 != 0 { 'w' } else { '-' },
        if bits & 4 != 0 { 'x' } else { '-' }
    )
}

fn size_summary(sizes: &[u64; WRITE_SIZE_BUCKETS]) -> String {
    let names = ["1B", "2B", "4B", "8B", "16B", "32B", "64B", "128B", "wide"];
    let mut parts = Vec::new();
    for (i, &n) in sizes.iter().enumerate() {
        if n > 0 {
            parts.push(format!("{}×{}", names[i], count(n)));
        }
    }
    if parts.is_empty() {
        "-".into()
    } else {
        parts.join(" ")
    }
}
