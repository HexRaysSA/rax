//! Terminal and JSON views of a memory trace report.

use super::*;
use std::fmt::Write as _;

impl Report {
    /// Renders the terminal report.
    pub fn render(&self, opts: &Options) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "rax trace map — {} accesses, {} pages, {}",
            count(self.totals.accesses),
            self.totals.pages_touched,
            bytes(self.totals.trace_bytes)
        );
        let _ = writeln!(
            out,
            "  reads {} ({}), writes {} ({}), fetches {}",
            count(self.totals.reads),
            bytes(self.totals.bytes_read),
            count(self.totals.writes),
            bytes(self.totals.bytes_written),
            count(self.totals.execs)
        );
        let _ = writeln!(
            out,
            "  pages: executed {}, written {}, both {}; map snapshots {}",
            self.totals.pages_executed,
            self.totals.pages_written,
            self.totals.pages_self_modifying,
            self.totals.snapshots
        );
        if !self.trace_path.is_empty() {
            let _ = writeln!(out, "  trace: {}", self.trace_path);
        }
        let _ = writeln!(out);

        let opcode_regions = opcode_regions(self);
        let readers = opcode_readers(self, &opcode_regions);
        let stream = opcode_regions
            .iter()
            .copied()
            .max_by_key(|region| region.read_sizes[0]);
        let dispatcher = readers.first().copied();
        let unpacker = self
            .regions
            .iter()
            .filter(|region| region.kind_id == 1)
            .max_by_key(|region| region.writes);
        if stream.is_some() || self.vm_cluster().is_some() {
            let _ = writeln!(out, "VM PROFILE");
            if let Some((start, end, pages, fetches, reads)) = self.vm_cluster() {
                let _ = writeln!(
                    out,
                    "  code cluster   {}  {} exec pages, {} fetches, {} reads",
                    range(start, end),
                    pages,
                    count(fetches),
                    count(reads)
                );
            }
            if let Some(region) = stream {
                let _ = writeln!(
                    out,
                    "  opcode stream  {}  {}, {} single-byte reads ({} of reads), {} code pages",
                    range(region.start, region.end),
                    bytes(region.end - region.start),
                    count(region.read_sizes[0]),
                    percent(region.read_sizes[0], region.reads),
                    region.distinct_readers
                );
            }
            if let Some((page, hits)) = dispatcher {
                let fetches = self
                    .pages
                    .get(&page)
                    .map_or_else(|| "0".into(), |stats| count(stats.execs));
                let _ = writeln!(
                    out,
                    "  dispatch       {:#x}  {} reads into the stream, {} fetches",
                    page * PAGE,
                    count(hits),
                    fetches
                );
            }
            if let Some(region) = unpacker {
                let _ = writeln!(
                    out,
                    "  unpacker       {}  {} writes, first write {}, first fetch {}",
                    range(region.start, region.end),
                    count(region.writes),
                    seq(region.first_write_seq),
                    seq(region.first_exec_seq)
                );
            }
            if !readers.is_empty() {
                let _ = writeln!(out, "  stream readers:");
                for (page, hits) in readers.iter().take(12) {
                    let stats = self.pages.get(page);
                    let _ = writeln!(
                        out,
                        "    {:#016x}  {:>9} reads  {:>9} fetches  {:>9} writes{}",
                        page * PAGE,
                        count(*hits),
                        stats.map_or_else(|| "0".into(), |stats| count(stats.execs)),
                        stats.map_or_else(|| "0".into(), |stats| count(stats.writes)),
                        if Some(*page) == dispatcher.map(|(page, _)| page) {
                            "  <- dispatch candidate"
                        } else {
                            ""
                        }
                    );
                }
            }
            let _ = writeln!(out);
        }

        if !self.edges.is_empty() {
            out.push_str(&self.render_edges());
        }

        if !self.instr.is_empty() {
            out.push_str(&self.render_hot_instructions());
        }

        if !self.findings.is_empty() {
            let _ = writeln!(out, "FINDINGS");
            for finding in &self.findings {
                let _ = writeln!(out, "  • {finding}");
            }
            let _ = writeln!(out);
        }

        if opts.show_map {
            out.push_str(&self.render_map());
            out.push('\n');
        }

        let _ = writeln!(
            out,
            "{:<4} {:<37} {:>9} {:<22} {:>9} {:>9} {:>9} {:<10} {}",
            "#", "range", "size", "map", "fetches", "reads", "writes", "pattern", "writers"
        );
        let _ = writeln!(out, "{}", "-".repeat(150));
        let mut shown = 0usize;
        for (index, region) in self.regions.iter().enumerate() {
            if region.writes < opts.min_writes {
                continue;
            }
            if !opts.all && shown >= opts.top {
                continue;
            }
            shown += 1;
            let _ = writeln!(
                out,
                "{:<4} {:<37} {:>9} {:<22} {:>9} {:>9} {:>9} {:<10} {}",
                index,
                range(region.start, region.end),
                bytes(region.end - region.start),
                trimmed_left(&region.map_name, 22),
                count(region.execs),
                count(region.reads),
                count(region.writes),
                region.kind,
                writer_summary(region)
            );
        }
        if shown < self.regions.len() {
            let _ = writeln!(
                out,
                "... {} more region(s); use --all or raise --top",
                self.regions.len() - shown
            );
        }

        if let Some(addr) = opts.region {
            out.push('\n');
            out.push_str(&self.render_region(addr));
        }
        if let Some(addr) = opts.page {
            out.push('\n');
            out.push_str(&self.render_page(addr));
        }
        out
    }

    /// Ranks individual instruction addresses by fetch count.
    ///
    /// Page-level counts say where code lives; this says which instruction in
    /// that code is the loop. A virtualised binary shows its dispatcher as one
    /// or two very hot addresses and each handler as a much colder entry.
    /// Ranks page-to-page execution changes out of the dispatch page.
    ///
    /// One bytecode dispatch produces one change into the selected handler
    /// page, so these counts approximate how often each handler ran: the shape
    /// of a virtual machine's instruction mix, read from control flow instead
    /// of from the bytecode itself.
    fn render_edges(&self) -> String {
        let readers = opcode_readers(self, &opcode_regions(self));
        let dispatcher = readers.first().map(|&(page, _)| page);
        let mut edges: Vec<((u64, u64), u64)> = self
            .edges
            .iter()
            .filter(|((from, to), _)| from != to && dispatcher.is_none_or(|page| *from == page))
            .map(|(&edge, &count)| (edge, count))
            .collect();
        if edges.is_empty() {
            return String::new();
        }
        let transitions: u64 = self.edges.values().sum();
        edges.sort_by_key(|&((from, to), count)| (std::cmp::Reverse(count), from, to));
        let mut out = String::new();
        let _ = writeln!(
            out,
            "DISPATCH EDGES ({} page-to-page transitions over {} edges{})",
            count(transitions),
            count(self.edges.len() as u64),
            if dispatcher.is_some() {
                "; entries out of the dispatch candidate"
            } else {
                ""
            }
        );
        let _ = writeln!(
            out,
            "  {:<6} {:<20} {:<20} {:>10} {:>7}  {}",
            "#", "from", "to", "entries", "share", "target"
        );
        for (index, ((from, to), entries)) in edges.iter().take(12).enumerate() {
            let note = if let Some(&(_, reads)) = readers.iter().find(|&&(page, _)| page == *to) {
                format!("{} stream reads", count(reads))
            } else {
                let role = self.page_role(*to);
                if self.pages.get(to).is_some_and(|stats| stats.writes > 0) {
                    format!("{role}, writes data")
                } else {
                    role
                }
            };
            let _ = writeln!(
                out,
                "  {:<6} {:#018x} {:#018x} {:>10} {:>7}  {}",
                index,
                from * PAGE,
                to * PAGE,
                count(*entries),
                percent1(*entries, transitions),
                note
            );
        }
        let _ = writeln!(out);
        out
    }

    /// Shows where execution mass sits at instruction granularity.
    ///
    /// A virtualised binary executes long straight-line runs inside one page
    /// (its handlers) and short loops in another (its dispatcher), so a flat
    /// per-address ranking degenerates into sixteen identical counts. Grouping
    /// addresses into runs keeps a loop body on one line and leaves branched-to
    /// entries standing alone, which is what a reader is looking for.
    fn render_hot_instructions(&self) -> String {
        let hot = self.hot_instructions(HOT_ADDRESSES);
        if hot.is_empty() {
            return String::new();
        }
        let runs = instruction_runs(&hot);
        let mut out = String::new();
        let tracked: u64 = self.instr.values().sum();
        let _ = writeln!(
            out,
            "HOT INSTRUCTIONS ({} distinct addresses, {} fetches; top {} runs)",
            count(self.instr.len() as u64),
            count(tracked),
            runs.len()
        );
        let _ = writeln!(
            out,
            "  {:<4} {:<44} {:>5} {:>10} {:>7}  {}",
            "#", "run", "insns", "fetches", "share", "page"
        );
        let readers = opcode_readers(self, &opcode_regions(self));
        let dispatcher = readers.first().map(|&(page, _)| page);
        for (index, run) in runs.iter().enumerate() {
            let page = run.start / PAGE;
            let note = if Some(page) == dispatcher {
                "dispatch candidate".to_string()
            } else if let Some(&(_, reads)) = readers.iter().find(|&&(p, _)| p == page) {
                format!("{} stream reads", count(reads))
            } else {
                self.page_role(page)
            };
            let span = if run.start == run.end {
                format!("{:#018x}", run.start)
            } else {
                format!("{:#018x}-{:x}", run.start, run.end)
            };
            let _ = writeln!(
                out,
                "  {:<4} {:<44} {:>5} {:>10} {:>7}  {}",
                index,
                span,
                run.insns,
                count(run.fetches),
                percent1(run.fetches, self.totals.execs),
                note
            );
        }
        if self.instr_dropped > 0 {
            let _ = writeln!(
                out,
                "  ({} fetches at untracked addresses; table capped at {})",
                count(self.instr_dropped),
                count(MAX_INSTR as u64)
            );
        }
        let _ = writeln!(out);
        out
    }

    fn hot_instructions(&self, limit: usize) -> Vec<(u64, u64)> {
        let mut hot: Vec<(u64, u64)> = self.instr.iter().map(|(&a, &c)| (a, c)).collect();
        hot.sort_by_key(|&(addr, count)| (std::cmp::Reverse(count), addr));
        hot.truncate(limit);
        hot
    }

    fn render_map(&self) -> String {
        let mut out = String::new();
        if self.pages.is_empty() {
            return out;
        }
        let pages: Vec<u64> = self.pages.keys().copied().collect();
        // Cluster touched pages so sparse address spaces (image at 0x1000000,
        // stack near 0x7fff_ffff...) do not waste thousands of empty rows. A
        // gap of more than 2 MiB starts a new cluster.
        const GAP: u64 = 512;
        let mut clusters: Vec<(u64, u64)> = Vec::new();
        let mut first = pages[0];
        let mut previous = pages[0];
        for &page in &pages[1..] {
            if page - previous > GAP {
                clusters.push((first, previous));
                first = page;
            }
            previous = page;
        }
        clusters.push((first, previous));

        let opcode = opcode_regions(self);
        let opcode_pages: BTreeSet<u64> = opcode
            .iter()
            .flat_map(|region| region.start / PAGE..region.end / PAGE)
            .collect();
        let dispatcher = opcode_readers(self, &opcode).first().map(|&(page, _)| page);
        let _ = writeln!(
            out,
            "ADDRESS-SPACE MAP (X=code  S=code+write  O=opcode stream  *=dispatch  W=write  r=read)"
        );
        for (start_page, end_page) in clusters {
            let span = end_page - start_page + 1;
            // At most 20 rows of 100 characters for this cluster.
            let mut cell_pages = ((span + 1999) / 2000).max(1);
            cell_pages = cell_pages.next_power_of_two();
            let cells = ((span + cell_pages - 1) / cell_pages) as usize;
            let mut buckets = vec![(0u64, 0u64, 0u64, 0u64); cells];
            let mut special = vec![0u8; cells];
            for &page in &opcode_pages {
                if page >= start_page && page <= end_page {
                    let idx = ((page - start_page) / cell_pages) as usize;
                    if idx < special.len() {
                        special[idx] = 1;
                    }
                }
            }
            if let Some(page) = dispatcher {
                if page >= start_page && page <= end_page {
                    let idx = ((page - start_page) / cell_pages) as usize;
                    if idx < special.len() {
                        special[idx] = 2;
                    }
                }
            }
            for (&page, stats) in self.pages.range(start_page..=end_page) {
                let idx = ((page - start_page) / cell_pages) as usize;
                if idx < buckets.len() {
                    buckets[idx].0 += stats.execs;
                    buckets[idx].1 += stats.writes;
                    buckets[idx].2 += stats.reads;
                    buckets[idx].3 += 1;
                }
            }
            let _ = writeln!(
                out,
                "-- {:#x}-{:#x}  (1 char = {})",
                start_page * PAGE,
                (end_page + 1) * PAGE,
                bytes(cell_pages * PAGE)
            );
            for (row, chunk) in buckets.chunks(100).enumerate() {
                let addr = (start_page + row as u64 * 100 * cell_pages) * PAGE;
                let mut line = String::new();
                for (offset, &(exec, write, read, _)) in chunk.iter().enumerate() {
                    let special = special.get(row * 100 + offset).copied().unwrap_or(0);
                    line.push(if special == 2 {
                        '*'
                    } else if special == 1 {
                        'O'
                    } else if exec > 0 && write > 0 {
                        'S'
                    } else if exec > 0 {
                        'X'
                    } else if write > 0 {
                        'W'
                    } else if read > 0 {
                        'r'
                    } else {
                        '.'
                    });
                }
                let _ = writeln!(out, "{addr:#018x} {line}");
            }
        }
        out
    }

    fn render_region(&self, addr: u64) -> String {
        let Some(region) = self
            .regions
            .iter()
            .find(|r| addr >= r.start && addr < r.end)
        else {
            return format!("no region contains {addr:#x}\n");
        };
        let mut out = String::new();
        let _ = writeln!(
            out,
            "REGION {}  {}  ({} pages, {})",
            range(region.start, region.end),
            region.kind,
            region.pages,
            bytes(region.end - region.start)
        );
        let _ = writeln!(
            out,
            "  map: {}  perms: {} -> {}",
            if region.map_name.is_empty() {
                "<anonymous>"
            } else {
                &region.map_name
            },
            perms(region.first_perms),
            perms(region.last_perms)
        );
        let _ = writeln!(
            out,
            "  accesses: {} fetches, {} reads ({}), {} writes ({})",
            count(region.execs),
            count(region.reads),
            bytes(region.bytes_read),
            count(region.writes),
            bytes(region.bytes_written)
        );
        let _ = writeln!(
            out,
            "  write widths: {}  zero-valued: {}  coverage: {:.0}%",
            size_summary(&region.write_sizes),
            count(region.zero_writes),
            region.write_coverage
        );
        let _ = writeln!(
            out,
            "  ordering: first write {}, first fetch {}, last fetch {}",
            seq(region.first_write_seq),
            seq(region.first_exec_seq),
            seq(region.last_exec_seq)
        );
        let _ = writeln!(
            out,
            "  sampled values pointing into executable pages: {:.0}%",
            region.pointer_percent
        );
        for label in &region.labels {
            let _ = writeln!(out, "  • {label}");
        }
        if !region.writers.is_empty() {
            let _ = writeln!(out, "  top writers:");
            for (page, count) in &region.writers {
                let name = self.map_name(*page * PAGE);
                let _ = writeln!(
                    out,
                    "    {:#x} {:<28} {} writes",
                    page * PAGE,
                    trimmed_left(&name, 28),
                    count,
                );
            }
        }
        let _ = writeln!(out, "  pages:");
        for page in (region.start / PAGE)..(region.end / PAGE) {
            if let Some(stats) = self.pages.get(&page) {
                let _ = writeln!(
                    out,
                    "    {:#x}  X {:>8}  R {:>8}  W {:>8}  {}",
                    page * PAGE,
                    count(stats.execs),
                    count(stats.reads),
                    count(stats.writes),
                    page_flags(stats)
                );
            }
        }
        out
    }

    fn render_page(&self, addr: u64) -> String {
        let page = addr / PAGE;
        let Some(stats) = self.pages.get(&page) else {
            return format!("page {:#x} was never touched\n", page * PAGE);
        };
        let mut out = String::new();
        let _ = writeln!(out, "PAGE {:#x}", page * PAGE);
        let _ = writeln!(
            out,
            "  fetches {}  reads {}  writes {}  ({})",
            count(stats.execs),
            count(stats.reads),
            count(stats.writes),
            self.map_name(page * PAGE)
        );
        let _ = writeln!(
            out,
            "  first write {}  first fetch {}  last write {}",
            seq(stats.first_write),
            seq(stats.first_exec),
            seq(stats.last_write)
        );
        let _ = writeln!(
            out,
            "  write widths: {}  zero-valued: {}",
            size_summary(&stats.write_sizes),
            count(stats.zero_writes)
        );
        let _ = writeln!(
            out,
            "  coverage: writes {:.0}%  fetch {:.0}%",
            stats.write_coverage.count_ones() as f32 / 64.0 * 100.0,
            stats.exec_coverage.count_ones() as f32 / 64.0 * 100.0
        );
        if stats.writer_len > 0 {
            let _ = writeln!(out, "  writers:");
            for &(writer, count) in &stats.writers[..stats.writer_len] {
                let _ = writeln!(
                    out,
                    "    {:#x}  {} writes  {}",
                    writer * PAGE,
                    count,
                    self.map_name(writer * PAGE)
                );
            }
        }
        let hot = self.page_hot_instructions(page, 8);
        if !hot.is_empty() {
            let _ = writeln!(out, "  instruction fetches:");
            for (addr, fetches) in hot {
                let _ = writeln!(
                    out,
                    "    {:#018x}  {:>12}  {:.1}% of page",
                    addr,
                    count(fetches),
                    fetches as f64 / stats.execs.max(1) as f64 * 100.0
                );
            }
        }
        out
    }

    /// Ranks instruction addresses inside `page` by fetch count.
    fn page_hot_instructions(&self, page: u64, limit: usize) -> Vec<(u64, u64)> {
        let mut hot: Vec<(u64, u64)> = self
            .instr
            .iter()
            .filter(|(addr, _)| **addr / PAGE == page)
            .map(|(&addr, &count)| (addr, count))
            .collect();
        hot.sort_by_key(|&(addr, count)| (std::cmp::Reverse(count), addr));
        hot.truncate(limit);
        hot
    }

    /// Short role of the page, for one-line annotations: the region kind when
    /// the page belongs to one, otherwise the mapping name.
    fn page_role(&self, page: u64) -> String {
        let start = page * PAGE;
        if let Some(region) = self
            .regions
            .iter()
            .find(|region| region.start <= start && start < region.end)
        {
            return region.kind.to_string();
        }
        trimmed_left(&self.map_name(start), 28)
    }

    fn map_name(&self, addr: u64) -> String {
        if let Some(snapshot) = self.snapshots.last() {
            if let Some(range) = snapshot.get(addr) {
                if !range.name.is_empty() {
                    return range.name.clone();
                }
            }
        }
        String::new()
    }

    pub(super) fn to_json(&self) -> String {
        let regions: Vec<serde_json::Value> = self
            .regions
            .iter()
            .map(|r| {
                serde_json::json!({
                    "start": format!("{:#x}", r.start),
                    "end": format!("{:#x}", r.end),
                    "pages": r.pages,
                    "kind": r.kind,
                    "map": r.map_name,
                    "first_perms": perms(r.first_perms),
                    "last_perms": perms(r.last_perms),
                    "execs": r.execs,
                    "reads": r.reads,
                    "writes": r.writes,
                    "bytes_read": r.bytes_read,
                    "bytes_written": r.bytes_written,
                    "write_widths": size_summary(&r.write_sizes),
                    "zero_writes": r.zero_writes,
                    "pointer_percent": r.pointer_percent,
                    "write_coverage_percent": r.write_coverage,
                    "distinct_writers": r.distinct_writers,
                    "top_writers": r.writers.iter().map(|(p, c)| serde_json::json!({
                        "page": format!("{:#x}", p * PAGE),
                        "writes": c,
                    })).collect::<Vec<_>>(),
                    "labels": r.labels,
                })
            })
            .collect();
        let mut edges: Vec<((u64, u64), u64)> = self
            .edges
            .iter()
            .map(|(&edge, &count)| (edge, count))
            .collect();
        edges.sort_by_key(|&((from, to), count)| (std::cmp::Reverse(count), from, to));
        let dispatch_edges: Vec<serde_json::Value> = edges
            .iter()
            .take(64)
            .map(|&((from, to), entries)| {
                serde_json::json!({
                    "from": format!("{:#x}", from * PAGE),
                    "to": format!("{:#x}", to * PAGE),
                    "entries": entries,
                })
            })
            .collect();
        let hot_instructions: Vec<serde_json::Value> = self
            .hot_instructions(64)
            .into_iter()
            .map(|(addr, fetches)| {
                serde_json::json!({
                    "address": format!("{:#x}", addr),
                    "page": format!("{:#x}", addr / PAGE * PAGE),
                    "fetches": fetches,
                })
            })
            .collect();
        let json = serde_json::json!({
            "format": "raxtrace",
            "arch": if self.arch == ARCH_X86_64 { "x86_64" } else { "unknown" },
            "totals": {
                "accesses": self.totals.accesses,
                "reads": self.totals.reads,
                "writes": self.totals.writes,
                "execs": self.totals.execs,
                "bytes_read": self.totals.bytes_read,
                "bytes_written": self.totals.bytes_written,
                "pages_touched": self.totals.pages_touched,
                "pages_executed": self.totals.pages_executed,
                "pages_written": self.totals.pages_written,
                "pages_self_modifying": self.totals.pages_self_modifying,
            },
            "findings": self.findings,
            "distinct_instructions": self.instr.len(),
            "hot_instructions": hot_instructions,
            "dispatch_edges": dispatch_edges,
            "regions": regions,
        });
        serde_json::to_string_pretty(&json).unwrap_or_else(|_| json.to_string())
    }

    fn vm_cluster(&self) -> Option<(u64, u64, u64, u64, u64)> {
        let anchor = self
            .regions
            .iter()
            .filter(|region| region.kind_id == 0)
            .max_by_key(|region| region.execs)?;
        let name = anchor.map_name.clone();
        let anchor_page = anchor.start / PAGE;
        let mut first = u64::MAX;
        let mut last = 0u64;
        let mut pages = 0u64;
        let mut fetches = 0u64;
        let mut reads = 0u64;
        for (&page, stats) in &self.pages {
            if stats.execs == 0 {
                continue;
            }
            let page_name = self.map_name(page * PAGE);
            if !name.is_empty() && page_name != name {
                continue;
            }
            if name.is_empty() && page.abs_diff(anchor_page) > 8192 {
                continue;
            }
            first = first.min(page);
            last = last.max(page);
            pages += 1;
            fetches += stats.execs;
            reads += stats.reads;
        }
        (pages > 0).then(|| (first * PAGE, (last + 1) * PAGE, pages, fetches, reads))
    }
}

/// One straight-line stretch of executed instructions.
struct InstructionRun {
    start: u64,
    end: u64,
    insns: u64,
    fetches: u64,
}

/// Groups sampled instruction addresses into straight-line runs.
///
/// Addresses are already ranked by count; sorting them by address and joining
/// neighbours within [`RUN_GAP`] reconstructs the loop bodies and handler
/// stretches they came from. Branched-to entries stay on their own line.
fn instruction_runs(hot: &[(u64, u64)]) -> Vec<InstructionRun> {
    let mut sorted: Vec<(u64, u64)> = hot.to_vec();
    sorted.sort_by_key(|&(addr, _)| addr);
    let mut runs: Vec<InstructionRun> = Vec::new();
    for (addr, fetches) in sorted {
        let joins = runs.last().is_some_and(|run| {
            addr > run.end && addr - run.end <= RUN_GAP && addr / PAGE == run.start / PAGE
        });
        if joins {
            let run = runs.last_mut().unwrap();
            run.end = addr;
            run.insns += 1;
            run.fetches += fetches;
        } else {
            runs.push(InstructionRun {
                start: addr,
                end: addr,
                insns: 1,
                fetches,
            });
        }
    }
    runs.sort_by_key(|run| std::cmp::Reverse(run.fetches));
    runs.truncate(8);
    runs
}

fn percent1(part: u64, total: u64) -> String {
    if total == 0 {
        return "-".into();
    }
    format!("{:.1}%", part as f64 / total as f64 * 100.0)
}

fn percent(part: u64, total: u64) -> String {
    if total == 0 {
        "0%".into()
    } else {
        format!("{:.0}%", part as f64 * 100.0 / total as f64)
    }
}

fn trimmed_left(text: &str, width: usize) -> String {
    if text.is_empty() {
        return "-".into();
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= width {
        return text.into();
    }
    let start = chars.len() - width.saturating_sub(1);
    format!("…{}", chars[start..].iter().collect::<String>())
}

fn writer_summary(region: &Region) -> String {
    let mut parts = Vec::new();
    for (page, count) in region.writers.iter().take(2) {
        parts.push(format!("{:#x}×{}", page * PAGE, count));
    }
    if parts.is_empty() {
        "-".into()
    } else {
        parts.join(", ")
    }
}

fn page_flags(stats: &PageStats) -> String {
    let mut flags = Vec::new();
    if stats.writes > 0 {
        if stats.execs == 0 {
            flags.push("written, never fetched");
        } else {
            flags.push(if stats.writes_after_exec > 0 {
                "written after fetch"
            } else {
                "written before fetch"
            });
        }
    }
    if stats.pointer_reads + stats.pointer_writes > 0 {
        flags.push("pointer-like values");
    }
    if stats.writes == 0 && stats.first_read.is_some() {
        flags.push("read-only in this page");
    }
    if flags.is_empty() {
        "-".into()
    } else {
        flags.join(", ")
    }
}
