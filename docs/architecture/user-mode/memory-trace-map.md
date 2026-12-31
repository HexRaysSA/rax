[← Documentation home](../../../README.md) · [User-mode overview](../user-mode.md)

# Instruction and memory-access tracing (`--mem-trace`)

`rax-user --mem-trace FILE` records the guest's instruction fetches and every
guest memory read and write, then `rax-trace-map` turns the capture into a
region-by-region view of the address space. The intended use is reverse
engineering and packer analysis: a virtualised binary shows its unpacking
stub, its VM code, its handler pages, its dispatch tables, and the context
those handlers share as distinct access patterns.

## Capture

```sh
# x86-64 guest: the trace disables the native JIT so the interpreter can
# report every access.
./target/debug/rax-user --mem-trace program.raxtrace ./program arg1

# Report on the terminal
./target/debug/rax-trace-map program.raxtrace

# Machine-readable data
./target/debug/rax-trace-map program.raxtrace --json report.json

# One region or one page in detail
./target/debug/rax-trace-map program.raxtrace --region 0x7ffd12345000
./target/debug/rax-trace-map program.raxtrace --page 0x401000

# Parse progress on stderr (default: only when stderr is a terminal)
./target/debug/rax-trace-map program.raxtrace --progress
```

`--no-progress` never prints the progress. The region table shows 40 regions;
`--top N` changes this number, `--all` shows every region, and `--min-writes N`
hides regions with fewer writes. `--no-map` leaves out the character map of the
address space.

`rax-user --mem-trace` prints a progress line every 5 seconds when stderr is a
terminal, and a final summary when the capture stops. `RAX_MEMTRACE_PROGRESS=0`
turns the periodic lines off, and `RAX_MEMTRACE_PROGRESS=1` prints them when
stderr is not a terminal. Parsing a multi-gigabyte capture takes minutes, so
`rax-trace-map` reports how much it has read every 2 seconds.

`--mem-trace` records only x86-64 and i386 programs. For AArch64, RV64 and ARM
EABI programs, the file contains a header and no events. Use
[`rax-user --trace`](../../operations/observability.md#user-mode-process-observability)
to record the instructions of those programs.

The capture records the initial and final address-space snapshots, instruction
fetches (one each time an instruction runs), and data reads and writes with
their width, value, and the address of the instruction that performed them. The
trace is a compact binary file; it is written as execution proceeds, so a
capture survives a guest crash.

The native JIT is disabled while capture is active. Native regions perform
their loads and stores inline, outside the MMU access stream, so a trace would
otherwise miss writes. This makes capture slower than normal execution but
exact for the accesses it reports.

Guest child processes share the trace file. Their accesses are appended, but
interleaving between processes is not ordered by a clock; a report over a
fork-heavy program therefore aggregates all processes.

## What the report shows

The terminal report opens with a `VM PROFILE`: the executable cluster that
contains the hottest code region, an `opcode stream` candidate (read-only pages
consumed mostly as one-byte reads by several code pages), a `dispatch` candidate
(the code page with the most reads into that stream), the page that was both
written and executed, and a ranked table of the code pages that read the stream.

Below the profile the report ranks control flow and instruction fetch mass:

- `DISPATCH EDGES` counts page-to-page execution changes. With a dispatch
  candidate identified, it lists the entries leaving that page, ranked, so the
  pages it hands control to appear in the order the VM used them. One bytecode
  dispatch produces one such change, so the counts approximate how often each
  handler ran.
- `HOT INSTRUCTIONS` ranks individual instruction addresses by fetch count and
  joins addresses that are adjacent into straight-line runs. A loop body
  collapses to one line with its instruction count and share of all fetches; a
  branched-to entry stays a single address. `--page` repeats the per-instruction
  ranking for one page.

Regions are contiguous groups of touched pages. The region table shows fetch,
read, and write counts, the pattern, and the code pages that wrote each region.
Use `--region` for store widths, zero-valued stores, the fraction of the region
covered by writes, the first-write/first-fetch order, and permissions from the
first and final map snapshots. `--json` has these values for every region except
the order. The classifier names evidence, not facts:

| Report term | Evidence |
|---|---|
| executable code | pages fetched but never written |
| self-modifying code | pages fetched and written; the ordering separates a page written before its first fetch (unpacked) from one patched after it |
| opcode stream | read-only pages consumed mostly as one-byte reads by multiple code pages |
| pointer / dispatch table | read-only pages where sampled loaded values point into executable pages |
| multi-writer context | written pages with mostly wide stores issued by two or more code pages |
| stack, heap | the final map's VMA name |
| written data, read-only data | the remaining written or read-only pages |

`handler candidate` lines list code pages whose writes concentrate on a
context, pointer table, or other executable page. In a VM, these are the
handler entries; the shared writable region they converge on is the VM
context.

The address-space map uses `X` for executable pages, `S` for pages both
executed and written, `O` for opcode-stream pages, `*` for the dispatch
candidate, `W` for written pages, `r` for read-only touched pages, and `.` for
untouched bytes inside a touched cluster. Sparse address spaces
are shown as clusters so the image and the stack remain visible at the same
time.

## Limits

- The trace is per-access and can be large for memory-heavy programs.
- A fetch is recorded each time an instruction runs, so fetch counts closely
  follow execution frequency. A hot loop therefore adds many fetch records to
  the file.
- The classifier is heuristic. A global written by two functions can be called
  a context; the report's counts and ordering are the primary evidence.
- JIT-disabled execution does not exercise the native lowering path, so a
  timing-sensitive program may behave differently under capture.
- Values and map names make the trace potentially sensitive; it contains guest
  paths and sampled memory values.
