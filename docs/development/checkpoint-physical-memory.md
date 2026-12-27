# Physical backing in checkpoint bundles

Base snapshots record bytes `[0, reported_size)`. That omits other writable
backing, including AArch64's RAM at a nonzero physical base and explicitly loaded
high-address ELF segments. The predecessor probe preserves zero-based controls
but loses three cookie bytes after successful base restore: x86 padding,
AArch64 RAM and an actual RISC-V ELF load segment at `0x80000000`.

The RISC-V model's default `ram_base()` is zero. The test retains that successful
control separately from the explicit high-address ELF case; it does not infer a
Linux memory layout from the machine name. The ELF is produced by the installed
LLVM assembler/linker from retained assembly and linker script, then loaded by
the actual VM constructor. No guest instruction is executed.

The expanded container records every region of the supplied guest-memory map,
including physical start, length, SHA-256 and a separate bounded zstd stream.
Metadata are canonical and admitted before compressed payload allocation. Restore
requires an exact destination layout, verifies all regions before writing, then
streams chunks into the backing. Caller-controlled CPU/DMA/RAM writers must be
quiescent across capture and restore.

Section 10 (schema 1) begins with `RAXRAM01`, u32 region count and a complete
metadata table. Each entry has u64 start, u64 uncompressed bytes, 32 digest bytes
and u64 compressed bytes. Payloads follow in table order. There are at most 128
nonempty, nonoverlapping regions and 68 GiB total backing (the existing maximum
64 GiB reported RAM plus 4 GiB backing padding). Physical backing plus captured
PCI media must also fit that aggregate limit. Region data and projection checks
use fixed 64 KiB chunks with fallible output growth.

A base-only reader rejects required physical memory at its section header.
Bundle extraction must reject unhandled required components. The newly added,
unreleased `into_parts` operation becomes fallible; component-take methods permit
explicit handling without silently dropping physical state.

| ID | Assumption / dependency | Stress and falsification probe | Status |
|---|---|---|---|
| P1 | All mapped writable backing can contain state. | Actual offset RAM, padding and high ELF cookies plus discontiguous regions; every byte must survive. | Owning regression; validation receipts in remediation ledger. |
| P2 | Metadata must identify the exact target physical layout. | Duplicate/overlap/order/overflow/count/size/layout failures before payload writes. | Owning regression; validation receipts in remediation ledger. |
| P3 | Invalid compressed content must not partially restore RAM. | Late-region digest/length/truncation failures after otherwise valid records; destination bytes must remain unchanged. | Owning regression; validation receipts in remediation ledger. |
| P4 | Snapshot writers are quiescent by caller contract. | Current single-threaded VM boundary and explicit independent-writer/SMP coordination requirement. | Full coordinator remains open. |
| P5 | Reported projection and physical state describe the same bytes. | Projection digest checks, base-reader refusal and explicit required-component extraction. | Owning regression; validation receipts in remediation ledger. |

High impact: additional backend-private/platform state, full VM/SMP quiescence,
replay and native setter transactions remain open. Medium impact:
compressed snapshots remain resident; large checkpoints require explicit resource
admission. Low impact: future region/schema changes require reader negotiation.

`Vmm::take_snapshot_bundle` captures the represented all-vCPU/four-legacy-device
base, the typed PCI/device/media set when registered, and every mapped physical
region. `PhysicalMemorySnapshot::restore` also provides a standalone physical
operation. `Vmm::restore_snapshot_bundle` coordinates the represented CPU contexts,
private, legacy, PCI/media and physical components; its admission/publication
contract is documented in `runtime-checkpoint-bundles.md`. Additional backend-private state and
platform state remain separate. Console/periodic capture and `--checkpoint` now use represented bundles and
typed detached construction; see `checkpoint-resume.md`.

For N physical bytes in R regions, capture, verification and each restore pass
are O(N) time. The projection shares the capture read pass. Restore uses a full
verification pass before its write pass. An image that was verified before is
recognized by its fingerprint, the SHA-256 of its metadata and compressed bytes,
which takes O(C) time for C compressed bytes. Restore computes the fingerprint
once and uses it for both passes, because the image is borrowed and cannot change
between them. Host allocation/mapping failures during the second pass are outside
the content-validation transaction guarantee.

Scratch space is O(R) bytes, a fixed number of 64 KiB chunks, the codec state and
the resident compressed output O(C). The decoder window is bounded to 2^27 bytes.
Regions are processed one at a time, and hashing one takes these chunks:

- A region of less than 4 MiB uses one chunk, and the calling thread hashes it.
- A larger region uses four chunks and a second thread that hashes them. The
  thread ends before the call returns, also after an error. On a host with one
  CPU, or if no thread can be started, the calling thread hashes with one chunk.

Decoding always has a chunk of its own for regions whose digests are already
verified. The comparisons with the reported projection and with the target memory
take one more each. The base compressed projection is retained separately for
compatibility and contributes additional resident compressed bytes.

Unix mappings are checked for readable capture and writable restore permissions
before dereferencing their backing. During restore, readable target chunks are
compared before writing; identical bytes retain sparse zero backing. Dirty
zero-valued source chunks still clear their target bytes. This optimization
assumes the same caller quiescence as the rest of capture/restore; it does not
assume fresh target memory is zero. Write-only Unix mappings use the write path
without a comparison read. The byte transfer costs also include bounded region
lookup work: O(N + ceil(N / 65536) log R), with R <= 128.

The backing of most machines ends with 4 GiB of padding that no guest uses. macOS
gives a private page memory even for a load, so `read_checkpoint_memory` asks
`mincore` first and takes the zeros of a chunk without any used page from there.
Neither a capture nor a restore makes such padding resident. Linux maps its zero
page for these loads, and private Windows reservations supply the zeros themselves.

The digests come from the workspace crate [`rax-digest`](../../crates/digest/src/lib.rs).
It is compiled with optimization level 3 in development and inherited test
profiles, with debug assertions and overflow checks retained. Full guest/backing
byte domains, assertions and test timeouts remain required. This changes
development hashing cost; release settings are unchanged.

The setting was introduced for the external crate `sha2` 0.10.9, which
`rax-digest` replaced. The following measurements of October 2026 used that crate
and do not describe `rax-digest`. Without optimization it hashed 67,108,864 zero
bytes in 10.590170709 s on the host of that time, and with optimization in
0.123441542 s. Before/after probes retained the actual dependency hashes, compiler
commands, elapsed times and the digest independently checked with Python's
SHA-256. These are single host observations, not confidence bounds or a guaranteed
throughput ratio.
