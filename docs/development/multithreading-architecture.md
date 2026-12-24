[← Documentation home](../../README.md)

# RAX Multithreading Architecture

This document is the authoritative engineering reference for RAX's multi-threaded
execution architecture across all six architectural planes: host memory model &
atomics, ISA direct interpreters, SMIR/MTTCG JIT, full-system VMM & devices,
user-mode emulation (`rax-user`), and external surfaces (GDB RSP, observability,
static oracle, and C/C++ ABI 1.20).

## 1. Execution Policy & Determinism Contract

RAX separates **wall-clock parallelism** from **deterministic reproducibility**:

| Mode | CLI / API Value | Full-System VMM Behavior | User-Mode (`rax-user`) Behavior |
|---|---|---|---|
| **Auto** (default) | `--threading-mode auto` / `RAX_THREADING_AUTO` | Same rule as Parallel; with a retired clock (`ClockMode::Retired` / `RetiredWithIdle`) it uses the single-threaded scheduler | Same rule as Parallel, except that a Windows guest with `--seed` and without `--cpus` keeps one host thread |
| **Parallel** | `--threading-mode parallel` / `RAX_THREADING_PARALLEL` | One host OS thread per vCPU when `vcpus > 1`, the clock is `ClockMode::Wall`, and neither `--snapshot-at` nor `--snapshot-interval` is set; retired clocks reject this mode | One host OS thread per guest thread when several guest threads exist and no child process or ptrace link needs local scheduling |
| **Deterministic** | `--threading-mode deterministic` / `RAX_THREADING_DETERMINISTIC` | Single-threaded round-robin scheduler for software vCPUs. KVM vCPUs still run at the same time in short rounds, and HVF vCPUs do so with `--hvf-parallel-vcpus` | Single-threaded cooperative round-robin scheduler (`drive_local`) |

`--seed` and `--strace` do not stop Linux and macOS guests from using several
host threads. Use `--threading-mode deterministic` when you need a repeatable
schedule.

C API processes (`rax_process_open_image`) run one guest thread at a time in
every mode. Their `"threading_mode"` option (`"auto"`, `"parallel"`, or
`"deterministic"`, the default) changes only how a slice is bounded and the
default CPU count.

## 2. Synchronization Primitives (`crates/core/src/sync/`)

All cross-plane concurrency is built on four small, TSAN-verified primitives:

1. **`VcpuKick`** (`crates/core/src/sync/kick.rs`): Lock-free atomic bitmask (`STOP`,
   `IRQ`, `IPI`, `TLB`, `SMC`, `DEBUG`, `QUIESCE`, `WAKE`) paired with a
   condvar fallback (`wait_until`) and an optional backend signal callback (used
   by KVM `SIGUSR1` / `pthread_kill` and HVF `hv_vcpus_exit` to break out of
   blocking kernel VM-enter calls).
2. **`QuiesceBarrier`** (`crates/core/src/sync/quiesce.rs`): Stop-the-world safepoint
   coordinator with zero locks on the vCPU execution fast path. Active vCPUs
   check an atomic `stop_requested` flag at safepoints; parked/idle/offline
   vCPUs step out via `QuiesceParticipant::enter_inactive()` so `enter_stop_the_world()`
   never deadlocks waiting on a sleeping core.
3. **`EpochDomain`** (`crates/core/src/sync/ebr.rs`): 3-epoch epoch-based reclamation
   (`EpochGuard`, `retire`) allowing lock-free readers (JIT code-cache lookups,
   user-mode page-table walks, PCI BAR resolution) to dereference immutable
   snapshots while writers defer reclamation of old tables or executable slabs
   until every reader has exited its critical section.
4. **Atomic RAM and `CodePageDirectory`** (`crates/memory/src/{atomic_ram,code_pages}.rs`):
   - `AtomicRam` provides naturally-aligned `AtomicU8`/`AtomicU16`/`AtomicU32`/`AtomicU64`
     and 128-bit CAS (`cmpxchg16b` on x86-64 / `ldaxp`+`stlxp` on AArch64 / striped
     split-lock table fallback elsewhere) directly on backing guest RAM without UB from
     non-atomic Rust references.
   - `CodePageDirectory` tracks translated 4 KiB physical code pages with a
     4096-bucket hashed refcount + epoch table and cross-vCPU `kick_bits::TLB`/
     `kick_bits::SMC` invalidation broadcasts.

## 3. Memory Model & Dekker-Linearizable LL/SC Coherence

### 3.1 Cross-ISA Memory Ordering & Adaptive TSO

- **x86-64 guest on x86-64 host**: Native TSO preserves Store->Store,
  Load->Load, Load->Store ordering; `LOCK`-prefixed RMWs and `MFENCE` emit
  hardware `LOCK` / `MFENCE` (`SeqCst`).
- **x86-64 guest on AArch64 host (policy in `crates/vm/src/tso.rs`, code generation in `crates/smir/src/lower/aarch64/tso.rs`)**:
  Native code always uses the relaxed setting: plain `LDR`/`STR`, with explicit
  barriers on fences and atomics only. `--tso-policy auto|strict|relaxed` and
  `RAX_TSO_POLICY` are accepted but currently have no effect. If a guest depends
  on x86 ordering between threads, use `--threading-mode deterministic`, which
  runs software vCPUs and guest threads on one host thread.

  `resolve_tso_strategy` in `crates/vm/src/tso.rs` defines what each policy would
  select, but only tests call it:
  - `auto`: relaxed while single-threaded; when multi-threaded, runtime-verified
    Apple Silicon hardware TSO (`kern.tso_enable` readback), else ARMv8.3
    `FEAT_LRCPC` (`LDAPR`/`STLR`), else ARMv8.0 `LDR + DMB ISHLD` /
    `DMB ISHST + STR`.
  - `strict`: software TSO (`LDAPR`/`STLR` or `DMB`), even when single-threaded.
  - `relaxed`: the setting that native code uses now.
- **AArch64 / RISC-V / Hexagon / eBPF guests**: Acquire/Release/SeqCst atomics
  and fences (`DMB`/`DSB`/`ISB`, `FENCE`/`FENCE.TSO`, `BARRIER`/`SYNCHT`) lower
  directly to matching host Rust/machine orderings.

### 3.2 Linearizing Software LL/SC Against Concurrent Plain Stores

Architectures with load-linked/store-conditional (`LDREX`/`STREX`,
`LDXR`/`STXR`, `LR`/`SC`, `memw_locked`) must guarantee that any concurrent
plain store to a reserved granule either:
1. Completes strictly *before* the LL reads RAM, or
2. Invalidates the reservation strictly *before* the SC commits.

Writing RAM before calling `notify_host_write` violates linearizability: an SC
could read the old reservation state, see it still valid, and overwrite the
plain store's newly written value (for example, causing musl's `a_swap` inside
`pthread_barrier_wait` to clobber a mutex unlock back to locked).

RAX solves this in `crates/memory/src/reservations/mod.rs` (`MemoryDomain::with_coherent_host_write`)
using a **Dekker pair** per 4 KiB page hash bucket:

1. **Fast path (no monitors registered)**: `has_registered_monitors()` is a
   single `Relaxed` atomic load; plain stores execute directly with zero fences.
2. **Unreserved page fast path (monitors active)**: Writer increments
   `page_writers[bucket]` (`AcqRel` + `SeqCst` fence), reads
   `page_res_counts[bucket]` (`Acquire`). If `0`, no monitor holds a reservation
   on that page; the writer executes the store lock-free and decrements
   `page_writers[bucket]` (`Release`).
3. **Reserved page slow path**: If `page_res_counts[bucket] > 0`, the writer
   acquires the `MemoryDomain` mutex, performs the RAM write AND invalidates all
   overlapping monitors atomically under the same lock.
4. **Monitor acquisition (`read_exclusive`)**: Under the `MemoryDomain` mutex,
   the monitor increments `page_res_counts[bucket]` (`SeqCst`), then spins until
   `page_writers[bucket] == 0` (`Acquire`) before reading RAM — guaranteeing no
   in-flight lock-free plain store can race with the reservation snapshot.

## 4. SMIR & MTTCG JIT Concurrency (`crates/smir/src/runtime/`)

- **W^X Executable Slabs (`crates/smir/src/runtime/executable_memory/slab.rs`)**: Per-slab bump allocator with
  `owner_pid` tracking (preventing post-`fork()` double-unmap or cross-process
  code-page corruption) and deferred slab reclamation via `EpochDomain`.
- **Concurrent Code Cache (`cache.rs`)**: Sharded concurrent lookup table
  with per-entry generation counters synchronized against `CodePageDirectory`.
  A guest store to a translated code page triggers `kick_bits::SMC` across
  sibling vCPUs and advances the page epoch so stale blocks are never re-entered.
- **Direct Memory Pointers**: `SharedRam` exposes raw backing pointers to JIT
  code only for regular RAM; stores to pages with active code translations or
  exclusive reservations route through coherent slow-path helpers.

## 5. Parallel Full-System VMM, Hardware Backends & Devices

- **1:1 Host Thread Engine (`crates/vm/src/runtime/parallel.rs`)**: Spawns one
  `rax-vcpu-{id}` thread per vCPU holding exclusive stack ownership of its
  `Box<dyn VCpu>`. The calling thread acts as the non-blocking coordinator for
  console I/O, timers (PIT/HPET/RTC), `SIGUSR1` checkpoints, x86 `INIT`/`SIPI`,
  AArch64 PSCI `CPU_ON`/`CPU_OFF`, and GDB RSP commands.
- **Fast-Path Inter-Processor Interrupts**:
  - **x86-64**: Fixed & NMI IPIs deliver directly into the target LAPIC +
    `VcpuKick::IRQ`/`IPI` without stopping the world; `INIT`/`SIPI` and
    Lowest-Priority arbitration use `QuiesceBarrier`. Full x2APIC MSRs
    (`0x800..=0x83F`), ACPI MADT, and HPET timers are wired for SMP guests.
  - **AArch64**: GICv2/v3 SGIs wake target vCPUs directly via `VcpuKick::IRQ`;
    PSCI `CPU_ON`/`CPU_OFF`/`SYSTEM_OFF` coordinate through `ArmCluster`.
  - **RISC-V**: Full SBI v2.0 (`crates/backend/emulator/src/riscv/sbi.rs`) supporting
    `BASE`, `TIME`, `sPI`, `RFENCE`, `HSM`, and `SRST` with CLINT MSIP/MTIMECMP
    and cross-hart kicks.
  - **Hexagon**: Multi-VP `HvmCluster` (`crates/isa/hexagon/model/src/hvm/cluster.rs`) with
    `START`/`STOP`/`YIELD`/`RESUME` and per-VP atomic state.
- **Concurrent Buses & Async DMA (`crates/devices/core/src/{bus,pci}/`, `crates/devices/src/storage/`)**:
  - `IoBus` and `MmioBus` dispatch `&self` reads/writes under a `RwLock` read
    guard with banked per-CPU LAPIC views and decoupled PCI config/BAR locks.
  - `AsyncIoPool` (`crates/devices/src/storage/io_pool.rs`) offloads NVMe/AHCI host file
    read/write/flush DMA commands onto a bounded worker pool and drains
    deterministically at `QuiesceBarrier` boundaries (such as live checkpoints).
    NVMe and AHCI completions raise INTx interrupts through `PcPciIrqSink`. The
    sink can also deliver MSI, but no device model uses it.

## 6. Host-Parallel User-Mode Emulation (`rax-user`)

Each guest thread runs on its own host thread, named `rax-linux-{tid}`,
`rax-darwin-{tid}` or `rax-win-{tid}` by personality. The Windows ID is in
hexadecimal.

- **Linux (`crates/user/linux/src/parallel.rs`)**: Each guest `clone(CLONE_THREAD)`
  runs on its own OS thread with an atomic `FutexTable`,
  shared `AddressSpace` (with EBR-protected page tables for concurrent
  `mmap`/`munmap`/`mprotect`), `rseq` restart checking, and `QuiesceBarrier`
  for `execve`, `exit_group`, and signal-group stops. Processes with active
  `ptrace` links remain in cooperative `drive_local` to keep tracer RPC
  visibility exact.
- **Fork coordination** uses [a shared worker count](../../crates/user/core/src/fork.rs).
  Linux and Darwin register host-parallel pools for their lifetimes.
  Closed guests use in-process child snapshots. With host services enabled,
  [Linux](../../crates/user/linux/src/syscall/child/mod.rs) rewinds the syscall and
  [Darwin](../../crates/user/darwin/src/fork/mod.rs) requests a restart when a pool
  is active. The counter tracks registered pools only. The Linux fork
  server remains in `crates/user/linux/src/syscall/child/fork_server.rs`.
- **Darwin (`crates/user/darwin/src/parallel.rs`) & Windows (`crates/user/windows/src/scheduling/parallel.rs`)**:
  Mirror the same 1:1 thread pool, `UserThreadingMode`, atomic `ulock`/wait
  objects, and quiesced `execve`/`TerminateProcess` lifecycle.

## 7. Parallel GDB, Observability, Batch Oracle & C/C++ ABI 1.20

- **Parallel GDB (`crates/vm/src/debug/gdb/`, `crates/vm/src/runtime/parallel.rs`, `crates/user/cpu/src/debug/`)**:
  - Full-system VMM supports parallel **All-Stop** (via `VcpuKick::DEBUG` +
    `QuiesceBarrier`), **`QNonStop:0|1`** + async `%Stop:` notifications +
    `vStopped` drain queues, and programmatic multi-arch `target.xml` (`x86_64`,
    `aarch64`, `riscv64`, `arm32`, `cortexm`, `hexagon`).
  - Memory watchpoints (`Z2` write / `Z3` read / `Z4` access) work only for
    software x86-64 and AArch64 guests with several vCPUs on parallel host
    threads. With one vCPU or in deterministic mode they can be missed or
    reported much later. Other guests, KVM and HVF accept the request but never
    report a hit. See the capability matrix in
    [Observability](../operations/observability.md).
  - `rax-user --gdb <PORT>` exposes every live guest thread (`TID`) across
    Linux, Darwin, and Windows personalities independently of the `debug` feature.
- **Lock-Free Observability (`crates/observability/src/`, `crates/user/core/src/trace.rs`)**:
  - Instruction tracing (`trace.rs`, `rax_user_core::trace`) uses a relaxed global
    atomic gate + thread-local 8–16 KiB batch buffers flushed on threshold/drop
    with `[vcpu=N]` / `[tid=N]` prefixes.
  - Profiling (`profiling/{stats,collector}.rs`) shards samples per thread
    (flushing every 256 samples) and merges Welford mean/variance via Chan's
    parallel merge formula.
  - Binary memory tracing (`memtrace/`) tags every 32-byte record with its
    32-bit `actor_id` (`vcpu_id`/`tid`) and isolates per-actor CFG edges in
    `memtrace/analysis/mod.rs`.
- **Parallel Batch Oracle (`crates/oracle/src/batch.rs`)**: Stateless
  `decode_batch_json` over `std::thread::scope` preserving exact input order.
- **C/C++ ABI 1.20 (`capi/`)**:
  - Thread-safe `rax_emu_stop` using raw atomic pointer loads (zero `&mut Engine`
    aliasing UB) + `VcpuKick::STOP`.
  - Multi-vCPU `rax_vm_*` / `rax::Vm` handle (`1..=64` vCPUs, parallel or
    deterministic execution, thread-safe `rax_vm_stop` & `rax_vm_vcpu_kick`).
  - Parallel `rax_decode_batch` / `rax_analyze_batch` (`rax::decodeBatch` /
    `rax::analyzeBatch`).
  - Process JSON options `"threading_mode"` and `"cpus"`.
