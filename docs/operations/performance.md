[← Documentation home](../../README.md)

# Performance and benchmarking

Performance claims in an emulator are highly path-dependent. `rax` can execute through an interpreter, native SMIR region, KVM, or HVF; each path measures a different thing. A useful benchmark record identifies the path, host, build, guest workload, promoted/fallback fraction, and correctness checks.

## Included benchmark entrypoints

The repository includes examples such as:

```sh
RUSTFLAGS='-C target-cpu=native' \
    cargo run --release --example bench_loop

RUSTFLAGS='-C target-cpu=native' \
    cargo run --release --example bench_mem

RUSTFLAGS='-C target-cpu=native' \
    cargo run --release --example bench_jit
```

The Makefile’s `bench` target runs the project-selected benchmark set. Read the current Makefile for the exact examples and feature flags.

`bench_loop` is a tight register-oriented guest workload and is useful for interpreter dispatch overhead. It is not representative of a kernel, MMU-heavy program, device workload, or mixed unsupported JIT region.

`bench_loop` and `bench_mem` call the CPU's
`step()`, which is the interpreter. `bench_jit` runs small AArch64 kernels through
the
`rax-user` CPU adapter with native code enabled, and prints the native and
interpreted MIPS of each. Its kernels cover scalar and vector loads and stores,
`LDP`/`STP` copies, a `strlen` loop, a vector store right after two narrower
writes of the same register, compare and select, scalar floating point, atomic and
exclusive additions, and calls. It first checks that both paths produce the same
registers, memory, and instruction count. An optional argument sets the
milliseconds per sample, and a second selects kernels by name. The caches and the
inline TLB are warm, so the figures are upper bounds for a loop of that shape and
say nothing about compilation time or a whole program.

The RISC-V crate has an example that times single instructions and round trips between privilege modes in native code. It needs no board or program:

```sh
cargo run --release -p rax-isa-riscv --features smir-jit \
    --example instruction_time
```

Each line has the time of one pass through a loop with the named instructions, the number of entries into native code and the number of instructions that the interpreter executed. `empty` is the loop alone. A pass of `switch` is an environment call to a kernel that returns to the next of several tasks, each with its own `satp`. A name such as `fadd.d rne/rtz` has the rounding mode of the instruction and the one in `frm`. With [`RAX_JIT_HOST_BASELINE`](../reference/environment-variables.md#rax_jit_host_baseline), the example times the code for older processors. The optional arguments are the number of passes and a name.

## AArch64 Linux boot

`tools/vm/execution/aarch64_linux_boot.py` boots the bundled AArch64 Linux guest and times it from the start of the process to the `booted to userspace` line:

```sh
cargo build --release
python3 tools/vm/execution/aarch64_linux_boot.py
```

It prints one JSON line per boot and a summary with the median, minimum, and maximum of each milestone. `--rax OLD NEW` compares two builds and interleaves their boots. `--vcpus`, `--repeat`, `--pin`, and `--no-jit` select the configuration, and `--require-native` fails unless every CPU ran native code.

The script needs a Linux host, because it reads the CPU time from `/proc`. `--pin` also needs `taskset`.

The summary also has the CPU time of each milestone. On a host with other work the VM waits for a CPU, and only the CPU time is comparable between runs. Boots vary because the guest's timer interrupts follow the host clock. Use the median of at least five.

To see where the time goes, boot once with [`RAX_JIT_STATS`](../reference/environment-variables.md#rax_jit_stats) and `--show-output`. This guest spends most of its boot in the kernel's cryptographic self-tests.

## The old 145 MIPS / 80× figures

The former root README reported approximately 145 MIPS for one interpreter run and roughly 80× speedup for the JIT on that loop. Those values should be retained only as a historical observation with the original:

- host CPU and frequency policy;
- operating system/kernel;
- Rust and LLVM versions;
- `rax` commit;
- build flags/features;
- benchmark parameters;
- elapsed-time distribution;
- JIT warm-up and compilation policy.

Without those conditions, the figures are anecdotes—not stable project properties. The root README therefore links to this page instead of advertising the numbers.

## Build configurations

### Portable baseline

```sh
cargo build --release --no-default-features --features all-guests,all-personalities
```

### Native-host interpreter/JIT build

```sh
RUSTFLAGS='-C target-cpu=native' \
    cargo build --release --no-default-features --features all-guests,all-personalities,smir-jit
```

### Repository x86 baseline

The checked-in Cargo configuration uses `target-cpu=x86-64-v3`, enabling a reasonably modern x86-64 baseline rather than the oldest architecture. Record whether the local environment overrides it.

### Release profile

The release profile uses aggressive whole-program optimization settings including fat LTO and one codegen unit, while retaining panic unwinding for the C ABI containment contract. Changing panic mode, LTO, codegen units, debug information, or stripping can affect both performance and binary behavior.

## Interpreter benchmarks

Report:

- guest instructions retired;
- wall-clock elapsed time;
- MIPS = retired instructions / elapsed seconds / 1,000,000;
- whether JIT was disabled with `RAX_NO_JIT=1`;
- trace/debug/profile/logging state;
- guest memory behavior;
- decode-cache warm/cold state;
- host affinity and frequency policy;
- number of repetitions and dispersion.

Do not infer cycles per guest instruction from wall time without controlling host frequency and measuring host cycles.

## JIT benchmarks

A JIT benchmark needs more than total time:

- hot threshold;
- compilation time;
- number of candidate regions;
- number admitted/rejected;
- native entries;
- fallback exits and reasons;
- native guest-instruction coverage;
- cache hits;
- SMC invalidations;
- host feature set;
- guest/host pair;
- live verification enabled/disabled.

Measure both cold and warm runs. A tiny loop can amortize compilation almost perfectly; a large branchy workload may not.

Suggested matrix:

```text
interpreter only
JIT enabled, cold cache
JIT enabled, warm cache
JIT enabled + live verification
JIT enabled with memory disabled
JIT enabled with calls ending regions
```

## Hardware backend benchmarks

KVM/HVF measurements include hardware guest execution plus VM exits and device emulation. They are not directly comparable to interpreter MIPS because the project may not observe an exact guest instruction count.

For hardware paths, report:

- guest workload wall time;
- VM exit counts if available;
- I/O/device configuration;
- configured vCPU count and the number that executed the workload;
- host virtualization version/settings;
- guest kernel/configuration;
- whether the workload is CPU-bound or exit-heavy.

## Memory benchmarks

Memory performance depends on:

- guest virtual-to-physical translation;
- TLB hit rate and page size;
- MMIO aperture checks;
- direct host-pointer eligibility;
- alignment and page crossing;
- code-page write detection;
- device attachment;
- JIT helper calls;
- faults and replay.

Use separate workloads for sequential RAM, random RAM, translation stress, MMIO, string operations, and self-modifying code.

## PGO

The Makefile/scripts include PGO support and corresponding safety/build tests. A trustworthy PGO workflow has three stages:

1. instrumented build;
2. representative training workload;
3. profile-use build and independent measurement.

Record `PGO_TARGET_CPU`, `RUSTFLAGS`, training images, and profile merge tools. Never benchmark on the same data used to choose among variants without a holdout run.

## Correctness while benchmarking

Fast wrong execution is not useful. Pair performance runs with:

- expected final registers/checksum;
- interpreter comparison;
- `RAX_JIT_VERIFY=1` where supported;
- deterministic guest output;
- no unexpected fallback/exception;
- a named test target for any newly admitted operation.

Live verification changes performance and should be reported as a separate mode.

## Reproducible benchmark template

```text
rax commit:
date:
host CPU / microcode:
host OS / kernel:
power governor / affinity:
Rust / LLVM:
Cargo profile / features:
RUSTFLAGS:
guest architecture and image hash:
backend:
JIT controls:
optional devices:
benchmark command:
warm-up:
repetitions:
raw timings:
retired guest instruction count:
compile/promote/fallback counters:
correctness check:
```

Publish raw observations and summary statistics. Avoid one-decimal precision when run-to-run variance is larger.

## Performance non-claims

- A register loop does not predict Linux boot speed.
- Interpreter MIPS cannot be compared directly with hardware backend wall time without a common workload and accounting model.
- “One native instruction per guest instruction” is path- and operation-specific.
- `target-cpu=native` results may not run on another host.
- A feature-rich build and an instrumented/debug build are not neutral baselines.
- JIT speedup without native coverage/fallback data can conceal that only the easiest portion executed natively.
