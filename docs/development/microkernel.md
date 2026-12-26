[← Documentation home](../../README.md)

# Microkernel test harness

`guests/microkernel/` is a freestanding integration workload used to exercise CPU, loader, memory, UART, and runtime behavior without depending on a full Linux guest. It is built for multiple architectures from one codebase and emits machine-readable pass/checksum markers.

## What it contains

The workload includes:

- freestanding startup and linker configuration;
- a small allocator;
- deterministic N-body computation;
- instruction and runtime coverage selected for each architecture;
- serial output;
- a final `RAX-MK: RESULT PASS` marker;
- a deterministic N-body checksum compared across architectures.

The checksum catches broad arithmetic/state divergence across complete executions. It does not isolate which instruction caused a mismatch and it cannot cover instructions the workload never executes.

## Build targets

The Makefile builds bare-metal images for:

- x86-64;
- AArch64;
- ARMv6 (`smdk6410`);
- ARMv5TEJ (ARM926EJ-S on Versatile/PB and Integrator/CP).

Both ARM926 boots use `microkernel-armv5tej.bin`. The startup code reads the
machine ID from R1 and selects UART0 at `0x101f_1000` for Versatile/PB or
`0x1600_0000` for Integrator/CP. `make run` builds missing images and requires
all five boots to exit successfully and report the same checksum. The Cargo test
has the same requirement, but it prints `SKIP` and passes when an image is
missing. Build the images first and set `MICROKERNEL_REQUIRE=1` to make a
missing image a failure.

It also builds a hosted x86-64 Linux form for optional Intel SDE comparison.

```sh
cd guests/microkernel
make
```

The freestanding Rust build requires a nightly toolchain with `rust-src` because it builds core/runtime components for custom targets. An appropriate `objcopy` is needed to produce the final image forms.

The x86-64 image retains `x86_64-unknown-none`'s soft-float code-generation
baseline. Its SSE/AVX/AVX2/AVX-512 instruction probes use explicit inline
assembly with memory operands and declared vector scratch registers. Do not
enable SSE-implying `#[target_feature]` attributes on these functions: current
nightly rejects that combination with `x86_softfloat_sse`. The explicit probes
still execute unconditionally, so their test guest must provide the named ISA
features. The loader enters the kernel with only CR4.PAE set, and vector
instructions raise #UD in that state. `early_init` therefore sets CR4.OSFXSR,
CR4.OSXMMEXCPT and CR4.OSXSAVE and enables the x87, SSE, AVX and AVX-512
components in XCR0 (`0xE7`) before the tests. The scalar comparison code continues
to use the target's software arithmetic. See the [archived Rust compiler and
inline-assembly references](microkernel-references/README.md) for provenance and
the captured compilation regression.

## Run all architectures

```sh
cd guests/microkernel
make run
```

The run target launches the architecture images through the configured `rax` binary, checks for the final pass marker, extracts the N-body checksum, and requires the expected cross-architecture agreement.

A successful run establishes that the specific binaries completed through their selected machine paths. It does not establish external-oracle agreement.

## AArch64 parallel SMP workload

From the repository root on a Unix host with Python 3, nightly Rust with
`rust-src` and LLVM objcopy, run

```sh
cargo build --locked --release --no-default-features \
  --features all-guests,all-personalities,smir-jit --bin rax
./guests/microkernel/build.sh smp
python3 guests/microkernel/run-smp.py --cpus 1 2 3 4 8 --repeat 3
```

The separate `microkernel-smp.bin` uses the AArch64 soft-float target and
128 MiB RAX virtual board. The standard `all` and N-body tests are unchanged.
CPU 0 starts consecutive flat affinities with PSCI CPU_ON64 until the first
invalid affinity. The runner checks the actual count against the request.

Each vCPU cooperatively schedules thread IDs congruent to its index modulo
the CPU count. All 1,024 threads retain their own stacks (16 KiB each, 16 MiB
total in the unused heap). Each runs 16 times, yielding through an integer
register and stack switch. Each turn reads the preceding thread's previous
output from a double buffer, performs 32 mixing steps and increments a
private and a shared atomic counter. The initial peer input is zero.
An acquire/release barrier uses exclusive loads and WFE to wait for peers.
This exercises monitor wakeups, shared memory and scheduling under contention.
It does not test preemption, migration, FP context or Linux threads.

The guest checks all progress counters, 16,384 shared updates and a fixed
64-bit checksum. The host independently recomputes the ring in serial,
requires exactly the expected start and completion records, and rejects
failures, panics, timeouts and nonzero exits. For four CPUs expect

```text
SMP START cpus=4 threads=1024 rounds=16
SMP DONE updates=16384 checksum=03b45a11f3eb2f9e
```

The runner uses the emulator with wall time and sets `RAX_NO_JIT=1`.
`--allow-jit` removes the switch and does not establish native coverage.
Select a binary with `--rax` or `RAX_BIN`, a single mode with
`--modes parallel` or `--modes deterministic`, and the per-boot timeout
in seconds with `--timeout` (default 120). Each configuration runs one
checked warm-up and then the requested number of fresh VM processes.
Progress goes to stderr. JSON lines on stdout include all measured elapsed
times in seconds, the median, updates per median second and median host CPU
usage (child user plus system CPU seconds divided by elapsed seconds).
Measurements include startup and shutdown. Host CPU usage includes support
threads and can exceed one.

For a high CPU count stress run, use
`python3 guests/microkernel/run-smp.py --modes parallel --cpus 16 32 64 128 255 --repeat 1`.
The CLI accepts up to 255 vCPUs. At that setting RAX needs 255 host workers
plus coordinator and support threads. The image still runs 1,024 guest threads.

Compare parallel runs with at least two vCPUs to measure scaling. One vCPU
always uses the execution coordinator. With the wall clock that the runner
selects, deterministic AArch64 submits up to 1,000 instructions per retirement
call. Parallel workers submit up to 32,768 by default and can batch device
synchronization. Timing differences between
these paths include both scheduling and batching effects. See
`crates/vm/src/runtime/{coordinator,parallel}.rs` and
`crates/backend/emulator/src/arm/aarch64/vcpu.rs`.

## Intel SDE comparison

```sh
cd guests/microkernel
make test-sde
```

This executes the hosted x86-64 workload under Intel SDE when `sde64` is on `PATH` or `SDE_PATH` names its directory. The hosted build runs only the common tests and the N-body computation. It contains none of the x86-64 instruction probes, so SDE does not check them. Compare the N-body checksum and the common test results, not raw full traces: the hosted build and the bare-metal image have different startup and device environments.

## Environment variables

| Variable | Purpose |
|---|---|
| `RAX_BIN` | Path to the `rax` executable used by run targets. If it is unset, `make run` builds `rax`. |
| `FORCE_BUILD` | `FORCE_BUILD=1` makes `make run` rebuild the four guest images even if they exist |
| `MICROKERNEL_REQUIRE` | If it is set, the Cargo test fails instead of skipping when a guest image is missing |
| `MEM` | Guest RAM for each launch. The default is 128 MiB. ARM926 supports 128 through 256 MiB. |
| `OBJCOPY` | Override the object-copy tool |
| `SDE_PATH` | Directory that contains `sde64`, for the optional hosted comparison |

Consult the current Makefile before relying on defaults; these are build-script controls, not the main runtime API.

## Relationship to Cargo integration tests

The root Cargo target `microkernel_multiarch` wraps the multi-architecture machine validation in the test suite. Running the Makefile directly is useful for iterative diagnosis and leaves the console/artifacts visible. Running the Cargo target integrates it with the repository’s explicit test map.

## Failure triage

### Build failure

Check:

- nightly toolchain availability;
- `rust-src` component;
- custom target JSON/linker inputs;
- `objcopy` selection;
- stale target artifacts;
- whether the configured `rax` binary is current.

### No pass marker

Capture the full serial log and determine the last named phase. The cause may be instruction semantics, machine loading, UART, exception handling, allocator state, or a hang.

### Checksum mismatch

Record all architecture checksums, exact binaries, compiler versions, and optimization level. Re-run the architecture individually with tracing or a reduced deterministic iteration count. A checksum mismatch is high-value evidence but not yet a minimized instruction case.

### One architecture skips

A run that omits one image is not a multi-architecture pass. The harness should fail or print an explicit non-success state rather than silently comparing the remaining outputs.

## Extending the workload

When adding coverage:

- keep the computation deterministic;
- avoid depending on unsupported allocation or runtime services;
- emit a phase marker before difficult blocks;
- preserve a simple final pass marker;
- ensure every architecture executes semantically equivalent work;
- separate architecture-specific probes from the cross-architecture checksum;
- add external differential or unit tests for any newly exposed instruction bug.

The microkernel is a system integration layer. It complements, rather than replaces, instruction-level differential testing.
