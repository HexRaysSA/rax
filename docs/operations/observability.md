[← Documentation home](../../README.md)

# Observability and debugging

The software interpreter is the observability path. It owns instruction fetch, decode, execution, state commit, exception delivery, and VM polling, so tracing, single-step debugging, instruction-count profiling, and instruction-count checkpoints can attach to the actual software execution loop.

KVM and HVF execute guest instructions in hardware between exits. They are useful for speed and reference comparisons, but they do not become per-instruction software tracers merely because the binary was built with observability features.

## User-mode process observability

`rax-user` uses a separate process loop. `--strace` logs guest syscall names,
arguments, results, and TIDs without the machine `trace` feature:

```sh
./target/release/rax-user --strace tests/fixtures/user/linux/bin/aarch64/hello
```

For Darwin (Mach-O) guests, three options add detail to `--strace` and
imply it:

| Option | Effect |
|---|---|
| `--strace-mach-msg[=LIMIT]` | Dump each Mach message sent and received: the header (with the kernel object and MIG routine a request goes to, or the kernel notification or MIG reply a received message is), the decoded descriptors, and a hex dump of at most `LIMIT` bytes (default `4K`) of the inline message, of each out-of-line region or port array, and of the auxiliary data. A request is shown as the sender laid it out, before copy-in; a received message as the receiver gets it, after copy-out, trailer included. `LIMIT` 0 keeps the headers and descriptors only. |
| `--strace-pc` | Show the caller's PC on each traced call: `rip=` on x86-64, `pc=` on arm64, the address after the trap instruction. |
| `--strace-stack[=DEPTH]` | Follow each traced call with a frame-pointer backtrace of at most `DEPTH` frames (default 16): the PC, the system-call stub's return address, then the frame records, each named by the mapping holding it (an image path or `[shared region]`). |

```sh
./target/release/rax-user --strace-mach-msg --strace-stack=8 /bin/echo hello
```

A message's dump lines come before the `mach_msg2_trap` line of the call
that sent or received it; the backtrace follows that line, marked ` > `.
The backtrace is captured when the call is entered. Slides are zero, so
its addresses are the images' and shared cache's unslid addresses.

`--trace FILE` writes one line per executed guest instruction for every
user-mode CPU adapter (x86-64, i386, AArch64, RV64, and AArch32), without the
machine `trace` feature:

```sh
./target/release/rax-user --trace hello.trace tests/fixtures/user/linux/bin/x86_64/hello
```

Each line has the guest instruction address, the executing ISA, and the
instruction bytes fetched through the guest address space. Tracing runs the
guest one precise instruction at a time, so native-region promotion cannot
drop records. A forked guest child inherits the file description and appends
to the same trace. This is separate from the machine instruction trace below:
it is part of `rax::user`, not `observability::trace`.

Guest `ptrace` supports linked parent/child and descendant processes, memory
and register access, syscall stops/editing, job-control and process events,
and seccomp inspection. Single-step is implemented for x86-64 and AArch64;
block-step is x86-64 only. RISC-V stepping and i386 ptrace calls are refused.
This is the emulated Linux syscall interface, with the reach and regset limits
in [Process tracing and seccomp](../architecture/user-mode/tracing.md); it is separate from
the machine GDB RSP server. `rax-user` has no `--gdb`, machine profiler, or
`.rxc` checkpoint CLI options.

## Build the required features

```sh
cargo build --release --no-default-features --features all-guests,all-personalities,trace,debug,profiling,smir-jit
```

Feature requirements:

| Facility | Cargo feature | Runtime option |
|---|---|---|
| Machine instruction trace | `trace` | `--trace <FILE>` on `rax` |
| User-mode instruction trace | none | `--trace <FILE>` on `rax-user` |
| GDB RSP server | `debug` | `--gdb <PORT>` |
| Wait before execution | `debug` | `--wait-gdb` with `--gdb` |
| GDB packet logging | `debug` | `--gdb-trace` with `--gdb` |
| Instruction profiler | `profiling` | `--profile` |
| JSON profile output | `profiling` | `--profile-output <FILE>` |
| Periodic live profile | `profiling` | `--profile-interval <N>` |

An option parsing successfully is not enough; use a build that includes the
feature and the software backend for the machine instruction-level facilities.
The `rax-user` instruction trace has no feature requirement.

## Host console

On an interactive TTY, the serial console enters raw mode and uses a `Ctrl-A` command prefix. The documented controls include:

- `Ctrl-A h` — display the current command help;
- `Ctrl-A x` — request machine exit;
- `Ctrl-A s` — write a whole-machine checkpoint through the configured snapshot output path.

Use the runtime help rather than assuming the command set is frozen. The terminal guard should restore termios on normal exit, panic, and handled signal paths. If a crash leaves the terminal unusable, `stty sane` is the ordinary recovery command.

Redirected/non-TTY input does not necessarily use the same raw-mode multiplexer behavior.

## Instruction trace

Build and run:

```sh
cargo build --release --no-default-features --features all-guests,all-personalities,trace

./target/release/rax \
    --arch x86-64 \
    --backend emulator \
    --kernel linux/vmlinux \
    --initrd guests/initrd/initrd.cpio.gz \
    --trace boot.trace
```

The x86 trace format is intended to be comparable with Intel SDE-style instruction traces and can contain:

- retired instruction address and disassembly;
- changed registers/flags;
- memory reads/writes where emitted;
- vector-state changes where emitted.

A trace is not automatically complete for every architectural component. Before diffing against another tool, normalize:

- address-space relocation;
- undefined flags;
- timestamp or counter fields;
- instruction spelling;
- vector-state formatting;
- exceptions and asynchronous events;
- guest input and device timing.

### Trace scope

Use `--backend emulator`. KVM and HVF do not send every instruction through the interpreter’s trace hook. If the JIT promotes a region, trace semantics depend on whether the native path emits equivalent events or falls back; for a canonical instruction-by-instruction trace, disable the JIT:

```sh
RAX_NO_JIT=1 ./target/release/rax ... --trace boot.trace
```

### Trace minimization workflow

1. Reproduce with fixed guest image/configuration.
2. Disable JIT and optional devices unless implicated.
3. Capture the smallest prefix around the first divergence.
4. Record initial register/memory state.
5. Reduce to a standalone instruction or short sequence.
6. Add a differential regression rather than relying only on a boot trace.

## GDB Remote Serial Protocol

Start the server and wait before guest execution:

```sh
cargo build --release --no-default-features --features all-guests,all-personalities,debug

./target/release/rax \
    --arch x86-64 \
    --backend emulator \
    --kernel linux/vmlinux \
    --initrd guests/initrd/initrd.cpio.gz \
    --gdb 1234 \
    --wait-gdb
```

Connect a GDB-compatible client to `localhost:1234`. The software x86 adapter
exposes each configured CPU as a thread (`CPU 0` is thread 1). Use `info threads`,
`thread 2` and `set scheduler-locking step` to inspect and step an AP while its
peers remain parked. The amd64 core bank includes integer and exact x87 state.
Breakpoints apply to all CPUs and stop replies identify the CPU that stopped.

Software x86 memory packets use the selected CPU's virtual address space. Use
`Qqemu.PhyMemMode:1` for explicit physical RAM inspection and `:0` to return to
virtual mode. Writes preflight the entire packet and invalidate peer caches.
Software x86 whole-VM checkpoint import retains the current GDB session and
rebinds its CPU controls before publication. Destroying the VMM closes its active
connection and listener. Native session binding and native backend debug entry
remain independently unqualified. See the
[software SMP debugger qualification](../development/software-smp-debugger/README.md)
for packet/state boundaries and validation.

### IDA Pro

Configure an appropriate remote GDB debugger in IDA and connect to the RSP port. The debugger’s processor/bitness and loaded symbols must match the guest. For a Linux kernel, load the same `vmlinux` used by `rax`; a compressed `bzImage` is not a symbol-rich substitute.

Useful practices:

- disable ASLR with the controlled kernel command line where appropriate;
- keep the guest image and symbols from the same build;
- use `--wait-gdb` for breakpoints at the first instruction;
- distinguish physical addresses, guest virtual addresses, and host addresses;
- expect architecture-specific register packet layouts.

### Packet logging

```sh
RUST_LOG=rax_vm::debug::gdb=trace \
./target/release/rax ... --gdb 1234 --gdb-trace
```

Packet logs can be large and may contain guest memory/register data. Treat them as potentially sensitive artifacts.

## Profiling

```sh
cargo build --release --no-default-features --features all-guests,all-personalities,profiling

./target/release/rax \
    --backend emulator \
    --kernel linux/vmlinux \
    --profile \
    --profile-output profile.json \
    --profile-interval 10000000
```

The profiler counts instructions/mnemonics observed by the software path and can emit a hot-instruction summary plus JSON output. The default live interval is documented as 10 million instructions; `0` disables periodic live reports while retaining final output where supported.

Profiler counts should be interpreted as software-path retirement counts. They are not hardware performance-counter events, cycles, or an exact KVM/HVF instruction count.

In a `profiling` build, an interrupt ends the run and keeps the profile:

- The first `SIGINT` restores the terminal, writes the JSON file, prints the
  summary and exits with code 0. The file is also written when the reader of the
  messages has ended or stalled, as in `rax --profile ... 2>&1 | tee log`.
- Each vCPU thread adds its samples to the profile in batches of 256. The
  per-instruction list can therefore miss up to 255 recent samples per thread,
  which the total still counts.
- Further interrupts within one second count as the same request. A later one
  ends the process as an uncaught `SIGINT`, even if the export has not finished.
- While the console is in raw mode, `Ctrl-C` is a guest key. Stop the run with
  `Ctrl-A x`, or send the signal from another terminal with `kill -INT <PID>`.

### Profiling with the JIT

A JIT can change where execution is accounted. For interpreter workload characterization, set `RAX_NO_JIT=1`. For JIT behavior, report both:

- guest instructions represented by promoted regions;
- native/fallback/promotion counters exposed by the path;
- time spent compiling;
- cache hits and invalidations where available.

Do not compare interpreter mnemonic counts with hardware backend wall time as though they measure the same layer.

## Logging

`rax` uses Rust logging filters through `RUST_LOG`. Examples:

```sh
RUST_LOG=info ./target/release/rax ...
RUST_LOG=debug ./target/release/rax ...
RUST_LOG=rax_vm::debug::gdb=trace ./target/release/rax ... --gdb 1234
```

A module filter names the crate that defines the module, such as `rax_vm` or
`rax_devices`, not its `rax::` import path. `RUST_LOG=rax=debug` covers every
engine crate, because filters match target prefixes.

Prefer module-specific filters for noisy subsystems. A bug report should include the filter used because debug logging can materially change timing.

## Checkpoints during diagnosis

Use `Ctrl-A s`, `SIGUSR1`, `--snapshot-interval`, or `--snapshot-at` to capture a reproducible state near a failure. Whole-machine restore is documented in [Checkpoints](checkpoints.md).

A checkpoint is particularly useful when:

- the failure occurs after a long boot;
- the next instruction is deterministic;
- device queues and RAM must be preserved;
- a developer needs the same state without the original guest image.

It is less useful when the failure depends on nondeterministic host input or an unsupported snapshot/device configuration.

## Backend capability matrix

| Facility | Software emulator | KVM | HVF |
|---|---:|---:|---:|
| Per-instruction decode/execute trace | yes | no | no |
| Software single-step through every guest instruction | yes | backend/debug dependent, not equivalent | backend/debug dependent, not equivalent |
| GDB RSP through the software vCPU adapter | intended path | not the same path | not the same path |
| Per-mnemonic software profiler | yes | no equivalent | no equivalent |
| Instruction-count snapshot triggers | software path | not equivalent | not equivalent |
| Whole-machine state save/restore | configuration/device dependent | configuration/device dependent | configuration/device dependent |
| External hardware-reference testing | not itself | yes, selected x86 tests | not the principal oracle described |

## Security and operational caution

The GDB server, trace files, profile output, logs, and checkpoints expose guest state. Bind the debugger only where intended, avoid untrusted networks, and handle artifacts as potentially sensitive. The repository does not currently present a hardened remote-debug security boundary.
