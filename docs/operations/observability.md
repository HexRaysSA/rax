[← Documentation home](../../README.md)

# Observability and debugging

The software interpreter is the observability path. It owns instruction fetch, decode, execution, state commit, exception delivery, and VM polling, so instruction-level tools can attach to the actual software execution loop. Instruction-count checkpoints work for all software machines. Tracing and profiling record only x86-64 guests, and single-step debugging works only for x86-64 and Hexagon guests. The [capability matrix](#backend-capability-matrix) lists each facility by backend.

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

### Execution recordings

`--record FILE` stores the executed instructions of a program (`rax-user`) or of
a machine (`rax`) in a compact, indexed `.rxt` file, whose
[format](../specifications/rxt/README.md) is still a draft: a later version of
RAX may reject the files of this one. It needs no Cargo feature. `rax-user`
records the same programs as `--trace`, and `rax` records
[machines with software CPUs](#recordings-of-machines).

```sh
./target/release/rax-user --record hello.rxt tests/fixtures/user/linux/bin/x86_64/hello
./target/release/rax --backend emulator --arch aarch64 --kernel Image --record boot.rxt
```

At the end, two lines on standard error describe the recording. The first tells
how many instructions the file has, how many were left out, and why the recording
ended. The second tells the size of the file, how long the run took, how long
threads were busy with encoding, and how long the guest had to wait for them. Both
times are sums over all threads and processes, so they can exceed the time of the
run. The output and the exit status of the guest stay the same.

| Option | Effect |
|---|---|
| `--record-profile PROFILE` | `standard` (default) stores the order of execution, the bytes of each instruction, registers, and memory accesses with their contents. `full` adds vector registers and checkpoints, see [registers and memory](#registers-and-memory-in-recordings). `instructions` leaves out registers and memory, and `coverage` also the bytes. |
| `--record-with FEATURE`, `--record-without FEATURE` | Add something to the profile or leave it out: `bytes`, `registers`, `vectors` (with the other registers), `memory`, or `checkpoints` (with `memory`). Several features are separated by commas. |
| `--record-checkpoint COUNT` | Store all registers again after `COUNT` instructions instead of 262144. `COUNT` is from 1024 to 16777215. With checkpoints, compare and store the whole memory at the same time, see [below](#registers-and-memory-in-recordings). |
| `--record-start ADDRESS`, `--record-start-offset OFFSET` | Begin at this instruction, which belongs to the recording. |
| `--record-start-after COUNT` | Begin after `COUNT` instructions. A start address applies from then on. |
| `--record-end ADDRESS`, `--record-end-offset OFFSET` | Stop before this instruction. If it is also the start, stop when the program reaches it again. |
| `--record-limit COUNT` | Stop after `COUNT` recorded instructions. Those that fault are in the file but do not count. |
| `--record-range START:END` | Record only instructions from `START` up to `END`, which is not included. `+START:+END` are offsets. Several ranges form a union. |
| `--record-base ADDRESS` | Address to which offsets refer. The default is the start of the program's image. A machine needs this option or `--record-module` for offsets. |
| `--record-module MODULE` | For `rax-user`, the library or other module to which offsets refer: the name of its file, or its path in the guest if several modules have that name. While it is not loaded, offsets match nothing. If it never was, the first line at the end says so. For `rax`, see [recordings of machines](#recordings-of-machines). |
| `--record-thread ID`, `--record-process ID` | Record only these threads or processes (`rax-user`). |
| `--record-cpu ID` | Record only these virtual CPUs, counted from 0 (`rax`). |
| `--record-repeat` | Record again whenever execution returns to the start address. The end address and `--record-limit` then end only the current one of these recordings, and each of them counts from 0. |
| `--record-max-windows COUNT` | Stop after `COUNT` of these recordings. |
| `--record-max-size SIZE` | Stop before the file would exceed `SIZE` bytes, at least `64K`. The suffixes `K`, `M`, `G` and `T` stand for powers of 1024. The recording ends with the last chunk that has room, so up to a chunk of each CPU or thread that ran before this moment is missing as well. |
| `--record-compression LEVEL` | `fast`, `balanced` (default) or `archive`. |

The first condition that applies ends the recording, and the guest goes on at
full speed. A start that the guest never reaches gives a valid file without
instructions.

- **Interrupted recordings.** When RAX is killed, the file keeps what had been
  written until then and shows that the end is missing. Instructions are written
  in chunks of 262,144, and the last few chunks can be lost. The file needs no
  repair: readers use everything up to the first incomplete page. It can also be
  read while it grows.
- **Checking a file.** `rax-recording info FILE` shows what a recording contains,
  how each process, thread or CPU ended, and what takes the space. It counts the
  windows and everything that happened between instructions, such as gaps, calls
  and exceptions, and tells how many instructions faulted.
  `rax-recording verify FILE` checks every digest and restores every
  instruction. If the file has every change of the memory, the command also checks
  that each load finds what was there before. It exits with 1 if the file is
  damaged or contradicts itself, and with 0 if the
  recording is intact but its end is missing, which both commands report as
  `complete: no`. `rax-recording modules FILE` lists the programs and libraries
  that were loaded. The commands read the whole file into memory.
- **Speed.** Recorded instructions run one at a time, and hot code among them is
  not translated. Expect a few million instructions per second. While a recording
  waits for its start, or execution is outside of its ranges, the guest runs at
  about its usual speed. These cases are as slow as recorded instructions: a
  trace (`--trace`, `--mem-trace`) that is active as well, a machine with
  `--clock-mode retired`, the GSC board while it waits for an address, and a wait
  for the start while several processes, or CPUs or threads that run at the same
  time, could reach it. Ranges avoid the last one. Registers and memory accesses
  take additional time; `--record-profile instructions` does without them. See the
  [measurements](../specifications/rxt/README.md#measurements).

For programs:

- **Threads.** With `--threading-mode auto`, threads take turns while they are
  recorded, so that the file has the exact order of all instructions. A notice
  says so. With `parallel`, threads run at the same time and the file has the
  order within each thread.
- **Processes.** A forked child continues the recording in the same file. The
  conditions apply to all processes together: any of them can reach the start,
  and a limit counts the instructions of all of them.
- **Other programs.** The recording goes on after `execve`. It ends when a
  program for another architecture would have to be recorded, and names that
  architecture.
- **Modules and mappings.** The file tells for each instruction which program and
  libraries were loaded and what was mapped where, with the build ID, UUID or PE
  debug identity and the SHA-256 of image files up to 256 MiB. This makes addresses
  comparable between runs that load at other addresses. A Linux library that is
  only read into memory, instead of being mapped from its file, is not recognised.
- **Calls, signals and ends.** The file has the system calls that follow recorded
  instructions, with their names, arguments and results, the signals and exceptions
  that interrupt threads, and when threads and processes begin and end. With memory
  accesses, it also has the data that calls write into the memory of the program.
- **Built-in Windows libraries.** A call of a function that RAX provides itself is
  one instruction with the outcome "faulted" at the address of the function. RAX
  then carries out the function, whose own instructions do not exist. The file has
  its name, arguments and result.

#### Registers and memory in recordings

With `--record-profile standard`, which is the default, or `full`, a recording also
tells what each instruction changed and which memory it used, so that a reader can
restore the state of any moment. What a CPU cannot report is missing from the file.
A notice says so at the start, and `rax-recording info` lists what the file
contains. If a feature is requested with `--record-with` and is not available,
nothing runs.

| Guest | Registers | Vector registers (`full`) | Memory accesses |
|---|---|---|---|
| x86-64 and i386 programs | general, flags, FS and GS base | YMM0 to YMM15 | yes |
| AArch64 programs | X0 to X30, SP, PSTATE, TPIDR_EL0 | V0 to V31 | yes |
| RV64 programs | X1 to X31, FCSR | F0 to F31 | yes |
| ARM and Thumb programs | R0 to R14, CPSR | D0 to D31 | yes |
| Machines, except for those below | as for programs | as for programs | yes |
| The GSC board | as for programs | as for programs | no |
| Cortex-M and Hexagon machines | no | no | no |

The registers of the vector extension of RISC-V and those that AVX-512 and SVE add
are not in the file. The memory that their instructions use is.

- **Changes by the system.** When threads take turns, the file also has the memory
  that system calls, signals and program loaders change. In a machine whose CPUs
  take turns, these are the changes by devices, exceptions and a debugger, and the
  status bits in translation tables. For a change of more than 64 KiB, `standard`
  only has its place, and `full` has the contents too.
- **Checkpoints.** `full` stores the whole memory once, at the start of each
  recorded part: the pages that a program has used so far, and of files also those
  that it uses later, or the RAM of a machine. A reader then knows memory that no
  recorded instruction has used. Equal pages are stored once. For a machine, the
  file also has the system registers of each CPU at this place. A checkpoint needs
  threads or CPUs that take turns. With `--record-checkpoint COUNT`, it is repeated
  after `COUNT` instructions, which `rax-recording verify` compares with everything
  that the recording has told in the meantime. This also makes the memory known again
  soon after a gap. Each repetition reads all of the memory, which takes about as long
  as copying and hashing it.
- **What stays unknown.** Without a checkpoint, memory that nothing has used since
  the start of the recording is unknown, not zero, except for memory that a program
  gets from the system later or has never used. Everything is unknown after a gap,
  until something uses it again. The contents of shared mappings can change without
  the recorded program. With `--threading-mode parallel`, threads and CPUs do not see
  what the others write, so only the accesses themselves are known.
- **The resume flag** of x86 is always clear in the file. It belongs to the
  delivery of exceptions, and programs cannot read it.
- **Sensitive data.** Such a file contains data of the program, for example keys
  and passwords that it uses. With a checkpoint, it has the whole memory of the
  guest.

#### Recordings of machines

`rax --record FILE` works with `--backend emulator`. KVM and HVF are rejected
before the machine starts, because hardware virtualization does not tell which
instructions the guest executes.

- **CPUs.** With `--threading-mode auto`, several CPUs take turns while they are
  recorded, so that the file has the exact order of all instructions. A notice
  says so. With `parallel`, the CPUs run at the same time and the file has the
  order within each CPU.
- **Addresses** are virtual, for x86 linear. A machine recording names CPUs, not
  the processes of the guest's operating system. It has the privilege and the
  translation tables of each instruction. The tables tell apart what runs at the
  same address, but they are not a process: the guest can share them, or use their
  memory again for another process. Code that changes at an address is stored in
  each of its versions. With memory accesses, the file also tells where each page
  that they use is in physical memory, and each page with instructions that ran. A
  reader can thus restore memory that the guest reaches through several addresses,
  and find what has written code. The file has one place for 4 KiB. An
  ARMv5 guest can put the four tiny pages in them into different places. Then the
  file only has the accesses, and a store there makes all memory unknown.
- **Naming the kernel.** `--record-module FILE` takes an ELF, PE or Mach-O file on
  the host, such as `vmlinux`, that the guest has in its memory. The recording then
  has its name, build ID or UUID, SHA-256 and place, and offsets refer to it. The
  place is the address in the file. If the guest moves the image, add
  `--record-base` with the actual address of its first byte. RAX does not check
  that the guest has this file, and does not know of other images. The option is
  not useful for a kernel that moves itself while the recording runs.
- **Exceptions.** An instruction that faults is in the file and is marked. The
  file tells where a CPU took an exception or interrupt, with its number, syndrome
  and return address, and where it returned from one. The
  [format](../specifications/rxt/README.md#system-events) lists the numbers.
  Recordings of Hexagon machines do not have this.
- **CPUs that start and stop.** The file tells when the guest starts, stops or
  resets a CPU, and where a checkpoint of the machine (`.rxc`) was written.
  `rax-recording info` shows `start: snapshot` if the machine was restored from one.
- **Counting.** The file has an instruction whenever RAX counts one. An x86
  string instruction that accesses a port can appear once for each part that a
  device answers. RISC-V `ECALL` and `EBREAK` are in the file, although the
  counter of retired instructions does not include them. The number of
  instructions that were left out does not include them either. For Hexagon, a
  packet counts as one instruction.
- **Time.** With the default clock the guest sees that it runs more slowly, so
  timers fire after fewer instructions than usual. With `--clock-mode retired`
  time depends only on the instructions, and a recording with one CPU or with
  CPUs that take turns does not change the course of the guest.
- **Quitting** with `Ctrl-A x` completes the file and marks it as cancelled. So
  does `SIGINT`, for example from `timeout -s INT 60 rax ...`, after which the
  process ends with that signal. A second one, at least a second later, ends the
  process at once. While the console is in raw mode, `Ctrl-C` is a guest key.
  Other signals such as `SIGTERM` leave the file interrupted.

### Process tracing and debugging

Guest `ptrace` works between a process and its ancestors and descendants. It
supports memory and register access, syscall stops/editing, job-control and
process events, and seccomp inspection. i386 and 32-bit Arm programs can make `ptrace` calls
too. Single-step is refused with `EIO` only for RV64. Block-step works for
x86-64 and i386 tracees.
This is the emulated Linux syscall interface, with the reach and regset limits
in [Process tracing and seccomp](../architecture/user-mode/tracing.md); it is separate from
the GDB servers.

`rax-user --gdb PORT` starts its own GDB server on `127.0.0.1` and pauses the
program at its entry. It needs no Cargo feature. `rax-user` has no machine
profiler or `.rxc` checkpoint options.

## Build the required features

```sh
cargo build --release --no-default-features --features all-guests,all-personalities,trace,debug,profiling,smir-jit
```

Feature requirements:

| Facility | Cargo feature | Runtime option |
|---|---|---|
| Machine instruction trace | `trace` | `--trace <FILE>` on `rax` |
| User-mode instruction trace | none | `--trace <FILE>` on `rax-user` |
| Execution recording | none | `--record <FILE>` on `rax` and `rax-user` |
| Machine GDB RSP server | `debug` | `--gdb <PORT>` on `rax` |
| User-mode GDB RSP server | none | `--gdb <PORT>` on `rax-user` |
| Wait before execution | `debug` | `--wait-gdb` with `--gdb` |
| GDB packet logging | `debug` | `--gdb-trace` with `--gdb` |
| Instruction profiler | `profiling` | `--profile` |
| JSON profile output | `profiling` | `--profile-output <FILE>` |
| Periodic live profile | `profiling` | `--profile-interval <N>` |

`--trace` and `--profile` record only x86-64 guests on the software backend. In
a build with the features, other guests and backends accept the options but
record no instructions. For a program of another architecture, use the
`rax-user` instruction trace, which works for every guest.

## Host console

On an interactive TTY, the serial console enters raw mode and uses a `Ctrl-A` command prefix. The documented controls include:

- `Ctrl-A h` — display the current command help;
- `Ctrl-A x` — request machine exit;
- `Ctrl-A s` — write a whole-machine checkpoint through the configured snapshot output path.

Use the runtime help rather than assuming the command set is frozen. The terminal guard should restore termios on normal exit, panic, and handled signal paths. If a crash leaves the terminal unusable, `stty sane` is the ordinary recovery command.

Redirected input skips raw mode, but the `Ctrl-A` commands still apply. In piped data, the byte `0x01` followed by `s`, `x`, `h` or `?` runs a host command. Send `0x01` twice to pass one to the guest.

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

The x86 trace format is intended to be comparable with Intel SDE-style instruction traces. The record of each instruction contains:

- the instruction address and the instruction bytes in hexadecimal, without disassembly;
- the changed values of RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI and RFLAGS;
- the changed registers of XMM0 to XMM15, one per line.

Changes of R8 to R15, memory accesses, upper YMM and ZMM state and opmasks are not
written. When vCPUs run on their own host threads, each line begins with
`[vcpu=N] `. Each thread writes its lines in blocks of about 16 KiB, so the lines
of different vCPUs are not in the order of execution. Before diffing against
another tool, normalize:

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

The profiler counts the instructions and mnemonics that the x86-64 software interpreter executes. Reports for other guests and backends contain no instruction counts. It can emit a hot-instruction summary plus JSON output. The default live interval is documented as 10 million instructions; `0` disables periodic live reports while retaining final output where supported.

Profiler counts should be interpreted as software-path retirement counts. They are not hardware performance-counter events, cycles, or an exact KVM/HVF instruction count.

In a `profiling` build, an interrupt ends the run and keeps the profile:

- The first `SIGINT` restores the terminal, writes the JSON file, prints the
  summary and exits with code 0. The file is also written when the reader of the
  messages has ended or stalled, as in `rax --profile ... 2>&1 | tee log`. A
  run with `--record` completes the recording first, and ends with the signal.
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
- native, fallback and promotion counts where the guest has them;
- time spent compiling;
- cache hits and invalidations where available.

For AArch64 and x86 guests, [`RAX_JIT_STATS`](../reference/environment-variables.md#rax_jit_stats) reports these counters. For x86 guests, `RAX_JIT_LOG=1` also prints each promotion and its result.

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
| Per-instruction trace (`--trace`) | x86-64 guests only | no | no |
| Per-mnemonic profiler (`--profile`) | x86-64 guests only | no | no |
| Execution recording (`--record`) | yes; [registers and memory](#registers-and-memory-in-recordings) depend on the guest | no | no |
| GDB attach, stop, continue, registers and memory | yes | yes | yes; the recorded runs are on Intel macOS |
| GDB single-step | x86-64 and Hexagon guests only; Hexagon steps one packet | no | x86-64 guests on Intel macOS only |
| GDB breakpoints | x86-64 and Hexagon guests only | no | no |
| GDB watchpoints | x86-64 and AArch64 guests, reliably only with several vCPUs on parallel threads | no | no |
| Instruction-count snapshot triggers | yes | no | no |
| Whole-machine state save/restore | configuration/device dependent | configuration/device dependent | configuration/device dependent |
| External hardware-reference testing | not itself | yes, selected x86 tests | not the principal oracle described |

The GDB rows describe `rax --gdb`. Where single-step or breakpoints are not
available, GDB receives the error `E01` for `stepi` and for a breakpoint. A
watchpoint request is always accepted, even where no watchpoint can stop the
guest. To debug a single program, use `rax-user --gdb`, which has its own server.

## Security and operational caution

The GDB server, trace files, profile output, logs, and checkpoints expose guest state. Handle them as potentially sensitive.

Both GDB servers listen on `127.0.0.1` only, and no option selects another address. They have no authentication, so any local user can connect. Remote access needs a tunnel: forward the port only to hosts that you trust. The repository does not currently present a hardened remote-debug security boundary.
