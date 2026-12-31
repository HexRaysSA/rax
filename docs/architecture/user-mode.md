[← Documentation home](../../README.md)

# User-mode (process-level) emulation

`rax::user` executes guest programs and their processes without constructing a
machine. It supplies a guest address space, unprivileged CPU adapters, and an
operating-system personality. `rax-user` is the command-line front end: an ELF
program runs under the Linux personality (see
[Linux programs](../getting-started/linux-programs.md) for build and usage), a
Mach-O program under the [Darwin personality](user-mode/darwin.md), and a PE
program under the [Windows personality](user-mode/windows.md).

```text
rax-user -> user::{linux,darwin,windows} -> user::{image,mm,cpu} -> ISA core
```

[Linux](../../crates/user/linux/src/abi/) and [Darwin](../../crates/user/darwin/src/abi/)
define their syscall numbers, error mappings and guest types independently.
[Windows](../../crates/user/windows/src/abi/) defines PE machine selection and
process layouts. Each personality owns its process implementation. The
`rax::user::{linux,darwin,windows}` imports remain available.

The [shared user-mode library](../../crates/user/core/src/lib.rs) supplies
[image parsers](../../crates/user/core/src/image/), clocks, console I/O,
entropy, scheduling and tracing. Linux and Darwin
consult its worker count before retrying a host fork after quiescence.

| Module | Responsibility |
|---|---|
| `user::image::elf` | ELF parsing and acceptance |
| `user::image::macho` | Mach-O and fat-file parsing, slice grading, and XNU load planning |
| `user::image::pe` | PE32/PE32+ parsing and directory validation |
| `user::windows` | Windows loader, ABI, process memory and DLL services |
| `user::mm` | VMAs, page backing, faults, and code invalidation |
| `user::cpu` | Unprivileged execution and architectural exits |
| `user::trace` | Per-instruction trace sink shared by the user-mode CPU adapters |
| `user::recording` | [Execution recording](../operations/observability.md#execution-recordings) of the instructions that the CPU adapters report, through `rax-record` |
| `user::linux` | Linux loading, ABI conversion, syscalls, scheduling, and signals |
| `user::darwin` | macOS loading, `fork`, `execve` and `posix_spawn`, BSD system calls, Mach traps and messages, MIG kernel servers, threads and psynch, kqueues, work queues and workloops, signals |

## Personality modules

Each personality implements the same responsibilities. Paths are relative to
its own `crates/user/{linux,darwin,windows}/src/` directory.

| Responsibility | Linux | Darwin | Windows |
|---|---|---|---|
| ABI definitions | `abi/` | `abi/` | `abi/`, `nt/` |
| CPU and thread state | `arch/` | `arch.rs`, `thread_state/` | `arch/`, `context/` |
| Program loading | `loader.rs`, `exec.rs`, `stack.rs` | `loader.rs`, `exec/`, `stack.rs` | `loader/`, `process/start/` |
| Processes | `process/`, `children/` | `process/`, `fork/` | `process/` |
| Scheduling | `scheduling.rs`, `parallel.rs`, `futex.rs` | `scheduling/`, `parallel.rs`, `psynch/`, `workq/` | `scheduling/`, `sync/` |
| Memory | `memory/`, `syscall/mem.rs` | `memory.rs`, `syscall/mem/`, `syscall/mach/vm.rs` | `memory/`, `heap.rs` |
| Filesystem | `filesystem/`, `procfs/`, `fsnotify/` | `filesystem.rs`, `syscall/bsd/path/` | `filesystem/`, `dll/files/`, `dll/native/file_open/` |
| I/O | `syscall/io.rs`, `aio/`, `uring/`, `net/` | `fd/`, `kevent/`, `syscall/bsd/file/`, `syscall/bsd/socket/` | `dll/files/io.rs`, `dll/native/file_read/`, `objects/pipe.rs` |
| Time | `time/`, `syscall/time.rs` | `mig/clock.rs`, `signal/timer.rs`, `syscall/mach/timer.rs` | `time/`, `objects/timers.rs` |
| Exceptions | `signal/` | `exception.rs`, `signal/` | `seh/` |
| Debugging | `debug.rs`, `ptrace/` | `debug.rs`, `syscall/bsd/ptrace/` | `debug.rs`, `context/debug.rs` |
| Embedding | `embedding.rs` | `embedding.rs` | `embedding/` |
| Unit tests | `tests/` and beside each module | `tests/` and beside each module | `scheduling/tests/` and beside each module |

Shared responsibilities have the same module name in each personality. Other
modules use the terms of the operating system they implement. The imports
`fs`, `sched`, `timers` and `posix_timers` under `rax::user::linux`, `vfs` and
`vm` under `rax::user::darwin`, and `fs` under `rax::user::windows` remain
available as aliases.

## Runtime topics

| Topic | Detailed reference |
|---|---|
| Memory and CPU execution | [Address spaces, shared objects, faults, adapters, and cache invalidation](user-mode/core.md) |
| ABI and loading | [ELF, initial stacks, syscall dispatch, and i386 compatibility](user-mode/linux-abi.md) |
| Processes and scheduling | [Threads, fork/exec/wait, pidfds, futexes, and rseq](user-mode/processes.md) |
| Signals and timers | [Fault conversion, signal frames, forwarding, and timer delivery](user-mode/signals.md) |
| Files and notifications | [Descriptions, metadata, attributes, locks, and inotify](user-mode/files.md) |
| Descriptor I/O | [Event descriptors, epoll, splicing, and Linux AIO](user-mode/io.md) |
| Networking and IPC | [Sockets, netlink, interfaces, System V IPC, and message queues](user-mode/networking-ipc.md) |
| macOS programs | [Darwin personality: exec, fork and spawn, kernel entry, Mach IPC, MIG servers, threads, kqueues, work queues, signals, process information, sockets](user-mode/darwin.md) |
| Windows programs | [Windows personality: PE loading, ABI, process services, DLLs, and exceptions](user-mode/windows.md) |
| Tracing and seccomp | [Tracer links, stops, register sets, stepping, events, and filters](user-mode/tracing.md) |
| Memory-access tracing | [Instruction and memory-access capture, region classification, and `rax-trace-map`](user-mode/memory-trace-map.md) |

## Address spaces

The VMA map defines mappings, permissions, and backing. A radix page table
caches populated frames in an arena that commits host memory on demand.
Shared mappings refer to their host object's pages. Mapping and executable
page changes produce an invalidation log that CPU adapters consume before
resuming guest code.

[Memory details](user-mode/core.md#address-spaces) cover fault classification,
shared extents, memfd seals, memory controls, and process-memory access.

## CPU adapters

| Guest ABI | Privilege | System-call entry |
|---|---|---|
| x86-64 | CPL 3 | `SYSCALL` |
| i386 compatibility | CPL 3, IA-32e compatibility mode | `INT 0x80` |
| AArch64 | EL0t | `SVC` |
| ARM EABI compatibility | AArch32 User mode | `SVC` |
| RV64 | U-mode | `ECALL` |

The Darwin personality uses the x86-64 and AArch64 adapters with XNU's
conventions (`SYSCALL` with a class in `RAX[31:24]`; `SVC #0x80` with the
call in `X16`).

Adapters expose architectural exits to the personality and use the process
address space for memory. AArch64 retains an exclusive reservation across a
pure instruction-budget yield, but clears it on a synchronous exception,
actual guest-thread switch, or successful asynchronous signal entry.
[CPU contracts](user-mode/core.md#cpu-adapters) specify register state,
exception reporting, execute permissions, and host-time counters.

## Linux personality

The behavior reference is the vendored
[Linux 6.19 source](../specifications/linux/kernel-6.19.provenance.md).
Unless a section explicitly describes i386, syscall, signal-frame, thread,
and tracing coverage refers to x86-64, AArch64, and RV64 (`LinuxAbi::ALL`).
The i386 conversion table is a separate, partial ABI.

Linux guest threads can run on separate host threads. Use
[`--threading-mode deterministic`](../getting-started/linux-programs.md)
to schedule them on a single host thread. With host services, as in
`rax-user`, a guest child process is a host process. In the
[closed embedding profile](user-mode/embedding.md) it is a guest process
inside the same emulator.

Files, sockets, and IPC can use host resources, and `--sysroot` is a path
overlay. Host and ABI limits are listed in
[Status and limitations](../reference/status-and-limitations.md#required-user-mode-qualifications).

The [ABI reference](user-mode/linux-abi.md) describes program construction and
syscall conversion. The runtime topics above describe each subsystem's state
and transitions.

An `rax_engine` handle of the C API has no Linux personality. Since ABI 1.9 the C
process API (`rax_process_open_image`) runs Linux programs in the closed profile.
See [Embedding](../embedding.md).

## Darwin personality

The behavior reference is the vendored
[XNU 12377.121.6 source](../specifications/darwin/xnu-12377.121.6.provenance.md).
With host services, programs use the host's macOS libraries or a guest root given
with `--sysroot`. A Linux host needs such a root, made from a Mac, and has no
sockets or system services for the guest
([Linux hosts](user-mode/darwin.md#linux-hosts)). The closed profile uses
supplied files and also runs on Windows and Linux hosts. The
[Darwin reference](user-mode/darwin.md) describes process construction,
`fork`, `execve`, and `posix_spawn`, kernel entry, Mach IPC and the MIG
servers, the shared region, sockets, process information, the emulated
machine, and the current status.

## Evidence

The [validation inventory](../development/testing/user-mode.md) maps each
contract to its unit tests, recorded fixtures, and whole-program comparisons.
Its [interpretation boundary](../development/testing/user-mode.md#interpretation-boundary)
distinguishes decoded output agreement from independent architectural or
whole-system conformance. Test commands and oracle prerequisites are recorded
there rather than embedded in the runtime description.
