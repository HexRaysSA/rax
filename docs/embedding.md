[← Documentation home](../README.md)

# Embedding `rax` through C and C++

The `capi` workspace member builds `librax`, the embeddable interface to the software emulation engine. This page explains how the embedding surface relates to the root VM application. The normative ABI reference remains [`capi/README.md`](../capi/README.md) and the hand-authored header `capi/include/rax.h`.

## Scope

The command-line `rax` application builds complete machines: guest memory, boot loaders, devices, serial console, snapshots, and selected hardware backends. `librax` instead exposes engine-level control for embedding:

- open an architecture/mode engine;
- map arbitrary guest memory;
- load code and data;
- read and write architecture registers;
- run, bound, stop, or step execution where supported;
- inspect stop reasons;
- service I/O and MMIO exits;
- install code, block, interrupt, invalid-instruction, and memory hooks;
- save and restore engine contexts;
- run user-mode (process-level) code with system calls and exceptions returned to the embedder (ABI 1.5);
- execute Windows PE (ABI 1.8), Linux ELF (ABI 1.9), and Darwin Mach-O (ABI 1.10) processes with supplied dependency images, captured console I/O, bounded scheduling, and state inspection;
- decode or analyze an instruction without opening an engine.

It is not automatically the same interface as the root PC/AArch64 virtual machines. Device construction, Linux boot protocols, and all root CLI backend combinations are not implied by the C ABI.

The separate Rust `rax::user::linux` subsystem and `rax-user` binary supply
Linux ELF loading, syscall servicing, processes, signals, sockets, IPC, and
guest ptrace. ABI 1.9 exports its closed embedding profile and bounded
scheduler through `rax_process_*`; host-service CLI behavior is not exported. An engine accepting 32-bit x86 code is a different contract from
`rax-user`'s partial i386 syscall compatibility. `RAX_MODE_USER` supplies only
the CPU half: unprivileged execution with system calls and exceptions returned
to the embedder (see [User-mode execution](#user-mode-execution)). ABI 1.8 separately
exports the Windows personality, extended with closed Linux ELF in ABI 1.9 and Darwin Mach-O in ABI 1.10, through `rax_process_*` and `rax::Process`, using
the closed host-service profile documented below.

## Rust process scheduling boundaries

`LinuxProcess::run_slice(max_turns, &AtomicBool)` and
`DarwinProcess::run_slice(max_turns, &AtomicBool)` provide the same four boundary
kinds as `WindowsProcess::run_slice`: `BudgetExhausted`, `Blocked`, `Cancelled`,
and `Complete(ExitStatus)`. A turn includes thread selection, asynchronous
bookkeeping, and either a user slice or a kernel continuation. It does not
count retired instructions. Zero turns executes no work. A terminal result is
cached; repeated calls cannot repeat process-exit cleanup. The caller owns the
cancellation flag and clears it before resumption.

Bounded calls poll existing waits and return `Blocked` instead of entering the
scheduler's host sleep. They preserve round-robin position, pending syscalls,
ptrace continuations, rseq ownership, and Arm exclusive-monitor switch state.
The existing `run()` still waits on host events and runs until termination.
Host-service handlers can themselves block: these Rust scheduling boundaries
do not establish a hard wall-clock deadline or remove host I/O.

The Linux module provides a closed Rust embedding profile on Windows, macOS,
and Linux. `LinuxConfig::embedded` selects supplied immutable files, captured
console, seeded entropy, virtual process identity, and guest-local threads,
child processes, signals, clocks, timers, futexes, and shared anonymous
mappings. Pipes, epoll and event descriptors, pidfds, `AF_UNIX` sockets, and
System V IPC are also local to the guest. Known calls outside its reviewed
allowlist return `EPERM`; unknown numbers return `ENOSYS`. Host process creation,
network sockets, host file changes, ptrace, external IPC, and notifications are
not admitted by this profile on any host. Sessions with `native_runtime` can
change files in their private workspace.
The legacy Unix host-service profile remains available on Unix hosts and is
explicitly rejected on Windows. Windows ELF startup also rejects missing
placeholder mapping APIs before guest execution; private PE execution retains
its existing fallback.

On Linux, `native_runtime` supplies the installed OpenSSL configuration
at `/etc/ssl/openssl.cnf` and public PEM certificates from the distribution
and local CA stores. The `/usr/lib/ssl` aliases can resolve through those
paths on distributions such as Debian. Certificate links stay within the
selected CA stores. Private-key directories and mixed certificate/key PEM
files are excluded from runtime selection.

The Linux runtime also selects the installed libmagic compiled database from
`/usr/share/misc/magic.mgc`, `/usr/share/file/magic.mgc`, or
`/usr/lib/file/magic.mgc`. Distribution aliases to the library copy resolve
inside the guest. User magic files and local `/etc/magic` rules require explicit
supply.

Darwin also provides a portable closed Rust profile through
`DarwinConfig::embedded` for x86-64 and AArch64 Mach-O images. It uses a supplied
POSIX namespace, captured streams, seeded entropy, virtual identity, and
process-local thread, signal, Mach-port, VM, and synchronization state. Supplied
files support read-only opens, metadata, seek, vectored reads, and private
file-backed mappings. The supplied namespace also resolves dyld and shared-cache
images; missing inputs never fall back to host files. BSD calls outside the
profile's audited allowlist return `EPERM` before reading arguments. External
Mach forwarding is disabled. Host process creation, native descriptors,
host filesystem changes, host signal/job control, and host credentials are
excluded. Sessions with `native_runtime` can create and change files in the
private `/tmp` and `/var/folders` workspace.

On macOS, `native_runtime` also mounts two developer packages read-only when
they are installed at their standard paths: Apple's Command Line Tools at
`/Library/Developer/CommandLineTools` and Xcode at `/Applications/Xcode.app`.
The host's `xcode-select` link gives the default package, and each guest
command can choose with `DEVELOPER_DIR`. Aliases stay inside each package.
The installed Xcode 27.2 `xcrun` reaches `xcodebuild`, whose
`@rpath` framework dependency is rejected by the guest loader policy.

The native Darwin session's private workspace also supplies the virtual
user's directories under `/var/folders`. The installed libc resolves its user,
temporary, and cache directories through `confstr` using the guest identity.
These directories share the scratch volume's quota and are recreated empty
for each new session. Explicit caller files and mounts take precedence.

`HOST_SERVICES_AVAILABLE` reports availability of Darwin's legacy Unix profile;
non-Unix construction rejects it before image loading. The closed profile is
available on Windows, macOS, and Linux. ABI 1.10 exposes this profile through
`rax_process_*` with `personality="darwin"`, using the same owner-thread and
copied-buffer contract. Inspection labels its integer contexts
`darwin_thread_state64` and reports Mach flavor 4/168 bytes for x86-64 or
flavor 6/272 bytes for AArch64. Failed context writes preserve the thread;
normal exits retain the low 8 bits and signal termination reports `FAILED`
with structured signal information.
ABI 1.9 exposes closed Linux embedding for x86-64, i386, AArch64, AArch32 EABI,
and RV64 with `personality="linux"`. The Windows profile remains the default.
Both use the same dedicated owner thread, copied buffers, run/cancellation
contract, and captured console. Linux inspection labels its integer register
images `linux_prstatus`; this is the guest UAPI `NT_PRSTATUS` layout, not a
Windows CONTEXT or whole-process checkpoint. Failed context writes preserve
both CPU registers and pending syscall metadata. Signal termination returns
`RAX_PROCESS_FAILED` with structured Linux details; normal exit reports the
low 8 bits. The header and [C API README](../capi/README.md#full-processes)
provide the field and byte-size contracts.

| ID | Assumption | Basis | Dependent result | Stress test / falsification probe | Status |
| --- | --- | --- | --- | --- | --- |
| S1 | A scheduling boundary occurs between complete personality dispatches. | Existing Linux/Darwin schedulers retain parked syscall/exception state. | Resumption does not restart a partially executed handler. | Indefinite futex/Mach wait, cancellation, posted wake, and real guest exit through repeated one-turn calls. | Confirmed for tested paths. |
| S2 | Legacy host-service handlers retain their existing blocking and side-effect behavior. | The legacy Unix configuration keeps its host adapters. | Its turn bound is not a hard time bound. | Trace a blocking host syscall; it may exceed the caller's desired wall time. | Retained for the legacy profile; the closed Linux and Darwin profiles reject those handlers. |
| S3 | Shared mapping mutations are serialized with guest execution. | The address-space ownership contract and dedicated process scheduler thread. | Stable cached host addresses and failed-rollback quarantine. | Native Windows sharing, rollback, and CPU-entry tests; closed shared `mmap`/`mremap`/`msync` tests on all hosts. | Retained; concurrent external mapping mutation violates the contract. |

Affected planes include process scheduling, host adapters, memory ownership,
syscall dispatch availability, and Rust process construction. The portable
Linux and Darwin profiles use the same guest ISA cores and admitted syscall
handlers across hosts; no instruction semantics or C ABI layouts change. Native
CI runs both personalities' library tests and memory tests on Windows, macOS,
and Linux. Tests that require
the legacy Unix host profile are compiled only on Unix; closed-profile tests
run on every host and execute all five Linux guest ABIs, including supplied
ELF interpreters, and both Darwin guest ABIs using static Mach-O fixtures,
captured streams, supplied mappings, and process-local synchronization.

Boundary bookkeeping adds O(1) state and work per call, apart from cloning a
terminal diagnostic. Existing per-turn costs (thread/wait polling and guest
execution) remain unchanged. The closed profiles have no persistent or
host-backed writable disk, no external native services, and no whole-process
checkpoints. The private workspace of a `native_runtime` session is discarded on
close. These limitations are explicit capability boundaries, independent of the
host operating system.

## Build

```sh
cargo build -p rax-capi --release
```

Artifacts are written to the normal Cargo target directory and include:

```text
librax.a
librax.so       # Linux
librax.dylib    # macOS
rax.lib, rax.dll, rax.dll.lib    # Windows MSVC, instead of librax.a
```

The dynamic library is the simplest direct link because it carries its Rust/system dependency linkage:

```sh
cc -I capi/include app.c \
   -L target/release -lrax \
   -o app

c++ -std=c++17 -I capi/include app.cpp \
    -L target/release -lrax \
    -o app
```

Static linking requires platform system libraries. Use the supplied CMake or pkg-config integration rather than copying a stale list into a downstream build.

## CMake

Build and install:

```sh
cmake -S capi -B build -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --build build
cmake --install build
```

Consume it:

```cmake
find_package(rax REQUIRED)
target_link_libraries(myapp PRIVATE rax::rax)
```

For the static target:

```cmake
target_link_libraries(myapp PRIVATE rax::rax_static)
```

The imported static target carries the platform libraries expected by the supplied package definition.

## pkg-config and Make

```sh
make -C capi install PREFIX=/usr/local
cc app.c $(pkg-config --cflags --libs rax) -o app
```

The C API’s own test entrypoint builds the library and compiles/runs its examples:

```sh
make -C capi test
```

Treat an example build as an integration result for that compiler/linker/runtime combination, not as ABI compatibility evidence for every downstream toolchain.

## Minimal C flow

The normal lifecycle is:

1. open an engine;
2. map or use mapped memory;
3. write code/data;
4. initialize registers;
5. execute;
6. inspect exit state/registers;
7. close the engine.

Representative code:

```c
#include <rax.h>
#include <stdint.h>
#include <stdio.h>

int main(void) {
    rax_engine *engine = NULL;
    rax_status st = rax_engine_open(RAX_ARCH_X86, RAX_MODE_64, &engine);
    if (st != RAX_OK) {
        fprintf(stderr, "open: %s\n", rax_strerror(st));
        return 1;
    }

    const unsigned char code[] = {
        0x48, 0xC7, 0xC0, 0x37, 0x13, 0x00, 0x00, /* mov rax,0x1337 */
        0x48, 0xFF, 0xC0,                         /* inc rax */
        0xF4                                      /* hlt */
    };

    st = rax_mem_write(engine, 0x1000, code, sizeof(code));
    if (st == RAX_OK)
        st = rax_reg_write_u64(engine, RAX_X86_REG_RSP, 0x8000);
    if (st == RAX_OK)
        st = rax_emu_start(engine, 0x1000, RAX_NO_ADDR, 0, 0);

    uint64_t value = 0;
    if (st == RAX_OK)
        st = rax_reg_read_u64(engine, RAX_X86_REG_RAX, &value);

    if (st != RAX_OK) {
        char msg[256];
        rax_engine_errmsg(engine, msg, sizeof(msg));
        fprintf(stderr, "engine: %s\n", msg);
    } else {
        printf("RAX = 0x%llx\n", (unsigned long long)value);
    }

    rax_engine_close(engine);
    return st == RAX_OK ? 0 : 1;
}
```

Production code should check every status. A clean execution stop is reported through the exit record; only unrecoverable engine/API failures are returned as error statuses.

## C++17 wrapper

`capi/include/rax.hpp` provides a header-only RAII wrapper with typed access, exceptions, and lambda hooks:

```cpp
#include <rax.hpp>

rax::Engine engine(rax::Arch::X86, RAX_MODE_64);
engine.memWrite(0x1000, code);
engine.hookCode([](rax::Engine&, std::uint64_t pc, std::uint32_t) {
    // Observe one instruction. The size argument is always 0.
});
engine.setReg(RAX_X86_REG_RSP, std::uint64_t{0x8000});
engine.start(0x1000);
auto result = engine.regU64(RAX_X86_REG_RAX);
```

The wrapper improves lifetime and error handling; it does not make one engine safe for concurrent use.

## Optional C API features

The C API forwards selected engine features. `jit` forwards to the root feature `smir-jit`; `kvm`, `hvf`, and `trace` have the same names as in the root package:

| Feature | Current documented effect |
|---|---|
| `jit` | enables the native SMIR hot-block JIT for the supported embedding path |
| `kvm` | builds KVM capability, but the C backend selector does not yet expose KVM |
| `hvf` | builds the Hypervisor.framework code, but the C backend selector does not expose HVF |
| `trace` | compiles the engine's x86-64 instruction trace, but no C function starts it |

Example:

```sh
cargo build -p rax-capi --release --features jit
```

Do not translate root `smir-jit` commands mechanically into `rax-capi`; inspect `capi/Cargo.toml` and the C API README for the current forwarded names.

## ABI contract

The C interface is defined by `capi/include/rax.h` rather than generated from Rust layout. The current contract includes:

- frozen status and enum values;
- a size, a version, or reserved fields in most structures for extension;
- no Rust allocation or pointer escaping through returned analysis records;
- caller-owned input/output buffers;
- explicit two-call sizing for variable-length outputs;
- error strings and engine-specific diagnostic messages;
- panic containment at every FFI entrypoint.

The root release profile keeps `panic = "unwind"` so panics can be caught and converted to `RAX_ERR_INTERNAL`. Building an aborting variant would invalidate that guarantee.

ABI stability does not imply semantic stability for every newly implemented instruction. Version the library and document behavior changes separately from numeric ABI compatibility.

## Memory model

The embedding API manages non-overlapping, page-aligned guest regions. The engine opens with a default mapped region for simple examples; callers can enumerate, unmap, protect, and create regions subject to the API invariants.

Important distinctions:

- host API reads/writes operate on mapped guest storage according to the host-access contract;
- guest virtual reads, writes, and translation follow the guest page tables on x86 and AArch32 only; system-mode AArch64 engines return the same address even when the guest MMU is on, and RV64, Hexagon, and Cortex-M engines have no address translation;
- permissions apply to guest execution/access semantics and are not identical to the host helper API;
- regions can be placed at arbitrary 64-bit guest addresses, but mappings may not overlap;
- at least one region must remain mapped under the current opener contract.

Validate all address-plus-length operations for overflow in downstream code before calling the API.

## Registers

Each architecture owns a register-ID namespace. The header exposes:

- family macros for indexed register sets;
- named aliases for common registers;
- natural-width query through `rax_reg_size`;
- byte-array access for vector registers, except that [Hexagon V registers](../capi/README.md#registers) can be written but not read (`RAX_ERR_INTERNAL`);
- convenience `u64` accessors for scalar values.

Values are represented little-endian at the byte-buffer boundary. Architecture-specific subregister rules still apply—for example, x86 `EAX` writes zero-extend into `RAX`, while narrower writes preserve unaffected bits.

Do not hard-code register widths from one architecture into architecture-neutral embedding code. Query them.

## Execution and exit reasons

`rax_emu_start(begin, until, timeout_us, count)` runs until the first configured or architectural stop condition. `rax_emu_last_exit` distinguishes reasons such as:

- instruction count reached;
- `until` address reached;
- timeout;
- explicit stop;
- halt;
- port I/O;
- MMIO;
- exception;
- system call (user mode);
- invalid/unsupported execution path.

A return of `RAX_OK` means the API call completed with a clean engine stop. It does not mean the guest program produced its intended result. Always inspect the exit record and application-specific state.

A halt (`HLT`, `WFI`, `WFE`) persists across `rax_emu_step`; `rax_emu_start` resumes the vCPU at `begin` (since ABI 1.5). The engine for an `arch`/`mode` pair owns no devices and does not depend on the process environment: `RAX_MACHINE`, which selects board vCPUs for full-machine runs, does not affect the C API.

Single-step, bounded execution, code hooks, and block hooks require a stepping-capable backend. Query:

```c
rax_engine_supports_stepping(engine)
```

rather than assuming support from the architecture name.

## Hooks and re-entry

The API provides hooks for:

- instruction/code entry;
- block entry: the first instruction of a run, and the first instruction after the PC moves backward, or forward by more than 15 bytes from the last instruction (shorter forward transfers and jumps to the same address are not reported; on Hexagon, falling through a full 16-byte packet is reported);
- interrupts;
- port input/output;
- MMIO reads/writes;
- invalid instruction;
- memory read/write/fetch;
- user-mode system calls.

I/O hooks can supply values or service an exit so execution continues. Memory hooks report address, size, access kind, and value for recording-capable engines.

Callbacks receive the engine handle and may re-enter the API, including requesting a stop. The implementation records memory accesses during execution and dispatches them at instruction boundaries so callbacks do not run while the engine is internally borrowed.

Re-entry support does not make arbitrary recursive execution sensible. Avoid starting a second run on the same engine from within an execution callback unless the API explicitly documents that pattern.

## Contexts and checkpoints

The C API’s context save/restore captures engine state for the embedding contract. It is distinct from the root VM’s `.rxc` whole-machine checkpoint, which also covers machine configuration, guest RAM, devices, and timing anchors.

Use:

- C API contexts for engine-level state round trips inside an embedding application;
- root VM checkpoints for complete command-line machine restore.

Do not interchange their files or compatibility expectations.

C API contexts are versioned, and the format depends on the architecture. Current engines write format 7 (x86), 8 (AArch64), 5 (system-mode AArch32), 3 (user-mode AArch32), 11 (AArch32 with an explicit profile), 6 (RISC-V), 9 (Cortex-M), or 10 (Hexagon). Formats 1 and 2, and the older AArch64 format 4, can still be restored. Older libraries cannot restore the newer formats. The [C API README](../capi/README.md#user-mode-execution-abi-15) and the header describe what each format retains.

## User-mode execution

Opening an engine with `RAX_MODE_USER` (ABI 1.5) runs x86 64-bit or 32-bit compatibility-mode, AArch64 EL0, or RV64 U-mode code unprivileged. ABI 1.7 adds little-endian AArch32 EL0 in ARM or Thumb state, sharing the process executor and exposing TPIDRURW/TPIDRURO. Mapped regions become the process address space, with their `RAX_PROT_*` permissions enforced and violations reported through `rax_emu_last_fault`. System-call instructions stop with `RAX_STOP_SYSCALL` or call a syscall hook, and other exceptions are reported with `RAX_STOP_EXCEPTION`, the interrupt hook, and `rax_emu_last_exception` instead of vectoring through guest tables.

This traps system calls for the embedder to service. It does not provide `rax-user`'s Linux personality; the embedder implements whatever operating-system behavior it needs. The normative contract is the user-mode section of [`capi/README.md`](../capi/README.md) and `capi/include/rax.h`.

## Stateless decode and analysis

`rax_decode` and `rax_analyze` can inspect one instruction without opening an engine or mapping guest memory. The analysis result can include:

- decoded control-flow and target summary;
- normalized architectural register reads/writes;
- memory-access/effective-address characteristics;
- condition-code effects;
- direct constant or register results when the SMIR analysis proves them.

x86 decodes in the code size `mode` selects (`RAX_MODE_64` by default, `RAX_MODE_32`, `RAX_MODE_16`; since ABI 1.5). 16- and 32-bit code decodes for length and control flow only, with `pc` as the offset in the code segment; its effects are reported as unsupported.

The current API distinguishes complete, partial, and unsupported effect summaries. Downstream analysis must preserve that status. Absence of an effect in a partial summary is not evidence that the instruction cannot produce it.

Variable-length effect output uses two-call sizing: first query the required count, then supply a sufficiently large array. An undersized array receives a deterministic prefix and an explicit bounds/truncation result.

## Architecture capability boundary

The C API README currently describes full memory/register/run/reset/context surfaces for:

- x86/x86-64;
- AArch64;
- RV64;
- AArch32/ARMv7;
- Hexagon, except reads of the V registers;
- Cortex-M (since ABI 1.5: a Cortex-M4 without the Floating-point Extension, whose System Control Space is reached through registers rather than memory).

User mode is available for x86, AArch64, AArch32 (ABI 1.7), and RV64.

Since ABI 1.5 every architecture returns true from `rax_engine_supports_stepping`, so instruction-granular stepping and code/block hooks are available everywhere (Hexagon steps whole packets). RISC-V engines also expose the vector registers, the CSRs by number, and the privilege level, and save them in contexts.

Query at runtime. Do not compile an architecture table into downstream logic without version negotiation.

## Threading and lifetime

One
`rax_engine` handle is not thread-safe. Drive it from one thread at a time; only
`rax_emu_stop` may be called from another thread during a run. A request from
before the start of the run has no effect. Distinct handles have independent state
and may run concurrently on different threads. Use `rax_vm_*` to run several vCPUs
in parallel.

The library:

- owns the engine object until `rax_engine_close`;
- copies caller data rather than retaining caller buffers under the documented APIs;
- starts no threads for an `rax_engine` (process handles, parallel `rax_vm_run` calls, and batch calls with more than one worker do start threads);
- does not use process-global emulator state for normal engines;
- validates arguments at the FFI boundary.

Downstream callbacks, logging, allocators, and user data can still introduce their own synchronization requirements.

## Security considerations

Embedding an emulator increases the host application’s input surface. Treat guest code, executable formats, analysis buffers, callback data, and context files as untrusted unless provenance is controlled.

At minimum:

- impose instruction/time limits;
- bound mapped memory and allocation counts;
- validate all lengths and addresses;
- isolate debugger/listener ports;
- handle every stop reason;
- avoid loading untrusted native plugins in the same process;
- fuzz the exact architectures and hooks your product exposes;
- run sanitizers and platform hardening in the downstream integration;
- do not present the engine as a security sandbox without an independent threat model and review.

Rust memory safety and FFI validation reduce classes of defect; they do not prove the absence of parser, semantic, resource-exhaustion, logic, or unsafe-code vulnerabilities.

## Integration validation

A downstream release should test:

```text
[ ] dynamic and/or static link on every supported platform
[ ] header compatibility with supported C and C++ compilers
[ ] version/status string behavior
[ ] open/close/reset loops
[ ] sparse/high-address memory maps
[ ] permission changes and overlap rejection
[ ] every register family used by the product
[ ] each execution stop reason handled by the product
[ ] user-mode system-call, exception, and permission-fault paths the product relies on
[ ] hook add/remove and callback re-entry
[ ] context round trip
[ ] stateless decode/analysis complete/partial/unsupported paths
[ ] panic containment test
[ ] distinct-engine concurrency
[ ] same-engine misuse rejected or serialized by the application
[ ] ABI size/version checks
[ ] loader/runtime search path in packaged products
```

## Related pages

- [`capi/README.md`](../capi/README.md) — normative API and build reference
- [Cargo features](reference/build-features.md)
- [Architecture overview](architecture/overview.md)
- [SMIR and native execution](architecture/smir.md)
- [Status and limitations](reference/status-and-limitations.md)

## Resumable Windows processes (Rust)

`rax::user::windows::WindowsProcess::run_slice(max_turns, &cancelled)`
retains the loader, threads, pending callbacks, and scheduler position between
calls. Each turn polls waits and runs at most one CPU slice; `slice_insns` in
`WindowsConfig` limits that slice (zero is clamped to one). This is a scheduling
bound, not a retired-instruction count or a wall-clock deadline. Host-backed DLL
services can still block, and this API alone does not isolate filesystem or
console access. For a process without host files and with a captured console, use
[`WindowsConfig::embedded`](#supplied-pe-images-and-captured-console).

`RunStatus` distinguishes budget exhaustion, blocked guest threads, caller
cancellation, and a terminal `ExitStatus`. A blocked result performs no host
sleep; the caller chooses when to poll timers or provide an external event.
Cancellation is checked at turn boundaries and is resumable after clearing the
atomic flag. Zero turns do not mutate a live process. Terminal results are
cached, including failures, and repeated `run`/`run_slice` calls do not repeat
process teardown. The existing `run()` API continues waiting until completion.

Round-robin position and ARM64 exclusive-monitor ownership survive yields.
Per-turn scheduler bookkeeping uses O(T) temporary thread identifiers and
O(T log T) map operations for T live threads, excluding personality service and
CPU execution costs. No mappings may be changed concurrently through retained
address-space clones.

The Windows personality is compiled on Windows as well as Unix hosts; native
scheduler tests run on Linux, macOS, and Windows. On Windows hosts, files have a
stable volume and file identity, but deferred deletion is not available.
Enabling the module does not establish host-filesystem semantic parity. This
limitation must be resolved before exposing unrestricted host filesystem
services through process embedding.

### Supplied PE images and captured console

`WindowsConfig::embedded(guest_path, args, stdin_bytes, console_capacity)` creates
an explicit process profile for embedding with a 128 MiB guest-memory arena
(configurable through `arena_bytes`). Use `WindowsProcess::spawn_image`
with executable bytes and add dependency images to `config.supplied_dlls` using
absolute guest Windows paths. The loader uses the same mapping, relocation,
import, TLS, and DLL lifecycle implementation for supplied and host-backed images.
Supplied images are searched in the guest application directory and current
directory; explicit DLL paths resolve in that namespace. Known built-in system
DLL precedence is preserved. Keys are normalized using ASCII case folding; colliding keys fail
before process construction.

This profile disables filesystem-backed executable and DLL loading, guest disk
file APIs, wildcard enumeration of host directories, and host trace output.
Unprovided dependencies fail instead of falling back to a host path. `spawn`
rejects this profile; use `spawn_image`. A deterministic seed of zero is selected
and can be replaced explicitly. Ordinary host-backed configurations retain their
CLI behavior and obtain host entropy from the operating system: `getrandom` on
Linux, `getentropy` on macOS and `ProcessPrng` on Windows. Guest disk requests in the embedded profile return access denied; a
mutable virtual disk filesystem is not implemented by this profile.

`config.console` is a `Console::Captured(CapturedConsole)` in this profile.
Retain its clone to feed finite stdin or drain `OutputStream::Stdout` and
`OutputStream::Stderr`. Input and combined pending output each have a separate
`console_capacity` byte bound. Empty input reads as EOF; it does not block waiting
for future input. Captured output writes either fit in full or fail without
accepting bytes. CRT transfers retain their existing per-chunk accepted-prefix
accounting. Draining releases capacity. No captured console operation accesses
host standard streams; zero capacity accepts only empty transfers.

The profile controls guest host-service routing. Trusted Rust callers can still
modify process state or supply a different configuration; it is not a native-code
isolation boundary. Bounded execution uses `run_slice` as described above.

Assumption register for this profile:

| ID | Assumption and basis | Dependent result | Stress test / falsification probe | Status |
|---|---|---|---|---|
| P1 | Input supplied by the embedder is a finite stream, as defined by this API. | Empty captured input returns EOF. | Empty reads, refill after EOF, zero capacity, and input-overflow tests. A caller requiring a pending asynchronous read needs an additional wait contract. | Confirmed for the finite-input profile. |
| P2 | Supplied dependencies have immutable contents for a process configuration. | Loader retries use supplied bytes; guest disk mutation is denied. | Actual static initialization and dynamic forwarder rollback on x86/x64/ARM64; case collisions and absent DLLs beside real host dependencies. | Confirmed for immutable supplied images; mutable virtual files remain outside this profile. |
