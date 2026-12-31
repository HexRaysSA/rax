# rax — C/C++ API for the RAX emulation engine

`librax` is the embeddable C (and C++) face of the RAX CPU emulator. It is built
for **arbitrary emulation**: open an engine for a CPU architecture, map guest
memory at any address, load code and data, read/write the full register file,
then run, single‑step, or step a bounded number of instructions with complete
control over stop conditions and a rich set of execution hooks.

- **Stable ABI.** A single, hand‑authored header (`include/rax.h`) is the source
  of truth. Status/enum values are frozen; most structs carry a size, a version
  or reserved fields for forward‑compatible extension.
- **Idiomatic C++.** `include/rax.hpp` is a header‑only C++17 RAII wrapper with
  typed register access, `std::function` (lambda) hooks, and exceptions.
- **Embeddable.** No global state and no required runtime files. An `rax_engine`
  starts no threads; [Threading & safety](#threading--safety) lists the
  interfaces that do. The library validates every argument and can never let a
  Rust panic cross the FFI boundary. The crate intentionally rejects `panic=abort` builds because
  they cannot uphold that containment contract.
- **Cross‑platform.** Uses the portable software emulator backend, so the same
  code runs identically on Linux, macOS (Intel and Apple Silicon), etc.

## Quick start (C)

The examples below start with the CPU-engine ABI. `RAX_MODE_USER` (ABI 1.5)
executes unprivileged code and returns system calls and exceptions to the
embedder; see [User-mode execution](#user-mode-execution-abi-15). For complete
processes, `rax_process_*` exports closed Windows PE, Linux ELF and Darwin
Mach-O profiles; see [Full processes](#full-processes). The separate
`rax-user` CLI additionally provides Unix host-backed syscall services,
sysroots, sockets, IPC and guest ptrace; those host services are not exported
by this process ABI.

```c
#include <rax.h>
#include <stdio.h>

int main(void) {
    rax_engine *e;
    rax_engine_open(RAX_ARCH_X86, RAX_MODE_64, &e);

    /* mov rax,0x1337 ; mov rcx,1 ; add rax,rcx ; hlt */
    unsigned char code[] = {0x48,0xC7,0xC0,0x37,0x13,0,0, 0x48,0xC7,0xC1,1,0,0,0,
                            0x48,0x01,0xC8, 0xF4};
    rax_mem_write(e, 0x1000, code, sizeof code);
    rax_reg_write_u64(e, RAX_X86_REG_RSP, 0x8000);

    rax_emu_start(e, 0x1000, RAX_NO_ADDR, /*timeout_us*/0, /*count*/0);

    uint64_t rax;
    rax_reg_read_u64(e, RAX_X86_REG_RAX, &rax);
    printf("RAX = 0x%llx\n", (unsigned long long)rax);   /* 0x1338 */

    rax_engine_close(e);
}
```

## Quick start (C++)

Typed arithmetic and enum register values use native C++ scalar representation
on little- and big-endian hosts. Raw register buffers and aggregate template
arguments retain the C ABI's little-endian byte representation. Template types
must be trivially copyable and match the register's natural byte width.

```cpp
#include <rax.hpp>

rax::Engine e(rax::Arch::X86, RAX_MODE_64);
e.memWrite(0x1000, code);                 // std::vector<uint8_t>
e.hookCode([](rax::Engine&, uint64_t pc, uint32_t) {
    printf("exec 0x%llx\n", (unsigned long long)pc);
});
e.setReg(RAX_X86_REG_RSP, uint64_t(0x8000));
e.start(0x1000);                          // throws rax::Error on a fault
uint64_t result = e.regU64(RAX_X86_REG_RAX);
```

## Building

The library is produced by Cargo from the `rax-capi` crate:

```sh
cargo build -p rax-capi --release --locked
```

| Target toolchain | Shared library | Static archive |
|---|---|---|
| macOS | `librax.dylib` | `librax.a` |
| Linux | `librax.so` | `librax.a` |
| Windows MSVC | `rax.dll` + `rax.dll.lib` import library | `rax.lib` |
| Windows GNU/MinGW | `rax.dll` + `librax.dll.a` import library | `librax.a` |

Artifacts are in `target/release/`, or `target/<triple>/release/` when using
`--target`. An import library links to the DLL; it does not contain the static
implementation. The `rlib` is for Rust tooling and is not part of the native SDK.
The package version in Cargo and the C ABI version in `rax.h` are independent.

The workspace preserves `rax-capi` symbols in both development and release
libraries. Rust 1.95's post-link LLVM stripping can produce an ARM64 Mach-O
library that Apple's linker rejects, including development builds with
`CARGO_PROFILE_DEV_DEBUG=0`. Release SDK packaging performs native stripping
after creating debug sidecars. See the [linker diagnosis and reproduction](
../docs/development/macos-capi-linkedit/README.md). When building `rax-capi` as a
dependency of another workspace, that workspace owns the profile settings.

### CMake

```sh
cmake -S capi -B build -DCMAKE_INSTALL_PREFIX=/path/to/sdk
cmake --build build --config Release
cmake --install build --config Release
```

Both library forms are installed by default. `RAX_BUILD_SHARED` and
`RAX_BUILD_STATIC` select installed targets; Cargo still produces its declared
crate types. `RAX_CARGO_TARGET` selects a Rust triple and must match the CMake
C/C++ toolchain. `RAX_FEATURES` accepts a semicolon-separated feature list.
Set `RAX_DEFAULT_FEATURES=OFF` to include only the [guests and
personalities](#optional-cargo-features) listed there.
Builds use `--locked` and rerun Cargo's freshness check for source changes.

Downstream, no Rust installation or source checkout is required:

```cmake
find_package(rax 1.3 REQUIRED CONFIG)
target_link_libraries(myapp PRIVATE rax::rax)         # shared
# or: target_link_libraries(myapp PRIVATE rax::rax_static)
```

Set `CMAKE_PREFIX_PATH` to the extracted SDK. Shared targets expose the Windows
import library and `RAX_DLL` definition automatically. On Windows, deploy
`bin/rax.dll` beside the executable or add that directory to the loader search
path. MSVC archives use the dynamic CRT (`/MD`); keep the application toolchain
and runtime configuration compatible. GNU/MinGW SDKs use their own import/static
archive formats and are not interchangeable with MSVC static archives.

On macOS the dylib identity is `@rpath/librax.dylib`; configure the application's
runtime search path for its deployment layout. On Linux the SONAME is
`librax.so`; configure an appropriate RUNPATH or system library installation.
CMake supplies build-tree runtime paths when linking these imported targets.

### pkg-config / Makefile (Unix)

```sh
make -C capi install PREFIX=/path/to/sdk
```

Export `PKG_CONFIG_PATH` before compiling:

```sh
export PKG_CONFIG_PATH=/path/to/sdk/lib/pkgconfig
cc app.c $(pkg-config --cflags --libs rax) -o app
```

The `.pc` and CMake package paths are relative to their installed location, so
SDKs can be moved. Static linking requires platform system libraries:
macOS CoreFoundation/Security/SystemConfiguration, iconv, objc and pthread;
Linux pthread, dl, m, rt and util; Windows ws2_32, userenv, ntdll, bcrypt,
advapi32 and synchronization. `pkg-config --static --libs rax` supplies these
dependencies; use the explicit `librax.a` path when both library forms are
present and static linking is required. CMake's `rax::rax_static` selects the
archive unambiguously. Shared libraries still depend on OS libraries.

`make -C capi test` builds the library and compiles/runs the examples.

## Binary distributions

[The release workflow](../.github/workflows/capi-release.yml) runs on `v*` tag
pushes. Tags must be exactly `v<version>` from `capi/Cargo.toml`, for example
`v0.1.0`. To release a prerelease, use matching versions such as package
`0.2.0-rc.1` and tag `v0.2.0-rc.1`; GitHub marks it as a prerelease. Mismatched
or malformed tags fail before building. This does not change the independent
C ABI version (currently 1.20.0).

| SDK triple | Build/runtime-test host | Compilation baseline |
|---|---|---|
| `x86_64-unknown-linux-gnu` | Ubuntu 22.04 | x86-64; glibc |
| `aarch64-unknown-linux-gnu` | Ubuntu 24.04 ARM | generic AArch64; glibc |
| `x86_64-apple-darwin` | macOS 15 Intel | x86-64; deployment target 11.0 |
| `aarch64-apple-darwin` | macOS 15 Apple Silicon | generic AArch64; deployment target 11.0 |
| `x86_64-pc-windows-msvc` | Windows Server 2022 | x86-64; dynamic MSVC CRT |

The five targets above are mandatory. The following **experimental candidate**
lanes also build on each release run. A candidate archive is included only if
its complete Rust tests and relocated C/C++ shared/static consumers pass;
failure leaves that candidate absent without blocking the mandatory SDKs.

| Candidate SDK triple | Build and execution environment |
|---|---|
| `aarch64-pc-windows-msvc` | Native Windows 11 ARM64; generic AArch64, dynamic MSVC CRT |
| `x86_64-unknown-linux-musl` | Native x86-64 Rust/Alpine container; baseline x86-64 |
| `aarch64-unknown-linux-musl` | Native AArch64 Rust/Alpine container; generic AArch64 |
| `riscv64gc-unknown-linux-gnu` | Rust/Debian cross toolchain; `qemu-riscv64` with target sysroot |
| `powerpc64le-unknown-linux-gnu` | Rust/Debian cross toolchain; `qemu-ppc64le` with target sysroot |
| `powerpc64-unknown-linux-gnu` | Rust/Debian cross toolchain; `qemu-ppc64` with target sysroot; big-endian host ABI |
| `s390x-unknown-linux-gnu` | Rust/Debian cross toolchain; `qemu-s390x` with target sysroot; big-endian host ABI |

Linux candidate containers are pinned by manifest digest in the workflow. GNU
cross builds retain Rust/GCC target defaults. QEMU execution establishes
emulated user-space coverage, not testing on physical target hardware. Each
archive records its experimental status, execution command/version, compiler
host, and Rust test counts in `build-info.json`. Promotion to the mandatory set
is an explicit change to `tools/capi/targets.py` and the workflow.

musl SDKs include both `.so` and `.a` libraries and use the dynamic musl CRT
(`-C target-feature=-crt-static`). They require a musl environment; they are
not glibc libraries, and the static archive does not promise a fully static
downstream executable. 32-bit hosts remain blocked by `vm-memory`.

These are **host** triples, independent of the guest ISA being emulated.
Older Linux/glibc versions are not runtime-certified; exact ELF symbol-version
requirements are recorded in each SDK. macOS 11.0 is a compilation deployment
target, while execution is checked on the listed runner. Windows GNU/MinGW is
supported by CMake packaging but is not in the automated release matrix.

Release builds explicitly override the repository's development x86-64-v3
setting with `-C target-cpu=x86-64`. ARM builds select `generic`. The development
configuration is unchanged. Releases use stable Rust, locked dependencies,
`panic=unwind`, and the default interpreter-only C API feature set. They do not
include JIT, KVM, HVF or trace. Feature-specific SDKs require separate validation.

Archives are named `rax-capi-<version>-<triple>.tar.gz` (Unix) or `.zip` (Windows)
and contain:

- `include/rax.h` and `include/rax.hpp`;
- shared/static libraries under `lib/`, plus Windows `bin/rax.dll` and its import library;
- `lib/cmake/rax/` and `lib/pkgconfig/rax.pc` metadata;
- `README.md`, `LICENSE` and `THIRD_PARTY_NOTICES.md`;
- `build-info.json` and an internal `SHA256SUMS` manifest.

An adjacent `.sha256` file checks the archive itself. Build metadata records
the commit, package/ABI versions, target, toolchain, compiler flags,
OS, dependency information and Cargo.lock checksum. Its `features` field is
always empty, although the SDK is built with the default features (all guests
and all personalities).

### Debug symbols

The shipped libraries stay stripped, so every lane also publishes
`rax-capi-<version>-<triple>-debug.tar.gz` (or `.zip`) built from the same
compilation, carrying the debug information split out of that SDK:

| SDK triple | Debug archive contents |
|---|---|
| Linux (glibc and musl) | `lib/librax.so.debug` and the unstripped `lib/librax.a` |
| macOS | `lib/librax.dylib.dSYM/` and the unstripped `lib/librax.a` |
| Windows MSVC | `bin/rax.pdb` (the static `rax.lib` keeps its own CodeView records) |

Both halves carry the same `build-info.json`, whose `debug_info` field lists
the sidecars and `debug` records the level, plus its own `SHA256SUMS`. The
debug archive is not needed to use the SDK and can be downloaded later:
symbols are matched to the shipped library by the GNU debug link, the Mach-O
UUID, or the PDB signature, so the exact release archive stays usable
unchanged.

Releases are built with Cargo's `limited` debug level: function names, source
files and line numbers, which is what symbolicated backtraces, profilers and
crash reports need. Local variable and full type descriptions are not
included. Producing them would require fusing the engine crate under fat LTO
with complete DWARF, which needs far more memory than a release runner has;
build the crate yourself with `debug = 2` if you need to inspect values.

- **GDB/LLDB on Linux**: unpack the debug archive so `librax.so.debug` sits
  beside the installed `librax.so`, or point the debugger at it with
  `set debug-file-directory` / `target symbols add`.
- **LLDB on macOS**: keep `librax.dylib.dSYM` next to the `dylib`, or register
  it with `target symbols add librax.dylib.dSYM`. Spotlight also resolves it by
  UUID from anywhere it has indexed.
- **Windows**: add the archive's `bin/` to `_NT_SYMBOL_PATH`, or load
  `rax.pdb` from the debugger.
- **Static linking**: replace the SDK's stripped `lib/librax.a` with the
  unstripped copy from the debug archive; the two are otherwise identical.

Every successful release lane runs the complete Rust C API tests and builds/runs C and
C++ consumers with both linkage modes after moving the SDK to a path containing
spaces and hiding the original Cargo output directory. Unix lanes also exercise
pkg-config linking. Empty, ignored, or filtered Rust test runs cannot produce an
SDK. Consumers are built and executed against the stripped libraries the SDK
archive actually ships, after the debug information has been split out. After
all lanes finish, the publishing job requires every mandatory SDK and its debug
archive, and checks every present candidate's archive/checksum pairs before
uploading to a draft and publishing the release. A lane that delivers a partial
or corrupt set fails publication; candidate absence is permitted.
Failed uploads leave a draft that can be retried; published assets are not
replaced. PR and manual-dispatch runs build/test artifacts without publishing.

To reproduce a native SDK build (Python 3.11+, CMake, Rust, C/C++ toolchain,
and pkg-config on Unix):

```sh
RUSTUP_TOOLCHAIN=stable python3 tools/capi/package.py \
  --target aarch64-apple-darwin \
  --work-dir /tmp/rax-sdk-build --output-dir /tmp/rax-sdk-dist
```

This command currently stops at the test step and writes no archive. The C API
suite contains ignored tests, and `package.py` rejects a test run that ignores
any. The release workflow runs the same script and fails for the same reason. To
install a local SDK, use [CMake](#cmake) or
[the Makefile](#pkg-config--makefile-unix) instead.

A complete run writes both the SDK and its `-debug` archive. The work directory
must not already exist. Native builds require the target to match the Rust
compiler host. The four registered GNU/Linux cross targets use
`--cross-linux`, which requires a Linux build host, the matching cross GCC/G++
toolchain and sysroot under `/usr/<toolchain-triple>`, and QEMU user emulation.
The same execution command is used by Cargo, CTest, and pkg-config consumers.
`tools/capi/cross-linux.sh` and `tools/capi/musl.sh` reproduce the container
setup used by CI; see the workflow for image digests and mounts.

## Optional Cargo features

The default SDK exposes all guests and process personalities. To restrict
the API to Linux and its supported guests, build with
`cargo build -p rax-capi --no-default-features --features user-linux`.
The SDK uses the [engine selectors](../docs/reference/build-features.md).
All exported symbols and enum values stay fixed. Opening an excluded CPU,
VM or process returns `RAX_ERR_UNSUPPORTED` (16). Decoding and analysis
return the same status for excluded guests, per item for batch calls.
The architecture-specific lifting and instruction metadata functions also
return `RAX_ERR_UNSUPPORTED` for excluded guests. The existing C architecture
enum has no eBPF entry.

A reduced library contains only the CPUs, decoders, lifters and OS
personalities you select. The Makefile and CMake builds take the same names:

```sh
make -C capi RAX_DEFAULT_FEATURES=0 RAX_FEATURES=guest-arm,jit
cmake -S capi -B build -DRAX_DEFAULT_FEATURES=OFF -DRAX_FEATURES="guest-arm;jit"
```

Without any guest the library still links, and every valid request for guest
code returns `RAX_ERR_UNSUPPORTED`. Cargo unifies features between packages built
together, so build `rax-capi` with `-p rax-capi` to keep the selection.

| feature | effect |
|---------|--------|
| `jit`   | enables the SMIR native hot‑block JIT (x86‑64 and AArch64 hosts) |
| `kvm`   | KVM backend (x86‑64 Linux; not exposed via the C backend selector yet) |
| `hvf`   | Hypervisor.framework backend (macOS; not exposed via the C backend selector) |
| `trace` | compiles the engine's x86‑64 instruction trace; no C function starts it, so it adds no output |

```sh
cargo build -p rax-capi --release --features jit
```

With `jit`, the engines of every architecture run hot code natively on both hosts,
in system and in user mode. The stop conditions keep their exact meaning: a run
ends after `count` instructions, in front of `until`, and at a faulting
instruction. The run loop checks the timeout every 262,144 instructions at the
latest, and `rax_emu_stop` ends native code earlier. These runs use only the
interpreter:

- the instructions in the address range of a code hook, of a block hook or of a
  memory hook for fetches, and those up to 15 bytes in front of the last two.
  Native code stops there and goes on behind them, so narrow ranges keep the
  speed of the rest of the program;
- the instructions that load from or store to the address range of a memory
  hook. Native code leaves in front of such an access;
- very short runs of `rax_emu_step`, `rax_emu_start` and `rax_vm_run`, for which
  the way into native code takes longer than the instructions. The limit is a
  count of 8, and of 2 to 4 for Cortex-M and Hexagon. If you have called a
  function that can change memory, registers or mappings since the last run, the
  engine first compares its native code with the memory. The limit is then 40 for
  x86, 24 for AArch32 and AArch64 and 16 for RISC-V;
- those with `RAX_NO_JIT` in the environment.

Native code stays valid when you write general registers or the PC, so that a
program can call many short guest functions. A write of a system register makes
an x86 or AArch64 engine look for its native code again, or compile it again.
`rax_context_restore` creates a new CPU, which has no native code yet.

A user-mode program reads and writes the regions of its engine directly. A page
that `rax_mem_protect` makes write-only is slower, because each access goes
through a check of its permission.

The vCPUs of a `rax_vm` run hot code natively as well, with exact instruction
counts:

- In a deterministic run they take turns of 64 instructions. Native code gains
  less from such short turns than from the long ones of parallel threads. The
  last vCPU that still runs gets turns of 262,144 instructions, as does the only
  vCPU of a machine.
- The vCPUs of a parallel run see the stores of each other in the order that the
  architecture of the guest guarantees, also x86 vCPUs on an AArch64 host.
- As on hardware, a system-mode AArch32 vCPU can keep the translations of its MMU
  until it or, with an inner shareable operation, another vCPU invalidates its
  TLB.

## API overview

| Area | Functions |
|------|-----------|
| Library | `rax_version`, `rax_version_string`, `rax_strerror` |
| Lifecycle | `rax_engine_open`, `rax_engine_open_config`, `rax_engine_close`, `rax_engine_reset` |
| Queries | `rax_engine_arch`, `rax_engine_mode`, `rax_engine_supports_stepping`, `rax_engine_errmsg` |
| Memory map | `rax_mem_map`, `rax_mem_unmap`, `rax_mem_protect`, `rax_mem_regions` |
| Memory access | `rax_mem_read`/`write`, `rax_mem_read_virt`/`write_virt`, `rax_mem_translate` |
| Registers | `rax_reg_size`, `rax_reg_read`/`write`, `rax_reg_read_u64`/`write_u64` |
| Execution | `rax_emu_start`, `rax_emu_step`, `rax_emu_stop`, `rax_emu_last_exit`, `rax_emu_last_fault`, `rax_emu_last_exception`, `rax_emu_last_syscall`, `rax_emu_icount` |
| Interrupts (effective on x86 engines only) | `rax_interrupt`, `rax_nmi`, `rax_can_interrupt` |
| Hooks | `rax_hook_add_code`/`block`/`intr`/`io_in`/`io_out`/`mmio_read`/`mmio_write`/`invalid`/`mem`/`syscall`, `rax_hook_del` |
| Context | `rax_context_save`, `rax_context_restore` |
| User mode (ABI 1.5) | `RAX_MODE_USER`, `rax_hook_add_syscall`, `RAX_STOP_SYSCALL`, `rax_emu_last_exception`, `rax_emu_last_syscall` |
| ARM configuration | `rax_arm64_pauth_configure`/`get_config`, `rax_arm64_fp_configure`/`get_config`, `rax_arm32_configure`/`get_config` |
| Stateless analysis | `rax_decode`, `rax_instruction_info`, `rax_analyze` (C++: `rax::decode`, `rax::instructionInfo`, `rax::analyze`) |
| Batch analysis (ABI 1.20) | `rax_decode_batch`, `rax_analyze_batch` |
| ARM system instructions | `rax_arm_system_info` |
| Scalar SMIR lifting | `rax_smir_lift_x64`, `rax_smir_lift_arm` |
| Full processes (ABI 1.8) | `rax_process_open_image`, `rax_process_close`, `rax_process_run`, `rax_process_set_cancelled`, `rax_process_stdin_feed`, `rax_process_output_read`, `rax_process_info_json`, `rax_process_mem_read`/`write`, `rax_process_context_read`/`write`, `rax_process_last_error` |
| Multi‑vCPU VMs (ABI 1.20) | `rax_vm_open`, `rax_vm_close`, `rax_vm_run`, `rax_vm_stop`, `rax_vm_mem_map`, `rax_vm_mem_read`/`write`, `rax_vm_vcpu_count`, `rax_vm_vcpu_reg_read`/`write`, `rax_vm_vcpu_reg_read_u64`/`write_u64`, `rax_vm_vcpu_last_exit`, `rax_vm_vcpu_kick` |

### Stateless instruction analysis

`rax_analyze` lifts one instruction without opening an engine or mapping guest
memory. It returns the same decoded control-flow/target summary as `rax_decode`,
plus normalized architectural-register reads/writes, memory access and effective
address characteristics, condition-code effects, and direct constant/register
results when SMIR proves them. Rich effects currently cover x86-64, AArch64,
RV64 and Hexagon; the summary explicitly distinguishes complete, partial and
unsupported results. x86 decodes in the code size the mode selects:
`RAX_MODE_64` (the default), `RAX_MODE_32`, or `RAX_MODE_16` (since ABI 1.5;
earlier versions decoded all x86 as 64-bit code, so `40 90` was one 2-byte
instruction rather than `inc eax`). 16- and 32-bit code decodes for length and
control flow only: `pc` is the offset in the code segment, relative targets
wrap to the operand size, far jumps and calls have no static target, and
`rax_analyze` reports the effects as unsupported. The decoder has one
exception: with an operand-size prefix (`66`), it wraps `LOOP`, `LOOPcc` and
`JCXZ`/`JECXZ` targets to the code size. The architecture wraps them to the
operand size, so compute these targets from the instruction bytes if you need
the architectural result.

For Hexagon, the analysis of a packet with PKTCOUNT support includes
the USR read and conditional reads and writes of `RAX_HEX_C(18)` and
`RAX_HEX_C(19)`. The enable bits, execution mode and exceptions determine
whether the increment occurs. The analysis also reports clock progression
through C15:14 (UPCYCLE) and C31:30 (UTIMER) on profiles that implement
them. A register transfer reports its explicit sources and destinations.

The effect list is caller-owned and uses normal two-call negotiation: pass a
NULL array and zero capacity to obtain the required count, then pass that many
`rax_analysis_effect` records. Every returned structure carries its fixed ABI
size/version and reserved zero fields; no Rust pointer or allocation crosses the
C boundary. An undersized non-NULL array receives a deterministic prefix and
returns `RAX_ERR_BOUNDS` with `RAX_ANALYSIS_TRUNCATED` set.

### Memory model

Memory is a set of non‑overlapping, page‑aligned regions backed by demand‑paged
anonymous mappings; you may map regions at **any 64‑bit address**. The opener
pre‑maps one default region so the simplest programs "just work"; you can unmap
or remap it (at least one region must always remain mapped). Host accesses
(`rax_mem_read`/`write`) succeed for any mapped range regardless of permissions.

Virtual accesses and `rax_mem_translate` follow the guest page tables on x86 and
AArch32 engines. System‑mode AArch64 engines use the virtual address as the
physical address, even when the guest MMU is on. To follow a guest mapping
there, walk its page tables with `rax_mem_read`. RV64, Hexagon and Cortex‑M
engines have no address translation.

### Registers

Each architecture has its own register‑id space. The header exposes both
**family macros** (e.g. `RAX_X86_GPR64(i)`, `RAX_ARM64_X(i)`, `RAX_X86_ZMM(i)`)
that give complete coverage, and **named aliases** (`RAX_X86_REG_RAX`, …) that
evaluate to the same numbers. Values are little‑endian, sized to the register's
natural width (`rax_reg_size`); vector registers are raw byte arrays. x86
sub‑register writes follow architectural semantics (writing `EAX` zero‑extends
into `RAX`; `AX`/`AL`/`AH` preserve the rest). Writing `RFLAGS`/`EFLAGS`/`FLAGS`
replaces flags the core would otherwise still derive from the last ALU result.

Hexagon V registers (`RAX_HEX_V(i)`, 128 bytes) can be written but not read:
`rax_reg_read` and `rax_vm_vcpu_reg_read` return `RAX_ERR_INTERNAL`. To inspect
one, let guest code store it to memory and read that memory with
`rax_mem_read`.

ABI 1.5 adds register ids for state the engine models but earlier versions did
not expose:

| Architecture | Ids | Notes |
|---|---|---|
| x86 | `RAX_X86_ST(i)`, `RAX_X86_REG_FPCW`/`FPSW`/`FPTAG`/`FOP`/`FIP`/`FDP`, `RAX_X86_REG_MXCSR` | ST(i) is stack‑relative in the exact 80‑bit format (10 bytes); writing it tags the register by its encoding; `FPSW` carries TOP; MXCSR writes with reserved bits return `RAX_ERR_ARG` |
| x86 | `RAX_X86_REG_KERNEL_GS_BASE`, `TSC_AUX`, `PKRU` | read by `SWAPGS`, `RDTSCP`/`RDPID`, `RDPKRU` |
| x86 | `RAX_X86_SEG_ATTR(i)`, `RAX_X86_REG_TR_ATTR`, `RAX_X86_REG_LDTR_ATTR` | VMX access‑rights layout (Intel SDM Vol. 3C, Table 26‑2); writing CS can select 64‑bit, compatibility, or legacy mode |
| AArch64 | `RAX_ARM64_REG_TPIDR_EL0` … `RAX_ARM64_REG_CNTV_CVAL_EL0` | thread pointers, banked `SP_EL0`/`SP_EL1`, EL1 exception/translation registers, generic timers |
| AArch32 | `RAX_ARM_D(i)` (D0–D31), `RAX_ARM_Q(i)` (Q0–Q15) | D0–D15 overlay S0–S31 |
| RISC‑V | `RAX_RISCV_V(i)`, `RAX_RISCV_CSR(n)`, `RAX_RISCV_REG_PRIV` | V0–V31 (16 bytes, VLEN 128); CSR *n* as the hart implements it, written with its WARL rules (`vl`/`vtype` are writable here; use `mstatus`/`mie`/`mip` rather than the `sstatus`/`sie`/`sip` views; an unimplemented CSR reports `RAX_ERR_REG`; so do `stvec` and `sscratch` until the guest has written them, `scause` and `stval` until the guest or a trap into S‑mode has set them, and always `satp`, because RV64 engines have no address translation); privilege 0, 1, or 3 (a user‑mode engine stays at 0); all saved in contexts |
| Cortex‑M | `RAX_CM_REG_SP`, `RAX_CM_REG_VTOR`, `CCR`, `SHCSR`, `CFSR`, `HFSR`, `BFAR`, `AIRCR`, `SHPR1`–`SHPR3` | SP is the active stack pointer; the System Control Block registers the core models (the System Control Space is not memory‑mapped) |

### Execution & stop reasons

`rax_emu_start(begin, until, timeout_us, count)` runs until the first stop
condition; `rax_emu_last_exit` reports why (`rax_exit.reason` is one of the
`RAX_STOP_*` values: count/until/timeout/stopped/hlt/io/mmio/exception/syscall/…).
The call returns `RAX_OK` for any clean stop and an error status only for an
unrecoverable fault. An unbounded run stops only at a guest event or an
explicit condition; a backend's periodic yield is not reported as a halt. A
vCPU that stopped in `HLT`, `WFI`, or `WFE` reports `RAX_STOP_HLT`;
`rax_emu_start` resumes it at `begin` (since ABI 1.5; earlier versions kept
it halted until a reset or restore). A system‑mode RV64 engine stops at
`ECALL` with `RAX_STOP_SHUTDOWN` (with `a7` = 93 and a nonzero `a0`, the
riscv-tests failure convention, `RAX_STOP_ERROR`) and at `EBREAK` with
`RAX_STOP_DEBUG`.

The engine an `arch`/`mode` pair selects owns no devices: every mapped byte is
ordinary memory (the RV64 core no longer claims `0x1000_0000` as a UART), and
the choice does not depend on the process environment (`RAX_MACHINE`, which
selects board vCPUs for full‑machine runs, is ignored).

### Hooks

Code hooks fire before every instruction. Block hooks fire at the first
instruction of a run and after the PC moves backward, or forward by more than 15
bytes from the address of the last instruction. A shorter forward transfer and a
jump to the same address do not start a new block. On Hexagon, falling through a
full four‑word packet (16 bytes) does start one. The `size` argument of both
is always 0; use `rax_decode` for the instruction length. Both require a
stepping‑capable backend. Interrupt, port‑I/O, MMIO, and invalid‑instruction
hooks service the corresponding exits and let execution continue (e.g. an
`io_in` hook supplies the value the guest reads). **Per‑access memory hooks**
(`rax_hook_add_mem`, filtered by `RAX_HOOK_MEM_READ`/`WRITE`/`FETCH` and an
address range) fire once for every data load, store, and instruction fetch the
guest makes, reporting the address, size, and value — ideal for watchpoints and
memory tracing. All callbacks receive the engine handle and may freely re‑enter
the API, including `rax_emu_stop`: memory accesses are recorded during execution
and dispatched at instruction boundaries, so no callback ever runs while the
engine is internally borrowed. Memory hooks work on x86, AArch64 and user‑mode
AArch32 engines; on the others `rax_hook_add_mem` returns
`RAX_ERR_UNSUPPORTED`. **System‑call hooks** (`rax_hook_add_syscall`) service
the system calls of a user‑mode engine; see below.

## Architecture capability matrix

| Architecture | `RAX_ARCH_*` | registers / memory / run | single‑step + code/block hooks | user mode (`RAX_MODE_USER`) |
|--------------|--------------|--------------------------|--------------------------------|-----------------------------|
| x86 / x86‑64 | `X86`        | ✅                       | ✅                              | ✅ 64‑bit and 32‑bit compatibility mode |
| AArch64      | `ARM64`      | ✅                       | ✅                              | ✅ EL0                       |
| RISC‑V (RV64)| `RISCV64`    | ✅                       | ✅                              | ✅ U‑mode                    |
| AArch32 / ARMv7 | `ARM`     | ✅                       | ✅                              | ✅ ARM/Thumb EL0 (ABI 1.7)   |
| Hexagon      | `HEXAGON`    | ✅ except V register reads | ✅ (per packet)               | —                           |
| Cortex‑M     | `CORTEXM`    | ✅ Cortex‑M4, no FPU     | ✅                              | —                           |

Every architecture supports the full register, memory, run, reset, and
context API, except that [Hexagon V registers](#registers) cannot be read. Every
architecture also supports instruction‑granular control (`count`/`until`,
code/block hooks, `rax_emu_step`; `rax_engine_supports_stepping` reports it).
Hexagon steps whole packets.

The ARM engines take exceptions architecturally through the guest's vector
table — AArch32 `SVC` and `BKPT` through SCTLR.V's vectors, Cortex‑M `SVC`,
`BKPT` (escalated to HardFault), and the UsageFaults (`UNALIGNED`,
`DIVBYZERO`, `INVSTATE`, and `INVPC` on a bad `EXC_RETURN`, escalated to
HardFault while SHCSR leaves them disabled) through `VTOR`. A memory fault is
returned to the host at the faulting instruction, which does not retire
(`RAX_ERR_FAULT` with `rax_emu_last_fault`, or the invalid‑instruction hook).
So are AArch32 words that RAX cannot decode and every UNDEFINED Cortex‑M
instruction. AArch32 `UDF` and refused FP/SIMD instructions enter the guest's
Undefined vector instead. When `rax_arm32_configure` selects a pre‑ARMv6 core
(`RAX_ARM32_PROFILE_V4` through `RAX_ARM32_PROFILE_IWMMXT2`), all other
undefined AArch32 instructions enter that vector too. `WFI`/`WFE` stop with
`RAX_STOP_HLT`, and a Cortex‑M lockup is an error.

`RAX_ARCH_CORTEXM` (since ABI 1.5) is a Cortex‑M4: the Armv7E‑M Thumb
instruction set with the DSP extension and the Armv7‑M exception model
(8‑byte frame alignment per CCR.STKALIGN, priority escalation, `EXC_RETURN`
through `BX`, `POP`, `LDM`, or `LDR`). It has no Floating‑point Extension —
FP instructions are invalid instructions and `RAX_CM_S(i)`/`RAX_CM_REG_FPSCR`
report `RAX_ERR_REG` — and its System Control Space (NVIC, SCB, SysTick) is
reached through the `RAX_CM_REG_*` registers, not memory: addresses in
`0xE000_E000` are ordinary memory. It is little‑endian and Thumb‑only;
`RAX_MODE_ARM` and `RAX_MODE_BIG_ENDIAN` are rejected. Its instruction
semantics are checked against QEMU's Cortex‑M4 (`tools/differential/isa/arm/cortex_m`).

## Threading & safety

An `rax_engine` handle is **not** thread‑safe: drive a single handle from one
thread at a time. The exception is `rax_emu_stop`, which any thread may call
during a run. A run ignores a request from before its start, so a watchdog that
can be early must repeat the request until the run has ended. The same applies
to `rax_vm_stop` and `rax_vm_run`. Distinct handles are independent and may run
concurrently on different threads.

An `rax_engine` starts no threads. The library starts one thread for each
process handle, one for each vCPU in a parallel `rax_vm_run`, and the workers of
a batch call that asks for more than one.

The library never takes ownership of caller buffers; all data
is copied. Every entry point validates its arguments, and a panic in engine code
is contained and reported as `RAX_ERR_INTERNAL` rather than crossing the FFI
boundary.

## Examples

See `examples/`:

- `x86_64_basic.c` — minimal open/load/run/read.
- `x86_64_hooks.c` — code + block hooks and stopping from a hook.
- `x86_64_step.c` — single‑stepping instruction by instruction.
- `x86_64_io.c` — servicing guest port I/O with hooks.
- `x86_64_memhook.c` — per-access memory read/write watchpoints.
- `x86_64_user.c` — user mode: servicing `write`/`exit` system calls, enforced page permissions.
- `mem_and_context.c` — sparse mapping, region enumeration, snapshots.
- `cpp_engine.cpp` — the C++ wrapper with a lambda hook, a context round‑trip, and a failed hook registration that releases its callback.
- `cpp_registers.cpp` — scalar/byte-buffer register agreement across host byte orders.
- `cpp_fault_recovery.cpp` — typed sparse fetch recovery with retirement checks.
- `cpp_user_arm64.cpp` — AArch64 EL0 with `hookSyscall`, `TPIDR_EL0`, `BRK` via `lastException()`, and `rax::decode`/`rax::analyze`.
- `cpp_user_arm.cpp` — AArch32 user mode with TLS, a system call, and a context
  restored in another engine.
- `cpp_process.cpp` — full processes from images in memory.
- `decode_flow.c` — control‑flow classes and targets from `rax_decode`.
- `cpp_instruction_info.cpp` — `rax::instructionInfo` in 16‑, 32‑, and 64‑bit code.
- `x86_64_smir.c`, `x86_64_vector_smir.c`, `arm_smir.c`, `cpp_arm_smir.cpp` — SMIR
  lifting.
- `pauth.c`, `arm64_fp.cpp` — AArch64 pointer authentication and optional FP/SIMD
  features.

## License

The C API wrapper is [MIT-licensed](LICENSE). See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the engine's third-party
components. Include both files when redistributing RAX binaries.

SDK and debug archives include these files. CMake installs them under
`share/licenses/rax`.


### Sparse guest execution and fault diagnostics (ABI 1.4)

`rax_emu_last_fault` / C++ `Engine::lastFault()` returns a versioned
`rax_fault_info`. Initialize `struct_size` and `version` before the C call.
Only `RAX_FAULT_UNMAPPED` with `RAX_FAULT_ADDRESS_VALID` identifies missing
physical backing eligible for an external map-and-retry operation. Its address
is the first inaccessible byte, which can be on the next instruction page.
Permission, invalid-instruction, and other faults must not be "recovered" by
mapping a guessed page. A width of zero means the backend cannot supply it.

The query does not clear error text. Host register/memory operations preserve
the record; run/step, reset, and context restoration clear it. Unknown query
versions and short output buffers fail without writing output; extension tails
remain untouched. Existing ABI structures and callback signatures are unchanged.
Code/block hooks remain **pre-execution** notifications, not proof of retirement.
`retired_instructions` counts completed steps in the last run/step, including
I/O stops where `rax_exit.value` has another meaning. Failed fetches/accesses
retire nothing; architecturally completed REP elements remain committed for
retry. Mapping changes preserve the cumulative `rax_emu_icount`; reset/context
restoration starts its count again at zero.

### User-mode execution (ABI 1.5)

`RAX_MODE_USER` runs guest code the way an operating system runs a process —
x86 CPL 3 in 64‑bit (`RAX_MODE_64`) or 32‑bit compatibility (`RAX_MODE_32`)
mode, AArch64 EL0, RV64 U‑mode, or AArch32 EL0 (ABI 1.7) — and makes the embedder that operating
system. It is the engine‑level counterpart of `rax-user`: librax traps system
calls and exceptions through that engine API. Full-process execution uses the
separate `rax_process_*` API described below.

```c
rax_engine_config cfg = {sizeof cfg, RAX_ARCH_ARM64, RAX_MODE_USER};
cfg.mem_base = 0x400000; cfg.mem_size = 0x10000;
cfg.mem_perms = RAX_PROT_READ | RAX_PROT_EXEC;      /* enforced in user mode */
rax_engine_open_config(&cfg, &e);
rax_hook_add_syscall(e, on_svc, &os, NULL);          /* X8 = number, X0.. = args */
rax_emu_start(e, 0x400000, RAX_NO_ADDR, 0, 0);
```

- **Address space.** Every guest load, store, and fetch is checked against the
  region's `RAX_PROT_*` bits. A violation or unmapped access fails the run
  with `RAX_ERR_FAULT` and a `rax_fault_info` of kind `PERMISSION` or
  `UNMAPPED` carrying the exact first inaccessible byte; the instruction does
  not retire, so `rax_mem_protect`/`rax_mem_map` and a retry resume it.
  Virtual accessors and `rax_mem_translate` apply the same checks; physical
  host access does not.
- **System calls.** `SYSCALL`/`SYSENTER`, `SVC`, and `ECALL` complete (and
  count as one executed instruction) with the PC at the resume address. The
  first syscall hook — `(engine, pc, insn, imm, user)`, `insn` a
  `RAX_SYSCALL_INSN_*` class, `imm` the `SVC` immediate — services the call
  through the register API; without one the run stops with `RAX_STOP_SYSCALL`
  (`address` = the instruction, `size` = its length, `port` = the class,
  `intno` = the immediate). x86 `SYSCALL` sets RCX and R11 architecturally.
- **Exceptions.** x86 IDT events (`#UD`, `#GP`, `INT n`, `INT3`, …), AArch64
  `BRK` and UNDEFINED instructions, and RV64 `EBREAK`, illegal instructions,
  and misaligned fetches or AMOs are not delivered through guest vector tables. The
  PC moves to the architectural return address and the interrupt hook
  receives the vector (x86 IDT vector, AArch64 `ESR_EL1.EC`, RISC‑V `mcause`)
  and may change the PC; without a hook the run stops with
  `RAX_STOP_EXCEPTION`. `rax_emu_last_exception` returns a versioned
  `rax_exception_info` with the raising PC, return PC, and syndrome (x86 error
  code, AArch64 ISS, RISC‑V `mtval`); initialize `struct_size` and `version`
  as for `rax_emu_last_fault`. An undefined instruction that stops the run is
  also reported as `RAX_FAULT_INVALID_INSTRUCTION`.
- **Environment.** Open and reset install the unprivileged state (x86: the
  Linux `execve` segments — CS `0x33`, or `0x23` in compatibility mode —
  `EFER.SCE`, SSE/AVX/AVX‑512 enabled). There are no asynchronous interrupts:
  `rax_interrupt`/`rax_nmi` return `RAX_ERR_UNSUPPORTED`. x86 `HLT` and other
  privileged instructions raise `#GP`; AArch64 EL1 system registers, RV64
  higher‑privilege CSRs, and the RV64 counters are UNDEFINED/illegal. Register
  writes are not privilege‑checked. Contexts record the mode, so a restored
  user‑mode context yields a user‑mode engine with its permissions.

Context format: ABI 1.5 introduced context format 2, whose x86 state keeps the x87
registers in their exact 80‑bit encoding. Current engines write the newer
formats described below. Contexts written by ABI 1.4 and
earlier (format 1, binary64 x87 registers) still restore, each register
widened exactly; ABI 1.4 libraries cannot read format 2.

AArch32 user engines reuse `rax::user::cpu::arm::A32UserCpu` with the C API's
mapped-memory adapter. ARM and Thumb interworking, IT state, SVC immediates,
FP/SIMD, and TLS follow that executor's implemented instruction set. This does
not imply complete Thumb-2 or NEON coverage. Big-endian user mode is rejected.
`RAX_ARM_REG_TPIDRURW` and `RAX_ARM_REG_TPIDRURO` are 4-byte host-accessible
registers; guest writes to TPIDRURO remain privileged. CPSR writes retain user
flags and ARM/Thumb state but cannot select a privileged mode or big-endian data.
BKPT reports exception class `0x38` and its immediate as the syndrome, matching
the AArch32 exception definition used by the Linux personality.

Unconfigured AArch32 user engines write context format 3 (introduced in ABI 1.7). It adds a
length-prefixed, 20-byte image of both TLS registers and the local exclusive
monitor after the generic emulator image. Memory-map reconstruction and context
restore preserve that state. Instruction-observation boundaries retain the
monitor; a syscall or exception clears it. AArch64 engines now use format 8 as described below; legacy format 4 remains readable.
Unconfigured system-mode AArch32 engines use format 5, retaining CP15/FP controls, all banked
registers, halt state, exclusive reservations, and backend instruction counts.
Memory-map reconstruction retains this backend state as well. Format 5 adds a
producer kind and length-prefixed backend record after the emulator image.
The public `rax_emu_icount` still restarts at zero after context restore;
the restored backend counter remains available to the CPU implementation.
RISC-V engines use format 6 and software x86 engines use format 7, as described
below. Existing format 1/2 inputs remain supported with their original retained
state. An older library cannot restore the newer context formats.

Cortex-M engines write context format 9 with producer kind 8 (`RAXCM001`).
This retains represented core state, NVIC/SCB/SysTick registers and pending
state, sleep/events, counters, pending core exceptions and the local exclusive
monitor. Context restore retains the raw backend counter while the public
`rax_emu_icount` observation starts at zero. Address-map reconstruction retains
core/controller phase and invalidates local exclusive rights; the removed
reservation range can therefore be unmapped. Legacy Cortex-M formats 1/2
remain readable with their original public-register projection semantics.
Private/public conflicts and malformed records reject before engine replacement.
This does not add a Floating-point Extension or shared-writer monitor coherence.


An explicit ARM32 profile selects **context format 11**. It records the
profile ID, feature bits and board selector before the user or system payload.
User engines include their implemented Jazelle or XScale/iwMMXt bank, TLS and
exclusive monitor. System engines use the existing full backend record.
Restore configures the replacement core before loading registers. Mapping
changes preserve the same state. Reset retains the selection and initializes
registers to their profile defaults. Restoring a legacy context without a
profile clears any previously selected profile. Legacy saves with nonzero
Jazelle controls or saved J bits require a fresh boot because the control bits
changed meaning.

ABI 1.19 adds 32-bit ARM pre-ARMv6 / ARM926EJ-S / Intel XScale / Wireless MMX
profile configuration (`rax_arm32_configure`, `rax_arm32_get_config`, C++
`configureArm32` / `arm32Config`), Jazelle DBX (`RAX_ARM_REG_JIDR`,
`RAX_ARM_REG_JOSCR`, `RAX_ARM_REG_JMCR`), XScale (`RAX_ARM_REG_XSCALE_CPAR`,
`RAX_ARM_REG_XSCALE_ACC0_LO`, `RAX_ARM_REG_XSCALE_ACC0_HI`), and Wireless MMX
(`RAX_ARM_WR(0..15)`, `RAX_ARM_REG_WCID`, `RAX_ARM_REG_WCON`,
`RAX_ARM_REG_WCSSF`, `RAX_ARM_REG_WCASF`, `RAX_ARM_WCGR(0..3)`) register IDs,
plus the optional `"arm_cpu"` Linux `rax_process_open_image` option (`"auto"` or
any 32-bit ARM core/ISA name such as `"arm926ej-s"`, `"armv4"`, `"armv4t"`,
`"armv5te"`, `"xscale"`, or `"iwmmxt2"`).

```c
rax_arm32_config arm32 = {0};
arm32.size = sizeof(arm32);
arm32.profile = RAX_ARM32_PROFILE_V5TEJ;
arm32.features = RAX_ARM32_FEATURE_VFP9_S;
arm32.board = RAX_ARM32_BOARD_VERSATILEPB;
rax_status status = rax_arm32_configure(engine, &arm32);
```

Extension register reads and writes require a profile that implements the
register. The host can set `JOSCR.CV` (bit 1) and `JMCR.JE` (bit 0)
independently. `JOSCR.CD` (bit 0) controls guest User-mode configuration
access. The board selector records the requested ARM926 profile and board
identity. Device emulation belongs to the full-system machine.

ABI 1.16 adds `rax_arm64_fp_configure` and `rax_arm64_fp_get_config` for the
software AArch64 optional FP/Advanced SIMD profile. The C++ methods are
`configureFp` and `fpConfig`. The 32-byte `rax_arm64_fp_config` has a caller-set
`size`, a `features` mask and six zero reserved words. The flags are
`RAX_ARM64_FEATURE_FP16`, `FHM`, `JSCVT`, `FCMA`, `FRINTTS`, `BF16`, `I8MM` and
`DOTPROD` (each name uses the same `RAX_ARM64_FEATURE_` prefix). FHM requires
FP16; BF16 selects the base level, without enhanced BF16 behavior.

```c
rax_arm64_fp_config fp = {0};
fp.size = sizeof(fp);
fp.features = RAX_ARM64_FEATURE_BF16 | RAX_ARM64_FEATURE_I8MM;
rax_status status = rax_arm64_fp_configure(engine, &fp);
```

The default v8.0 profile selects none of these optional capabilities. Configure
an idle engine before executing code that requires them; unknown flags,
incomplete FHM dependencies and nonzero reserved fields return `RAX_ERR_ARG`
without changing CPU state. Feature selection updates guest ID fields while
preserving registers, instruction counts, pending events and memory. CPACR/CPTR
permissions still apply. Reset preserves the selection and resets architectural
controls; context restore and memory-map reconstruction retain the selection.
`examples/arm64_fp.cpp` exercises the public C++ interface and C ABI.

ABI 1.15 adds AArch64 PAuth configuration and context format 4. The new
`rax_arm64_pauth_configure` / `rax_arm64_pauth_get_config` functions use a
32-byte, size-negotiated `rax_arm64_pauth_config`. The C++ equivalents are
`configurePauth` and `pauthConfig`. Unknown algorithms, profiles, feature bits,
and nonzero reserved words are rejected before changing state. Features remain
disabled until configured. Default selections resolve to QARMA5 with PAuth2,
FPAC, and FPACCOMBINE. Reset retains those selections and resets keys and
architectural controls; mapping changes preserve all exported state.

| Configuration field | Values |
|---|---|
| `features` | Bit 0: PACA; bit 1: PACG |
| `algorithm` | 0: default QARMA5; 1: QARMA3; 2: QARMA5 |
| `profile` | 0: default FPACCOMBINE; 1: Base; 2: PAuth2; 3: FPAC; 4: FPACCOMBINE |

Key enablement is separate from feature selection. Set the corresponding
SCTLR bits and HCR/SCR API/APK controls through the host register interface.
Guest instructions retain their architectural feature and privilege checks.
The ten 64-bit key halves begin at `RAX_ARM64_REG_APIAKEYLO_EL1` (`0x0413`);
additional control and banked registers end at `RAX_ARM64_REG_SPSR_EL3`
(`0x0433`). Existing identifiers and configuration structures are unchanged.
`examples/pauth.c` checks QARMA5 PACIA/AUTIA/PACGA known values.

With the `jit` feature on an AArch64 or x86-64 host, EL0 engines can compile a
hot PAuth instruction into a one-instruction native helper region. The helper uses
the engine's guest keys and returns faults at the same PC with no retirement.
Instruction-scoped memory recording retains direct stepping, including its
access trace. Other hosts interpret these instructions.

Legacy format 4 records mandatory keys, algorithm/profile, feature state, all modeled
system-register banks, banked SPs, and full modeled PSTATE, including BTYPE.
Legacy AArch64 format 1/2 inputs use a frozen decoder and are accepted only
when all SCTLR address-authentication enables are clear, because those formats
contained no keys. Missing extensions in format 4, unknown algorithm/profile
values, truncation, and trailing data are format errors. Older libraries cannot
read format 4. Current AArch64 contexts emit format 8, which additionally carries
the complete represented software core/adapter state, including pending faults,
ordered memory observations and physical reservation rights. Full context
restore copies RAM before reinstating these rights. Map reconstruction
invalidates an old reservation while retaining the other private state. Earlier
formats retain their original projection semantics. See
[the checkpoint contract](../docs/development/aarch64-checkpoints/README.md).
Full VM checkpoints use format 8 and reject older checkpoint
versions before decoding the changed CPU layout.

A system-mode AArch32 format-5 or format-11 context saved after WFI retains the halted
CPU and the following instruction address. The reader checks the halt flag
against the private CPU record before replacing the target engine.

| Assumption | Basis | Dependent behavior | Stress test / falsification probe | Status |
|---|---|---|---|---|
| A32-1: C API and process execution use the same instruction semantics. | Both use `A32UserCpu`; only memory storage differs. | ARM/Thumb execution and traps. | C API interworking/IT, privilege, SVC/BKPT tests plus existing executor tests. | Tested in the native C API suite. |
| A32-2: A host observation boundary is not a guest context switch. | Instruction stepping must permit LDREX followed by STREX. | Exclusive-monitor persistence. | LDREX, map an unrelated page, save/restore, then STREX must succeed; a trap must clear it. | Tested in the native C API suite. |
| A32-3: Context versions identify the retained state. | Explicit profiles use format 11. Defaults use 3 for user mode and 5 for system mode. Legacy 1/2 inputs retain projection-only semantics. | Context compatibility. | Legacy 1/2 tests, malformed/truncated format 5, and format-3 system-to-user restore tests. | New format-5 suite validation recorded in the audit ledger. |

### Native x86 instruction metadata (ABI 1.5)

`rax_instruction_info` and `rax::instructionInfo` expose a stateless projection
of RAX's native x86 decoder. There is no external decoder dependency. Mode is
explicit (`RAX_MODE_16`, `RAX_MODE_32`, `RAX_MODE_64`); zero selects 64-bit mode,
and a user-mode engine's `RAX_MODE_USER` mode is accepted as its code size.
`rax_decode` uses the same projection for x86. `ret` denotes near C2/C3 returns;
far returns and interrupt returns have distinct mnemonics. Return stack adjustment
includes the unsigned immediate cleanup. Instruction bytes are read anew per call.

Initialize `struct_size` and `abi_version`. The 576-byte v1 record contains the
unchanged 40-byte `rax_decoded`, inline strings and up to five 96-byte operands.
Larger caller tails remain untouched; smaller or unknown versions are rejected.
`BASIC_COMPLETE` means mnemonic/length/flow are represented; `OPERANDS_COMPLETE`
means explicit operands are represented, not implicit effects or full execution
semantics. Unsupported native metadata is not evidence of unsupported execution.
For unprojected encodings, `rax_decode`'s decoder for the same code size (the SMIR
projection in 64-bit mode, the legacy length decoder in 16- and 32-bit mode) can
supply length/flow with both completeness flags clear and `UNREPRESENTED` set.
Legacy modes never pass through the long-mode lifter. Unrepresented, invalid and truncated encodings never acquire
invented mnemonics. Consumers must inspect completeness flags.

The C API tests exercise prefixes, modes, truncation, memory/register branch
operands and size/version negotiation. The installed SDK consumer builds the C
layout guard and executes the C++ example with both static and shared libraries
on the existing platform matrix.

### Syscall observation (ABI 1.6)

`rax_emu_last_syscall` (`Engine::lastSyscall()` in C++) returns a versioned
`rax_syscall_info` record. Initialize `struct_size` and `version` to
`sizeof(rax_syscall_info)` and `RAX_SYSCALL_INFO_VERSION`. Check
`RAX_SYSCALL_VALID` before using the fields. The record captures the instruction
class, immediate, instruction address and length in bytes, and the architectural
resume PC before a syscall hook modifies registers. It describes the most recent
syscall in the current or last run/step, even when a hook serviced the call and
execution later stopped for another reason. A new run/step, reset, or successful
context restore clears it. It is transient observation state, not context data.
No guest ABI argument decoding or host OS syscall forwarding is implied.

The query copies a fixed 40-byte record in O(1) time and space. Existing
`rax_exit` layout and syscall-hook signatures are unchanged.

### Full processes

`rax_process_open_image` and `rax::Process` execute a Windows process using the
existing PE loader, thread scheduler, exception handling, and built-in DLL/CRT
services. PE32 x86 and PE32+ x64/ARM64 run on Windows, macOS, and Linux hosts.
ABI 1.17 accepts `command_line` for Windows guests. Supply the entire command
line, including the executable token when the guest parser expects it. This
preserves shell-specific quoting for programs such as `cmd.exe`. Use either
`command_line` (at most 32,766 UTF-16 code units, excluding NUL) or
`arguments`. The image and `guest_path` still select the executable.
ABI 1.9 also accepts `"personality":"linux"` for ELF x86-64, i386,
AArch64, AArch32 EABI and RV64. The closed Linux profile runs on Windows,
macOS and Linux; Windows requires the placeholder mapping APIs. ABI 1.10 adds
`"personality":"darwin"` for x86-64 and AArch64 Mach-O images on all three hosts.
Darwin accepts `"architecture":"x86_64"` or `"aarch64"` to select a Mach-O
slice. Omitted selection prefers x86-64 when present, then AArch64, identically
on every host for the default supplied profile. The architecture option is rejected for other personalities.
Linux and Darwin default to `/program`, `/`, and an empty environment;
`arguments` follows the executable's `argv[0]`. Supply ELF interpreters and
read-only files through the same image records using canonical POSIX paths.
Darwin uses those records for `/usr/lib/dyld` and shared caches too. Missing
interpreters fail during open. There is no host file, socket, process, or IPC
fallback in the default supplied profile.

Closed Linux supports anonymous `pipe` and `pipe2` descriptors, including
packet mode, blocking and nonblocking I/O, close-on-exec, and readiness through
`poll` and `epoll`. Buffers are guest-owned. A root process and its descendants
together reserve at most 64 MiB. Individual pipes default to 64 KiB and can be
resized up to 1 MiB. Programs can reopen these pipes through procfs descriptor links and `/dev/fd`.
Each open takes its own access mode and status flags. The opens share queued
bytes and see EOF or a broken pipe when the last relevant endpoint closes.

Closed Linux supports System V message queues, semaphore sets, and shared
memory segments in a private namespace shared by a root process and its
descendants. Separate sessions have separate namespaces, and a session's
shared-memory storage is bounded by its configured address-space budget.
Forked address spaces inherit shared-memory attachments. Processes created with `CLONE_VM` share
their attachment accounting. A semaphore undo list shared with
`CLONE_SYSVSEM` applies its adjustments when its last holder leaves.
`/proc/sysvipc/{msg,sem,shm}` exposes live records for that namespace.
A read from the beginning of a file captures the current records, and
reading sequentially continues through the same snapshot. Rewinding
refreshes it. Shared-memory residency uses the segment's backing
allocation. The guest reports zero swap bytes because it does not
track backing swap residency.

Closed Linux `getrusage`, `times`, and CPU clock queries measure CPU time
spent executing that guest's threads and system calls. `getrusage` reports
the guest's peak resident memory in KiB, including across `execve`.
`wait4` and `waitid` report a child's usage including descendants it
waited for. A wait with `WNOWAIT` leaves those totals with the child until
it is reaped. Process and thread `/proc` stat files report those CPU totals
in Linux clock ticks. Other resource counters remain zero.

Linux CPU timers use those guest clocks in the closed profile.
`ITIMER_VIRTUAL` counts guest user execution and `ITIMER_PROF` also
counts guest system calls. A POSIX timer on a guest thread's CPU clock
counts only the selected thread, even when a different thread sets the
timer or consumes its signal. When that clock's thread exits,
`timer_gettime` reports a zero setting and `timer_settime` returns `ESRCH`.

Closed Linux programs can reopen captured streams through `/proc/self/fd/N`,
`/proc/thread-self/fd/N`, `/dev/fd/N`, and the standard `/dev/std*` aliases.
The new descriptor shares the captured byte stream and has independent status
flags. Input remains read-only and output remains write-only.

ABI 1.11 adds `"native_runtime":true`. It explicitly selects read-only installed
runtime files on the matching host OS: Linux library roots and optional
`/etc/ld.so.cache`, macOS `/usr/lib/dyld`, installed split shared caches and
on-disk Mach-O dylibs in system library roots, or Windows architecture-matched
system DLLs and the installed API-set namespace.
No separate sysroot is required for those dependencies. Explicit supplied files
retain precedence. On Darwin, omitted architecture selects the host ABI in this
mode; an explicit architecture still selects that slice. Console capture and
the denial of general host filesystem, sockets, processes and IPC remain in
force. Inspection reports `capabilities.native_runtime`; this is a selected
mode, not a guarantee that every runtime API or application is supported.

On Linux, native runtime selection includes the installed system include
directory at `/usr/include`. Compilers can read these headers through the
guest filesystem. The directory is read-only, and its symbolic links must
resolve within the selected include tree.

The installed macOS runtime accepts libxpc framework image registrations
from closed guest processes. A lookup in the process's domain can start an
application-scope service from a registered system framework. Both the service
manifest and executable must come from the installed read-only mounts.
The service runs as a separate guest process and receives its Mach endpoint
through the guest bootstrap server. The service's subsequent startup still
depends on the guest support for its sandbox and other OS facilities.
A guest process can also check in a service name of its own, which the other
processes of its session can look up.

The installed macOS runtime exposes system sandbox profile files directly
under `/System/Library/Sandbox/Profiles` as read-only data. This lets guest
libsystem read a named profile and its imports. Applying a compiled sandbox
policy in the guest kernel remains unsupported.

On macOS, regular files in the installed runtime report their metadata from
the retained read-only backing. Size and allocated 512-byte blocks remain
distinct. Device, inode, generation, and link count use the guest namespace.
Explicit supplied files use their virtual metadata.

Closed Darwin processes can initialize libdispatch's workqueue and schedule
worker threads through the guest scheduler. Workqueue state and thread
execution stay inside the emulated process. The workqueue `kevent_qos` path
accepts guest event filters and rejects filters that require host observation.
The `kevent_id` workloop path applies the same filter policy.

On macOS, installed compiled terminal descriptions are available under
`/usr/share/terminfo` through a confined read-only mount. Terminal lookup
uses the host entries for the single-character and hexadecimal directory
layouts. Explicit supplied paths retain precedence.

The closed macOS runtime also selects the installed encoding and character
mapping databases under /usr/share/i18n. Both mounts are read-only.
Guest libiconv uses the selected tables for character conversion.

Darwin programs can reopen live guest descriptors through `/dev/fd/N` and
the `/dev/stdin`, `/dev/stdout`, and `/dev/stderr` aliases. The reopened
descriptor shares the existing open file description and retains its access
constraints. Spawn file actions look up names against the caller's table and
reopen the corresponding slot in the child's table. Reading `/dev/fd` lists
the guest's currently open descriptors with devfs directory offsets. Explicit
supplied paths retain precedence.

On Linux, native runtime selection includes installed Perl modules, generated
Perl sources, and Unicode version data under `/usr/share/perl` and
`/usr/share/perl5` when present. These read-only mounts follow version
symlinks within each module root. Architecture-specific Perl extensions use
the selected Linux library roots.

Linux native runtime selection reads installed executable ELF images and
scripts with valid shebangs under the distribution's `/bin`, `/usr/bin`,
`/sbin` and `/usr/sbin` for guest child execution. These read-only mounts resolve
files within the selected directories. Script interpreters are loaded
inside the guest. Explicit guest images retain precedence.

On macOS, native runtime selection also exposes installed Perl source modules
and their Mach-O extension bundles below /System/Library/Perl. The mount is
read-only and resolves files within that system tree. Explicit supplied files
can override the installed modules.

The installed Ruby runtime selects standard-library sources, default gem
specifications and Mach-O extension bundles from the versioned system Ruby
framework. The installed Ruby regex, JSON, and SHA-256 checks matched native
ARM64 and Rosetta x86-64 runs with the default gem startup, using no SDKROOT
override.

macOS native runtime selection exposes executable Mach-O images and scripts with
valid shebangs from the installed `/bin`, `/usr/bin`, `/sbin` and `/usr/sbin`
directories through read-only mounts. Child programs and script interpreters
execute inside the guest, and explicit guest images retain precedence.

On Linux and Darwin, native-runtime sessions start with a private guest
/tmp. A session can create named directories and create, read, append,
truncate, and unlink regular files anywhere in that tree. It can create
symbolic links, read their target bytes, and follow relative and absolute
targets within its guest namespace. Hard-linked names share file contents,
inode metadata, and link counts. Directory
descriptions support listing and rewinding, including entries created since
the last scan. A session can remove empty guest-created directories. Open
descriptors keep their original identity through removal and recreation of
the same name. On Linux, reopening through `/proc/self/fd` or `/dev/fd`
keeps that inode and starts an independent file offset. Procfs reports the
current pathname after a rename and appends ` (deleted)` after unlink.
A process holding a removed working directory can still reach
its parent. Creation inside the removed directory fails. Replace, exclusive
and exchange renames operate on regular files, links and directories in the
workspace. Open descriptors keep their inode, and an open directory's current
path follows ancestor moves.
The namespace is shared within the guest process family and discarded on
session close. It holds up to 16 MiB of logical file data and link targets and
1,024 guest-created entries. An alias uses an entry without duplicating
the inode's data. Supplied files and selected runtime libraries stay
read-only. Linux and Darwin report the private workspace's writable capacity
through path and descriptor filesystem queries. Workspace operations use
guest memory. Writable shared mappings of workspace files are coherent with
descriptor I/O. Whiteouts are not supported.

Windows associates a supplied main image with an installed backing file when
its guest path identifies a file in the selected system directory and its bytes
match that file exactly.

Native selection on a different OS returns `RAX_ERR_UNSUPPORTED`; unavailable
files, unsupported image/service encodings and unimplemented kernel operations
return explicit errors rather than selecting built-in Windows DLLs. Ordinary
native Windows Win32/CRT startup and broader NT APIs remain incomplete. The
supplied-only default and exported C structures/prototypes are unchanged.

```cpp
rax::Process process(executable_bytes,
    R"({"guest_path":"C:\\sample.exe","memory_bytes":134217728,
         "slice_instructions":4096,"console_capacity":1048576})");
process.feedStdin(input.data(), input.size());
auto result = process.run(10000, 1000000); // turns and microseconds
std::string snapshot = process.infoJson();
auto output = process.readOutput(RAX_PROCESS_STDOUT, 1048576);
```

See `examples/cpp_process.cpp` for a complete executable example. Supplied DLLs
use `rax_process_image` records (or `rax::Process::Image`), containing guest paths
and copied bytes. The default profile denies guest disk operations and host dependency
searches; native runtime selection is a separate read-only dependency grant. stdin/stdout/stderr are bounded captured streams. Input exhaustion is
EOF. The guest can receive input again after the caller appends it; pending
asynchronous console reads are not implemented by this finite-input profile.

`run` reports budget exhaustion, blocked threads, persistent cancellation,
timeout, process exit, or an emulator/personality failure. The last two are
terminal and cached. A nonzero guest exit code is distinct from an API error.
Turn and time limits are checked at scheduler boundaries: a turn is not an
instruction, and the deadline is cooperative rather than hard preemption.
`setCancelled(true)` may overlap execution; clear it explicitly to resume.

Inspection schema 1 contains threads, base Windows CONTEXT availability, modules,
half-open memory mappings, guest committed-memory use, console counts, and
capabilities. Addresses are hexadecimal strings. Memory writes preserve guest
permissions, commit no bytes on an access fault, and invalidate native code
caches. Context writes use the existing architecture-specific validated Windows
CONTEXT restoration; extended XSAVE components are not exposed by that format.
Linux contexts instead use little-endian `NT_PRSTATUS` integer regsets
(216/68/272/72/256 bytes for x86-64/i386/AArch64/AArch32/RV64), validated and
committed transactionally. Inspection labels the format as `linux_prstatus`,
reports the loaded program and resident bytes, and includes signal termination
details: the signal's number and name, its `si_code` and that code's name, the
PC, and the fault address. Signals return terminal `FAILED`; normal Linux exits retain the low
8 bits. Darwin uses `darwin_thread_state64`: Mach integer thread-state flavor
4 (168 bytes) for x86-64 or flavor 6 (272 bytes) for AArch64. Its inspection
reports the loaded Mach-O entry/header, thread suspend counts and control ports,
resident bytes, and signal number/name/PC/core flag. Darwin context writes are
transactional and retain Mach flag-validation semantics. Guest thread IDs must
fit the process API's 32-bit ID field; inspection returns `BOUNDS` on overflow.
Normal Darwin exits also retain the low 8 bits; signals report `FAILED`.
Darwin thread inspection includes saved `exception_state` registers. AArch64
reports `far` and `esr`. x86-64 reports `fault_address`, `trap_number`, and
`error_code`. Addresses use hexadecimal strings. The registers retain the
thread's saved state across subsequent execution.
These contexts omit FP/vector state. No whole-process checkpoint or fork is
advertised.

Every handle owns a dedicated runtime thread, which constructs and destroys all
thread-affine personality state. Calls may originate on different caller threads
but must be serialized except cancellation. Concurrent ordinary calls fail with
`RAX_ERR_STATE`; close requires all calls to have returned. No native caller
callback or caller buffer is retained. API failures have thread-local diagnostic
text available through `rax_process_last_error`; guest failures have a diagnostic
in inspection JSON. Query/fill lengths include a trailing NUL for text/JSON and
exclude it for binary context data. Failed short fills preserve the destination.

Limits and defaults are specified beside the C declarations in `include/rax.h`.
The guest memory bound excludes parser buffers, supplied image storage, runtime
bookkeeping, and the owner thread's host stack. Loading is bounded by input sizes,
not by the later run deadline. The full-process ABI assumes finite console input
and immutable supplied dependencies (P1/P2 in `docs/embedding.md`). Linux and
Darwin sessions with `native_runtime` can write to a private workspace that is
discarded on close. A persistent writable disk and persistent asynchronous
console reads require additional APIs.

### Scalar SMIR export

`rax_smir_lift_x64` exports one AMD64 instruction into caller-owned,
versioned, pointer-free operation records. It preserves operands, widths,
address calculation, flag updates, instruction provenance, and control flow.
Unsupported semantics and insufficient output capacity publish zero usable
operations. `rax_smir_instruction.flags == RAX_SMIR_COMPLETE` together with
`RAX_OK` is required before consuming a fill result.

C API 1.13 adds the BT/BTS/BTR/BTC scalar operations. Memory forms retain their
load/store sequence and commit CF after the update; locked memory operations
remain rejected when they cannot be represented atomically. The ABI record
layouts and scalar SMIR ABI version remain unchanged. See
`examples/x86_64_smir.c` for a bounded C consumer.

C API 1.14 extends the same pointer-free records with operand kind 4 (XMM0..15)
and a bounded legacy 128-bit subset: moves, loads/stores, lane insert/extract,
MOVD/MOVQ, XOR, and temporary broadcast. Alignment checks remain explicit and
ordered before memory effects. Lane indices and widths are retained. An XMM
write preserves the backing state above bit 127. VEX/EVEX, MMX and floating-point
arithmetic remain unsupported; rejection and capacity failure publish no prefix.
This extension does not rename the existing `rax_smir_lift_x64` entry point or
change any record layout. Old consumers must continue rejecting unknown operand
kinds/opcodes/widths rather than treating a complete record as a known operation.

RISC-V system and user engines write context format 6. It retains the configured
ISA, LR/SC reservation, raw counters and pending backend events across context
restore and memory-map rebuilds. The older formats 1/2 remain readable with their
original register-projection semantics. `rax_emu_icount` starts at zero after
restore while the underlying hart retirement state is retained.

Software x86 system and user engines write context format 7. It preserves XCR0,
the selected ISA capabilities, private descriptors and pending user traps,
input-completion state, deferred native exits, the raw backend instruction count,
and complete immutable BIOS media when attached. Memory-map reconstruction
retains that state; reset retains ISA and BIOS configuration while clearing
execution state. Format 7 appends the backend record and a length-prefixed
resource section before the existing memory-region table. Restore validates
complete media and matching CPU projections before replacing the engine.
Legacy x86 formats 1/2 retain their original projection-only behavior.
`rax_emu_icount` starts at zero after restore and remains cumulative across
mapping changes. See [software x86 checkpoint contexts](../docs/development/x86-backend-context.md)
for the wire format and verification limits.


Hexagon engines write context format 10 with producer kind 9
(`RAXHX006` through `RAXHX010` for flat guests).
The record includes packet-entry and working registers, forwarding state,
pending input, deferred RAM writes, undelivered MMIO outputs, packet counts,
clock grants, Qtimer phase, the FP trap phase and the address and width of a live LL/SC reservation.
The runtime publishes that reservation with restored RAM. Overlapping CPU
stores and `rax_mem_write` invalidate it even when the bytes are unchanged.
A mapping change preserves the reservation only if every reserved byte
keeps the same live backing and no writer intervenes. Images before `RAXHX004`
with a live reservation lack its width and fail admission.

Pending scatter-adds retain the addends and use live RAM at retirement.
A returned output counts as delivered. Suspended packets retain their
admitted words, forwarded vector inputs and selected new-value source even
if guest code or data changes. Images before `RAXHX005` cannot resume
unissued normal words. The reader still accepts a retained final duplex
slot. The ISA and byte order must match.
Both the raw packet total and guest C19:18 survive restoration while
`rax_emu_icount` restarts at zero. A suspended PKTCOUNT transfer takes
effect once when the packet finishes, including an increment that
carries into the untouched half.
Incompatible pending RAM bindings reject before engine replacement. Legacy
formats 1/2 retain projection-only semantics. See [Hexagon checkpoint
compatibility](../docs/development/hexagon-checkpoints/README.md) for the
limits on in-flight packets and untracked memory aliases.

Hexagon host register overlays and PC updates preserve private state at a
packet boundary. During a pending packet, an identical public-state write or
same public-PC retry is a no-op; a changed register image or PC rejects before
mutation. Finish the pending packet before making such edits. Explicit legacy
`set_state` retains its separate projection/reset semantics.

### ARM scalar SMIR export (ABI 1.18)

`rax_smir_lift_arm` exports bounded AArch64/AArch32/Thumb lifter output through
unchanged pointer-free SMIR record layouts. ARM registers occupy operand bank 5;
A32 r13/r14 remain IDs 13/14. Shifted and extended sources become explicit scalar
operations. CMN and pair load/store operations have additive opcode IDs 57..59.
Pair widths are per element and retain the underlying SMIR fault/order contract.
Multiply-accumulate operations are expanded into scalar multiply plus add/subtract
with an explicit temporary and the original read-before-write order.

A32 conditional data/call/return instructions begin with GUARD_CC (opcode 60).
Evaluate its condition against entry NZCV once: false suppresses the complete
body, memory faults, writeback, flag/link writes and header control flow, then
continues at header.fallthrough. This is C API instruction framing around the
strict unconditional SMIR body; upstream engine/JIT predication is unchanged.
Unknown guards must be rejected, never treated as a destination-value select.

The C API also supplies strict shared-SMIR bodies for unshifted register and
expanded-immediate TST/TEQ/ANDS/ORRS/EORS/BICS. N/Z are selective updates; V is
preserved. Non-rotated immediates preserve C, rotated immediates set C from bit
31, represented through inverse SMIR CF. Other register-shifter carry cases
remain rejected. Interpreter/native differential tests cover every input NZCV
combination. A32 interworking calls retain explicit flow kinds 12/13 and the
target state tag; consumers must preserve or reject a state change.

Only little-endian modes are currently exported. Unliftable instructions,
unrepresented operations, invalid modes, and insufficient capacity fail explicitly;
no partial operation prefix is consumable. A COMPLETE size query reports required
capacity without publishing operations. C++ consumers can use `rax::liftArm`.
The high auxiliary PC_RELATIVE bit records origin dependence verified by lifting
at a second origin; it never changes concrete operands or addresses.

Pass `RAX_ARCH_ARM` together with `RAX_MODE_THUMB`. The function does not check
`arch` in that mode: it lifts the bytes as Thumb for every other value too.

See `examples/arm_smir.c` and `examples/cpp_arm_smir.cpp` for compiled consumers.

`rax_arm_system_info` is a separate, non-executable query for conservative GPR
clobbers at recognized A64/A32 system instructions. Its UNKNOWN_EFFECTS flag is
always set: privilege, exceptions, mode changes, translation, system state and
memory behavior remain unknown. It does not convert a rejected SMIR lift into
a successful one. The query also handles native metadata gaps for SYSL's Rt
and the two exact MSR SPSel immediate encodings. Some missing A32 read metadata
is conservatively reported as read-all. A consumer that proceeds past these
instructions must state its system-context assumptions explicitly.

### Multithreading, Multi-vCPU VMs, and Parallel Batch Oracle (ABI 1.20)

ABI 1.20 adds three thread-safe capabilities and two process options while
preserving full binary compatibility with earlier 1.x consumers:

1. **Cross-thread `rax_emu_stop`**: `rax_emu_stop(engine)` is now explicitly
   thread-safe via atomic stop flags and `VcpuKick::STOP` signaling, allowing a
   watchdog or UI thread to interrupt `rax_emu_start` / `rax_emu_step` without
   holding exclusive access to the engine handle. `rax_engine_close` refuses to
   free a handle that is still actively executing on another thread.
2. **Multi-vCPU VM handle (`rax_vm_*` / `rax::Vm`)**: `rax_vm_open` creates
   `1..=64` vCPUs sharing one coherent physical memory space (with shared atomic
   RAM and exclusive-monitor coherence). `rax_vm_run` executes all vCPUs
   concurrently on 1:1 OS threads (`RAX_THREADING_AUTO` / `RAX_THREADING_PARALLEL`)
   or deterministically round-robin (`RAX_THREADING_DETERMINISTIC`).
   `rax_vm_stop` and `rax_vm_vcpu_kick` are thread-safe from any thread. A
   parallel vCPU looks for a stop and the timeout after every 262,144
   instructions at the latest. An instruction that takes the guest to an
   exception handler instead of completing counts toward `max_insns_per_vcpu`,
   too. A kick
   does not restart a vCPU that halted during the current `rax_vm_run`, and it
   delivers no interrupt. `rax_vm_mem_write` ends the exclusive reservations that
   it overlaps, and the next run executes code that it replaced.
3. **Parallel batch oracle (`rax_decode_batch` / `rax_analyze_batch`)**:
   Stateless multi-threaded static decode and SMIR effect summary analysis over
   disjoint caller buffers with exact input-order preservation. `threads == 0`
   and `threads == 1` both run on the calling thread, so pass the worker count
   explicitly for parallel work.
4. **Process JSON options**: `rax_process_open_image` accepts optional
   `"threading_mode"` (`"auto"`, `"parallel"`, or `"deterministic"`) and
   `"cpus"` (`1..=64`) fields across Linux, Darwin, and Windows personalities.
   A process session runs one guest thread at a time in every mode.
   `threading_mode` (default `"deterministic"`) changes only the default CPU
   count and, for Linux and Darwin, how an execution slice is bounded. `cpus`
   sets the number of CPUs that the guest sees.
