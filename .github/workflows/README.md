# rax CI

A layered validation matrix that spreads rax's suite across as many
GitHub-hosted OS × CPU-architecture combinations as the platform offers, plus a
build sweep over many more ISAs via cross-compilation.

## Workflows

| Workflow | Trigger | What it does |
|---|---|---|
| [`licensing.yml`](licensing.yml) | push, PR, dispatch | Resolves locked Cargo dependencies, then checks crate contents, license/notice synchronization and packaging regressions on Linux/macOS/Windows. |
| [`ci.yml`](ci.yml) | push, PR, dispatch | Fast gate. Checks [source growth and workspace dependencies](../../docs/development/repository-migration.md#structural-checks), compiles each guest, ISA package and personality alone, tests the standalone ASL parser, requires `rustfmt` + `clippy`, then **build all targets** and run a **core test slice**, including EVEX masking/JIT regressions, Arm guests on the x86-64 JIT, Linux process recordings, and Windows process fixtures, on the declared native platforms. |
| [`full-suite.yml`](full-suite.yml) | nightly, dispatch | Most registered test targets that need no external oracle, sharded by test binary across parallel jobs, on the declared Linux/macOS native platforms; runtime prerequisites can still cause self-skips. The other targets run in `ci.yml`, `differential.yml`, `kvm.yml` or `microkernel.yml`. No workflow runs `arm926_boards`, `pgo_build_script` or `pgo_script_safe`; the [CI check](../../tools/ci/structure/repository.py) records the reasons. A separate job boots the bundled AArch64 Linux guest with one and four CPUs on x64 and arm64 Linux, and fails unless native code ran. |
| [`cross.yml`](cross.yml) | push, PR, nightly, dispatch | **Cross-compile** the core to many CPU architectures (build-only) to guard portability. |
| [`differential.yml`](differential.yml) | nightly, dispatch | Installs the **QEMU/llvm-mc/clang oracles** so the differential harnesses actually diff (they skip otherwise). One job per guest arch. The AArch64 and RISC-V comparisons still skip, because the [oracles can't be built](../../docs/development/repository-migration.md#native-coverage) with the installed packages. |
| [`ebpf-validation.yml`](ebpf-validation.yml) | push/PR (eBPF paths), weekly, dispatch | Runs the **eBPF/SBPF oracles live** on the direct CPU and SMIR (`bpf_conformance`, pinned Anza `solana-sbpf`, the runner's arm64 kernel, the pinned s390x kernel under QEMU and its verifier) and discharges the **Kani proofs** in 14 shards. Pull requests run the conformance, Anza and kernel execution jobs; the kernel verifier job and the Kani proofs run only on pushes, weekly and on dispatch. |
| [`kvm.yml`](kvm.yml) | push (kvm paths), nightly, dispatch | Enables `/dev/kvm`, gates the **KVM backend** + release build, and retains host-dependent silicon differentials as nightly diagnostics. |
| [`sanitizers.yml`](sanitizers.yml) | nightly, dispatch, workflow changes | **ASan/TSan** on a core slice + a **stable/beta/nightly** toolchain sweep. |
| [`microkernel.yml`](microkernel.yml) | every push, PR, dispatch | Builds the **bare-metal microkernel test suite** for **x86_64, AArch64, ARMv6 and ARMv5TEJ** (nightly + build-std) and **boots five machine configurations** with the emulator at optimization level 1, asserting `RESULT PASS` and an identical cross-arch n-body checksum. |
| [`windows-userland-library.yml`](windows-userland-library.yml) | push, PR (source paths), dispatch | Runs the unfiltered `rax-user-windows` library on Windows Server 2022 and 2025. The receipt records the package, commit, test counts and ntdll identity. Separate steps exercise the other engine libraries, `rax-vm` with two test threads, and the root library with `smir_components`. |
| [`windows-installed-process.yml`](windows-installed-process.yml) | push, PR (source paths), dispatch | Runs the installed `cmd.exe /d /c ver` through the closed C API on native Windows x64 and ARM64, and compares the exit status and both output streams to the native process. |
| [`linux-installed-musl.yml`](linux-installed-musl.yml) | push (process paths), dispatch | Runs installed Linux programs, including musl ones, through the closed process API on a native x86-64 runner. |
| [`windows-directory-events.yml`](windows-directory-events.yml) | push, PR, dispatch | Compares directory queries that signal an event on completion with native Windows on x64 and ARM64. It does not test change notifications. |
| [`windows-exception-profile.yml`](windows-exception-profile.yml) | push, PR (service paths), dispatch | Observes exception entry, control flow guard and kernel services on native Windows Server 2022 and 2025, and compares the closed services with them. |
| [`windows-clock-profile.yml`](windows-clock-profile.yml) | push, PR (profile paths), dispatch | Records the native clock profiles of Windows Server 2022 and 2025. |
| [`darwin-trace-policy.yml`](darwin-trace-policy.yml) | push (policy paths), dispatch | Observes which processes macOS lets a debugger trace, and tests the parser of the observations. |
| [`native-intel-hvf-checkpoint.yml`](native-intel-hvf-checkpoint.yml) | dispatch | Runs **native HVF guests** on a hosted Intel Mac: pending MMIO in checkpoints, private paging and a multiprocessor ISO boot. |
| [`native-intel-hvf-mmio.yml`](native-intel-hvf-mmio.yml) | dispatch | Runs the Intel **HVF backend** natively with one selected MMIO, MSR or instruction profile. |
| [`native-intel-hvf-availability.yml`](native-intel-hvf-availability.yml) | dispatch | Observes which Hypervisor.framework controls the hosted Intel Mac offers. It does not run the RAX backend. |
| [`native-kvm-lapic-phase.yml`](native-kvm-lapic-phase.yml) | dispatch | Measures the native KVM timer count just before a one-shot LAPIC timer fires. |
| [`capi-release.yml`](capi-release.yml) | `v*` tags, PR (engine, C API and packaging paths), dispatch | Five mandatory native SDKs plus seven experimental candidates (Windows ARM64, two native musl, four GNU/Linux cross targets executed under QEMU). Publishes validated tags after mandatory lanes pass; only fully tested candidate artifacts are included. |

The all-target build, library, core test and sanitizer jobs use one Cargo
build job to keep library and test compilation from peaking together. The
library, core, address sanitizer and toolchain suites run tests serially because
simultaneous full-backing checkpoint captures can exhaust runner memory.
Library, core test, sanitizer and toolchain jobs have a six-hour limit including
compilation. All-target builds have 150 minutes on macOS and 75 minutes
on Linux.
The library runs include ignored tests, except those named `measure_...`,
which print times and check nothing. Name such a test accordingly.
AddressSanitizer runs the entire `rax-user-windows` test library on one Linux runner.
A second Linux runner runs the rest of the library, then the unfiltered
x86-64, assembly, ARM and SMIR component integration binaries.

## Platform coverage

RAX requires 64-bit targets, except wasm32. The patched memory dependency
supports Windows; `capi-release.yml` builds and runs the interpreter C API on
Windows MSVC. Windows x86-64 also builds with `smir-jit`, and `ExecMem` maps
native code there with `VirtualAlloc` and `VirtualProtect`. Many host JIT tests
assume a Unix host, though. The Windows lanes therefore use
`--no-default-features --features all-guests,all-personalities`, and the broader
ISA/JIT core matrix below remains Linux/macOS only.

The patched memory dependency also has a wasm backend, the one 32-bit host it
admits. `cross.yml` builds wasm32-wasip2 and wasm32-unknown-unknown without
default features as experimental, build-only lanes. Wasm has no executable
mappings (`ExecMem` reports `Unsupported`), so with `smir-jit` native regions
fall back to interpretation. The Linux personality refuses
to spawn on wasm. wasm32-unknown-unknown has no clock, so `rax::host::time`
substitutes a logical clock for `std::time`, whose `now` panics there;
`std::thread::sleep` and other blocking waits still panic on that target, so
WASI is the runtime target.

Native run/build (GA runners, pinned — `macos-latest` is mid-migration in 2026):

| OS | x64 | arm64 |
|---|---|---|
| Linux | `ubuntu-24.04` | `ubuntu-24.04-arm` |
| macOS | `macos-15-intel` | `macos-15` |

Cross-compiled (build-only, 64-bit): aarch64 (gnu/musl), riscv64gc, ppc64,
ppc64le, s390x, x86_64-musl, and best-effort tier-3 (sparc64, mips64/mips64el).
Experimental build-only wasm: wasm32-wasip2 and wasm32-unknown-unknown.

## Design notes

The default workspace test set includes the engine libraries. Windows native
probe scripts select `cargo test -p rax-user-windows --no-default-features --lib`
so their test counts come from one binary. Other workspace libraries can report
zero matching tests for the same filter. The Windows
owning-library lane tests `rax-user-windows` in its own step and the other
crates in later steps, which binds the receipt to a single binary. The thread sanitizer selects
`sync::` in the core package, `atomic_ram::`, `code_pages::` and
`reservations::` in the memory package, `storage::io_pool::` in the device
package and the physical publication test in `rax-checkpoint`. A separate
command selects `sched::` and the overlapping worker pool test in
`rax-user-core`. A third command runs the `concurrency_*` integration targets
serially. The process embedding
runner tests address spaces and supplied filesystems in `rax-user-core`, guest adapters in
`rax-user-cpu` and all three OS personalities directly. The debugger lane enables `rax-memory/debug` to cover scatter writes.

- **Feature gating is per-platform and deliberate.** `kvm` is Linux/x86-only and
  needs `/dev/kvm`; `smir-jit` adds a W^X runtime for Unix and Windows with
  x86-64 and AArch64 host backends. Linux and Apple Silicon portable lanes enable
  `smir-jit`; Intel macOS portable lanes omit it. `x86_64-suite` is enabled
  throughout this core matrix so the gated x86-64 binaries compile. The
  workflow matrices define the exact feature selections.
- **Why `cargo test`, not `cargo nextest`.** nextest runs each test in its own
  process. Plain `cargo test` groups generated cases within a process, and
  the workflows shard by explicitly registered integration-test binary with
  repeated `--test` flags. External differential targets — `arm_diff`,
  `differential`, `diff_fuzz`, and the EVEX diff — live in the `differential.yml` / `kvm.yml` lanes. Note that
  `neon_sweep.rs` / `sve2_sweep.rs` / `aarch32_sweep.rs` in
  `tests/generated/arm/oracle_cases/` are **data tables** (`pub static
  ..._SWEEP`) `include!`d by the Arm differential suites, not standalone tests,
  so they are never selected with `--test`.
- **Test builds stay on the dev profile.** The release profile's `lto = "fat"` /
  `codegen-units = 1` would blow compile time and RAM on the giant generated
  tables. The shared setup also drops debuginfo (`CARGO_PROFILE_*_DEBUG=0`).
- **Oracles skip gracefully.** The differential harnesses probe for
  `qemu-<arch>`, `llvm-mc`, `clang`/`cc`, etc. and skip when absent — that keeps
  `ci.yml` green without them. The scheduled Hexagon job sets
  `RAX_HEXAGON_REQUIRE_ORACLE=1` and fails on missing tools, bad guest replies,
  rejected corpus cases, or unlifted test packets. Every `differential.yml` job
  fails when a selected test binary runs no test. For HVX floating point it
  builds [Qualcomm’s pinned QEMU](../../tools/differential/isa/hexagon/build_qcom.sh)
  and passes its path in `RAX_HEXAGON_QCOM_QEMU`. Monitor tests use its
  system emulator in `RAX_HEXAGON_QCOM_SYSTEM`. Guest vector tests use a
  separate [upstream build](https://github.com/qemu/qemu/tree/20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746/target/hexagon)
  in `RAX_HEXAGON_UPSTREAM_SYSTEM` for the corrected privilege and trap
  routing. Scalar floating-point cases, the scalar spec corpus and V66 packets
  use the `qemu-hexagon` of that build through `RAX_HEXAGON_UPSTREAM_QEMU`. The
  remaining user-mode fixtures use the distribution’s `qemu-hexagon`.
- **Shared setup** lives in [`../actions/setup-rust`](../actions/setup-rust):
  toolchain install + `Swatinem/rust-cache` + CI build defaults. It first prints
  the processor with its features. Runners with the same label differ in them, and
  tests of an instruction set extension skip themselves on a CPU without it.

## Library validation

Both CI and Full suite call [library.yml](library.yml), which tests the root
package and every engine crate on the four native platforms. On each platform,
one job runs the groups that take the most time: the VM checkpoint groups on
macOS, and on Linux the `jit::tests::` modules of the instruction set crates,
which compare native code with the interpreter.
A second job excludes those same groups with libtest `--skip`, runs the
remaining library tests and then the `smir_components` binary. Both jobs include ignored tests and run serially.
Each job fails if it runs no test, and the first also fails if one of its groups
matches none.
The split keeps each job within the six-hour runner limit, which the library run
on ARM64 Linux and Intel macOS exceeds. The other integration
binaries retain their full selection in the calling workflow.

## Linux process validation

`ci.yml` selects `user_linux` in the serial core slice, and `full-suite.yml`
selects it in the serial unit shard on Linux and macOS. Its syscall
fixtures compare recorded Linux output and exit status for x86-64, AArch64
and RV64 and, for a subset of the cases, i386, ARM and Thumb-2. The morok
whole programs cover the three 64-bit architectures only. The output projection
and translator substitutions are described in the
[verification reference](../../docs/development/verification.md#linux-process-and-whole-program-comparisons).

Both workflows request ignored tests, but the live Docker comparison
reports `NOT RUN` unless `RAX_USER_DOCKER_ORACLE` is present. Recorded
comparisons run without a live Docker oracle. See the
[test-target registry](../../tests/README.md) for the current
Cargo target inventory.

## Windows process validation

The native replay drivers under `tools/ci/windows_*.py` select `-p rax-user-windows --lib` for service and registry tests. The `user_windows` integration target stays in the root package.

Both workflows select `user_windows` alongside `user_linux`: `ci.yml` in
the serial core slice and `full-suite.yml` in the serial unit shard. Existing
feature selections are unchanged: Linux and Apple Silicon use
`--no-default-features --features all-guests,all-personalities,x86_64-suite,smir-jit`; Intel macOS uses
`--no-default-features --features all-guests,all-personalities,x86_64-suite`. The
registered runner executes checked-in freestanding x86, x64, and ARM64 PE
fixtures under the Windows personality on the declared Linux/macOS hosts;
no Windows SDK, CRT, or native Windows runner is required. It checks startup,
TEB/PEB state, calling conventions, heap and virtual-memory behavior, CLI
selection, and malformed-image rejection. Fixture provenance and the
specification-derived expectations are documented in the
[fixture reference](../../tests/fixtures/user/windows/README.md). These
fixtures have no native Windows recordings. Other workflows compare the
personality with native Windows, for example `windows-installed-process.yml`,
`windows-directory-events.yml` and the native replay steps of `ci.yml`. The
`ci_actions_pinned` contract checks Cargo registration and selection in both
workflow commands.

## Darwin process validation

`user_darwin` compares each fixture's run under the Darwin personality with
its native run, so the host kernel is the oracle, and the personality
reproduces the macOS 27 kernel. `ci.yml` therefore runs the target in its own
`test-user-darwin` job on `xcode-27`, GitHub's macOS 27 arm64 image (a
preview image; x86_64 fixtures run through Rosetta, installed when absent),
with `RAX_USER_DARWIN_REQUIRE_ORACLE=1` so that a skipped comparison fails.
The `macos-15` and `macos-15-intel` core lanes and the full-suite unit shard
still select the target: there it builds, checks the generated tables and
SDK layouts, and reports its native comparisons skipped. No macOS 27 Intel
image exists.

## eBPF validation

Changes to `crates/isa/ebpf/`, the shared register definitions, the software
adapter and the root eBPF integration all trigger the eBPF workflow.

`ci.yml` and `full-suite.yml` replay the checked-in eBPF oracle corpora
(`ebpf_diff`), on lanes with `smir-jit` also as native code. Changes to the eBPF lifter, register context, shared SMIR memory
or lift suite trigger the eBPF workflow on both pushes and pull requests.
[`ebpf-validation.yml`](ebpf-validation.yml) runs the oracles
themselves through `tools/verification/ebpf/conformance/run.py` and
`tools/verification/ebpf/reference/run.py`, and the Kani tier through
`tools/verification/ebpf/formal/run.py` on `ubuntu-24.04-arm`, which builds the pinned
arm64 Kani image natively. The 14 formal shards together select each
harness of `run.py`'s default families exactly once; the `ci_actions_pinned`
contract checks that partition. The little-endian admission campaign stays
local: its comparison pins the disagreement table of the recorded Linux
7.0.14 verifier, which a runner kernel of another version does not
reproduce. See the
[conformance record](../../docs/architecture/ebpf/verification-2026-10-16.md).

## C API binary releases

See [the C API distribution contract](../../capi/README.md#binary-distributions)
for tag/version rules, target baselines, archive contents, and local validation.
Release jobs override the development x86-64-v3 baseline explicitly and use
stable Rust with locked dependencies. PR/dispatch runs upload test artifacts
without creating releases. The publish job alone has `contents: write`.

To enforce the licensing checks at merge time, add their job names to the repository's required status checks.
