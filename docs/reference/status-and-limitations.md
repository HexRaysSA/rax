[← Documentation home](../../README.md)

# Status and limitations

This page consolidates the current project boundary. It is intentionally conservative: source presence, a parser accepting a selector, a unit test, a differential corpus, a boot milestone, and production support are different statuses.

## Status vocabulary

| Term | Required evidence |
|---|---|
| **Present** | Source exists. No execution claim follows. |
| **Constructible** | Public configuration can instantiate the path on an appropriate build. |
| **Unit-tested** | A repository test directly exercises the behavior. |
| **Differential-tested** | Selected cases compare defined state with a named external reference. |
| **Machine-tested** | A registered test reaches a named machine/boot milestone. |
| **Boot-demonstrated** | A named image/configuration reached a named guest milestone. |
| **Benchmarked** | Host, compiler, features, workload, run method, and result are recorded. |
| **Supported** | Maintainers intend users to rely on the documented combination and maintain its contract. |
| **Complete** | Avoid unless a finite scope and exhaustive evidence are stated. |

## High-level execution matrix

| Guest | Software execution | Hardware backend | Machine-level result | Principal evidence | Current boundary |
|---|---|---|---|---|---|
| x86-64 | interpreter plus admitted SMIR native regions | KVM on Linux x86-64; HVF on appropriate Intel macOS path | direct Linux boot, legacy real-mode/ISO path, real-firmware PC (`--bios`, SeaBIOS/WinPE), PC platform | direct ISA tests, KVM/QEMU differential targets, generated inventories, JIT equivalence tests, machine tests (`pc_seabios_boot`, `realmode_boot`) | software Linux, real-firmware PC (`--backend emulator` only), and JIT coverage are narrower than the architecture as a whole |
| AArch64 | interpreter plus native-lowering paths | HVF on Apple Silicon | AArch64 Linux virtual machine | native EL0 or QEMU differential tests, generated Arm data, machine boot, SMIR tests | advanced extension breadth is not equivalent to full system/profile conformance |
| AArch32/Thumb | software cores and profile-specific machines, with native regions on x86-64 and AArch64 hosts in `rax-user`, on the S3C64xx, ARM926 and S5L8900 boards, and for Cortex-M guests | none | Armv6 Linux on the S3C6410 board, and machine-specific paths including Cortex-M and SoC work | direct ISA tests, QEMU/ASL-derived cases, microkernel | the checked-in Armv6 Linux image reaches a BusyBox shell; no other 32-bit Linux image has a recorded shell result |
| Hexagon | packet-aware software emulator plus native packets and [regions of packets](../architecture/hexagon/README.md#native-regions) on x86-64 and AArch64 hosts | none | bare-metal ELF and Comet HVM Linux | scalar/control/float/memory/HVX differential targets plus bare-metal test | Comet uses one virtual processor |
| RV64 | software emulator plus selected SMIR/native paths | none | bare-metal ELF and Linux via OpenSBI | scalar/vector QEMU comparisons, lift/JIT tests, bare-metal and Debian SMP boots | Linux tested with a prepared firmware ELF |
| eBPF / Solana SBPF | software emulator (`EbpfCpu`, `EbpfVcpu`), native programs on x86-64 and AArch64 hosts (`EbpfJit`), and SMIR lift/interpret (`EbpfLifter`) | none | standalone VM/contract and static oracle execution | `ebpf_diff` (reference evaluator, `llvm-mc` encodings when it is installed, and recorded Linux kernel, `bpf_conformance` and Anza SBPF results), `ebpf_smir_lift`, `isa_oracle`, library unit tests | no loader and no board: programs run through the Rust library only |

This matrix describes machines. [Linux process execution](#user-mode-linux-program-status)
is a separate path for x86-64, AArch64, RV64, and partial i386 and ARM EABI compatibility;
it can schedule guest threads in parallel without booting a guest kernel.

## VM SMP

The VM runtime schedules online vCPUs. The software scheduler uses bounded
turns and sends I/O completions to the originating CPU. Startup and interrupt
delivery depend on the machine and backend.

| Path | Observed secondary execution |
| --- | --- |
| Software x86-64 PC | Guests with two and four vCPUs used INIT/SIPI to start the APs and recorded per-CPU RAM progress. [Runtime tests](../development/execution-coordinator.md#software-vmm-secondary-execution-replay) |
| Software AArch64 cluster | Guest PSCI `CPU_ON` starts secondaries with per-PE timer and interrupt state. Runtime tests exercised one, two and four PEs. [Cluster validation](../development/aarch64-cluster.md#validation-and-assumptions) |
| Generic software RV64 machine | Guests with two and four harts recorded independent retirement and contributed to a shared RAM counter. [Runtime tests](../development/execution-coordinator.md#software-vmm-secondary-execution-replay) |
| Hexagon Monitor board | A test guest started a second thread. The board accepts 1 to 6 threads for V68 and V69 and 1 to 4 for earlier revisions. [Thread control](../architecture/hexagon/monitor.md#thread-control) |
| Native x86-64 KVM | With the in-kernel IRQchip, guests with two and four vCPUs started APs and delivered fixed IPIs around HLT. [Native KVM validation](../development/kvm-native-smp/README.md) |
| Native AArch64 HVF | On a physical Apple M4 Max, two- and four-vCPU guests started their secondaries through PSCI and reached a shared-memory rendezvous. All online vCPUs resumed from a detached checkpoint. [Native Arm validation](../development/native-arm64-checkpoints/README.md#parallel-vmm-scheduling) |
| Native Intel HVF | On a hosted Intel macOS runner, guests with two and four vCPUs started APs and handled new IPIs after restoration into a fresh VM. [Hosted validation](../development/execution-coordinator.md#native-intel-hvf-startup-and-file-continuation) |

`--vcpus` accepts 1 to 255, but the machine decides how many CPUs run. Comet
accepts exactly one. The 32-bit Arm boards accept more, but the additional CPUs
never start. They also make native code run every store in the interpreter, so
use one vCPU there.

Validation applies to the guest images, topologies, and checkpoint profiles
in the linked results. Bare-metal Intel macOS qualification remains open.

## x86-64 status

### Established x86-64 surfaces

- legacy, REX, VEX, EVEX, and REX2/APX-oriented decode structures are present;
- broad integer, flag, control-flow, system, x87, SSE/AVX, AVX-512, AVX10, crypto, and state-management implementation exists;
- x87 instructions execute on exact binary80 registers, with precision and rounding control, exception flags, masked responses, and stack faults, through one implementation shared by the direct engine and SMIR;
- the software CPU runs real mode, 16-bit and 32-bit protected mode with call gates and task switches, [virtual-8086 mode](../architecture/x86_64/README.md) and 64-bit mode, and raises `#AC`;
- the software machine has a serial-oriented PC platform and direct Linux loading;
- KVM provides a hardware-backed x86 execution path on suitable Linux hosts;
- the real-mode/El Torito/ATAPI route has a registered real-mode machine test (`realmode_boot`). TempleOS V5.03 is an [earlier result](../getting-started/bare-metal-and-iso.md) on this route and currently stops with a triple fault during startup;
- the real-firmware PC route (`--arch x86-64 --backend emulator --bios <ROM>`) boots from the architectural `0xFFFF_FFF0` reset vector on an i440FX + PIIX3/PIIX4 + headless StdVGA platform with PAM shadowing, A20 masking, `fw_cfg` DMA ACPI tables, IDE BMDMA, ELCR, HPET, PIIX4 PM, and self-contained `.rxc` checkpoints (config schema 4, `RAXPCD06`). `pc_seabios_boot` verifies synthetic ROMs and real SeaBIOS `1.17.0` POST/MBR/ACPI `_S5_` shutdown on 1 and 2 vCPUs; unmodified Windows 10 PE `10.0.19041.1` x64 is boot-demonstrated end-to-end with persistent IDE FAT16 storage and clean `wpeutil shutdown`;
- x86-64-host and AArch64-host SMIR paths exist with different admission contracts.

### Required x86-64 qualifications

- No prose inventory is the authoritative instruction list. Decoder dispatch, execution source, generated manifests, and executable tests must agree.
- KVM differential results apply only to cases that actually execute on the host CPU and to the compared state projection.
- APX cannot be described as hardware-verified in this repository setup; encoding and semantic checks use LLVM/documentation-oriented evidence.
- The software Linux path is known against constrained kernels and command lines; it is not equivalent to arbitrary KVM boot compatibility.
- Real-firmware PC (`--bios`) is supported only on `--backend emulator` (rejected on KVM and HVF). Under `--threading-mode deterministic` with multiple vCPUs, SeaBIOS's `SMPLock` spin-wait can livelock against the fixed 1,000-instruction quantum; use default parallel scheduling for multi-vCPU SeaBIOS guests.
- The software PC, native KVM and hosted Intel HVF have [guest-driven AP startup tests](#vm-smp).
- StdVGA in `--bios` mode is headless (VRAM/LFB/VBE DISPI backing without a host display window); serial and `--debugcon` remain the host-visible output surfaces. Direct-kernel and legacy El Torito modes do not wire VGA.
- Optional PCI interrupts and guest-driver behavior remain narrower than a production PC hypervisor.

## Arm status

### Public Arm families and selectors

CLI architecture families:

```text
aarch64
armv7a
armv8a32
armv5tej
cortex-m
cortex-r
```

The parser accepts `armv8a32` and `cortex-r`, but no backend can start them. The launch ends with an error: without a device tree because `--dtb` is missing, otherwise with `Unsupported architecture`.

TOML has profile selectors for AArch64, AArch32, Cortex-M, and Cortex-R. Only `aarch32_isa` changes the emulated CPU. `aarch64_isa`, `cortexm_isa` and `cortexr_isa` are parsed and saved in checkpoints, but do not affect execution. A profile name does not prove that every optional feature of an Arm revision is implemented.

### Established Arm surfaces

- AArch64 scalar/system, floating-point/AdvSIMD, SVE-family, crypto, and modern extension code is present;
- AArch32 and Thumb execution is present for the application and microcontroller profiles. The real-time profile has selectors only;
- the Cortex-M core implements the Armv7-M/Armv7E-M Thumb instruction set (integer and DSP, no Floating-point Extension or Armv8-M additions) and exception model, checked against QEMU's Cortex-M4. It has no MPU, so unprivileged loads and stores access memory like privileged ones;
- the AArch64 virtual machine boots the checked-in Linux image through the software backend and can use HVF on Apple Silicon;
- native AArch64 EL0 and QEMU user-mode differential paths exist;
- generated architecture cases and SMIR lowerer tests provide additional coverage;
- machine-specific S3C64xx/S3C6410 and S5L8900 work exists.

### Required Arm qualifications

- AArch64 Linux success does not imply AArch32 Linux success. The 32-bit shell result applies to the checked-in Armv6 image under `guests/linux/armv6/`. The 32-bit programs of its root file system also run below the bundled AArch64 kernel, at EL0 in AArch32 state.
- A selector such as `v9_4` is a configuration value, not proof of complete Armv9.4-A/SME2 system conformance.
- QEMU or native EL0 user-mode comparisons do not exercise all privileged state, exception levels, MMU behavior, interrupts, or devices.
- SVE/SVE2 implementation breadth must be stated with the tested vector lengths, operations, predicates, exception behavior, and reference.
- The A64 decoder distinguishes unpredicated SVE ADD and SUB with three Z operands at all four element widths. This decoding check is independent of the execution vector length.
- With MTE selected, IRG deterministically selects the lowest tag permitted by the register mask, assuming an empty system exclusion mask. All tags excluded yields zero.
- ADDG and SUBG with bits [15:14] other than zero are undefined, as in QEMU.
- The direct interpreter and native code can select VL=256 for lane-local integer SVE, counts, length arithmetic, predicate initialization, increasing WHILE comparisons, FFR, whole-register transfers and immediate contiguous LD1/ST1. This profile excludes mixed fixed-width SIMD writes. Streaming control, ZERO and byte integer outer products use VL=SVL=128. The fixed-width checkpoint refuses extended state it cannot save.
- SVE, Advanced SIMD and floating-point instructions that are illegal in streaming mode trap there. `FEAT_SME_FA64`, which makes them legal, is missing. SVE loads and stores of quadword elements (SVE2.1) are undefined.
- Flat replay backends can implement [allocation tag storage and tag checks](../architecture/arm/README.md#modern-a-profile-extensions) through ArmMemory. Default backends remain tagless. The direct interpreter and native code also accept indexed and paired LRCPC3 and ordered SIMD transfers with RCPC3 enabled.
- The optional direct step with vectors routes synchronous SVC, HVC and SMC exits through exception entry. Firmware and interrupt delivery remain responsibilities of the system embedding.
- SoC source and early boot progress must be described by exact image and milestone, not as general device/platform support.

## Hexagon status

### Established Hexagon surfaces

- packet decode/execute state and `.new`-style packet dependencies are modeled;
- scalar, control-flow, floating-point, memory, HVX, and HVX-memory test domains are separate registered targets;
- a bare-metal ELF machine with UART/halt behavior exists;
- a [Monitor board](../architecture/hexagon/monitor.md) runs one to six hardware threads, and the Comet board boots HVM Linux;
- hot packets and regions of packets run as [native code](../architecture/hexagon/README.md#native-regions) on x86-64 and AArch64 hosts;
- Hexagon-to-SMIR lifting has a registered test target.

### Required Hexagon qualifications

- The public selector is `v4` through `v69`, with selected intermediate revisions and `v68` default. The older README’s `V73` claim conflicts with that interface and must not be repeated without implementation/interface changes.
- “Every opcode” is not an acceptable unqualified status. A finite decoder manifest, generation source, revision, packet forms, HVX width, reference version, and number of executed cases would be required.
- QEMU comparison inherits QEMU’s supported revision and semantics and can self-skip if the toolchain is unavailable.
- [Comet HVM Linux](../architecture/hexagon/README.md#booting-comet-linux) uses a raw board image with a built-in initramfs.

## RISC-V status

### Established RISC-V surfaces

- RV64 scalar, compressed, atomic, floating-point, bit manipulation, crypto, and vector implementation exists;
- a bare-metal `riscv64` machine loads programs and provides UART/halt integration;
- the [Debian SMP test](../development/riscv-clint/README.md#debian-smp-boot-and-power-off)
  booted Linux with `RAX_MACHINE=riscv-virt`, Sv39 and a combined OpenSBI/Linux ELF.
  PID 1 verified affinity on two and four harts.
- scalar and vector QEMU differential targets are registered;
- SMIR lift and host-specific native tests are registered.

### Required RISC-V qualifications

- Extension names in source or old prose do not replace an exact, generated, tested extension matrix.
- The four-hart Debian run completed with RCU stalls under the default clock.
- Vector comparison must state VLEN/ELEN assumptions, tested LMUL/SEW combinations, masking/tail policy, exception behavior, and QEMU version when claiming breadth.
- Native tests are host-specific and may self-gate.

## eBPF and Solana SBPF status

### Established eBPF and Solana SBPF surfaces

- direct decoder (`crates/isa/ebpf/model/src/decode/mod.rs`), canonical disassembler (`crates/isa/ebpf/model/src/disasm.rs`), interpreter (`EbpfCpu`), `VCpu` adapter (`EbpfVcpu`), and Solana 4 GiB segmented virtual-memory mapping (`SbpfMemoryMapping`) are implemented across `EbpfDialect::Rfc9669` (little- and big-endian) and `EbpfDialect::Solana(SbpfVersion::V0..=V4)`;
- `EbpfLifter` (`crates/smir/src/lift/ebpf/`) lifts RFC 9669 and Solana `SBPF` (`V0`–`V4`) instructions and functions into SMIR;
- `EbpfJit` (`crates/isa/ebpf/src/jit/`) runs programs of every dialect and byte order as [native code](../architecture/ebpf/README.md#native-execution) on x86-64 and AArch64 hosts, with the exits, registers, frames and instruction count of `EbpfCpu`;
- `ebpf_smir_lift` and `ebpf_diff` are registered integration-test targets. They compare direct execution, SMIR (`O0`, `O1` and `O2`), native code in builds with `smir-jit`, and a reference evaluator written from the specification;
- `ebpf_diff` also compares RAX's encodings with the bytes that `llvm-mc` assembles for `bpfel` and `bpfeb`, and replays recorded results of the Linux kernel, the `bpf_conformance` suite and the Anza SBPF interpreter and verifier. It does not compare disassembly;
- `rax-isa-oracle` takes `ebpf` or `sbpf` as its first argument and the instruction bytes as its second, with `--ebpf-dialect` (`rfc9669`, `sbpf-v0` to `sbpf-v4`) and `--ebpf-endian` (`little`, `big`).

### Required eBPF and Solana SBPF qualifications

- The `llvm-mc` encoding comparison in `ebpf_diff` is skipped silently when `llvm-mc` is not on `PATH`, in `/opt/homebrew/bin` or in `/usr/bin`. The test output does not show this, so run `command -v llvm-mc` before the test.
- The live oracles in `tools/verification/ebpf/` run the direct CPU and SMIR but no native code. Native code is compared with their recorded results in `ebpf_diff`.
- On Windows hosts, every access of native code to shared RAM calls the runtime.
- Legacy BPF packet-offset loads (`BPF_ABS`/`BPF_IND`) are rejected at decode time. RFC 9669 section 5.5 deprecates them.

## User-mode (Linux program) status

`rax-user` runs Linux ELF programs for x86-64, AArch64, and RV64, plus
partial ELF32 i386 and ARM EABI compatibility tasks, on Linux or macOS hosts ([usage](../getting-started/linux-programs.md),
[architecture](../architecture/user-mode.md)).

It also runs macOS Mach-O programs for x86-64 and arm64
([status](../architecture/user-mode/darwin.md#status); arm64 only and with
fewer services on [Linux hosts](../architecture/user-mode/darwin.md#linux-hosts))
and Windows PE programs
for x86, x64 and ARM64
([status](../architecture/user-mode/windows.md#bounded-findings-and-completion-boundary)).
The rest of this section covers Linux programs only.

### Established user-mode surfaces

The following signal, thread, IPC, tracing, and syscall evidence applies to
the three 64-bit ABIs (`LinuxAbi::ALL`). i386 and ARM EABI coverage is listed
separately; the three-ISA recorded fixture/program matrices do not include them.

ELF32 i386 loading, compatibility-mode entry, Linux GDT TLS, and the partial
32-bit syscall conversion table are implemented. Their library tests exercise
file/path and memory conversions, register-pair offsets, status/statistics,
directory/lock layouts, exec vectors, and unsupported-call refusals. These
cases are distinct from the recorded 64-bit corpora.

ELF32 ARM EABI loading, AArch32 User-mode entry as an arm64 kernel's compat
task, the `[vectors]` and `[sigpage]` pages, TPIDRURO TLS, the AArch32 signal
frames, and the ARM conversions of the compatibility table are implemented and
unit-tested (`crates/user/linux/src/tests/arm/`). The [Linux fixtures](../../tests/fixtures/user/linux/README.md)
include recorded results for both Arm and Thumb executables.

- `binfmt_elf`-equivalent loading, initial stack, and auxiliary vector (unit-tested against hand-derived kernel layouts);
- exact page-permission enforcement and Linux fault classification (unit-tested, including a model-based differential);
- the 64-bit syscall dispatcher covers descriptors (with splicing and asynchronous I/O), paths (with device and FIFO nodes, file times, extended attributes, and file locks), memory management, identity (with supplementary groups), limits, clocks, timers, signals, threads, futexes, processes, pidfds, POSIX timers, event, timer, and signal descriptors, `epoll`, sockets, System V and POSIX IPC, seccomp, inotify, scheduling attributes, machine administration and mounts, and process memory and kernel-object comparison;
- signal delivery: queueing and dequeue order, default actions, handlers with each architecture's `rt_sigframe` (x86-64 XSAVE state, AArch64 FP/SIMD and ESR records, RV64 FP and vector state), `rt_sigreturn`, alternate stacks, `SA_*` flags, and system-call restart (unit-tested against kernel layouts on every 64-bit guest ISA);
- host signals forwarded to the guest with Linux `siginfo`, and a guest killed by a non-core signal ending `rax-user` with that signal (integration-tested with the `hostsig` fixture on every 64-bit guest ISA);
- interval timers (`alarm`, `setitimer`) and interruptible blocking calls: pipe and terminal I/O, `poll`/`ppoll`/`select`/`pselect6`, sleeps, and signal waits, with Linux's `EINTR`/`SA_RESTART`/`restart_syscall` outcomes (unit-tested on every 64-bit ABI; differential-tested by the `timers` fixture);
- [parallel or deterministic guest threads](../getting-started/linux-programs.md): `clone`/`clone3` threads with Linux's register state and TID words, futexes (wait/wake/bitset/requeue/wake-op/PI, `futex_waitv`, the `futex2` calls), robust-list handling at thread exit, `execve`, and process end, `clear_child_tid` handling at thread exit, `complete_signal` targeting of process signals, per-thread names and `/proc/<pid>/task` (unit-tested on every 64-bit ABI; differential-tested by the `threadexit` fixture, recorded for each ABI, and by the `threads` fixture, whose x86-64 and RV64 expectations are the AArch64 kernel's because Rosetta and QEMU user mode lack `clone3`, `futex_waitv`, and, in QEMU, robust lists);
- processes: `fork`/`vfork`/non-thread `clone` as host processes, `wait4`/`waitid` statuses for exits, deaths, stops, and continuations, `SIGCHLD` with its `siginfo`, `SA_NOCLDSTOP` and automatic reaping, `execve`/`execveat` of ELF programs of any supported ABI and of `#!` scripts with Linux's kept and reset state (unit-tested; differential-tested by the `exec` and `fork` fixtures, whose translated-ABI expectations come from the AArch64 kernel where Rosetta and QEMU diverge);
- POSIX timers (`timer_create` on the realtime, monotonic, boot-time, TAI, and CPU-time clocks, with `SIGEV_SIGNAL`/`SIGEV_NONE`/`SIGEV_THREAD_ID`; one queued signal per timer with its overrun count; stale signals of changed or deleted timers dropped; ignored periodic signals parked until a handler returns) and `eventfd`/`timerfd`/`signalfd` with Linux's checks, readiness, and blocking, an `eventfd` or `timerfd` staying one object across `fork` (unit-tested on every 64-bit ABI; differential-tested by the `events` fixture, whose RV64 expectation is the AArch64 kernel's because QEMU user mode lacks `TFD_IOC_SET_TICKS`, does not check `signalfd4`'s mask size, and substitutes its own timer IDs);
- `epoll` (`epoll_create1`/`epoll_ctl`/`epoll_wait`/`epoll_pwait`/`epoll_pwait2`): level-triggered, edge-triggered, and one-shot items, the kernel's ready-list order and `maxevents` rotation, items keyed by open file description, nesting and loop limits, and `EINTR` without restart; `poll` and `select` report pipes as `pipe_poll` does (unit-tested on every 64-bit ABI; differential-tested by the `epoll` fixture, whose x86-64 and RV64 expectations are the AArch64 kernel's because Rosetta crashes on a bad event pointer and QEMU user mode does not apply `epoll_pwait`'s signal mask);
- sockets (`AF_UNIX` stream, datagram, and, on Linux hosts, sequenced-packet; `AF_INET` and `AF_INET6` TCP and UDP) as host sockets: every socket call in the kernel's check order, Unix names through the VFS, the abstract namespace and autobind on every host, blocking with socket timeouts and signal interruption, `SCM_RIGHTS` within and across processes, `SO_PASSCRED`, `SIGPIPE` by protocol, and `sock_poll` readiness (unit-tested on every 64-bit ABI; differential-tested by the `sockets` and `sockmsg` fixtures, whose RV64 expectations are the AArch64 kernel's because QEMU user mode drops unknown socket type flags, writes `socketpair`'s descriptors only on success, and ignores `recvmmsg`'s timeout);
- netlink: on Linux hosts the host's `AF_NETLINK` sockets, every protocol; on macOS hosts `NETLINK_ROUTE` emulated over the host's interfaces (link dumps and lookups, address dumps, one IPv6 address) with `af_netlink.c`'s port IDs, groups, acknowledgements, dump pacing, and options, so musl's `getifaddrs` and `if_nameindex` work (unit-tested on every 64-bit ABI; differential-tested by the `netlink` fixture, whose RV64 expectation is the AArch64 kernel's because QEMU user mode translates netlink messages itself);
- System V shared memory (`shmget`, `shmat`, `shmdt`, `shmctl` with `IPC_STAT`, `SHM_STAT`, `SHM_STAT_ANY`, `IPC_INFO`, `SHM_INFO`, `IPC_SET`, `IPC_RMID`, `SHM_LOCK`, `SHM_UNLOCK`) shared by every `rax-user` process of a host user, with the kernel's identifiers, permissions, attach counting by mapping (across `fork`, `execve`, exit, and a killed process), and removal at the last detach (unit-tested on every 64-bit ABI; differential-tested by the `sysvshm` fixture, whose x86-64 and RV64 expectations are the AArch64 kernel's because Rosetta returns 1 from a failed `shmat` and QEMU user mode converts the IPC structures itself);
- System V semaphores (`semget`, `semop`, `semtimedop`, `semctl` with every command) shared by every `rax-user` process of a host user: operation lists applied all or none, waits counted by `GETNCNT` and `GETZCNT` and ended by a value, a timeout, a removal (`EIDRM`), or a signal (`EINTR`), and `SEM_UNDO` applied at exit (differential-tested by the `sysvsem` fixture);
- System V message queues (`msgget`, `msgsnd`, `msgrcv`, `msgctl` with every command) shared by every `rax-user` process of a host user: message types (`MSG_EXCEPT`, the least type up to a bound), `MSG_NOERROR`, `MSG_COPY`, queue limits, and senders and receivers waiting across processes, ended by room or a message, a removal (`EIDRM`), or a signal (differential-tested by the `sysvmsg` fixture, whose RV64 expectation is the AArch64 kernel's because QEMU user mode converts `struct msqid64_ds` itself);
- seccomp (`seccomp` and `prctl`'s `PR_SET_SECCOMP` and `PR_GET_SECCOMP`): strict mode and classic BPF filters with the kernel's program checks, eBPF-length chain bound, action precedence, `SIGSYS` records, per-thread kill rules, `SECCOMP_FILTER_FLAG_TSYNC`, inheritance across `clone`, `fork`, and `execve`, and the `/proc` status lines; per-thread `no_new_privs`; x86-64 `PR_SET_TSC` and strict mode's `RDTSC` faults (unit-tested on every 64-bit ABI; differential-tested by the `seccomp` fixture, whose x86-64 and RV64 expectations are the AArch64 kernel's because Rosetta and QEMU user mode refuse seccomp);
- inotify (`inotify_init`, `inotify_init1`, `inotify_add_watch`, `inotify_rm_watch`, and an instance's `read`, `poll`, `FIONREAD`, `INOTIFY_IOC_SETNEXTWD`, and `fdinfo`): on Linux hosts the host's inotify; elsewhere an emulated namespace shared by every `rax-user` process of a host user, fed by the file calls with the kernel's events, order, merging, overflow, and close-at-last-reference rules, across `fork`, `execve`, mappings, and exit (unit-tested on every 64-bit ABI, and on Linux hosts against the host kernel too; differential-tested by the `inotify` fixture on both backends, whose RV64 expectation is the AArch64 kernel's because QEMU user mode lacks `INOTIFY_IOC_SETNEXTWD`);
- scheduling attributes (`sched_setscheduler`, `sched_setparam`, `sched_getscheduler`, `sched_getparam`, `sched_setattr`, `sched_getattr`, `sched_get_priority_max`/`min`, `sched_rr_get_interval`, `setpriority`, `getpriority`, `ioprio_set`, `ioprio_get`, `PR_SET_TIMERSLACK`) per thread with the kernel's checks and permission rules, inheritance and `reset_on_fork`, deadline admission, and `/proc/<pid>/stat`'s priority fields (unit-tested on every 64-bit ABI; differential-tested by the `sched` fixture, whose RV64 expectation is the AArch64 kernel's because QEMU user mode converts `struct sched_attr` itself and its threads join the process);
- POSIX message queues (`mq_open`, `mq_unlink`, `mq_timedsend`, `mq_timedreceive`, `mq_notify`, `mq_getsetattr`) shared by every `rax-user` process of a host user: priorities, the namespace's limits and `RLIMIT_MSGQUEUE`, permissions, waiting senders and receivers handed slots and messages across processes, timeouts, signals, `SIGEV_SIGNAL` notifications across processes with `SI_MESGQ`, the sender, and the value, unlinked queues living while open, and the queue file (status line, `poll`, `fstat`, `/proc/<pid>/fd`) (unit-tested on every 64-bit ABI; differential-tested by the `mqueue` fixture, whose RV64 expectation is the AArch64 kernel's because QEMU user mode mishandles queue names and lacks `mq_notify`);
- machine administration and mounts (`swapon`, `swapoff`, `reboot`, `acct`, `sethostname`, `setdomainname`, `vhangup`, `iopl`, `ioperm`, the module calls, `syslog`, `chroot`, `settimeofday`, `clock_settime`, `adjtimex`, `clock_adjtime`, `mount`, `umount2`, `pivot_root`, `open_tree`, `open_tree_attr`, `mount_setattr`, `move_mount`, and the `fsopen` calls) with the kernel's checks in order up to the capability check, which an unprivileged caller fails with `EPERM`; reading the NTP state; `open_tree` without a clone as an `O_PATH` open (unit-tested on every 64-bit ABI; differential-tested by the `admin` fixture, whose x86-64 and RV64 expectations are the AArch64 kernel's because Rosetta lacks `mount_setattr` and `open_tree_attr` and QEMU user mode reads arguments before the kernel's checks and makes `settimeofday` succeed);
- interface requests (`SIOCGIFCONF`, `SIOCGIFNAME`, `SIOCGIFINDEX`, `SIOCGIFFLAGS`, `SIOCGIFMTU`, `SIOCGIFHWADDR`, `SIOCGIFADDR`, `SIOCGIFNETMASK`, and the rest of `dev_ioctl` and `devinet_ioctl`): the host's answers on Linux hosts; on macOS hosts answered from the host's interfaces with the kernel's routing by family, name handling, and error order, so `if_nametoindex` and `if_indextoname` work (unit-tested on every 64-bit ABI; differential-tested by the `ifreq` fixture);
- shared memory: shared file mappings are the files' own pages (write-back, coherence with `read`/`write` and other processes' mappings, `msync`), and anonymous and `/dev/zero` shared memory stays shared across `fork`; `mremap` duplicates shared mappings; `MADV_REMOVE` punches the object; truncation drops pages past the end (unit-tested; differential-tested by the `shmem` fixture, whose x86-64 and RV64 expectations are the AArch64 kernel's because Rosetta traps duplicating a mapping and QEMU checks `mremap`'s zero length early and lacks `MADV_REMOVE`);
- `memfd_create` and file seals, enforced on writes (a grow seal stopping a write at the chunk that would extend the file), `ftruncate`, `fallocate`, `fchmod`, `mmap`, `mprotect`, and `MADV_REMOVE`, with `F_SEAL_WRITE` refused while a shared mapping may write (unit-tested; differential-tested by the `memfd` fixture, whose RV64 expectation is the AArch64 kernel's because QEMU lacks `MADV_REMOVE`);
- pidfds for the process's threads, its children, and other processes: `pidfd_open`, `pidfd_send_signal` (every scope, `PIDFD_SELF_*`, the process's `/proc/<pid>` directory), `pidfd_getfd`, `PIDFD_GET_INFO`, `CLONE_PIDFD`, and `waitid(P_PIDFD)`, with `poll` readiness at exit and reaping and another process watched through the host so a reused PID is never mistaken for it (unit-tested on every 64-bit ABI; differential-tested by the `pidfd` fixture, whose x86-64 and RV64 expectations are the AArch64 kernel's because Rosetta lacks `pidfd_getfd` and `clone3` and QEMU the pidfd `ioctl`s);
- process memory and kernel objects: `process_vm_readv` and `process_vm_writev` on the caller's memory (named by any of its threads) with `get_user_pages`' page-by-page reach, `VM_READ` and `VM_WRITE`, and exact partial transfers; `process_madvise` on the caller's memory through a pidfd or `PIDFD_SELF_*`; `kcmp` of open file descriptions, epoll items, and the objects threads share or keep by `CLONE_IO` and `CLONE_SYSVSEM`; `VM_READ` kept apart from readable pages, so `/proc/<pid>/maps` shows write-only and execute-only mappings as Linux does (unit-tested on every 64-bit ABI; differential-tested by the `procmem` and `kcmp` fixtures, whose RV64 expectations, and the x86-64 `procmem` one, are the AArch64 kernel's because QEMU user mode lacks `process_vm_readv` and `process_vm_writev`, populates a mapping without `PROT_READ` for reading, and cannot run a bare `CLONE_THREAD` clone, and Rosetta lacks `process_madvise`);
- memory locking (`mlock`, `mlock2`, `munlock`, `mlockall`, `munlockall`, `MAP_LOCKED`): `VM_LOCKED` and `VM_LOCKONFAULT` per VMA, `mm->locked_vm` counted as the kernel counts it and shown as `VmLck`, `RLIMIT_MEMLOCK` and `CAP_IPC_LOCK` (root) wherever the kernel checks them, `MCL_FUTURE` for `mmap`, `brk`, `mremap`, and `shmat`, pages brought in unless locked on fault, `madvise` refusing to discard locked memory, and nothing locked in a new process (unit-tested on every 64-bit ABI; differential-tested by the `mlock` fixture, whose x86-64 and RV64 expectations are the AArch64 kernel's because Rosetta cannot run under a small `RLIMIT_MEMLOCK` with `MCL_FUTURE` and QEMU user mode lacks `mlock2`, translates the lock errors, and ignores advice on locked memory);
- restartable sequences (`rseq`): registration and its checks, the IDs written on the return to user mode, critical sections aborted by preemption or signal delivery when the thread was interrupted in user mode, `rseq_cs` cleared outside them, `SIGSEGV` for a bad descriptor or signature, and inheritance by forked children only (glibc registers an area for every thread; that use is not tested here) (unit-tested on every 64-bit ABI; differential-tested by the `rseq` fixture, whose x86-64 and RV64 expectations are the AArch64 kernel's because Rosetta and QEMU user mode lack `rseq`);
- process tracing (`ptrace`) between linked ancestors and descendants, including after an intermediate parent exits, and of the processes its tracees fork: `PTRACE_TRACEME`, `PTRACE_ATTACH`, `PTRACE_SEIZE`, `PTRACE_DETACH`, `PTRACE_KILL`, `PTRACE_CONT`, memory and user-area peeks and pokes (into read-only text too), the general registers (`PTRACE_GETREGS`, `NT_PRSTATUS`), the floating-point registers (`NT_PRFPREG`, `PTRACE_GETFPREGS`, `PTRACE_SETFPREGS`), x86-64's XSAVE area (`NT_X86_XSTATE`) and `PTRACE_ARCH_PRCTL`, and AArch64's `NT_ARM_TLS` and `NT_ARM_SYSTEM_CALL`, siginfo, pending records (`PTRACE_PEEKSIGINFO`), signal masks, the rseq registration, options, and the event message; signal-delivery-stops, group stops, `execve`'s `SIGTRAP` and `PTRACE_EVENT_EXEC` stop, `wait` and `SIGCHLD` (`CLD_TRAPPED`, or `CLD_STOPPED` for a group stop's or `PTRACE_INTERRUPT`'s trap) for the tracer, a seized tracee's job control (`PTRACE_EVENT_STOP`, `PTRACE_INTERRUPT`, `PTRACE_LISTEN`, `SIGCONT`'s traps), the clone event for threads, the fork, vfork (then `PTRACE_EVENT_VFORK_DONE`), and clone events for processes, the new process traced from its first instruction (and `CLONE_PTRACE`, `CLONE_UNTRACED`), a root tracer's `PTRACE_O_SUSPEND_SECCOMP`, `PTRACE_SECCOMP_GET_FILTER`, and `PTRACE_SECCOMP_GET_METADATA` (as with checkpoint and restore), the exit event, the seccomp event (`SECCOMP_RET_TRACE`), a tracer reaping the traced threads that exit, `TracerPid`, and a tracer's end detaching or killing its tracees; system-call stops (`PTRACE_SYSCALL`, `PTRACE_O_TRACESYSGOOD`) in each architecture's entry view, `PTRACE_SYSEMU` and `PTRACE_SYSEMU_SINGLESTEP` (x86-64, AArch64), `PTRACE_GET_SYSCALL_INFO` and `PTRACE_SET_SYSCALL_INFO` (a call changed, skipped, or given a result), single-stepping (x86-64, AArch64) with each architecture's traps, block-stepping (x86-64: a trap only after a branch), and x86-64's I/O permission bitmap and shadow-stack sets (no contents: `ENXIO`, `ENODEV`) (unit-tested on every 64-bit ABI; differential-tested by the `ptrace`, `ptracestops`, `ptraceregs`, `ptracejobs`, `ptraceevents`, `ptracefork`, `ptraceseccomp`, and `ptraceblock` fixtures, whose RV64 expectations (and, but for `ptracejobs` and `ptracefork`, x86-64 ones) are the AArch64 kernel's because Rosetta traces its translated processes itself (and refuses seccomp) and QEMU user mode lacks `ptrace`);
- splicing (`splice`, `vmsplice`, `tee`): each call's checks in the kernel's order, transfers between pipes, files (at an offset or their position), sockets, terminals, and the memory devices that sleep where the kernel's do and then move what there is, `SPLICE_F_NONBLOCK` and `O_NONBLOCK` as each call counts them, `EPIPE` with `SIGPIPE`, and `tee` on Linux hosts (unit-tested on every 64-bit ABI; differential-tested by the `splice` fixture, whose RV64 expectation is the AArch64 kernel's because QEMU user mode reads a pipe's offset pointer before the kernel refuses it);
- asynchronous I/O (`io_setup`, `io_destroy`, `io_submit`, `io_cancel`, `io_getevents`, `io_pgetevents`): the completion ring mapped as the kernel maps it (its header, its slots, `/[aio]` in `/proc/<pid>/maps`, never locked, moved with its context by `mremap`), each call's checks in the kernel's order, reads, writes, vectors, and syncs completing with their transfer's result (`-EINTR` when a signal interrupts one), `IOCB_FLAG_RESFD`, `IOCB_CMD_POLL` completing with a wake-up's key or the events polled, cancelled and destroyed polls, single-CPU accounting for AIO slot batches, events reaped by the process itself, and the `RWF_*` flags of Linux 6.19 (with `preadv2` and `pwritev2`, and `RWF_NOSIGNAL`'s effect) (unit-tested on every 64-bit ABI; differential-tested by the `aio` fixture, whose RV64 expectation is the AArch64 kernel's because QEMU user mode lacks the AIO calls);
- memory sealing (`mseal`): sealed VMAs refuse unmapping (including `mmap`, `shmat`, and `mremap` over them), `mremap`, `mprotect`, and discarding advice where the kernel refuses them, with `brk` and `shmdt` keeping sealed pages (unit-tested on every 64-bit ABI; differential-tested by the `mseal` fixture, whose x86-64 and RV64 expectations are the AArch64 kernel's because Rosetta and QEMU user mode lack `mseal`);
- vectored transfers (`readv`, `writev`, `preadv`, `pwritev`, their `2` forms, `sendmsg`, `recvmsg`) import their vectors as the kernel does before anything moves, so a vector outside user space refuses the whole call and the count is an `unsigned int` (unit-tested on every 64-bit ABI; differential-tested by the `iovec` fixture, whose RV64 expectation is the AArch64 kernel's because QEMU user mode converts vector arrays itself);
- `/proc/<pid>/fdinfo` with `seq_show`'s lines and those of pidfds, `eventfd`, `timerfd`, `signalfd`, and `epoll` (unit-tested; differential-tested by the `fdinfo` fixture, whose x86-64 and RV64 expectations are the AArch64 kernel's because the translators leave its flag encoding in the text);
- the static musl [fixture cases](../../tests/fixtures/user/linux/README.md) on each 64-bit ISA match the recorded output and exit status (differential-tested for that corpus; the RV64 `mman` expectation is the AArch64 kernel's result for architecture-independent memory-management code the RV64 translator emulates, and the x86-64 `signals` expectation comes from QEMU user mode because the x86-64 translator, Rosetta, mishandles `SA_RESETHAND`);
- the morok program corpus: 97 C and C++ programs (integer, floating-point, and SIMD arithmetic, calling conventions, C++ exceptions and RTTI, `setjmp`/`longjmp`, TLS, atomics, inline assembly, and file, `mmap`, signal, socket, and `fork`/`exec` calls), trimmed to run in milliseconds, match the output and exit status recorded on Linux on each ISA and in every execution mode, apart from the divergences listed in its `known-divergences.txt` (differential-tested for that corpus; see [its README](../../tests/fixtures/user/linux/programs/README.md));
- dynamically linked programs can use the host's installed interpreter and libraries when their paths and ABI match. An optional `--sysroot` overlay can supply another library tree. With an Alpine Linux 3.24 overlay, BusyBox (`ld-musl`, AArch64 and x86-64) runs shell, text-processing, hashing, and file applets (demonstrated, not differential-tested).

### Required user-mode qualifications

- AArch64 programs see a CPU with floating point, Advanced SIMD, AES, SHA-1, SHA-2, CRC32, and LSE atomics. SVE, SME, MTE, BTI, pointer authentication, GCS, and POE are not offered, although the VM's AArch64 core has some of them;
- `ITIMER_VIRTUAL`/`ITIMER_PROF` and CPU-time POSIX timers count the emulator's host CPU time, including emulation overhead, and other processes' CPU clocks are refused; the alarm clocks need root; `TFD_TIMER_CANCEL_ON_SET` never cancels (host clock changes are not observed); `/proc/<pid>/fdinfo` mount IDs only tell file systems apart, file locks and sockets' `scm_fds` are not shown, and `epoll` items are listed in insertion order; an `epoll` instance is copied by `fork`, readiness from outside the emulator reaches edge-triggered items once per growth and in insertion order, and the watch and wake-up-path limits are not enforced;
- a `CLONE_VM` child process is a copy (`vfork` parent sleeps correctly but does not see the child's stores); processes sharing tables with their parent, `CLONE_PARENT`, `CLONE_INTO_CGROUP`, namespaces, and the requeue-PI futex operations are unsupported; a pidfd sees another process's zombie as gone and names no thread of another process, `pidfd_getfd` reaches only the caller's descriptors, and `PIDFD_GET_INFO` has no cgroup ID, the host's credentials for another process, and exit information only for the caller's threads and reaped children; signals to other processes are host signals (no `sigqueue` values, real-time signals only to the sender, `kill(-1)` limited to children, and on macOS hosts a signal from a process outside `rax-user` may lose its sender when it arrives while the target forks or one of its children exits) and `PR_SET_PDEATHSIG` is never delivered; a thread must share the descriptor table and file-system context (so `unshare` of either is `EINVAL` while other threads exist, and namespaces are `EPERM`);
- no vDSO image (AArch64 and RV64 map a `[vdso]` page holding only the signal-return trampoline, an ARM EABI task has the `[vectors]` kuser helpers and a `[sigpage]` with the return code, and no `AT_SYSINFO_EHDR` is given); an x86-64 process's `INT 0x80` calls return `-ENOSYS` (after seccomp has checked the call);
- i386 (ELF32) compatibility is partial: matching-layout calls and explicit conversions cover file/path operations, split offsets, stat/statfs variants, directory entries, record locks, exec vectors, TLS, mapping, 32-bit IDs, `time32`/`time64` clocks and timers, process and resource layouts, signal dispositions, masks, alternate stacks, and `struct compat_siginfo`, i386 signal frames with `sigreturn` and `rt_sigreturn`, threads (`clone`/`clone3` with `struct user_desc` TLS, 32-bit robust lists, `futex_time32`), sockets (`socketcall`, `struct compat_msghdr` and 32-bit control messages, old timeouts, interface requests), System V IPC (the `ipc` multiplexer with the old and `*64` structures), POSIX message queues, asynchronous I/O, `select`/`pselect6`/`ppoll` (32-bit fd set words and timeouts), seccomp filters (`struct compat_sock_fprog`), tracing (a 32-bit tracer's words, structures, and i386 register view; the i386 register sets of a 32-bit tracee), and selected memory/event controls. The owning `crates/user/linux/src/syscall/compat/` table determines exact support; unconverted calls return `ENOSYS` and unsupported `ioctl`s `ENOTTY`. `SYSENTER` raises `SIGILL`, and there is no ELF 32-bit vDSO (a `[vdso]` page holds only the signal-return trampolines). With `smir-jit`, hot regions of i386 code that pass admission run natively, and the rest is interpreted. Unit coverage is under `crates/user/linux/src/tests/i386/` and `crates/user/linux/src/abi/compat/tests.rs`; the fixture comparison includes an i386 subset recorded on Linux 6.19 for x86-64 under QEMU, while the program corpus is 64-bit only;
- ARM EABI (ELF32 `EM_ARM`) compatibility is partial: it follows an arm64 kernel's `CONFIG_COMPAT` (arm64's `syscall_32.tbl`, `SVC` with R7, `AT_PLATFORM` `v8l`, no compat vDSO), with the `aarch32_*` register-pair wrappers, the EABI `struct stat64` and `struct compat_flock64`, `statfs64`'s size fixup, direct System V IPC calls with `IPC_64` and a 16 KiB `COMPAT_SHMLBA`, the private calls `cacheflush` and `set_tls`, and the AArch32 signal frames; the rest is i386's table where the layouts agree (`crates/user/linux/src/syscall/compat/arm.rs`). `ptrace` has arm64's AArch32 register views (`compat_arch_ptrace`'s requests, `user_aarch32_view`, `user_aarch32_ptrace_view`), without the hardware breakpoint requests and sets. This Armv8 compat behavior is the default. A program whose `.ARM.attributes` name a pre-Armv6 core, or a core chosen with `--arm-cpu`, gets that core's instruction set, `AT_PLATFORM`, HWCAP, and `uname` machine name instead. The AArch32 core's NEON coverage has gaps. Unit coverage is under `crates/user/linux/src/tests/arm/`, and [Arm and Thumb fixture programs](../../tests/fixtures/user/linux/README.md) (the ARM-only `armframes` among them) are recorded on Linux 6.19 for arm64;
- the emulated inotify backend (all hosts but Linux) reports only what `rax-user` processes of the host user do (another host program's changes are not seen), follows an open file's renames only within its own process, ends an inode another process removed while it was open here at once rather than at the last close, never reports `IN_UNMOUNT`, shows no file handles in `fdinfo`, and counts against the limits of a fresh kernel (128 instances, 1048576 watches, 16384 queued events); a forked process's shared closes are lost if `rax-user` itself is killed; with the host's inotify, a directory listing is read through a separate host description and `sendfile` or `copy_file_range` past 1 MiB report an access and a modification per MiB, and synthesized `/proc` entries are watched through stand-in files that report nothing;
- io_uring models Linux 6.19's rings (setup and its checks, the ring and SQE mappings, submission and the SQ index array, CQ overflow, waits with timeouts and signal masks, `poll`, and `fdinfo`), NOP, `IORING_OP_FILES_UPDATE`, reads and writes (`READ`, `WRITE`, `READV`, `WRITEV`, and their registered-buffer forms, at an offset or the file position, of every kind of file), `FSYNC`, `SYNC_FILE_RANGE`, `FALLOCATE`, `FADVISE`, `MADVISE`, `FTRUNCATE`, `OPENAT`, `OPENAT2`, `CLOSE`, `FIXED_FD_INSTALL`, `PIPE` (into descriptors or registered slots), `STATX`, `RENAMEAT`, `UNLINKAT`, `MKDIRAT`, `SYMLINKAT`, `LINKAT`, `FGETXATTR`, `GETXATTR`, `FSETXATTR`, and `SETXATTR` requests (their names and set values read as they are prepared), `POLL_ADD` (one-shot and multishot) and `POLL_REMOVE` (with its event and user-data updates) requests, `TIMEOUT` (expiring on any of its clocks, relative or absolute, or counting completions; `IORING_TIMEOUT_ETIME_SUCCESS`; multishot), `TIMEOUT_REMOVE` (removals and updates of timeouts and linked timeouts), `LINK_TIMEOUT`, and `ASYNC_CANCEL` (by user data, file, registered file, or operation, one, all, or any) requests and `IORING_REGISTER_SYNC_CANCEL`, socket requests (`SEND`, `RECV`, `SENDMSG`, `RECVMSG` with their headers read as they are prepared, `MSG_WAITALL` counted in parts, `IORING_RECVSEND_POLL_FIRST`, and `IORING_CQE_F_SOCK_NONEMPTY`; `SOCKET`, `BIND`, `LISTEN`, `CONNECT`, `SHUTDOWN`; `ACCEPT` one-shot and multishot, into descriptors or registered slots, with `IORING_ACCEPT_DONTWAIT`), provided buffers (groups that `PROVIDE_BUFFERS` and `REMOVE_BUFFERS` manage; buffer rings in the process's memory or mapped from the ring with `IOU_PBUF_RING_MMAP`, consumed in part with `IOU_PBUF_RING_INC`, and their heads, `IORING_REGISTER_PBUF_STATUS`) that `READ`, `READV`, `RECV`, `RECVMSG`, and `SEND` select, reported with `IORING_CQE_F_BUFFER` and `IORING_CQE_F_BUF_MORE`, bundles (sized by the vector array of the message state a ring caches, as Linux's are), multishot `RECV` and `RECVMSG` (`struct io_uring_recvmsg_out`) and `READ_MULTISHOT`, waits that a timeout's expiry ends, requests that wait for their files, the poll table they share with poll requests (listed in fdinfo's `PollList` by hash bucket), their wake-ups (looked for as the process's system calls begin and end, and waking a call that sleeps; the newest of the requests one wake-up reaches first; a wake-up of io_uring's own, from a polled ring's CQ or a registered eventfd's signal, ending a multishot poll), links, drains, `IOSQE_CQE_SKIP_SUCCESS`, `IOSQE_ASYNC`, task work (deferred with `IORING_SETUP_DEFER_TASKRUN`), and the registration of probes, personalities, eventfds, disabled rings, ring descriptors, and files and buffers (updates, tags posted as their nodes are released, sparse tables, the allocation range, cloning between rings, and the pages charged to `VmPin` and, without `CAP_IPC_LOCK`, to the user's `RLIMIT_MEMLOCK` with the rings' own pages); every other operation fails with `EOPNOTSUPP` (and the probe reports it unsupported), the other registrations are `EINVAL`, and a submission queue polling thread, polled completions, rings in the process's memory, and mixed-size entries are refused at setup (`EINVAL`); requests for the async workers run as a worker that picks them up at once would, and completions another process posts to a shared ring are seen within 2 ms; a forked child shares a ring's memory but not its requests or registrations, and a private mapping of a ring is a copy from its first access (Linux's pages are copied on the first write); a registered buffer is its guest address range rather than the pages pinned when it was registered (Linux keeps using those pages after the range is unmapped or remapped), a writable shared mapping of a regular file can be registered (Linux refuses long-term pins of file systems that track dirty pages), and the user's charge is counted per process (Linux's is shared by all of the user's processes); a regular file's read or write completes as the request is issued, as Linux's does with a warm page cache on a file system that supports it (on tmpfs Linux passes it to its async workers, so its completion comes later), a read or write of a file without the operation fails at once (Linux first waits for a pollable one without `FMODE_NOWAIT` to be ready), a waiting request's retry or poll's task work runs in whichever thread next makes a system call (Linux's runs in its submitter), a task that execs cancels its waiting requests, polls, and timeouts together with their hard links, timers expire as the process's system calls begin and end (a call that sleeps wakes for them; the process running on without a system call sees them late), a buffer ring in the process's memory is its address range (Linux uses the pages pinned when it was registered), every pollable file counts as supporting `FMODE_NOWAIT` (a multishot request passed to the async workers waits for its file; Linux runs one on a file without it once, in a worker), zero-copy sends are not modelled, a TCP receive's "data left" is the host's queued bytes (after the peer's FIN, 1), a cancellation never finds a request the async workers are running (they run as it is issued, so `EALREADY` never comes from them and `IORING_REGISTER_SYNC_CANCEL` never waits), and a multishot poll sees a wake-up as a wanted event that appeared or a level (bytes queued, a counter) that grew since the process's last system call began or ended, so a wake-up that changed neither, or one another process undid before then, reports nothing; an operation the workers run that would sleep (an `O_CREAT` open of a FIFO without the other end) completes with `EAGAIN` rather than sleeping, and `IORING_OP_OPENAT2`'s resolution flags are refused as `openat2`'s are;
- seccomp has no user notification (`SECCOMP_FILTER_FLAG_NEW_LISTENER` is `EINVAL`, as on a kernel without it, so `SECCOMP_RET_USER_NOTIF` is `ENOSYS`) (`SECCOMP_RET_TRACE` is `ENOSYS` unless a tracer asked for the event); `SECCOMP_RET_LOG` and `SECCOMP_FILTER_FLAG_LOG` log nothing, `SECCOMP_FILTER_FLAG_SPEC_ALLOW` changes nothing, and `CAP_SYS_ADMIN` is being root;
- scheduling attributes are recorded and reported, not acted on; the kernel modelled has `CONFIG_HZ=250`, no utilization clamping (`EOPNOTSUPP`), and no `SCHED_EXT`; another process's tasks are not reachable (`ESRCH`), so process groups and users hold the caller's threads only (root always having tasks another user may not give an I/O priority); deadline admission counts only the caller's threads; a child process made with `CLONE_IO` gets a copy of the I/O context rather than sharing it (threads share it);
- POSIX message queues are shared only among `rax-user` processes (the namespace directory of the host user, which host programs do not see; `/dev/mqueue` is not provided); `RLIMIT_MSGQUEUE` and `queues_max` count only queues that have names; a waiter sees another process's change within 2 ms, and a registration not renewed for a second (a stopped process's) is passed over; `SIGEV_THREAD` notifications are refused (`ENOSYS`); a notification is sent even to a process that has since executed another program, and a real-time notification signal reaches only the process that sent the message, because no host passes it to another process; a queue's descriptor passed with `SCM_RIGHTS` reaches only its own process, and file locks on one are granted without a host lock;
- machine administration and mounts: root passes the capability checks, and each change is then refused with `EOPNOTSUPP` (the host's machine, clock, names, and mounts are not the guest's to change); the kernel log is empty and `dmesg_restrict` is set; the NTP state is always the kernel's boot state (an unsynchronized clock), whatever the host's; kexec is absent (`ENOSYS`); `clock_settime`, like `clock_gettime`, finds no other process's CPU-time clock (`EINVAL`); `open_tree` of a descriptor without a host file (a pipe, socket, or anonymous file) through `AT_EMPTY_PATH` shares that descriptor's description; where Linux 7.0 changed an answer (`settimeofday` refusing a whole second of microseconds before reading a bad time zone, `pivot_root` looking up its paths before `may_mount`, `OPEN_TREE_NAMESPACE`), the answer is Linux 6.19's;
- a private file mapping copies each page at its first touch (later file changes do not reach it); a shared mapping of a block device is a copy; another process truncating a file mapped shared here, past a page touched here, faults `rax-user` instead of raising the guest's `SIGBUS`; a `memfd` passed to another process or reopened through `/proc` is an ordinary file there (no seals), `F_SEAL_WRITE` counts only this process's writable shared mappings, and an `MFD_HUGETLB` `memfd` cannot be mapped;
- socket families other than `AF_UNIX`, `AF_INET`, `AF_INET6`, and `AF_NETLINK` are `EAFNOSUPPORT`; on macOS hosts netlink has only `NETLINK_ROUTE` (other protocols are `EPROTONOSUPPORT`), answers only link and address requests (routes, neighbours, rules, and changes are `EOPNOTSUPP`, changes `EPERM` without privilege), reports the host's interface names (such as `lo0`) and 32-bit counters, leaves out rtnetlink attributes about kernel internals, sends no notifications to joined groups, refuses messages to other sockets' ports (`ECONNREFUSED`), gives a forked child a copy of a socket rather than sharing it (and passed with `SCM_RIGHTS` a socket reaches only its own process); interface changes (`SIOCSIF*`, `SIOCADDMULTI`, IPv6's `SIOCSIFADDR`) are `EOPNOTSUPP` with privilege on macOS hosts, and the requests whose `ifr_data` points to more data (`SIOCETHTOOL`, `SIOCWANDEV`, the time-stamping and private requests) are `EOPNOTSUPP` on every host; routing, ARP, bridge, VLAN, and wireless requests are not socket requests here (`ENOTTY`); options and IP control messages without a host counterpart are accepted without effect; an `SCM_RIGHTS` description without a host descriptor reaches only its own process, and one reaching another process keeps only its access mode and `O_APPEND`; `SO_PASSCRED` reports the connected peer; a Unix stream's queued bytes (`SIOCINQ`, and `msg_inq` for io_uring) are the bytes left to read, where Linux 6.19 counts each queued skb whole, one read in part too; a relative Unix path is reported as it was bound within one process and on Linux hosts without `--sysroot`, and otherwise a socket of another process shows the absolute path; on macOS hosts, abstract names are files in a per-user directory, sequenced-packet Unix sockets are unavailable, and a peer's `SHUT_RD` is not reported by `poll`;
- `madvise` guard regions (`MADV_GUARD_INSTALL`/`REMOVE`) are refused with `EINVAL`; memory locking changes what the calls refuse and brings pages in, but nothing here is paged out anyway; the `[stack]` VMA is mapped at its full `RLIMIT_STACK` size from the start, so `mlockall(MCL_CURRENT)` locks and brings in all of it and `VmSize` and `VmLck` count it whole, where Linux counts the stack as it grows;
- linked-process tracing can read current guest procfs files and reopen memfds with immutable seals for independent I/O positions and shared mappings (see [the SDE regression](../development/rax-user-sde-repro/README.md)); other process-memory and generic kernel-object operations remain limited: `process_vm_readv` and `process_vm_writev` refuse it with `EPERM`, `process_madvise` with `EACCES`, and `kcmp` with `EPERM`, as a denied `ptrace_may_access` does, for root and same-user callers too; `kcmp` compares open file descriptions by the emulator's own objects, so one description received from another process through `SCM_RIGHTS` twice is two there (the kernel's is one); the kernel modelled has no `CONFIG_NUMA` (like the recording kernel), so the memory-policy calls (`get_mempolicy`, `set_mempolicy`, `mbind`, `migrate_pages`, `move_pages`, `set_mempolicy_home_node`) are `ENOSYS`;
- System V objects are shared only among `rax-user` processes (the namespace is a directory of the host user's, which host programs do not see) and are counted against the limits of a fresh kernel (`SHMMNI`, `SHMMAX`, `SHMALL`); `SHM_HUGETLB` finds no huge pages (`ENOMEM`), `SHM_LOCK` pins nothing, a killed process's attaches count until it is reaped, and `/proc/sysvipc` is not provided; a waiting semaphore operation tries again every 2 ms rather than being woken in queue order, and a killed process's undo adjustments apply once it is reaped; undo adjustments are recorded per process, so those of a thread with its own list (made without `CLONE_SYSVSEM`) wait for the process's exit while another thread holds a list, and a child process made with `CLONE_SYSVSEM` keeps its adjustments rather than sharing its parent's list; a waiting message receiver finds a message on its next try rather than being handed it as it is sent, so another receiver may take it first;
- process tracing reaches linked ancestors and descendants (including after an intermediate parent exits) and the processes its tracees fork: an unrelated process, which Linux with Yama's classic permissions would let a same-user tracer attach to, is refused with `EPERM`, and a thread of another process is reached only as that process's main thread; a parent that is not a `rax-user` process traces a `PTRACE_TRACEME` thread that never goes on from a stop; the RISC-V vector, SVE, and AArch64 watchpoint register sets are not implemented (`EINVAL`), although AArch64 execution breakpoints (`NT_ARM_HW_BREAK`) are, and the vfork events of a `CLONE_VFORK` thread are not implemented either; the emulated x86-64 CPU does not track the init state of XSAVE components, so `NT_X86_XSTATE` marks every enabled component in use; a traced process's group stop stops its traced threads only (its untraced threads go on), its real parent is not told of it or of its end, the real parent of a process traced by another learns of its exit (`SIGCHLD`, `wait`) from the host as it happens rather than once the tracer has reaped it, and `SIGSTOP` from a process other than a child or the parent, or to a process group, still stops the host process of a traced receiver; x86-64 debug registers are reached through `PTRACE_PEEKUSR` and `PTRACE_POKEUSR`: DR0 to DR3 and DR7 set execution breakpoints, DR6 reports the last debug status, and a data watchpoint is accepted without an error but never stops the tracee; segment selectors are checked but not kept; only root holds `CAP_SYS_ADMIN` for `PTRACE_O_SUSPEND_SECCOMP` and the seccomp filter queries;
- splicing moves bytes through the host's pipes, not the kernel's pipe buffers: a transfer ends where the host pipe is full (a `vmsplice` of many small vectors fills a kernel pipe's sixteen buffers sooner) and never gifts or moves pages; bytes taken from a pipe or stream that the destination then refuses (a socket shut down for writing, a file system out of space) are lost, where the kernel leaves them in the pipe; `tee` needs the host's `tee(2)` and fails with `EINVAL` on other hosts; block devices cannot be spliced (`EINVAL`), and synthesized `/proc` files are taken to have `splice_read`;
- asynchronous I/O: a waiting `IOCB_CMD_POLL` completes when a thread next enters a system call or wakes in one (a thread that goes to sleep while it waits also wakes for its file), not at the file's wake-up itself, so a thread already asleep when it was submitted, or one running without system calls, sees it late; it completes with the key of the wake-up its file's readiness implies (a socket's state change, which wakes without a key, reports the key of the readiness it brings); character devices are taken to have a poll operation (the memory devices, which have none, then wait instead of refusing an event they cannot report); `RWF_DONTCACHE` is taken as supported on regular files and `RWF_ATOMIC` on none, and the other `RWF_*` flags apart from `RWF_NOSIGNAL` are accepted without effect (as by `preadv2` and `pwritev2`); `aio-nr` counts this process's contexts, not the machine's; a context destroyed by another thread while an `io_submit` of it sleeps in a transfer ends that call with the requests before it;
- file locks are host locks: a waiting POSIX lock call detects no deadlock (where Linux fails with `EDEADLK`, it waits until a signal), macOS hosts have no OFD locks (`F_OFD_*` fail with `EINVAL`), and descriptions the host cannot lock (anonymous inodes, synthesized `/proc` files, and on macOS hosts pipes and sockets) are granted every lock;
- extended attributes are the host file's: no POSIX ACLs (`system.posix_acl_*` is `EOPNOTSUPP`), a Linux host also requires its own privilege for `trusted.*`, and a macOS host keeps names it cannot hold under a hashed name; device nodes need a host that lets `rax-user` make them;
- terminal attribute changes are not applied to the host terminal.

## SMIR and JIT status

### Established SMIR/JIT surfaces

- shared IR data structures, lifters, interpreter, optimizer, native lowerers, executable-memory runtime, cache, and hot-region integration exist;
- the root `smir-jit` feature is enabled by default;
- x86-64, AArch64, RISC-V, Hexagon, and eBPF guests have native regions on x86-64 and AArch64 hosts. The scope depends on the [guest and the host](../architecture/smir.md#guests-and-hosts);
- [32-bit Arm guests](../architecture/arm/README.md#native-execution-of-a32-and-thumb-code) have native regions in `rax-user` and on the S3C64xx, ARM926 and S5L8900 boards on both hosts;
- [Cortex-M guests](../architecture/arm/README.md#native-execution-of-cortex-m-code) have native regions on both hosts;
- the engines and the `rax_vm` machines of the C API have [native code](../../capi/README.md) for every guest when they are built with `jit`;
- architecture-specific lift and lower tests are present;
- unsupported regions are intended to remain interpreted rather than being compiled speculatively.

### Required SMIR/JIT qualifications

- JIT availability is not JIT admission.
- Admission differs by host and guest. The x86-on-AArch64 route has no admission gate: instructions without native code call the interpreter within the region.
- Register, flag, memory, calls, helper ABI, width, host feature, exceptions, and control flow are independent correctness obligations.
- Interpreter/JIT equality tests apply to the state projection and regions exercised.
- Runtime verification changes performance and does not replace independent oracle comparison.
- Self-modifying code and cache invalidation require dedicated machine-level evidence.

## Machines and devices

### Current machine classes

The source tree contains:

- PC/x86 platform code;
- AArch64 virtual machine and FDT construction;
- S3C64xx/S3C6410 and S5L8900-oriented Arm work;
- the ARM926 Versatile/PB and Integrator/CP boards;
- Cortex-M-related platform paths;
- an experimental [GT-B2710 runner](../development/gt-b2710.md), built as an example program;
- RISC-V bare-metal and virt firmware profiles, and the Google Security Chip board;
- Hexagon bare-metal, Monitor, and Comet HVM machines;
- microkernel-specific launch integration.

### Device-status rule

A device can be:

1. implemented as a model;
2. reachable through an I/O bus;
3. attached by a machine;
4. enabled only by `--pci-devices`;
5. enumerated by a guest;
6. driven successfully by a guest;
7. included in checkpoint state;
8. covered by machine tests.

Do not collapse those stages into “supported.”

### Current platform limitations

- serial console is the maintained UI;
- VGA is not a general wired display path;
- optional e1000, AHCI, NVMe, AC'97, and UHCI attachment is aggregate and off by default;
- PCI interrupt behavior is not equivalent to a production platform and has historically used polling-oriented integration;
- device reset, DMA, interrupt, migration/checkpoint, and guest-driver behavior require separate evidence.

## Observability and checkpoints

- `rax --trace` needs the `trace` feature and records only x86-64 guests on the software backend. `rax-user --trace` works in every build;
- `rax-user --record` and `rax --record` work in every build and store the executed instructions with registers and memory accesses. `rax` records only on the software backend. Vector registers need `--record-profile full`. Recordings of the GSC board have no memory accesses, and those of Cortex-M and Hexagon machines neither registers nor memory accesses. See [registers and memory in recordings](../operations/observability.md#registers-and-memory-in-recordings). The [`.rxt` format](../specifications/rxt/README.md) is a draft, so later versions may reject its files;
- `rax --gdb` needs the `debug` feature. `rax-user --gdb` works in every build;
- in `rax`, a debugger can single-step only x86-64 and Hexagon guests on the software backend and x86-64 guests on Intel HVF. Breakpoints work only on the first two. See the [backend capability matrix](../operations/observability.md#backend-capability-matrix);
- `rax --profile` needs the `profiling` feature and counts only x86-64 guests on the software backend;
- whole-machine `.rxc` checkpoints include embedded configuration, CPU/memory/device/timing data according to the current snapshot contract;
- `--resume` is a legacy restore-into-reconstructed-machine path and is not interchangeable with `--checkpoint`;
- checkpoint compatibility across commits is not an unlimited stable serialization guarantee.

## Build and host support

- Rust edition 2024 is used;
- root defaults are `all-guests`, `all-personalities`, `kvm` and `smir-jit`;
- KVM dependencies are Linux-target-gated;
- raw terminal mode is Unix only. Interrupt handling and executable memory have Unix and Windows implementations;
- on Windows hosts, CI tests the C API and the Windows personality of `rax-user`. The `rax` VM has no recorded boot there;
- checked-in x86-64 Rust flags target x86-64-v3, excluding older CPUs unless overridden;
- HVF requires macOS and code signing with the supplied entitlement;
- the microkernel needs nightly Rust, `rust-src`, and object-copy tooling.

## Testing and false-green risks

External-oracle and host-specific tests can skip because of:

- absent `/dev/kvm` or permission;
- wrong host architecture or CPU feature;
- missing QEMU user-mode binary;
- missing cross-compiler/assembler/linker;
- unsupported QEMU ISA revision;
- missing LLVM/APX tooling;
- filtered, ignored, or feature-elided targets.

Therefore, report:

```text
command
Cargo features
target name
running N tests
passed/failed/ignored/skipped counts
skip messages
host and external-tool versions
```

A green process result without those facts is not a complete validation statement.

## C/C++ embedding status

The `rax-capi` workspace member exposes a stable hand-authored C header and C++17 wrapper. Its current documentation states:

- arbitrary memory mapping and code/data loading;
- register access;
- run, bounded execution, and step on every architecture (Hexagon per packet; since ABI 1.5), with a halted vCPU resumed by `rax_emu_start`;
- code, block, interrupt, I/O, MMIO, invalid-instruction, memory, and user-mode system-call hooks. Memory hooks work on x86-64, AArch64, and user-mode AArch32 engines. On other engines `rax_hook_add_mem` returns `RAX_ERR_UNSUPPORTED`;
- user-mode (process-level) execution for x86 (64-bit and 32-bit compatibility mode), AArch64, and RV64 since ABI 1.5, and for little-endian AArch32 in ARM or Thumb state since ABI 1.7. Region permissions are enforced, and system calls and exceptions return to the embedder;
- complete Windows (ABI 1.8), Linux (1.9), and macOS (1.10) programs through `rax_process_*`, with RAX's own operating system services;
- machines with several vCPUs through `rax_vm_*` (ABI 1.20);
- context save/restore, including the RISC-V privilege level, CSRs, and vector state;
- stateless decode/analysis, with x86 decoded in the selected 16-, 32-, or 64-bit code size (effects for 64-bit code only);
- panic containment as `RAX_ERR_INTERNAL`;
- no global state. `rax_engine` handles start no threads. Process handles, parallel `rax_vm_run` calls, and batch calls with more than one worker do;
- one engine handle is not thread-safe, except for `rax_emu_stop`, while distinct handles can run independently.

The C backend selector offers only the software emulator, not KVM or HVF, so the embedding interface does not cover every backend of the root CLI. Its engines own no devices and ignore `RAX_MACHINE`. `RAX_ARCH_CORTEXM` (ABI 1.5) is a Cortex-M4 without the Floating-point Extension whose System Control Space is reached through registers, not memory; its integer and DSP instruction semantics and exception entry are checked against QEMU's `mps2-an386` Cortex-M4 by a checked-in 1 392-case corpus. A `RAX_MODE_USER` engine returns system calls to the embedder and has no operating system personality. Use `rax_process_*` for a complete program.

## Security posture

`rax` executes untrusted guest-controlled instruction streams and parses executable/kernel/media formats. It is a research emulator, not a hardened sandbox or security boundary.

Before security-sensitive deployment, independently evaluate:

- decoder and loader memory safety;
- guest-to-host bounds checks;
- arithmetic overflow and allocation limits;
- device DMA and MMIO validation;
- executable-memory W^X transitions;
- FFI argument validation and panic containment;
- denial-of-service through infinite execution or pathological inputs;
- checkpoint deserialization trust;
- external debugger exposure;
- supply-chain and dependency policy.

See [SECURITY.md](../../SECURITY.md) for private vulnerability reporting and maintenance scope.

## Licensing boundary

RAX is licensed under the [MIT License](../../LICENSE).
Third-party components are covered by their respective licenses; see
[THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).

## Adoption checklist

Before depending on a path, answer:

- Is the architecture selector public and accepted?
- Is the machine constructible from documented inputs?
- Does the chosen backend run on the intended host?
- Is the required image format documented?
- Which exact milestone has been demonstrated?
- Which tests execute on the intended host rather than skip?
- What state does the oracle compare?
- Which features and environment variables change behavior?
- What happens on unsupported instructions, devices, and JIT regions?
- Is checkpoint compatibility required?
- Is untrusted guest input in scope?
- Is the license grant packaged in the repository?

## Related pages

- [Architecture overview](../architecture/overview.md)
- [Verification model](../development/verification.md)
- [Test target map](../development/testing/README.md)
- [Machines](../architecture/machines.md)
- [Devices](../architecture/devices.md)
- [Documentation policy](../documentation-policy.md)
