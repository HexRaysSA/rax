[← Documentation home](../../README.md)

# Architecture overview

`rax` separates four questions that are easy to conflate in emulator documentation:

1. **Which guest ISA is being decoded?**
2. **Which machine supplies the guest address map, boot protocol, and devices?**
3. **Which execution mechanism runs the guest?**
4. **Which observation and validation surfaces are active?**

A command is only fully described when all four are known. `--arch x86-64 --backend emulator`, for example, chooses an x86-64 software CPU, but the image format still determines whether the machine follows direct Linux loading or the legacy bootable-ISO path. Enabling the `trace` Cargo feature adds a trace implementation, but it does not make KVM execute one observable instruction at a time.

## Runtime layers

```text
CLI / TOML / checkpoint
          │
          ▼
validated runtime configuration
          │
          ├── machine selection ──► boot protocol, address map, devices
          │
          └── backend selection ──► KVM / HVF / software vCPU
                                      │
                                      ├── guest ISA decoder and semantics
                                      └── SMIR lift / interpret / optimize / lower
```

The source tree reflects those boundaries:

| Directory | Owns |
|---|---|
| `crates/isa/` | Guest instruction decoding, architectural state, and instruction semantics |
| `crates/platform/src/` | AArch64 virt address map, device tree writer, PC ACPI and MP tables shared by backends and machines |
| `crates/vm/src/machine/` | Shared machine selection, with loaders, address maps and device wiring grouped by guest family |
| `crates/backend/src/` | Software, KVM and HVF virtual machines |
| `crates/backend/emulator/src/` | Software `VCpu` adapters and board runtimes |
| `crates/devices/core/src/` | I/O buses, PCI, storage media and device checkpoint encoding |
| `crates/devices/src/` | Device models and platform re-exports |
| `crates/devices/pc/src/` | Local APIC, I/O APIC, HPET and PIIX4 power management |
| `crates/devices/arm/src/` | GICv3, PL011 and Samsung S3C64xx |
| `crates/vm/src/` | Configuration, backend creation, runtime coordination and checkpoints |
| `crates/smir/` | Cross-ISA IR, lifting, interpretation, optimization, and native lowering |
| `crates/oracle/src/` | Stateless instruction decoding and SMIR analysis |
| `crates/user/` | Process-level address spaces, CPU adapters, and the Linux, Darwin and Windows personalities |
| `crates/vm/src/debug/` | Interactive debugger protocols |
| `crates/observability/src/` | Tracing and profiling |
| `crates/host/src/` | Terminal lifecycle, console input and the Ctrl+C callback |
| `crates/record/src/` | Format of [execution recordings](../specifications/rxt/README.md), and the recorder that CPUs report instructions to |
| `crates/digest/src/` | SHA-256 for checkpoints, storage images, guest file identities and recordings |
| `crates/elf/src/` | ELF decoding shared by machine loaders and process personalities |
| `src/{backend,devices,host,isa,observability,smir,user,vm}/` | Compatibility exports |

Machines may use a backend during initialization, but backends cannot depend on machines or the VM runtime. Address maps that both need live in `crates/memory/src/` for PC RAM and in `crates/platform/src/` for the AArch64 virt board. ISA semantics and device models remain owned by their respective directories.

## Guest architecture selectors

A TOML configuration names the architecture with one of these values:

```text
x86_64
hexagon
aarch64
armv7a
armv8a32
armv5tej
cortex_m
cortex_r
riscv64
```

The `--arch` option uses the same names, except for `x86-64`, `cortex-m` and `cortex-r`. No CPU implements `armv8a32` and `cortex_r`. Both are accepted, but a VM that selects one does not start.

Image detection can infer x86-64, AArch64, RISC-V, Hexagon, or 32-bit Arm from recognized ELF machine identifiers, and can recognize a Linux AArch64 `Image` through its header magic. Reproducible scripts should still set `arch` and `backend` explicitly.

Architecture names describe a CPU family. They do not imply that every family has a Linux-capable machine:

| Architecture family | Software execution | Hardware-assisted execution | Established machine-level use |
|---|---:|---:|---|
| x86-64 | yes | KVM on Linux x86-64 hosts; HVF on Intel macOS | direct Linux boot, PC devices, real-mode and ISO boot, [PC firmware](machines.md#x86-real-firmware-pc-machine---bios) such as SeaBIOS with `--bios` on the software backend |
| AArch64 | yes | HVF on Apple Silicon | generated-DTB Linux virtual machine |
| AArch32 / Thumb | yes | no | Armv7 device-tree path and selected SoC profiles; the [bundled ARMv6 Linux image](machines.md#32-bit-arm-paths) reaches a BusyBox shell on the S3C64xx board |
| Cortex-M | yes | no | microcontroller/profile-specific execution and platform work |
| Cortex-R | no; a run ends with an error, `Unsupported architecture: CortexR` if there is a device tree | no | none |
| Hexagon | yes | no | bare-metal ELF and [Comet HVM Linux](hexagon/README.md#booting-comet-linux) |
| RV64 | yes | no | bare-metal ELF and [Linux through OpenSBI](riscv/README.md#linux-through-opensbi) |

## Execution backends

The backend selectors below belong to the `rax` machine application. The
separate `rax-user` process application detects its Linux ABI from the ELF
header and uses the software CPU adapters without machine or device construction.

### Software emulator

The software backend owns the architectural step loop. Its behavior is inspectable because decode and execute occur in-process. What it exposes depends on the guest:

- instruction tracing and profiling record x86-64 guests only;
- [execution recordings](../operations/observability.md#execution-recordings)
  (`--record`) store the executed instructions of every guest;
- GDB single-step and breakpoints work for x86-64 and Hexagon guests;
- instruction-count snapshots and software MMUs also serve other guests;
- x86-64, AArch64, RISC-V, Hexagon and some 32-bit Arm guests can run [native SMIR code](smir.md#guests-and-hosts).

The [backend capability matrix](../operations/observability.md#backend-capability-matrix) compares the backends.

### KVM

KVM executes supported x86-64 guest code on the host CPU and exits primarily for I/O, faults, and configured virtualization events. It is used both as a fast machine backend and as a hardware reference in selected differential tests. KVM execution is not equivalent to interpreter-level observability: enabling a trace or profiler feature does not make every hardware-retired guest instruction pass through the software step loop.

### Hypervisor.framework

The HVF feature provides the macOS hardware-virtualization backend. On Apple Silicon, the established path runs AArch64 guests and requires the binary to carry the Hypervisor entitlement. Hardware-assisted execution shares machine construction and device wiring with the corresponding platform path where the implementation supports it, but it has different observation and interruption behavior from the interpreter.

## Machine and ISA are separate

The ISA answers questions such as:

- how an instruction is decoded;
- which registers and flags it reads and writes;
- which exception it raises;
- how memory operands are formed;
- how vector and floating-point state is represented.

The machine answers different questions:

- where RAM begins;
- where a kernel or ELF is loaded;
- which boot state is synthesized;
- which UART, interrupt controller, timer, PCI bridge, or firmware interface exists;
- how guest shutdown and host console input are delivered.

This distinction matters for status claims. “The AArch32 decoder implements an instruction” is not the same claim as “an AArch32 Linux machine boots.” “An e1000 model exists” is not the same claim as “the selected machine wires it and a guest driver has exercised it.”

## State and retirement

The architecture-specific vCPU owns registers, flags or condition state, the instruction pointer, architectural control state, and pending exceptions. The VM runtime supplies guest memory and devices. An instruction is considered retired only after its architecturally visible effects have committed according to the relevant execution path.

For packetized Hexagon execution, retirement occurs at packet scope rather than after each individual instruction encoding. For JIT regions, native execution must preserve the same externally visible state transition as the interpreter for the admitted region. Faulting and replay-sensitive boundaries therefore restrict region construction.

## Process execution without a machine

`rax-user` connects `user::linux` to `user::{image,mm,cpu}` and the ISA cores.
It loads Linux ELF programs for x86-64, AArch64 and RV64, with partial
support for i386 and Arm EABI. It supplies guest VMAs, syscall
dispatch, signals, threads, files, sockets, IPC, and guest `ptrace`; it does
not require a kernel image, firmware, interrupt controller, or board.

Linux guest threads can run in parallel or share one host thread.
A guest `fork` creates a host process and `execve` replaces its guest image.
See [User-mode emulation](user-mode.md) for ABI and host boundaries,
including the Darwin and Windows personalities.

## VM execution coordinator

The VM execution coordinator selects online vCPUs and handles I/O on behalf of
the vCPU that issued it. Software CPUs execute bounded turns. The selected
machine defines secondary startup and interrupt routing. See [VM SMP](../reference/status-and-limitations.md#vm-smp)
for tested machine and backend combinations.

## Documentation vocabulary

The architecture pages use the following terms deliberately:

- **Implemented:** source contains a reachable decode/execute or machine path.
- **Exposed:** a public CLI, TOML, C API, or runtime selector can request it.
- **Tested:** a named test exercises the claim under stated prerequisites.
- **Differentially compared:** a named harness compared a stated projection of state with a stated reference.
- **Booted:** a named image reached a stated milestone on a stated backend.
- **Complete:** only used when an executable inventory or exhaustive generator defines the relevant finite set and the document names the exclusions.

See [Verification model](../development/verification.md) for the evidence rules and [Status and limitations](../reference/status-and-limitations.md) for the consolidated support matrix.
