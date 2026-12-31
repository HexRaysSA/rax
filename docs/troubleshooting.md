[← Documentation home](../README.md)

# Troubleshooting

Start with the smallest path that removes optional host facilities. Do not debug a custom kernel, custom devices, a cross-ISA JIT, and an external oracle at the same time.

## Establish a known baseline

```sh
cargo build --release --no-default-features --features all-guests,all-personalities

./target/release/rax \
    --backend emulator \
    --kernel guests/linux/aarch64/Image \
    --initrd guests/linux/aarch64/initramfs.cpio
```

This checks the command-line binary, software backend, checked-in AArch64 kernel/initramfs pair, architecture detection, virtual platform, and terminal console without KVM, HVF, the JIT, or external tools.

## Build fails

### KVM crates or host interfaces are unavailable

```sh
cargo build --release --no-default-features --features all-guests,all-personalities
```

Add only the feature needed:

```sh
cargo build --release --no-default-features --features all-guests,all-personalities,smir-jit
```

### HVF reports an entitlement or permission error

```sh
codesign -s - -f --entitlements tools/build/macos/rax.entitlements target/release/rax
```

Run this after the final build. Rebuilding replaces the signed binary.

### The binary requires AVX2/BMI2/FMA on an old x86-64 host

The checked-in build configuration targets x86-64-v3. Remove or override that Rust flag for an older host, understanding that such a build is outside the documented performance baseline.

### Microkernel build requests `-Z build-std`

Use nightly Rust, install `rust-src`, and provide `llvm-objcopy` or `objcopy`.

## Kernel or program is rejected

- Confirm the file exists; normal configuration validation checks the kernel and initrd paths.
- Pass `--arch` explicitly when the image lacks recognizable ELF or AArch64 `Image` metadata.
- For x86-64 Linux, use an ELF `vmlinux` or a bzImage. The software backend and KVM load both formats. A bzImage starts more slowly in the emulator because it decompresses itself in the guest.
- Use an ELF for the RV64 and Hexagon bare-metal loaders unless the specific machine documents a flat-binary path.
- Use `--checkpoint` to restore a `.rxc` machine checkpoint without a kernel. `--resume` reads the same file but still needs a kernel and the other machine options.
- Use `--bios` with `--arch x86-64 --backend emulator` to boot real PC firmware without `--kernel`; `--bios` is rejected on `kvm`, `hvf`, and non-x86 architectures.

## Guest starts but no console appears

- x86 Linux: keep `console=ttyS0` and the early serial parameters.
- AArch64 Linux: keep `console=ttyAMA0 earlycon=pl011,mmio32,0x09000000`.
- Check that the guest expects the UART model and address provided by its machine.
- Do not expect a host VGA window: direct-kernel and legacy El Torito modes do not wire VGA, and real-firmware (`--bios`) mode wires headless `00:02.0` StdVGA without host display output. Observe output via serial or `--debugcon` (use `--debugcon-port 0x402` for SeaBIOS logs).
- Run from a TTY when testing the interactive `Ctrl-A` mux.

## x86 software Linux stalls

Return to:

```sh
make linux
make run-linux
```

The helper command line disables SMP, APIC/LAPIC use, mitigations, KASLR, and tickless timing for the current controlled path. Re-enable one kernel behavior at a time. KVM success does not imply software-interpreter success because the execution engines and machine interactions differ.

## `--trace`, `--gdb`, or `--profile` does not work as expected

Compile the corresponding feature:

```sh
cargo build --release --features trace,debug,profiling
```

Then force the software backend. Hardware virtualization does not supply the same instruction-by-instruction step loop.

The guest matters too:

- `--trace` and `--profile` record only x86-64 guests on the software backend. In all other cases the trace file stays empty and the profile contains no instructions.
- `--gdb` attaches to every guest, but single-step and breakpoints on the software backend work only for x86-64 and Hexagon guests. With other guests you can stop, continue, and read or write registers and memory.

`rax-user --trace FILE` is a separate userland facility and needs no `trace` feature.

For GDB:

```sh
./target/release/rax ... --backend emulator --gdb 1234 --wait-gdb
```

Use `--gdb-trace` or `RUST_LOG=rax_vm::debug::gdb=trace` when packet exchange itself is the problem.

## A test command is green but no comparison ran

External-reference suites self-gate on host architecture, cross-compilers, QEMU binaries, KVM access, and sometimes host CPU features. Inspect:

- the number of tests executed;
- ignored and filtered counts;
- explicit skip output;
- whether the named Cargo integration target was selected;
- whether generated material was included by a runner rather than mistaken for an independent target.

A zero exit status is a process result, not proof of oracle execution. See [Verification model](development/verification.md).

## KVM is unavailable

Check:

```sh
ls -l /dev/kvm
id
```

Possible causes include disabled hardware virtualization, missing kernel modules, container restrictions, or group permissions. Use `--backend emulator` to separate KVM availability from guest correctness.

## QEMU differential suite skips

Confirm the exact user-mode binary required by the architecture:

- `qemu-aarch64`;
- `qemu-arm`;
- `qemu-hexagon`;
- `qemu-riscv64`;
- `qemu-x86_64` for the APX, EVEX and unimplemented-instruction comparisons. These targets also need `--features x86_64-suite`. Without it they run zero tests, print no skip message and pass.

Also check the required cross-compiler or assembler. APX comparison remains special: the staged QEMU path skips until the installed QEMU supports the required encodings, while LLVM is used for encoding provenance.

## JIT does not promote a region

First confirm that `smir-jit` was compiled and `RAX_NO_JIT` is not set. Then consider admission boundaries:

- unsupported SMIR operation (x86 guests on AArch64 hosts call its interpreter function within the region);
- an RV64 entry that is not hot yet, by default before 16 arrivals. Every RV64 instruction can be part of a region;
- a frontier-less spin loop;
- a region previously memoized as ineligible;
- self-modifying code invalidation;
- host CPU feature gates for native vector operations.

Use profiling or JIT counters in the relevant tests rather than assuming that a hot loop compiled. For AArch64 guests, [`RAX_JIT_STATS`](reference/environment-variables.md#rax_jit_stats) reports why instructions were interpreted, and for x86 guests which ones.

## JIT and interpreter disagree

Compare native regions with the interpreter at run time:

```sh
RAX_JIT_VERIFY=1 ./target/release/rax ...
```

In `rax`, this checks x86-64, AArch64, 32-bit Arm, Cortex-M, RISC-V and Hexagon guests on x86-64 and AArch64 hosts, and in the Rust library eBPF programs. AArch64, Cortex-M and RISC-V machines with several vCPUs, and HVM clusters of several Hexagon virtual processors are not checked, nor are x86-64 machines with several vCPUs on AArch64 hosts. For them, compare a run with `RAX_NO_JIT=1`. See [`RAX_JIT_VERIFY`](reference/environment-variables.md#rax_jit_verify).

Then reduce the guest to the smallest region and run the corresponding SMIR/JIT integration target. A mismatch can originate in lifting, optimization, register allocation, lowering, helper calls, state import/export, or the direct interpreter reference; do not assume the lowerer is the only candidate.

## Checkpoint will not resume

- Use `--checkpoint file.rxc` for the self-contained whole-machine format.
- CLI options override embedded values, but a checkpoint is rejected if the backend, architecture, memory size, CPU count, PCI device set, or disk images differ from the saved ones. Leave out those options to use the embedded values.
- `--resume file.rxc` restores the state of the same file into a machine built from the supplied kernel and configuration. It rejects a machine that differs from the saved one. Neither option reads old `.snap` files.
- A normal run validates kernel and initrd files; a checkpoint run intentionally does not require those files because RAM and machine state come from the checkpoint.

## Terminal remains in raw mode

The host layer installs restoration handlers, but an uncatchable kill or host failure can still leave the terminal altered. Run:

```sh
stty sane
```

Then reproduce with a catchable exit and report the signal/exit path.

## Linux program execution fails

For `rax-user`, first identify the ELF class/machine and use `--strace` to
find the failing guest syscall. A missing interpreter/library needs the
appropriate `--sysroot`; a path absent from the overlay falls back to the host.
An i386 or ARM EABI `ENOSYS` can indicate a missing compatibility conversion
even when the 64-bit handler exists. `INT 0x80` from a 64-bit process remains `ENOSYS`.
`rax-user` has its own `--gdb PORT` option, which needs no `debug` feature.
`--wait-gdb`, `--gdb-trace` and checkpoints exist only in `rax`. Compare with the
checked-in fixture using the same ELF, inputs, and execution mode; see
[Linux programs](getting-started/linux-programs.md) for the ABI boundary.

## macOS program execution fails on Linux

- `cannot read dynamic linker /usr/lib/dyld`: the host has no macOS files. Make
  a guest root and give it with `--sysroot`; see
  [Linux hosts](architecture/user-mode/darwin.md#linux-hosts).
- `Library not loaded: ... (no such file, no dyld cache)`: on an x86-64 host, a
  universal file runs its x86_64 slice, for which the guest root has no shared
  cache. Add `--arch arm64`.
- Otherwise use `--strace` to find the failing call, and compare it with the
  calls that section lists as not available.

## Documentation and source disagree

Treat the source, tests, Cargo configuration, and workflows as authoritative for the repository interface. Record the conflict in [Status and limitations](reference/status-and-limitations.md) or the owning architecture page. Do not silently rewrite one side around an assumption.
