[← Documentation home](../../README.md)

# Environment variables

`rax` does not use one centralized environment-variable schema. Variables are read by the runtime, helper and build scripts, some tests, or the independent microkernel build. Their scope and stability therefore differ. Prefer CLI or TOML for persistent VM configuration; use environment variables for host tooling, diagnostics, or script overrides.

This page lists the variables for common tasks. Other pages describe these special-purpose variables:

| Variable | Page |
|---|---|
| `RAX_MEMTRACE_PROGRESS` | [Memory trace map](../architecture/user-mode/memory-trace-map.md) |
| `RAX_DARWIN_WARN`, `RAX_DARWIN_NO_HOST_SERVICES` | [Darwin programs](../architecture/user-mode/darwin.md) |
| `RAX_S5L_NAND` and other S5L8900 controls | [iPod touch boot](../hardware/apple/iPodTouch1/RAX_BOOT.md), [iPod touch QEMU handoff](../development/debugging/ipod-touch-qemu-handoff.md) |
| `RAX_GSC_AP_FLASH` and other GSC controls | [GSC handover](../hardware/google-gsc/HANDOVER.md) |

The S5L8900 pages describe only the controls that their procedures use. The board
reads more diagnostic variables: search for `RAX_S5L_` in
`crates/backend/emulator/src/arm/boards/s5l8900/` and `crates/devices/src/soc/s5l8900/`.

## Runtime logging

### `RUST_LOG`

Controls the `tracing_subscriber` filter used by the command-line binary.

```sh
RUST_LOG=debug ./target/release/rax ...
RUST_LOG=rax_vm=trace ./target/release/rax ...
RUST_LOG=rax_vm::debug::gdb=trace ./target/release/rax ... --gdb 1234
```

Without a valid environment filter, the CLI uses an `info` default. `--gdb-trace` adds the debugger module’s trace directive to the effective filter.

Operational caution: trace-level logs can contain addresses, register values, protocol traffic, paths, and guest-derived data.

## SMIR/JIT runtime controls

These variables are developer controls rather than stable public configuration fields. Keep source and tests authoritative.

`RAX_NO_JIT`, `RAX_JIT_VERIFY`, `RAX_JIT_NO_CALL`, `RAX_JIT_NO_CHAIN`, `RAX_JIT_NO_MEM`, `RAX_JIT_STATS` and `RAX_JIT_LOG` take effect whenever they are set, even to `0` or to an empty value. Unset them to turn them off.

### `RAX_NO_JIT`

Disables native code at runtime in a build that contains `smir-jit`. It works for all guests that have native code: x86, AArch64, 32-bit Arm, Cortex-M, RISC-V, Hexagon and eBPF:

```sh
RAX_NO_JIT=1 ./target/release/rax ...
```

Use it to establish an interpreter baseline without rebuilding. It does not remove JIT code from the binary.

### `RAX_JIT_VERIFY`

Compares compiled regions with the interpreter at runtime:

```sh
RAX_JIT_VERIFY=1 ./target/release/rax ...
```

In `rax`, it checks x86, AArch64, 32-bit Arm, Cortex-M, RISC-V and Hexagon guests on both hosts, and in `rax-user` the programs of these architectures. AArch64 and Cortex-M machines with several vCPUs, RISC-V machines with several harts, and AArch64, RV64 and 32-bit Arm programs with several threads are not checked. Neither are x86 guests on AArch64 hosts while several threads run their CPUs. For them, compare a run with `RAX_NO_JIT=1`. The check does not notice other processes that write to shared memory, nor devices that store to RAM from another thread, so a program that waits for such a write can end with a report although native code is correct.

In programs that embed the Rust library, it also checks eBPF and SBPF programs on both hosts, with their inline memory accesses. Helpers run in the interpreter. The stores of native code are undone before the interpreter repeats them, so leave the variable unset while several threads run programs on the same shared RAM. See [native execution of eBPF](../architecture/ebpf/README.md#native-execution).

For x86 guests on AArch64 hosts, native code runs for up to 4096 instructions, or for one pass through a longer region. The pages that it wrote to are then restored and the interpreter repeats the instructions. The comparison covers the registers, the x87, vector and control state with the exception flags, and the written pages. A difference ends the process with a report. Accesses use the inline TLB as they do without the variable. Native code stops before an instruction that only the interpreter can execute.

For x86 guests on x86-64 hosts, each region runs natively alone, with its accesses through helpers that record what a store replaces. The stores are then undone and the interpreter repeats the instructions. The interpreter also executes the functions that a region calls. Some of its stores are not recorded: those of 8 bits and those of `LOCK` instructions, `XCHG`, `REP MOVS`, `REP STOS` and interrupt frames. If the region has read such an operand before the call, the check reports a difference that does not exist. Set `RAX_JIT_NO_CALL=1` as well to exclude that. A line with `not compared` names a region that the interpreter could not repeat to its end. The program then continues with the result of native code. Only the first eight of these lines appear. The check does not turn itself off while several threads or vCPUs run. Another one can then change memory between the native run and its repetition, which ends the process although native code is correct, so compare such a guest with a run with `RAX_NO_JIT=1` instead.

For AArch64 guests, multi-block regions are compared. Each one runs natively for one pass through its loops. Its stores are then undone and the interpreter repeats the instructions. The comparison covers the general-purpose registers, SP, PC, the condition flags, `PSTATE.BTYPE`, FPCR, FPSR and the lower 128 bits of the vector registers. The inline TLB is off during that comparison, so every access goes through its helper and the inline access path is not checked. A run of a region that called the interpreter, for example for an SVE instruction or a load of several vector registers, or that wrote a system register is not compared, because its effects cannot be undone. Neither is a run with a store-exclusive whose load-exclusive came before the run, because the reservation is gone. The region tests of `rax-isa-arm` compare these cases.

For 32-bit Arm guests, the interpreter first runs each block on a copy of the CPU, with its stores kept aside, and native code follows. The comparison covers the general-purpose registers, CPSR, FPSCR, the extension registers and the stored bytes. It takes place at the end of the block and before each instruction that native code leaves to the interpreter, such as a device access. The trial also ends at system register accesses, changes of the byte order of data and exclusive stores after another store. A stored byte is not compared if the block has also changed the translation table entry of its address. Accesses use the inline translations as they do without the variable. The check includes the 32-bit Arm boards, the AArch32 engines of the C API with one vCPU, and the 32-bit programs of an AArch64 machine with one vCPU.

For RISC-V guests, each region runs natively for at most 256 instructions. Its stores are then undone and the interpreter repeats the instructions. A difference in registers, CSRs, counters or stored bytes ends the process with a report. The inline TLB is off as well. Atomic memory operations and instructions that the interpreter executes inside a region cannot be undone, so native code stops before them. A comparison also ends before an instruction with several accesses, such as `cm.push`, of which one reaches a device.

For Cortex-M guests, each region runs natively alone, for at most eight times the instructions of its longest path. Its stores are then undone and the interpreter repeats the instructions. The comparison covers the registers and the stored bytes. The interpreter executes all accesses outside of RAM and the exclusive accesses that [need the exclusive monitor](../architecture/arm/README.md#native-execution-of-cortex-m-code).

For Hexagon guests, every packet of a [region](../architecture/hexagon/README.md#native-regions) runs natively alone. Its stores are then undone and the interpreter repeats the packet. The comparison covers the registers, including guest and supervisor registers, and all pages that the packet stored to. Accesses use the inline page table as they do without the variable. The functions with which the vCPU executes system instructions and locked accesses and raises the exceptions of accesses are compared with the interpreter in the same way, together with the state of the DMA engine and of the Monitor or virtual machine. Other packets that run outside of regions are not checked. Neither are CPUs that run on the same memory at the same time, such as the virtual processors of an HVM cluster. The threads of a Monitor core are, because they take turns.

Verification mode is itself scoped: it compares the state projection implemented by that path for regions that are admitted and executed. It is not formal proof and may alter performance substantially.

### `RAX_JIT_NO_CALL`

Keeps guest calls of x86 guests out of native code:

```sh
RAX_JIT_NO_CALL=1 ./target/release/rax ...
```

On x86-64 hosts a region then ends in front of a call. Without the variable, native code executes the call and continues in the region of the callee. On AArch64 hosts the interpreter executes calls, returns and indirect branches, and the region ends behind them.

Use it when isolating helper ABI, call-clobber, or region-admission problems.

### `RAX_JIT_NO_CHAIN`

Changes how x86 guests on x86-64 hosts get from one region to the next:

```sh
RAX_JIT_NO_CHAIN=1 ./target/release/rax ...
```

Native code then returns to the CPU loop at the end of each region and calls the callee of a guest call through a function of the runtime. Without the variable, it [continues in the next region directly](../architecture/smir.md#x86-guest-on-x86-64-host). `RAX_JIT_VERIFY` and `RAX_JIT_TRACE` also run each region alone. The variable has no effect on AArch64 hosts.

Use it when a difference shows only while regions follow each other.

### `RAX_JIT_NO_MEM`

Keeps memory operations of AArch64 and x86 guests out of native code. It does not depend on `RAX_JIT_NO_CALL`:

```sh
RAX_JIT_NO_MEM=1 ./target/release/rax --arch aarch64 ...
RAX_JIT_NO_MEM=1 ./target/release/rax --arch x86-64 --backend emulator ...
```

AArch64 guests then have no regions with memory operations. The 32-bit programs of an AArch64 machine call the runtime for each load and store. A region of an x86 guest on an x86-64 host ends in front of an instruction that accesses memory or the stack. On an AArch64 host the interpreter executes every such instruction of an x86 guest, and the region continues behind it. All other guests ignore the variable.

Use it to distinguish register/flag lowering from guest-memory helper behavior.

### `RAX_TSO_POLICY`

Selects the memory ordering of x86 programs on AArch64 hosts for `rax-user`. The option `--tso-policy` sets it to `strict` or `relaxed`. All other values mean `auto`:

```sh
RAX_TSO_POLICY=strict ./target/release/rax-user ...
```

See [memory ordering](../development/multithreading-architecture.md#31-cross-isa-memory-ordering--adaptive-tso). `rax` uses [`--tso-policy`](command-line.md#scheduling-and-time) instead.

### `RAX_A64_JIT_HOT_THRESHOLD`

Sets how often an AArch64 guest reaches a possible region entry before the code there is compiled. The default is 64, and 1 compiles at the first arrival:

```sh
RAX_A64_JIT_HOT_THRESHOLD=1 ./target/release/rax ...
```

### `RAX_RV_JIT_HOT_THRESHOLD` and `RAX_A32_JIT_HOT_THRESHOLD`

Set the same kind of threshold for RISC-V guests and for A32 and Thumb code of 32-bit Arm guests, both in `rax` and in `rax-user`. The defaults are 16 for RISC-V code and 8 for 32-bit Arm code. The second one also applies to 32-bit programs of an AArch64 machine. Cortex-M guests do not use `RAX_A32_JIT_HOT_THRESHOLD`:

```sh
RAX_RV_JIT_HOT_THRESHOLD=1 ./target/release/rax --arch riscv64 ...
RAX_A32_JIT_HOT_THRESHOLD=1 ./target/release/rax --arch armv5tej ...
RAX_A32_JIT_HOT_THRESHOLD=1 ./target/release/rax-user ...
```

### `RAX_JIT_HOST_BASELINE`

Limits native code of all guests to the instructions of an older host processor:

| Value | x86-64 host | AArch64 host |
|---|---|---|
| `sse4.2` | SSE4.2, AES, PCLMULQDQ, POPCNT and CMPXCHG16B, as in a Westmere. No AVX, AVX2, BMI, LZCNT, FMA, F16C or SHA | as with `1` |
| `nehalem` | the same without AES and PCLMULQDQ, which code of x86 guests keeps | as with `1` |
| `apple-m1` | as with `1` | the extensions of an Apple M1: no BF16, I8MM, SM4, FEAT_AFP or FEAT_FLAGM2 |
| `1` or any other | what every x86-64 processor has. Code of x86 guests uses SSE4.2 as well. Code of 32-bit Arm guests needs it, so the interpreter executes them, except Cortex-M guests | Armv8.0 without its optional extensions but with CRC32, which every such processor in use has |

```sh
RAX_JIT_HOST_BASELINE=sse4.2 ./target/release/rax --arch aarch64 --backend emulator ...
```

The results are the same, but more instructions need longer sequences or call the interpreter. Use it to test code for older processors or to find a defect in one of the extensions. An AArch64 host then also checks every instruction that it generates, and RAX panics if one belongs to an extension that the variable hides.

### `RAX_JIT_LOG`

Prints one line to stderr for each hot entry of an x86 guest, with its address and whether a region was compiled:

```sh
RAX_JIT_LOG=1 ./target/release/rax --arch x86-64 --backend emulator ...
```

### `RAX_JIT_DUMP`

Appends a line for every piece of native code to a file, for all guests and hosts. A sampling profiler knows no symbols for native code; with this file, the addresses that it reports can be disassembled:

```sh
RAX_JIT_DUMP=/tmp/native-code.txt ./target/release/rax-user ./program
```

A line has the address of the code, its bytes, and a list `offset:guest address` with the place where the code of each guest instruction starts. An offset with `-` starts code that runs rarely, such as slow paths and exits. All values are hexadecimal digits. The compilers for x86, AArch64, RISC-V, Hexagon and A-profile 32-bit Arm guests and for eBPF programs write the list; for the other guests it is empty. Memory of dropped code is used again, so the last line for an address counts.

### `RAX_JIT_STATS`

Counts what each AArch64 guest CPU and each x86 guest CPU did. The report goes to stderr when the CPU is destroyed, so the VM has to exit cleanly:

```sh
RAX_JIT_STATS=1 ./target/release/rax --arch aarch64 ...
```

Every line starts with `jit-stats:`. For x86 guests on an x86-64 host, the report gives the instructions that ran in native code, the runs of native code that the runtime started, the instructions that native code handed to the interpreter, and those that were interpreted, by opcode and by address. It also gives the number and the size of the compiled regions, the time to compile them, the instructions at which native code returned to the runtime, and the addresses at which it completed no instruction. With `RAX_JIT_STATS=transfers`, each region returns to the runtime instead of continuing in the next one. The report then contains the most frequent transfers between regions, with the first address of each region, the address behind it and the instructions that ran in it.

For x86 guests on an AArch64 host, the report gives the instructions that ran in native code, how many of them native code handed to the interpreter or to a function of the runtime, and those that were interpreted, by opcode. It also gives the compiled regions, those that returned without a new translation, how often native code asked the runtime for the next region, how many regions came back with their address space, the writes to pages with code, the accesses to [another page than the last one](../specifications/smir/09-optimization.md#27-the-last-page-of-each-base-register) through the same base register, the loads that [expected a wrong distance](../specifications/smir/09-optimization.md#22-loads-that-expect-their-host-address) to the host memory, the reasons for which native code was entered and left, and the host time spent in native code, in these calls and compiling. `Runtime` calls are instructions that the runtime completed without fetching and decoding them, such as `SYSCALL`, `CPUID` and `INVLPG`. The interpreter fetched and decoded those of the other calls: `Planned` for an instruction without a native form at the end of the readable code, and `Operand` for one whose operand native code cannot handle, for example in device memory. The report names the most frequent instructions of each kind with the number of calls, how many of them ended the region, and the mean host time of a call. `helper` lines name the vector and x87 instructions whose operations a helper executed.

For AArch64 guests, the report gives the instructions that ran in native code. `native through a helper` counts those of them for which a function of the runtime did the work without the decoder, and `native with a call for the page` the accesses for which the runtime looked up a page. Two groups of lines have the instructions that the interpreter executed. `called for` counts those for which native code called it:

| `called for` | The instruction |
|---|---|
| `exception` | raised an exception, or the embedder has to answer it |
| `operation` | is no load or store and has no native form |
| `device` | accessed a device, or memory without a host address |
| `code page` | stored to a page with compiled code |
| `observed page` | stored to a page in which another CPU has or had a reservation |
| `missed page` | accessed a page that the inline TLB did not have, and could not be tried again |
| `other access` | has an access that native code does not make, for example because of its alignment |

`interpreted` counts the instructions at which no region ran:

| `interpreted` | Reason |
|---|---|
| `cold code` | The code has not been executed often enough to be compiled. Another line counts the instructions at addresses where this happened more than 1,000 times. |
| `stack alignment` | SP is misaligned, and the region uses it |
| `budget` | The longest pass through the region does not fit into the rest of the turn |
| `given up` | Native code stopped at the instruction, for example because it unmasks a pending interrupt |
| `state of the CPU` | A breakpoint, a watched instruction or a trap of floating-point exceptions keeps regions from running |
| `uncompiled` | The instruction has no native form, for example `WFI` |
| `native code off` | `RAX_NO_JIT` is set, or a recorder observes the CPU |

Further lines name the instruction words with the highest counts of each cause and where they were last, the words that used a helper most often, the addresses where native code most often returned, with the exit reason, and the loads and stores that most often went to another page than the last one through the same base register. The report also gives the compiled, reused, and rejected regions, the inline TLB fills and flushes, and the host time spent waiting, compiling, in native code, between regions, and interpreting. A run with counters is slower than one without, so do not time it. [Section 13 of the cross-target specification](../specifications/smir/12-cross-target-lowering.md#13-what-the-interpreter-still-executes-for-aarch64-guests) has the counts of a Linux boot.

The lines with `AArch32 state` are about the [32-bit programs](../architecture/smir.md#32-bit-programs-on-an-aarch64-cpu) of the CPU. They give the instructions that ran in native code, those that the runtime executed for it, by the way in which it did, and those that were interpreted. They also give the compiled and removed regions, how often native code was entered and looked for a region, the inline TLB fills and the host time. The lines with `executed` name the A32 and T32 words that the runtime executed most often.

These controls are not equivalent to Cargo features. `RAX_NO_JIT=1` changes runtime promotion; `--no-default-features --features all-guests,all-personalities` omits the native tier from the build.

### Diagnostic switches

These variables serve the development of the emulator. Their names and output can change without notice. A switch without a value in the table takes effect whenever it is set.

| Variable | Effect |
|---|---|
| `RAX_JIT_BAIL` | Prints to stderr why a hot entry of an x86 guest did not become a native region |
| `RAX_JIT_TRACE` | On x86-64 Unix hosts, names the guest region and the fault address when native code of an x86 guest crashes. Each region then runs alone |
| `RAX_JIT_DUMP=<hex address>` | Together with `RAX_JIT_TRACE`, prints the SMIR and the host code of the region that starts at this guest address, once |
| `RAX_JIT_NOMEMO` | Examines an x86 region again each time it gets hot, even if it was rejected before and its code is the same |
| `RAX_JIT_NO_OPT` | Compiles regions of AArch64, RISC-V and x86 guests without the SMIR optimizer |
| `RAX_JIT_STRICT_HOST` | Ends regions of AArch64 guests, and of x86 guests on x86-64 hosts, where native code would otherwise call the interpreter |
| `RAX_A64_JIT_SLICE_HOT_THRESHOLD=<count>` | The threshold of [`RAX_A64_JIT_HOT_THRESHOLD`](#rax_a64_jit_hot_threshold) for bounded slices only. Regions use it if the other variable is unset |
| `RAX_MIPS` | Prints the rate of retired x86 instructions once a second. x86-64 hosts only |
| `RAX_RM_TRACE` | Prints the disk reads, memory map queries, `INT 1Ah` calls and unhandled interrupts that x86 real-mode guests send to the built-in BIOS services |
| `RAX_TRACE_FORK` | Prints the 64-bit Linux system calls `clone`, `fork`, `vfork` and `clone3` that an x86-64 guest kernel receives |
| `RAX_TRACE_PC=<hex,...>` | Logs the registers at these addresses on the S3C64xx (`debug` level) and S5L8900 (`info` level) boards |
| `RAX_WATCH_WRITE=<hex address>` | Logs accesses to the aligned word at this virtual address on the S3C64xx board (`debug` level) |
| `RAX_DUMP_PHYS=<hex address>:<hex length>:<path>` | Writes this range of guest physical memory to a file about every two seconds. S3C64xx board only |
| `RAX_ARM926_TRACE` | Prints device accesses and exceptions of ARM926 machines with [external devices](../development/gt-b2710.md) |
| `RAX_SEH_TRACE` | Prints the exception dispatch of [Windows programs](../architecture/user-mode/windows.md) |

## AArch64 store watch

`RAX_WATCH` takes a hexadecimal guest physical address. On AArch64 machines of the
software backend, `rax` then logs the address and data of every guest store that
touches the eight bytes from there. The messages have the level `debug`:

```sh
RAX_WATCH=0x9000000 RUST_LOG=debug ./target/release/rax --arch aarch64 --backend emulator ...
```

The machine [steps exactly](../development/retirement-errors/README.md#internal-accounting-contract)
while the variable is set, so it runs much slower. `RAX_TRACE_REG`, which should
log changes of one register, has the same cost but currently logs nothing in `rax`.

## Linux process execution and validation

`RAX_NO_JIT` also gives an interpreter baseline for `rax-user`, for every
guest architecture. This includes i386 code, which otherwise runs natively
when it is hot. The RV64 process JIT is on by default, so `--riscv-jit`
changes nothing.

`TMPDIR` selects the host temporary namespace used by emulated System V and
POSIX IPC, macOS abstract Unix sockets, and the emulated inotify hub. Processes
that must share those objects need the same namespace. The fixture runner
allocates a private `TMPDIR` for each run so unrelated cases do not share it.

`RAX_USER_DOCKER_ORACLE` is a presence switch used only by the ignored
`user_linux` live Docker comparison. Without it, that test reports `NOT RUN`
even with `--include-ignored`; setting it also requires a usable Docker daemon
and the three-architecture execution setup. The ordinary recorded-result
comparisons do not need Docker.

```sh
RAX_USER_DOCKER_ORACLE=1 cargo test --release --locked --no-default-features --features all-guests,all-personalities \
    --features smir-jit --test user_linux -- --ignored --nocapture
```

`--seed` controls `AT_RANDOM` and `getrandom` bytes; it does not make host
timing or all process scheduling deterministic. See [Linux programs](../getting-started/linux-programs.md).

## Machine-selection control

### `RAX_MACHINE`

For RV64, `RAX_MACHINE=riscv-virt` selects the firmware platform used to
[boot Linux through OpenSBI](../architecture/riscv/README.md#linux-through-opensbi).

The variable accepts these values:

| Architecture | Value | Machine |
|---|---|---|
| `riscv64` | `riscv-virt` | RISC-V platform with OpenSBI firmware |
| `riscv64` | `gsc` | [Google security chip](../hardware/google-gsc/HANDOVER.md) |
| `armv5tej` | `integratorcp` or `integrator_cp` | Integrator/CP |
| `armv7a` | `s5l8900` | Apple S5L8900 |

Any other value selects the default machine of the architecture without a message.
[`--arm-board`](command-line.md#32-bit-arm-controls) has priority over the variable.

```sh
RAX_MACHINE=s5l8900 ./target/release/rax --arch armv7a ...
```

Treat this as a specialist development interface, not a general substitute for `--arch`. The selected machine still requires a compatible image, ISA mode, load/entry state, and devices. Record it in reproduction instructions because omitting it can select a different machine path.

## `run.sh` overrides

The root `run.sh` helper reads the following variables before launching the software x86 Linux baseline.

### `RAX_KERNEL`

Kernel path. Default:

```text
linux/vmlinux
```

If that file is missing, the script uses `linux/vmlinux-6.17.0-8-generic` when it exists.

Example:

```sh
RAX_KERNEL=/tmp/linux/vmlinux ./run.sh
```

### `RAX_INITRD`

Initramfs path. Default:

```text
guests/initrd/initrd.cpio.gz
```

The script always passes an initramfs. An empty value selects the default, and the script stops if the file does not exist. To boot without an initramfs, run `rax` directly.

### `RAX_ARCH`

Guest architecture passed to the CLI. Default:

```text
x86-64
```

### `RAX_BACKEND`

Backend passed to the CLI. Default:

```text
emulator
```

### `RAX_MEMORY`

Guest memory passed to the CLI. Default:

```text
512M
```

### `RAX_CMDLINE`

Overrides the helper’s known x86 software-boot kernel command line.

Example:

```sh
RAX_KERNEL=linux/vmlinux \
RAX_INITRD=guests/initrd/initrd.cpio.gz \
RAX_ARCH=x86-64 \
RAX_BACKEND=emulator \
RAX_MEMORY=1G \
RAX_CMDLINE='console=ttyS0 earlyprintk=serial,ttyS0,115200 nokaslr' \
./run.sh
```

The helper variables are script inputs. They are not automatically read by a direct `./target/release/rax` invocation.

## Compiler and performance controls

### `RUSTFLAGS`

Sets the Rust compiler flags and replaces those in `.cargo/config.toml`. On an x86-64 host this drops `-C target-cpu=x86-64-v3` unless you repeat it. Common local examples:

```sh
RUSTFLAGS='-C target-cpu=native' cargo build --release
RUSTFLAGS='-C target-cpu=x86-64-v3' cargo test --release
```

This can change instruction selection, performance, host compatibility, code generation, and therefore test behavior. Include it in benchmark and bug reports.

### `PGO_TARGET_CPU`

Controls the CPU target used by the repository PGO flow. The script defaults to `native`; use an explicit baseline when the output must run elsewhere:

```sh
PGO_TARGET_CPU=x86-64-v3 make pgo
```

Record the training workload and final target CPU. PGO artifacts cannot be compared meaningfully without them.

### `PGO_TMPDIR` and `TMPDIR`

The PGO script creates its private working directory under `PGO_TMPDIR`, falling back to `TMPDIR` and then `/tmp`:

```sh
PGO_TMPDIR="$HOME/.cache/rax-pgo" make pgo
```

The selected parent must permit creation of a user-owned mode-`0700` temporary directory. The script validates ownership and permissions before placing raw profiles there. `PGO_TMPDIR` is the project-specific override; `TMPDIR` is the conventional process fallback.

### `LINUX_VERSION`

Overrides the Linux tag fetched by `make linux`; the current Makefile default is `v6.12`:

```sh
make clean-linux
make linux LINUX_VERSION=v6.6
```

The version applies only when there is no clone yet, so an existing clone keeps its tag. `make clean-linux` removes the clone and `linux/vmlinux`. The output path remains `linux/vmlinux`. A different kernel version can expose a different software-CPU or platform surface, so include the tag in boot reports.

## Microkernel build and runner controls

The `guests/microkernel/` package is independent of the root Cargo workspace and has its own Makefile/scripts.

### `RAX_BIN`

Selects the `rax` executable used by the microkernel runner. A relative path
starts at the repository root:

```sh
RAX_BIN=target/release/rax make -C guests/microkernel run
```

### `FORCE_BUILD`

Forces rebuild behavior in the microkernel scripts where supported:

```sh
FORCE_BUILD=1 make -C guests/microkernel run
```

### `MEM`

Controls the memory argument used by the microkernel runner:

```sh
MEM=256M make -C guests/microkernel run
```

This name is specific to the microkernel tooling; it is not the root VM CLI’s environment interface.

### `OBJCOPY`

Selects the object-copy tool when constructing flat or architecture-specific artifacts:

```sh
OBJCOPY=llvm-objcopy make -C guests/microkernel
```

### `SDE_PATH`

Selects the directory containing `sde64` for the hosted x86 comparison:

```sh
SDE_PATH=/opt/sde make -C guests/microkernel test-sde
```

The microkernel Makefile runs an `sde64` from `PATH` first. It uses `$SDE_PATH/sde64` only when there is none on `PATH`. Intel SDE is external and is not downloaded by the root build.

## Variables versus CLI/TOML

Use this priority when choosing a control surface:

1. Use CLI for a one-off, visible VM invocation.
2. Use TOML for persistent guest/machine configuration.
3. Use `run.sh` variables only when invoking `run.sh`.
4. Use runtime developer variables for targeted diagnostics.
5. Use build variables for compiler/PGO/microkernel tooling.

Do not place secrets in these variables merely because they are not command-line flags. They may appear in process environments, shell history, CI logs, crash reports, or diagnostic output.

## Reproduction template

Include only the variables that were actually set:

```text
RUST_LOG=
RUSTFLAGS=
RAX_NO_JIT=
RAX_JIT_VERIFY=
RAX_JIT_NO_CALL=
RAX_JIT_NO_CHAIN=
RAX_JIT_NO_MEM=
RAX_A64_JIT_HOT_THRESHOLD=
RAX_RV_JIT_HOT_THRESHOLD=
RAX_A32_JIT_HOT_THRESHOLD=
RAX_JIT_LOG=
RAX_JIT_DUMP=
RAX_JIT_STATS=
RAX_USER_DOCKER_ORACLE=
RAX_MACHINE=
RAX_KERNEL=
RAX_INITRD=
RAX_ARCH=
RAX_BACKEND=
RAX_MEMORY=
RAX_CMDLINE=
PGO_TARGET_CPU=
PGO_TMPDIR=
TMPDIR=
LINUX_VERSION=
RAX_BIN=
FORCE_BUILD=
MEM=
OBJCOPY=
SDE_PATH=
```

An unset variable and an explicitly empty variable can have different shell/script effects; preserve that distinction.

## Related pages

- [Command-line reference](command-line.md)
- [TOML configuration](configuration.md)
- [Cargo features](build-features.md)
- [Performance](../operations/performance.md)
- [Microkernel](../development/microkernel.md)
