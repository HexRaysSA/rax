[← Documentation home](../../README.md)

# Checkpoints and restore

`rax` exposes two restore concepts:

- **whole-machine checkpoint** through `--checkpoint`, which takes the configuration and the state from a self-contained `.rxc` file;
- **legacy restore** through `--resume`, which takes only the state from the same `.rxc` format and restores it into a machine rebuilt from current launch inputs.

They have different contracts and should not share documentation examples without explaining the distinction.

These restore paths belong to the machine application. `rax-user` does not
expose `.rxc` checkpoints or these CLI triggers; guest ptrace register/memory
access is not a serialized Linux-process checkpoint format.

## Whole-machine `.rxc` checkpoint

The documented whole-machine format contains enough state to reconstruct a live machine without a separate kernel or TOML file:

- embedded validated configuration;
- architecture/vCPU state;
- zstd-compressed guest RAM;
- serialized state for every instantiated device participating in the format;
- timing anchor/runtime state required by the VM;
- format/version metadata needed by the loader.

A checkpoint omits the following state:

- The HPET of non-firmware (`RAXPCD05`) PC machines. Capture does not refuse a guest that uses it; after a resume into a new VM, the HPET is reset and its timers are lost. Real-firmware (`--bios`, `RAXPCD06`) PC checkpoints capture and restore the HPET together with PAM0–PAM6, A20, PIRQRC, PIC ELCR, PIIX4 PM, IDE BMDMA, StdVGA registers + VRAM, and embedded BIOS/VGA ROM resources (no host ROM files are needed on `--checkpoint` resume). See [PC device checkpoint state](../development/pc-machine-checkpoint/README.md).
- The hart state (stopped, suspended or start pending) of the built-in SBI on RV64 machines. In the default machine profile with a wall clock, capture fails while such a hart is parked. With OpenSBI as firmware, this state is in guest memory and is saved with it. See [checkpoint format](../development/checkpoint-format.md#assumption-register).

Restore:

```sh
./target/release/rax --checkpoint checkpoint.rxc
```

No `--kernel` or `--config` is required for the ordinary self-contained path.

## Legacy `--resume`

```sh
./target/release/rax \
    --kernel linux/vmlinux \
    --initrd guests/initrd/initrd.cpio.gz \
    --resume checkpoint.rxc
```

This mode builds the machine from the command line and the TOML file, and then restores the state of a `.rxc` file into it. The configuration in the file does not set up the machine. It is only compared with the machine: the restore fails if the architecture, RAM size, vCPU count, PCI device set or attached disk images differ. Repeat the matching options yourself, or use `--checkpoint` to take the configuration from the file. Both options reject the older `.snap` files with an error.

## Snapshot triggers

### Interactive console

On a TTY:

```text
Ctrl-A s
```

writes through the configured manual snapshot output path.

### Signal

Sending `SIGUSR1` requests a checkpoint on supported Unix paths. Signal handling should request the operation safely rather than serializing arbitrary complex state directly in the signal handler.

### Periodic instruction count

```sh
--snapshot-interval 10000000
```

requests a checkpoint N software retirements after the last automatic capture.
An exact-count capture restarts the interval. `0` disables interval snapshots.

### Exact instruction counts

```sh
--snapshot-at 1000000,5000000,10000000
```

requests snapshots at the listed positive software retirement counts. The
coordinator completes any device exit from the triggering instruction before
capture. A trigger can shorten a CPU's turn in a multi-CPU guest. With
these options, the software vCPUs of such a guest take turns on one host thread,
also with `--threading-mode parallel`. Live
execution and restore both use the recorded next-CPU cursor.

If a due automatic checkpoint write fails after the guest powers off, a
subsequent call to `Vmm::run` retries capture at the stopped
retirement count. A successful write consumes the trigger in the live VM and
in the checkpoint file.

The count includes retirements across all software vCPUs. KVM and HVF use
host-time slices for native scheduling.

## Output controls

### Manual output

```sh
--snapshot-out checkpoint.rxc
```

sets the path used by manual triggers such as `Ctrl-A s` and `SIGUSR1`. The documented default is `checkpoint.rxc`.

### Automatic output directory

```sh
--snapshot-dir snapshots
```

sets the directory for interval/exact-count snapshots. The files are named
`snapshot_<count>.rxc`, with the retirement count in at least 12 digits, for
example `snapshot_000001000000.rxc`. A file of the same name is replaced. The
default is the working directory.

Create the directory and ensure the process has sufficient disk space and
permissions. `rax` does not create the directory. If an automatic checkpoint
cannot be written, the run ends with an error. A failed manual checkpoint only
prints a message, and the guest goes on. RAM compression reduces size but a
sequence of snapshots can still be large.

## Configuration precedence on restore

For ordinary launch:

```text
CLI > TOML > detection > built-in defaults
```

For whole-machine checkpoint restore:

```text
explicit CLI options > configuration saved in the checkpoint
```

`--kernel`, `--initrd`, `--cmdline` and `--clock-mode` have no effect on restore.
A `--config` file is parsed, but its settings are ignored. An override must not
silently create an incompatible machine. Output/logging controls are safer
overrides than architecture, memory map, device set, or image identity. A restore
fails if the architecture, RAM size, vCPU count, PCI device set or attached disk
images differ from the saved machine.

A checkpoint can be restored only on the backend that wrote it. For example, a KVM checkpoint does not load in the software emulator, and a software checkpoint does not load in KVM. To debug a guest in the emulator, take the checkpoint there.

## Atomicity and safe points

A correct checkpoint must represent a coherent point between architecturally visible operations. The runtime must not serialize:

- half-committed instruction state;
- a Hexagon packet before packet-end commit;
- native-region state before registers/flags are synchronized;
- a device transaction whose queue and interrupt state disagree;
- RAM while a concurrent writer mutates it without coordination.

The VM control path should bring the vCPU and devices to a safe point, synchronize native state, then serialize.

## Device state obligations

Every wired device that can affect the guest after restore needs a serialization contract. Examples include:

- register state;
- interrupt line level and pending state;
- DMA position;
- command queues and descriptors;
- storage-controller link/command state;
- UART FIFOs;
- timer deadlines relative to the timing anchor;
- PCI configuration/BAR state;
- firmware/CMOS mutable state.

If an active device cannot be restored, the checkpoint should fail clearly or declare the configuration unsupported. Silently resetting one device turns a whole-machine checkpoint into a partial state dump.

## Native/JIT state

Compiled host code should normally be treated as a cache, not durable checkpoint state. Restore can reconstruct architectural state and invalidate/rebuild native-region caches. Persisting raw host pointers or executable mappings across process/host changes would be unsafe.

Before save, any native execution must synchronize guest registers, flags, and pending exits back into the canonical vCPU state.

## Timing

A timing anchor allows relative timer/deadline reconstruction. Exact wall-clock continuation across hosts is not generally possible or desirable. Documentation should distinguish:

- guest RTC/calendar state;
- virtual monotonic time;
- instruction count;
- host wall time;
- timer deadlines and pending interrupts.

## Compatibility

Checkpoint compatibility can be broken by:

- format changes;
- architecture-state schema changes;
- device state changes;
- address-map changes;
- different endianness or word-size assumptions;
- removal/renaming of enum variants;
- incompatible compression/version dependencies.

The loader should version the format and reject unsupported inputs with a precise error. Unless the project publishes a compatibility promise, assume checkpoints are most reliable with the same `rax` commit and host architecture.

Intel HVF CPU producers `RAXHVI04` and `RAXHVI05` identify complete deferred
MMIO data-breakpoint synthesis. Older producers remain readable when no
relevant memory watch makes a pending MMIO operation ambiguous. An older
pending operation with a relevant enabled watch is rejected before destination
publication, including an older terminal record. Its physical address and saved
RIP cannot recover the original linear access after address aliasing and code
replacement. Changing the producer label cannot recover that information.
Current terminal records retain their failure fences, and old scalar port-I/O
records remain reconstructible from their saved port, width and debug bank.
See [producer provenance](../development/hvf-mmio-legacy-debug/README.md) for
the exact compatibility rules and evidence.

## Validation workflow

For each supported machine:

1. Boot a deterministic workload.
2. Mutate CPU, RAM, and device state.
3. Save at a known marker.
4. Continue and record a deterministic suffix.
5. Restore in a new process.
6. Confirm the same suffix and final state.
7. Repeat while optional devices are active.
8. Corrupt/truncate the file and verify clean rejection.
9. Test version mismatch behavior.
10. Confirm terminal/log output controls do not alter embedded machine identity.

## Failure diagnosis

### File rejected

Record the exact error, checkpoint header/version, `rax` commit that created it, current commit, host architecture, and whether the file was truncated or transferred through a tool that changed it.

### Guest resumes but diverges

Suspect unsaved device/timer/native state. Compare a trace immediately before save and after restore with JIT disabled. Check pending interrupts, UART queues, DMA, and timer anchors.

### Restore asks for a kernel

Confirm that `--checkpoint`, not legacy `--resume`, was used and that the file is a whole-machine `.rxc` image.

### Automatic snapshots absent

Confirm the software backend is retiring instructions, the interval/list was parsed, the output directory exists, and the process can write there.

## Artifact handling

A checkpoint can contain guest secrets, kernel memory, credentials, decrypted data, and device buffers. Do not publish it casually. Compressing or naming it `.rxc` does not sanitize it.
