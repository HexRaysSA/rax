# Native PC CPU discovery

An actual Linux 6.8.0-138 guest, requested with 1/2/4 native CPUs, reports no ACPI
MADT or MP tables and selects `nr_cpu_ids=1` in every run. This is independent
of the controlled native startup/IPI guest, which already passes all three
configured CPU counts. `linux-baseline.json` records the console observations;
exit 0 follows the owned console quit command and does not mean OS startup passed.

Cold direct-kernel KVM construction now publishes Intel MP1.4 discovery in the
existing E820-reserved BIOS window. The pointer at 0x000f0000 refers to an explicit
configuration table at 0x000f0010. CPU records use the configured IDs0..N-1,
CPU0's BSP flag, and the same native CPUID signature/features supplied to the
CPUs. The I/O APIC ID/base come from the native IRQchip image. Kernel LAPIC and
I/O APIC versions are compared against actual guest MMIO reads.

The existing KVM default routing connects GSI numbers to the same-numbered
I/O APIC inputs. IRQ0 is input 0 in the MP table, which advertises no QEMU-style
input 2 mapping and no unconnected I/O APIC ExtINT input. IRQ2 is the PIC
cascade. The local records describe BSP LINT0 ExtINT and all-CPU LINT1 NMI in
virtual wire mode, without an IMCR. Optional PCI interrupts retain their existing
bus-specific discovery.

The same step now also publishes ACPI tables below `0x000f0000`, including FADT,
MADT, HPET and MCFG. The PC machine provides the HPET at `0xfed00000`. The two
descriptions differ for IRQ0: the MADT overrides it to GSI 2, while the MP table
uses input 0 and the KVM timer pulses GSI 0. The observations on this page
predate the ACPI tables.

The PC machine does not implement some of the hardware that these tables name:

- The FADT names a PM event block at port `0x600`, a PM timer at `0x608`, an SMI
  command port at `0xb2` and a reset register at `0xcf9`. Only the reset
  register works. A one-byte write of `0x06` there restarts a VM with one vCPU at
  `0xfffffff0`, where this VM has no firmware. With several vCPUs, KVM cannot
  deliver INIT to the other vCPUs, so the run ends with an error. With
  `--no-reboot`, the write stops the VM instead.
- Of the PM control register at port `0x604`, only the shutdown request works. A
  16-bit write of `0x2000` stops the VM.
- The MCFG names a PCI configuration window at `0xb0000000`, but no device
  answers there. Use ports `0xcf8` and `0xcfc` for PCI configuration.

An ISO BIOS boot gets these tables only with more than one vCPU. If the boot image
overlaps them, the MP tables move behind it and the ACPI tables are left out.
Captured resume RAM retains its existing construction path.
The firmware bytes are ordinary captured RAM; this change does not introduce a
new checkpoint wire format or implement the complete native checkpoint producer.

The table has 44 +20N +152 bytes for N CPUs; the floating pointer adds 16 bytes.
For the representable maximum N=255, the total is 5312 bytes and ends at 0x000f14c0,
inside the reserved64KiB BIOS window. Construction/checksums use O(N) time and
O(N) storage. Publication occurs before any native CPU exists or can execute.

The original complete production library passes the three prior native startup
cases and fails all three new actual-VMM discovery cases: 3 passed, 3 failed,
0 ignored, 0 filtered. The pure production writer passes three component tests,
including every CPU count 1..255 and unchanged memory on rejected publication.
The complete changed production library also passes all six native discovery/startup
cases and all ten native I/O cases, without failures, ignores or filters. All 17
canonical workspace, feature, lint, documentation, selected-unit and owning gates
pass; the documentation selection retains five documented ignored examples.
Linux discovers exactly the requested 1/2/4 CPU IDs with the new firmware. These
MPS-only runs stop at a separately reproduced native PIT/port61 defect; complete
OS activation is qualified with the subsequent speaker-port repair.

`qualification.json` records the current assumptions and required checks.
Primary rules are pinned in the MP1.4 provenance directory and the adjacent
unmodified Linux 6.8 references. The projected guest topology and Linux bring-up
of 1, 2 and 4 native CPUs came later and are recorded in
[Native CPU topology](../kvm-native-topology/README.md). Coordinated
[KVM checkpoint restoration](../kvm-native-owner.md) was also added later.
Replay, the remaining A32/HVF profiles and physical Intel macOS HVF execution
remain open.
