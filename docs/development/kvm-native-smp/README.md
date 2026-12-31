[← Documentation home](../../../README.md)

# Native KVM secondary startup

The VMM now refreshes native scheduling eligibility from the in-kernel IRQchip.
KVM's MP-state query accepts pending INIT/SIPI events. UNINITIALIZED, INIT_RECEIVED
and AP_RESET_HOLD CPUs wait; RUNNABLE/SIPI_RECEIVED and HALTED CPUs remain eligible
for finite host entry, including interrupt wakeup. Managed IRQchip creation is
tracked explicitly; software backends and native VMs without an IRQchip retain
coordinator ownership.

Polling defers while any native I/O completion is pending, even after an input
reply or all output acknowledgments. The next native entry completes that
instruction before the pending controller event is observed. The expanded native
INIT/input/public-observation case passed within all 16 native public-state cases.

```text
BSP INIT/SIPI -> kernel AP state -> eligibility poll -> finite AP entry
AP HLT       -> fixed IPI       -> finite AP entry   -> handler -> EOI -> HLT
```

The actual `Vmm::run` guest runs 1/2/4 native CPUs. APs execute a real-mode
trampoline at 0x20000, enter protected mode, write fresh per-CPU RAM flags and
handle two fixed IPIs around HLT, acknowledging each with EOI. The BSP uses a
bounded wait and requests ACPI shutdown with an explicit success/failure marker.
The trampoline avoids the PC loader's page tables. Every selected case requires
usable native KVM; no replacement CPU or missing-hardware skip establishes green.

The unchanged production baseline passes the1-CPU control and fails 2/4 startup.
After the bridge, startup and both IPI rounds pass, exposing physical-host CPUID
IDs7/7 and 7/7/7/7. The corrected full library applies the shared per-CPU identity
projection before SET_CPUID2. All three complete native cases then pass with
IDs0/1 and 0/1/2/3, and all ten native I/O cases pass again. Source/library hashes
and actual command/results are retained in the adjacent receipts.

This host reports no populated topology level and no leaf1F. Conditional checks
do not establish those unsupported profiles. A later change projects the
configured core counts, cache sharing, leaf 1F and AMD extended topology into
the guest CPUID. See
[Native CPU topology and KVM clock discovery](../kvm-native-topology/README.md).
Unit tests cover the AMD leaves with synthetic host records.

[KVM VM bundles](../kvm-native-owner.md#public-vmm-checkpoint-records) now
restore CPUs, IRQ controllers, RAM and clocks from a file without the source
kernel. Expired and programmed LAPIC timers, replay and physical Intel macOS HVF
remain open. See `qualification.json` for the completed component qualification,
assumptions and probes.

The corrected combined production library also passes the independent pending
INIT public-observation probe, all three complete SMP cases and all ten IO cases.
Public reads no longer accept INIT; exact source/library identities are retained
in `public-observation-corrected.json`. The final current-source Cargo checks
include the expanded native public-state selection.

Final combined IO/SMP qualification passed all 14 gates. The actual expanded native
public-state selection passes 16 cases; IO8, port 3, XSAVE15, coordinator 20, native
SMP3, nativeIO10, minimal 2 and workflow 12 also pass. Two compile-fail doctests
pass and five pre-existing examples remain ignored. These component results do
not replace the separate unfiltered-library result or close the full findings.
