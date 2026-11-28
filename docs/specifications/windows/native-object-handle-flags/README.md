# Native object handle flag query

`NtQueryObject(ObjectHandleFlagInformation = 4)` supplies the two one-byte
`BOOLEAN` fields `Inherit` and `ProtectFromClose` used by installed
`GetHandleInformation`. The emulator reads these flags from its own handle
table. It does not send guest handles or memory addresses to the host kernel.

The independent `native-object-handle-flags.cpp` probe ran as ordinary user
code on Windows kernel **10.0.29704.0**, with ARM64, AMD64 and WoW64 x86
executables. Each retained output has **284 cases**, for **852 observations**.
The probe creates its own event and duplicated process/thread handles and
allocates all scratch memory it protects. Its output contains the case inputs,
returned status, any caller exception, four page protections, and both 64-byte
destination snapshots. It restores handle protection before closing handles.

The corpus establishes these results for the measured kernel:

- Class 4 permits byte-aligned output and an unaligned optional `PULONG`
  `ReturnLength`. The full declared output span and four-byte return destination
  are probed before handle validation. A reached guard is consumed, including a
  read-only guard. Probe failures leave both data snapshots intact.
- Valid queries of fewer than two bytes return `STATUS_INFO_LENGTH_MISMATCH`
  and write `ReturnLength = 2` when provided. Successful queries write exactly
  two BOOLEAN bytes, followed by the optional four-byte length. Alias cases
  establish that store order. The length parameter is a 32-bit `ULONG` on all
  three ABIs.
- A zero-access duplicate is queryable. Real process/thread handles and current
  process/thread pseudo-handles are queryable; pseudo-handles report two zero
  flags. Low two-bit handle tags preserve the underlying handle's flags.
  Invalid, closed and token pseudo-handles return `STATUS_INVALID_HANDLE` after
  caller destination probing and leave `ReturnLength` unchanged.
- For the measured unsupported query classes 5, 6, 7, 8 and `0xffffffff`, the
  WoW64 wrapper rejects the class before touching caller pointers. Native64
  instead checks four-byte output alignment, probes both destinations, and
  validates the handle before returning `STATUS_INVALID_INFO_CLASS`.

The replay test uses the original per-ABI rows and compares statuses, every
snapshot byte, guard visitation, unchanged handle flags, and handle counts.
A second test exercises the built-in DLL export, checks its ABI and shared
service implementation, and verifies that `LastError` remains unchanged.
Registration appends a family after the existing NTDLL families, preserving
their synthetic export positions.

## Public basic object information

`NtQueryObject(ObjectBasicInformation = 0)` returns the Windows SDK
`PUBLIC_OBJECT_BASIC_INFORMATION` layout. The supplied span must be exactly 56
bytes. [The native probe](native-object-basic.c) exercised 29 cases per ABI on
Windows 10.0.29708 using ARM64, x64, and WoW64 x86 callers.

| Case | ARM64 and x64 | WoW64 x86 |
|---|---|---|
| Output alignment | Four-byte alignment required for nonempty spans | Byte alignment accepted |
| Live handle and accessible 56-byte output | Writes the full record, then optional `ReturnLength = 56` | Same |
| Live handle, accessible output, wrong size | `STATUS_INFO_LENGTH_MISMATCH` with output and length untouched | Same status, attempts to write `ReturnLength = 0` |
| Invalid handle, accessible destinations | `STATUS_INVALID_HANDLE` with both destinations untouched | Same status, attempts to write `ReturnLength = 0` |
| Unwritable return-length destination | `STATUS_ACCESS_VIOLATION` before copying the record | Preserves the operation status and any written record |

[The guard probe](native-object-basic-guard.c) independently checked another
20 cases per ABI. Its [recorded output](native-object-basic-guard-29708.txt)
contains the status, reached output and length protections, the length word,
and the first two record words. Native 64-bit callers probe the full declared
span and optional length destination before checking the handle and size.
WoW64 reaches a non-null output span only when it has a record to copy. A
fault copying the WoW64 record interrupts length copyback. A nonzero span
with null output returns an access violation and still attempts length
copyback. A writable guard reached by the WoW64 copy is consumed, while a
read-only guard is left in place.

The length may be unaligned or alias the record. The length write follows the
record and wins if they alias. A handle's low tag bits refer to the same handle.
Inherited handles report `OBJ_INHERIT` (0x02) and protected handles report
`OBJ_PROTECT_CLOSE` (0x01). A zero-access duplicate is queryable. Current process
and current thread pseudo-handles report their full guest grants and the counts
for those objects.

RAX reads attributes, the access grant, the handle count, and the retained
reference count from the guest object table. Handle and reference counts
describe the modeled guest. The Windows kernel's internal reference caches
produced changing values during consecutive queries. RAX clears the SDK's
reserved fields. This query performs an O(H) scan for the count of handles to
the selected object and uses a fixed 56-byte buffer.

RAX also implements class 1 for the selected ARM64 file-name profile. Classes 2
and 3 remain unimplemented.

`references/ntobapi.h` is an unmodified, commit-pinned PHNT primary header for
the API declaration, enumeration and two-byte record. Its source identity is in
`references/provenance.json`. Runtime behavior comes from the independent
executable probe, rather than from header comments.

For class 4, with H handles and P probed guest pages, the handle lookup costs O(log H) and
validation makes P address translations. Query bookkeeping uses O(1) extra space.
Existing memory translation can populate guest pages as a normal access would.
The query creates no buffer sized by ObjectInformationLength.
