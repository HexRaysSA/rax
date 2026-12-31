# Installed Windows runtime selection

> **As of December 2026:** This page is a development record. Dated sections, and
> the outcome sentences of the other sections, describe the state when that work
> was done. Installed `cmd.exe`, a child `cmd.exe`, `findstr.exe` and `sort.exe`
> now run to completion. Their output and exit status matched native execution on
> Windows Server 2022, Windows Server 2025 and Windows 11 ARM64 in
> [CI run 51405059396](https://github.com/HexRaysSA/rax/actions/runs/51405059396).
> In the same run, installed x86 `cmd.exe` matched on the two Server hosts.
> Completion of other Windows programs is not established: a program that needs an
> NT service outside the implemented set stops with an unsupported diagnostic.
> [Windows programs](../../../../docs/architecture/user-mode/windows.md) describes
> the maintained interface.

Mapped-file queries now retain the selected backing file or section identity
through allocation lifetime. Class 2's native/WoW64 layouts, copy ordering and
independent measurements are documented in
[native-mapped-filename](../../../../docs/specifications/windows/native-mapped-filename/README.md).
Without installed libraries, a loaded module can have a
[name derived from its guest
path](../../../../docs/architecture/user-mode/windows-services.md#built-in-module-and-object-services).

Native image acquisition distinguishes logical PE bytes, executable extension
bytes and trailing reserved owner pages. A coalesced reserved query region is
bounded to the logical byte copy while its complete allocation lifetime and
image metadata are retained. See the independent kernel controls and limits in
[native-image-view-reserved-tail](../../../../docs/specifications/windows/native-image-view-reserved-tail/README.md).

The x86 TEB allocation includes two private pages. Installed build-29695 NTDLL
writes its scheduler data pointer at `TEB+0x1018`; a one-page placement aliases
that write with `PEB.ProcessHeap`. Ordinary TEBs and WoW64 companion pairs now
own the complete extent through teardown and reuse. See the bounded trace and
regressions in [native-teb-extent](../../../../docs/specifications/windows/native-teb-extent/README.md).

Installed x86 selection uses a consistent pure x86 process profile: SysWOW64
NTDLL and relative `KnownDlls32` opens select the same pure x86 image family.
The native host machine and WoW64 CPU flags retain their real ARM64 values.
Explicit CHPE namespace resources remain available; selecting their mixed-ISA
code is a separate capability. Native per-process controls and the bounded
startup result are recorded in
[native-x86-chpe-profile](../../../../docs/specifications/windows/native-x86-chpe-profile/README.md).

`WindowsConfig::native_libraries = true` selects read-only installed DLLs and
the installed version-6 API-set namespace on a Windows host. Before the guest
runs, it also captures these read-only snapshots:

- the installed NLS section tables, and a fixed set of system and current-user
  registry keys;
- the process token's subject, session and groups;
- policy, code-integrity and WNF state;
- the NT object namespace, AppCompat catalogs and GUI settings.

The option's default is false. `host_filesystem = false` still denies general
guest host-file access; native library selection is a separate, explicit input
grant. A different host OS or unmatched installed NTDLL architecture returns an
error.

Native process construction enters the selected installed `LdrInitializeThunk`
with a saved architecture `CONTEXT` for installed `RtlUserThreadStart`. Initial
public `PEB.ProcessHeap`, `PEB.Ldr` and `TEB.ThreadLocalStoragePointer` are zero;
RTL owns their initialization. Host HLE heap/module allocations remain private
mapping and parameter bookkeeping. Built-in DLL mode retains its synthetic
startup. This entry change does not establish complete native application startup.

Installed `SetThreadStackGuarantee` can commit several adjacent
`PAGE_READWRITE | PAGE_GUARD` pages below the usable stack. When the
current stack's top guard is accessed, RAX extends the guard region into the
next reserved page below it and publishes the consumed page as
`TEB.NtTib.StackLimit`. The guard region keeps its width during growth, and the
bottom page of the stack allocation remains reserved. The lookup visits state
run boundaries and uses constant auxiliary storage.

On Windows 10.0.29708, ARM64, x64 and WoW64 x86 controls requested a
16,384-byte guarantee. Each observed five 4,096-byte guard pages and retained
all five after ordinary stack growth. The controls exercise public
`SetThreadStackGuarantee` and inspect the result through `VirtualQuery`.
See Microsoft's [Thread Stack Size](https://learn.microsoft.com/en-us/windows/win32/procthread/thread-stack-size)
and [Creating Guard Pages](https://learn.microsoft.com/en-us/windows/win32/memory/creating-guard-pages).

The selector obtains the Windows and system directories through wide Win32
APIs, and obtains the actual version through `RtlGetVersion`. Canonical host
paths remain distinct from guest paths: the `\\?\` prefix added by Windows
canonicalization is not placed in guest loader/process parameters. Installed
DLL files and declared PE image bytes are bounded to 67,108,864 bytes. A selected
image extension may add up to 131,072 bytes to its allocation, as described below.
Application DLLs remain subject to general host-file access or explicit supplied
bytes. Supplied bytes override installed files in native mode. KnownDLL names
select installed system files; no missing installed DLL selects an HLE image.

When a caller supplies the main executable as bytes, RAX can retain the
original backing file for a matching path in the selected system directory or
one of its subdirectories. The path must resolve under the retained installed
root before and after the read-only open. Image bytes must match the held file
exactly. This gives mapped-file-name queries the installed device path for
main images such as `WindowsPowerShell\v1.0\powershell.exe`. Child-executable
admission continues to require a permitted system-directory basename.

Closed installed-runtime processes can read a localized `.mui` satellite
under a direct locale child of the selected system directory. The satellite
belongs to an installed system DLL or to the main executable after its
image bytes match the opened installed file. The resolver verifies both
canonical parent and basename at each level. Windows opens the selected
resource without following reparse points. These handles use the installed
library read-only grant.

The API-set parser preserves the schema-defined hash identity, importer-specific
aliases, explicitly unavailable values, and the raw namespace mapped at
`PEB.ApiSetMap`. Version-6 entries record `HashedLength` through the major/minor
identity, excluding the final numeric revision. Requested numeric revisions
resolve within that identity; an absent major/minor identity does not. Malformed
hash extents and duplicate hash identities are rejected.
Import binding and export forwarding supply the importing module's basename.
The parser bounds checked byte extents, UTF-16 decoding, namespace/value counts
and aggregate decoded text. It does not infer neighboring contract families.
The installed base schema differs from process-specific live PEB extensions;
those extensions are not currently imported.

For E contracts, V values and B decoded text bytes, parsing uses
O(B + E log(E+1) + V log(V+1)) work excluding string-comparison cost and
O(B+E+V) metadata. E and aggregate V are each at most 65,536; the retained
schema and aggregate decoded UTF-16 source text are each at most 4,194,304
bytes. Individual UTF-16 strings are at most 8,192 bytes. Reads use O(B) transfer
work/storage with B <= 67,108,864 bytes, excluding host filesystem costs.

Native NT kernel entry uses numbers decoded from admitted NTDLL exports:

```text
ARM64: real SVC immediate -> checked NT operation -> real RET
x64:   real SYSCALL/EAX   -> checked NT operation -> real RET
x86:   real CALL/thunk    -> private WoW64 entry  -> real RET imm16
```

The x86 adapter preserves all 32 encoded service bits. It admits the complete
`MOV EAX; MOV EDX; CALL EDX; RET imm16` leaf only when its target is the image's
indirect jump through the exported `Wow64Transition` slot. The guest slot is
initialized with a process-owned kernel frontier. With transition ESP = S,
the internal return is at S, caller return at S+4, and argument zero at S+8.
The kernel return consumes only 4 bytes; the installed DLL's actual `RET imm16`
consumes its caller return and arguments. Unknown/hooked/partial encodings and
unimplemented NT operations stop explicitly. Guest pointers and handles never
reach host NT. For an admitted file, the host `NtOpenFile` or `NtCreateFile` call
receives the validated access mask, share mode, options, attributes, disposition,
allocation size and copied extended attributes, with host-owned handles and
buffers. Narrow native-input adapters acquire selected file and section metadata
using only host-owned handles, views and buffers.

Supported kernel operations include checked NtClose, memory allocation/free/
protection, context continuation, forced termination and bounded installed
startup queries. They also cover files, sections, the registry, events and other
waitable objects, tokens and access checks, threads and child processes.
[`dll/native/mod.rs`](dll/native/mod.rs) registers the full set. The native
dispatch/query source and the recorded semantic groups below own the implemented
classes and their exact buffer contracts. Other query classes remain explicit
unsupported operations, and unrecognized WoW64 encodings stop explicitly.
RTL bootstrap and Win32 startup work for the tested installed console programs
listed at the top of this page. The NT service surface for arbitrary programs is
still incomplete. Native-subsystem images load NTDLL without inventing the
Win32 KERNEL32/KERNELBASE roots; Win32 images select those installed DLLs too.

Class 250 is the extended processor-feature bitmap: bit `k` means PF `64 + k`.
Its recorded native 64-bit profile accepts lengths >=16 bytes in 8-byte
multiples, writes 16 bytes, and probes the entire supplied span first. The
WoW64 profile returns `STATUS_INVALID_INFO_CLASS` before destination probes.
The baseline 64 `KUSER_SHARED_DATA.ProcessorFeatures` bytes now use the same
guest CPU policy as the HLE API; the separately indexed extended bitmap does
not advertise unknown features or copy host capabilities.

## Assumptions and probes

| ID | Assumption | Basis | Dependent behavior | Stress test / falsification probe | Status |
|---|---|---|---|---|---|
| W1 | Installed files are not adversarially replaced between canonicalization and read-only open. | Installed runtime directories are selected inputs; the check/open operation is not atomic. | Native directory containment and replay. | Replace a symlink/reparse point during selection; truncate a selected file. | Retained; no atomic host sandbox or immutable snapshot claim |
| W2 | The installed base API-set schema supplies the hash identities needed by the selected application. | Version-6 file from Windows 10.0.29683.1000, 987 entries. | Import/forwarder redirects. | Compare live PEB contracts; absent major/minor identities and empty hosts must fail. | Confirmed for tested base redirects; seven Hyper-V hosts differ in the live PEB |
| W3 | Admitted NTDLL leaves use a recognized encoding. | Installed ARM64 and x86 NtClose bytes; controlled x64 stubs. | Service identity and argument ABI. | Change a CALL target, truncate a stub, collide numbers, unload the table owner or call an unknown operation. | Confirmed for exercised leaves; other encodings remain explicit failures |
| W4 | Modern PEB and x86 transition fields have the recorded layout. | Native ARM64, x64 and x86 probes on Windows 10.0.29683.1000. | PEB schema and x86 TEB transition pointer. | Native probe on another Windows build; compare header and export bytes. | Confirmed on this installation; broader builds unverified |
| W5 | Version-6 loader resolution uses the recorded hash identity. The final revision syntax is selected by the installed loader profile. | Native `LoadLibraryExW` resolves rtlsupport revisions 0, 1 and 65535 on the tested hosts. The Server 2022 and Server 2025 controls also accept the tested nonnumeric and empty revisions. | Installed import and forwarder lookup. | Overflowing or nonnumeric revision, missing identity, conflicting keys, importer alias and unavailable override. | Confirmed for Windows Server builds 20348 and 26100, Windows ARM64 build 26200 and the earlier numeric controls on build 29683 |

The native loader resolves `api-ms-win-core-rtlsupport-l1-1-0.dll` and
`...-l1-1-65535.dll` through the installed `...-l1-1-1` entry. It similarly
resolves l1-2 revisions 0, 3 and 65535 through the l1-2-3 entry, while rejecting
nonnumeric revision `banana` and absent l1-3/l2-1 identities with Win32 error 126.
This is observed loader behavior on the recorded build, not an API availability
or compatibility guarantee for a requested immutable version identifier.

Windows Server 2022 and Server 2025 resolve empty, nonnumeric and overflowing
final components in the three tested contract families. The preceding hash
identity still has to match a recorded entry. A suffix containing another dash
changes that identity and fails when the resulting key is absent. The selected
x86 and x64 Server build profiles accept ASCII alphanumeric and underscore
suffixes, including the empty suffix. The default profile requires a decimal
`u32` revision. Windows 11 ARM64 build 26200 refused the nonnumeric, empty,
and overflowing cases. The controls also showed that `IsApiSetImplemented`
rejects the tested nonnumeric names on both Server releases.
[Native loader controls](https://github.com/HexRaysSA/rax/actions/runs/45139515825).
Microsoft's public API-set documentation distinguishes contract identifiers
from DLL files and states that successful loading does not establish API
availability. The native regression test compares the selected host with
`LoadLibraryExW`, using `LOAD_LIBRARY_SEARCH_SYSTEM32` and balanced references.

Native probes read `RtlGetCurrentPeb()+0x68` for 64-bit processes and `+0x38`
for x86. All returned namespace version 6, size 171,740 bytes and count 987.
The x86 TEB probe read its transition pointer at offset `0xC0`. The base file
namespace is 171,404 bytes. Binary layout is direct observation, not a public
Win32 layout guarantee.

On this ARM64 installation, `GetSystemWow64DirectoryW` reports 20 UTF-16 units
but leaves the buffer zero. Embedded NULs are rejected. The selector then
checks `SysWOW64` under the API-derived Windows root, and validates its actual
NTDLL machine before admission. It does not accept an unvalidated directory.

High, blocking full process support: the broader kernel surface remains
incomplete. The tested installed console programs start, run and exit like native
ones, but a program that needs another NT service stops with an unsupported
diagnostic. Medium: live API-set extensions require an additional adapter.

On ARM64 builds 29704 and 29708, an x64 guest selects the AMD64 view of installed
ARM64X images and runs their ARM64EC code on a paired ARM64 core. Complete startup
of such a process [is not established](../../../../docs/specifications/windows/native-arm64ec-bridge/README.md).
On other ARM64 builds, including 26200, an x64 guest with installed libraries does
not start.

Medium: native evidence covers build 29683, AMD64 Server builds 20348 and 26100,
ARM64 build 26200 and the other builds that later sections name. Builds that this
page does not name are untested. The x86 controls ran under WoW64, not on a 32-bit
x86 kernel. These limitations do not change the existing built-in profile.

## Hash-identity correction validation

The correction is based on installed Windows loader behavior, not a guessed
contract-family fallback. ARM64 smoke, MSVCRT streams, UCRTBASE streams and
installed `whoami.exe` previously refused open at KERNEL32's rtlsupport
l1-1-0 import. All four now open with 4, 5, 5 and 21 modules respectively,
then stop explicitly at the unimplemented installed NTDLL
`NtQuerySystemInformation` service 0x36. Those stops identify the next kernel
boundary; they do not establish ordinary process compatibility.

| Gate | Result | Evidence |
|---|---|---|
| macOS full RAX library binary | 7,449 passed; 0 failed; 2 ignored; 0 filtered | `/tmp/assist-native-apiset-full-macos.log` |
| Linux full RAX library binary | 7,442 passed; 1 failed; 2 ignored; 0 filtered | `/tmp/assist-native-apiset-full-linux.log`; previously observed `a_timeout_is_removed_or_updated` fails under the full run |
| Windows ARM64 full RAX library binary | 6,819 passed; 5 failed; 2 ignored; 0 filtered | `/tmp/assist-native-windows-29683/native-apiset-final-full.log`; same four BZHI lowering assertions and native FP16 feature failure as the preceding run |
| Complete C API package on macOS, Linux and Windows | 168 passed; 0 failed; 0 ignored; 0 filtered on each native OS | `/tmp/assist-native-apiset-capi-{macos,linux}.log`; `/tmp/assist-native-windows-29683/native-apiset-capi.log` |
| Installed Windows loader comparison | Passed | Native regression exercises revisions 0, 1 and 65,535; malformed and missing identities fail |
| Windows shipping archive / startup probes | Archive builds; all four images open; all four execution probes stop at service 0x36 | `/tmp/assist-native-windows-29683/{assist-apiset-shipping-build,native-process-apiset-probe}.log` |

All three full binaries ran without filters. The generic malformed-extent,
duplicate-identity and importer-alias tests pass on each host. A passing native
loader comparison does not make the Linux or Windows full suites green.

## Installed startup range query

Class 50 of `NtQuerySystemInformation` returns the process profile's range-start
pointer. The installed ARM64 startup calls it with X0 = 0x32, X2 = 8. No guest
request invokes the host kernel; the shared checked handler supplies the guest
profile value. The export is appended to the existing synthetic NTDLL table,
retaining previous export/trap-slot indices. Native entry still uses the number
decoded from the selected installed stub, never a hard-coded service number.
At range-query revision `ab3d32621cc5adf7690aeefe76dd121f3608f29b`, other
classes produced an explicit unsupported diagnostic. The basic-query section
below records the subsequent extension to class 0.

The private class layout and following behaviors were measured on Windows
10.0.29683.1000 through native ARM64, x64 and x86 processes. The x64 and x86
probes run through that ARM64 Windows installation's compatibility adapters;
they do not establish x64-kernel or physical x86-kernel behavior. Public
Microsoft documentation establishes the four-argument query API, optional
32-bit ReturnLength and NTSTATUS result, not class 50's private structure.

| Guest profile | Exact output bytes | Returned value | Output alignment | Error ReturnLength | Invalid ReturnLength ordering |
|---|---|---|---|---|---|
| ARM64 / x64 | 8 | 0xFFFF800000000000 | 4-byte alignment; +4 succeeds, +1 fails with STATUS_DATATYPE_MISALIGNMENT | 8 on wrong length | Probe before output write; output remains unchanged |
| x86 WoW64 | 4 | Guest user-address limit: 0x7FFF0000 normally, 0xFFFF0000 for a large-address-aware PE | Unaligned output accepted | 0xFFFFFFFC on wrong length or null output | Converted output is written before ReturnLength faults |

Lengths smaller or larger than the exact width return
`STATUS_INFO_LENGTH_MISMATCH`; they do not silently truncate or accept extra
bytes. Native 64-bit entry probes nonempty output spans before length dispatch,
so inaccessible oversized spans return `STATUS_ACCESS_VIOLATION` first. Its
ReturnLength pointer accepts unaligned storage. Null ReturnLength is allowed.
Native 64-bit null output with exact width faults without writing ReturnLength;
x86 WoW64 null output returns `STATUS_INVALID_PARAMETER` and writes the recorded
error ReturnLength. Unmapped/read-only destinations use checked guest writes;
no output fault dispatches an HLE guest exception or consumes a caller return
address.
The actual installed RET/RET imm16 performs the final caller cleanup. Armed
output/ReturnLength guards are cleared once and return
`STATUS_GUARD_PAGE_VIOLATION`; retry succeeds after the guard clears. Native
ARM64 leaves both destinations unchanged on either guard. Native x86 publishes
its converted output before a ReturnLength guard, matching its write order.
These cases were measured directly and are covered by shared ABI tests. A native
x86 `/LARGEADDRESSAWARE` probe returns 0xFFFF0000, while the ordinary image
returns 0x7FFF0000. The shared handler reads `VirtualMemory::high()` for x86;
it does not reuse a fixed normal-image constant for large-address-aware images.

The 64-bit adapter probes at most ceil(L / 4096) + 1 pages for a requested
L-byte output, stopping at the first fault, with L <= 4,294,967,295 bytes.
The upper bound is 1,048,577 page checks, plus at most two checks for the
4-byte ReturnLength. No allocation scales with L: auxiliary space is O(1).
The x86 conversion and successful fixed-size output use O(1) work/storage,
excluding address-space lookup and backing-page population costs.

| ID | Assumption | Basis | Dependent behavior | Stress test / falsification probe | Status |
|---|---|---|---|---|---|
| Q1 | The selected installed startup requests the private range query with one pointer-sized output. | Captured ARM64 class 0x32/8-byte arguments and native NtQuerySystemInformation outputs. | DLL initialization proceeds beyond its first kernel query. | Capture another startup class; compare installed NTDLL leaf and native query on a different Windows build. | Confirmed on Windows 10.0.29683.1000; broader builds unverified |
| Q2 | The guest's modern Windows profile uses the recorded 64-bit range and WoW64 conversion behavior, with x86 range selected by the PE large-address-aware flag. | Native ARM64/x64/x86 query probes, exact-length/alignment/fault-order measurements; existing x86 adapter models WoW64. | Shared class-50 ABI, including 32-bit partial publication and error ReturnLength. | Different version/kernel architecture, large-address-aware x86 image, overlapping outputs and read-only destinations. | Revised after the large-address-aware probe falsified a fixed x86 value; both PE flag states now use the owning guest address-space limit. Physical x86 and x64 Windows kernels unverified |
| Q3 | Unimplemented system-query classes must remain distinguishable from completed queries. | The range-query revision admitted only class 50. | Caller diagnostics and bounded capability claims. | Classes 0, 1 and 0xFFFFFFFF, invalid buffers and unknown admitted service numbers. | At that revision, generic tests required explicit class-bearing failure; the basic-query section records class 0 support |

High at the range-query revision: additional system/process queries, native RTL
heap/bootstrap and the wider NT surface were incomplete and blocked ordinary
startup. All four tested Win32 images passed the range query and stopped
explicitly at class 0, requesting 64 bytes for SystemBasicInformation. Medium: native
query behavior is version/build-specific private evidence; guard handling for
other NT services remains outside this query implementation.
The existing default DLL profile, host access grant, C ABI and all three host
OS source memberships remain unchanged except for this appended NT query.

### Final range-query validation

| Gate | Result | Evidence |
|---|---|---|
| macOS full RAX library binary | 7,455 passed; 0 failed; 2 ignored; 0 filtered | `/tmp/assist-native-query-laa-final-full-macos.log` |
| Linux full RAX library binary | 7,448 passed; 1 failed; 2 ignored; 0 filtered | `/tmp/assist-native-query-laa-final-full-linux.log`; previously observed `a_multishot_timeout_reports_each_expiry` fails |
| Windows ARM64 full RAX library binary | 6,826 passed; 5 failed; 2 ignored; 0 filtered | `/tmp/assist-native-windows-29683/native-query-laa-final-full.log`; same four BZHI lowering assertions and FP16 host-feature failure |
| Native query boundary probes | ARM64/x64/x86 exact width, alignment, optional and invalid destinations; ARM64/x86 one-shot guards; x86 normal/LAA ranges measured | `/tmp/assist-native-windows-29683/native-query-{pointer-*,guard-*,laa}.log` |
| Current macOS / Linux complete C API packages | 168 passed; 0 failed; 0 ignored; 0 filtered each | `/tmp/assist-native-query-laa-final-capi-{macos,linux}.log` |
| Current Windows complete C API package | 168 passed; 0 failed; 0 ignored; 0 filtered | `/tmp/assist-native-windows-29683/native-query-laa-final-capi.log` |
| Current macOS / Linux shipping archive linkage | macOS 5/5 Assist CTests pass; Linux API 1.11.0 ABI and one-archive link checks pass | `/tmp/assist-native-query-laa-root-macos-ctest.log`; `/tmp/assist-native-query-laa-root-linux-link.log` |

These full binaries include the final guard and large-address-aware correction.
Earlier fixed-x86-range builds are not the final validation. All six shared
query tests and the Windows installed-leaf test pass. The Linux and Windows
full suites remain failing; current passing C API/link checks do not erase them.
The selected query is identical on each host OS and reads/writes only the guest
address space. Its Windows-native probes and selected-leaf execution establish
private ABI behavior within the recorded installation, not another kernel build.

Primary API contracts:
[NtQuerySystemInformation](https://learn.microsoft.com/windows/win32/api/winternl/nf-winternl-ntquerysysteminformation),
[Creating guard pages](https://learn.microsoft.com/windows/win32/memory/creating-guard-pages),
[Windows API sets](https://learn.microsoft.com/windows/win32/apiindex/windows-apisets),
[LoadLibraryExW](https://learn.microsoft.com/windows/win32/api/libloaderapi/nf-libloaderapi-loadlibraryexw),
[GetSystemDirectoryW](https://learn.microsoft.com/windows/win32/api/sysinfoapi/nf-sysinfoapi-getsystemdirectoryw),
[GetSystemWow64DirectoryW](https://learn.microsoft.com/windows/win32/api/wow64apiset/nf-wow64apiset-getsystemwow64directoryw),
[RtlGetVersion](https://learn.microsoft.com/windows-hardware/drivers/ddi/wdm/nf-wdm-rtlgetversion),
[OSVERSIONINFOEXW](https://learn.microsoft.com/windows/win32/api/winnt/ns-winnt-osversioninfoexw).

## Installed startup basic query

`NtQuerySystemInformation` class 0 (`SystemBasicInformation`) now returns the
Windows guest profile through the same checked native-entry dispatcher as
class 50. The four observed Win32 probes previously stopped at class 0 with
64-byte outputs after passing class 50. Unimplemented classes still produce
an explicit class-bearing diagnostic; this addition does not infer support
for another query or complete Win32 startup.

The native probe programs and compiler outputs are retained under
`docs/specifications/windows/native-query/`. Run each program with MSVC
`cl /nologo /std:c++20 /EHsc` from a scratch directory after selecting
`Launch-VsDevShell.ps1 -HostArch arm64 -Arch arm64` (or x86/x64). The pointer
probe's printed `width` denotes its class output extent, 44 or 64 bytes; its
source derives that from `sizeof(void*)`. The system/correlation probes print
the actual pointer width. Guard probes use native SEH to distinguish a returned
NTSTATUS from a dispatched exception. Outputs are a measured snapshot, not
fixed host-memory or processor expectations on another machine.

The retained Microsoft contract is
[ntquerysysteminformation.md](../../../../docs/specifications/windows/native-query/ntquerysysteminformation.md),
with its source, retained native probe programs/outputs, retrieval date, exact
content hashes and license locations in
[sources.json](../../../../docs/specifications/windows/native-query/sources.json).
Its public structure reserves the first 24 bytes and four pointer-sized slots;
only `NumberOfProcessors` is public. The additional meanings below are the
recorded private guest profile, not a public SDK guarantee. Native ARM64/x64/x86
probes on Windows 10.0.29683.1000 correlate page size, allocation granularity,
address bounds, affinity and processor count with `GetSystemInfo`, physical
page count with `GlobalMemoryStatusEx`, and the timer field with the largest
`NtQueryTimerResolution` interval. Native physical pages * 4096 bytes equals
85,892,726,784 bytes, agreeing with `ullTotalPhys`; native 156,250 units *
100 ns equals 15.625 ms. Guest values describe the emulated machine instead.

| Field / offset | x86 WoW64 | ARM64 / x64 | Guest source |
|---|---|---|---|
| Required bytes | 44 | 64 | Native exact-length probes |
| Actual written bytes | 41; final 3 bytes unchanged | ARM64: 64 with zero padding; native AMD64: fields only, padding preserved | Native canaries and inaccessible-tail probes |
| Timer / +4 | 10,000 units of 100 ns | Same | Guest 1 ms tick granularity; declared profile value |
| Page size / +8 | 4096 bytes | Same | `PAGE_SIZE` |
| Physical pages / +12 | Usable backing bytes / 4096 | Same | `VirtualMemory::commit_limit`; excludes reserved frames, no paging file |
| Physical arena bounds / +16,+20 | 0 through last backing-frame index | Same | Actual guest physical-memory extent |
| Allocation granularity / +24 | 65,536 bytes | Same | `ALLOCATION_GRANULARITY` |
| Minimum user address | +28 | +32 | `VirtualMemory::low()` |
| Maximum user address | +32 | +40 | `VirtualMemory::high() - 1`, inclusive; x86 normal/LAA limits differ |
| Affinity mask | +36 | +48 | One bit per virtual processor; an x86 mask covers at most 32 |
| Processor count | +40 | +56 | Virtual processor count, 1 to 64; PEB, KUSER_SHARED_DATA and the default `NUMBER_OF_PROCESSORS` variable report the same count |

`WindowsConfig::cpus` sets the virtual processor count. Without it, the count is 1
in deterministic mode, and in auto mode with a seed. Otherwise it follows host
parallelism, up to 64.

Processor classes 1/63 and the WoW64 native-query entry use distinct caller,
kernel and legacy views. Through the WoW64 native-query entry, class 114 returns a
native 64-byte basic record to an x86 caller; the ordinary x86 query rejects the
class. See the [processor adapter contract](../../../../docs/specifications/windows/native-system-processor-information/adapter.md)
for the measured probing order, virtual CPU policy and validation boundaries.

Process construction now writes the same usable page count into the existing
`KUSER_SHARED_DATA.NumberOfPhysicalPages` profile field. Physical page counts
and frame extents that do not fit `ULONG` fail explicitly rather than truncate.
The arena rounds capacity down to 4096-byte pages; a 128 MiB + 123-byte input
reports 32,768 pages and last frame 32,767. The shared x86 test checks both PE
large-address-aware states against the owning VM address ceiling.

Wrong lengths, including larger buffers, return `STATUS_INFO_LENGTH_MISMATCH`
and ReturnLength 44 or 64. Native 64-bit initial destination probes and 4-byte
output alignment precede class/length dispatch. WoW64 probes its 41 converted
bytes before publishing any output, accepts unaligned buffers, and does not
probe inaccessible trailing padding. Native crossing-page probes with 40
accessible output bytes leave all output unchanged on failure; 41 accessible
bytes succeed in WoW64. Null exact WoW64 output returns
`STATUS_ACCESS_VIOLATION` with observed error ReturnLength 0xFFFFFFEC. A bad
WoW64 ReturnLength can fault after output publication. Native 64-bit output
alignment and the supplied output span are probed first, then ReturnLength,
before either output is written. Combined-fault probes in the process-cookie
group below corrected the previous ReturnLength-first initial probe order.
Optional/unaligned/overlapping ReturnLength, read-only output,
one-shot guards and installed RET/RET imm16 caller cleanup have explicit tests.
No guest call forwards to a host kernel query.

Layout generation uses a fixed 64-byte stack buffer: O(1) work and storage.
The existing 64-bit initial probe is O(ceil(L / 4096) + 1) page checks for
an L-byte supplied length, stops at the first fault, and allocates no L-sized
buffer. Successful class-0 writes span at most two pages. Checked address-space
lookup and backing-page population retain their existing costs.

| ID | Assumption | Basis | Dependent result | Stress test / falsification probe | Status |
|---|---|---|---|---|---|
| B1 | The modern native profile uses the recorded class-0 lengths, padding and write/fault order. | Native ARM64/x64/x86 length, pointer, guard and crossing-page probes. | Installed NTDLL basic-query path. | Repeat on another Windows build or physical x64/x86 kernel; test short/long, inaccessible padding and aliases. | Confirmed on the recorded ARM64 Windows installation; other kernels/builds unknown |
| B2 | Query output describes the existing emulated machine. | Guest VM/page/commit bounds, the PEB and KUSER virtual processor count; tick multiplier uses milliseconds. | Resource/CPU values and KUSER page count. | Vary arena rounding, large-address-aware PE flag and reserved backing; compare output with owner state. | Retained profile; 1 ms reported timer granularity is a modeled value, not the native host interval |
| B3 | Completing this query does not establish broader Win32 startup support. | Explicit unsupported service/class dispatch and executable startup probes. | Capability and completion claims. | Run all four installed-DLL images to their next real boundary. | Retained; current startup outcome recorded below |

Affected planes: Windows process construction/shared-data profile, checked guest
memory query and native service transport, default HLE query behavior, ABI tests
and documentation. Existing NTDLL export indices, number decoding, CPU semantics,
SMIR/JIT, C ABI 1.11.0, native selectors, read-only host backing and permission
model are unchanged. The shared Windows personality compiles and runs tests on
macOS, Linux and Windows; physical Windows behavior is checked on its native OS.
Assist compiles the same embedded RAX archive on all three through its existing
single-archive target; no host-specific source omission is introduced.

High at that revision: broader NT services, native RTL heap and loader bootstrap
were incomplete and blocked full process emulation. The installed loader now
creates the RTL heap and completes startup for the tested programs; see
[Installed loader startup](#installed-loader-startup-and-private-hle-ownership).
Medium: private query behavior is bounded
to the recorded native build and its x86/x64 compatibility adapters. Neither
an unfiltered full-suite failure nor a passing leaf test is hidden by a startup
success claim. Non-blocking adjacent code is left unchanged.

### Basic-query validation

| Gate | Result | Evidence |
|---|---|---|
| macOS full RAX library binary | 7,460 passed; 0 failed; 2 ignored; 0 filtered | `/tmp/assist-native-basic-final-full-macos.log` |
| Linux full RAX library binary | 7,451 passed; 3 failed; 2 ignored; 0 filtered | `/tmp/assist-native-root-cpp-linux/native-basic-final-full.log`; prior multishot timeout, updated timeout and readiness/EINTR failures |
| Windows ARM64 full RAX library binary | 6,831 passed; 5 failed; 2 ignored; 0 filtered | `/tmp/assist-native-windows-29683/native-basic-final-full.log`; prior four BZHI assertions and FP16 host-feature failure |
| All five shared class-0 tests, normal/LAA profile test, installed ARM64/x86 leaf | Passed in the owning unfiltered binaries | Same full logs; native leaf test also verifies actual RET/RET imm16 cleanup |
| Complete C API packages | 168 passed; 0 failed; 0 ignored; 0 filtered on each OS | `/tmp/assist-native-basic-final-capi-macos.log`; `/tmp/assist-native-root-cpp-linux/native-basic-final-capi.log`; `/tmp/assist-native-windows-29683/native-basic-final-capi.log` |
| macOS current shipping archive / Assist | 5/5 CTests passed | `/tmp/assist-native-basic-root-macos-{build,ctest}.log` |
| Linux current shipping archive / Assist | Locked build; tool 184 checks, adapter 162 checks, disabled factory, ABI 2/2, one-archive link passed | `/tmp/assist-native-root-cpp-linux/native-basic-final-{shipping,cpp}.log` |
| Windows current shipping archive / Assist | Locked static-CRT build; tool 182 checks, adapter 162 checks, disabled factory, ABI 2/2, one-archive link passed | `/tmp/assist-native-windows-29683/assist-native-basic-final-{shipping,cpp}.log` |
| Current installed-DLL startup | All four pass classes 50 and 0, then stop at NtQueryInformationProcess class 0x24 with 4-byte output | `/tmp/assist-native-windows-29683/native-basic-final-archive-cpp-probe-output.log`; decoded service 0x19, no ordinary program completion claim |

The three full library binaries ran without filters. The Linux and Windows
full suites remain failing; passing affected tests, C API packages and archive
checks do not make them green. Two long Parallels command dispatches failed
before starting the Windows archive build. The exact pipeline then ran from a
task-local script, and actual logs/exit codes established its result; no build
success was inferred from either rejected dispatch.

Native aliases at offsets 0, 1, 8, 24, 40 and 60 establish that class-0 output
precedes ReturnLength on all three native process ABIs. The native x86
large-address-aware basic query returns inclusive maximum 0xFFFEFFFF, agreeing
with the guest's exclusive 0xFFFF0000 ceiling minus one. High, remaining ordinary
startup blocker: `NtQueryInformationProcess` class 36 (0x24), requesting 4 bytes.
The wider kernel/RTL bootstrap and full application/package acceptance remain
incomplete. Quality review records material assumptions, current full counts,
explicit prior failures, width/length/fault/padding/guard/alias/PE-flag cases,
retained primary/native provenance and bounded remaining limitations.

## Installed process-cookie query and system-probe correction

The installed startup's `NtQueryInformationProcess` class 36 (0x24,
`ProcessCookie`) has a checked four-byte guest result. The public Microsoft API
establishes its five arguments and optional `ULONG *ReturnLength`; class 36,
its handle right and its first-fault behavior are private observations on
Windows 10.0.29683.1000, not a public SDK guarantee. The primary document and
four independent native probe programs with ARM64/x64/x86 outputs
and the installed x86 NTDLL signature inspection are retained
under `docs/specifications/windows/native-process-query/`; `sources.json`
records provenance and byte-exact SHA-256 checksums. Compile each with MSVC
`/std:c++20 /EHsc`, using `-Arch arm64`, `-Arch amd64` or `-Arch x86` in the
ARM64-host VS developer shell. The policy probe creates, queries and terminates
only its own suspended child; it does not query arbitrary host processes.

| Step | ProcessCookie, all three guest ABIs | System classes 0/50, native 64-bit entry |
|---|---|---|
| 1 | For nonzero supplied length, require four-byte output alignment. | Require four-byte output alignment and probe the entire supplied output span. |
| 2 | Probe optional four-byte ReturnLength for writing, with unaligned storage allowed. | Probe optional four-byte ReturnLength for writing. |
| 3 | Require implemented class 36 and exact four-byte length; wrong length leaves ReturnLength unchanged. | Dispatch class/length; wrong length publishes the class-specific required length. |
| 4 | Validate current-process pseudo-handle or real current-process handle with PROCESS_VM_WRITE (0x20). | Validate/serialize the requested guest system fields. |
| 5 | Probe four output bytes, publish the process cookie, then publish ReturnLength=4. | Publish output, then ReturnLength. |

WoW64 system queries retain their separate conversion path. ProcessCookie's
output alignment applies to WoW64 too. Process-query classes from
`0x100` up, which no kernel has, return `STATUS_INVALID_INFO_CLASS` after steps 1
and 2 and write nothing. The PHNT list ends at class 117, but a kernel can be
newer than PHNT, so other unimplemented classes remain explicit unsupported
operations. So do queries of unmodeled peer processes.
Measured native queries of a real suspended child succeed with sufficient
rights; this personality owns only the current guest process's cookie.

The separate class 19 (`ProcessWx86Information`) reports a four-byte zero
for the modeled processes. Native Windows 11 build 29708 produced that value
from ARM64, x64 and WoW64 callers, including ARM64 and x86 child targets.
The query requires `PROCESS_QUERY_INFORMATION` on real process handles.
After output alignment and the optional ReturnLength probe, an exact
four-byte length is required before checking the handle or touching output.
Successful queries write the result before ReturnLength. A read-only guarded
output rejects the write and retains its guard, while a guarded ReturnLength
faults at the initial probe and consumes its guard.

Class 86 (`ProcessEnclaveInformation`) returns
`STATUS_INVALID_INFO_CLASS` for ordinary processes on Windows 11 build
29708. The installed `bcrypt`, `ncrypt`, and `bcryptprimitives` libraries
issue this query during startup with a 176-byte output buffer.
The ARM64 and x64 entries validate the output alignment and user address
range, then probe an optional ReturnLength. The WoW64 entry rejects the
class before visiting either buffer. The unsupported-class result
preserves the output and ReturnLength.

Class 43 (`ProcessImageFileNameWin32`) reports a live guest process's
loader-selected Windows executable path, including for a modeled child
accessed through a handle with `PROCESS_QUERY_LIMITED_INFORMATION`. An
exited child returns `STATUS_UNSUCCESSFUL`. The counted UTF-16 string is
NUL-terminated and stored after a caller-width descriptor. A short buffer
receives only the required byte count. On Windows 11 build 29708, ARM64
and x64 use a 16-byte descriptor and preserve its alignment padding.
They validate the caller span and ReturnLength before handle conversion,
then write the image name before publishing the successful byte count.
WoW64 accepts unaligned output, uses an 8-byte descriptor, and publishes
the converted count before copying the descriptor and path. On native
errors that leave ReturnLength unchanged, the WoW64 thunk subtracts eight
from that existing count. The executable path comes from the guest loader,
independent of the guest-writable process parameters.

Combined-fault probes falsified the previous system-query initial probe order:
misaligned output plus invalid ReturnLength must report
`STATUS_DATATYPE_MISALIGNMENT` on native 64-bit entry. Output guard plus read-only
ReturnLength must report `STATUS_GUARD_PAGE_VIOLATION` and consume the output
guard. The corrected handler probes output before ReturnLength. ProcessCookie
has a different measured order: the same guard/read-only combination reports
`STATUS_ACCESS_VIOLATION` and leaves the output guard armed. The new shared
regression failed against the previous system handler and passes after the
correction. Successful aliases publish output before ReturnLength; either
query's consumed guard returns a status without creating a guest SEH frame.

`Proc.process_cookie` is an eagerly initialized opaque 32-bit compatibility
value: `low32(seed XOR (seed >> 32)) XOR 0xA5A55A5A`. It remains stable for the
process lifetime, reproduces for an identical seed and does not consume or
change the existing PRNG stream. It is not a cryptographic guarantee and does
not claim uniqueness across processes. No guest query reads a host cookie or
forwards to a host NT service. Fixed four-byte output and ReturnLength probing
checks at most two pages each, taking O(1) additional work and storage; existing
system-query supplied-span bounds remain unchanged.

The selected x86 `NtQueryInformationProcess` has a measured 41-byte
conditional leaf. Its `CALL $+5; POP EDX` obtains the comparison location;
an image-base high-byte marker chooses `CALL FS:[0xC0]` or the conventional
exported WoW64 thunk. Both branches use `RET 20`; the five-argument caller's
stack advance is 4 + 20 = 24 bytes. Admission validates every fixed instruction,
the marker against the image's preferred base, identical cleanup counts and
the fallback thunk's exact reference to exported `Wow64Transition`. Partial,
hooked and mismatched patterns are rejected. Recognition uses O(1) work and
storage within the existing 64-byte stub window. The production thread
constructor already initializes FS:0xC0 when the selected NTDLL is loaded;
no host kernel transition or new TEB policy was added.

The native integration test creates a fresh installed-DLL process before
removing its thread for isolated calls. A previous test fixture loaded NTDLL
into a thread created in the built-in profile, leaving FS:0xC0 uninitialized;
its null fetch was rejected as evidence. The final test checks the actual
fresh-native TEB transition and executes the installed cookie leaf and
`RtlEncodePointer`/`RtlDecodePointer` round-trips, including zero, one,
0x12345678 and the ABI's maximum pointer. No RTL helper is replaced with HLE.
The full signatures and installed binary hash are retained; the DLL binary
is not redistributed.

| ID | Assumption | Basis | Dependent result | Stress test | Falsification probe | Status |
|---|---|---|---|---|---|---|
| P1 | The recorded installed startup requires class 36 with a four-byte current-process output. | Four shipping C++ startup probes stopped at service 0x19/class0x24 after system queries. | Appended NT query and installed startup progress. | Actual DLL kernel entry and RET cleanup on each selected guest ABI. | Run a different installed DLL/build and capture the next boundary. | Confirmed for the recorded Windows installation; other kernels/builds unknown. |
| P2 | Class-36 length, alignment, handle-right and first-fault behavior follow the retained native probes. | Native ARM64/x64/x86 length, rights, alias, guard and combined-fault outputs. | Status and output publication order; system-query correction. | Wrong/huge length, null/invalid/unaligned/read-only destinations, guards, aliases and query-only handles. | Repeat native probes on another kernel/build; compare both system/process query fault combinations. | Revised: PROCESS_VM_WRITE required; output alignment first, ReturnLength probe before output pages; native system output-span probe first. |
| P3 | A process-owned deterministic opaque value suffices for this guest profile's cookie query. | Existing per-process seed/PRNG ownership; explicit no-host-query profile. | Stable guest value without altering prior random sequences. | Repeated queries, PRNG consumption, identical seeds and peer handles. | Observe a changed cookie, consumed random state, shared global value or host-cookie forwarding. | Retained compatibility assumption; no cryptographic or cross-process uniqueness claim. |
| P4 | The recorded conditional WoW64 leaf's two complete entry paths have the measured 41-byte form and matching caller cleanup. | Installed x86 NTDLL signatures and actual native execution. | Strict service-table admission for class 36. | Truncation, changed opcode/branch/TEB offset, unequal RET counts, wrong marker/base or fallback slot. | A changed pattern is admitted, or fresh-native selected NTDLL cannot execute the leaf. | Confirmed for the recorded installation; alternate encodings remain unknown and rejected. |

| Plane | Change / evidence |
|---|---|
| Windows personality / loader kernel frontier | Appended NtQueryInformationProcess export without shifting old indices; shared class-36 handler; corrected system initial probe order; complete conditional WoW64 leaf admission. |
| Process lifecycle / memory | Proc owns a stable cookie; main constructor and both isolated test constructors initialize it; checked guest writes and existing one-shot guard handling. |
| CPU/lifter/IR/optimizer/lowerers/JIT/hypervisors | No instruction or execution representation changes; installed DLL instructions execute through the existing interpreter. |
| C ABI / Assist products / packages | ABI stays 1.11.0; no new dependencies, lockfile changes, exported C prototypes, schema/default selection or package layout. Existing Rust archive membership compiles the same personality on Windows/macOS/Linux. |
| Tests / provenance | Five shared cookie tests, combined system-fault regression, conditional admission corruption/truncation tests, native installed-leaf/pointer round-trip test and byte-exact Microsoft/native references. |

High at that revision: wider NT/RTL heap, loader bootstrap and ordinary Win32/CRT
startup were incomplete and blocked the full native-runtime goal. Loader
bootstrap and startup now work for the tested installed console programs.
Peer-process query support is explicitly unavailable, rather than publishing an
invented peer cookie. Medium: private Windows query behavior remains
build-specific. Class 36 was measured on build 29683, and classes 19, 43 and 86 on
build 29708. AMD64 kernels 20348 and 26100 supplied controls for the basic and
[processor](../../../../docs/specifications/windows/native-system-processor-information/adapter.md)
system queries. Other builds are untested.
Native IDA plugin/CLI/Qt harness execution and packaging remain separate from
pure Rust, C API, archive linkage and private Windows probes.

### Process-cookie validation

| Gate | Result | Evidence |
|---|---|---|
| macOS complete RAX library binary | 7,467 passed; 0 failed; 2 ignored; 0 filtered | `/tmp/assist-native-process-query-complete-full-macos.log` |
| Linux complete RAX library binary | 7,461 passed; 0 failed; 2 ignored; 0 filtered | `/tmp/assist-native-root-cpp-linux/native-process-query-complete-full.log` |
| Windows ARM64 complete RAX library binary | 6,839 passed; 5 failed; 2 ignored; 0 filtered | `/tmp/assist-native-windows-29683/native-process-query-complete-full.log`; same four BZHI lowerer assertions and FP16 host-feature failure |
| Five shared cookie tests, combined system-fault regression, conditional-leaf admission | All passed on all three OSes, in the owning unfiltered binaries | Same complete library logs |
| Installed NTDLL leaf and pointer encoding | Passed on Windows ARM64 and x86, with native-profile TEB, actual RET cleanup and pointer inverse checks | Same Windows complete library log |
| Complete C API packages | 168 passed; 0 failed; 0 ignored; 0 filtered on each OS | `/tmp/assist-native-process-query-complete-capi-macos.log`; `/tmp/assist-native-root-cpp-linux/native-process-query-complete-capi.log`; `/tmp/assist-native-windows-29683/native-process-query-complete-capi.log` |
| macOS current shipping archive / Assist | Locked build and 5/5 CTests passed | `/tmp/assist-native-process-query-complete-root-macos-{build,ctest}.log` |
| Linux current shipping archive / Assist | Locked build; tool 184 checks, adapter 162 checks, disabled factory, ABI 2/2, one-archive link passed | `/tmp/assist-native-root-cpp-linux/native-process-query-complete-{shipping,cpp}.log` |
| Windows current shipping archive / Assist | Locked static-CRT build; tool 182 checks, adapter 162 checks, disabled factory, ABI 2/2, one-archive link passed | `/tmp/assist-native-windows-29683/assist-native-process-query-complete-{shipping,cpp}.log` |
| Current installed-DLL startup | All four open and now exit with guest STATUS_ACCESS_VIOLATION (0xC0000005), rather than the previous unimplemented class-36 diagnostic; no ordinary program completion | `/tmp/assist-native-windows-29683/native-process-query-complete-archive-output.log`; fault instruction/address unknown; next falsification probe is boundary tracing before thread teardown |

The three complete library binaries ran without filters. The Windows complete
suite remains failing; passing the affected tests, C API packages and archive
checks does not make it green. Earlier Linux runs exhibited timeout/readiness
failures; their absence in this final run is not evidence of remediation.
The initial installed-x86 test's access violation and a diagnostic compile
failure were rejected; the final native-profile fixture and full binaries
establish the recorded results. Quality review covers exact input widths,
probe order, handles, aliases, guards, guest lifetime/PRNG, complete stub
admission, all three OS configurations, primary/native provenance, material
assumptions and bounded unresolved startup/application/platform proof.

## Processor-feature prerequisite and native heap diagnostic (2026-10-10)

The [processor-feature record](../../../../docs/specifications/windows/native-processor-features/README.md)
retains primary documentation, exact source revisions/licenses, all three
native oracle logs, before/after diagnostic traces and 21 reference checksums.
The initial HLE process heap is incompatible with the installed RTL layout:
`0x10000 + 0x138` yields `0x80006`, then an 8-byte-offset read faults at
`0x8000E`. Clearing only `PEB.ProcessHeap` does not make native heap creation
succeed: native `RtlCreateHeap` instead dereferences an uninitialized lock
pointer. No exception-handler callback result is accepted as a heap handle.

The isolated native loader probe advances from 36 instructions at unsupported
class 250 to 141 instructions at unsupported `NtCreateEvent` after this query
prerequisite is implemented. The production lifecycle still lacks native NTDLL
process initialization and real RTL heap bootstrap; the four ordinary Windows
installed-DLL programs still terminate with `STATUS_ACCESS_VIOLATION`.

| Validation surface | Final result | Evidence |
|---|---|---|
| Before/after regressions | Two tests fail before; both pass after; four shared feature tests pass in every OS configuration | `/tmp/assist-native-processor-features-{before,after,expanded}-macos.log`; full logs below |
| macOS complete RAX library | 7,471 passed; 0 failed; 2 ignored; 0 filtered | `/tmp/assist-native-processor-features-full-macos.log` |
| Linux complete RAX library | 7,464 passed; 1 failed; 2 ignored; 0 filtered; recorded io_uring timeout-removal/update race | `/tmp/assist-native-root-cpp-linux/native-processor-features-full.log` |
| Windows complete RAX library | 6,844 passed; 5 failed; 2 ignored; 0 filtered; same four BZHI byte assertions and host FP16 execution failure | `/tmp/assist-native-windows-29683/native-processor-features-complete-full.log` |
| Installed query / RTL instructions | Selected ARM64/x86 query leaves and ARM64 RTL feature queries pass, including real RET cleanup and no kernel SEH frame | Same Windows full log; focused log has 5 passed, 0 failed |
| Complete C API package | 168 passed; 0 failed; 0 ignored; 0 filtered on each OS | `/tmp/assist-native-processor-features-capi-macos.log`; `/tmp/assist-native-root-cpp-linux/native-processor-features-capi.log`; `/tmp/assist-native-windows-29683/native-processor-features-complete-capi.log` |
| Current Assist archives | macOS 5/5 CTests; Linux tool 184 / adapter 162 / disabled factory / ABI 2/2 / archive link pass; Windows tool 182 / adapter 162 / disabled factory / ABI 2/2 / archive link pass | `/tmp/assist-native-processor-features-root-macos-{build,ctest}.log`; `/tmp/assist-native-root-cpp-linux/native-processor-features-{shipping,cpp}.log`; `/tmp/assist-native-windows-29683/assist-native-processor-features-complete-{shipping,cpp}.log` |

The query, shared startup bytes and HLE API are shared Rust on Windows, macOS
and Linux. CPU implementations, IR/JIT planes, dependencies, lockfiles,
public C ABI 1.11.0, defaults and package wiring are unchanged. Current archive
linkage does not establish a real IDA plugin, harness or package execution.
Assumptions F1-F4 and bounded high/medium limitations are maintained in the
linked record. Full failing suites remain failing; query tests do not erase
those failures or certify complete process emulation.

## Shared native NT events and next loader prerequisite (2026-10-10)

The [native-event record](../../../../docs/specifications/windows/native-events/README.md)
retains primary API/attribute documentation, 17 checksummed reference inputs,
ARM64/x86/x64 native oracle logs and exact isolated loader before/after traces.
`NtCreateEvent`, `NtSetEvent` and `NtResetEvent` now operate on the same
reference-counted event objects as Win32 waits/state/close. Output widths,
unaligned destinations, guard consumption, native64/WoW64 argument ordering,
access masks and failed publication are covered across all guest ABIs.
`Object::Event.signaled` is now a LONG-compatible `i32`, preserving creation's
low BOOLEAN byte (including 2/255); wait readiness is nonzero, automatic reset
stores 0, and setting/resetting stores 1/0. The Rust field type changes;
C ABI 1.11.0 and the Assist process ABI remain unchanged.

This group admitted only unnamed process-local events with null
security/name/QoS inputs. `NtCreateEvent` now also accepts a
[classic DACL on an unnamed event](#classic-dacls-on-unnamed-events). With
installed libraries it creates
[named events](#named-events-in-the-installed-guest-namespace) in the guest's
object directories; built-in DLL mode refuses names. Non-null QoS and other
descriptor forms are unsupported. The native invalid-event-type status differs
from the public DDI list; the recorded build 29683 profile and exact supported
partitions are documented in the linked record. No host NT event is used as
an emulated kernel backend, and no native RTL/loader helper is intercepted.

| Validation surface | Result | Evidence |
|---|---|---|
| Before/after regression | One failure before; pass after | `/tmp/assist-native-events-{before,after}-macos.log` |
| Shared/native event behavior | Seven shared tests on all host configurations; installed ARM64/x86 event leaves additionally pass on Windows | Complete logs below |
| macOS complete library | 7,478 passed; 0 failed; 2 ignored; 0 filtered | `/tmp/assist-native-events-complete-macos.log` |
| Linux complete library | Final 7,472 passed; 0 failed; 2 ignored; 0 filtered; earlier run retained 2 known timeout/signal failures | `/tmp/assist-native-root-cpp-linux/native-events-{complete-full,full}.log` |
| Windows complete library | 6,852 passed; 5 same BZHI/FP16 failures; 2 ignored; 0 filtered | `/tmp/assist-native-windows-29683/native-events-complete-final-full.log` |
| Complete C API | 168 passed on each OS | `/tmp/assist-native-events-capi-macos.log`; `/tmp/assist-native-root-cpp-linux/native-events-capi.log`; `/tmp/assist-native-windows-29683/native-events-complete-capi.log` |
| Current Assist archives | macOS five CTests; Linux tool 184 / adapter 162 / disabled / ABI 2/2 / archive pass; Windows tool 182 / adapter 162 / disabled / ABI 2/2 / archive pass | `/tmp/assist-native-events-root-macos-{build,ctest}.log`; `/tmp/assist-native-root-cpp-linux/native-events-{shipping,cpp}.log`; `/tmp/assist-native-windows-29683/assist-native-events-complete-{shipping,cpp}.log` |

The isolated loader probe passes `NtCreateEvent` at turn 141 and reaches
unimplemented `NtManageHotPatch` class 9/service `0x119` at turn 160,
guest PC `0x1800021D0`. These are zero-based diagnostic slice indices:
the earlier ledger's 36/141 instruction descriptions refer to that measure,
not an independent CPU retired-instruction count. Production native NTDLL
initialization/RTL heap bootstrap is still absent; the four ordinary Windows
installed-DLL startups still exit with `STATUS_ACCESS_VIOLATION`.
Native leaf evidence is separate from full startup, current C API/archive
proof is separate from real IDA/plugin/harness/package execution, and no
Linux timing/signal or Windows lowerer failure is claimed fixed.
Assumptions E1-E4, the Rust source-level field migration, and blocking
high/medium findings are reconciled in the linked record. Shared event code
compiles and runs in all three host OS configurations; Linux/Mach-O process
policy, ISA/SMIR/JIT implementations, dependency/default/lock/package wiring
and public C ABI remain unchanged.


## Native hotpatch availability and registry frontier (2026-10-10)

The [hotpatch query record](../../../../docs/specifications/windows/native-hotpatch-check/README.md)
retains the pinned private phnt declaration/license by reference, 669 native
class-9 queries across ARM64/x86/x64, three observed red-green regressions,
and exact isolated loader before/after/extended traces. `NtManageHotPatch`
class 9 now reports the guest's unavailable patch capability, with native64
mandatory 4-byte ReturnLength publication and WoW64 length/capture/copy-back
semantics. WoW64 copies captured information back even after a kernel error;
a copy-back fault supersedes kernel status after kernel guard consumption.
Aliases and partial output preserve that sequence. Synthetic imports return
NT fault statuses rather than entering guest SEH. Other hotpatch classes
remain explicit unsupported results; no host patch operation is issued.

| Validation surface | Final result | Evidence |
|---|---|---|
| Shared query behavior | Five tests pass on every host configuration; installed ARM64/x86 NTDLL query leaf passes on Windows | Full logs below; `regressions-after.log` in linked record |
| macOS complete library | 7,483 passed, 0 failed, 2 ignored, 0 filtered | `/tmp/assist-native-hotpatch-full-macos.log` |
| Linux complete library | 7,477 passed, 0 failed, 2 ignored, 0 filtered; earlier 1 known multishot timeout failure retained | `/tmp/assist-native-root-cpp-linux/native-hotpatch-full.log`, `first-native-hotpatch-full.log` |
| Windows complete library | 6,858 passed, same 5 BZHI/FP16 failures, 2 ignored, 0 filtered | `/tmp/assist-native-windows-29683/native-hotpatch-complete-full.log` |
| Complete C API package | 168 passed on each OS | Current hotpatch C API logs specified in linked record |
| Current Assist archives | macOS five CTests; Linux tool184 / adapter 162 / disabled / ABI 2/2 / archive; Windows tool182 / adapter 162 / disabled / ABI 2/2 / archive all pass | Current hotpatch build/C++ logs in linked record |

The first Windows library attempt had an owned test compilation error, now
corrected and retained in the record; no test pass is attributed to that attempt.
The final Linux pass does not remediate its earlier timeout race. Public C ABI
1.11.0, Assist interfaces, ISA/SMIR/JIT implementations, dependencies, defaults,
locks and package wiring remain unchanged.

The explicit isolated trace observes `STATUS_NOT_SUPPORTED` and ReturnLength
0 at hotpatch slice 160, with Version 1 / Flags 0 unchanged. The earlier
Version-0 working assumption was falsified by that buffer capture. The loader
then reaches unimplemented `NtOpenKey` service `0x12`, PC `0x180001130`,
at slice 709, requesting the NLS CodePage registry key. These are zero-based
one-instruction-budget run-slice indices; 709 - 160 = 549 slice calls.
The diagnostic still clears guest PEB.ProcessHeap and supplies the modeled
initial context; production bootstrap/RTL heap integration is unchanged.
All four ordinary installed-DLL startups still fault. Assumptions P1-P5 and
high/medium limits are reconciled in the linked record. Full native startup,
NT registry/security/namespaces, full POSIX process behavior and the required
application/package matrix remain incomplete; the full goal remains active.


## Snapshot-backed NLS key services, 2026-10-10

This group added `HKLM\SYSTEM\CurrentControlSet\Control\Nls\CodePage`. The
explicit selector reads it with query-only access, after installed NTDLL
architecture validation. The selector now captures a fixed list of system and
current-user keys, defined in
[`registry/installed/mod.rs`](registry/installed/mod.rs). Two matching enumerations
and unchanged metadata fence observed instability, with three bounded attempts.
Raw names/types/data and the selected ordinal UTF-16 upcase table become private
immutable records; the host HKEY closes before selection returns. The default
supplied-only profile remains empty. Guest calls never forward names or access
masks to the host registry. The read-only guest grant is an explicit model,
not copied host token/DACL authorization. [The profile and assumption register](../../../../docs/specifications/windows/native-nls-registry/README.md)
record bounds, private priority, unsupported scope and fidelity limits.

Appended native metadata selects `NtOpenKey` (3 arguments) and `NtQueryValueKey`
(6 arguments) from actual installed service stubs. No prior export index changes.
`Object::Key(Arc<Key>)` extends the Rust-visible object model; handles share
snapshot lifetime and close through the existing table. Native reads validate
class/type/access, capture counted UTF-16, publish ResultLength, and copy only
the defined output extent in page order. A later page fault retains earlier
writes. WoW64 captures query descriptors before class/handle checks, then reads text;
its open attribute conversion captures name text before output and private output
conversion. Its undefined scratch/error bytes are represented by private zeros,
not host allocator contents. Native output alignment is observed as 4 bytes even
for Align64 classes. Unaligned UNICODE_STRING descriptors are accepted. A short
name copy ending between UTF-16 bytes zeroes the incomplete byte. Raw data is
preserved without adding terminators. Synthetic NTDLL entries return NT fault
statuses with ordinary RET cleanup rather than invoking guest SEH.

The independent retained oracle performs 4,428 queries and 111 opens through
ARM64, x86 and x64 processes on the Windows ARM64 kernel. Its portable checker
verifies 3,402 aligned matrix rows, including status, required length, all defined
bytes and untouched tails. Five observed regressions pass after implementation:
two initially missing services, odd-name truncation, query descriptor/text capture
priority, and native odd-length rejection before text probing. Fourteen new
shared tests run all guest ABIs; two additional native Windows
tests compare actual raw metadata/all 65,536 case units and execute installed
ARM64/x86 NTDLL open/query/close leaves. Selected leaf success is separate from
native loader, heap and CRT startup.

| Final check | Result | Evidence |
|---|---|---|
| Complete macOS library | 7,497 passed, 0 failed, 2 ignored, 0 filtered | `/tmp/assist-native-registry-verified-full-macos.log` |
| Complete Linux library | 7,489 passed, 2 failed, 2 ignored, 0 filtered | `/tmp/assist-native-root-cpp-linux/native-registry-verified-full.log` |
| Complete Windows library | 6,874 passed, 5 failed, 2 ignored, 0 filtered | `/tmp/assist-native-windows-29683/native-registry-verified-full.log` |
| Complete C API | 168 passed per OS; no failures/ignored/filtered | Final C API logs on all three hosts |
| Current locked owning Assist archives and five production C++ checks | Passed on all three hosts | Final owning build/CTest/CPP logs |
| Compiled discovery checks | Both manifest tests pass; rebuilt macOS bridge plaintext scan passes | `/tmp/assist-native-registry-manifest-checks.log`, `/tmp/assist-native-registry-mcp-build.log` |
| Native metadata/case and NTDLL leaves | Passed on Windows ARM64 and x86 guest profiles | Windows complete library log |
| Ordinary Windows startup | Four controlled probes still end with STATUS_ACCESS_VIOLATION | `/tmp/assist-native-windows-29683/native-registry-verified-archive-output.log` |

The Linux final failures are `a_timeout_is_removed_or_updated` and
`finite_empty_and_expired_waits`. An exact-parent full run passes 7,477 tests;
an attempted switch back reused that parent binary and reproduced those same
two failures with the parent test count. That run is **not current-tree proof**.
The source was rebuilt after `cargo clean -p rax`, then the final two capture-order
corrections triggered another rebuild selecting 7,493 total tests, including all
fourteen new shared tests. The first pre-correction Linux
run also failed `a_multishot_timeout_reports_each_expiry` and
`timers_do_not_outlive_exec_or_cross_fork`; the latter was not reproduced by the
single passing parent run and is not claimed as confirmed pre-existing.
No Linux implementation/test assertion was changed. Retry results are not
remediation evidence. Windows failures are the same four BZHI assertions and
host-unavailable FP16 case recorded for the parent. The first Windows validation
attempt stopped during a private resource transfer before tests; the subsequent
complete and final runs are separately recorded.

The isolated ARM64 loader trace returns success from NtOpenKey at slice 709,
publishes guest handle `0x18`, queries ACP at slice 749 (`REG_SZ`, raw `1252\0`,
22-byte partial result), queries OEMCP at slice 928 (`437\0`, 20-byte result),
and closes at slice 1056. It next stops at slice 1101 on NtGetNlsSectionPtr,
service `0x101`, PC `0x180002050`, with arguments
`[11, 1252, 0, 0x1803BDD00, 0]`. PHNT declares five arguments, and the observed
loader passes a null SectionSize despite its declared required output.
No NLS-section result is fabricated. The 392-slice delta from 709 to 1101 counts
one-instruction scheduler calls, not proven retired instructions. This private
probe clears PEB.ProcessHeap and invokes LdrInitializeThunk with saved guest
context; it is not exact native-kernel entry or production RTL heap evidence.
The original trace source, before/after captures and checksums are retained.

| Plane | Effect or reason unaffected |
|---|---|
| Runtime selection, kernel, objects, memory, scheduling | Fixed NLS acquisition; typed guest key lifetime/access; counted query serialization, guard/status/copy priorities and native service metadata |
| Public Rust/C API and persistence | Additive public Rust object variant; stable C ABI 1.11.0/layout unchanged; no persisted schema/checkpoint or dependency/lock/default change |
| Assist tool/schema/rendering/UI/context/agent/conversation | Existing option and worker ownership; description discloses fixed metadata; schema, backend requests, transcript, widget/IDA dispatch unchanged |
| Permissions/mesh/MCP/transport/crypto | Existing native-runtime read_files_outside gate precedes selection; regenerated encrypted discovery description; no guest host-registry forwarding, permission-policy, route or transport change |
| Windows/macOS/Linux and products | Shared kernel/model tests compile/run on all three; Windows adapter runs natively; current owning archives link production C++ adapter/factory/ABI checks on all three. Same archive membership reaches plugin, CLI and Qt harness. Full plugin/harness/package/application matrix remains overall-goal work |
| ISA/SMIR/JIT/optional engines/release | No touched contracts, source or wiring; no dependency/default/ABI-version/packaging changes or release publication |

Assumptions R1-R6 are reconciled in the linked register. High-impact remaining
work is full native loader/RTL heap/CRT startup and wider NT/NLS/security/registry
coverage, plus the complete application/package/native-platform goal matrix.
Medium limits are arbitrary host snapshot concurrency and exact undefined WoW64
scratch lifecycle. No nonblocking adjacent implementation was added.

## Installed NLS section mappings and view policy, 2026-10-10

Explicit selection captures actual NtGetNlsSectionPtr mapping bytes for installed
code-page candidates plus five normalization forms and the case table. Capture
unmaps every owned host view before return. Guest services never call the host
interfaces and retain no host address. Each section is bounded to 8 MiB and
aggregate bytes to 64 MiB. The fixed CodePage snapshot and native system-directory
names supply candidates; arbitrary host updates are not an atomic transaction.
The supplied-only profile has no selected NLS section namespace.

Appended metadata supplies NtGetNlsSectionPtr (5 arguments) and
NtUnmapViewOfSection (2 arguments) without moving prior export indices. Guest
queries create distinct page-rounded read-only MEM_MAPPED views from immutable
bytes. SectionSize is optional; aliases overwrite pointer output with size.
Native64 probes both nonnull outputs before pointer-width ContextData capture;
WoW64 captures that input first and preserves kernel status when optional size
copy faults. Guards, misalignment, null outputs and unknown types follow retained
build 29683 observations. Error size bytes are outside defined-field fidelity.

Native probes exposed a second contract: these views reject writable/copy/
executable/noaccess/guard protections, private release/decommit and repeated
private commitment. The common virtual-memory manager seals only NLS views,
so every NT/Win32 caller receives the same section policy. NtProtectVirtualMemory
reports PAGE_NOACCESS as old protection on its rejected NLS change. Interior
unmap releases the whole owned view and returns commitment; private/absent
addresses return STATUS_NOT_MAPPED_VIEW, with typed/access-checked process
handles. The service now also releases selected image, data, file and shared
section views. Views in other processes remain unsupported.
Public Rust VmError adds AlreadyCommitted and CannotDeleteSection; C ABI
1.11.0/layouts are unchanged. The new NT-to-Win32 error mappings follow measured
installed RtlNtStatusToDosError values rather than guessed defaults.

[The exact profile, assumptions N1-N5 and primary/oracle records](../../../../docs/specifications/windows/native-nls-sections/README.md)
include 1,596 original NLS requests, 12 native RTL error conversions, a portable
independent checker, three observed regressions, eight shared tests and two
installed Windows tests. Actual file comparisons validate all eight table
contents and padding. Installed ARM64/x86 NTDLL map/unmap leaves return normally
without guest SEH. Shared tests execute x86/x64/ARM64 guest semantics on all
three host operating systems. This is separate from native loader/heap/CRT
startup and physical Intel-kernel coverage.

| Final source validation | Result and evidence |
|---|---|
| Complete macOS RAX library | 7,505 passed, 0 failed, 2 ignored, 0 filtered; `/tmp/assist-native-nls-verified-full-macos.log` |
| Complete Linux RAX library | 7,495 passed, 4 failed, 2 ignored, 0 filtered; `/tmp/assist-native-root-cpp-linux/native-nls-verified-full.log` |
| Complete Windows RAX library | 6,884 passed, 5 failed, 2 ignored, 0 filtered; `/tmp/assist-native-windows-29683/native-nls-verified-full.log` |
| Complete C API | 168 passed, no failures/ignored/filtered on every OS; corresponding verified C API logs |
| Current locked owning Assist archives | Rebuilt on all three; five production C++ adapter/factory/ABI/link checks pass; verified CTest/CPP logs |
| Compiled discovery | Manifest CTests 2/2, rebuilt macOS bridge protected-text scan; embedded exact-JSON native probes on all three recorded separately |
| Installed NTDLL/table file checks | Both native Windows tests pass; ARM64/x86 leaves and eight independent file/padding comparisons |
| Ordinary native startup | All four controlled Windows programs still exit with STATUS_ACCESS_VIOLATION; verified archive-output log |

The final complete library binaries select 7,507/7,501/6,891 tests on
macOS/Linux/Windows, without filters. Linux failures are
`a_multishot_timeout_reports_each_expiry`, `a_timeout_is_removed_or_updated`,
`finite_empty_and_expired_waits` and `timers_do_not_outlive_exec_or_cross_fork`.
The first three were reproduced on earlier parent/feature binaries; the fourth
remains unclassified and is not claimed as confirmed pre-existing. The earlier
NLS run reports only the multishot failure. No Linux assertion/implementation was
changed and passes are not remediation. Windows retains the same four BZHI
assertions and host-unavailable FP16 case. The first final Windows attempt had
Parallels result retrieval exit255/no logs and is excluded; the exact private
validation script was rerun and its complete results captured. An initial
private macOS manifest link omitted required system frameworks; the corrected
probe includes the owning archive's actual framework/library dependencies.

The final owning-archive loader trace succeeds on both code-page mappings:
ACP type 11/data1252 at slice 1101 (view `0xAC0000`) and OEMCP type11/data437
at slice 1112 (view `0xAE0000`), each 69,632 bytes and read-only MEM_MAPPED. It then
stops at slice 2412 on NtQueryVirtualMemory, service 0x23, PC 0x180001240, arguments
`[-1, 0x180000000, 6, 0xABE930, 24, 0]`. The 1,311-slice advance counts scheduler
calls, not proven retired instructions. The diagnostic clears PEB.ProcessHeap
and enters LdrInitializeThunk with saved context; production native bootstrap
and RTL heap initialization remain incomplete. Ordinary installed-DLL probes
still terminate with STATUS_ACCESS_VIOLATION.

| Plane | Effect or evidence of unchanged ownership |
|---|---|
| Runtime/kernel/objects/memory | Selection-only NLS capture, immutable records, guest view ownership, common sealed section policy, appended exports and precise NT/DOS statuses |
| Rust/C ABI/persistence | Two additive public Rust VmError variants; stable C ABI 1.11.0; no persistent schemas, ABI layouts, dependencies, locks or defaults |
| Assist schema/tool/UI/context/agent/history | Existing option/session/worker ownership; copy adds installed tables, schema and all other tools unchanged; no widget/IDA-thread or backend change |
| Permission/MCP/mesh/transport/crypto | Existing read_files_outside gate precedes acquisition; compiled discovery regenerated; no guest host calls, route or permission-policy change |
| Windows/macOS/Linux/products | Shared model/kernel/view rules compile/run on all three; actual Windows acquisition, file comparison and installed leaves run natively; existing common archive membership serves plugin/CLI/Qt harness. Complete native IDA/package/application matrix remains overall-goal work |
| ISA/SMIR/JIT/optional engines/release | No touched source/contracts, default features, dependency pins, build wiring or release publication |

High-impact blocking work remains full native loader/RTL heap/CRT startup, wider
NT section/query/security/registry services, broader POSIX/process semantics and
complete application/package coverage. Medium limits are private compatibility
error bytes and arbitrary host update atomicity. Low-impact cross-process
snapshot sharing remains unimplemented. Full process emulation remains active.

## Guest virtual-memory queries (2026-10-10)

NtQueryVirtualMemory metadata is appended without moving previous exports:
six arguments `[Ptr, Ptr, I32, Ptr, Ptr, Ptr]`, including pointer-width SIZE_T
length and return-length destination. Classes 0/6 report the authoritative
guest VM's basic region or image base/size. Querying a guarded/noaccess target
does not read it. Free class-6 addresses return STATUS_INVALID_ADDRESS;
reserved/private/mapped allocations return a zero image record. Complete
executable image mappings report UNCHECKED signing and no uncreated kernel
CFG/SCP extension, partial-map or no-execute flag. Host trust is not inherited.
The current-process pseudo-handle or typed current-process handles with either
PROCESS_QUERY_INFORMATION or PROCESS_QUERY_LIMITED_INFORMATION are admitted;
VM_READ alone is insufficient. Closed, wrong-type, denied and upper-bound
addresses return explicit statuses. The service now also implements classes 2, 3,
4, 7, 10 and 14. The remaining classes below 15 and queries of other processes are
unsupported. No host syscall or IDA operation runs.

Native 64-bit entry checks class/minimum length/address limit, requires 8-byte
output alignment, probes the complete supplied extent then optional SIZE_T
destination, validates the process, writes the defined record and publishes
length last. WoW64 first probes optional 4-byte return length; its fault consumes
a guard and disables publication. It then validates/copies only the 28/12-byte
converted record, accepts null/unaligned output and preserves kernel/output
status on optional length faults. Shared output/length guards can therefore
produce successful output with no length publication. Separate guards return
the output guard status and consume both. An earlier first-output-guard
assumption was falsified by independent byte captures; its abandoned test is
retained as discarded evidence, not a regression claim. The actual shared-page
regression fails on the pre-correction implementation and passes afterwards.

[The retained profile and assumptions V1-V4](../../../../docs/specifications/windows/native-virtual-memory/README.md)
include three original programs, 1,245 queries across native ARM64 and
compatibility x86/x64 on Windows 10.0.29683.1000, pinned PHNT declarations,
Microsoft DDI/signing-level sources, raw CRLF output, an independent checker
and two valid observed regressions. The checker validates matrix/fault/boundary/
rights/priority/alias records and counts the other-class inventory. Physical
Intel kernels, native 32-bit kernels and other Windows builds are unverified.
Ten shared tests execute all guest ABIs on each host. The installed Windows
test executes actual ARM64/x86 NTDLL leaves, normal return/stack cleanup,
image/NLS/private semantics, optional/misaligned return length and shared guards.

| Final source validation | Result and evidence |
|---|---|
| Complete macOS RAX library | 7,515 passed, 0 failed, 2 ignored, 0 filtered; `/tmp/assist-native-vm-query-final-full-macos.log` |
| Complete Linux RAX library | 7,509 passed, 0 failed, 2 ignored, 0 filtered; `/tmp/assist-native-root-cpp-linux/native-vm-query-final-full.log` |
| Complete Windows RAX library | 6,895 passed, 5 failed, 2 ignored, 0 filtered; `/tmp/assist-native-windows-29683/native-vm-query-final-full.log` |
| Complete C API | 168 passed, no failures/ignored/filtered on every OS; corresponding final C API logs |
| Registered user_windows integration | 544 passed on macOS/Linux; Windows selects 0 because cfg(unix), explicitly excluded as native coverage |
| Registered user_windows_memory | 4 passed on native Windows; macOS/Linux select 0 because cfg(windows), explicitly excluded as memory runtime coverage |
| Current locked owning Assist archives | RAX rebuilt on all three; five production C++ adapter/factory/ABI/archive-link checks pass; final build/CTest/CPP logs |
| Installed NTDLL query leaves | Native Windows test passes with ARM64/x86 actual selected DLLs, including shared guards |
| Ordinary native Windows startup | Four controlled programs still return STATUS_ACCESS_VIOLATION; final archive-output log |

The final complete library binaries select 7,517/7,511/6,902 tests on
macOS/Linux/Windows without filters. Windows retains the same four BZHI
assertions and host-unavailable FP16 case; no lowerer/assertion was changed.
An earlier source run had the two Linux multishot/remove timeout failures;
later absence is not remediation and their cause remains unresolved. The
previous NLS register's readiness and exec/fork timer failures remain historical
unresolved evidence. Intermediate suite passes do not validate the subsequent
WoW64 correction. The original boundary transfer had Parallels result retrieval
exit 255 and is excluded; complete original source/log captures were obtained
by rerunning the unchanged experiment. Formats/source hashes and reference
hashes are checked separately. No stable C ABI/layout/dependency/lock/default,
discovery/schema/permission/packaging/ISA/SMIR/JIT change is included.

The final owning-archive isolated loader trace passes NtQueryVirtualMemory
class 6 at slice 2412, service 0x23, PC 0x180001240, returning base 0x180000000,
size 0x473000 (4,665,344 bytes) and guest flags 0. It then reaches class 4 at
slice 2778, same service/PC, arguments
`[-1, 0, 4, 0xABF530, 80, 0]`. The 366-slice difference is scheduler calls,
not proven retired instructions. The diagnostic still clears PEB.ProcessHeap
and enters LdrInitializeThunk with saved context; production loader/RTL heap/
CRT entry is incomplete. Broader NT services, guest CFG/SCP/integrity,
POSIX/process coverage and native application/package/IDA matrices remain
high-impact blocking work for the overall goal. Medium limits are undefined
WoW64 error length bytes, unresolved suite failures and other-build fidelity;
additional private query classes are a low-impact diagnostic opportunity.


## 2026-10-10: guest working-set array queries

NtQueryVirtualMemory class 4 now consumes MemoryWorkingSetExInformation arrays.
The existing six-argument metadata and service indices are unchanged. Records
are 16 bytes on native64 and 8 bytes on WoW64. Required minimums, the separate
BaseAddress bound, native8-byte alignment/full supplied output/optional return
probe, and WoW64 optional-return preprobe/input-capture/handle/output ordering
follow 684 original build 29683 observations. Native publishes supplied length;
WoW64 publishes the complete-record prefix and ignores incomplete tail bytes.
Read-only input with invalid handle, null input, huge requests, target/output
versus return guards and aliased bytes are tested independently of class 0/6.

AddressSpace::is_resident reads PTE validity without translating or touching
queried pages. Actual allocation/state-run protection determines valid records,
resident guarded/no-access invalid-location records, and zero records for lazy,
reserved, released or invalid addresses. Target guard and residency are retained.
Image and NLS mappings own private frames. Pagefile section views share pages, and
file section views share the file's pages until a private first write. Class 4 does
not set the Shared bit or the share count for either kind of view.
Normal priority 5, node0 and absent locking/large-page/standby/
graphics state follow the current closed guest memory model. WoW64 converted
16-byte-record storage is logically bounded by guest backing capacity, returning
STATUS_NO_MEMORY before input capture above that budget; the native host
exhaustion threshold is unknown and is not inherited. The implementation uses
O(1) auxiliary storage, O(q+n(log a+log s)) work for probe pages q, records n,
allocations a and state runs s, without a proportional guest-controlled host Vec.

Primary material, two original programs/raw three-ABI outputs, a missing-service
red/green regression, independent checker, source hashes and W1-W3 assumptions
are retained in docs/specifications/windows/native-working-set. Ten new shared
cases run all guest ABIs on all hosts; a Windows-only actual installed
ARM64/x86 leaf case additionally verifies return/stack cleanup and residency.
Final unfiltered library results: macOS 7525 passed/0failed/2ignored,
Linux 7519/0/2, Windows 6906/5/2. Selections 7527/7521/6913, all 0 filtered. The
five Windows failures remain four BZHI assertions and host-unavailable FP16;
no lowerer/assertion/skip change. Earlier Linux timing failures remain unresolved
historical evidence despite their absence here. Separate complete C API 168
passes on all three, and current owning Assist archives rebuild RAX with all
five production adapter/factory/ABI/archive checks passing. Registered Unix
user_windows544 passes on macOS/Linux; Windows excludes it by cfg(unix).
All-target builds pass on all three; native user_windows_memory4 passes, with
cfg(windows) exclusions on macOS/Linux recorded explicitly.
The first Windows transfer and initial Windows-only test-constructor compile
were corrected and excluded from passing library proof; the final full run and
five transferred source hashes establish the reported Windows result.

The current-owning-archive isolated loader trace passes class 4 at slice 2778,
service 0x23, PC 0x180001240, [-1,0,4,0xABF530,80,0], preserving all five code
addresses and returning flags 0x05000201. It reaches NtOpenKey at slice 3237,
service 0x12, PC 0x180001130, requested Session Manager registry key outside the
selected NLS snapshot. Delta 459 is scheduler calls, not retired instructions.
This diagnostic clears PEB.ProcessHeap and enters saved LdrInitializeThunk
context; no production native bootstrap/RTL heap/CRT completion is established.
All four ordinary controlled Windows programs still return STATUS_ACCESS_VIOLATION.
Wider native NT/registry/bootstrap, POSIX process/symlink and native IDA/package/
application matrices remain high-impact blockers for the overall goal. C API
1.11.0/layouts/dependencies/locks/defaults, permissions/discovery/schema/package
wiring and all ISA/SMIR/JIT/other-guest implementations remain unchanged.


## 2026-10-10: Session Manager registry snapshot

This group added the fixed SYSTEM key Session Manager to the captured NLS CodePage
key. Runtime selection now captures a larger fixed list of system and current-user
keys, defined in [`registry/installed/mod.rs`](registry/installed/mod.rs).
Portable lookup shares one immutable 65,536-unit UTF-16 upcase
table. Keys retain raw value types/bytes and survive through typed guest handles
when the namespace drops; codepage discovery is explicitly scoped to NLS.
Unknown keys/subkeys remain unsupported. Capture opens query-only host HKEYs
sequentially, samples metadata/two identical enumerations with three bounded
attempts, closes each native handle before returning, and retains no host
callback. The keys are not acquired in a cross-key transaction.

The constructor bounds aggregate count to 4,096, raw names/data to 16 MiB,
names to 16,383 UTF-16 units and value data to 1 MiB. Enumeration now reuses
scratch and retains only returned bytes after budget checks. An original native
regression detects the inherited truncation/capacity defect (five-unit name,
18-unit capacity); current native assertions pass. Capture transient raw payload
can reach 48 MiB plus at most 1,081,344 scratch bytes and O(N) metadata; final
raw payload is 16 MiB maximum plus folded-name copies/table/metadata. For N
values, B raw bytes, maximum name length L and U=65,536 table entries, work is
O(U+B+N*L*log(N+1)) plus host calls; storage O(U+B+N).

The source/provenance/assumption register is
[docs/specifications/windows/native-session-manager/README.md](../../../../docs/specifications/windows/native-session-manager/README.md).
It retains 153 original Windows 10.0.29683.1000 opens/query observations across
ARM64 native and x86/x64 compatibility, independent checker, primary declarations/
Microsoft shared-key and alternate-view sources/licenses, two observed native
regressions, exact source/log hashes and the current loader diagnostic. Two new
portable model cases, one all-guest-ABI NT case and one native acquisition case
pass; the existing installed NTDLL case now opens/queries/closes both keys using
actual selected ARM64/x86 leaves. Other releases/native32/physical Intel remain
unverified, and sampled capture cannot exclude restored concurrent mutations.

Final unfiltered library: macOS 7,528 passed/0 failed/2 ignored, Linux
7,520/2/2, Windows 6,910/5/2; selections 7,530/7,524/6,917, all 0 filtered.
Linux retains remove-timeout/readiness failures; Windows retains four BZHI and
host-unavailable FP16. The prior source's Windows thread-clock assertion fails
at 15,625,000*4 = 62,500,000 ns versus 62,500,000 ns; final absence is not
remediation. No timing/lowerer assertions or skips changed. C API 168 passes
on all three, all-target builds pass, registered Unix integration 544 passes
on macOS/Linux (cfg(unix) Windows exclusion), and native external memory 4
passes (cfg(windows) exclusion elsewhere). Current locked owning Assist archives
recompile RAX and pass five production C++ checks on every OS. Compiled CLI
manifest regeneration and both macOS manifest checks pass; current description
discloses fixed registry scope. Windows-only final storage/test changes do not
alter the portable compiled source; corrected Windows gates/hash checks pass.

The private cleared-PEB-heap/saved-context current-archive loader opens Session
Manager at turn 3,237, queries absent RaiseExceptionOnPossibleDeadlock at 3,248,
and reaches Image File Execution Options at 3,405, service 0x12,
PC 0x180001130, access 9. Delta 168 is scheduler calls, not retired instructions.
All four ordinary native Windows probes remain STATUS_ACCESS_VIOLATION.
Production native loader/RTL heap/CRT, wider NT/registry, POSIX/process/symlink
and complete native application/package/IDA matrices still block the full goal.
C API 1.11.0/layouts/options/schema/dependencies/locks/defaults/permissions/package
wiring and ISA/SMIR/JIT/other guest semantics are unchanged.


## 2026-10-10: IFEO immutable loader-policy subtree

Native Windows selection adds a complete bounded subtree below the fixed Image
File Execution Options (IFEO) root, alongside NLS CodePage and Session Manager
values. All keys share one installed ordinal case table. Raw value types/bytes
and descendant keys are immutable, owned through typed ancestor/child handles,
and survive namespace drop. Guest names never reach native registry APIs.
Native acquisition opens query/enumerate-only HKEYs (access 9), closes parents
before descendants, and uses at most three metadata/double-sample attempts per
key. Only error 2 at the optional fixed root establishes known absence; an
enumerated child disappearing aborts acquisition. No cross-key transaction,
parent replacement or restored-mutation exclusion is claimed [I3,I4].

IFEO has <=1,024 keys including root, root-zero depth <=32, child components
1..255 UTF-16 units and aggregate full-path bytes <=1 MiB. All roots except the
current user's LocalSettings views share the 4,096-value/16 MiB raw name/data
budget, name <=16,383 units and data <=1 MiB. LocalSettings has its own budget of
16,384 keys, 65,536 values and 32 MiB.
Pending siblings reserve the global key budget before enumeration. Constructor
and acquisition reject collisions/exhaustion; retained values copy exact returned
bytes. Known absent children/root return 0xC0000034; repeated/trailing backslashes
are ignored, '.'/'..'/'/' are literal names, and rooted relative names fail
0xC000003B. Other namespaces remain explicitly unsupported [I1,I2,I4].
NtQueryKey/NtEnumerateKey are not implemented by this group. Resource arithmetic,
algorithmic/storage complexity, complete plane map and the Assumption Register
are in [IFEO evidence](../../../../docs/specifications/windows/native-ifeo-registry/README.md).

Two original read-only C++ oracles yield 2,889 observations on Windows
10.0.29683.1000 ARM64 plus compatibility x86/x64 across all three view flags.
Independent replay checks raw root/49-child metadata/names, end status and 15
relative-path statuses. The separate final native walk checks all 54 keys,
106 values and 4,756 raw name/data bytes; a child-failure injection reaches two
opens and aborts with error 2. Actual root absence remains controlled adapter
coverage, not an observed native absent-profile case [I4]. Four portable model
cases and three all-guest-ABI NT cases pass on all hosts, plus two native
acquisition cases and actual selected ARM64/x86 NTDLL leaves. Primary sources,
licenses, original raw logs, regressions, exact source/final-log hashes and the
private current-archive loader diagnostic are retained with provenance.

Unfiltered library: macOS 7,535 pass/0 fail/2 ignore/0 filter, Linux 7,528/1/2/0,
Windows 6,919/5/2/0; selections 7,537/7,531/6,926. Linux retains multishot timeout
and earlier remove-timeout/readiness evidence; Windows retains four BZHI/FP16
failures and historical strict-clock evidence. No unrelated assertion/lowerer/
skip changed. These suites precede final formatting and a Windows-only
injection-test budget isolation adjustment. Final focused selections are seven
on macOS/Linux and nine on Windows, plus one actual installed NTDLL case;
all-target builds, complete C API 168 cases and current locked owning Assist
archives/five production C++ checks pass on all three. Registered Unix cases
544 pass on macOS/Linux, cfg(unix) excludes Windows; native memory four pass,
cfg(windows) excludes other hosts. Final macOS CLI compiled manifest reproduces
exact bytes, both manifest checks pass within seven relevant CTests, and protected
CLI/MCP plaintext scans pass. The generated manifest changes only the tool
description. Initial test compilation/target naming/log retrieval mistakes are
excluded from passing proof; exact final Windows transferred hashes match.

The isolated saved-context/cleared-PEB-heap trace opens IFEO at turn 3,405 and
returns known absence for probe.exe. It reaches fixed Session Manager\Segment
Heap at turn 4,462, NtOpenKey service 0x12, PC 0x180001130, access 1, outside the
selected namespace. Delta 1,057 is scheduler calls, not instructions. All four
ordinary native Windows programs still return STATUS_ACCESS_VIOLATION. Production
native loader/RTL heap/CRT, wider native services, POSIX process/symlink and full
native application/package/IDA matrices still block the overall goal. C API
1.11.0/layouts/defaults/options/schema/dependencies/locks/permissions/package
wiring and ISA/SMIR/JIT/other guest semantics remain unchanged.


### Optional fixed Segment Heap snapshot (2026-10-10)

Native Windows selection captures optional fixed Session Manager\Segment Heap
values or records actual root absence. Only fixed RegOpenKeyExW error 2 means
absence; other open/later capture errors fail selection. Metadata/double matching
raw value samples obey remaining shared 4,096-value/16 MiB limits, with three
bounded attempts. A parent-owned selected child and immutable shared value maps
preserve absolute/relative opens and old namespace/parent-handle lifetimes,
without cloning parent raw payload or charging child values twice. Unknown
siblings/subkeys stay unsupported; a present child under a parent reporting
zero children is rejected. Guest key strings never reach the native adapter.
No ABI 1.11.0/layout/options/defaults/schema/permission/dependency/package/ISA change.

The independent query-only oracle observes 9 paired native/Win32 opens (18
operations), all absent, on Windows 29683 nativeARM64/compatibilityx86/x64 and
view0/0x100/0x200. Actual configured-present profile is unknown. Two model and
two all-guest-ABI NT cases pass across hosts; three native acquisition cases
include a controlled real query-only Session Manager HKEY and independent
RegQueryValueExW comparison, without modifying registry settings. Final Windows
focused 7 and installed NTDLL leaf 1 pass; baseline absence regression failed
before implementation. Parent/child cross-key transactions and ABA exclusion
are not claimed. Assumptions, bounds, complexity, planes, raw original sources,
primary licenses and exact phase/source/log hashes are in [Segment Heap evidence](../../../../docs/specifications/windows/native-segment-heap-registry/README.md).

Unfiltered library pass/fail/ignore/filter is macOS 7,539/0/2/0,
Linux 7,531/2/2/0, Windows 6,926/5/2/0; selections 7,541/7,535/6,933.
Linux retains two known io_uring timeout assertions; Windows retains four BZHI
assertions and one FP16 assertion; historical readiness/clock evidence remains unresolved. Full suites
precede only strengthening an independent Windows-native query assertion;
production/shared sources are identical. All-target builds/C API 168/current
locked owning Assist archives/five production C++ checks pass all three.
RegisteredUnix544 passes macOS/Linux and is cfg-excluded Windows; native memory 4
passes Windows and is cfg-excluded elsewhere. macOS seven relevant CTests,
CLI-generated description-only manifest and protected CLI/MCP scans pass.
Container Linux evidence is distinct from physical native x86-64 proof.

Private saved-context/cleared-PEB-heap current owning-archive trace returns
Segment Heap NAME_NOT_FOUND at turn 4,462 and reaches NtQuerySystemInformation
class 62 at turn 11,206, service 0x36, PC 0x1800013a0, supplied 64 bytes; it remains
explicitly unsupported. Delta 6,744 is scheduler calls, not instructions. Four
ordinary native Windows programs still return STATUS_ACCESS_VIOLATION. Native
production Ldr/RTL heap/CRT, wider NT/POSIX and full application/package/IDA
matrices still block the overall goal; this group claims only its bounded scope.


### Native emulation basic information (2026-10-10)

NtQuerySystemInformation class 62 (SystemEmulationBasicInformation) now uses the
existing guest basic-information serializer/probe contract. Original native
ARM64/compatibility x86/x64 and separate x86 LAA oracles confirm class 0 equality
on build 29683, exact 44/64-byte lengths, x86 three-byte untouched padding,
4-byte native64 output alignment, ABI-specific fault/write order, one-shot
guards and output-then-ReturnLength aliases. Guest VM backing/address limits and
the virtual processor count govern returned values; no guest query reaches the
host kernel. For 64 MiB backing /4096-byte pages=16,384 pages; timer10,000*100 ns=1 ms.
Class 114 was a native comparison control for this group. It is implemented now.
64-bit callers get the 64-byte native basic record from `NtQuerySystemInformation`.
An x86 caller gets that record only from `NtWow64GetNativeSystemInformation`; its
ordinary query returns `STATUS_INVALID_INFO_CLASS`.
Assumptions, complete planes, complexity, sources/licenses, original result bytes
and exact source/gate hashes are in [emulation basic evidence](../../../../docs/specifications/windows/native-emulation-basic/README.md).

Independent replay verifies 196 reported queries plus four successful alias
baseline queries. Six portable cases fail before implementation and pass after;
one native Windows case executes actual installed host-ABI/x86 NTDLL leaves and
real return/stack cleanup. Full formatted-source library pass/fail/ignore/filter
is macOS 7,545/0/2/0, Linux 7,537/2/2/0, Windows 6,933/5/2/0; selections
7,547/7,541/6,940. Linux retains two known timer assertions and Windows four BZHI
plus one FP16 assertion; historical readiness/clock evidence remains unresolved.
No unrelated assertion/skip/lowerer changed. Complete C API 168/all-target builds/
locked owning Assist archives/five production C++ checks pass all hosts. Unix 544
passes macOS/Linux with Windows cfg-exclusion; native memory 4 passes Windows with
other-host cfg-exclusion. Owning macOS CLI/seven CTests (both manifest checks) and
protected CLI scan pass. Initial Linux rustup network refresh fails before tests;
selecting the installed verified pinned 1.95.0 toolchain reruns the complete gates.
Container translation remains distinct from physical native x86-64 proof.

Private current-owning-archive saved-context/cleared-PEB-heap Ldr diagnostic
returns class 62 success at 11,206 and reaches unsupported NtAllocateVirtualMemoryEx
service 0x78 PC 0x1800017c0 at 11,315: delta 109 scheduler calls, not instructions.
Four ordinary Windows apps remain AV; production Ldr/RTL heap/CRT and broader
NT/POSIX/native application/package/IDA goal remain incomplete. C API 1.11.0,
ABI/layout/options/defaults/schema/persistence/permissions/dependencies/packages,
metadata/discovery and ISA/lowerers are unchanged.


### Native extended private allocation (2026-10-10)

NtAllocateVirtualMemoryEx captures its seven arguments and guest extended
parameter records, preserving default allocation and implementing nonzero
address requirements through the existing guest VM allocator. Inclusive upper
bounds, 64 KiB base granularity, power-of-two alignment, bottom-up/top-down
selection, occupied/untracked mappings, x86 PE LAA limits and null-base implicit
COMMIT reservation have portable coverage. Full16*count-byte capture precedes
type validation. WoW64 captures all low-type1 pointed requirements first;
low-type1/3 conversion supplies aligned records, while unconverted arrays need
8-byte alignment. Invalid NUMA validation follows requirement capture and
process VM_OPERATION access, before allocation/protection. Native64 retains
sequential type/requirements capture. No guest allocation reaches a host native
allocation API. C API 1.11.0/layouts/defaults/options/schema/permissions/
dependencies/packages/ISA and ordinary allocator contracts are unchanged.

Independent replay verifies 1,356 original ARM64/compatibility x64/x86/x86 LAA
native observations, including aligned upper64-bit NUMA payloads, mixed capture
faults and handle/protection precedence. Twelve portable tests cover the final
adapter. Six original cases and the later conditional-alignment/mixed-capture
regressions fail before their respective corrections. The installed ARM64/x86
NTDLL entry case passes exact real RET cleanup and guest reserve/commit/data
assertions. Its initial x86 caller-stack/scratch overlap is corrected by restoring
the caller frame before each invocation; production policy is not changed by
that test correction. Failed compiler/transport/helper attempts are excluded.

Final macOS library pass/fail/ignore/filter is 7557/0/2/0, selection 7559, with
portable 12, C API 168, all-target compilation and Unix 544 passing. Final Linux
full library reports 7550/1/2/0, selection 7553, retaining the known remove/update
io_uring timer failure. The final Windows library reports 6946/5/2/0, selection
6953, retaining four BZHI and one FP16 assertion; allocation 13 and C API 168
pass. Windows all-target compilation/native memory 4 and final owning archive/five
C++ consumers pass. The final private continuation reproduces the three allocation
successes followed by unsupported NtOpenPartition at turn 12,660. Linux C API
168/all-target compilation and Unix 544 serial integration pass; final owning
Linux archives/five C++ consumers and macOS CLI/seven CTests/protected scan pass
at rootf7ff5347. Earlier matrices are retained by exact source phase; they do not
validate subsequent semantics. A parallel Linux integration stalls and its owned
container is stopped after process/wait evidence capture; the cause is unknown.
The final serial selection retains all fixtures and assertions. Linux container
translation is separate from physical native x86-64 proof. The evidence register
records full counts, primary sources/licenses, source/gate hashes, assumptions and
affected planes: [extended allocation
evidence](../../../../docs/specifications/windows/native-allocate-ex/README.md).

The earlier private owning-archive saved-context/cleared-PEB-heap Ldr diagnostic
returns allocation success at turns 11,315/11,397/11,542 for reservations of
33,558,528/4,295,098,368 bytes and an intervening 4,096-byte commit. It reaches
unsupported NtOpenPartition service 0x131 PC 0x180002350 at 12,660. Delta 1,345 is
scheduler calls, not instructions. The final owning-archive rerun reproduces that frontier with the identical
source. The diagnostic does not alter production startup. Four ordinary Windows
applications still return STATUS_ACCESS_VIOLATION. Production native Ldr/RTL
heap/CRT, wider NT/POSIX and the full application/package/IDA matrices remain
the overall goal's acceptance gates.

### Modern process-parameter extent (2026-10-11)

The process parameter header now reserves and zeroes the complete layout through
Windows 11 22H2 HeapMemoryTypeMask:708 bytes (0x2C4) for x86 and 1096 bytes
(0x448) for x64/ARM64. The previous 676/1040-byte extents ended before modern
optional fields. On the installed 29683 NTDLL, a load at parameters+0x420 copied
the following image-path string into HeapPartitionName. That malformed
descriptor caused the earlier NtOpenPartition request; it did not establish a
valid default partition dependency. Existing checked zeroed allocation now
keeps the entire tail zero and disjoint from pointed-to strings.

The independent pinned PHNT declarations and four suspended-child observations
confirm exact offsets and zero defaults. The new registered regression checks
all three guest architectures with two image names, arguments, environment and
current directory; the clean old-extent baseline fails, and the correction
passes on macOS/Linux/native Windows. Native aggregate Length/MaximumLength
values include additional storage. RAX places the header and all strings in one
block, and both lengths cover the whole block, because the installed RTL
relocates MaximumLength bytes.

Full library pass/fail/ignored/filtered counts are 7558/0/2/0 on macOS,
7551/1/2/0 on Linux and 6947/5/2/0 on Windows. Linux retains a multishot-timeout
assertion with cause unknown; Windows retains four BZHI and one FP16 failure.
C API 168 and all-target compilation pass on all three. Unix Windows-fixture544
passes on macOS/Linux; native Windows memory 4 passes. All five owning C++
consumers pass on every host; macOS CLI/seven CTests/protected scan also pass.
Storage interruptions, the corrupted Windows archive, failed cache recovery
and subsequent successful paired rebuild are retained separately.

The identical private saved-context/cleared-heap diagnostic no longer calls
NtOpenPartition. Its three allocations still succeed; it reaches unsupported
NtQuerySystemInformationEx service 0x16E, class 0x6B, PC 0x180002720 at turn 13286.
13286-12660=626 scheduler calls, not instructions. Four ordinary native startup
probes still return STATUS_ACCESS_VIOLATION. No production bootstrap, new
partition service, public C ABI, permission, default, persistence, dependency,
package or ISA change is claimed.

Primary sources/licenses, originals, exact source/artifact/gate hashes,
assumptions and quality gates are retained in
[process parameter evidence](../../../../docs/specifications/windows/native-process-parameters/README.md).

## Native processor-group query

The six-argument `NtQuerySystemInformationEx` now implements class 107 /
RelationGroup4 through admitted NTDLL services, with exact 76/80-byte
WoW64/native64 records. It always reports one group with one processor, count 1 and
mask 1, even when the guest has more virtual processors. The result can then
disagree with `GetSystemInfo` and the PEB; set `WindowsConfig::cpus` to 1 for a
consistent topology.
The four native profiles establish distinct alignment, span checks, partial
field conversion, alias publication, ReturnLength ordering and guard behavior;
all 1490 observations and their hashes are retained. Class 107 relationships 1 and 6
and classes 73 and 230 are now implemented too. Other classes/relationships stop
as unsupported, without host kernel forwarding.

Eleven portable regressions pass on macOS/Linux and, with the selected installed
leaf test, twelve pass on Windows. Final full library pass/fail/ignored/filtered
counts are 7569/0/2/0,7562/1/2/0 and 6959/5/2/0 respectively. C API 168, all-target
builds, affected integration and all five owning C++ consumers pass on each.
macOS CLI/seven CTests/protected scan also pass. Linux's retained timeout failure
passes in the isolated nine-test timeout run; Windows retains the four BZHI and
one FP16 failures. These are distinct limits, rather than all-suite success.

The byte-identical owning diagnostic now succeeds at the former group-query
stop 13286 and reaches class 197 of NtQuerySystemInformation at turn 33364:
33364-13286=20078 additional scheduler calls, not instructions. At that revision
ordinary native startup still returned STATUS_ACCESS_VIOLATION and full bootstrap
was incomplete.
Primary definitions, native originals, assumptions, replay and owning artifact
identity are in [processor-group evidence](../../../../docs/specifications/windows/native-processor-groups/README.md).

## Native hypervisor shared-page query

NtQuerySystemInformation class 197 now returns a pointer-width guest null for
the existing profile with no hypervisor timing-page mapping: 4 bytes on x86 and
8 bytes on x64/ARM64. All 902 native observations cover lengths, pointer probes,
aliases, partial boundaries, guards and upper-user-range precedence. Native64
probes the full declared output and ReturnLength before dispatch; WoW64 performs
its converted 4-byte store before ReturnLength and handles null output separately.
The selected wrapper reserves align_up(u64(length)+4,16) temporary bytes plus
16-byte heap linkage. Guest no-paging-file quota projects that backing with
4096-byte rounding, before nonnull destination probes, without caller-sized host
allocation or persistent VM mutation. Host failure threshold between captured
16 MiB success and approximately 2 GiB failure is unknown.

Final portable 11 and selected native Windows 12 targeted cases pass. Full
pass/fail/ignored/filtered counts are 7580/0/2/0 on macOS,7573/1/2/0 on Linux and
6971/5/2/0 on Windows. C API 168/all-target builds and affected integration pass
on each. Linux retains the multishot timeout failure, with its isolated nine
timeout tests passing; Windows retains four BZHI and one FP16 failure. All five
owning C++ consumers pass on each host, and macOS CLI/seven CTests/protected
scan pass. Native Windows paired archives pass complete member walks and the
fresh continuation uses the same owning build's feature-empty core artifact.

The identical private cleared-heap/saved-context diagnostic now succeeds at
class 197 turn 33364 and reaches unsupported NtQuerySystemInformation class 55
at 33566:202 additional scheduler calls, not instructions. At that revision
ordinary smoke, MSVCRT/UCRT streams and whoami still returned
STATUS_ACCESS_VIOLATION, and production bootstrap was incomplete. Production
startup now enters the installed loader. No public ABI, dependency, permission,
persistence, default or package change is introduced. Primary contracts, original native
observations, symbol identities, falsified initial expectation, source/artifact
hashes, assumptions and final gates are retained in
[hypervisor-page evidence](../../../../docs/specifications/windows/native-hypervisor-page/README.md).

## Native NUMA processor-map query

NtQuerySystemInformation class 55 reports node0/group0, HighestNodeNumber0 and
affinity mask 1, whatever the guest's virtual processor count is.
The full PHNT declarations
are 264/1032 bytes, but selected native query output is variable: lengths 4..23
write only HighestNodeNumber and report 4 bytes; lengths>=24 also write a16-byte
affinity at+8 and report 24 native bytes or 20 WoW64 bytes. Reserved at+4 and
unused entries remain intact. Selected WoW64 forwards the original output/length
with a private native ReturnLength, converts affinity in place and publishes
caller length only after success. The native tail beyond converted 20 bytes
survives. Both caller types enforce DWORD output alignment and full declared
write-span probes; caller ReturnLength is preprobed only on native64. Native64
upper output range rejection leaves a guard armed, while a crossing direct
ReturnLength consumes its first-page guard. ULONG_MAX output guards precede
later span faults without temporary capture allocation.

Four native profiles retain 1584 status/byte/alias/guard observations. Matching
Microsoft DLL/PDB symbols and the class 55 body independently establish in-place
mask folding and ReturnLength arithmetic. Eight portable tests and nine native
Windows targeted tests pass, the latter including ten actual installed leaves.
Full pass/fail/ignored/filtered counts are 7588/0/2/0 on macOS,7581/1/2/0 on Linux
and 6980/5/2/0 on Windows. C API 168/all-target builds and affected integration
pass on each. Linux retains the remove/update timeout assertion, with its nine
isolated timeout cases passing; Windows retains four BZHI and one FP16 failures.
Owning Linux five C++ consumers and macOS CLI/seven CTests/protected scan pass.
The first ULONG_MAX fixture's ReturnLength guard lay inside the huge output
span; adding an inaccessible gap corrects the observation expectation without
changing product code. No public ABI, default, permission, dependency, persistence,
ISA or package change is introduced. Source hashes, primary declarations,
original captures, symbol identity, assumptions and recorded gates are retained
in [NUMA-map evidence](../../../../docs/specifications/windows/native-numa-map/README.md).


Fresh native Windows owning five C++ consumers and paired Assist/core archive
walks also pass; the continuation uses the owning feature-empty core artifact.
The byte-identical private loader diagnostic succeeds at class 55 turn 33566 and
reaches unsupported class107/relationship6 at 40500:6934 additional scheduler
calls, not instructions. Four ordinary programs retain STATUS_ACCESS_VIOLATION.
A separate observer leaves production startup/PEB/context unchanged and records
the first exception at 1459, NTDLL PC 0x180026528: the 0x10000 HLE heap handle leads
to X8=0x80006 and a failing read at 0x8000E. Terminal 1500 is 0xC0000005. At that
revision the source published the HLE heap in PEB.ProcessHeap and used a synthetic
RtlUserThreadStart. The next section describes the change that replaced both.
The exact internal NTDLL routine name is unknown. The evidence checker verifies
the final 22 gates, exact retained failures, paired continuation and first fault.


## Installed loader startup and private HLE ownership

Native construction now keeps public PEB.ProcessHeap, PEB.Ldr and initial
TEB.ThreadLocalStoragePointer zero, while retaining the host's private HLE
allocator/module lists for mapping and process parameters. It resolves selected
installed LdrInitializeThunk/RtlUserThreadStart and enters the former with saved
architecture CONTEXT and NTDLL base. The saved main parameter is PEB; secondary
parameters and full register/FPU state are preserved. Checked bounded stack
scratch sits below saved application SP and above the loader call frame; no new
VM scratch allocation is required. Context/frame placement is O(1) for fixed ABI
sizes, with existing export lookup cost on first resolution.

Native thread attachment occurs only at the exact resumed RtlUserThreadStart PC,
releasing the existing initial-process scheduling gate without host DLL/TLS
notifications. Built-in startup remains unchanged. Native exit uses installed
RTL/NtTerminate routes. Alertable NtContinue now applies the checked replacement
context before testing guest alerts or delivering queued APCs; see the owned
continuation section below.

Six independent suspended-child initial PEB/context/TEB captures cover ARM64,
x64 compatibility and WoW64. ARM64/WoW64 child-only loader breakpoints confirm
CONTEXT/NTDLL-base arguments and successful teardown. x64 compatibility's live
callable-export capture fails; physical pure x64 entry/stack proof is unknown.
Compatibility live entry thunks differ from selected on-disk exports. The pure
x64 saved SP-8 return slot is a retained callable-ABI inference. Matching ARM64
PE/PDB/unwind metadata identifies the previous heap fault as
RtlpAllocateNTHeapInternal+0xD8, RVA 0x26450..0x267B0 (exclusive end, 864 bytes).

Eight portable and nine Windows startup tests pass, including installed
ARM64/WoW64 cold construction. Two observed baseline reversals fail at the old
nonzero private LDR/TLS pointer. Full macOS 7596/0/2 and Linux 7590/0/2
pass/fail/ignored; Windows 6989/5/2 retains four BZHI and one FP16 lowering failure.
C API 168, all-target builds and affected integrations 544/544/4 pass with explicit
cfg exclusions. All five owning C++ consumers pass on all three hosts; macOS
CLI/MCP rebuild, seven CTests and two protected-text scans pass. These are separate
from native IDA/Qt/package execution.

Fresh owning Windows Assist/core archives have complete 4673/260-member walks,
eight matching compiled source hashes and a feature-empty core. Four ordinary
programs (smoke, MSVCRT/UCRT streams, whoami) now reach explicit class 107
relationship 6 internal failure instead of the previous access violation. The
byte-identical unmodified observer begins with ProcessHeap0, records no exception
and reaches that stop at 40500; before it faults at 1459 and exits 0xC0000005 at 1500.
40500-1500=39000 additional scheduler calls, not instructions. C API reason 5 with
exit_code0 is internal failure, not successful guest completion. The tested
installed console programs now complete. NT services for arbitrary programs and
native-platform/package coverage remain incomplete.
No public ABI/default/dependency/persistence/schema or
package change is introduced. Source/capture/archive provenance, 21 recorded gates,
reconciled assumptions and positive/negative replay are in
[bootstrap evidence](../../../../docs/specifications/windows/native-bootstrap/README.md).

## NUMA node and extended node query (2026-10-11)

NtQuerySystemInformationEx class 107 now admits RelationNumaNode1 and
RelationNumaNodeEx6 for modeled node0/group0/CPU0, alongside RelationGroup4.
Both return Relationship 1, NodeNumber0, GroupCount1, active mask1/group0 and
zero reserved fields. Required size is 48 B native64 or 44 B WoW64:
header 8 + node prefix 24 + affinity(pointer-width+8). No host topology or kernel
query is forwarded. Existing six-argument transports and explicit unsupported
class/relationship stops remain. Construction uses fixed O(1) scratch/time;
declared-span probes retain the owning page-walk behavior.

The installed x86 NTDLL service `NtWow64GetCurrentProcessorNumber` takes no
arguments. On Windows ARM64 build 29708 it returned 0 and 1 when the caller was
pinned to those CPUs, matching the Win32 processor queries and preserving last
error. The emulated entry always returns 0, whatever virtual processor the thread
runs on, and does not change last error.

Native64 retains DWORD alignment, whole-output probing and direct ReturnLength
preprobe. WoW64 publishes node DWORD, reserved SIMD16/WORD, count WORD, zero
affinity QWORD/DWORD, group WORD, folded-mask DWORD, header 8, then length 4.
Faulting field stores leave their partial prefix untouched; completed prior
stores persist. Bytes 44..48 remain untouched. Input capture precedes aliasing
output/length publication; null optional ReturnLength, misaligned pointers,
short input/output, ULONG_MAX, page boundaries and one-shot guards match the
selected installed-build observations. Matching WoW64 DLL/PDB (RSDS/DBI age1
versus information age3) and named converter RVA 0x99C8/body0x9CA8 establish
this order without redistributing the proprietary DLL/PDB.

Four native producer profiles retain 1402 original observations; independent
status/byte/fault replay checks 1346 relevant rows, while 56 unimplemented
class/relationship matrix rows remain explicitly shape/hash-only evidence.
Twelve portable tests pass on all hosts; a thirteenth native Windows test
executes installed ARM64/WoW64 leaves and exact caller cleanup. Full
macOS 7608/0/2, Linux 7601/1/2 and Windows 7001/6/2 pass/fail/ignored are recorded.
Linux's multishot-timeout and Windows's thread-clock tests pass separately in
isolation, preserving their full-run failures of unknown cause. The five
existing Windows BZHI/FP16 lowering failures remain. C API 168, all-target
builds and integration 544/544/4 pass with exact cfg exclusions. Five owning
C++ consumers pass per host; macOS CLI/MCP, seven CTests and two protected-text
scans pass. These are not package/IDA/Qt native proof.

Fresh native Assist/core archives pass 4673/260-member walks, four owned plus
eight byte-identical startup source checks, and empty-core-feature selection.
The byte-identical ordinary observer receives length mismatch at 40500, its
48-byte NUMA retry succeeds at 41325, and it stops at NtCreateIoCompletion0xB2
at 42051:1551 additional scheduler calls, not instructions. All four owning
ordinary programs report reason5/exit_code0/internal failure at that next
service, with no claim of successful process completion. At that capture,
alertable NtContinue, I/O completion, wider NT services and full
application/package/IDA validation remained outstanding. Physical pure x64 Windows proof and native x86-64 Linux
proof remain distinct from ARM64 compatibility/container translation.

Primary captures, producer/machine identities, A1-A3 reconciled assumption
register, full plane map, 23 recorded gates, strict manifest/negative replay
and exact ordinary observer pairing are in
[NUMA-node evidence](../../../../docs/specifications/windows/native-numa-node/README.md).

## Native I/O completion construction (2026-10-11)

NtCreateIoCompletion now constructs a real reference-counted guest IoCompletion
object with empty queue, measured access/inheritance and effective unsigned
concurrency. Zero is stored as a concurrency of 1, whatever the guest's virtual
processor count is; every nonzero ULONG is retained.
Constructor and close do not forward a host completion port or imply
packet/dequeue/file-association/runnable-thread scheduling support. The observed
port flag mask 0x1EE2 rejects OBJ_PERMANENT, unlike event mask 0x1EF2. Shared event
capture/access/publication helpers retain event behavior and diagnostics.

Native64 probes its full8 B byte-aligned output before aligned 48 B attributes;
WoW64 converts unaligned 24 B attributes before its 4 B output probe. Bad Length
leaves output untouched; WoW64 kernel validation failures copy zero only after
successful conversion/probing. Capture precedes output/attribute aliases, guard
consumption follows measured order, and failures/final close preserve counts.
Non-null name/security/QoS and ACCESS_SYSTEM_SECURITY remain explicit policy
boundaries rather than guest authority inferred from the SYSTEM oracle.

Four 303-row constructor and four 21-row RootDirectory captures retain 1296 original
observations; 1184 exact replay rows and 112 explicit policy/privilege exclusions
are checked. Five portable tests pass on all hosts; Windows's sixth executes
installed ARM64/WoW64 creation/close leaves and x86RET16 cleanup. Event regressions
pass. Full macOS 7613/0/2, Linux 7606/1/2 and Windows 7008/5/2 pass/fail/ignored remain
separate from selected gates: Linux's multishot-timeout fails with two expiry
records rather than one but passes alone; cause unknown. Windows retains four
BZHI/one FP16 lowering failures. C API 168, all-targets and integrations 544/544/4
pass; a concurrent Windows clean/doctest collision is recorded and recovered
through separate test/owning targets. Five owning C++ consumers pass per host,
with current-root macOS CLI/MCP, seven CTests and protected-text scans passing.

Fresh native archives pass 4673/260-member walks, 18 source hashes and empty core
feature selection. The identical 10,919 B observer now gets NTSTATUS0 at 42051 for
NtCreateIoCompletion0xB2/PC0x180001B60 and stops at 42076 for NtCreateWorkerFactory
0xD5/PC0x180001D90:25 additional scheduler calls, not instructions. All four
ordinary programs still report reason5/exit_code0/internal failure. Worker-factory
threadpool semantics, wider NT/security/I/O/APC behavior and successful full
applications remain full-goal requirements. The strict manifest, 25 gates,
primary/producer/source/archive provenance, assumptions, scope and positive/four
negative validations are in
[I/O completion evidence](../../../../docs/specifications/windows/native-io-completion-create/README.md).

## Native worker-factory construction (2026-10-12)

NtCreateWorkerFactory now constructs a real TpWorkerFactory with transactional
completion-port/process dependency ownership, measured ten-argument transports,
native/WoW64 capture/probe/handle/access/alias/guard order and final-close release.
ULONG maximum 0 is retained; raw entry/parameter/nonzero stack values are stored;
zero stack defaults 65536 B/4096 B are independent of actual PE stack defaults.
Four-profile captures plus changed-stack probes retain 3622 observations, with
1868 exact basic/order replays and 112 explicit nested-policy/privilege exclusions.
Portable 5/5 and native 6 constructor gates pass; full 7618/0/2,7611/1/2,7014/5/2
pass/fail/ignored preserve the existing Linux timeout and Windows lowering failures.
C API 168, all-target builds, integrations 544/544/4 and five owning consumers per
host pass; macOS CLI/MCP, seven CTests and protected-text scans pass. Native 4673/260
archive member walks bind 22 source hashes and empty core features. The identical
observer succeeds at 42076 and stops at NtCreateTimer2 at 42165,89 more scheduler
calls. Four ordinary programs still report internal failure, not guest exit.
Activation/waits/packets/security/APC and successful full applications remain
full-goal requirements; provenance, assumptions, metadata correction and limits:
[worker-factory evidence](../../../../docs/specifications/windows/native-worker-factory-create/README.md).

Timer2 construction, native ID/alias order, dormant IRTimer and measured limits:
[Timer2 evidence](../../../../docs/specifications/windows/native-timer2-create/README.md).

Native symbolic-link open/query (2026-10-13) now uses captured KnownDllPath
targets and grants with guest-owned immutable identity and handle lifetimes.
Native64/WoW64 input, output, guard, alias, optional terminator and descriptor
copy ordering replay 131,944 independent native rows on all three hosts.
Seventeen portable focused tests and 18 Windows tests pass, including installed
ARM64/x86 NTDLL and RET 12/16 B caller-stack cleanup. This supplies selected NT
link services; complete ordinary installed-library execution and guest exit
remain separate acceptance criteria. Exact provenance, assumptions, scope and
validation limits:
[symbolic-link evidence](../../../../docs/specifications/windows/native-symbolic-link-open/README.md).


## Native absent image-extension query (2026-10-13)

NtQueryVirtualMemory class 14 now describes complete guest PE images without
kernel CFG/SCP extension owners, consistent with class-6 ImageExtensionPresent=0.
Native64 preserves valid type/flags, writes zero RVA/size, then optional 24 B
ReturnLength. WoW64 rejects the unavailable conversion after its existing optional
4 B ReturnLength preprobe. Whole SIZE_T write probes, overflow/user-range guard
suppression, pointer/handle/rights/flags/type order and aliases follow the actual
build 29683 captures; no guest input is forwarded to a native host query.

Thirteen actual producers bind 83,088 mature native observations: 80,568 exact
portable replays plus 2,520 explicit native present-SCP controls. Two complete
fresh ARM64 original-entry/true-LR cases restore the exact native handle set.
Five portable tests and the sixth installed ARM64/WoW64 leaf test pass. Full
suite outcomes are recorded in the evidence table: macOS and Linux pass, while
Windows retains the exact four BZHI/one FP16 baseline failures. C API (168 tests),
all-target builds, integrations and five owning C++ consumers per host pass; macOS CLI/MCP,
seven selected CTests and protected-text scans pass in scoped frozen embeddings.
Native archives pass 4673/260-member walks, 92 actual source hashes and empty
core features. The unchanged 11,177 B observer advances 97,257->114,140:
114,140-97,257=16,883 scheduler calls. Three ordinary programs now stop at
NtSetInformationProcess class 112/service 0x1C/PC 0x1800011D0; installed whoami.exe
stops at NtTraceEvent 0x5E/PC 0x180001620. All four retain reason 5/internal failure;
exit_code0 is not a proved guest exit. Full same-host process support remains
an active incomplete goal. Kernel extension ownership, broader native builds,
physical x64 kernel and whole current-root plugin/GUI/package validation remain
explicit limits. The independent partition/provenance checker and all 17 controlled
falsifications pass; reconciled assumptions, complete plane map and evidence are
in [image-extension evidence](../../../../docs/specifications/windows/native-image-extension/README.md).

## Native scheduler shared-data constructor (2026-10-13)

NtSetInformationProcess class 112 returns a guest-owned SchedulerSharedData
handle with grant 1/flags 0 for the current process. Native64 validates nonzero
output alignment/range, exact 8 B length, handle/type/SET_INFORMATION rights,
then probes before birth. WoW64 uses exact 4 B length and kernel birth before
caller copy; copy faults preserve the unreturned live process-owned handle.
Writable reached guards consume once; read-only guards deny without consumption.
Input bytes are ignored; final alias close/drain release resource identity.
Slot/data operations and other process owners remain explicit unsupported
boundaries; no guest requests reach host NT. Actual build 29683 setter evidence
resolves PHNT's query-only comment without modifying the primary snapshot.

All 16016 native constructor rows and 204 births replay; two complete fresh
original-entry/true-LR cases restore native ownership. Two portable and three
Windows focused tests pass, including installed ARM64/WoW64 ABI cleanup.
Full macOS 7737/0/2, Linux 7731/0/2 and Windows 7148/5/2 outcomes retain the exact
four BZHI/one FP16 Windows baseline failures. Scoped owning archives/consumers
and actual 95 source hashes pass; native core features remain empty.
The unchanged 11177 B observer advances114140->115067 (+927 scheduler calls).
Three ordinary programs reach NtSetInformationThread class 57/service 0xD;
whoami.exe retains NtTraceEvent 0x5E. All four stop before a proved guest exit.
Physical x64-kernel, other builds and whole current-root plugin/GUI/package
claims remain unknown or excluded. Assumptions, 21 controlled falsifications,
complete plane map and exact evidence are in
[scheduler-data evidence](../../../../docs/specifications/windows/native-scheduler-shared-data/README.md).

## Native scheduler shared-data thread slot (2026-10-13)

The constructor-only frontier is superseded by NtSetInformationThread class 57.
Captured native24B/WoW12B records use Action/owner/slot at offsets 0/8/16 and 0/4/8.
Native64 full writable probing precedes exact length; WoW64 length/read/kernel
operation precede the unconditional converted caller copy. Hidden bindings
survive copy faults. Thread grant 0x20 and owner grant 0x1 are required; free 1
ignores owner/slot fields; assignment 0 validates the owner before refusing an
already bound/noncurrent thread. Other actions retain measured NOT_SUPPORTED.

Owners reserve8192B MEM_MAPPED RW; initial commitment4096B grows to8192B for the
second 64 slots. Each slot is64B; active capacity 128, exhaustionC000009A.
Free preserves bytes and assignment zeroes64B. A binding pins its owner after
final handle close. Thread exit and even partially consumed table drains queue
and reclaim all views. Allocation identity prevents ABA clearing/retirement.
Explicit native unmap preserves a stale cached returned address without
recreating the mapping. No guest input reaches host NT; no TEB offset is
fabricated. Installed NTDLL owns its reached TEB store.

The corpus binds 26 actual native producers, 39488 independent replay rows,
two complete original-entry/SVC13/true-LR first calls, two cold 8-call sequences,
whole-page snapshots, four-profile lifetime/pool/capacity/remote/unmap controls,
and 25 rehashed controlled falsifications. Runtime/owning gates and ordinary
observer evidence are recorded after the final source freeze in
[thread-slot evidence](../../../../docs/specifications/windows/native-scheduler-thread-slot/README.md).
Physical x64-kernel/other builds, continuing kernel counter updates and whole
current-root plugin/GUI/package validation remain explicit unknowns/exclusions.
Full ordinary process exits remain unproven; the engineering validation record
owns exact counts, baseline Windows failures, artifacts and the new frontier.

## Absent thread-token opening (2026-10-13)

`NtOpenThreadToken` validates current/local/ended thread handle/type and either
query grant 0x40/0x800; the current no-attachment personality returns
STATUS_NO_TOKEN0xC000007C, mapped to ERROR_NO_TOKEN1008. Invalid/type/access
failures retain native precedence. Token objects/attachments and positive ACL
semantics remain explicit unsupported boundaries; class 5 attachment refusal is
tested. No guest request reaches host NT and no token handle is fabricated.

Native64 failure leaves output untouched. WoW64 null skips caller copy;
nonnull writes zero4B even on kernel failure, with copy faults overriding status.
Writable guards consume once; readonly guards remain armed; cross-page faults
preserve caller bytes. Shared write_guard_result preserves the constructor's
existing policy; slot setters keep their distinct measured regular guard policy.
All four ABI arguments are decoded; absent tokens never reach DesiredAccess or
OpenAsSelf ACL evaluation. Original installed WoW64 RET16 cleanup is tested.

The corpus binds 13 actual producer source/executable/stdout identities, 26352
full native mature rows (6192 absent replays),80 absent signed/zero-extended
pseudo replays, 96 boundary rows, two complete fresh original-SVC36/true-LR
cases and 33 rehashed controlled rejections. Native positive/anonymous/token
level contrasts are retained to falsify unconditional NO_TOKEN support claims.
Exact full gates, scoped owning 108-source/2-helper/9-consumer identities,
archives, assumptions, plane maps and the unchanged ordinary observer live in
[thread-token evidence](../../../../docs/specifications/windows/native-thread-token-open/README.md).
Other kernel/DLL builds/physical x64 and whole current-root/plugin/GUI/package
validation remain unknown/excluded. Full ordinary guest exits remain unproven.

### Installed image-section opening (2026-10-13)

`NtOpenSection` now retains guest-owned typed image-section identity, captured
authorization/case/metadata and measured native/WoW64 publication. Portable tests
replay 22584 open and 71040 duplication rows; final installed, platform, owning and
ordinary evidence is separate in
[section-open evidence](../../../../docs/specifications/windows/native-section-open/README.md).
`NtQuerySection` and `NtMapViewOfSection` are implemented now; the next section
describes the mapping. Without installed libraries, `NtOpenSection` can open the
[`\KnownDlls` images of built-in
DLLs](../../../../docs/architecture/user-mode/windows-services.md#built-in-module-and-object-services).

### Selected image-section mapping (2026-10-14)

`NtMapViewOfSection` maps pinned installed image bytes into private guest frames.
[The mapping contract](../../../../docs/architecture/user-mode/selected-image-section-mapping.md)
and [native evidence](../../../../docs/specifications/windows/native-section-map/README.md)
record acquisition, projection, relocation, ABI, faults, lifetime and validation.
Full ordinary Windows process completion remains unproved.

### ARM64 view of the installed CLR shim

On Windows 11 ARM64 build 29708, the System32 `mscoree.dll` file reports
AMD64. A native `LoadLibraryExW` control and a default kernel view of a
private `SEC_IMAGE` section from that file both report ARM64. An explicit
AMD64 section view retains the file's AMD64 header. All three mapped views
span `0xd0000` bytes. The ARM64 entry RVA is `0xa630` and the AMD64 entry
RVA is `0x27a0`.

For the ARM64/AMD64 machine pair on an ARM64 host, a missing named section
now permits the existing private section path for the retained installed
DLL. The guest loader uses the kernel's architecture view with the file's
original identity and verifies the projected PE geometry. An incompatible
view or a failure to capture one still stops image admission.

### Native performance-counter query (2026-10-14)

Counter/frequency stores, host clock reuse, shared-data units and native/public
helper parity are recorded in
[the counter evidence](../../../../docs/specifications/windows/native-performance-counter/README.md).
The original observer exhausts1Mturns; a budget-only3Mderivative reaches
process-information class 35. Full ordinary Windows completion remains unproved.

### Compact process TLS replacement (2026-10-14)

`NtSetInformationProcess` class 35 now implements captured slot/vector replacement,
startup sentinel handling, caller stores, WoW64 conversion and partial failures.
[TLS evidence](../../../../docs/specifications/windows/native-process-tls/README.md)
records 1040 native controls and separate platform/embedding results. The unchanged
3M observer reaches `NtApphelpCacheControl`; ordinary guest exits remain unproved.

## Installed compatibility-cache lookup

`NtApphelpCacheControl` operation 6 queries a bounded immutable snapshot.
On AMD64 Windows Server 2022 and 2025 and Windows 11 ARM64 build 26200,
runtime selection for native and x86 guests reads candidate names from
`sysmain.sdb` and up to eight timestamp-named updates beneath the installed
Windows `AppPatch` directory.
It uses the host's read-only operation 6 to capture flags for those names
before guest execution. Guest requests use the resulting table. The base file
and the update set each have a 64 MiB byte budget. The merged set is limited to
65,536 names and 4 MiB of UTF-16 name bytes. Other installed host profiles use
the base catalog.

The native Server comparisons covered 132 names on build 20348 and 136 names
on build 26100. For 44 names on each release, the running kernel returned zero
while the catalogs recorded one of `0x2`, `0x4`, `0x80` or `0x100`. The result
was identical for the build 26100 AMD64 and WoW64 callers. On Windows 11 ARM64,
all 137 results matched the timestamped update and two differed from the base
file for both ARM64 and WoW64 x86 callers. The [native comparison jobs](https://github.com/HexRaysSA/rax/actions/runs/45142929852)
record the build identities, catalog hashes and result distributions. The
[WoW64 comparison](https://github.com/HexRaysSA/rax/actions/runs/45147637078)
independently checks the x86 view on ARM64.

Counted UTF-16 names, packet capture, alignment, guards, aliases and WoW64
copyback follow the [guest operation contract](../../../../docs/specifications/windows/native-apphelp-cache/README.md).
Custom catalogs and native AppCompat operations beyond operation 6 remain
outside this name snapshot.

Operation 11 resolves the installed executable's actual AppHelp policy on
native ARM64 Windows build 29708. The live retained file and requested basename
must identify the same read-only System32 executable. The host query uses
mask `0x1f`, flags `0x10`, `0x14`, `0x30` or `0x34` and 4096 bytes of output
capacity. The [measured replies](../../../../docs/specifications/windows/native-apphelp-cache/executable-process-29708-arm64.md)
include a 64-byte stock response and a 520-byte response tied to the built-in
compatibility database. Other supported architectures retain their captured
profiles. A null handle in the measured live-file form returns
`STATUS_INVALID_HANDLE` while preserving the guest buffer and capacity.

## Selected installed CSR data section

`NtOpenSection` and `NtMapViewOfSection` retain captured data-section grants,
opaque committed bytes, reserved runs and independent view lifetime. The
[contract and native
controls](../../../../docs/specifications/windows/native-shared-section/README.md)
record 532 native controls, startup allocation flags, platform evidence and
remaining frontiers. The tested installed console programs complete. Completion of
arbitrary Windows programs is not established.

### Unnamed pagefile-section construction (2026-10-15)

`NtCreateSection` now creates a real process-owned, page-rounded anonymous
backing object for supported unnamed pagefile sections. All seven original
arguments use the existing ARM64/x64/x86 service transport. WoW64 attribute
conversion, early allocation/protection validation, output and 8-byte maximum
capture, deferred validation and error-handle copyback retain the independently
measured order. `PAGE=0` has a different validation stage from other invalid page
values. No guest argument is forwarded to a host NT creation call.

Native controls cover 10,920 creations across ARM64, x64, x86 and x86-LAA on
ARM64 Windows build 29683: 5,544 priority controls and 5,376 protection/allocation
cross controls, with 1,516 explicitly closed section handles. The original
owned debug child supplies an unchanged seven-argument 65,536-byte read/write
SEC_COMMIT call and naturally exits 41. The replay compares 10,876 native statuses,
output/max-size bytes, available section metadata and grants; 44 captured cases
require explicit unsupported results for separately unimplemented modes.
NOCACHE takes precedence over WRITECOMBINE, and WC alone rejects executable
sections after maximum-size capture. Source, producer PE machine/LAA and stdout
identities are retained with the corpus.

Backing size is bounded at 67,108,864 bytes(64MiB), and positive maxima round up to
4,096-byte pages without changing the caller's input. Same-process duplication
retains the backing until the last handle closes; failed or unsupported calls
publish no object. File-backed sections, guest mapping, NtQuerySection and
[named sections](#named-guest-pagefile-sections) with an optional explicit DACL
are implemented now. Permanent, large-page, based, 64K-page and no-change modes
and pagefile backing above 64 MiB are unsupported. Constructor completion is
not ordinary process completion. See the native-section-create corpus for the
assumption register, scope maps, primary reference and validation records.

### Native secure-port argument capture

`NtSecureConnectPort` now captures the original nine arguments and resolves
missing endpoints through the selected immutable NT namespace. No caller
handle, pointer or message reaches a host port. The build 29683 native corpus
contains 396 independently inspected observations from eight actual producers:
ARM64, x64, x86 and x86 large-address-aware on an ARM64 Windows kernel. It
distinguishes returned NTSTATUS from caller SEH and retains all input/output
bytes. All 396 caller-exception fields are zero; all per-call handle counts
are unchanged, and twelve owned handles are explicitly closed.

The WoW64 adapter stores a zero 32-bit output handle after a reached native
failure; early wrapper capture faults leave that buffer unchanged. Missing
port lookup precedes section-handle, view-offset and view-size validation.
Client-view lengths 48 bytes and, for WoW64, 24 bytes are captured separately;
the measured missing-port remote-view input is 24 bytes. Caller data is probed
in fixed 4096-byte chunks with a 1048576-byte transient bound. Larger requests
remain explicit unsupported boundaries and publish no output.

Captured endpoint presence does not authorize success. `NtSecureConnectPort`
connects to the matched CSR startup port through a guest server, as
[a later section](#owned-lpc-views-and-selected-csr-connection-2026-10-15)
describes. Other existing ports and unselected namespace branches are
unsupported. This group did not advance the original CSR startup frontier or
establish an ordinary Windows guest exit.
See `docs/specifications/windows/native-secure-connect-capture` for producer
identities, complete native captures, assumptions and validation records.

Read-only controls additionally require writable client/remote views and
nonempty information buffers on native and WoW64 paths. The information-length
counter is read without a writability probe on a missing endpoint. WoW64
view/data write faults occur after wrapper capture and still zero its output
handle; early read-capture faults leave it unchanged.

### Installed CRYPTUI side-by-side activation

On native ARM64 Windows build 29708, the session 1 installed-library
runtime captures the activation context for resource 2 of the installed
System32 CRYPTUI.dll. It calls [CreateActCtxW][create-act-ctx] on the fixed
system image while constructing the runtime and retains an immutable copy.
The measured handle layout is specific to this Windows profile.

The typed CSR peer accepts the corresponding request only when the live
guest image and manifest bytes match that selection. It writes the reply
and maps a guest-owned, read-only view. Both native Windows and the guest
sent a 568-byte request with the 748-byte manifest on this profile. Guest
request data stays in the guest address spaces. Other side-by-side
requests require separate measurements.

Installed ARM64 certutil requests this context while loading its DLLs.

[create-act-ctx]: https://learn.microsoft.com/windows/win32/api/winbase/nf-winbase-createactctxw

### Installed Compression registry selection

Cabinet.dll opens `HKLM\SYSTEM\CurrentControlSet\Control\Compression`
during certutil startup. On ARM64 Windows build 29708, the native call
returned `STATUS_OBJECT_NAME_NOT_FOUND` and startup continued. The parent
key existed, while the selected child was absent in the default, 64-bit and
32-bit views.

The installed runtime captures this fixed subtree with the same bounded,
read-only loader as other selected system keys. Confirmed root absence
becomes a missing key in the guest snapshot. A present tree retains its
captured values, and neighboring unselected keys stay outside this scope.

### Installed LDAP client registry selection

The installed LDAP client reads `HKLM\SYSTEM\CurrentControlSet\Services\LDAP`
from certutil's library initialization through a relative `NtOpenKeyEx`
against the MACHINE hive. The measured ARM64 Windows build 29708 has two
DWORD values for integrity and confidentiality. The five other queried
settings and the `certutil.exe` child are absent in the default, explicit
64-bit and explicit 32-bit views.

The selected runtime acquires the fixed LDAP subtree with the bounded,
read-only system registry loader. Each guest sees the selection-time values
and children. A missing optional value or image child follows the same
registry status path as a request in any other complete captured subtree.
See the [ordinary-user native measurements](../../../../docs/specifications/windows/native-registry-ldap/observed-29708.json).

### Registered window messages and clipboard formats

The installed USER32 window-message and clipboard-format wrappers both call
`NtUserRegisterWindowMessage` with a counted UTF-16 descriptor. The guest
retains a case-insensitive atom table for the root and its emulated descendants.
IDs are allocated from `0xC000` through `0xFFFF` and retained for the life of
the emulated session. Other sessions have independent tables. Registration
neither sends clipboard contents nor creates a host message or clipboard atom.

The ARM64 build 29708 control accepts names up to 255 UTF-16 units. An
explicit `#` followed only by decimal digits returns the integer atom when
its value lies in `1..=0xBFFF`. Empty strings and malformed descriptors
return zero with the measured last-error behavior. The selected GUI thread
setup still precedes a cold registration. The callback and table use only
guest memory. [RegisterWindowMessageW][register-window-message]

Selected ARM64 build 29708 WoW64 inputs admit the 32-bit WIN32U registration
leaf after USER initializes the native thread companion. The leaf reads a
32-bit counted descriptor and uses the same guest atom table. Malformed input
returns zero and sets Win32 last error to 87 while preserving the x86 TEB's
NT status. An empty string with a readable buffer preserves both fields.

[register-window-message]: https://learn.microsoft.com/windows/win32/api/winuser/nf-winuser-registerwindowmessagew

### Selected desktop settings

The installed GUI helper captures wheel scroll lines, mouse hover time,
nonclient metrics, and high-contrast settings from fixed native GET calls.
The emulated Win32u service copies those settings into guest memory after
GUI thread conversion. Guest selectors and pointers stay inside the emulator.

On Windows ARM64 build 29708, scalar settings occupy four bytes. Nonclient
metrics require a writable 500-byte extent and preserve the caller's four-byte
`cbSize`. High contrast writes the flags and a separate 256-byte UTF-16
scheme buffer, preserving the caller's pointer and descriptor size.
The selected outputs are read-only settings for the emulated session.
[SystemParametersInfoW][system-parameters-info]

[system-parameters-info]: https://learn.microsoft.com/windows/win32/api/winuser/nf-winuser-systemparametersinfow

### Secure-port capture validation (2026-10-15)

NtSecureConnectPort captures the original nine arguments and selected namespace
failure behavior without host IPC. The 396 native controls from eight actual
producers cover capture order, readonly views/data, SID validation and WoW64
copyback; twelve handles close explicitly and no caller SEH occurs. Selected
present endpoints remain unsupported in this group, with no successful guest
port or ordinary Windows exit.

Corrected-source library pass/fail/ignored counts are macOS 7814/0/2, Linux
7808/0/2 and Windows 7235/5/2. Windows retains the same four BZHI and one FP16
lowerer failures. All three hosts pass 168 C API tests, all-target compilation
and focused tests (6 on Unix, 7 on Windows); both Unix hosts pass 544 Windows
integration cases and Windows executes 4 native memory integration tests.
Scoped owning builds pass all 7 macOS CTests and both protected scans, and all 5
C++ consumers on Linux/Windows. Complete archive walks bind 274 selected RAX
inputs per host with empty core features, using frozen older Assist exports.

The initial macOS timer mismatch and native printf 30 s C API timeout remain
retained. Three unchanged timer reruns and a complete same-binary library
rerun pass; the canonical C API rerun passes with unchanged limits/assertions.
Earlier nativeTrue 30 s failures and its 42.245449 s diagnostic continuation remain
separate evidence. Other kernels and whole-current-root/plugin/GUI/package
validation are unverified; the full process-userland objective remains active.

[Checked raw evidence](../../../../docs/specifications/windows/native-secure-connect-capture/validation/README.md).


## Owned LPC views and selected CSR connection (2026-10-15)

The Windows VM now maps real SharedObject pagefile aliases and accounts each
retained object page once across local aliases. Typed LPC endpoint views retire
on the final local handle, independently of internal object references; section
handle close and duplicate port handles preserve the appropriate views. An
allocation-generation token prevents stale close cleanup from freeing explicit
unmap replacements. Thirty private native LPC cases across ARM64, x64, x86 and
large-address-aware x86 profiles establish the bounded local-view behavior;
compatibility execution on an ARM64 kernel is not physical x64 kernel evidence.

A matched immutable CSR metadata selection admits the measured ARM64 Windows
build29683/session0 startup packet. A separate modeled server VM owns its peer
view over the same pagefile backing and maps the selected readonly CSR section.
The connection has real typed endpoints, validated nonoverlapping outputs,
bounded resource leases and rollback. Guest pointers and requests never enter
host IPC. Unmeasured ABI, session, build, SID/QoS, packet, protection or readonly
length-output forms remain explicit unsupported frontiers. Native remote CSRSS
endpoint close timing and general CSR messaging remain unknown.

The three-host epoch 3 validation is recorded under
`docs/specifications/windows/native-csr-connect-model/validation/`. Canonical
Rust 1.95.0 library results are macOS 7825/0/2, Linux 7819/0/2 and Windows 7247/5/2
(passed/failed/ignored); the five Windows failures are the same unrelated native
lowerer failures retained in the preceding capture group. C API 168 passes on
each host; CSR focus 10 Unix/12Windows, LPCfocus7each, all-target checks and scoped
Assist consumers pass. The native Windows success test executes installed
ARM64 NtCreateSection/NtSecureConnectPort/NtClose with matching host metadata.
No code, assertions or timeouts changed during these final runs.

Ordinary smoke startup passes the previous secure-connection frontier and now
stops at NtInitializeNlsFiles0x107, PC 0x1800020b0, turn 2122164 (7001 turns beyond
its earlier connection boundary). Whoami still stops at NtTraceEvent0x5e.
Ordinary Windows guest completion remains unproven. Broader full-process
userland support remains active work. The scoped frozen-embedding checks do not
claim full current-root/plugin/GUI/package coverage.


## Installed NLS initialization (2026-10-15)

NtInitializeNlsFiles now uses a fixed selection-time readonly locale.nls
snapshot and captured native locale ID. The measured Windows build 29683
profile preserves native64 base-before-LCID and WoW64 LCID-before-base copies,
including aliased outputs and eight native late-copy failures that retain their
mapped views. Views remain guest-owned and budgeted until unmap or teardown.
The declared unused outputs are not probed. Actual x86 NTDLL RET12 overrides the
historical four-argument PHNT prototype: x86 exports and host FFI use three
stdcall slots; native64 retains four declared slots. Strict native leaf SP
assertions remain enabled. The service now also supports build 29695, ARM64 builds
26200, 29698, 29704 and 29708, and AMD64 Server builds 20348 and 26100. Other
builds are unsupported, and other patch revisions are unverified.

Primary evidence retains 316 original calls, 48 protection/free controls, 12 actual
installed-leaf byte captures and one original native startup. All four producer
profiles are on an ARM64 Windows kernel. Native/compatibility ARM64 and x86
NtInitializeNlsFiles leaves execute in the final tests and match the actual
locale.nls file bytes before real unmap. Existing fixed readonly NLS ownership
and private-free refusal are independently measured for initialization views.

Rust 1.95.0 full-library results (passed/failed/ignored): macOS 7830/0/2,
Linux 7824/0/2,Windows 7253/5/2. The same five Windows native-lowerer failures and
two ignored microkernel tests remain recorded. C API 168 on each host, final
NLS focus 13 Unix/14Windows, all-target checks, Unix Windows integration 544 and
native Windows memory 4 pass. Scoped CLI/MCP/C++ consumers and complete archive
walks bind 299 selected inputs per host, with empty core features. Frozen Assist
exports and nine matching current C++ files are distinct from whole-current-root,
plugin, GUI or package proof. Source epochs and initial failures are retained;
no assertions or timeouts are relaxed.

Ordinary ARM64 smoke passes the NLS boundary and reaches NtCreateFile0x55,
PC 0x180001590,turn 2132074 (9910 further observer turns), requesting
\Device\ConDrv\Server. Whoami remains at NtTraceEvent0x5e. Ordinary Windows
completion is still unproven. Separate controlled detached-persona diagnostics
do not change this shipping configuration or its completion count. The full
process-userland objective remains active.

Native data, provenance, assumptions, execution-plane maps and the portable
validation checker are under docs/specifications/windows/native-nls-initialize/.


## Detached standard streams and process-owner information (2026-10-16 UTC)

The process constructor describes both Host and Captured stream routes as a
`DETACHED_PROCESS` with `STARTF_USESTDHANDLES`: pointer-width `ConsoleHandle=-1`,
`WindowFlags=0x100`, and the existing guest-owned standard handles. These routes
provide streams without a native guest console session. This avoids requesting
an unimplemented ConDrv server solely because the parameter block was zeroed.
The separate minimal function-level environment does not run this process
constructor or native-service dispatcher and remains unchanged.

The selected build 29683 class 49 `ProcessConsoleHostProcess` setter and query use
process-local guest state. Native64 set checks 8-byte alignment and the supplied
upper user span before exact length 8, requires the self pseudo-handle, reads one
pointer, accepts low tag bits `01` and stores the full-width value. WoW64 requires
length >= 4 and captures one non-NULL unaligned ULONG before handle validation;
NULL passes through and is read only after that check. Excess WoW64 caller
length does not cause a larger capture or allocation. Even a real self handle
with all process access is rejected by the setter.

Native64 query checks 4-byte output alignment and upper span, visits optional
4-byte ReturnLength, requires length 8, validates process/type/query rights,
probes output, writes the owner and finally writes return length 8. Query rights
are PROCESS_QUERY_INFORMATION or PROCESS_QUERY_LIMITED_INFORMATION. The measured
WoW64 query rejects the class before touching either destination. An unmodeled
peer remains explicitly unsupported. READONLY|GUARD output and ReturnLength
have distinct measured guard priority; readable prefixes at failed page
crossings and owner/length aliases are retained in the native corpus.

Native suspended children report creation owner `creator PID|2`; the standalone
guest root has no modeled parent and explicitly starts at `0|2`. Native detached
initialization then sets 1. Zero parent is a model boundary, not a native creator
identity. Guest values never trigger host process lookup or host kernel calls.
The transfer sizes are fixed 4/8 bytes plus an optional 4-byte return length, with
constant auxiliary storage and no guest-length-sized allocation.

The primary evidence independently verifies 16 native producers and 12 suspended
parameter snapshots across ARM64, x64, x86 and x86-LAA controller profiles on an
ARM64 kernel. The canonical 544 primary class 49 calls include 130 successes and
414 measured status failures; 136 repeat setters and 1,224 helper queries are
separate counts. No escaping structured exception occurred. Snapshot x86-LAA
controllers launch the same non-LAA x86 child, so they do not establish LAA child
address geometry. Executable bytes are not checked into the corpus.

The source epochs preserve the initial synthetic WoW64 SP expectation failure.
The transition pops its own 4-byte call return address; the installed NTDLL
setter/query RET instructions then complete 20/24-byte x86 stack changes. Tests
assert each boundary explicitly: transition SP+4 and installed setter/query
SP+20/SP+24. The incorrect initial zero-pop expectation remains in the frozen
first epoch. A separate regression checks WoW64 NULL passthrough versus non-NULL
capture priority. Both corrected Unix focused runs execute all 544 primary rows and 136 repeat
setters. Native Windows leaves, full libraries, scoped carrier archives and
ordinary startup have distinct validation records; controller exit 0 and controlled
parameter mutation do not establish ordinary guest completion.

Final Rust 1.95.0 full libraries (passed/failed/ignored) are macOS 7836/0/2,
Linux 7830/0/2 and Windows 7260/5/2. The exact five existing Windows AArch64
lowerer failures remain recorded. Focus 6 Unix/7Windows, C API 168 per host,
all-target checks, Unix Windows integration 544 and native memory 4 complete.
Actual installed NTDLL setters/queries pass separate strict return checks.
Scoped Assist carriers bind 309 inputs and empty core features on all three
hosts. They retain Assist public ABI minor 184 versus the compared root749cdd3d
minor 186, and do not establish whole-current-root, GUI or package validation.
The original native epoch ran and retained its exact three synthetic SP failures;
its continuation then completed the corrected core and owning gates. Ordinary
startup records preserve controller timeouts and unsupported native calls;
no successful ordinary Windows application exit is established.

The C ABI remains 1.11.0; no dependency, default-feature, schema, permission or
package-layout change is introduced. Native NtReadFile/NtWriteFile dispatch and
NtTraceEvent remain outside this owner-information group. Whole-current-root,
GUI and package validation remain separate from retained carrier checks.

[Native contract, assumptions, source maps and primary provenance](../../../../docs/specifications/windows/native-console-owner/README.md).


## Native loader security-cookie ownership (2026-10-17 UTC)

The shared PE mapper validates the load-configuration cookie span but preserves
its bytes whenever an actual installed runtime is selected. Built-in DLL mode
retains its previous default-cookie seeding and entropy behavior. The change
applies to both executable and DLL mapping without adding a host call or changing
C ABI 1.11.0, dependency pins, default features or guest token policy.

Sixteen independently inspected native child observations cover ARM64, x64,
x86 and x86-LAA on the recorded ARM64 Windows 10.0.29683 kernel. File-default and
explicit-default controls reach child entry; preseeded and zero-cookie controls
fail with 0xC000007B before entry. A separate suspended ARM64 read verifies the
file-default cookie in both the main image and the actual NTDLL mapping. Loader
and CRT contributions after the first instruction are not separately attributed.

Rust 1.95.0 full-library results (passed/failed/ignored) are macOS 7839/0/2,
Linux 7833/0/2 and Windows 7263/5/2. The exact existing four BZHI and one FP16
Windows lowerer failures remain. C API 168 per host, all-target checks, Unix
Windows integration 544, native memory 4, three cookie regressions and prior owner
service checks pass. Three retained Assist carriers bind 310 source inputs and
empty core features to structurally walked archives. Their public ABI minor 184
versus current 186 remains a scoped validation boundary, not whole-current-root,
plugin, GUI or package proof. Failed timing/environment/cache attempts remain
recorded separately without weakened assertions or changed dependency pins.

Ordinary ARM64 smoke and installed whoami now both reach unsupported
NtQueryInformationToken class 29 through current-process-token pseudo-handle-4,
at PC 0x180001220 (turn 2130489 and turn 2132851 respectively). Neither observation
establishes an ordinary Windows process exit. The full process-userland
objective remains incomplete.

[Native measurements, assumptions and validation](../../../../docs/specifications/windows/native-cookie-owner/README.md).


## Captured primary-token AppContainer query (2026-10-17 UTC)

`NtQueryInformationToken` class 29 now returns the primary subject's captured
AppContainer Boolean. Native WNF selection retains that property even for an
empty catalog; absence of a capture remains explicit unsupported. Process and
effective token pseudo-handles share the current no-impersonation subject.
Guest-owned primary-token objects require TOKEN_QUERY (0x0008); they contain no
host HANDLE. `NtQueryInformationToken` now also answers user, groups, privileges,
statistics, session, integrity, claims and other captured classes, as later
sections describe. Attaching a token to a thread remains unsupported.

`NtDuplicateToken` creates an impersonation token from the primary token for ARM64
guests on ARM64 builds 26200 and 29708 and for x64 guests on AMD64 builds 20348 and
26100. Except on build 29708, it accepts one request form: access
`TOKEN_QUERY | TOKEN_IMPERSONATE`, no object attribute flags, and a security quality
of service at the impersonation level with dynamic tracking. Other guests, builds and
kinds of duplicate stop with an unsupported diagnostic.

Four native producers record 7,320 calls on one Windows 10.0.29683 ARM64 kernel.
The shared adapter preserves the measured complete-span/ReturnLength probe
order, guard consumption, handle/type/access precedence, short-buffer length
and overlapping DWORD publication. Portable replay covers all four profiles;
real installed ARM64, x86 and x86-LAA stubs replay 5,490 calls. Installed x64
guest-runtime acquisition on ARM64 is not established by this evidence.

| Host | Full library passed/failed/ignored | Token/subject/cookie focused | C API |
| --- | --- | --- | --- |
| macOS | 7842/0/2 | 2/1/3 | 168 |
| Linux | 7836/0/2 | 2/1/3 | 168 |
| Windows ARM64 | 7267/5/2 | 3/1/3 | 168 |

All-target checks pass on all three hosts, Unix Windows integration runs 544
cases, and native Windows memory integration runs 4. The five Windows failures
remain the same four BZHI and one FP16 lowerer failures. The original native
test compile failure and the corrected Windows-only module reference remain
separate source epochs. The second epoch receives fresh Unix focused/compile
checks; unchanged Unix compiled items also have the complete first-epoch runs.

The unchanged ordinary observer now reaches NtAccessCheck service 0 at
0x180001000, at turns 2,135,461 and 2,137,823 for ARM64 smoke and whoami. Neither
is a successful guest exit. RAX C ABI 1.11.0 and empty core features are unchanged.

[Native measurements, assumptions and validation](../../../../docs/specifications/windows/native-token-query/README.md).

The final scoped Assist carriers pass on all three hosts, each with 313 bound
source inputs, empty core features and two complete archive walks. macOS runs
seven CTests and two scans; Linux and Windows each run five C++ consumers.
The retained carrier public ABI minor 184 versus current 186 remains explicit;
these results do not establish a whole-current-root or interactive IDA build.
The complete evidence checker passes and rejects five controlled corruptions
or overstatements of the recorded results.


## Captured-subject access checks (2026-10-17 UTC)

`NtAccessCheck` now evaluates the admitted classic-DACL profile against the
captured primary subject or a guest-owned captured impersonation subject.
The existing bounded native subject acquisition also retains privileges;
querying access never forwards a guest pointer, desired mask or token handle
to a host token API. The primary subject remains available when the WNF
catalog has no records. `NtQueryInformationToken` class 29 can also report the
captured property of a typed impersonation object.

The adapter keeps native64 and WoW64 descriptor capture order separate, then
uses a common evaluator for ordered allow/deny ACEs, owner rights, absent/NULL
versus empty DACLs, maximum access and the measured security/take-ownership
privileges. It preserves distinct function and access-status outputs, the
minimum 20-byte privilege capacity, actual 8/20/32-byte header publication,
alias ordering, and the caller's successful capacity. Unsupported token/ACE/
SACL profiles stop explicitly instead of fabricating an access decision.

The native corpus has 23,640 logical/pointer calls on four producer ABIs,
1,296 additional ARM64 private-token calls, descriptor-alignment controls and
three measured RTL error translations. Real installed ARM64, x86 and x86-LAA
leaves replay 17,730 logical/pointer calls. The initial synthetic x64 fixture
placed the eighth argument at its adjacent descriptor allocation; reserving
caller stack storage fixes that test setup without changing the production
adapter. The original source epoch and failures remain in the evidence.

The unchanged ordinary observer now passes the access check and stops at
`NtQueryWnfStateData` service 0x170, PC 0x180002740: turn 2,139,682 for ARM64
smoke and 2,142,044 for whoami. Both advance 4,221 turns from their prior access
check boundary. Neither is a completed application. General impersonation,
restricted/AppContainer access evaluation and complete ordinary Windows
execution remain outside this admitted profile.

[Contract, assumptions and validation](../../../../docs/specifications/windows/native-access-check/README.md).

## Selected WNF state queries (2026-10-17 UTC)

`NtQueryWnfStateData` reads immutable state selected with the native runtime.
The fixed Notifications metadata supplies state names, maximum lengths and
optional TypeIds. Bounded native acquisition uses only those validated names,
retains stable pairs of status/stamp/data, and requires an unchanged primary
subject and no host-thread impersonation. Guest calls never forward a pointer,
name, TypeId or process handle to the host.

The new process starts with independent empty process-scoped data and stamp
zero; native read admission is retained without importing host process-private
payloads. Other selected scopes retain selection-time snapshots. Name, GUID,
length and output probes preserve the measured order, byte alignment, guard
behavior and aliases. A short buffer receives current stamp and required
length. Data copies only after sufficient capacity, and the caller's capacity
does not control host allocation.

Explicit scope uses the decoded namespace: NULL for System/Machine, a DWORD
for the captured Session, the captured SID for User and a guest process handle for Process. A current
process handle with zero granted access is accepted. Uncaptured sessions/users, different guest processes,
unmeasured explicit PhysicalMachine scope and unavailable data profiles return
explicit diagnostics. Creation, update and delivery remain separate services;
no empty or successful result substitutes for an unavailable snapshot.

The original four-profile evidence contains 7,680 V3 logical and 6,240 pointer
calls. V5 adds real read denial, with 6,480 calls on three independently
inspected producers. Its additional x64 stdout is corroborative only: the
executable was quarantined before independent identity verification. The
actual installed ARM64/x86/x86-LAA leaves replay 11,160 logical/pointer calls.
Additional session/user/machine and typed-denial controls retain their native
ARM64 provenance and have four-ABI portable replay.

[Native contract, source epochs and validation](../../../../docs/specifications/windows/native-wnf-query/README.md).

Final WNF-query validation binds 327 selected inputs and complete archives on
Windows, macOS and Linux. Full library passed/failed/ignored counts are
7287/5/2, 7858/0/2 and 7852/0/2 respectively; the five Windows lowerer failures
are unchanged. Ordinary smoke/whoami advance 2202 turns to System-scoped
NtSubscribeWnfStateChange 0x1cd and remain incomplete. The scoped frozen Assist
carrier ABI 184/current186 boundary remains explicit in the retained proof.

### System WNF read subscriptions

Selected System-scoped states support read subscriptions through the same
private process notification owner. The measured classic-DACL profile maps
generic read/write/all rights, admits the recorded untrusted mandatory label,
and refuses other descriptor/subject profiles. System subscription admission
requires the selected query snapshot. Shared subscriber-level notifications
remain unavailable when the caller has the corresponding rights; access denial
is reported before that unsupported boundary.

Initial data notification depends on the selected change stamp. Repeated
requests retain queued data, including when the new requested stamp matches
the selected stamp. Event registration does not retroactively signal the queue;
manual event reset does not discard it. No guest subscription registers a host
subscription or mutates existing host state.

Final System-WNF validation binds 332 inputs and complete archives on Windows,
macOS and Linux. Full library passed/failed/ignored counts are 7295/5/2,
7865/0/2 and 7859/0/2 respectively; the five Windows lowerer failures are
unchanged. Smoke and whoami advance 2596 turns past the subscription boundary,
then fail an instruction fetch and SEH frame walk. Neither completes normally.
The scoped frozen Assist ABI 184/current186 boundary remains explicit.


## Selected native image extensions

A complete selected kernel image can own two bounded CFG/SCP extension types.
The PE image size and the returned section view size exclude these pages. The
single guest allocation owns the image, its extensions, and their shared
release lifetime; class 6 and class 14 describe that same state. Partial views
omit the extensions. Each component is at most 65,536 bytes and page-aligned;
the complete tail is bounded to 131,072 bytes beyond the PE image.

Native acquisition copies only its own pinned section views. It checks class-14
metadata, allocation identity, executable page protection, and copied extents.
Two concurrently held relocated views must normalize to the same complete
image before their guard adjustments are accepted. Ordinary PE relocations
alone do not account for those adjustments. Host signing levels remain outside
the guest trust policy.

The initial exact installed NTDLL uses this selected image at its native
preferred base when extensions are present. A conflicting range fails rather
than relocating cross-image guard branches implicitly. Explicitly supplied
images retain their existing loader policy. The compatibility page policy uses
the kernel-reported machine, not the compiler target of the host executable.
Native ARM64 large-page image views omit the extension; measured compatibility
calls retain ordinary image pages even when the large-page flag is requested.

Protection changes that intersect an owned extension report
STATUS_NOT_COMMITTED and PAGE_NOACCESS in the old-protection output, matching
the selected native contract. Unmapping any interior address releases the
complete image allocation. Its extension metadata disappears with that owner.

The evidence and limits are in
[the image-extension owner specification](../../../../docs/specifications/windows/native-image-extension-owner/README.md).
ARM64-host AMD64 image projection does not by itself reproduce the additional
emulated SCP page reported to a real x64 compatibility process. This remains
part of the broader incomplete cross-architecture runtime, independently of
native same-architecture image ownership.


The image-owner final gates passed on the frozen source with full library
counts macOS 7878/0/2, Linux 7872/0/2 and Windows 7309/5/2 (passed/failed/ignored).
The five Windows lowerer failures are unchanged. Epoch 6 changes only a Windows
test for older-kernel absence handling; its 20 focused cases and all-target check
pass. C API 168, scoped C++ consumers and complete shipping archives cover
identical epoch 5 production source. The non-test selected-NTDLL path stops
earlier at `NtQuerySystemTime` (0x5a), at smoke turn 97964 and whoami turn 98028;
neither application exits normally. These are different startup paths, not a
forward turn-count improvement.


## Native system time (2026-10-17)

`NtQuerySystemTime` uses the existing host realtime adapter and FILETIME epoch.
Four native caller profiles supply 820 cases covering four-byte alignment,
atomic eight-byte output, page crossings, readonly/noaccess/guard ordering and
preserved last error. The installed ARM64 and x86 leaves and four-profile replay
pass. Full suites: macOS 7880/0/2, Linux 7874/0/2, Windows 7310/7/2. Five Windows
lowerer failures are unchanged; two TLS fixture failures in that original run
are corrected in the final test-only epoch and pass fresh three-host TLS/heap
checks. C API 168, all-target checks, scoped C++ consumers
and complete empty-feature carrier/core archives are recorded with 354 selected
source/fixture inputs. The prior image owner's Windows-only portability test is
inherited and freshly checked without a production-source change.

The unchanged ordinary observer advances 13 instructions beyond the clock call,
then reports unimplemented `NtSetInformationProcess` class 53 at smoke turn 97977
and whoami turn 98041. Neither application exits successfully. See the
[native controls and validation](../../../../docs/specifications/windows/native-system-time/README.md).


## Native process dynamic function-table ranges (2026-10-17)

`NtSetInformationProcess` class 53 now maintains a bounded process-owned range
ledger, separate from user-mode fixed unwind arrays. Native 64-bit calls validate the
current-process pseudohandle, length 16 bytes, outer alignment 8 bytes and inner alignment 4 bytes,
then reads BaseAddress before MaximumAddress. WoW64 returns success without
accessing the packet. Add/remove have distinct overflow bounds and preserve
insertion-order duplicate/empty-range behavior. No host pointer or kernel call
participates in guest registration.

The group retains 52 post-run producer identities and 712 child executions,
including a contaminated sequential range diagnostic explicitly excluded from
the contract. Clean controls record 14,864 service/status-conversion calls.
Three-host full suites are macOS 7891/0/2, Linux 7885/0/2 and Windows 7324/5/2;
Windows retains exactly the five known lowerer failures. C API 168, all-target
checks and scoped Assist consumers pass. Actual empty-feature core/carrier
archives bind 361 selected source inputs; the frozen carrier remains Rust ABI minor 184
while the paired root is Rust ABI minor 196.

The unchanged production observer now stops at `NtOpenProcessToken` (0x133),
smoke turn 2,149,659 and whoami turn 2,152,008. Neither is a successful guest exit.
See the [native contract, assumptions and evidence](../../../../docs/specifications/windows/native-dynamic-function-table/README.md).


## Native primary process-token opening (2026-10-17)

`NtOpenProcessToken` now creates guest-owned handles with captured maximum
access and system-security status. Native generic mappings, rights precedence,
WoW64 failure stores, caller-buffer probing and page guards follow 65596
replayed native calls. A single process-owned token identity survives caller
closes; 106 separate native lifetime operations corroborate representative
object/duplicate/close tests. Sixteen producers cover ARM64, x64 compatibility,
x86 and x86-LAA on one ARM64 Windows kernel; no physical x64-kernel measurement
is claimed. Missing capture and other-process requests remain explicit
unsupported boundaries.

Full suites are macOS 7903/0/2, Linux 7897/0/2 and Windows 7337/5/2; the five
known Windows lowerer failures remain. C API 168, all-target checks and scoped
Assist consumers/archive walks pass. Core source verification covers 5677
inputs; owning archives cover 401 selected inputs. Frozen Rust ABI 184 and the
compared/upstream ABI 196/199 distinction remains explicit.

The unchanged production observer outcomes are:

- `terminal turn=2149788 Complete(Internal("native NTDLL service NtQueryInformationToken: Unimplemented(\"NtQueryInformationToken: NtQueryInformationToken class 12\")"))`
- `terminal turn=2152137 Complete(Internal("native NTDLL service NtQueryInformationToken: Unimplemented(\"NtQueryInformationToken: NtQueryInformationToken class 12\")"))`

Full ordinary Windows application completion remains unproven. See the
[native contract and complete evidence](../../../../docs/specifications/windows/native-process-token-open/README.md).


## Captured TokenSessionId and process-session identity (2026-10-18)

`NtQueryInformationToken` class 12 publishes the primary token's separately
captured session DWORD, following the measured probes, handle rights, required
length and caller-byte ordering. Class 29 retains its AppContainer behavior.
Missing capture and impersonation-session requests remain explicitly
unsupported. No guest query calls a host token API. The PEB session field uses
the process session already captured by `ProcessIdToSessionId`, independently
of the token value; no guest token setter is added.

Four native caller profiles supply 7320 replayed queries. Separately, 24 private
token cases supply 72 queries and 24 setters for zero, nonzero and high-bit
DWORD values. All use one ARM64 Windows kernel; x64 is a compatibility caller.
Full suites are macOS 7906/0/2, Linux 7900/0/2 and Windows 7341/5/2 with the five
existing Windows lowerer failures. C API 168, all-targets, scoped Assist C++
consumers and two complete empty-core-feature archive walks per host pass.
Core/workspace verification binds 5713 inputs; archive verification binds 404.
Frozen Rust ABI 184 and compared root ABI 200 remain separate evidence surfaces.

The unchanged ordinary observer passes the previous class-12 frontier and ends:

- `terminal turn=2149815 Complete(Internal("native NTDLL service NtQueryInformationToken: Unimplemented(\"NtQueryInformationToken: NtQueryInformationToken class 42\")"))`
- `terminal turn=2152164 Complete(Internal("native NTDLL service NtQueryInformationToken: Unimplemented(\"NtQueryInformationToken: NtQueryInformationToken class 42\")"))`

Full ordinary Windows application completion remains unproven. See the
[native contract and exact validation evidence](../../../../docs/specifications/windows/native-token-session-id/README.md).

The preserved upstream parent `e4f998244e3eec728f87a85482d4aa62566e802b` uses Rust ABI minor 203; its selected C++ sources match. Its newer Rust code is outside the retained carrier validation.


## Captured native scalar token queries (2026-10-18)

Fifteen additional `NtQueryInformationToken` selectors now follow captured native
values or explicit invalid-class capabilities. Six measured behaviors distinguish
minimum DWORD buffers, TokenElevation's exact length and early ReturnLength,
TokenHasRestrictions' byte result with four-byte alignment, and WoW64/native
unavailable-selector probe ordering. Missing capture and unmodeled impersonation
properties remain explicit refusals; no guest token mutation or host forwarding
is added. Native buffer storage is explicitly four-byte aligned.

Native proof contains 109800 matrix queries, 60 references and separately 24 private
Boolean cases / 72 queries / 24 setters. The final core/workspace binds 5718 inputs. Full
suites are macOS 7909/0/2, Linux 7903/0/2 and Windows 7345/5/2, retaining the five
known Windows lowerer failures. C API 168, all-target checks and scoped owning
consumers/complete empty-core-feature archives pass; owning records bind 409 inputs.
Frozen RustABI 184 and compared/upstream root ABIs remain distinct.

Unchanged ordinary-observer outcomes:

- `terminal turn=2149956 Complete(Internal("native NTDLL service NtOpenDirectoryObject: Unimplemented(\"NtOpenDirectoryObject: NT directory outside selected installed namespace\")"))`
- `terminal turn=2152305 Complete(Internal("native NTDLL service NtOpenDirectoryObject: Unimplemented(\"NtOpenDirectoryObject: NT directory outside selected installed namespace\")"))`

Both executed ordinary programs pass token classes 12, 29 and 42, then stop at an uncaptured NtOpenDirectoryObject namespace: smoke at turn 2149956 and whoami at turn 2152305. Neither terminal is a successful guest exit; the broader process-userland goal remains incomplete.

[Native contract and full evidence](../../../../docs/specifications/windows/native-token-scalars/README.md).


## Selected native base named-object directories (2026-10-18)

The installed Windows runtime now captures `\BaseNamedObjects` and the selected
nonzero token-session ancestry. Deepest-first tree construction preserves shared
absolute/relative identity. Missing parents and unavailable case-policy samples
are explicit failures. After bounded complete-capture attempts, changing
non-image directories retain only a stable unique intersection and are marked
incomplete. An absent entry in them remains unselected; KnownDLL images still
require coherent capture. Image-section
capture remains limited to the KnownDLL families. Guest requests do not acquire
host handles. Existing public C ABI, defaults and dependencies remain unchanged.

Native proof binds 3072 access cases and 24 enumerations / 17436 entry records,
including two failed snapshot pairs. Direct replay covers 1280 selected access
rows. Full suites are macOS 7921/0/2, Linux 7915/0/2 and Windows 7358/5/2, retaining
five known lowerer failures and two existing ignores. Focus 12/12/13, C API 168,
all-target checks and scoped retained Assist consumers pass. Source identities
bind 5728 core/workspace and 419 owning inputs; two actual Cargo archives per
host have complete member walks and empty core features. Frozen Rust ABI 184 and
compared/current root Rust remain distinct.

- `terminal turn=2149970 Complete(Internal("native NTDLL service NtQueryInformationToken: Unimplemented(\"NtQueryInformationToken: NtQueryInformationToken class 44\")"))`
- `terminal turn=2152319 Complete(Internal("native NTDLL service NtQueryInformationToken: Unimplemented(\"NtQueryInformationToken: NtQueryInformationToken class 44\")"))`

Both ordinary programs open the captured BaseNamedObjects directory successfully
and stop at the following unimplemented NtQueryInformationToken class 44 call.
Neither program reaches a successful guest exit.

[Contract and evidence](../../../../docs/specifications/windows/native-base-named-objects/README.md).


## Captured TokenBnoIsolation (2026-10-18)

The installed Windows runtime captures the primary token's optional BNO prefix
into owned UTF-16 storage. Class 44 queries return the captured state with a guest
pointer. Native64 probing and WoW64 ordered direct stores preserve the observed
fault boundaries, header padding and partial prefix writes. The bounded copy
planner reproduces the captured 16-byte store order; the actual native callee
identity and other kernel implementations remain unproven. No host token pointer
or handle is retained. Public C ABI, dependency pins and defaults are unchanged.

Native proof binds 161,808 observations across four ABI profiles on one ARM64
Windows kernel. Full suites are macOS 7929/0/2, Linux 7923/0/2 and Windows 7367/5/2;
the five known Windows lowerer failures and two existing ignores remain explicit.
Focus 8/8/9, C API 168, all-target checks and scoped retained Assist consumers pass.
The exact final port matches 5737 compiled source/data inputs and 428 selected
owning inputs. Frozen ABI 184 carrier results are distinct from current root Rust.

- `terminal turn=2150070 Complete(Internal("native NTDLL service NtCreateMutant (0xba) at 0x7ff82fad1be0 is not implemented"))`
- `terminal turn=2152419 Complete(Internal("native NTDLL service NtCreateMutant (0xba) at 0x7ff82fad1be0 is not implemented"))`

Both ordinary programs return success from class 44 and advance 100 observer turns
to unsupported NtCreateMutant. Neither reaches a successful guest exit.

Enabled-prefix private-directory routing remains a separate unimplemented part
of complete process emulation. [Contract and evidence](../../../../docs/specifications/windows/native-token-bno-isolation/README.md).


## Captured object-manager directory links (2026-10-18)

Selected base named-object directories now retain Local/Global/Session targets.
Guest parsing follows captured metadata into selected directories, preserving
alias identity without opening host handles. Native 63/64 reparse boundaries and
DONT_REPARSE precedence are reproduced; DOS and uncaptured targets remain distinct.
Public C ABI, defaults, dependency pins and package layout are unchanged.

Native proof covers 2432 directory opens and 24 target queries on four ABI profiles
of one ARM64 Windows kernel. Full suites are macOS 7934/0/2, Linux 7928/0/2 and
Windows 7373/5/2; five existing Windows lowerer failures and two ignores remain.
Focus 5/5/6, C API 168, all-target checks and scoped retained consumers pass.
The final source binds 5743 inputs and 434 retained-owner inputs.

At that revision both ordinary programs stopped at NtCreateMutant, which the next
section adds. Private BNO subtree selection is still not implemented.

[Contract and evidence](../../../../docs/specifications/windows/native-object-reparse/README.md).


## Native guest mutants and installed named identity (2026-10-19)

NtCreateMutant, NtOpenMutant, NtReleaseMutant and NtQueryMutant0/1 use private
guest mutex state, native/WoW64 probe/copy rules and selected raw UTF-16 names.
Installed Win32 event/mutex/semaphore calls share those names; embedded behavior
remains unchanged. Private BNO and explicit security/privilege contexts remain
unsupported. No guest request opens a host synchronization handle.

Final core suites: macOS 7945/0/2, Linux 7939/0/2, Windows 7384/5/2. The exact five
existing Windows lowerer failures and two ignores remain explicit. Focus 11/11/11,
C API 168 per host, all-target checks and scoped retained consumers pass. Native
proof covers 25200 query, 12800 create-fault and 200 release rows, grant/lifecycle
and raw-name/Win32 identity cases. Selected source 5762 is qualified by separately
verified native fixture/package restoration; retained-owner inputs 456.

Both unchanged ordinary programs create a guest mutant successfully and then stop at unimplemented NtWaitForSingleObject (0x4). Neither reaches a successful guest exit.
The next two sections add the native wait services. Private BNO directories and
explicit security descriptors on mutants are still unsupported.
Public ABI, defaults, dependency pins and package layouts are unchanged.

[Contract and evidence](../../../../docs/specifications/windows/native-mutant/README.md).


## Native multi-object waits

`NtWaitForMultipleObjects` accepts one to 64 guest object-table handles. The
service validates count and wait type, captures the 64-bit timeout and the
guest-width handle array in that order, then checks access to every handle
before acquiring any dispatcher object. The array and timeout permit unaligned
addresses. An accessed guard page is consumed and reported through NT status.
The service preserves Win32 LastError.

WaitAny selects the first ready entry. WaitAll rejects duplicate object
identities, including distinct handles to the same object, and acquires the set
atomically. For abandoned mutants, WaitAny adds the input index to
`STATUS_ABANDONED_WAIT_0`. WaitAll returns the base status. The service uses the
single-object wait scheduler for deadlines, alertable APCs, and saved native
return contexts. A blocked call retains the captured objects even if the guest
closes their handles or modifies the caller's array.

The synthetic export is appended after existing NTDLL families, preserving
their ordinals and trap RVAs. Installed NTDLL service dispatch uses the same
implementation on ARM64, x64 and WOW64 x86.

## Native single-object waits and preserved synthetic ordinals (2026-10-19)

NtWaitForSingleObject now uses private guest dispatcher objects, native saved
contexts and cooperative parking. Timeout reads precede handle/access checks;
queued ordinary APCs precede signal consumption. Relative 100 ns intervals retain
an awake-time target, absolute intervals retain NT UTC, and finite extremes
remain finite. Measured low-byte alertable behavior applies to the three
Win32 alertable adapters; WaitAll keeps full BOOL semantics.

The new native export table follows all existing synthetic NTDLL families.
Every previous ordinal and symbol/trap RVA is retained on all three guest ABIs.
The primary native export body is byte-identical to the published mutant parent.

| Host | Full core passed/failed/ignored | Focus | C API |
|---|---|---|---|
| macOS ARM64 | 7961/0/2 | 16 | 168 |
| Linux x86-64 container | 7955/0/2 | 16 | 168 |
| Windows ARM64 | 7401/5/2 | 17 | 168 |

Windows retains exactly the five established lowerer failures. Both ignored
checks remain explicit. All-target checks pass; Unix runs 544 integration cases
and Windows runs 4 native-memory cases. Native proof retains 20 producer runs
on one ARM64 kernel and four ABI profiles, including exact 2240 fault/guard and
336 object/APC replay rows, provider discrepancy and 13 rejection controls.
The complete final source snapshot binds 22059 inputs and 1510895073 bytes;
three separate overrides preserve old synthetic ordinals. Retained consumers
bind 474 selected inputs and two actual complete Cargo archives per host. The
final Windows helper verifies its actual carrier before and after five C++
consumers. Frozen Assist Rust ABI 184 is distinct from compared root8f49854b /
ABI 264; eight selected C++ sources match. Whole-current-root GUI/plugin/package
validation is outside these retained-carrier results.

Both unchanged ordinary programs now return 0 from native NtWaitForSingleObject,
with private mutant ownership transferred to the guest thread, and advance 351
observer turns to unsupported NtOpenSemaphore(0x136). Neither reaches a
successful guest exit. Broader NT synchronization, private BNO/security contexts
and complete ordinary process support remain required by the full goal.
Public Rust Wait/NativeDeadline source types are extended; public C ABI,
dependencies, defaults and package layout remain unchanged.

[Contract, assumptions and evidence](../../../../docs/specifications/windows/native-single-wait/README.md).


### Native semaphore operations (2026-10-19)

`NtCreateSemaphore`, `NtOpenSemaphore`, `NtReleaseSemaphore` and
`NtQuerySemaphore` now use the existing guest semaphore object, selected named
namespace, access grants and wait lifetime. Mutants and semaphores share
object-manager name/attribute capture and fault conversion. Existing synthetic
NTDLL ordinals and trap RVAs are preserved across all three guest ABIs.

Twelve native captures on Windows ARM64 kernel 10.0.29683 cover 40,268 cases
across ARM64, x64 compatibility, x86 and x86-LAA profiles. Nine new tests include
39,308 exact status/output/guard replays; the existing 11 mutant and 16 native
single-wait regressions pass. Full core gates report 7970/0/2 on macOS,
7964/0/2 on Linux and 7410/5/2 on native Windows (passed/failed/ignored); Windows
retains the exact five preceding AArch64-lowerer failures. The integrated C API
ABI 1.14 passes 183 tests on each host. All affected target checks pass.

Source epoch 2 incorporates the four independent C API commits through c717f9b8;
the complete source comparison leaves core and fixture inputs unchanged.
Actual integrated owning archives pass the retained Assist ABI 184 consumer
lanes on all three hosts. The Windows core remains byte-identical to the
ordinary-program observer's core. These consumer lanes do not establish whole
current-root GUI, plugin or package validation.

Both ARM64 smoke and installed `whoami.exe` handle the missing initial semaphore
open and successfully create two semaphores. Their remaining stop is
`NtOpenKey: registry key outside selected runtime snapshot`, after 27,400 and
27,336 additional observer turns respectively. Neither has a successful guest
exit. Explicit object security/QoS, permanent objects, privilege rights and
cross-process namespace equivalence remain outside this single-principal
semaphore group. See `docs/specifications/windows/native-semaphore/README.md`
for source snapshots, exact native producers, output budgets, assumptions,
consumer qualifications and the executable evidence verifier.


## Native StateSeparation registry evidence (2026-10-19)

Native-library selection now snapshots the fixed SYSTEM
`StateSeparation\RedirectionMap\Keys` subtree, using known absence only for
fixed-root `ERROR_FILE_NOT_FOUND` and complete bounded descendants when present.
Guest handles retain immutable records; arbitrary guest names do not invoke
host registry operations. IFEO and the new fixed root share the same key-tree
model and aggregate value budgets. Other keys and prefix lookalikes retain the
explicit unsupported frontier.

The native producer records 256 fixed-key/view observations across ARM64,
x64 compatibility, x86, and x86 LAA on one Windows ARM64 kernel, with stable
producer/source/module identities and handle counts. Of these, 224 lie inside
the selected root and 32 are outside-prefix controls. Twelve native-evidence
corruptions are rejected. The unchanged implementation fails the new native
presence regression (0 passed, 1 failed); the first baseline compile failed
because the guest disk filled, and the distinct retry reached the assertion.
Task-owned obsolete PDB cleanup restored 8,115,089,408 bytes without removing
sources, executables, archives, runtime libraries, or captures.

Six new shared tests pass on macOS/Linux and nine pass on native Windows.
Complete unfiltered core results are macOS 7,976/0/2, Linux 7,970/0/2, and
Windows 7,419/5/2 (passed/failed/ignored), retaining exactly the five established
Windows lowerer failures. All three C API selections pass 183 tests, and all
three all-target checks pass. The source snapshot binds 22,779 inputs and
1,583,474,670 bytes. Actual retained Assist core/carrier archives, 513 selected
inputs, full archive walks before/after C++ links, seven macOS CTests and five
Linux/Windows C++ consumers pass. Retained Assist Rust ABI 184 and C++ inputs
compared to root ABI 264 remain explicit limitations; this is not a
whole-current-root GUI/plugin/package result. The public RAX C API stays 1.14.0.

Both ordinary Windows programs return the native missing-key status at the
former registry stop and advance 9,296 observer turns. They stop separately at
unimplemented `NtSetTimer2` (0x1C0), without a successful guest exit. The current
Windows owning core is 503,963,010 bytes, SHA-256
`790ba7cd4d87fe35b63fdbb4aff228cb0b3996a3a2583d09537139fc029db05e`.
Sources, commands, logs, exact failure names, native captures and portable
verification are under
`docs/specifications/windows/native-state-separation-registry/`.


## Native extended timer arming/cancellation (2026-10-19)

NtSetTimer2 and NtCancelTimer2 now operate on the extended objects constructed
by NtCreateTimer2. Native64 and WoW64 input capture order, full16-byte parameter
reads, unaligned spans, guard consumption, modify access, typed handles and
native value restrictions follow 18,740 captured cases on four ABI profiles
sharing one Windows ARM64 kernel. Portable replay checks 18,528 exact records;
asynchronous timing samples are bounded evidence rather than exact poll goldens.
The independent checker rejects 14 corrupted capture copies.

Relative/absolute native clock domains, full signed64 100ns intervals, positive
period phase/skip arithmetic and fast negative periods are retained without
narrowing or overflowing host Instants. At most one expiry is delivered per
scheduler turn. Successful rearm clears signal state; cancellation preserves
it. Existing waits and completion packets consume the same object state and
retain objects after public handle closure. Legacy timers and prior NTDLL
ordinals/trap RVAs are unchanged. Timing quantum/power guarantees and a physical
NtSetTimer2 suspend/resume experiment remain outside the demonstrated scope.

Five strategic tests fail on the missing service before implementation. Final
focus selections pass 14 shared tests and 15 native Windows tests, including real
installed host/WoW64 NTDLL leaves. Complete unfiltered core pass/fail/ignore is
macOS 7990/0/2, Linux 7984/0/2, Windows 7434/5/2, retaining exactly the established
five Windows lowerer failures. C API 183, all-target checks and actual retained
Assist consumers pass on all three hosts. Full archive walks before/after links
bind 519 selected inputs. Retained Assist Rust ABI 184 and C++ inputs compared
to root ABI 264 do not establish whole-current-root GUI/plugin/package builds.
The public C ABI remains 1.14.0. The complete source epoch binds 23,050 inputs
and 1,599,183,887 bytes; this engineering append is separately bound afterward.

Both ordinary Windows programs return timer success at the former stop and
advance 695677 normally executed observer turns to an uncaptured SafeBoot/Option
registry key. Neither guest exits successfully; controller exit 0 is separate.
The actual Windows owning core is 503,289,084 bytes, SHA-256
`082390d8d0aca0c04aa96dc484b1111c6a3bb756ae39faad4ca75c4b4a227e76`. Sources, captures, logs, commands, assumptions, complete
counts and portable verification are recorded under
`docs/specifications/windows/native-timer2-arm/`.


## Fixed loader registry roots (2026-10-19)

Native selection additionally captures SafeBoot/Option, Srp/GP/DLL and
Safer/CodeIdentifiers as complete-or-known-absent immutable trees. All three
roots were observed during ordinary Windows execution. Existing per-root tree
bounds, aggregate value budgets, ordinal folding, raw values and retained key
handle ownership remain unchanged. Only fixed-root ERROR_FILE_NOT_FOUND means
absence; other root errors or disappearing enumerated children abort capture.
Guest queries remain read-only; host write permission is not forwarded.

Three independent native capture families bind 960 cases across four ABI profiles
on one ARM64 kernel;18 corrupted capture copies are rejected. SafeBoot and SRP
are absent on this subject; Safer is present. The product dynamically captures
present or absent state. Eighteen shared and 27 total Windows focused tests pass.
Full unfiltered core pass/fail/ignore is macOS 8008/0/2,Linux 8002/0/2,
Windows 7461/5/2, retaining the exact five established Windows lowerer failures.
C API 183, process integration and all-target checks pass across all three hosts.
Actual retained Assist core/carrier archives and C++ consumers bind 528 selected
inputs with complete archive walks before/after links. The retained Rust ABI 184
and C++ input comparison to root ABI 264 do not establish whole-current-root
GUI/plugin/package coverage. Public RAX C API remains 1.14.0.

Both ordinary Windows guests pass all three roots and advance 74 normally
executed observer turns to unsupported NtQueryInformationToken class 1, without
successful guest exit. Native controls exit 0 with stable output. The exact
validated owning core is 503515446 bytes, SHA256
`1e1a94d1cd59c4225dd1d85f1391083fdac087c2dcf73a5ea55b24801e170c18`. Sources, executable, modules, programs and archive remain
stable. The complete pre-gate epoch binds 23283 inputs/1657974640 bytes; this
engineering append is separately bound. Sources, assumptions, known limits,
complete counts and portable verification are under
`docs/specifications/windows/native-loader-registry/`.


## Native TokenUser identity (2026-10-19)

NtQueryInformationToken class 1 publishes captured primary or modeled
impersonation SID/User.Attributes without host handle forwarding. Native
acquisition retains opaque attributes; existing ACL interpretation is unchanged.
Native64 full-span/alignment/length probes, typed/query handles, untouched
padding and required-length-before-data differ from the measured WoW64
scratch/copy/header/optional-length-last phases. Direct faults preserve reached
copy progress and guard state. WoW64 scratch failure sets LastError8 while
preserving last-NT-status, with no guest-sized host allocation.

The independent native corpus binds 22688 calls across four ABI profiles on one
ARM64 kernel;12 corrupted copies are rejected. Thirty-six additional native TEB
controls preserve last-NT-status. Five tests compile and fail before changes;
final five shared and six native Windows tests pass, including installed
host/WoW64 leaves versus independent native SID/attribute acquisition. Complete
unfiltered core pass/fail/ignore is macOS 8013/0/2,Linux 8007/0/2,Windows 7467/5/2,
retaining the exact five established Windows lowerer failures. C API 183,
integration and all-target checks pass on all three hosts. Actual retained
Assist core/carrier archives and C++ consumers bind 530 selected source inputs
with complete archive walks before/after links. Retained Rust ABI 184 and the
prior eight-C++-input comparison to root ABI 264 do not establish whole-current-
root GUI/plugin/package coverage. Public RAX C API remains 1.14.0.

Both ordinary Windows guests return TokenUser success and advance 2743 normally
executed observer turns to an uncaptured per-user Safer registry key, without
successful guest exit. Native controls exit 0 with stable output. The exact
validated owning core is 503968678 bytes, SHA256
`b3ca4f9e090a00f7421860c941c45f50f7a77b7a8373625abbc6d273662ca784`. The pre-gate
source epoch binds 23442 inputs/1695720818 bytes; this engineering append is
separately bound. Current-SYSTEM-SID native scope, other-SID copy inference,
existing guest scratch-budget limits and complete commands/data/assumptions are
recorded under docs/specifications/windows/native-token-user/.

### TokenGroups queries from installed user programs (2026-11-19)

On Windows 11 build 29708, native ARM64 and translated x64 publish identical
class 2 layouts: an 8-byte count slot, 16 bytes per SID_AND_ATTRIBUTES,
and packed SID records. Alignment accepts a 4-byte boundary. The two native
padding fields and bytes beyond ReturnLength retain the caller's values.
WoW64 uses a 4-byte count and 8-byte records, accepts unaligned output, and
admits the token before attempting ReturnLength. It then stores the count
and copies each SID before publishing its pointer and attributes. Guard and
protection faults retain the reached writes. Both paths publish ReturnLength
before result data, so overlapping result fields take precedence.

The selected token subject supplies the group order, complete SID bytes, and
opaque attributes, including deny-only and integrity attributes. The
restricted-SID array is a separate token property. The handler can use an
explicit impersonation token's own captured groups. The guest lands in the
same token handle and access checks as the other information classes.
Publication takes O(G + B) time for G groups and B SID bytes. The handler
uses no guest-capacity-sized allocation.

### Empty user and device claim attributes (2026-11-19)

Installed token acquisition separately verifies empty version 1 results for
`TokenUserClaimAttributes` (33) and `TokenDeviceClaimAttributes` (34). Requests
read the selected primary or explicit impersonation subject. Populated and
unavailable captures produce an explicit unsupported diagnostic.

On the observed Windows 11 ARM64 build 29708, native ARM64 and translated
x64 require 16 bytes, accept 4-byte output alignment, probe both destinations
before the token, and leave trailing bytes intact. WoW64 checks the token
first, reports the same 16-byte minimum, and clears the full caller capacity
before publishing Version. The order of the reached vector stores is visible
on misaligned page boundaries and guard pages. Clearing costs O(N) time for
N caller bytes and O(1) storage. Query validation never forwards guest handles.

### TokenPrivileges queries (2026-11-19)

Class 3 uses the selected token's privilege order, 64-bit LUIDs, and opaque
32-bit attributes. Windows 11 build 29708 returned the same records and
destination-validation order for ARM64, translated x64, and WoW64. The
record contains a 4-byte count followed by 12 bytes per privilege. A
read-only query of a separately restricted duplicate established a minimum
buffer of 16 bytes even when the count is zero. In that case, success
only changes the first four bytes. Capture and publication use the same
bounds, and the query requires O(P) time and O(1) working storage for P
privileges.


### Guest token privilege adjustment (2026-11-19)

On Windows 11 ARM64 build 29708, 44 native cases produced the same results
through ARM64, translated x64, and WoW64. NtAdjustPrivilegesToken requires
TOKEN_ADJUST_PRIVILEGES, plus TOKEN_QUERY when PreviousState is provided.
It updates only existing guest privileges and can disable all privileges or
remove selected privileges. Duplicate handles observe the same token object.
Guest token duplication takes an independent snapshot.

The ABI captures the input before admitting the token and accepts unaligned
input and output. With PreviousState present, it publishes the 32-bit
ReturnLength before the previous records. A short caller buffer leaves the
token unchanged. The required size includes one record even for an empty
result. The sizing and adjustment passes can count duplicate requests
differently. RAX bounds writes to the declared buffer capacity. An observed
guard fault while publishing previous state preserved the privilege bits
and changed ModifiedId. A successful removal also updates PrivilegeCount.
Calls with no PreviousState leave ReturnLength alone. Missing privileges
yield STATUS_NOT_ALL_ASSIGNED while admitted changes still take effect.
The handler uses the guest token and a guest-only modification ID allocator.

[AdjustTokenPrivileges](https://learn.microsoft.com/windows/win32/api/securitybaseapi/nf-securitybaseapi-adjusttokenprivileges)
[TOKEN_PRIVILEGES](https://learn.microsoft.com/windows/win32/api/winnt/ns-winnt-token_privileges)

### Primary-user Safer policy root (2026-10-19)

Native runtime selection derives one fixed per-user Safer/CodeIdentifiers root
from the already captured primary-token SID. Complete bounded native capture
or independently established root absence feeds the existing immutable,
read-only registry model; guest names are never forwarded. Shared view behavior
is supported by stored Microsoft provenance and four native ABI profiles on
one ARM64 Windows kernel. The 1,152 native observations, six shared/nine Windows
tests, three-host gates, retained consumers, exact known failure set, assumptions,
and reproducible evidence are recorded in
`docs/specifications/windows/native-user-policy/`.

The actual retained-owner core is 504324092 bytes, SHA-256
`8aae16fe5ebdfb13a6fca0340d48f6e9eee4d4e694f4d47240151e42d493c9be`. Both ordinary native-library guests pass the former per-user
policy frontier and advance 2,873 turns to the still-unselected FileSystem
registry root. Neither emulated guest has demonstrated successful exit; the
full process-emulation objective remains incomplete. Retained Assist ABI 184
consumer validation is not a full current GUI/plugin/package build.

### Fixed FileSystem registry root (2026-10-19)

Native Windows runtime selection captures the fixed HKLM System FileSystem
subtree with the existing complete bounded immutable tree adapter. Root-only
not-found establishes absence; errors and partial capture fail. Shared registry
views, raw values, read-only grants, aggregate limits and descendant lifetime
remain unchanged; guest paths and native handles are never forwarded.
The 320 native opens across four ABI profiles on one ARM64 Windows kernel,
six shared/nine Windows tests, full three-host gates, retained consumers,
assumptions and portable evidence are recorded in
`docs/specifications/windows/native-filesystem-registry/`.

The actual retained-owner core is 503848220 bytes, SHA-256
`456955a2b903926620df54ccfdbbd3406f08683611d18b83ee41bb18db88d81c`. Both ordinary guests open FileSystem successfully and
advance 8,728 turns to unsupported `NtSetInformationWorkerFactory` class 13.
Neither emulated guest has demonstrated successful exit; the full process
objective remains incomplete. Retained Assist ABI 184 consumer validation
does not establish a full current GUI/plugin/package build.

### Dormant worker-factory flags requests (2026-10-19)

Class13/WorkerFactoryFlags captures an exact 4 byte ULONG before typed factory
and right 0x4 validation, using the existing guarded-memory/four-argument
native/WoW64 adapter. An optional last-successful request shares alias lifetime
without changing hard/soft requests, binding count or constructor references.
None is an unrecorded request, not a guessed native flags default. Active-worker
effects remain unknown; public C API 1.14.0/defaults/dependency pins are unchanged.
The native 5236 observations, six shared/seven Windows focused tests, full
three-host gates, retained consumers, assumptions and portable evidence reside
in `docs/specifications/windows/native-worker-factory-flags/`.

The actual retained-owner core is 503567976 bytes, SHA-256
`cf6535695c29c81e2154db9bdb7e92da5c8fe784140e93bfa0e8ef3fddbf196d`. Both ordinary
guests returnclass 13 success with retained value 1 and advance 496 turns to
unsupported NtSetInformationWorkerFactory class 2. Neither emulated guest
demonstrates successful exit. Full process support and whole-current-root
GUI/plugin/package validation remain incomplete; retained Assist Rust ABI 184
consumers are recorded separately.


## Dormant worker-factory idle-timeout requests (2026-10-19)

Class 2 accepts the measured installed native/WoW64 `LARGE_INTEGER` contract:
native64 exact length 8, WoW64 length at least 8, 4-byte alignment and an 8-byte
capture before typed handle/right 0x4 validation. Nonnegative values fail after
access checking. Negative values clamp to [-6,000,000,000,-10,000,000] signed
100 ns ticks (relative 600 s through 1 s); `i64::MIN` is handled without negation.
The optional normalized request is shared by aliases, preserves constructor
unknowns, and remains independent of classes 3/5/13/14. Failures preserve prior
state; cross-page guard consumption matches the native records. Active worker
scheduling is outside this dormant setter contract. Public Rust enum constructors
need the new field; opaque C API 1.14.0 and defaults are unchanged.

Evidence: 8,944 observations over four ABI profiles on one Windows ARM64 kernel,
14 rebound native corruptions rejected, a compiled 0-pass/3-failure regression,
six shared tests and seven native Windows tests, including actual NTDLL/WoW64
leaves and x86 20-byte return cleanup. Complete library selections: macOS
8037pass/0fail/2ignored, Linux 8031/0/2, Windows 7499/5/2 with exactly the five
established lowerer failures. C API 183 each, integration 544 on macOS/Linux and 4
on Windows, all-target compilation and selected retained consumers passed. Actual
retained-owner core: 503929600 bytes, SHA-256
`b912928105f461adf0bf338d7ade0815b1557f379d0fa21c2728a93856804835`. Both ordinary
ARM64 guests return class 2 status 0 and retain idle_timeout Some(-300000000),
then advance 359 turns: smoke2898814->2899173 and whoami2901099->2901458. The next
stop is unimplemented NtQuerySecurityAttributesToken (0x167). Neither guest exits
successfully; both native controls exit 0. Read-only final diagnostics capture
pseudo token handle -4 and requested WIN://SYSAPPID/WIN://PKG names. Full process
objective remains active until ordinary guests exit successfully. [Evidence,
assumptions and
limits](../../../../docs/specifications/windows/native-worker-factory-idle-timeout/README.md).


### Captured token security attributes

`NtQuerySecurityAttributesToken` uses a selection-time owned snapshot, including
all seven PHNT version 1 value types. Native and WoW64 share token rights and
name semantics while preserving their measured capture, buffer conversion,
alignment, guard, partial-zeroing and ReturnLength alias order. No guest request
queries a host token. The build 29683 four-ABI observation scope, 22656 native
rows, independent checker, bounded capture policy and validation state are in
`docs/specifications/windows/native-token-security-attributes/README.md`.
Successful ordinary-program exit remains a separate required validation result.

Validation: twelve shared / thirteen Windows focused tests; 22656 independent
native observations and 15 rejected native-evidence corruptions. Full selections
macOS 8049/0/2, Linux 8043/0/2, Windows 7512/5/2 (exact existing lowerer
failures), C API 183 each, integration 544 non-Windows /4 Windows and all-target
compilation. Retained ABI 184 linked consumers pass; actual core 506136090 bytes
SHA-256 `41fa4b161609e88a2bf24943be1755e0dea8bfb65cab1048f60e85e64e9c736f`. Both
ordinary guests pass this query with STATUS_NOT_FOUND/ReturnLength0 and continue
44004/64739 observer turns to NtTestAlert / NtQueryVirtualMemory class 3. No
successful guest exit; full process goal remains active.


### Owned native alert checks

`NtTestAlert` consumes a pending guest user alert with STATUS_ALERTED before
processing queued APCs. Otherwise it drains existing scheduler callbacks
and returns STATUS_SUCCESS, preserving interrupted register/stack context and
callback TEB writes. Native/Win32 queue arguments are not conflated: the guest
queue holds one-argument Win32 APCs, and three-argument native APCs from
`NtQueueApcThread`, `NtQueueApcThreadEx` and `NtQueueApcThreadEx2`. Reserve
objects, special APCs and APC flags are still unsupported.
`Thread.user_alerted` is owned Rust state initialized false; no guest call
invokes a host alert operation.
[Native observations, replay scope and validation](../../../../docs/specifications/windows/native-test-alert/README.md).

### Owned alertable context replacement

`NtContinue` validates the supplied architecture context before changing alert
or queue state. `TestAlert` uses its low eight bits (`BOOLEAN`). False resumes
without an alert check. True first applies the replacement context and removes
abandoned continuations, then consumes an existing guest user alert before
considering APCs. A consumed alert leaves the APC queue pending. Otherwise the
existing scheduler captures the replacement context, drains queued and appended
APCs in FIFO order, and restores that target. No synthetic wait or status
return overwrites the supplied result registers. Callback writes to guest TEB
memory remain observable. Both native-service and HLE context replacement use
the same stack-height/frontier rule for abandoned continuations.

An APC delivery owner at the replacement SP is discarded even when the target
PC exactly equals its interrupted PC. The dispatcher recognizes that owner by
its private API descriptor identity and active callback stack marker; ordinary checked-operation/retry frames
retain their existing frontier rule. Supplemental native controls cover a
callback's direct NtContinue(FALSE/TRUE), an empty remaining queue, and a user
alert created inside the callback. The abandoned callback does not return.

The public Rust `Flow` enum adds `ResumeAlertable`; the opaque C ABI and feature
defaults are unchanged. No guest call invokes a host alert or continuation
operation. The `NtQueueApcThread` family queues three-argument native APCs. The
native alert producers `NtAlertThread` and `NtAlertResumeThread` are still
unsupported.
[Native captured-context observations and validation](../../../../docs/specifications/windows/native-continue/README.md).


### Selected native directory identity diagnostics

A rejected selected directory now reports its selected path, parent path,
expected/captured name, captured type and existing-child flag. UTF-16 values
use escaped diagnostic rendering. The fixed-root/type/name/attachment checks,
permissions, capture operations and guest namespace policy remain unchanged.
This identifies which invariant failed during native runtime selection; it does
not reinterpret a captured symbolic link or case mismatch as a directory.
The added work is confined to the error path and is linear in the bounded
rendered UTF-16 extent. Public C ABI 1.14.0 and defaults are unchanged.

Native x64 CI previously failed this check before guest execution. The diagnostic
later showed that the session BaseNamedObjects entry there is a symbolic link. The
[verified alias projection](#verified-current-session-directory-alias-projection-2026-10-20)
handles it. The independent four-ABI case probe uses only query handles on fixed
roots and closes its temporary private directory handles; it establishes canonical-name
behavior on the development kernel without replacing the failing-host evidence.


### Allocation-wide virtual-memory region queries

NtQueryVirtualMemory classes 3/7 now expose allocation base/protection, native
legacy type or Ex flags, complete reservation size, process-private commitment,
partition 0 and preferred node. Native64 class 3 accepts 24 bytes and class 7 accepts 32;
WoW64 accepts 16/20 respectively. Complete pointer-sized fields are copied up to
48 native or 28 WoW64 bytes; the tail is unchanged. Native64 retains full declared
output probing before handle validation. WoW64 retains optional return-destination
capture and publishes 0 for kernel status failures. Other-process queries remain
an explicit frontier. No guest argument is forwarded to the host kernel.

Private commitment follows committed state runs. Read-only shared/pagefile views
carry no private charge. Copy-capable image/data views combine current writable
potential with acquired private page charge: an identical-value store counts,
and a successful write probe can acquire charge even when a later syscall check
fails. Guard faults acquire no charge before a write; the WoW64 shared-guard
alias can consume the guard and then complete its output write. Initial shared
writable PE sections have no private potential until explicit reprotection,
including a same-protection request. Initial image permissions use a distinct
internal path. Reserved pages of an initially copy-on-write pagefile view also
reserve private charge without requiring guest frames.

Private copy eligibility lives in an internal VMA interval set; pending/acquired
state uses private PTE bits, outside frame/permission fields. Mapping replacement,
unmap and release clear state; protect and remap preserve it; discard drops
acquired frames while retaining eligibility. Permission checks and raw shared
read-only checks precede acquisition. The ordinary warm untracked write keeps
the existing single combined flag branch. x86/WoW64 and ARM64 instruction-level
stores, cold/warm access, concurrent probes and mapping lifecycle are covered.

Explicit NtAllocateVirtualMemoryEx node0 preference belongs to a newly created
reservation. Commit into an existing reservation does not change its preference;
decommit/recommit retain it and release/reuse clears it. Public Allocation,
Mapping and Vma fields, C ABI 1.14.0, defaults and dependencies remain unchanged.
RegionInfo and basic page-run querying move to a focused sibling module while
retaining their existing public path through re-export.

The independent capture spans four ABI profiles on one Windows 10.0.29683 ARM64
kernel. It does not establish a separate x64 kernel. The compiled replay compares
1608 captured prefix/status/guard/access/fixed-field observations; it masks
allocation base/size/commit bytes because the guest fixture has different
allocations. Independent private/image/shared/reserved/NUMA lifecycle checks own
those quantities. Full source, native controls, selected targets and owning
consumer validation are recorded with their exact execution boundaries; complete
process support and current-root GUI/plugin/package proof remain separate.

[Region-query contract and evidence](../../../../docs/specifications/windows/native-region-information/README.md).

### Verified current-session directory alias projection (2026-10-20)

The current Windows x64 CI constructor rejection identifies a SymbolicLink entry
at `\Sessions\34651\BaseNamedObjects`, with the exact expected name and no
attached child. Its target is unknown in that trace. A private four-ABI native
probe independently establishes that following a directory link can yield the
same underlying object as a separately opened directory, while the parent still
enumerates SymbolicLink and OBJ_DONT_REPARSE returns 0xC000050B.

Selection now retains the bounded fixed directory handles until identity checks
finish. Two links of the current session can project to an independently captured
global directory: BaseNamedObjects to `\BaseNamedObjects`, only in a nonzero
session, and Windows to `\Windows`, in any session including 0. Every other alias
fails selection. NtCompareObjects must
return success for the pinned pair and a refreshed alias open; captured link
text/access must remain stable. The export is resolved only for this profile.
Mismatch, unavailable evidence, or changed authorization/case metadata fails
with an explicit diagnostic. No arbitrary native link target is opened.

The immutable namespace keeps SymbolicLink enumeration/query metadata and
attaches a separate resolved-directory identity. Directory opens and Win32
named-object ownership reuse the selected target Arc; DONT_REPARSE, type errors,
partial-directory uncertainty, counted-name grammar and the 63-reparse budget
remain enforced. The ordinary Directory type/name/attachment rejection remains
unchanged for captures without identity evidence. Native handles close before
publishing the guest namespace, including cleanup on acquisition errors.

A compiled pre-fix regression observes 0 passed/1failed. Three portable alias tests
cover canonical identity, unproven/wrong/duplicate pairs, missing capture/link
metadata, rights/case disagreement, partial enumeration, malformed suffixes and
reparse boundaries. A Windows-only acquisition test creates private temporary
parent/child/link objects, checks the actual adapter's positive identity and
0xC00001AC distinct-object rejection, and closes its handles. No public ABI,
feature default, dependency, guest permission or persisted schema changes.

This group does not assert that the actual CI alias resolves to the fixed target
until that lane executes it. Other alias profiles fail closed with captured
target/comparison context. Native probes use one build 29683 ARM64 kernel across
four ABI views. Retained Assist ABI 184 consumers and current-root ABI 272 products
remain separate; the larger same-host Linux/macOS/Windows objective is active.


### Read-only NT file metadata queries

`NtQueryAttributesFile` and `NtQueryFullAttributesFile` use guest-captured
OBJECT_ATTRIBUTES and counted names, then query authorized mapped host files or
selected installed DLLs. Native 64-bit basic output is 40 bytes; WoW64 basic
output is 36 bytes and preserves its four-byte ABI padding. Full output is
56 bytes in each view. Native output alignment is eight bytes; WoW64 alignment
does not constrain the copied destination. Fixed output spans are probed before
publication. WoW64 copies name, security and QoS headers, then reachable even-length
name bytes, before probing output; native callers probe output first. Native
security validation precedes QoS semantics and name-header capture. QoS tracking
mode validation precedes impersonation-level validation in both views. Times retain
100 ns FILETIME units since 1601-01-01; sizes are bytes.

NT DOS-drive paths preserve trailing dots/spaces and do not apply Win32 dot,
parent or repeated-separator normalization. Relative names require an owned
file/directory handle. An empty name uses a retained host File where available,
including after pathname replacement. Metadata-only handles keep the existing
path-identity limitation and explicitly reject detected replacement. Native
object-manager device/UNC names, alternate data streams, NUL device metadata,
and unrepresentable host pathnames remain explicit unsupported frontiers.

`host_filesystem=false` still denies arbitrary mapped files. Native-library
selection permits read-only metadata for DLLs and their MUI files under the
independently selected runtime directory, preserving the existing
canonical-containment check. It also permits the main executable and its `.config`
file, admitted child executables, the selected CLR files and `SortDefault.nls`.
WoW64 System32 requests use the selected 32-bit runtime view. A WoW64 MUI request
for System32 uses the native directory instead when the guest thread has disabled
file system redirection on a qualified build. No general host scope is
implied. The original selected basename spelling survives canonical validation
so OBJ_DONT_REPARSE can reject a filesystem link. Mapped/selected roots are
admitted namespace boundaries; host aliases used to choose them are outside the
guest query's component traversal. Concurrent external host renames/reparse
replacement do not acquire a new atomic-namespace guarantee here.

The Windows adapter marshals fresh host-owned NT arguments or uses a retained
host File handle. Guest pointers, handles, security descriptors, QoS and unchecked
flags never cross that boundary. Actual NTFS allocation sizes and all four time
fields are retained. Unix adapters use actual birth/access/write/change metadata
and `st_blocks * 512` bytes; directories expose no file-data size. Missing birth
time is explicit unsupported metadata, rather than an invented timestamp.
Uncaptured case folding is ASCII only; installed profiles use their captured
UTF-16 upcase table. Ambiguous fallback matches fail explicitly.

Native producer v10 contains 426 roles for each of two services over ARM64, x64,
x86 and x86-LAA on one Windows 29683 ARM64 kernel: 3,408 observations. Of these,
1,848 observations cover 231 controlled fault pairs per service/profile. The
compiled pairwise regression compares 1,386 emulated calls across three guest
architectures against that independently captured status/output-protection oracle. This is
not independent physical x64-kernel coverage. Earlier rejected harness builds
and the corrected supplemental root-handle range remain separate evidence.
Compiled regressions establish the absent-service baseline. Complete native
platform, linked-owner and ordinary-program results belong to this group's
validation ledger; implementing these queries does not establish full Windows
process support or completion of the wider Linux/macOS/Windows objective.

### Anonymous-pipe information

`NtQueryInformationFile` derives classes 4, 5, 6, 18, 23 and 24 from the guest-owned
anonymous pipe. Both endpoints share an opaque file index, including after
handle duplication or inheritance. The fixed pipe information describes a
byte-stream with queued completion. Local information reports the endpoint
role, quota in bytes, pending readable bytes and remaining write quota.
The connection state follows writer attachment and the final close of an
endpoint. The reader can drain queued bytes after the last writer closes.

The all-information query requires `FILE_READ_ATTRIBUTES` and a buffer of at
least 104 bytes. It publishes 100 bytes with an empty counted name and puts
the number of queued readable bytes in the embedded position field.

Classes 23 through 25 require `FILE_READ_ATTRIBUTES`. Their output address must
be four-byte aligned for native ARM64. WoW64 copies to unaligned addresses.
Class 25 returns `STATUS_INVALID_PARAMETER` for these pipes and leaves the I/O
status block untouched. A regular file returns the same status and publishes
zero bytes in the I/O status block. Native Windows build 29708 provides the
ARM64 and WoW64 controls for both permission and publication behavior.


#### Fixed records queried by name

On Windows, `NtQueryInformationByName` returns these native file records
from selected installed paths or explicitly mapped files.

| Class | Record | Bytes |
| --- | --- | ---: |
| 68 | FileStatInformation | 72 |
| 70 | FileStatLxInformation | 96 |
| 71 | FileCaseSensitiveInformation | 4 |
| 77 | FileStatBasicInformation | 104 |

Closed guests can query regular files directly under the selected system
directory. Absolute names and names rooted at a guest directory handle
resolve to a counted child name on a retained host directory handle.
WoW64 System32 uses the selected SysWOW64 view. Closed queries reject
reparsing and keep file-open and child-process grants under their existing
policies.

The dispatcher validates the caller's full output span and publishes only
the fixed record after a successful query. The status block carries the
completed status and byte count in the guest pointer width. A short buffer
returns `STATUS_INFO_LENGTH_MISMATCH` before either caller buffer is written.
A missing file publishes the lookup status and a zero count without changing
the data buffer. The record bytes come from the installed NTDLL on Windows.

[Microsoft file-information classes](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/nf-ntifs-ntqueryinformationbyname)

#### Installed file timestamps and time-zone information

`SystemCurrentTimeZoneInformation` (class 44) returns the process's captured
172-byte Windows time-zone record. The dispatcher checks the caller's
four-byte output alignment and both buffer spans. A short buffer writes only
the required length. On success, the time-zone record is written before the
optional length. Native ARM64 and WoW64 observations on build 29708
established this layout and publication order.

Installed Windows programs also read the current signed time-zone bias from
`KUSER_SHARED_DATA.TimeZoneBias` for UTC-to-local conversion. The installed
clock samples this fixed host field and publishes its complete
`KSYSTEM_TIME` record in the guest's read-only shared data on each clock
refresh. File metadata retains its UTC timestamps.

[Windows shared data layout](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntddk/ns-ntddk-kuser_shared_data)

`FileAllInformation` (class 18) uses a retained file handle for the numeric
metadata. The guest handle supplies the access mask and mode, and the guest
path resolver supplies the name. The caller must provide at least 104 bytes.
A short name buffer returns `STATUS_BUFFER_OVERFLOW`, reports the full UTF-16
name length, and copies as many complete code units as fit. Native ARM64 and
WoW64 controls on build 29708 confirmed that otherwise valid handles can
return this record without a particular file access grant.

[Microsoft FileAllInformation layout](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/ns-ntifs-_file_all_information)


## CSR qualification on the updated ARM64 kernel

One finite build predicate admits the selected ARM64 CSR metadata. This group
covered Windows 10.0 builds 29683 and 29695 in session 0; the predicate now also
admits builds 29698, 29704 and 29708. ARM64 build 26200 in session 2 and AMD64
builds 20348 and 26100 have their own connection profiles.
Frozen native observers on 29695 confirm the PEB/getter identities, full 1 MiB
readonly SharedSection geometry, client USER views and request/reply layouts.
The primary projections, arithmetic, assumption register and reproduction inputs
are in docs/specifications/windows/native-csr-kernel-profiles/README.md.
This does not extend other native profiles, physical AMD64 admission, generic
CSR services or complete installed-library startup. Original fault fixtures,
assertions and execution limits remain unchanged.

## NLS qualification on Windows 29695

Initialization and query-only MUI admit Windows 10.0 builds 29683 and 29695
through one NLS-specific predicate shared by acquisition and dispatch. That
predicate now also admits ARM64 builds 29698, 29704 and 29708. Initialization
additionally admits ARM64 build 26200 and AMD64 builds 20348 and 26100. MUI
queries admit those three builds only for ARM64 guests on 26200 and for x64
guests on 20348 and 26100.
Independent native controls establish equivalent output, guard, mapping,
protection and query behavior on the updated ARM64 kernel. Corrected x86
controls use the observed three-slot `RET12` ABI; original producers remain
unchanged. Three fresh captures correlate payload generation with the shared
language count. Independent main/thread and resource controls also qualify
the existing guest-owned WoW64 companion state on ARM64 kernel 29695, allowing
the x86 installed-leaf checks to run. Sources, hashes, exact counts, bounded memory arithmetic and
assumptions are recorded in
docs/specifications/windows/native-nls-build-29695/README.md.
Other native build profiles, cache mutations and complete installed-library
execution are separate boundaries. The original hardware-fault fixture and
execution limits remain unchanged.

Selected macOS/Linux suites each pass 22 NLS, 8 MUI and 7 WoW64 tests; native
Windows passes 30, 13 and 7, plus 39 namespace tests. Complete C API suites pass
191 tests on every host, with no ignored cases. The unchanged original hardware
fault fixture completes its ARM64 case, then the x86 case reaches an unqualified
ProcessImageInformation copy on kernel 29695. Overall fault-fixture completion
and the wider installed-library objective remain unproven.


## ProcessImageInformation on ARM64 kernel 29695

The installed class 37 query admits captured ARM64 Windows 10.0.29695 alongside
29683. It now also admits ARM64 build 29698 for every caller, 29708 for ARM64 and
x86 callers, and 26200 for ARM64 callers.
Copy-group and guard policy still follows captured kernel identity,
not caller ISA or spoofed guest version. The AMD64 20348/26100 profiles and
built-in policy are unchanged. Four native process views contribute 2800 new
matrix calls and 45 image profiles; separate suspended-child controls qualify
directory presence independently of PE flags. Full replay retains 7708 query
rows, 126 image profiles and 20 suspended-child profiles across four kernels.
The native observer, metadata encoder, masks, rights, allocation bounds and
unqualified image-state behavior remain unchanged. Sources, byte identities,
exact counts and assumption PI95-A1 are in
 docs/specifications/windows/native-process-image-information/README.md.

The unchanged hardware-fault fixture completes ARM64. x86 advances beyond
class 37, then stops at class 63 fault reporting after an earlier access violation
at PC 0x4b314477. The earlier fault requires tracing; full exception continuation
and the overall Linux/macOS/Windows installed-library objective remain incomplete.

The selected process-query suites pass 24 cases on macOS/Linux and 28 on native
Windows, including the installed native/WoW64 leaf. Complete C API suites pass
191 on every host; all 17 pure projection checks also pass on each host.
No selected case is ignored. These are combined-frame library/C API checks;
linked current-root shipping qualification remains separate.


## WoW64 CSR BASE startup on ARM64 kernel 29695

`NtWow64CsrClientConnectToServer` now models the measured pure-x86 BASE
connection using five stdcall arguments and a scalar byte count. The installed
leaf owns its `RET20` cleanup. Admission binds both immutable process-owned
WoW64 and selected CSR kernel/session metadata; guest version fields cannot
select another native profile. No caller request reaches host CSR.

The first connection owns a private peer, a 65536-byte shared client view,
a readonly 1048576-byte selected section reservation with 20480 committed
bytes, and an ALPC port. Native64 PEB publication precedes the Boolean store;
x86 PEB publication follows it. First-call buffer faults retain two unmapped
Section handles per attempt. Boolean faults preserve the connection and native
PEB, and retries complete the pending x86 publication. An initial readonly
buffer succeeds; a connected successful-size call requires buffer writeback.
This group measured ARM64 native kernel 10.0.29695/session0 and BASE server 1. The
bounded model now admits BASE server 1 on ARM64 builds 29695, 29698 and 29704, on
29708 in sessions 0 and 1, on 26200 in session 2, and on AMD64 builds 20348 and
26100. It rejects other profiles explicitly.

Independent native controls contribute 31 fresh/retry cases and 38 returns,
plus 336 repeated calls across pure and CHPE process families. Sources,
artifact identities, exact mapping arithmetic, copy order and assumptions
WC1-WC3 are in
`docs/specifications/windows/native-wow64-csr-connect/README.md`.
The native Windows gate passes all 11 CSR cases, including the actual installed
x86 leaf. The unchanged original hardware-fault fixture completes ARM64 and
advances through the x86 CSR connection, then stops at unimplemented
`NtQueryInformationProcess` class 26 (`ProcessWow64Information`). Its source,
executable, assertions and budgets remain unchanged. Full fault-fixture and
Linux/macOS/Windows installed-library qualification remain incomplete.

Final macOS/Linux CSR filters each pass 10 cases; complete C API filters pass 191
on all three hosts. The tail-ordinal check passes on all three, as does the
portable evidence verifier. All listed selected gates have zero failures and
ignored cases. Initial broad filters retain their original nonzero verdicts:
1476/1 macOS, 1470/1 Linux, 1602/3 native Windows (passed/failed). The stale
tail assertion was corrected and rerun; the other native failures are the
class 26 fixture frontier and a volume replay whose frozen flags 0x00020020 differ
from a direct native 29695 result 0x00220020. Those remaining failures prevent
a full-green Windows or shipping-runtime claim.

### Owned ProcessWow64Information

Class 26 now reports the existing guest PEB32 for x86 and zero for a 64-bit
self-process. Native64 and WoW64 retain their independently measured alignment,
length, handle-right, alias, guard and write-order behavior; failed lengths remain
untouched. The [native build-29695 record](../../../../docs/specifications/windows/native-process-wow64-information/README.md)
contains 2,522 native cases across ARM64, x64 compatibility and default/enabled/
disabled CHPE x86. Replay rebases only explicitly identified PEB32 output bytes.
Foreign-process identity and unknown installed native architecture stay explicitly
unsupported. These observations do not qualify every Windows kernel/profile or
complete the broader host-library-backed process objective.

### Permanent ProcessExecuteFlags setter

Class 34 NtSetInformationProcess now implements the measured rejection path for
the existing permanent-NX guest profile. Native64 and WoW64 share alignment,
exact size and exact pseudo-handle validation, but WoW64 retries a reached input
read guard and classifies its actual flags. Query state and page permissions
remain unchanged. The [native setter record](../../../../docs/specifications/windows/native-process-execute-flags-set/README.md)
binds 5286 independent calls across native64 and pure/CHPE x86, plus eight
full-width native64 handle boundaries. Mutable/default DEP and ATL behavior
remain unfinished requirements for full process emulation.


## Opening retained guest thread objects (2026-10-28)

`NtOpenThread` now resolves the current or retained peer thread in the guest
object namespace. PID zero selects lookup by TID; an explicit PID must match
its owner. Exited objects remain discoverable while handles or waits retain
references. Generic and implied rights, independent per-handle grants and
inheritance come from one shared model. Missing native access capture refuses
opening rather than inventing a grant. The new export family is appended, so
previous ordinals and trap addresses remain stable.

Native64 and WoW64 use distinct measured input/output probe order. The native
adapter creates and joins a private default-security thread, retains its native
handle during four fixed access controls, and closes every handle. Host
impersonation is not accepted as the captured primary subject. Guest addresses,
IDs, handles, masks and syscall numbers never reach those host calls.

The [thread-opening record](../../../../docs/specifications/windows/native-open-thread/README.md)
binds the complete C producer, 870 retained ARM64-host observations, the 867
case replay, three explicitly bounded asynchronous-release observations, and
native AMD64/WoW64 CI collection. Dedicated installed-leaf tests verify native
and x86 service entry, caller state, guards, handle identity and RET16 cleanup;
repeated native capture checks handle-count conservation.

The `f3fc7b6a` baseline's unchanged installed ARM64 CMD passes its NtOpenThread frontier and
stops at `NtSetInformationVirtualMemory` (`0x1B0` on build 29695), exiting 125
before stdout. Native CMD emits the requested marker and exits 0. Full
Linux/macOS/Windows installed-library process support, Windows child-process
namespaces, custom thread security and subsequent kernel services remain
unfinished requirements.

`NtSetInformationVirtualMemory` class 0 now validates guest ranges and process
operation rights, with separate native64/WoW64 capture order. Flag1 performs
best-effort guest working-set population without changing commitment or target
guards/protections; flag0 does not insert pages into the guest working set.
The [native prefetch record](../../../../docs/specifications/windows/native-memory-prefetch/README.md)
binds the immutable native producer, 1026 retained build 29695 observations,
822 selected class0/invalid-class replay cases, LastError8 on WoW64 conversion
allocation failure, and six-argument installed-leaf/RET24 verification. The 204
exploratory observations for other declared information classes remain explicit
frontiers. No guest request reaches a host kernel memory-prefetch operation.

The subsequent installed ARM64 CMD comparison passes class 0 prefetch and reaches
`NtOpenKey: registry key outside selected runtime snapshot`. Emulation exits 125
before stdout; native CMD emits the marker and exits 0. CMD's source hash is
unchanged. Local selected replay, working-set/ordinal, CLI, C API and all-target
checks pass on macOS, Linux and Windows; the prefetch record separates those
results from independent AMD64-kernel qualification and full application
compatibility.

Independent AMD64 build 20348/26100 controls further distinguish class 0 flag1:
20348 rejects it with `STATUS_INVALID_PARAMETER_5`, while 26100 and the retained
ARM64 kernel admit it. The model uses captured native kernel identity, never
guest-visible version settings, for this capability. Both new retained corpora
are replayed on every host, bringing selected prefetch coverage to 1918 rows;
uncaptured native flag1 profiles remain explicit frontiers.

Final source`24c0f7ec` passes both complete native AMD64 jobs in
https://github.com/HexRaysSA/rax/actions/runs/40636977605, including fresh
prefetch observations, installed leaves, the whole original hardware-fault
fixture and CLI/write regressions. The prefetch specification records both LF
and Windows-checkout CRLF producer hashes and the final artifact digests. The
subsequent provenance-only commit leaves all qualified code and fixture inputs
unchanged. The broader matrix and full Linux/macOS/Windows objective remain
separate and unfinished.


The opening-grant consumer audit also fixes built-in `ResumeThread` to accept
`THREAD_RESUME` (`0x1000`) as well as `THREAD_SUSPEND_RESUME` (`0x2`). Suspension
continues requiring `0x2`. Eighteen independent ARM64-host specific/generic
controls are replayed through NtOpenThread and both existing Win32 consumers,
including LastError and final counts. The native handle-conservation test uses
an isolated child test process so unrelated concurrent handle activity cannot
invalidate its count. The opening service and public/private ABIs are unchanged.


## Captured primary-user hive (2026-10-28 UTC)

Installed Windows profiles acquire the captured primary SID hive's canonical
name, root values and child count through fixed query-only native acquisition.
The SID name and its measured native alias share one immutable guest key; a
selected policy route remains owned by open handles after catalog replacement.
Uncaptured nonempty descendants remain explicit frontiers. Native and Win32
controls establish absence for a missing selected hive and its descendants.
Aliases and policy references charge shared records once against existing budgets.
No guest name or handle reaches a host registry service.

The specification and immutable native producers are retained in
`docs/specifications/windows/native-primary-user-hive/README.md`. Final local
checks pass 8/8/10 targeted, 103/103/151 registry and 8/8/10 CLI tests on
macOS/Linux/native Windows ARM64, with 191 C API tests and all-target compilation
per host. macOS strict production Clippy passes; Linux uses translated x86-64.
Independent native AMD64 source qualification passed on Windows 2022 and
Windows 2025 at source `b821fec8816540fd3312c99947c5192870837028`, run 40646336571.
Both jobs retain the entire original hardware-fault fixture and budgets, along
with fresh primary-hive observations, installed capture and CLI/write gates.
All local post-integration checks pass on the three hosts. The next commit is
provenance-only; the qualified runtime, test, fixture and workflow bytes remain
unchanged. The broader matrix run 40646462978 remains incomplete.

Actual unchanged ARM64 system CMD passes the hive open and reaches unsupported
guest `NtQueryKey` (0x16), exiting 125 before stdout; native CMD exits 0 with its
marker. Its image retains SHA-256
`d0f47e2d32ab33e593e5b49592d3dcfa3c8c5f9f9b345d512ef7269bca6b481a`.
The final local CLI has SHA-256
`ee734443d98cca3ab528e8b27af7f71f4ad02e0f14a74878a0cc513dfaa8feba`.
Host `NtQueryKey` acquisition is separate from the guest `NtQueryKey` service. The
guest service was added later and answers from captured records, as the next
section describes.
The existing selected-registry MAXIMUM_ALLOWED read cap also differs from native
full grants; the specification retains that measured limitation. Public C API
1.15.0 and its header are unchanged. Full process, installed Assist, GUI, real-IDB
and package qualification remain open.


### Registry key-body handle tags

Guest `NtQueryKey` now implements class 7 from guest-owned key-body state.
Native64 selected shared keys retain tags 0; x86 opens retain the measured
registry-view tags (default 400, explicit64 100, explicit32 600). Duplicate
handles share that state, and low handle bits do not alter it. Five-argument
native dispatch and an appended synthetic export preserve preceding ordinals.

The handler follows recorded output/result-length validation, nonzero-grant
requirements, short-buffer statuses, aliases and one-shot guards. WoW64 converts
outputs not aligned to eight bytes through initialized private scratch; copy-out
uses the measured key-query store profile described below. No guest registry
operation is forwarded to a host registry service. `NtQueryKey` now also answers
the other admitted classes for keys whose information records were captured at
startup, and class 3 for the MACHINE root. A key without a captured record still
ends as an unsupported operation. This is not full CMD/process completion.

The retained native captures, PE/hash proof, failed controls, fresh CI producer,
portable replay and installed-NTDLL commands are documented in
`docs/specifications/windows/native-query-key/README.md`. The corrected local
macOS/Linux/Windows qualification passes 5/5/6 targeted, 130/127/157 registry,
3/3/5 neighboring conversion, 20 object, 8/8/10 CLI and 191 C API tests, plus
all-target compilation. macOS/Linux production Clippy and three Python provenance
tests pass. NativeWindows29695 includes fresh four-ABI replay and installed leaves.
Both physical AMD64 jobs pass in run 40667473190, including fresh replay,
installed leaves, unchanged whole hardware-fault fixture and CLI regressions.

Unchanged installed ARM64 CMD now gets past class 7 and stops at the next native
service frontier, `NtOpenKeyEx` (0x12b), exiting 125 before stdout. Native CMD
exits 0 with `RAX_QUERY_KEY_CMD\r\n`. Neither whole-CMD completion nor broader
process completion is claimed.


The independent physical AMD64 run exposed a short-copy-order mismatch; the
assertion was retained and v5 measured later-page controls on 20348/26100 and
ARM64. The dedicated key-query adapter now preserves AMD64 tail-first word
stores through 8 bytes and head-first qword stores through 16, with captured
larger-copy behavior retained. Its portable tests replay 15360 retained v2 cases
and 19872 retained v5 cases, selecting the captured kernel identity explicitly.
Ten frozen data files and a provenance manifest bind the added cases to their
native producers and binaries. Corrected macOS/Linux gates pass 5/5 targeted,
130/127 registry, 3 neighbor conversion, 20 object, 8 CLI and 191 C API tests,
all-target compilation and production Clippy. NativeWindows29695 completes
its CLI/C API/all-target checks too. Both independent AMD64 jobs pass. The older
end-relative processor-export guard is repaired to retain its ordinal assertions
after later appended families. No whole-process completion is claimed.

### Extended key opens and the fixed System policy snapshot (2026-10-28)

The appended four-argument `NtOpenKeyEx` family shares immutable key selection
with `NtOpenKey`, preserving all preceding export names, ordinals and trap RVAs.
The fixed per-primary-SID System policy subtree joins the existing Safer route;
known absence, captured native aliases, aggregate budgets and handle-owned
snapshot lifetime remain distinct from uncaptured registry paths.

Native controls on build 29695 cover ARM64, x64, x86 and x86-LAA. The v3/v5/v7
replay checks 18492 native-equality calls and 68 explicit namespace frontiers,
retaining 128 additional sibling-name calls as exploratory evidence. It covers
output/attribute/name capture, guards, conflicting views, invalid relative
roots, all four backup/restore privilege profiles, grants, tags and handle
lifetime. Returned native handles and addresses are normalized separately from
defined writes. Ordinary `MAXIMUM_ALLOWED` still has its documented read-cap
versus native-grant difference; no complete grant parity is claimed.

The native user-mode link diagnostic distinguishes OpenOptions bit8 from
`OBJECT_ATTRIBUTES.Attributes` bit 0x100 (`OBJ_OPENLINK`). Link-source metadata
remains uncaptured and produces an explicit frontier. Source/producers,
compressed unchanged observations, provenance checks, reference copies,
reproduction commands, assumptions and exclusions are documented in
`docs/specifications/windows/native-open-key-ex/README.md`.

An instrumented prototype passes the earlier System-policy open and identifies
`NtOpenKey` for `\Registry\Machine\SOFTWARE\Microsoft\AppModel\Lookaside\machine`,
with desired access 0x80000100. The final CLI independently stops at an uncaptured
`NtOpenKey`, exiting 125 before stdout while native CMD prints its marker and
exits 0; its exact key name has not been re-inspected. This is measured
advancement, not CMD completion. That final CLI has SHA256
`9da83b64fc680a57815a7a528cc4b37d59f38f53d0dccc55839e118936c3d17a`; source and both executable hashes remain unchanged across
this run. macOS/Linux full library gates pass 8771/8761 tests, each with two
existing ignored tests; their 191 C API tests and all-target checks pass. The
Windows focused/fresh, registry, CLI,191 C API and all-target checks pass. Its
unfiltered library gate recorded 8076 passes, one live-volume fixture failure
and two existing ignored tests. The separate volume fixture correction passes
all seven focused checks on Windows/macOS/Linux, retaining all 1056 observations.
Installed-Assist/package results remain separate open gates.

### Captured kernel identity for odd registry key names (2026-10-28)

Independent AMD64 acquisition in run 40689391666 completed on native kernels
20348 and 26100; both initial fresh replays failed on odd key-name length.
Those kernels return `STATUS_OBJECT_NAME_INVALID` (0xC0000033), whereas the
retained ARM64 profile returns `STATUS_INVALID_PARAMETER` (0xC000000D).
The open-only selector uses captured native machine/build data and preserves
native64 versus WoW64 validation order. Unknown native identities produce an
explicit unsupported result for this distinction. Built-in behavior and
`NtQueryValueKey` descriptor validation remain unchanged. Retained AMD64
artifacts, compressed matrices and provenance checks live beside the ARM64
controls under `docs/specifications/windows/native-open-key-ex`.

The corrected retained replay checks 46264 native-equality calls and 136 explicit
namespace frontiers across ten ABI/kernel views, with 320 sibling calls retained
as exploratory data. macOS/Linux/Windows focused checks pass 9/9/10 and registry
checks 141/138/169; CLI and all-target gates pass on all three. Complete library
gates pass 8775 on macOS and 8765 on Linux, each with zero failures, two existing
ignored tests and zero filtered tests. Native Windows complete-library and
fresh independent AMD64 results remained open at that source publication.

### Final extended-key qualification (2026-10-28)

Runtime source864523b57256d3fd90e505996c624b731c628d4a passes complete
no-default-feature library gates 8775/8765/8081 on macOS/Linux/Windows, with
zero failures, two existing ignored tests per host and zero filtered tests.
Native Windows takes 2046.48s of test execution. All three hosts pass targeted,
registry, CLI,191 C API and all-target checks. The Linux x86-64 container runs
through translation on an ARM64 physical host.

Both fresh physical AMD64 jobs in run 40700723530 pass on that exact runtime
source, including 12000 order/view cases plus 1920 privilege cases per host,
installed leaves, unchanged whole hardware-fault fixtures and CLI/native-write
regressions. ZIP digest/CRC and producer/receipt/compiler/PE/stdout chains are
verified. The two archive SHA256 values and complete scope are recorded in
`docs/specifications/windows/native-open-key-ex/README.md`. This final record
changes only Markdown; qualified runtime/test/fixture/workflow sources are
unchanged.

The qualified CLI has SHA256
`245691396fdfadcaed8abeebbe82616e29aaeb651e9584943e30e29a297d7689`.
Unchanged installed CMD still has SHA256
`d0f47e2d32ab33e593e5b49592d3dcfa3c8c5f9f9b345d512ef7269bca6b481a`.
Native CMD exits 0 with `RAX_OPEN_KEY_NAME_PROFILE\r\n`; emulation exits 125
before stdout at uncaptured `NtOpenKey`. The current-source inspector, using
the same arguments and qualified core archive, directly observes
`\Registry\Machine\SOFTWARE\Microsoft\AppModel\Lookaside\machine`, access
0x80000100, attributes 48 bytes/root0/flags0x40 and name Length126/Maximum128bytes.
All selected source/compiler/archive/inspector/CMD hashes remain stable.
Independent native fixed-key queries return STATUS_OBJECT_NAME_NOT_FOUND;
all three requested views report absence on this ARM64 host. The AppModel
snapshot change, full CMD/process execution and installed Assist/package
qualification remain open.

### AppModel machine registry snapshots (2026-10-28)

Installed selection captures the fixed
`\Registry\Machine\Software\Microsoft\AppModel\Lookaside\machine`
subtree independently through Win32 registry views 0x100 and 0x200. Native
root not-found is retained per view; other acquisition errors abort. Both
views share the existing 4096-value/16MiB aggregate and a1024-key/1MiB path
metadata bound. No guest name, access mask or handle reaches a native registry
operation. Selected values and descendants remain immutable.

Retained native controls cover ARM64 kernel 29695 and physical AMD64
kernels 20348/26100:640 ordinary/extended opens across ten executable views.
Native64 NT opens ignore view bits. WoW64 absolute opens select the default32
or explicit32 snapshot, or 64 for 0x100; conflicting bits remain invalid.
Relative opens retain their root view except for the measured explicit32
request from a64-bit root. Handles retain their original immutable pair after
catalog replacement and duplication, including the opposite-view transition.
The earlier universal-retention summary is corrected against the raw canonical
name records.

Present AppModel mapping remains an explicit inference from inherited SOFTWARE
redirection and the measured CurrentVersion control; AppModel itself is absent
on all captured hosts. Native64 body tags remain zero. WoW64 AppModel body
tags are explicitly uncaptured rather than assigned the existing shared-key
formula. Key-query validation still precedes that boundary, and unsupported
metadata does not publish invented bytes through an aligned or converted buffer.
Producers, original captures, independent provenance tests and implementation
limits are documented under
`docs/specifications/windows/native-appmodel-registry/`.

The prefix-corrected candidate passes complete-library gates 8783/8773 on
macOS/Linux, with zero failures, two existing ignored tests per host and zero
filtered tests. Focused/registry/object/CLI/CAPI counts are 8/149/8/8/191 on
macOS and 8/146/8/8/191 on Linux; both all-target checks pass. macOS strict
production Clippy and 12 workflow-policy checks pass. Four direct CLI/native
program comparisons per Unix host also match stdout and exit 0 without a
separate sysroot, including a shell launching an external program. Those
comparisons use the default host-service mode, while existing closed-runtime
tests separately exercise installed glibc/libm or the dyld shared cache.

The first Windows installed-library CLI run exceeds its unchanged60s child
deadline; the exact same test/source/CLI subsequently passes in 51.18s. Both
records remain retained. Corrected-source native Windows qualification and
current-source installed CMD observations are recorded below. Full CMD/process
execution, installed Assist/GUI/real-IDB and final-package qualification remain
open.

The current corrected-source Windows filtered gates pass 11 focused, 180 registry,
8 object, 10 CLI and 191 C API tests plus all-target checking and CLI build. Its
complete-library gate passes 8092 tests, with zero failures, two existing ignored
tests and zero filtered tests, in 991.78s. The CLI SHA256 is
`acb37a7b351b4ae5f437923578f7890639111db41eede415de483fa2b9a8a8d5`.
Current-source inspection advances the prior machine-root boundary to
`\Registry\Machine\SOFTWARE\Microsoft\AppModel\Lookaside\user`,
access 0x80000100, attributes 48 bytes/root0/flags0x40, nameLength120/Maximum122bytes.
Native CMD exits 0; emulation exits 125 before stdout. Independent read-only
native64 and Win32 view queries report both leaves absent on this host, with
balanced 117/117 process handles. The current core archive has SHA256
`3bef76cff4ff19ac892b292a2df897d94f03a2ea9694290306602464b2d8a9f1`.
The sibling user-root snapshot and full CMD/process/installed-product
qualification remain open.

### Sibling HKLM AppModel user selection (2026-10-28)

This group separated the fixed HKLM `machine` and `user` leaves of the selected
AppModel catalog in both Native64 and Wow32 views. The catalog now also holds the
`Packages` leaf. All six immutable trees share the existing key/path and value
budgets; no guest registry operation is forwarded
to the host. Capture aborts on non-not-found errors in any slot. Handle-owned
catalogs preserve the original leaf as well as its paired view through duplicate
and relative opens after replacement. The leaf named `user` is not HKCU.

The frozen native ARM64 producer and all 14 original machine/user query results
are retained as `probe-user-v1.py` and `user-capture-v1.zip` under the AppModel
specification. Present-root native mapping remains unknown under assumption AM3;
existing measured view controls and distinct controlled guest trees exercise the
same inherited routing contract. WoW64 body tags remain explicitly uncaptured.
Earlier machine-only qualification counts above do not qualify this revision.

The sibling-root candidate passes macOS ARM64 serial library testing with
8785 passes, zero failures, two existing ignored microkernel tests and zero
filtered tests. Translated Linux x86-64 passes 8775 with the same failure,
ignore and filter counts. Focused/registry/object/CLI/CAPI gates pass
10/151/8/8/191 on macOS and 10/148/8/8/191 on Linux, with all-target checks
and five provenance tests on both. macOS strict production Clippy and 12
workflow-policy tests pass. Completed validation outputs are archived,
verified and removed.

Native Windows ARM64 passes 13/182/8/10/191 selected gates. All-target/build,
provenance and actual CMD comparisons complete. Its serial complete-library
gate passes 8094 tests with zero failures, two existing ignored microkernel
tests and zero filtered tests, in 2597.34 s; all frozen inputs remain unchanged.
CLI SHA-256
`a5dc985654bddefeb2824c03d0192b1e95f39d1538e7fd6964c5b3a445354b7d`
advances unchanged installed CMD to an uncaptured `NtOpenKeyEx` for
`\REGISTRY\MACHINE`, access `0x02000000` (`MAXIMUM_ALLOWED`) and options 0.
Native CMD exits 0; emulation exits 125 before stdout. The guarded current-core
inspector confirms a 48-byte attributes structure, root 0, flags `0x40` and
name Length/MaximumLength of 34/34 bytes. Fixed machine-hive root metadata and
rights remain the next boundary.

Separately, a parallel Darwin slice exposes three tracing transport/lifecycle
failures in unchanged source. The successful serial gates do not establish
concurrency or complete Linux/macOS/Windows process execution. The AppModel
specification preserves the separate passing and failing source frames.
The published baseline's native macOS 27 integration job also records 371
passes and six code-signing/ptrace parity failures, across ARM64 and x86-64
fixtures. Their cause remains unknown; this Windows registry change does not
qualify those native Darwin paths.

### Fixed MACHINE-root selection and retained routes (2026-10-28)

Selection captures the actual fixed `\Registry\Machine` root header, values,
canonical name, maximum-access ceiling and security-access result through
owned native handles. Capture errors abort selection; the root is not an empty
synthetic key. Native handles close before guest execution. Ordinary root
`NtOpenKey`/`NtOpenKeyEx` grants use that captured ceiling and the independently
measured generic mappings. Other selected keys keep their prior access rules.

A root handle retains immutable routes to already selected fixed subtrees and
both AppModel catalogs. Duplicate handles and relative opens preserve those
records after namespace replacement. Unknown descendants remain unselected;
recorded absence remains not-found. Root values share the existing aggregate
value/byte bounds, and route references do not charge those values twice or
retain cycles. Adding another selected tree replaces the namespace's root
record while existing handles keep their original routes.

The native corpus under `docs/specifications/windows/native-machine-hive/`
contains 516 ordinary-open and relative-open controls on kernel 29695, covering
ARM64, x64 and x86 process ABIs on Windows on ARM. It establishes distinct
WoW64 root/self-open/NLS-descendant tag rules; it is not AMD64-kernel evidence.
The existing Windows CI job captures fresh root controls and replays them
through guest dispatch, alongside Windows-only acquisition and closure tests.
The owning complete library passed on macOS (8,800 tests), Linux (8,790 tests)
and native Windows on ARM (8,111 tests), each with zero failures and two ignored
tests. Windows also passed the three native acquisition tests, 191 C API tests,
the all-target check and ten Windows CLI tests; all 6,393 audited inputs were
unchanged. Installed ARM64 CMD passed the MACHINE-root open and then stopped
at the unselected relative `Software\Microsoft\Command Processor` key, before
its expected echo output. Fresh AMD64-kernel controls, other-kernel and
installed-product qualification remain separate gates.
AppModel body tags for WoW64 remain unsupported. Key information classes other
than 7 are answered only for keys with captured records, and class 3 also for the
MACHINE root. This change does not establish complete process execution.

### Fixed Command Processor headers and retained paired views (2026-10-29)

Installed selection captures the fixed machine CMD leaf through both Win32
views, then captures the same suffix below the validated creator SID after its
primary hive and policy selection. Captured canonical identity, values, child
count, ordinary maximum access and security-access status stay immutable.
Missing-name and missing-path results remain distinct. No guest name reaches a
host registry operation, and native handles close before execution.

The common view catalogue preserves AppModel's existing selection behavior.
MACHINE and creator-hive handles retain both CMD views across namespace
replacement and handle duplication. Explicit physical machine paths and
asymmetric empty-name WoW64 reopens follow the native state closure rather than
an unconditional view switch. Present AppModel body tags remain uncaptured.

The six producers and retained corpus under
`docs/specifications/windows/native-command-processor/` cover 1,144 NT opens
and reopens on kernel 29695 across ARM64/x64/x86, including all reachable
self-open states. The current user's leaf is absent in that context; a present
user leaf is implemented and controlled-fixture tested without claiming an
independent native present-user result. The owning library, native Windows
adapter, fresh AMD64 corpus and actual CMD comparison are separate gates.

### Complete fixed Command Processor subtrees (2026-10-29)

Installed acquisition enumerates every bounded descendant of the fixed CMD roots.
These are the machine, system and per-user `Command Processor` keys; the machine
and per-user keys have both registry views. Each node owns its observed canonical
identity, raw values, complete child map and access profile. Native parents close before
descendant opens. Shared aggregate key, depth, path and value budgets also
cover pending sibling names. Partial-header fixtures remain explicitly partial.
Redirecting descendant aliases outside the captured parent fail acquisition.

The independent producer and corpus under
`docs/specifications/windows/native-command-processor-tree/` retain 7,040
relative/self/missing-name opens from ARM64/x64/x86 on kernel 29695. Portable
dispatcher replay passed every row after handle duplication, original-handle
closure and namespace replacement. Six model tests cover per-node grants,
physical-path classification, malformed trees and aggregate bounds. The
existing Windows CI runner captures fresh subtree data and requires replay
through the actual installed snapshot; no additional CI job is introduced.

The preceding header/view candidate completed its Windows library gate with
8,121 passed, zero failed, two ignored and zero filtered tests; all 6,411 inputs
were unchanged. Its unchanged installed ARM64 CMD still stopped before stdout
at relative `KnownPackageManagers` below the machine CMD key. This request is
the subtree change's measured regression target, rather than evidence that
the new executable completes CMD. Native acquisition, actual CMD and complete
platform qualification of this subtree change remain separate gates.

Fresh AMD64 header/view controls from CI run 40800064800 exposed a fixture
classification error for the native `Wow6432Node` spelling. Case-independent
physical-view classification and the retained AMD64 corpus now cover that
failure on every host. Raw native report hashes and the creator-name projection
remain recorded. This fixture correction does not change product registry
case-folding policy.

### Ordered child metadata and class-0 key enumeration (2026-10-29)

Fixed MACHINE acquisition retains immediate child names and FILETIMEs in native
index order. Complete Command Processor acquisition retains the same ordered
metadata at every captured node in both machine/creator-SID views. Lookup maps
remain ordinal-folded maps; their sort order does not select enumeration index.
Ordered records are immutable and owned by key objects, surviving duplicated
handles and replacement of the selection namespace. No guest request forwards
an HKEY or a path to the host registry.

Each supplied enumeration must match its captured child count and component
bounds, with no ordinal duplicates. Complete CMD child maps must agree with
those names. The shared budget traversal counts aliases once and bounds ordered
metadata separately to 2,048 child records and 1 MiB of name/FILETIME payload.
Unknown metadata remains distinct from an empty list. Native capture compares
ordered names/times and values twice plus parent metadata before/after; this
establishes bounded per-key acquisition, not an atomic whole-registry snapshot.

`NtEnumerateKey` adds a six-slot tail export without moving preceding synthetic
exports or syscall slots. Class 0 implements required sizing, complete and
partial UTF-16 names, FILETIME, rights checks, end of enumeration and native
probe ordering. Native partial odd capacities zero the remaining half-WCHAR
byte. WoW64 realignment preserves caller buffer tails and the measured copy-back
ordering after native failures. The scalar capacity is bounded before allocating
conversion storage; uncaptured copy profiles remain explicit unsupported.
Valid class-1/class-2 payloads and unselected metadata remain explicit
boundaries. A known zero child count can end enumeration without inventing
names or timestamps.

The producers and retained corpus under
`docs/specifications/windows/native-key-enumeration/` cover 14,616 basic cases
and 17,028 fault/rights cases across ARM64/x64/x86 on kernel 29695 ARM64.
The final basic producer checks a 16-byte-aligned buffer and records physical
pointer alignment; an earlier x86 stack experiment lacked that observation.
Portable replay executes 14,580 class-0/invalid-selector cases and all 17,028
fault/rights cases. The remaining 36 native valid-selector records do not
qualify the unsupported node/full payloads. Lossless byte-monitor projection,
raw report hashes, source hashes and image hashes retain provenance.

An independent installed test brackets acquisition with native NT enumeration
for MACHINE and both Command Processor views, comparing order, case and times.
The Windows CI lane also builds both producers, captures fresh data on its
actual kernel architecture, replays it and archives the evidence. Retained
Windows-on-ARM observations alone do not establish AMD64-kernel behavior.
Actual installed CMD, complete library binaries on every host platform and
fresh native acquisition remain required qualification gates. This service
group does not establish complete CMD or general process execution.

### Full code integrity policies query

`NtQuerySystemInformation` class 189 publishes the selected runtime's immutable
opaque policy bytes and their actual required length. Native acquisition uses
only a fixed class, private aligned destinations, a 16 MiB payload cap and at
most three size/pair attempts. Missing, unstable, oversized or incompletely
written metadata remains an explicit unavailable boundary. Guest query
arguments never reach that host acquisition path.

The independent producer and complete-arena corpus under
`docs/specifications/windows/native-code-integrity-policies/` record 9,840 calls
on one ARM64 Windows 10.0.29695 kernel. ARM64, x64 and x86 process ABIs returned
the same opaque bytes and the same four-argument probe/copy behavior. Both
destinations are probed before size dispatch, including under WoW64; aliased
ReturnLength stores follow the payload copy. The raw format is not parsed or
reinterpreted from the guest's configured Windows version. Native provider
identities, exact producer sources, payloads, raw records and executed-image
hashes retain their separate provenance.

This query does not establish complete CMD startup or policy enforcement.
`NtQuerySystemInformationEx` does not serve class 189; it serves classes 73, 107
and 230. Startup records IFEO children that an ordinary token cannot open as
access denied.

### TokenStatistics publication

Class 10 of `NtQueryInformationToken` publishes the exact captured subject's
pointer-free 56-byte statistics. Capture requires aligned opposite-poison
agreement and consistent group/privilege counts. Native64 probes full capacity
and mandatory ReturnLength, then stores length before data. WoW64 uses bounded
private scratch, copies only the record and stores optional length afterward.
Handle/type/access faults and last-error effects follow 28,236 independent
native calls, including 6,600 interior-page cases with no partial output stores.
[Producer, primary references, reproduction and exact observation scope](../../../../docs/specifications/windows/native-token-statistics/README.md).


### Fixed file-object state setters

`NtSetInformationFile` supports classes 14 (position), 16 (mode), 41
(completion-notification flags), and 43 (I/O priority). Per-open state is shared
by duplicated handles and remains independent of per-handle grants and other
opens. Position changes affect retained file I/O. Mode changes enforce portable
write-through behavior in native, Win32, and CRT write consumers; Windows uses
an owned native handle and private fixed input. Guest pointers and handles never
reach the host service. Pending requests retain their buffers through observed
completion. No host standard stream or unrelated host thread is modified.

Independent controls recorded 28,620 scalar calls and 9,555 fault calls on one
ARM64 build 29698 kernel through three process ABIs. The frozen replay contains
22,275 selected calls, including native/WoW64 probe order, state surviving late
IOSB faults, status-union padding, and input/IOSB aliases. Delete-on-close is a
separate lifetime property, absent from the captured queried mode. Async I/O
and completion delivery remain explicit unsupported operations, even when a
file accepts notification flags. This group does not establish complete CMD
or general process execution.
[Native sources, primary references, exact evidence bounds and reproduction](../../../../docs/specifications/windows/native-file-state-set/README.md).

### Retained native reads

`NtReadFile` now has a nine-argument service/HLE entry appended after the earlier
export families. The [native read profile](../../../../docs/specifications/windows/native-file-read/README.md)
records 1980 independent ordinary-call observations and the explicit synchronous
replay selection. Retained files, duplicate/independent cursors, cached EOF,
console input, NUL and error statuses share one implementation across guest ABIs.
Windows receives only retained owned descriptors and private aligned buffers;
a private completion event keeps any host-pending request alive to completion.
Synchronous reads of anonymous guest pipes work too. Asynchronous reads, APC
completion delivery and fault orders that were not measured are still
unsupported. This source increment is not a whole-program
success or complete userland-emulation claim.

### Relocatable process-parameter storage

Initialized command, image, current-directory and DLL-path strings now belong to
the declared process-parameter allocation, including their terminators. Zero
heap-alignment padding separates the known fixed prefix from those strings.
Installed ARM64 RTL reads a private pointer at +0x448, beyond the retained PHNT
prefix; string data must not occupy that default-zero slot. Its semantic name
remains unknown. Win32 and CRT consumers follow the live PEB pointer after RTL
relocates the block, while the original allocation retains its ownership identity.

Independent native CMD controls expose the prior false positive: native exit 37
and sentinel output disagreed with the emulator's zero exit and prompt. Corrected
captures preserve the strings through installed RTL relocation and proceed to
unsupported `NtQueryDirectoryFileEx` without the earlier sampled exception.
Neither command completed in that revision. The
[relocation profile](../../../../docs/specifications/windows/native-process-parameters/relocation-v1/README.md)
retains exact source/image/DLL identities, intermediate failure, guest-layout
regressions and the distinction between wrapper completion and guest behavior.


### Retained directory enumeration

The [directory profile](../../../../docs/specifications/windows/native-directory-enumeration/README.md)
describes the two installed NT calls, eight admitted classes, retained cursor
ownership and matching native CMD controls. Asynchronous scheduling and APC
delivery remain active work.

The closed installed drive lists the admitted Windows and system directories
using their normalized filesystem spelling when it matches the selected DOS
path under the guest upcase table. This keeps directory-entry spelling distinct
from the strings returned by the installed system-directory APIs. The selected
system directory reports regular files with their installed spelling.
The WoW64 System32 alias searches the selected SysWOW64 directory. Search
results do not expand the file-open or child-process policy. On Windows
11 ARM64 build 29708, the installed ARM64 path APIs and `where.exe cmd.exe`
match native stdout, stderr and exit status. The installed WoW64 `where.exe`
matches under the supported desktop session on the same build.

### Fixed process startup registry configuration

Installed process startup snapshots named values under the RPC configuration and
policy keys, the active computer-name key, and the two setup progress flags.
It also captures these keys:

- the network keys: Tcpip and Dnscache parameters, the two DNS client policy keys,
  and the WinSock2 parameters with their catalogs;
- the two `AppCompatFlags` keys and the .NET `StrongName` keys;
- the `LoadAppInit_DLLs` value, only when it is a DWORD zero.

[`registry/process_config/mod.rs`](registry/process_config/mod.rs) defines the full
list. The capture also records the CCG service key's open result. Software views are
opened separately with explicit native and WoW64 flags. The active control-set
alias and native access grant are checked before the keys enter the immutable
runtime. The Windows PowerShell installation key under
`HKLM\Software\Microsoft\PowerShell` retains its native child order and timestamps
in each software view. The selected version 1 and 3 registrations and their
`PowerShellEngine` keys retain the native open result and a fixed set of startup
values. Guest enumeration reads this captured metadata. Relative and absolute
opens use the same selected records, including the explicit WoW64 spelling.
The startup selection includes the engine's optional
`NetFrameworkV4IsInstalled` value. When the selected view has no such value,
`NtQueryValueKey` returns `STATUS_OBJECT_NAME_NOT_FOUND` without writing the
output buffer or result length.
Other descendant bodies and values remain outside this selection. Guest registry
requests and RPC calls are never forwarded to the host.

PowerShell also checks `HKLM\System\CurrentControlSet\Control\MiniNT`
during startup. The selection records the installed system's open result for
each view. When present, the key retains the active control-set name and the
captured access grant. The projection covers this key's identity and metadata.

The CLR bootstrap opens `HKLM\Software\Microsoft\.NETFramework\Policy`.
The selected view retains the installed open result, canonical key name
and access grant. Absolute and machine-rooted names resolve to the same
captured identity, including requests with a trailing backslash.

The Win32 HKLM open selects the native or redirected WOW64 key during
snapshot capture. The fixed key retains the installed 40-byte
`KeyCachedInformation` record for each view. `NtQueryKey` requires 40 bytes
and leaves a smaller aligned output buffer untouched. The snapshot also
retains ordered child names and last-write times for `NtEnumerateKey` with
`KeyBasicInformation`. The fixed `v4.0` child retains its access grant,
cached key record, and named CLR build-range value `30319` per view.
Relative and absolute opens share that record. `NtEnumerateValueKey` uses
the selected data when it covers the complete native value list. Other
child bodies and values stay outside the selection. No native handles
survive capture.

The fixed `Policy\standards` key retains ordered child metadata and links
`Standard CLI 2002`, `Standard CLI 2005`, and `v1.0.0`. Each child retains
its installed cached record and the selected `v4.0.30319` value per view.
Value enumeration uses the installed count to verify completeness for
the parent and each child. The selection is limited to those named data.

The fixed `Policy\Upgrades` child retains the selected view's installed
cached record and the named `4.0.30319` upgrade range. The same record
is available through a relative policy handle and the absolute name.
Value enumeration verifies that the selected value covers the native
list before serving its ordinal.

The fixed `Policy\Servicing` child retains its selected view's installed
open result. A present key provides cached key information and ordered
assembly subkey metadata. The selection excludes assembly key contents.

The fixed `Policy\AppPatch` root retains a bounded, immutable subtree and
the root's native cached key record in each installed view. The subtree
preserves application compatibility rule paths, typed values, and native
enumeration order. Descendant lookup stays inside the selected subtree
and uses its captured membership to report absence.

The CLR bootstrap opens the `HKLM\Software\Microsoft\.NETFramework`
installation key after reading policy. Its snapshot uses each view's native
`InstallRoot` value and links the existing `Policy` record. The selected
installation path is also available through a machine-relative open.
The bootstrap's optional `InstallRootARM64`, `CLRLoadLogDir`,
`OnlyUseLatestCLR`, `UseLegacyV2RuntimeActivationPolicyDefaultValue`, and
`ErrorDialog` queries use the same view. The snapshot retains the installed
value and its type when present. The installed ARM64 CLR under emulation
queries `ErrorDialog` with `KeyValuePartialInformation` and a 16-byte output
buffer. Native controls on Windows build 29708 reported
`STATUS_OBJECT_NAME_NOT_FOUND` in both machine views and preserved the output
bytes and return length.

The same installation key carries `Fod` and `FodConservativeMode`.
On Windows build 29708, both machine views return a DWORD zero for
`Fod` and report an absent `FodConservativeMode`. The snapshot retains
whatever typed value is installed in each selected view.

The closed installed filesystem projects the architecture-matched CLR
installation directory under `Microsoft.NET` and its selected `v4.0.30319`
and `Upgrades.4.0.30319` subdirectories. The installation handle can enumerate
these version directories and open them by relative name.
The admitted `mscoreei.dll` file also supports metadata queries and read-only
opens by absolute name or relative to the selected directory. Its pathname
must resolve to the same direct installed file without reparsing. After
loading it, CLR startup can open the creator's `Software\Microsoft\.NETFramework`
key. The registry snapshot covers the exact key in the creator's hive, including
the native absence result when the optional per-user settings are missing.
Each component must resolve inside the installed Windows tree. Directory
handles remain guest-owned and support read-only metadata and enumeration.

The closed installed filesystem admits read-only opens and metadata for the
exact selected main executable and its adjacent `.config` file. Admission
requires the installed main image match established at process creation,
then resolves the requested name under the selected system directory
without reparsing. On Windows build 29708, the ARM64 and WoW64 x86
PowerShell executables query their own file metadata and open their
installed `powershell.exe.config` during CLR startup.

CLR startup probes `clr.dll` and `mscorwks.dll` by name in the selected
`v4.0.30319` directory. Both names are confined to the architecture-matched
directory and use the installed read-only file policy. On the Windows build
29708 control, `clr.dll` opens for attribute access and the legacy
`mscorwks.dll` returns the missing-name status in all three framework views.

Closed CLR startup can query metadata and open the installed .NET Framework 4
`mscorlib.dll` under `Microsoft.NET\assembly`. The guest architecture selects
`GAC_32`, `GAC_64`, or `GAC_ARM64`. The admitted assembly identity is
`v4.0_4.0.0.0__b77a5c561934e089`. Each path component is confined to the
installed Windows tree and access uses the read-only runtime library policy.
File-name queries on the retained handle preserve its path under the guest
Windows directory.
On Windows ARM64 build 29708, both stock ARM64 and WoW64 PowerShell requested
this file through `NtQueryFullAttributesFile`. Native queries for all three
assembly paths returned success on that installation.

The selected `v4.0.30319\Config\machine.config` also supports synchronous
read-only opens when its bytes match the factory .NET configuration measured
in all three framework directories on Windows build 29708. The read starts at
offset zero after verification. Other template revisions and locally modified
files fail the comparison. The directory's other files remain outside the
selection.

For `v4.0.30319\fusion.localgac`, closed guests report the missing-name
result only when the installed directory confirms that the optional marker
is absent. A present marker or an unreadable directory withholds the result.
The build 29708 controls matched both NT metadata status codes and the
architecture-specific output writes. The marker is never opened or read.

After locating the CLR engine, PowerShell opens the machine
`SOFTWARE\Microsoft\Fusion` key relative to the machine hive. The snapshot
records each selected key's canonical name and native access metadata.
On Windows build 29708 the installed native and physical WoW keys have two
and one subkeys respectively. The snapshot recognizes the fixed
`NoClientChecks`, `CacheLocation`, `DownloadCacheQuotaInKB`, `EnableLog`, `LoggingLevel`, `ForceLog`,
`LogFailures`, `LogResourceBinds`, and `LogPath` names after
verifying their absence in the selected view. Windows build 29708 returned
the missing-name status with both outputs preserved for the two cache
settings and the logging values in the default, explicit 64-bit, and explicit 32-bit views.
Capture checks presence without reading the settings' data. A configured
value makes that registry view unavailable to the closed guest.

The creator's primary hive additionally selects the fixed
standard-user `Software\Microsoft\Fusion` key. For this key, capture records
the observed missing-name, missing-path, or access-denied result. A
configured key withholds access without reading settings. On Windows
build 29708 ARM64, x86, and x64 controls returned the missing-name status
and cleared the output handle in the default, 64-bit, and 32-bit views.

Installed Windows processes can query their default system or user locale
through `NtQueryDefaultLocale`. Runtime selection captures the two locale
identifiers and guest queries publish one four-byte identifier into guest
memory. The aligned and unaligned outputs matched native ARM64, x86 and x64
controls on Windows 11 build 29708.

PowerShell startup can open the installed machine
`SOFTWARE\Microsoft\NET Framework Setup\NDP\v4\Full` registration. The
native and WoW registry views supply only the selected `Install`,
`Release`, and `Version` values. Capture uses read-only registry handles.
Both views of the fixed machine `SOFTWARE\Microsoft\.NETFramework` key
capture the CLR `DisableConfigCache` value at process creation, including
its absence.
The same selection admits `Enable64Bit` and `UseRyuJIT` as DWORDs.
It verifies native ordinal names without reading any additional value data
and preserves their order when the selected values cover the complete view.
An incomplete view continues serving selected named queries and withholds
ordinal enumeration.

WoW64 GUI initialization can return the assigned process window station
from its selected companion snapshot. Repeated
`NtUserGetProcessWindowStation` queries return the same guest-owned handle and
preserve last error. The station identity comes from the installed snapshot.
The same WoW64 handle can query `UOI_FLAGS` through
`NtUserGetObjectInformation`. The service applies the existing 12-byte
USEROBJECTFLAGS layout and buffer checks to the guest-owned station.

The installed NT namespace also selects the `\RPC Control` directory's identity
and access grant. RPCRT4 can open the same process-owned directory handle with
its native access mask. The capture leaves membership unknown and does not
enumerate host endpoints or enable ALPC connections. On build 29708 the stock
`whoami.exe` supplies 24 bytes for the counted directory name. A backslash
visible after those 24 bytes is outside the name supplied to the object manager.

The Windows provider reads self-relative security descriptors for the fixed
`\RPC Control` directory while selecting the installed namespace. The selected
directory retains the owner, group, discretionary ACL and integrity label
projections that its host grant permits. Guest `NtQuerySecurityObject` checks
the supplied handle's own grant before returning the immutable projection. Audit
SACL contents and other objects' descriptors remain outside this selection.
Native ARM64, x64 and WoW64 on build 29708 measured a 232-byte result for
`whoami.exe`'s information mask `0x17` and left a short descriptor buffer intact.
The native API writes the required length after the descriptor. In the
measured WoW64 path an overlapping length output can clear the self-relative
control bit and trigger conversion of the resident header to 32-bit fields.
[Microsoft's NtQuerySecurityObject API reference](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/nf-ntifs-zwquerysecurityobject)

### Installed Windows account-lookup ALPC connection

Build 29708's stock ARM64 account lookup client connects to the counted
`\RPC Control\LSARPC_ENDPOINT` name with a synchronous request, a 4096-byte
message limit, and the Local System server SID. The emulator admits the
measured connection profile and gives it a typed, process-local LPC handle.
An optional server SID must match the virtual server's identity. The native
profile clears the received valid-attribute mask for an empty attribute set,
checks both caller outputs for writability, and returns an access grant of
`0x001F0001`. The connection neither opens a host port nor creates an RPC
session on the host.

Native ARM64, x64, and WoW64 on Windows ARM64 build 29708 agreed on the
connection status, output publication, handle access, optional-pointer cases,
and read-only output failures for flags `0x00020000`. The installed WoW64
account-lookup client supplied `0x40020000` at the guest entry. A direct
x86 replay on the same build required 8-byte alignment for the optional
receive-attribute header with that flag, after the server SID check. The
handle output could be unaligned. A mismatched SID or a misaligned attribute
header left both outputs unchanged. The emulator selects this variant only
for the WoW64 entry. Untested endpoint names remain outside the model.

The stock account-lookup client queries class 0 with a 16-byte output. The
selected endpoint reports flags `0x02090000`, sequence 1, and its original
handle as the opaque connection context. The context belongs to the endpoint
and remains stable across duplication and closure of the original handle.
The querying handle must grant `READ_CONTROL`.
The record is 16 bytes on native ARM64 and x64 and 12 bytes under WoW64.
Native 64-bit callers probe the supplied extent and the optional length
destination before querying the port. WoW64 writes only the converted record
and then the optional length. A fault at the length destination can therefore
leave a WoW64 record written.

The local RPC bind accepts the LSARPC interface at version 0.0 and negotiates
the client transfer syntax. The native 72-byte bind payload preserves caller
bytes except the RPC status and selected syntax. The ALPC reply contributes
the guest-visible server client ID, message ID, and callback ID. Its context
attribute retains the original connection handle and the caller's opaque
message context. The port sequence starts at 1 and advances when the reply or
its required size is published.

Native ARM64, x64, and WoW64 callers on build 29708 observed the same bind
payload. The guest reply occupies 112 bytes natively and 96 bytes under WoW64.
A short receive buffer leaves the message alone and reports the required size
and context. A later page fault can leave an accessible message prefix.
A shared send/receive attribute allocation can expose the context fields on
that fault. A separate attribute allocation retains its original bytes.
Native64 requires a writable length destination. WoW64 keeps the
native length private and can return the reply when the final 32-bit length
store faults.

For the selected LSARPC Policy endpoint, the WoW64 exchange flag
`0x40020000` uses the native 40-byte message header and native context
attribute layout. The receive length still occupies 4 bytes. On build
29708 the message pointers admit 4-byte alignment and non-null attribute
pointers require 8-byte alignment. A 72-byte bind returns a 112-byte
reply without the converted-message type bit. Native sizing checks the
supplied total length.

A bound NDR32 or NDR64 connection accepts local calls from the installed policy
client. `LsarOpenPolicy3` creates a revision-1 context with the requested
`POLICY_LOOKUP_NAMES` and, for a null QoS attribute, `POLICY_VIEW_LOCAL_INFORMATION`
grants. `LsarQueryInformationPolicy` and `LsarQueryInformationPolicy2` use the
latter grant to read account or DNS domain information from the installed
policy snapshot.
The context belongs to the virtual ALPC association, including
its duplicate handles. Each context uses an association-specific identifier
and generation. Closing the last port handle drops its contexts. A short
open reply publishes the required length and creates no live context. A
partial copy reserves its identifier without making the context live.
`LsarLookupPrivilegeValue` checks that the policy context is live and translates
documented privilege names to LUIDs. `LsarLookupPrivilegeName` uses the same
table in reverse and rejects unknown LUIDs with `STATUS_NO_SUCH_PRIVILEGE`.
The observed ARM64 build 29708 NDR64 request carries the live context and both
LUID words in 92 payload bytes. Success returns a counted UTF-16 name. An
unknown LUID returns a 40-byte payload with a null name pointer and the status.
`LsarLookupPrivilegeDisplayName` accepts the counted privilege name followed
by two language identifiers. The successful reply appends the actual returned
language after the counted UTF-16 display text. On the selected installed
ARM64 build 29708 profile, host selection captures descriptions for the fixed
privilege table in the native thread UI language. A request can use this
snapshot when it matches the selected language pair or the requested language
has a translation in the snapshot. Calls for an uncaptured language report
that the operation is outside the selected profile. Unknown privilege names
return `STATUS_NO_SUCH_PRIVILEGE`. Guest inputs stay inside the emulated
service.
`LsarClose` clears the returned context and
releases its entry. The policy replies expose guest-local identifiers and
report no optional revision capabilities. They use no host policy handle.

The installed RPCRT4 call reserves additional ALPC attributes and sends the
context with a work-on-behalf ticket. The virtual synchronous endpoint
returns the context only. The context offset in the full allocation is
40 bytes for native64 and 24 bytes for WoW64.
[MS-LSAD LsarOpenPolicy3](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-lsad/9f88a19f-3bb0-474c-8308-a9f661e6c760)
[MS-LSAD privilege data model](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-lsad/1a92af76-d45f-42c3-b67c-f1dc61bd6ee1)
[MS-LSAD LsarLookupPrivilegeName](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-lsad/b4ae2755-3897-4117-8a83-2b98874e3982)
[MS-LSAD LsarLookupPrivilegeDisplayName](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-lsad/6ae3f7f0-30ed-48c2-a9be-be4a4617decd)
[MS-LSAD LsarClose](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-lsad/99dd2d7a-b0fc-4c6d-837a-2b4d342383ae)
[MS-LSAT interface definition](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-lsat/23cd602f-e46c-430d-ab5d-a678b9044a7d)

### Installed Windows LSA Policy Lookup endpoint

On Windows 11 ARM64 build 29708, stock `whoami.exe` uses the synchronous
`NtAlpcConnectPortEx` profile for the counted `\RPC Control\lsapolicylookup`
name. The client attribute record has no name and the connection attribute
record carries only the server name. The call includes a revision-1
self-relative server descriptor and an empty in-message attribute allocation.

The guest evaluates the descriptor's DACL against the virtual server's
LocalSystem identity to authenticate the endpoint. A private native test
distinguished `PORT_CONNECT` from `READ_CONTROL` and verified that a
server-identity failure returns `STATUS_SERVER_SID_MISMATCH`. The generic
read, write and all rights include `PORT_CONNECT` for this check.
No host endpoint, handle or token is opened by the emulated connection.
[Windows RPC security quality of service](https://learn.microsoft.com/en-us/windows/win32/api/rpcdce/ns-rpcdce-rpc_security_qos_v5_a)

This port binds interface `fb8a0729-2d04-4658-be93-27b4ad553fac` version 1.0.
The installed ARM64 client negotiates NDR64. Operation 0 returns a policy
context for a measured `POLICY_LOOKUP_NAMES` request and operation 1 closes
it. The same association owns the context across duplicate port handles.
Operation 2 translates one SID belonging to the selected primary user or
its token groups while the caller holds the live policy context. During
selection the installed provider resolves the primary user alone and the
token groups in a separate batch under a query-only policy grant. The policy
handle closes before guest execution. Supported group translations are Group,
Alias, WellKnownGroup and Label. The response preserves the counted UTF-16
names, including a present but empty domain name, and the referenced domain
SID. The NDR64 translated-name array begins at an 8-byte boundary, and its
mapped count follows the deferred name at a 4-byte boundary. The guest call
reads the captured names and cannot submit SIDs or system names to host APIs.
[Windows LsaLookupSids2](https://learn.microsoft.com/en-us/windows/win32/api/ntsecapi/nf-ntsecapi-lsalookupsids2)
[Windows SID_NAME_USE](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ne-winnt-sid_name_use)
[MS-RPCE NDR64 conformant varying arrays](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rpce/0559c108-7705-448c-82a7-1c1a56e02650)

### LSA authentication readiness event

On Windows 11 ARM64 build 29708, installed whoami /all opens
\Security\LSA_AUTHENTICATION_INITIALIZED with OBJ_CASE_INSENSITIVE and
SYNCHRONIZE. Both alertable waits on the event return immediately. Native
queries on the measured installation report a signaled manual-reset event.

During installed-runtime selection, RAX opens the fixed name with query and
synchronize access, checks the event type and state, and closes the native
handle. The selected guest opens a process-owned event with synchronize access.
Repeated opens and same-access duplicates keep its identity and signal state
across caller close and reopen. The stock profile denies zero access and
modification. Other access masks and other names under \Security remain
outside this profile. The guest controls no host event handle or host query.

### Process dynamic-code policy query

The default guest process permits dynamic code. In
`NtQueryInformationProcess` class 52, selector 2 reports zero flags for that
process. A native WoW64 caller on build 29708 returned those flags for the
8-byte record. Calls using 4 or 12 bytes returned
`STATUS_INFO_LENGTH_MISMATCH`. All three calls preserved the input selector
and the optional ReturnLength value.
[Windows process mitigation policy](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-process_mitigation_dynamic_code_policy)

### Process extension-point policy query

Class 52 selector 6 reports the default guest extension-point policy as zero
flags. The 8-byte record preserves both the input selector and the optional
return length. The four execution views in the retained native 29683
selector matrix returned these bytes with and without a return-length
pointer. The installed Windows filter comparison also checks the policy of
its native test process. The guest query makes no host call.
[Windows extension-point policy](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-process_mitigation_extension_point_disable_policy)

### Selected token pointer records

The installed Windows provider reads `TokenOwner`, `TokenPrimaryGroup`,
`TokenDefaultDacl` and `TokenProcessTrustLevel` from the same query-only token
used to select the runtime's subject. It retains the payloads in that subject
and discards the host pointers. Guest `NtQueryInformationToken` checks the
handle's query right and writes a guest-width pointer followed by the selected
SID or ACL. A captured NULL default DACL or process-trust SID yields a
pointer-sized zero. An unavailable capture yields an unsupported query.

On build 29708, a successful native 64-bit call stores the required length
before the pointed-to record, so an overlap preserves the record bytes.
WoW64 narrows a private native result, stores the pointer first, then copies
the payload and stores an optional caller length. A fault while copying
the payload can leave the pointer visible. The required size differs by
four bytes. Native ARM64, x64 and WoW64 on build 29708 returned a NULL
process-trust SID for the sampled ordinary process token. The capture retains
payload bytes independently of the guest ABI or object handle.

## WoW64 BASE startup in session 0 on ARM64 kernel 29708

The measured Windows 11 build 29708 session 0 exposes the same CSR
SharedSection geometry to ARM64 and x86 processes. In both process PEBs,
the statics pointer lies 1872 bytes from the section base. The section has
a 20,480-byte read-only committed prefix and a 1,028,096-byte reserved
tail. The installed `SysWOW64\findstr.exe` uses the BASE connection
during ordinary process startup.

The guest BASE connection admits this profile after binding the native
kernel, architecture and session to the selected CSR server. It checks
both guest PEB session fields, then publishes the owned connection and
client views. On this build child-process registration works in sessions 0 and 1.
The BASE NLS reply is limited to session 1. The bounded regression exercises
session 0 publication and rejection of an unmeasured session.
The installed x86 `findstr.exe` completes in session 0; see
[DPI bootstrap in session 0](#cold-native-arm64-process-dpi-bootstrap-in-session-0).
The native ARM64 executable still matches stdout, stderr and exit status
for both a matching and a nonmatching input.

## WoW64 USER startup on ARM64 kernel 29708

The selected x86 User32 image calls the private WoW64 service `0x2000` as
`UserConnectToServer` from `UserClientDllInitialize`. Its four x86 stack slots
carry the CSR directory, a caller buffer, the scalar size of 584 bytes, and
the address of User32's one-byte server flag. The service requires the measured
service leaf and caller in the selected image, plus the process's existing
session 0 or session 1 CSR connection.

The native ARM64 and x86 replies have the same 18 view-relative SHAREDINFO
pointer fields. The x86 reply projects the selected readonly handle table and
shared USER data into the guest's low address range. The two view bodies are
copied unchanged from the selected snapshot. The reply rewrites only those
pointer fields and clears the low byte of the flag. Both views retain their
selected data-section identities and are checked before any repeated reply.
No guest request is dispatched to the host USER service.

On build 29708, naturally initialized ARM64 and WoW64 clients in session 0
both show a 2 MiB handle-table allocation with a 12,288-byte committed
read-only prefix, and a fully committed 32,768-byte shared allocation. The
32-byte entries and 4,160-byte server-information offset match the desktop
session. Its handle-table prefix measured 45,056 bytes. The guest uses the
captured extent and requires its existing BASE connection and both matching
PEB session fields before it maps the two views.
The ARM64 controls in both sessions and the desktop-session WoW64 control
match native stdout, stderr and exit status.

### Released WoW64 USER startup

Installed x86 User32 in Windows Server 2022, Windows Server 2025, and
Windows 11 ARM64 uses the same four-argument transition. The required reply
is 576 bytes on build 20348 and 584 bytes on builds 26100 and 26200.

| Native kernel and machine | x86 leaf RVA | Caller return RVA | Transition thunk RVA | Flag RVA | Reply bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20348 AMD64 | 0x4b0d0 | 0x1cd68 | 0x57080 | 0xaf808 | 576 |
| 26100 AMD64 | 0x3d010 | 0x31a3c | 0x5bc60 | 0xcab88 | 584 |
| 26200 ARM64 | 0x3d900 | 0x31e4c | 0x7b250 | 0xed0b4 | 584 |

Each profile verifies the selected User32 file hash, executable section,
leaf and caller, and flag address. The handler uses the selected session-two
USER snapshot after verifying the guest's existing CSR connection. It writes
only the measured reply length, preserving bytes beyond the 576-byte contract
on Server 2022. The installed comparisons observed the x86 call geometry and
independently measured the fixed native USER reply on each host.

### WoW64 companion GDI startup

On Windows build 29708 on ARM64 in session 1, the selected SysWOW64
`NtGdiInit2` leaf returns the 32-bit process value visible in the
64-bit companion PEB at `+0x108`. In the native controls the x86 PEB and
TEB GUI fields stayed zero. The companion PEB and TEB held GUI state and
both read-only views were below 4 GiB. The GDI view committed 0x181000 bytes.
The desktop view reserved 0x1401000 bytes, of which the first 0x34000
bytes were committed by the host. Subsequent ARM64 helpers on the same
build captured 0x54000 and 0x56000 committed bytes. The selector checks
that the page-aligned committed prefix contains the required client records
and is followed by reserved space. The first guest thread record starts at
the captured boundary.

On the same build in session 0, both native ARM64 and SysWOW64 controls
reported a 0x181000-byte committed GDI view and a 0xc1000-byte desktop
view with a 0x19000-byte committed prefix. The SysWOW64 controls placed
both views below 4 GiB. In both sessions the repeated GDI initialization
returned the process value published in its own 64-bit PEB. RAX matches the
desktop view extent to the selected session and uses the captured commitment
boundary within that extent.
The installed ARM64 controls in both sessions and the SysWOW64
desktop controls match native stdout, stderr and exit status.

The paired installed USER32 and Win32u images select the native snapshot.
RAX checks the view extents and excludes aligned self-references to the
source views before mapping the bytes into guest-owned read-only views.
It rebases the measured companion desktop pointers, allocates a private
thread record, and publishes the same guest-owned process value to the
companion PEB and the x86 service return. Repeated calls reuse those views.
The selected session supplies the `NtUserRemoteConnectState` and
`NtUserGetDpiForCurrentProcess` results. The installed ARM64 and SysWOW64
controls returned 192 DPI before and after explicit GDI initialization.
RAX uses the fixed native DPI observation from the selected snapshot.
The 32-bit GUI fields and callbacks are untouched by these companion leaves.
The measured companion client word at slot 3 carries the thread flag 0x100
in its upper half. The direct WoW64 leaves also work when the guest loader
maps Win32u as an executable image section. The return address identifies
the selected view and the exported leaf, with the complete instruction
sequence, transition thunk, and live transition slot checked before dispatch.

RAX also accepts the installed USER32 and Win32u pairs of builds 20348 and 26100
on AMD64 and of build 26200 on ARM64, in sessions other than 0.
[`process/services/mod.rs`](process/services/mod.rs) lists the Win32u services it
handles, including window classes, windows and messages. Other image pairs and
services are unsupported.

### Cold native ARM64 process DPI bootstrap in session 0

On Windows 11 ARM64 build 29708, the installed USER32 startup for
`where.exe` sends DWORDs `0x12` and `0` to the selected
`NtUserSetProcessDpiAwarenessContext` leaf in session 0. Native plain
and manifested control processes returned `FALSE` on the first and
repeated raw calls, preserving the effective context and last error.
RAX returns that measured result through the guest GUI conversion path
for the matching process session, kernel, architecture and arguments.
The installed ARM64 `where.exe cmd.exe` completes with a cold launcher in
session 0 and matches native stdout, stderr and exit status. Desktop session 1
yielded a different native control result for the unmanifested process.
Coverage of the raw service is limited to the observed session-0 call.
[Public USER32 DPI setter contract](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setprocessdpiawarenesscontext).

Native SysWOW64 controls on the same build returned FALSE from both fixed
raw calls in session 0, preserving last error and the thread's DPI context.
The desktop controls returned TRUE on their first call. The guest uses the
session-0 result only with the qualified WoW64 companion and exact
arguments, preserving the companion GDI views and process value.
Stock session-0 SysWOW64 findstr now completes for matching and nonmatching
input. Captured stdout, stderr and exit status match the native controls.

## Opening a process query handle

Closed `NtOpenProcess` resolves existing guest process objects and grants
query and synchronization rights. A request for `PROCESS_QUERY_INFORMATION`
also grants `PROCESS_QUERY_LIMITED_INFORMATION`. The process lookup and
the returned handle stay inside the guest object table. Unknown guest
identifiers return `STATUS_INVALID_CID`.

Native ARM64, x64, and WoW64 x86 controls on Windows build 29708 verified
the self-query grant, accepted attributes, and client-ID validation.
WoW64 clears the output handle when the kernel rejects a captured
request. An invalid native-width request leaves the output untouched.
A malformed WoW64 attributes header rejected before dispatch also leaves
the output untouched.

### CLR Fusion file-in-use retry setting

Installed .NET Framework 4 reads `FileInUseRetryAttempts` from the machine
Fusion key. An established absence is kernel-owned in the selected native and
WOW64 snapshots. A configured or unreadable value stays outside the snapshot.

Read-only Windows build 29708 controls queried this value with the installed
ARM64, x86, and x64 loaders using each default, explicit 64-bit, and explicit
32-bit view. Native and closed guest both returned
`STATUS_OBJECT_NAME_NOT_FOUND` without changing the caller's buffers.

Installed CLR startup also queries `FileInUseMillisecondsBetweenRetries`
from the same machine Fusion key. ARM64, x86, and x64 controls on build
29708 matched native status and preserved the output guards in the default,
explicit 64-bit, and explicit 32-bit views. A configured or unreadable
retry interval remains outside the snapshot.

### CLR Fusion assembly identity format setting

Installed .NET Framework 4 queries `UseLegacyIdentityFormat` in the
machine Fusion key. The closed registry reports an established absence
in each selected view. A configured or unreadable value remains
outside the snapshot.

Windows build 29708 ARM64, x86, and x64 controls agreed with the closed
guest in the default, explicit 64-bit, and explicit 32-bit views on the
missing-name status and caller-buffer preservation.

### CLR Fusion closure walk and MSI settings

The selected machine Fusion registry views report an established absence of
`FusionEnableForcedFullClosureWalk` and `DisableMSIPeek`. A configured or
unreadable value stays outside the snapshot.

The Windows build 29708 ARM64, x86, and x64 controls exercised both names
in the default, explicit 64-bit, and explicit 32-bit views. All 18 native
queries matched the closed guest's status and caller-buffer preservation.

### Negative queries in a complete installed .NET Framework view

When the selected values account for the entire native value count of
the machine `.NETFramework` key in a registry view, the closed guest can
also report absent names outside the fixed payload selection. A partial
capture retains the fixed-name query boundary.

Read-only controls on Windows build 29708 queried `GCHeapCount` and
`Monitor_SpinWithoutSleepWhenWaiterIsPresent`. ARM64, x86, and x64
comparisons matched missing-name status and caller-buffer preservation
in the default, explicit 64-bit, and explicit 32-bit views.

### Named guest pagefile sections

Temporary pagefile-backed sections with default object security use the
selected guest named-object directories. Section handles resolve relative
and absolute names through the same directory identities. A second creation
with `OBJ_OPENIF` reopens the original section. A duplicate creation without
that flag reports a name collision. Closing the last handle removes the
name while existing mapped views retain their backing. Creation in the
global directory uses the guest token's captured session and privilege.

Windows build 29708 controls covered creation, case-insensitive reopen,
type collision, shared view contents and post-close lifetime. The 28
recorded fields matched native output for ARM64, x86, and x64.

A temporary named pagefile section can also carry a classic DACL supplied
through an absolute or self-relative security descriptor. The creator
receives the requested section rights. Later opens by name, including
`OBJ_OPENIF` and `OpenFileMappingW`, evaluate the stored DACL against the
selected guest subject. The section keeps its own copy of the ACL.

In build 29708, ARM64, x86 and x64 controls checked 22 status and output
fields per ABI. The cases exercised both descriptor forms, denied write
after reopening, and retained the original ACL after the caller changed it.

### Private object namespaces

A Windows guest can create, reopen and remove a private object namespace.
Its boundary identity and access checks use the captured guest principal.
The directory accepts guest-owned relative section names. A classic DACL
is captured at creation and evaluated on reopen. Removing the boundary
registration prevents future opens by boundary. Existing directory handles
still resolve the original sections.

Windows build 29708 controls matched 31 return, copyback, and lifetime
fields per ABI on ARM64, x86 and x64. The controls covered distinct
boundaries, output handling for missing namespaces, access to relative
sections and deletes with or without the required right.

The ordinary-token control reopens a boundary across both settings of
`CREATE_BOUNDARY_DESCRIPTOR_ADD_APPCONTAINER_SID`. Admission returns an
explicit unsupported result for AppContainer and restricted tokens.

### Classic DACLs on unnamed events

The closed guest captures a DACL-only descriptor supplied to
`NtCreateEvent` on an unnamed event. It reads guest-width pointers in the
absolute form and follows the checked DACL offset in the self-relative
form. An explicit null DACL remains present with a zero offset. An empty
DACL has an ACL header and a nonzero offset.

Assignment keeps classic allow and deny entries in their original order.
It preserves their SIDs, flags, and ACL revision. The event maps generic
rights and filters each applicable entry through `EVENT_ALL_ACCESS`
(0x001f0003). An inherit-only entry keeps its original mask. The assigned
ACL includes the entries and omits spare capacity in the caller's input.

`NtQuerySecurityObject` returns a self-relative descriptor from an immutable
snapshot. Selecting the DACL preserves the protection bit. Assignment
clears the defaulted and automatic inheritance control bits on these
unnamed events. Tests cover the observed Windows build 29708 descriptor
forms, projection fields, object handle flags, and mask mapping.

### Legacy logical processor topology

`NtQuerySystemInformationEx` class 73 takes a two-byte aligned group ID.
The closed guest exposes group 0 and returns logical CPU 0's package, core,
and NUMA node, with affinity mask 1, even when the guest has more virtual
processors. The model includes no virtual cache
records. `NtQuerySystemInformation` class 73 returns the same topology on
the 64-bit paths. The WoW64 ordinary entry returns `STATUS_INVALID_INFO_CLASS`.

The record stride is 32 bytes on ARM64 and x64 and 24 bytes on WoW64. Each
record contains the guest-width mask, a 4-byte relationship, alignment
padding, and a 16-byte union. The three modeled records require 96 or 72
bytes. The installed counterpart on Windows 10.0.29708 reported additional
hardware records, including cache relationships.

On the 64-bit paths, a short buffer receives its complete prefix of records.
WoW64 leaves a short buffer untouched. Both report the required length and
`STATUS_INFO_LENGTH_MISMATCH`. WoW64 captures input before copying the
converted records and writes the optional return length last. A fault
during the WoW64 union store leaves the affinity and earlier records
visible. The native output probe handles a guard before any record copy.
Record construction and copy for the modeled topology use constant time
and space. Native destination probes walk the declared range by page.

### Physical-memory notification events

At process launch the installed runtime selects the two manual-reset events
`\KernelObjects\LowMemoryCondition` and
`\KernelObjects\HighMemoryCondition` by their fixed names. Guest
`NtOpenEvent` may open an absolute name or a leaf relative to a selected
KernelObjects directory handle. Case handling follows the guest attributes
and the captured directory. Guest handles share each event's guest identity
across opens, duplication, waits, and the last caller close. Other
KernelObjects members stay outside this selection.

The closed VM uses the bytes remaining in its backing budget as available
memory. It asserts the low condition at or below 10% available and the
high condition at or above 20% available. Neither condition is asserted
between those bounds. These are guest model thresholds. A guest with
`EVENT_MODIFY_STATE` can change its local event until the modeled
condition next changes. Scheduler turns update the events before servicing
waits. No guest operation observes or alters a host event.

`NtQueryEvent` basic information requires an 8-byte output buffer aligned
to 4 bytes and an event handle with `EVENT_QUERY_STATE`. It returns a
32-bit event type and a signed 32-bit signal state. The optional 4-byte
return length can be unaligned and is written after the record. Coverage
includes ARM64, x64, and WoW64. See
[Standard Event Objects](https://learn.microsoft.com/en-us/windows-hardware/drivers/kernel/standard-event-objects)
and [QueryMemoryResourceNotification](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-querymemoryresourcenotification).

### Process fault information

`NtSetInformationProcess` class 63 accepts an 8-byte caller record
aligned to 4 bytes. The handler validates the process handle and its
`PROCESS_SET_INFORMATION` grant before reading both ULONGs. A page fault
in the second ULONG prevents publication even though the value is reserved.
The process accumulates the four recognized fault flags in guest exception
state. Other bits and the reserved ULONG have no effect on that state.
The query entry reports `STATUS_INVALID_INFO_CLASS` after common caller
argument probes. Both operations remain inside the guest, including fault
flag tracing through `RAX_SEH_TRACE`.

### Debugger state

The guest has no debugger. ARM64 and x64 callers get this answer from three
queries:

| Service and class | Length | Result |
|---|---|---|
| `NtQueryInformationProcess` 30 (`ProcessDebugObjectHandle`) | Exactly 8 | Null handle and `STATUS_PORT_NOT_SET` |
| `NtQueryInformationProcess` 31 (`ProcessDebugFlags`) | Exactly 4 | 1, the inverse of `NoDebugInherit` |
| `NtQuerySystemInformation` 35 (`SystemKernelDebuggerInformation`) | At least 2 | Two bytes: 0 (debugger not enabled) and 1 (debugger not present) |

Process classes 30 and 31 check the output alignment and range, then the optional
ReturnLength, the exact length, and the process handle, which needs
`PROCESS_QUERY_INFORMATION`. Only then do they touch the output. A wrong length
returns `STATUS_INFO_LENGTH_MISMATCH` and leaves ReturnLength unchanged. Both
classes write ReturnLength after the output. System class 35 follows the common
64-bit system-query probes. It writes two bytes into a longer buffer. For a
shorter one it returns `STATUS_INFO_LENGTH_MISMATCH` and ReturnLength 2.

`NtSetInformationThread` class 17 (`ThreadHideFromDebugger`) works for all three
guest ABIs. It takes length 0 and needs `THREAD_SET_INFORMATION`. The flag cannot
be cleared. Its only effect is the value that `NtQueryInformationThread` class 17
returns.

The three queries and this set call have no native capture. Their results and
checks follow the retained Wine conformance test
[wine-info.c](../../../../docs/specifications/windows/native-processor-features/wine-info.c).
WoW64 callers of the three queries, and requests for another process, are
unsupported.

### Thread priority, cycle time, suspend count and name

ARM64 and x64 callers can also use these thread information classes:

| Class | Call | Length | Handle right | Value |
|---|---|---|---|---|
| 3 (`ThreadBasePriority`) | Set | Exactly 4 | `THREAD_SET_INFORMATION` | -15, -2 to 2, or 15; the built-in `GetThreadPriority` returns it |
| 23 (`ThreadCycleTime`) | Query | Exactly 16 | `THREAD_QUERY_INFORMATION` or `THREAD_QUERY_LIMITED_INFORMATION` | Time stamp counter ticks that passed while the thread ran, then the current counter |
| 35 (`ThreadSuspendCount`) | Query | Exactly 4 | `THREAD_QUERY_INFORMATION` | Suspend count |
| 38 (`ThreadNameInformation`) | Query | At least 16 plus the text | `THREAD_QUERY_INFORMATION` or `THREAD_QUERY_LIMITED_INFORMATION` | `UNICODE_STRING` with its text right behind it, without a terminator |
| 38 (`ThreadNameInformation`) | Set | Exactly 16 | `THREAD_SET_INFORMATION` or `THREAD_SET_LIMITED_INFORMATION` | `UNICODE_STRING` |

A wrong length returns `STATUS_INFO_LENGTH_MISMATCH`. The name query instead
returns `STATUS_BUFFER_TOO_SMALL` and the required ReturnLength for a short
buffer. Another priority, or a name with an odd byte length, returns
`STATUS_INVALID_PARAMETER`. A thread has an empty name until one is set. Class 0
reports the same fixed priorities whatever class 3 has set. When guest threads run
in parallel, the cycle time of a thread includes ticks of the others.

These calls have no native capture. Class 3 follows the same Wine test. The other
classes have the PHNT layouts. WoW64 callers and threads of another process are
unsupported, and so are ended threads for classes 3, 23 and 35.

### x64 process quota queries on ARM64 Windows

On Windows 10.0.29708 with an ARM64 host, an x64 guest uses the same
captured creator quota limits and 64-bit query layout as an ARM64 guest.
`NtQueryInformationProcess` class 1 supports 48-byte basic and 88-byte
extended records. This reads the host creator's limits at runtime selection.
Guests cannot change those limits through the query.

Native ARM64 and hosted x64 programs produced identical status values,
return lengths, and output bytes for 17 controls. These cover the buffer
length boundaries, null and misaligned buffers, a missing return-length
pointer, and handles with sufficient, insufficient, or invalid access.
The x64-on-ARM64 selector is limited to the measured host build.

### x64 process memory counters on ARM64 Windows

On Windows 10.0.29708 with an ARM64 host, the x64 guest answers
`NtQueryInformationProcess` class 3 from its own virtual memory accounting.
Native ARM64 and hosted x64 controls agreed on the status, return length,
and write extent in 22 queries. The accepted output lengths are 88, 96,
and 112 bytes. The controls include 4-byte alignment, an omitted return
length, a null destination, and the relevant process handle grants.
The guest reports its own counter values and leaves host memory counters
outside the guest.

### x64 local LSA domain policy queries on ARM64 Windows

On Windows 10.0.29708 with an ARM64 host, the runtime captures the
standalone account and DNS domain information for all three installed guest
ABIs. The x64 guest can query the captured information after opening a
guest LSARPC policy handle with `POLICY_VIEW_LOCAL_INFORMATION`. The
capture uses the same local, read-only queries as the ARM64 and WoW64
paths. Each guest association continues to own its own policy handles.

### Named events in the installed guest namespace

`NtCreateEvent` accepts a counted name in the same guest object directories
as `NtOpenEvent`. Absolute paths and paths relative to a directory handle
share the same object identity. The selected directory links provide
`Local` and `Global` routing. An open-if request returns the existing
object and preserves its event type, state, and security descriptor.
Name and type collisions use the shared guest object table. The name
disappears when the event loses its last reference.

The closed guest assigns a classic explicit DACL or the captured primary
token's default DACL on creation. The creator receives its mapped grant.
Later opens check the assigned DACL, including `MAXIMUM_ALLOWED`, before
publishing an independent handle. This path uses the guest token and guest
events for all lookups, access checks, and waits.

The named event descriptor also accepts the single high-integrity label
with no-read-up and no-write-up used by the installed CLR. Under the
captured no-write-up token policy, this label limits lower-integrity opens
to synchronization rights that the DACL grants. Lower-integrity callers
without relabel privilege cannot assign the high label on creation.
`NtQuerySecurityObject` returns the label when requested.
