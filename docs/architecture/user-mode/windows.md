[← Documentation home](../../../README.md)

# Windows process emulation

`rax-user` selects the Windows personality for an `MZ` executable, or with
`--os windows`. Supported guest machine types are PE32 i386 (`0x014C`), PE32+
AMD64 (`0x8664`), and PE32+ ARM64 (`0xAA64`). The CLI supports Windows and Unix hosts; all three guests execute through the
existing software ISA cores. Windows hosts select installed system DLLs by
default; Unix hosts retain built-in DLL services. `--windows-libraries native`
requires a Windows host, and `--windows-libraries builtin` explicitly selects
the portable built-in services. No separate sysroot is required for installed
Windows libraries. This selects the existing bounded native backend; it does
not imply complete Windows loader or service equivalence.
The x86 guest uses the x86 core's architectural compatibility mode; this does
not implement the complete WoW64 subsystem or its thunk DLLs. With installed
libraries, service calls of the x86 NTDLL are dispatched to the emulator's
supported NT services. Built-in libraries do not use this path. The synthetic
TEB selector does not establish WoW64 fidelity.

```sh
cargo run --bin rax-user --no-default-features --features user-windows -- program.exe argument
cargo run --bin rax-user --no-default-features --features user-windows -- --os windows --drive C=/guest --dll-path /guest/dll program.exe
```

In builds with `smir-jit`, a default feature of the root package, x86, x64 and
ARM64 guest code runs through the bounded native JIT of its CPU core, and the
interpreter runs the rest. The commands above build without it; use
`--features user-windows,smir-jit` to add it. `RAX_NO_JIT=1`, `--trace` and
`--mem-trace` select the interpreter for every instruction. See
[SMIR and native execution](../smir.md) for the coverage of each guest and host.

By default, the guest command line is the program name followed by the quoted
arguments. `--command-line TEXT` replaces all of it with the exact text, so the
arguments after the program are then ignored.

On Windows hosts, CLI drive mappings start with the native drive roots. On Unix
hosts, `C:` is the root directory of the host and no other drive is mapped.
`--drive` overrides individual letters.
UNC and device paths retain the existing unsupported-path
result. Windows hosts preserve all 32 bits of a guest exit code; Unix hosts
report the low eight bits. Linux/Darwin signal forwarding applies only to Unix
guests.

The loader validates PE structure, maps sections, applies relocations, resolves
imports and forwarders, constructs synthetic system DLLs, and builds process
parameters, environment, PEB, TEB, and loader lists. In load order and in memory
order, the executable is the first entry. Native DLL dependencies run
their TLS callbacks and `DllMain` before the executable starts. Built-in exports
occupy readable non-executable trap slots; the CPU's fetch fault enters checked
host implementations with the guest's original calling-convention state.
Static import failures identify the importing modules and the leaf failure.
The built-in API-set profile routes ETW provider and classic-provider contracts
to KernelBase, whose public names forward to the dormant NTDLL `Etw*` services.
Controller and legacy eventing contracts continue to select Advapi32.
The credentials, SDDL, and private and management service contracts select
Sechost. The group policy contract selects KernelBase.
Installed-library mode uses the selected Windows API-set schema.

For x64 GameOS binaries, `--windows-gameos` selects the built-in loader and
provides guest-local system and title memory partitions. Their configuration
queries report the emulator's shared memory budget. The profile models a
scoped guest lock-memory privilege for startup. The tools partition, memory
ownership changes, and host privilege operations are outside this model.
The GameOS product policy reports the guest OS SKU, and the native device
family query reports Xbox for x64 GameOS guests. The virtual-console
management device exposes a guest-owned handle and reports the portable
profile's zero capability mask for the XMem counter query.
The additional `--windows-gameos-analysis` option selects an offline launch
model. The process token exposes a synthetic `XBOX://LI` attribute and the
user SID returned to local COM clients is a private, guest-only identifier.
The offline primary token supports queries. Requests for other access
return an unsupported status. The guest virtual-console device accepts
matching queue registration, binding and
unregistration. The queue retains guest state and completes the handshake
locally. A guest service manager exposes the `RpcSs` running notification
through an APC to the thread that requested it. The guest accepts the GDK's
local COM client policy and exposes dormant WNF state subscriptions,
including a global connectivity state that reports initialized networking
with no connectivity. This lets the GDK report that offline networking is
ready to use.
The built-in `RegCreateKeyExW` opens keys already present in the registry
snapshot and reports access denied when an absent key would require a mutation.
The analysis profile supplies empty Winsock protocol and namespace catalogs
to the guest DLL. `RegQueryValueExA` converts registry string data to the
portable process ANSI encoding, while returning binary data byte for byte.
The UCRT `_vsnprintf_s` export handles the catalog's bounded byte formatting,
including the guest architecture's `size_t` representation of `_TRUNCATE`.
The UCRT secure wide formatter counts UTF-16 code units and uses the guest's
invalid-parameter handler on overflow.
`GetProcessMitigationPolicy` reads the same guest policy defaults exposed by
`NtQueryInformationProcess`, including the extension-point policy Winsock probes.
Fixed `GlobalAlloc` blocks come from the guest process heap and are released
through `GlobalFree`.
`GetVersionExA` and `GetVersionExW` report the configured guest version in
their respective record layouts. Manifest-based version overrides are outside
this model.
`GetSystemTimePreciseAsFileTime` samples the host realtime clock and writes
the guest's UTC timestamp as 100 ns intervals since 1601-01-01.
`GlobalMemoryStatusEx` reports the guest backing budget, current commitment,
and unreserved user virtual address space.
Its native COM client sees the packaged COM catalog as absent when the
registry has no selected data for that key. The offline profile reports
developer mode disabled.
The Game Runtime's activation requests for the Xbox companion VM return
`HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED)` with no COM interface. The runtime
can continue past services it treats as optional. Other activation requests
use the guest's COM library.
Its virtual storage adapter answers the XVD identification request on
`\\.\Scsi0:`. Its queue notification receive stays pending in the absence
of a publisher. Graceful disconnect reports that the peer is absent,
so the guest can tear down locally. Explicit cancellation completes the request with
`STATUS_CANCELLED` and dispatches its guest thread-pool I/O callback.
The analysis guest uses `RAX-OFFLINE` as its `GameCore\SandboxId`.
For loose titles with a configuration hive, the guest derives
`GameCore\AppInfo\PackageIdentity` from the package fields in that hive.
When the known x64 GDK 250405 Game Runtime loads a legacy GameConfigHelper
that lacks the two newer config parser exports, the offline profile binds
the runtime's config imports to a private adapter. It reads `TitleId` from
the mounted guest hive and writes the runtime's verified optional DWORD field.
Other fields keep their initialized defaults. Config override parsing and
package-name derivation from the runtime's config object return `E_NOTIMPL`.
The offline loader also supplies two named exports when the original x64
vendor DLL lacks them. `chad.dll!XDspConnectWithMaximumStreamLimit` validates
the buffer and channel arguments, clears the caller's handle, and reports
`HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND)` for a valid request because the
guest has no DSP device. `xpal.dll!XpalGetTitleOsInformation` packs the low
16 bits of the guest's major, minor, and build fields into return bits
63:48, 47:32, and 31:16, respectively. The original DLLs supply their
existing named and ordinal exports.
The `api-ms-win-core-psm-appnotify` contracts register process-local
suspend/resume and resource-constraint callbacks and return opaque guest
registrations. The standalone guest has no application lifecycle publisher,
so those registrations remain dormant until the caller unregisters them or
the process exits.
Queue delivery, real console launch credentials, host service bindings, and
raw disk access are outside the model.
The D3D12 and XMem direct transport probes report `STATUS_NOT_SUPPORTED`.
Win32 opens of `\\.\XgsKmd10` and `\\.\XboxGIP` report
`ERROR_FILE_NOT_FOUND`. The portable profile has no Xbox graphics or
GameInput device.
The GameOS analysis profile opens the guest XvcMgmt device through
`\\.\xvcmgmt`. Its synchronous input-notification controls allocate and
release guest event registrations. The offline device has no input producer.
The public `RaiseFailFastException` terminates the guest with its exception
code and bypasses guest exception handlers.
The offline RPC namespace exposes a local, read-only `\RPC Control`
directory and its guest security descriptor. RPCRT4 can construct a
self-relative descriptor for a local RPC endpoint.
An endpoint-mapper connection returns the guest namespace's missing-port
status when the standalone profile has no RPC server.
On x64, RPCRT4's SwitchBack table selects a direct guest procedure by
the Windows 10 compatibility GUID or the table's default branch.
The x64 compiler stack probe grows the guest's guard frontier and
preserves the frame size for the caller's stack allocation.
`AllocateAndInitializeSid` creates a binary SID in the guest process heap.
Guest code can validate the SID and release it through `FreeSid` or the
process-heap release path used by GameInput. Allocating a SID creates no
token or security subject.
Win32 I/O completion ports can be created without a file association.
Their queues support explicit posting, FIFO dequeue, timeouts and close
notification in the guest scheduler. Overlapped file associations and
Windows thread-concurrency scheduling are outside this model.
GameOS NUMA queries report the available memory of the single guest node.
The portable Win32 locale queries use the guest's US English default
(`en-US`, LCID `0x0409`). The default geographic region uses GameOS's
`001` world fallback. Locale-name conversion covers the portable default,
neutral English and the invariant locale.
The built-in GameOS registry reports the FIPS, legacy LSA and optional
cryptography configuration policy paths as absent when no selected snapshot
provides them.
A portable x64 GameOS title launched with host filesystem access can mount its
sibling `microsoft_gameconfig.bin` as `HKLM\GAMECONFIG`. The mount reads a
bounded clean REGF hive, including values, child order and child timestamps.
It provides read-only guest keys. Hive recovery and segmented large values
require additional support.

Run the offline analysis profile from a host with the original GameOS
system tree and local GDK and vendor DLL inputs.

```sh
tools/user/windows/run-gameos-analysis.sh \
  "$GAMEOS/EmbeddedXvd" "$TITLE_EXE" "$GDK_RUNTIME" "$GDK_GRAPHICS_DIR" "$VENDOR_DLL_DIR" \
  --dll-path "$GAMEOS/bins2" --dll-path "$GAMEOS/bins" --strace
```

The launcher uses `target/release/rax-user` by default. Set `RAX_USER` to
select another build. It creates a temporary C: drive under `TMPDIR` and
copies the selected GDK runtime to its System32 for restricted DLL lookup.
It selects `d3d12_xs.dll` and `xgs12_pc_xs.dll` from the GDK graphics
directory and `gameinput.dll` and `xg_xs.dll` from the vendor directory.
The verified GameConfig adapter expects the x64 GDK 250405
`GXDK/gameKit/symbols/xgameruntime.dll`, SHA-256
`129685488c964908fb347000acc26ab4efddfec4a5038916b4d2623ef8cfa2ec`.

The legacy Win32 processor topology query reports one core, node and package.
The process priority-boost setting is stored and returned but does not affect
scheduling. Deterministic mode uses cooperative time slices. Parallel mode, and
automatic mode with several threads, run guest threads on separate host threads.
[Windows threads and waits](windows-threading.md) describes the mode selection.
`GetStartupInfoW` reads the live process parameters, including the startup flags and applicable standard handles.
XMem can create a partition-owned 64 KiB user-physical section and reserve
address space against it without committing memory. Its graphics reservation
and nonpaged reserve-and-commit requests preserve CPU permissions and the
guest commitment budget. GPU mappings, physical-page allocation, and
physical-page remapping require additional services.
Current-process token queries report the portable profile's unprivileged
guest state, including absence of elevation, UIAccess and AppContainer.
`RtlQueryPackageClaims` reports the portable primary token as unpackaged.
`RegOpenUserClassesRoot` reports the absence of a loaded user classes hive.
The guest KsecDD provider watch retains a guest event on the device file.
The guest CNG entropy request returns 48 bytes of fresh randomness and reports
its length through synchronous `DeviceIoControl`. The PRNG's seed-generation
query reads the boot-local field in guest shared data.
The portable device has no external provider changes to deliver.
Built-in thread-pool APIs support default-environment timer and work
registration and closure. Work runs on guest worker threads and can signal
a retained event upon callback return. Timers can be armed and canceled, with
delivery at expiration remaining a distinct unsupported boundary.
Thread-pool waits (`CreateThreadpoolWait`, `SetThreadpoolWait`) run their
callback once when an event is signaled. They accept only an event handle with
synchronize access; a timeout and a custom callback environment are unsupported.
The CRT startup paths include the UCRT's C locale and private startup aliases,
plus MSVCRT numbered locks and the DLL-owned `__dllonexit` registration table.
The UCRT's bounded `_strnicmp` uses C-locale case folding. Its scalar math
exports marshal arguments and results through the guest floating-point ABI.
Its narrow and UTF-16 buffer formatters read guest variadic arguments for integer and
string conversions and apply UCRT truncation and termination policies.
In a byte buffer, wide strings convert for U+0000 through U+00FF in the C locale,
and other characters report `EILSEQ`. Floating-point formatting, explicit locales
and wide-character arguments (`%C`, `%lc`) in byte buffers are not supported.
The UCRT reads Unix epoch seconds from the host wall clock through `_time64`
and uses the host entropy source for `rand_s`.
The core CRT level-one API set uses the same built-in UCRT, including its raw
memory exports. The level-two API set uses KernelBase, which forwards its
initializer table walkers to UCRT and registers x64 DLL exit callbacks in the
caller’s encoded `__dllonexit3` table.
`InitOnceExecuteOnce` runs the guest initializer synchronously. A callback
that returns failure leaves the one-time record available for retry.
`InitOnceBeginInitialize` and `InitOnceComplete` share the same initialization
record and publish a single context. Synchronous contenders wait for the
initializer, while asynchronous contenders can prepare a context concurrently.
`RtlRunOnceExecuteOnce` shares that state and returns NTSTATUS. Its callback
receives the caller's optional context pointer.
`LocalAlloc` and `LocalFree` support fixed allocations on the guest process heap.
The native RTL heap entry points use the same guest heap model. RTL resource
acquisition supports shared and recursive exclusive locking with scheduler
waits. Native SRW lock calls use the Win32 scheduler implementation. The
GameOS profile accepts image-initialized x64 critical sections when their
static initialization flags and same-image debug record identify the lock.
Win32 system information reports the guest address bounds and the configured
number of virtual processors, with the structure laid out for the calling ABI.
The legacy topology query still reports one core, so the two results differ when
several virtual processors are configured.
Module path queries use the guest loader's recorded names. DLLs supplied
through a mapped system directory retain that guest directory in path
comparisons during process attach.
Without installed libraries, `NtQueryVirtualMemory` also gives the mapped file
name of a module, and `NtOpenSection` opens the `\KnownDlls` sections of built-in
DLLs. See
[Built-in module and object
services](windows-services.md#built-in-module-and-object-services). Environment
variable queries read the active guest process parameters and use the portable
Windows-1252 code page for ANSI strings. Native debugger queries report that no
debugger is present. See [Debugger
state](../../../crates/user/windows/src/native-runtime.md#debugger-state) for the
classes and their limits.

Installed registry selection includes the fixed machine
`System\Software\Microsoft\Command Processor` path. Its immutable record
retains native absence or a complete bounded subtree and captured access.
Both shared views must agree on presence and physical contents; retained
MACHINE handles preserve routing across duplication and namespace replacement.
Other System paths remain outside that selection. The
[independent native campaign](../../specifications/windows/native-system-command-processor/README.md)
separates measured absence and parent-handle mechanics from synthetic positive
leaf contents and from complete CMD startup qualification.

Installed selection also captures the creator's complete fixed
`Software\Classes\Local Settings` subject, including its captured primary-hive
and separate Classes-hive aliases. Both shared views retain native grants,
raw values and ordered child metadata. This subject uses its own bounded
aggregate domain; existing startup-subject limits remain unchanged. Guest
handles retain creator routes after namespace replacement. The
[native Local Settings controls](../../specifications/windows/native-local-settings/README.md)
describe the snapshot digest, native open/tag measurements and evidence limits.

`GetCommandLineA` converts the process's UTF-16 command line with the named
Windows-1252 best-fit process-code-page profile and returns one process-owned
guest buffer on repeated calls. This includes mappings that can change narrow
command-line syntax (U+FF02 to `0x22`, for example); it does not imply that
every host Windows process uses code page 1252. The retained
[GetCommandLineA contract and mapping evidence](../../specifications/windows/crt-startup/README.md)
identify the conversion profile and its unknown surrogate-pair behavior.
For at most 32,768 scanned UTF-16 code units, the single-byte profile writes
at most 32,768 encoded bytes plus one NUL byte. Initial conversion costs
O(N log 698) time and O(N) guest bytes for N code units; later calls reuse
the pointer in O(1) time without another guest allocation.

`VirtualMemory` distinguishes reserved and committed pages, allocation
granularity (65,536 bytes), page size (4,096 bytes), guard consumption,
decommit/recommit zero filling, protection, and `MEMORY_BASIC_INFORMATION`
layouts. Reserved-page metadata uses sparse state runs rather than one entry per
virtual page. Deterministic mode runs one guest thread at a time. In parallel
execution, `VirtualAlloc`, `VirtualFree` and `VirtualProtect` do not stop the
other guest threads, so a mapping can change while another thread executes.
Embedders must not change mappings through retained address-space clones concurrently
with execution; the underlying address-space contract forbids that operation.
Commitment is charged against
the configured guest arena, refunded on decommit/release, and checked before
allocating an image-sized host buffer. Heap reservations commit pages lazily;
failed initialization/reallocation preserves allocation metadata and old blocks.

The current DLL surface is defined by `crates/user/windows/src/dll/`, including core
process, memory, heap, console handle, loader, exception registration, TLS,
thread/APC, synchronization, handle and synchronous file services. The
implemented service profiles are recorded in
[windows-services.md](windows-services.md),
[windows-threading.md](windows-threading.md), and
[windows-files.md](windows-files.md), with checked dynamic DLL and notification
profiles in [windows-dll-lifecycle.md](windows-dll-lifecycle.md). API names alone do not establish complete
parameter coverage. Raw NT service numbers are resolved from installed libraries
only. Complete CRT/GUI/network/registry personalities and modern
LoadLibraryEx/search policies remain incomplete.

With installed libraries, `cmd.exe`, a child `cmd.exe`, `findstr.exe` and
`sort.exe` run to completion and match native Windows in the
[installed-process workflow](../../../.github/workflows/windows-installed-process.yml).
The [installed runtime record](../../../crates/user/windows/src/native-runtime.md)
names the hosts and the CI run. Completion of other installed programs is not
established.

ARM64EC is a distinct ABI and is not admitted as an ARM64 process.
With installed libraries on ARM64 builds 29704 and 29708, an x64 process can run
the ARM64EC code ranges of its images. Complete startup of such a process
[is not established](../../specifications/windows/native-arm64ec-bridge/README.md).
On other ARM64 builds, an x64 program with installed libraries does not start.
Built-in libraries do not run ARM64EC code.

`NtContinue` replaces the context and
then delivers pending alerts and user APCs when `TestAlert` is nonzero.
Over-aligned static TLS, aggregate/vectorcall signatures,
ARM64 authenticated-return behavior under FEAT_PAuth, SVE/custom unwind records,
and x64 unwind versions other than 1 are explicitly outside the admitted
implementation. API parameter branches must be checked individually; available
exports do not imply complete Windows coverage.

The named MSVCRT/UCRT allocation, error-state and locale-independent memory/string
foundation, plus the stateless VCRUNTIME140 buffer/search subset, is recorded in
[windows-crt.md](windows-crt.md).
Its custom-entry import fixtures do not establish normal compiler CRT startup,
standard I/O, complete runtime export/ordinal ABI, or native CRT equivalence.

The required `_initterm` / `_initterm_e` constructor-table dependency is covered
by [windows-crt-initializers.md](windows-crt-initializers.md), including lazy,
reentrant guest callbacks and first-error termination. Ordinary compiler startup
has argument/environment dependencies covered by
[windows-crt-startup.md](windows-crt-startup.md), including true data cells,
CP1252-before-parse conversion, width transitions and wildcard expansion.
Explicit UCRT on-exit table infrastructure is implemented in
[windows-crt-onexit.md](windows-crt-onexit.md), with real guest callbacks,
independent detached generations and checked ownership/fault continuations.
Real CRT stream/descriptor storage and bounded binary/ANSI-text byte I/O are
implemented in [windows-crt-stdio.md](windows-crt-stdio.md), with genuine
per-ABI bindings, actual guest buffers, flush/close and captured I/O frontiers.
Genuine UCRT runtime-global ordinary/quick registration is implemented in
[windows-crt-global-registration.md](windows-crt-global-registration.md),
separately from DLL-local tables. Table execution and registration share a
recursive exit lock. That registration group's historical validation did not
admit termination.
Dynamic retail desktop UCRT termination is now implemented in
[windows-crt-exit.md](windows-crt-exit.md): full/quick/minimal cleanup,
executable TLS callbacks, per-thread terminate handlers, software-global
SIGABRT/SIGTERM and bounded abort controls. Normal terminating UCRT DLL detach
flushes initialized streams; forced termination does not. Synthetic HLE
filters are offered after inner guest exception search; selected handlers
run after available inner unwind handlers, with explicit diagnostic rejection
of unsupported collided-unwind protocols.
Unmodified `main` and `wmain` test programs start and exit normally on all three
architectures. The built-in libraries still lack the language exception handlers,
such as `__C_specific_handler` and `__CxxFrameHandler3`, formatted output to
streams, and process termination functions in MSVCRT.
[Windows CRT foundation](windows-crt.md) lists the other missing parts, such as
opening files by name and seeking.
Custom-entry probes do not establish ordinary startup. Native opaque-table
private behavior remains unknown.

CFG enforcement and enabled mitigation-policy reporting are not implemented.
An instrumented image may retain its own no-op CFG fallback; admitting that
image does not mean CFG target validation ran. Microsoft documents compatibility
with CFG-unaware systems in [Control Flow Guard](https://learn.microsoft.com/en-us/windows/win32/secbp/control-flow-guard).

Ordinary-thread creation retains its eager-commit stack profile. Fiber stacks
now honor initial commitment and checked guard growth, including HLE/SEH setup;
exact native private margins and growth quantum remain unknown. See
[Windows fibers/FLS](windows-fibers.md). x64 unwind version 1 and supported ARM64 unwind
records have explicit decoders; unsupported metadata must fail before applying
an invented context. The fixed ARM64 Windows CPU is ARMv8.2 without FEAT_PAuth:
`pacibsp` and `autibsp` execute as hints. Its unwinder admits full `.xdata`
`0xFC` and packed `CR=2` records, counting the PAC instruction in partial
prolog and epilog selection without claiming authenticated-return support. The
[Microsoft ARM64 unwind format](../../specifications/windows/microsoft-docs/arm64-exception-handling.md)
defines both records. A compiled PE fixture exercises exception search and
resume across full and packed PAC-marked frames. Native Windows differential
coverage is unknown.

PE32 x86 `KERNEL32!RtlUnwind` admits a non-null target registration and
continuation PC. It calls handlers on inner records with
`EXCEPTION_UNWINDING`, unlinks each only after `ExceptionContinueSearch`, and
resumes at the target PC with `ReturnValue` in EAX. It checks both target-record
words before any callback or synthetic allocation, including a page crossing.
The continuation stack pointer is the post-stdcall caller ESP in this bounded
profile; the public
[Microsoft RtlUnwind contract](../../specifications/windows/microsoft-docs/rtlunwind.md)
does not specify that private ESP formula. Exit unwind and collided unwind
remain unsupported. A compiled PE32 fixture imports the public export and
checks the inner callback, chain head, EAX, ESP, and non-returning continuation.

`RtlAddFunctionTable` and `RtlDeleteFunctionTable` admit fixed, guest-owned
function tables for x64 and ARM64. The table pointer is the deletion identity;
entries remain in guest memory and are read again during lookup, so code,
table, and unwind metadata may reside in separate mappings. `BaseAddress` is
added to 32-bit relative fields with checked arithmetic. A dynamic table can
supply a match when PE `.pdata` misses, including a PC inside a loaded image;
overlap between static and dynamic matches is rejected because native
precedence has not been established. Unsorted dynamic entries are scanned
linearly. A malformed live entry, inaccessible
guest metadata, or ambiguous dynamic match fails closed instead of creating
a leaf frame. The RAX registration profile rejects zero-length arrays,
duplicate table pointers, and registrations that would exceed 65,536 total
entries across tables; these are admission policies, not asserted native-Windows
return behavior. The public
[add](https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtladdfunctiontable)
and [delete](https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtldeletefunctiontable)
contracts define fixed-array registration and pointer-based deletion;
[Microsoft's function-table types](https://learn.microsoft.com/en-us/windows/win32/devnotes/function_table_type_enum)
include sorted and unsorted dynamic tables. Callback, growable and history-table
interfaces remain unsupported. Native overlap precedence and mutation semantics
are unknown.

For x64 and ARM64, the public `RtlLookupFunctionEntry` HLE consults the same
active image and fixed dynamic tables used by exception search. A hit returns
the original guest address of its architecture-specific function-table record
and writes the 64-bit image or registered base to `ImageBase`. A miss returns
NULL without changing `ImageBase`; this no-write miss behavior is an explicit
RAX profile, since the published contract does not specify that output on a
miss. Only a NULL `HistoryTable` is admitted; non-NULL history-table behavior
remains unknown and is rejected with a diagnostic. Ambiguous matches and
malformed or inaccessible live entries retain the existing fail-closed lookup
policy. The public [lookup contract](https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtllookupfunctionentry)
specifies a pointer to the matching record or NULL; the dynamic-base output is
inferred from the [registration base contract](https://learn.microsoft.com/en-us/windows/win32/api/winnt/nf-winnt-rtladdfunctiontable).

Exception walks retain visited registration/frame states across guest handler
continuations and stop explicitly on cycles or after 4,096 distinct states.
This ceiling and malformed-walk diagnostics are personality policies, not
measured native Windows limits or error-status equivalence. Guest record/TEB
faults remain checked; a failed table read must not become an invented leaf
frame. Failed frame restoration marks the stack invalid and follows the checked
unhandled path with the original classified exception. Active dispatcher-record
or TEB access faults remain terminal after guard classification rather than
recursively redispatching through the broken walker.

Dispatcher-originated guest callbacks now use checked guest-call setup for
vectored exception handlers (VEH), vectored continue handlers (VCH), the
unhandled-exception filter, x86 frame-search handlers, and x64/ARM64 table
`EHANDLER` search. If setup faults before the callback starts, the selected
continuation remains in its pseudo-dispatcher frame. RAX classifies the fault,
places the nested exception below the retained dispatcher scratch, and saves
a synthetic retry context at a private `ntdll` trap. A guest handler that
repairs the fault can resume at that exact PC and stack pointer; the trap
admits the retry only while the matching dispatcher frame still owns it. A
mismatched trap PC/SP is rejected; same-height diversion to another PC
abandons the pending call, while a lower nested-handler stack retains it. The
adjacent `+8` resume half-slot is not a retry entry. At most four
callback-setup faults are admitted cumulatively per dispatcher frame; a fifth
fails with a diagnostic before another nested dispatch. This limit and the
private frontier are RAX policies, not measured native Windows behavior.

For a one-pointer VEH/VCH/filter callback, the current x86
[`__stdcall` setup](../../specifications/windows/microsoft-docs/stdcall.md)
reserves 16 bytes for arguments, writes one 4-byte argument and a 4-byte
return slot; the
[x64 calling convention](../../specifications/windows/microsoft-docs/x64-calling-convention.md)
requires 32 bytes of shadow space and the setup writes an 8-byte return slot.
A [one-shot guard](../../specifications/windows/services/fibers/creating-guard-pages.md)
on that return slot can therefore fault after the exception records are
written but before the selected callback starts. The checked path retains
that callback across one-shot guard consumption, including x86 frame-search
`EHANDLER` callbacks with four pointer arguments. The VCH guard-rearm test
explicitly models an interleaving between a VEH return and its
callback-return trap; it does not establish native Windows scheduling or
nested-handler precedence. Under the
[Windows ARM64 ABI](../../specifications/windows/microsoft-docs/arm64-windows-abi-conventions.md),
the one-pointer callbacks and four-pointer table `EHANDLER` call fit in
registers and write no callback-stack bytes. Zero-byte setup no longer
preflights or consumes a stack guard merely because the chosen SP lies below
`StackLimit`; a subsequent guest memory access can still fault or grow the
stack. Native dispatcher SP/growth and private retry semantics are unknown.

The x86 frame search also initializes a 4-byte `DispatcherContext` scratch
word before either a TEB frame handler or a selected synthetic-scope unwind.
RAX now retains that already-selected operation if the word's checked
allocation or zero write faults. It publishes the scratch cursor only after
the write succeeds, so a repaired guard retries the same address without
revisiting the registration or re-offering the disabled scope. An exhausted
stack guard keeps `STATUS_STACK_OVERFLOW` rather than being reclassified after
guard consumption. The existing private retry PC/SP, ownership check and
four-fault cap apply. This is a bounded RAX dispatch policy: the retained
[Microsoft guard-page reference](../../specifications/windows/services/fibers/creating-guard-pages.md)
specifies one-shot consumption, but does not specify this x86 scratch layout
or private retry behavior.

Checked callback setup and the guest-call writer now share
`call_stack_layout`: the reserved ABI frame determines SP, but checked
preflight requests only the stacked-argument bytes and return slot actually
written by the setup, in writer order. For one to four x64 pointer arguments,
only the 8-byte return slot is written; an armed guard confined to the unused
32-byte shadow area is not consumed. A fifth argument adds an 8-byte stack write,
which is probed at its actual address and can fault there. On x86, up to
12 bytes of 16-byte alignment padding after the stacked arguments are not
written or probed; on ARM64, a single argument beyond X0–X7 leaves 8 bytes
of unwritten alignment padding. A later guest access to any such reserved
space retains normal memory-fault behavior. With 4,096-byte pages and
16-byte-aligned callback frames, the x86 and ARM64 trailing padding shares
a page with the final actual argument write, so an isolated guard-on-padding
test is unavailable; those two padding cases are source-derived rather than
independently guarded. Native dispatcher preflight and partial-write ordering
are unknown.

If a repaired dispatcher later needs to raise another exception, such as for
an invalid `EHANDLER` disposition or continuing a noncontinuable exception,
RAX fails closed with a diagnostic. It does not unwind from the private trap's
invalid `+8` half-slot or reinterpret its scratch as a guest return frame.
The precise native nested-raise context is unknown.

Public `AddVectoredContinueHandler` and `RemoveVectoredContinueHandler`
are exposed by the synthetic KERNEL32 and KERNELBASE DLLs. A zero
`ULONG First` appends a VCH; any nonzero value prepends it. VCH and VEH registrations
share one process-scoped, monotonically increasing opaque-handle sequence.
Registration fails without mutation for a NULL callback, an exhausted
64-bit counter, a handle that would truncate to NULL or another value on
x86, or a collision with either family. Removal affects only the family
that issued the handle and returns nonzero on success, zero otherwise.
The NULL-handler and handle-exhaustion behavior is an explicit RAX admission
policy; the [retained Microsoft Add, Remove and callback references](../../specifications/windows/services/vch/README.md)
do not establish native handle encoding or those boundary results. Registered
handlers remain in the process list after their containing DLL unloads, as
the Add contract states. The VCH export table is appended after the existing
KERNEL32/KERNELBASE tables: since synthetic ordinals and function trap slots
are assigned in enumeration order, earlier exports retain their indices.
This does not claim native DLL ordinal equivalence.

Function-table binary search still requires sorted `.pdata` input.

## Assumption Register

| ID | Assumption | Basis | Dependent result | Stress test | Falsification probe | Status |
|---|---|---|---|---|---|---|
| A1 | Classic x86/x64/ARM64 ABI machine types select separate guest modes; ARM64EC is outside these machine types | Microsoft PE/ABI references and `WinArch::from_machine` | CPU and scalar call ABI selection | Machine/header mismatch and reserved machine type | `user_windows` unsupported-image test and ABI register/stack unit tests | Confirmed within admitted scalar scope |
| A2 | In builds with `smir-jit`, budgets above one instruction run through the bounded native JIT and the interpreter runs the rest; `RAX_NO_JIT=1` or a build without `smir-jit` interprets every instruction | `WinCpu::run` calls the bounded run of each CPU adapter | Instruction frontier, code invalidation and scheduling | Self-modifying memory and budget 0/1 | CPU budget and executable-write epoch tests | Confirmed by source and unit execution |
| A3 | RAX accepts its documented format-validation profile, not the unpublished Windows loader acceptance set | Microsoft PE Format, parser bounds | Image loading | Truncated headers/directories, hostile relocations | The PE parser tests in `rax-user-core`; compare patched images under native Windows to test equivalence | Confirmed for parser suite; native equivalence unknown |
| A4 | Private PEB/TEB fields use the supplied compatibility offsets | Existing layout tables; private Windows layouts are not fully documented | Guest-visible environment and TLS | Compiled FS/GS/X18 reads and memory structure sizes | Compare private fields against a specific Windows build's symbols; run public layout probes | Retained for private fields; public MinGW probes confirmed; native symbols unknown |
| A5 | Reported Windows version is configuration, not proof of service-number compatibility | Version object; x64 SYSCALL and ARM64 SVC numbers are resolved from the selected NTDLL and Win32u images, and built-in libraries have no such table | Version fields, and rejection of raw system calls with built-in libraries | Direct SYSCALL/SVC for each guest | Scheduler raw-service diagnostic tests | Confirmed by explicit rejection without a service table |
| A6 | Malformed context groups, alignment, selectors, or MXCSR use a configured rejection policy, not a native NTSTATUS oracle | SetThreadContext documentation and checked ISA restoration APIs | NtContinue and continuation restoration | Late selector/FP rejection after integer changes | Context transaction tests and NtContinue unit test; native malformed-context run would falsify status equivalence | Confirmed transactionality; exact native status unknown |
| A7 | Guest mappings remain stable through memory preflight and bounded-buffer initialization/copy | Every service holds the process lock; AddressSpace::probe populates every checked page. In parallel execution, other guest threads keep running during a fixed list of services (such as waits, locks, heap, virtual memory, `ReadFile` and `WriteFile`) and can write the same memory; all other services stop them first | Heap rollback and guest-byte preservation | Fault on last page; source/destination protections differ; partial commitment exhaustion | Heap adversarial tests; concurrent mapping mutation would falsify this contract | Confirmed for mappings; memory contents are stable only while the other guest threads are stopped |
| A8 | Compiler-profile TLS storage, IAT, SafeSEH, cookie and PE-owned unwind metadata/handler locations belong to the owning image; dynamically registered tables follow A14 instead | PE typed VA/RVA fields and explicit RAX admission policy | Restricted image acceptance, initialization and unwind reads | Foreign but mapped PEB/other-image pointers | Loader/unwind negatives; compare identical patched images under native Windows | Retained PE admission restriction; native cross-image acceptance unknown |
| A9 | Exception function tables are sorted by function address as the PE Format requires | PE Format .pdata section and binary-search parser | Function-table absence and lookup | Reordered or overlapping entries in otherwise bounded directories | Full-table order validation or a reordered-table regression would falsify sorted-input conformance | Retained format prerequisite; global order validation is incomplete |
| A10 | CI reachability checks consume the inspected indentation and simple shell forms | Current ci.yml/full-suite.yml commands | Workflow target-selection regression | Commented flags, harness arguments, unrelated jobs, --no-run | Matcher-negative tests; alternate workflow syntax requires re-audit | Confirmed current forms; retained syntax prerequisite |
| A11 | The process code-page profile is fixed at Windows-1252, and a successfully materialized ANSI command line remains process-owned | Retained Microsoft `GetCommandLineA`/best-fit mapping evidence and the current code-page table | Narrow command-line bytes and repeated-call pointer | Best-fit syntax changes, unmappable BMP character, failed first read/write, repeated call | Three-ABI kernel tests; a native process configured for another ACP falsifies universal-1252 interpretation | Retained fixed-ACP profile; tested within RAX |
| A12 | The Windows ARM64 guest CPU remains ARMv8.2 without FEAT_PAuth; PACIBSP/AUTIBSP are hint-space no-ops | `WinCpu::new(Arm64)` selects `A64UserCpu::new`, whose v8.2 feature set excludes PACA/PACG | Admit `0xFC` and packed `CR=2` unwind markers as counted no-ops | Exception in a partially executed PAC prolog/epilog, full and packed records | CPU-profile unit assertion and compiled-PE unwind tests; enabling PACA/PACG without propagating feature state to the unwinder falsifies this admission | Confirmed in the fixed Windows profile; future configurable PAuth unsupported |
| A13 | The admitted x86 `RtlUnwind` continuation uses post-stdcall caller ESP; the public API contract does not expose native ESP restoration details | Existing HLE x86 `Stdcall` callsite and Microsoft `RtlUnwind` TargetIp/ReturnValue contract | Guest continuation stack and EAX after unwinding inner records | Inner handler mutates context or registration links; unreadable/cross-page target; caller has nested frames | Compiled PE32 callback/ESP witness, target preflight and post-callback fault tests; native Windows context trace would falsify ESP equivalence | Retained RAX continuation profile; native ESP equivalence unknown |
| A14 | Fixed dynamic function tables retain the original guest array pointer and live entry bytes until deletion; ambiguous overlap and malformed mutation are rejected instead of selecting an undocumented native winner | Public `RtlAddFunctionTable`/`RtlDeleteFunctionTable` pointer contracts and documented sorted/unsorted table classes; native precedence is not specified | x64/ARM64 dynamic lookup, unwind provenance and deletion | Unsorted entries, duplicate pointer, code inside a PE with no static match, mutated or inaccessible entry, two matching tables | Unit and compiled-PE tests for registration, guest-owned metadata, handler continuation, deletion and failure paths; a native Windows differential for overlap/mutation would distinguish this RAX policy from native behavior | Retained RAX admission policy; native overlap/mutation behavior unknown |
| A15 | Public lookup with NULL `HistoryTable` writes the registered base for a dynamic hit, preserves caller `ImageBase` bytes on a miss, and rejects non-NULL history tables | Microsoft documents hit/miss pointer and `ImageBase` output but not miss-side effects; `RtlAddFunctionTable` defines the dynamic RVA base; no verified non-NULL history-table layout is available | x64/ARM64 `RtlLookupFunctionEntry` HLE and compiled lookup witnesses | Static versus dynamic hit; deleted-table miss with sentinel; invalid output pointer; non-NULL history table; overlapping tables | Unit and compiled-PE lookup tests establish the RAX profile; a native Windows differential with sentinel outputs and a history table would falsify claimed native equivalence | Retained RAX profile; native miss-side effects and history-table behavior unknown |
| A16 | A repairable x64 `EHANDLER` setup fault may resume a retained callback only at the private retry PC and its saved scratch SP; four setup faults per dispatcher frame are admitted cumulatively | Checked `Flow::CallChecked` table search, dispatcher frame ownership and retry trap; no verified native private-frontier or retry-limit contract | Nested fault dispatch, exact continuation identity, abandonment and bounded rearm behavior | One-shot and repeatedly rearmed guards; fresh trap, `+8` half-slot, changed PC/SP, nested handler declining the fault | `x64_ehandler_callback_guard_fault_veh_repair_preserves_selected_handler`, `x64_rearmed_dispatcher_callback_guard_faults_stop_before_fifth_nested_dispatch`, `x64_dispatcher_retry_is_abandoned_when_nested_veh_changes_context_pc_or_sp`, and exact-frontier bridge tests; native Windows context trace would test equivalence | Retained RAX policy; native retry frontier, limit and nested precedence unknown |
| A17 | The current ARM64 four-argument `EHANDLER` setup uses register arguments and performs no guest callback-stack write | `call_guest_on` ARM64 argument branch and four-argument table-search call | Reachability of the x64 guard-write regression on ARM64 | Protect the would-be callback stack; add more than eight arguments or a checked stack allocation | `arm64_four_register_callback_args_need_no_stack_write`; an added stack store for the four-argument call would falsify this bounded claim | Confirmed for the current four-argument path; other ARM64 callback faults remain possible |
| A18 | A post-repair pseudo-dispatcher `Flow::Raise` cannot safely use the generic export `+8` frontier as a guest nested-raise context | The private retry slot has no resume half-slot or guest return frame; no verified native context rule | Invalid-disposition and noncontinuable-continuation handling after repair | Return both invalid and noncontinuable dispositions after a repaired callback; attempt outer VEH catch | `x64_repaired_dispatcher_rejects_unsupported_ehandler_raise_without_scratch_search`; a native context trace could establish a different supported continuation | Retained fail-closed RAX policy; native nested-raise context unknown |
| A19 | Checked x86/x64 VEH, VCH and unhandled-filter setup, plus x86 frame-search setup, can retain a selected callback at the existing private dispatcher retry frontier after a callback-stack write fault | One-pointer x86/x64 callback layouts, four-pointer x86 frame-handler layout, checked `Flow::CallChecked` paths and dispatcher frame ownership; no verified native private-frontier contract | Guard-fault repair, selected callback identity, nested search and abandonment | One-shot guard; persistent read-only page; rearmed guard; registration mutation; nested `ContinueSearch`; changed context PC/SP; fresh private trap and `+8` half-slot | Run the complete library test binary, including `x86_frame_handler_guard_setup_fault_is_repaired_by_veh`, `x86_veh_guard_setup_fault_retries_original_vectored_slot`, `x64_veh_callback_guard_fault_repair_preserves_selected_handler`, `x64_vch_callback_guard_fault_repair_preserves_selected_handler`, and `x64_unhandled_filter_callback_guard_fault_repair_preserves_selected_filter`; native Windows context trace would test equivalence | Retained RAX policy; native nested precedence and retry equivalence unknown |
| A20 | ARM64 callbacks with at most eight integer/pointer arguments perform no setup write and need no write preflight, even when the chosen SP is below the current stack limit | Windows ARM64 register-argument ABI and current `call_guest_on`/zero-byte `prepare_call` branches | VEH/VCH/filter and four-argument `EHANDLER` reachability, one-shot guard and `StackLimit` preservation | Put an armed guard immediately below the original records; place SP below `StackLimit`; cross from eight to nine arguments | `arm64_veh_register_only_callback_does_not_preflight_untouched_stack_guard`, `arm64_veh_register_argument_setup_does_not_touch_guard_below_records`, `arm64_four_register_callback_args_need_no_stack_write`, and the nine-argument `callback_stack_writes_classify_protection_and_both_guard_types`; a native dispatcher trace would test SP/growth equivalence | Confirmed for current register-only setup and nine-argument write boundary; native dispatcher SP/growth unknown |
| A21 | Checked callback preflight should cover exactly the byte spans written by `call_guest_on`, not all reserved ABI shadow/alignment bytes | Shared `call_stack_layout` supplies the writer and preflight; x64 calling convention requires but does not itself write the shadow store; x86/ARM64 alignment is a reserved layout property | Guard classification, callback admission and original continuation ownership on all three ABIs | Guard x64 unused shadow while keeping return slot writable; put fifth x64 argument in a guarded page; guard x86/x64 arguments while denying the earlier return-slot page; vary x86 argument counts 1–4 and ARM64 stacked counts 1–2 to expose padding | `x64_checked_callback_does_not_probe_unused_shadow_guard`, `x64_fifth_callback_argument_faults_at_actual_guarded_stack_slot`, and `callback_preflight_preserves_first_actual_write_fault_order`; inspect `call_stack_layout`/`call_guest_on` for x86/ARM64 padding and add direct layout assertions, because 4,096-byte page protection cannot isolate their trailing padding | Retained source contract; x64 direct boundary and x86/x64 first-write-priority tests exist, isolated x86/ARM64 padding guard tests do not; native preflight ordering unknown |
| A22 | VCH and VEH use process-scoped opaque, nonzero handles from one checked pointer-width-bounded sequence; NULL handlers and exhausted/colliding handles fail without registration, while removal is family-specific | Microsoft Add/Remove VCH signatures and first/last contract; `SehState` ownership, `add_vectored`/`remove_vectored` and guest pointer-width conversion; native handle encoding and NULL-handler behavior are undocumented in the retained pages | Public VCH/VEH registration identity, x86 return/removal ABI and fail-closed boundaries | Duplicate callback pointers, alternating VEH/VCH registration, both cross-family removals, NULL handler, x86 `0xffff_fffc + 4 = 0x1_0000_0000`, 64-bit counter overflow and injected occupied handle | Focused VCH HLE and compiled PE tests establish the RAX profile; a native Windows probe of duplicate/NULL/boundary registration and cross-family removal would test equivalence | Retained RAX policy; native handle representation, NULL-handler result and exhaustion behavior unknown |
| A23 | The RAX x86 dispatcher may retry only its selected 4-byte `DispatcherContext` initialization at the owned private PC/SP after a repairable guard or stack-overflow setup fault, without replaying registration/scope selection | The current x86 HLE word layout, `stack::prepare`, existing private dispatcher retry owner and Microsoft's one-shot guard contract; no verified native x86 private-scratch rule | Exact callback identity, scratch address, nested fault status and cumulative four-fault limit | Lower-page one-shot guard, selected synthetic scope, changed TEB handler pointer, exhausted stack guard, repeated rearm and context abandonment | Focused metadata retry tests and existing dispatcher frontier/cap tests establish the RAX profile; a native Windows x86 context/handler trace would falsify native-equivalence claims | Retained RAX policy; native x86 scratch, frontier and precedence unknown |

## Change-surface map

| Plane | Status and reason |
|---|---|
| Direct decode/execute | Unchanged by checked dispatcher setup; existing ISA semantics are reused |
| CPU state | Synthetic retry PC/SP use the existing `RegContext` transfer; no CPU-state representation change in this group |
| Memory/MMU | Existing checked access and guard classification remain; `prepare_call` requests only actual stacked-argument/return write spans, and zero-byte ARM64 setup skips stack growth/probing, without changing the mapping model |
| Windows loader/traps/scheduler | The existing private `ntdll` retry trap and scheduler route are reused; no new export in the checked-callback group |
| Windows HLE/SEH | Affected: VEH/VCH/filter and x86 frame-search calls now use checked setup; the guest-call writer and preflight share `call_stack_layout`, while selected callbacks use the retained frame retry/count and exact nested-search bridge |
| SMIR lift/IR/interpreter/optimizer/native lowering/JIT runtime | Unchanged: this group changed no SMIR or JIT code; A2 describes how Windows guest code runs |
| Backend/machine/device | Unaffected: no guest kernel, board, KVM/HVF backend or devices |
| Oracle/analysis/C ABI | Unchanged: no ISA analysis or C ABI surface change |
| Tests/docs | Affected: focused x86/x64 dispatcher guard-repair, x64 exact-write preflight and ARM64 zero-byte-preflight unit tests plus this architecture profile; no new compiled PE fixture in this group |

### Public VCH registration group

| Plane | Status and reason |
|---|---|
| Direct decode/execute and CPU state | Unchanged: existing guest CPU cores and register state implement the declared Windows scalar ABIs |
| Memory/MMU | Unchanged: callback dispatch continues through checked guest-memory and exception paths |
| Windows loader/traps/scheduler | Affected: KERNEL32 and KERNELBASE append two public VCH exports; pre-existing synthetic ordinal and trap indices remain stable |
| Windows HLE/SEH | Affected: shared VEH/VCH registration/removal uses checked pointer-width handles, family-specific removal, NULL-handler rejection and first/last list ordering; the existing VCH callback dispatcher is reused |
| SMIR lift/IR/interpreter/optimizer/native lowering/JIT runtime; backend/machine/device | Unchanged: this group changed no SMIR, JIT or device code; A2 describes how Windows guest code runs |
| Oracle/analysis and host C ABI | Unchanged: no ISA analysis output or `rax-capi` surface change; the added ABI is guest-visible Win32 |
| Tests/docs | Affected: focused registration units, a three-ABI compiled public-import VCH fixture and runner, retained primary references, fixture provenance and this profile |

### x86 dispatcher-metadata retry group

| Plane | Status and reason |
|---|---|
| Direct decode/execute and CPU state | Unchanged: the x86 CPU core and context representation are reused; the private retry PC/SP is existing HLE state |
| Memory/MMU | Existing checked guard growth and one-shot classification are reused; the 4-byte dispatcher word's cursor is published only after preflight and zero write succeed |
| Windows HLE/SEH/traps | Affected: `RetryFault` and a distinct overflow retry share the bounded owned dispatcher frontier with checked callbacks; x86 frame and selected-scope searches retain their post-selection continuation across word setup faults |
| Loader/scheduler and SMIR/native/backend/device/oracle/C ABI | Unchanged: no new guest export, ISA operation, JIT admission, backend, device or host C ABI |
| Tests/docs | Affected: focused x86 metadata-fault witnesses and this profile; compiled PE32/native-Windows equivalence is not established |

## Bounded findings and completion boundary

High: native Windows oracle and private modern layout validation remain unknown;
the fixture conformance tests cannot prove equivalence for all Windows binaries.
High: the unfinished DLL/CRT/NT surfaces listed above prevent declaring the full
Windows emulation objective complete. High: fixed-heap platform block ceilings
are not enforced; the precise x64 ceiling is unknown because HeapAlloc's numeric
limit and HeapCreate's architecture-dependent description differ. High: native
FLS callback ordering/reentrancy, mixed-flag FP state and private fiber teardown
remain unknown; restricted profiles are recorded in the fiber feature record.
Dynamic-load rollback and DLL
notifications now have the bounded, tested profile described in the lifecycle
record; native callback ordering/exception containment and private-allocation
generation identity remain unknown or restricted. High: host filesystem
check/unlink is not an atomic Windows namespace transaction against external
mutation. High: a synchronous host console read blocks the whole process in
deterministic mode. In parallel execution it holds the process lock, so other
threads stop at their next service call. High: x86 exit/collided unwinds remain unsupported;
dynamic callback/growable function tables, native dynamic-overlap precedence,
and non-NULL `RtlLookupFunctionEntry` history tables are not implemented. High: ARM64
authenticated-return handling remains unsupported if a PAuth-enabled CPU
profile is introduced. High: the internal x64/ARM64 `RtlUnwindEx` termination
walk uses an unchecked guest-handler continuation and does not validate the
returned disposition; it is not a guest export or Add/Delete call path today
and must be hardened before exposure. High: x86/x64 VEH/VCH,
unhandled-filter and x86 frame-search callbacks now retain a checked setup
continuation, but native nested-dispatch precedence, dispatcher SP/growth and
private retry behavior remain unknown. High: other synthetic dispatcher
callback paths require separate admission and fault-path audits before
claiming universal callback containment.
High: checked x86 `DispatcherContext` setup now retains its selected operation,
but a later selected-scope exception-record flags write can still fault and
terminate dispatch. Its all-ABI fail-closed policy is tested separately; native
nested handling and repairability are unknown.
High: a repaired dispatcher that subsequently needs `Flow::Raise` halts
emulation with a diagnostic. Guest handling of that nested exception is not
admitted; its native context is unknown.
High: `SehState` is public and adding its private dynamic-table field can
break external struct-literal construction;
no tracked consumer constructs it directly, while external usage is unknown.
Medium: public `hle::Frame` gained a private-policy retry counter field; no
tracked external struct-literal consumer was found, but external source
compatibility is unknown.
Medium: public `hle::Flow` gained `RetryOverflow` for checked emergency-stack
setup faults; no tracked exhaustive external match was found, while external
source compatibility is unknown.
Medium: callback-repair unit tests simulate guest callback returns; no compiled
PE32/PE32+ guard-repair fixture exercises those returns through the scheduler.
Medium: exact-write preflight has direct x64 guard tests, but no dedicated
x86/ARM64 padding-layout assertions. Their trailing padding cannot be isolated
with a page guard because it shares a 4,096-byte page with the final written
argument in the aligned callback frame; source inspection is the current
evidence for those two padding cases.
Medium: both VEH and VCH search read their live registration vectors by
index, then resume at the next index after a callback. Self-removal can
therefore skip the former successor, while prepending during dispatch can
revisit the active callback. The retained public Microsoft pages specify
first/last insertion and removal but not in-flight mutation precedence;
native behavior is unknown. This does not block the stable-list registration
profile or imply a native equivalence claim.
Medium: admitted image materialization still uses O(SizeOfImage) host memory;
checking guest commitment
first does not establish a separate host-allocation limit. Medium: dynamic
registration scans live guest entries on every unwind lookup; its aggregate
65,536-entry ceiling bounds but does not eliminate O(d) per-frame work.
Medium: exact Unicode case folding, ANSI code-page conversion, and verbatim path edge cases
are not a native path-resolution oracle. Host-to-guest parent components now
normalize lexically; this does not establish symlink-resolution equivalence. Medium:
this page records no performance measurement. These findings do not prevent validating
the PE, ABI, virtual-memory and startup groups independently.

Run `cargo +stable test --locked --no-default-features --features all-guests,all-personalities --test user_windows -- --test-threads=1`
for the compiled PE integration target. Run
`cargo +stable test --locked -p rax-user-windows --lib` for
memory, ABI, scheduler and unwind unit coverage. Fixture provenance is in
`tests/fixtures/user/windows/manifest.toml`; public structure probes are under
`tests/fixtures/user/windows/layout/`; primary source copies and content hashes
are under `docs/specifications/windows/`.

## Algorithm and arithmetic bounds

Virtual reservations use O(r) metadata for r state/protection boundaries, not
O(reserved_bytes / 4096) pages. Heap best-fit indexes cost O(log b) for b free
blocks, with O(s) segment checks for s segments. Zero/copy work is O(n) for n
bytes and uses a 4096-byte temporary buffer. Guest-memory preflight can populate
resident pages before failing; rollback claims concern allocations, commitment,
indexes, and old guest bytes, not identical host frame residency.

Exception-walk state tracking costs O(f log f) time and O(f) space for f visited
states, bounded by 4,096. PE function-table binary lookup is O(log n) in n
entries. Dynamic registration validates O(k) live entries for a new k-entry
table. Lookup scans O(d) live entries and uses O(1) additional space for d
registered entries; all tables together admit at most 65,536 entries. Deletion
searches O(t) registered table pointers for t tables; table descriptors occupy
O(t) process memory.
Individual unwind decoding additionally traverses its bounded metadata stream.
Global `.pdata` ordering validation is not implied by binary lookup.

For h active VEH and VCH registrations, shared-handle collision checking and
family-specific removal each cost O(h) time and O(1) auxiliary space; prepending
also shifts up to O(h) vector elements. The unsigned handle counter advances
by four with checked arithmetic. On x86, `0xffff_fffc` is the last representable
multiple-of-four handle; its next candidate is `0x1_0000_0000`, which cannot
round-trip through a 32-bit guest pointer and is rejected. On 64-bit guests,
`0xffff_ffff_ffff_fffc + 4` overflows u64 and is rejected before mutation.

Page rounding uses checked `(bytes + 4095) & !4095`; stack reservations use
checked `(bytes + 65535) & !65535`. Overflow is an error, not wrapping host
arithmetic. UNICODE_STRING contains u16 byte lengths: `2 * UTF16_units <= 65532`
bytes and NUL-inclusive maximum length `<= 65534` bytes. GDT entry 10 produces
the synthetic user selector `(10 * 8) | 3 = 0x53`; this is not a native WoW64
selector guarantee. These are exact integer calculations with no rounding-error
interval beyond the specified page/granularity ceiling.

## Initial core verification record — 2026-09-27

Since December 2026: the `user_windows` commands in this record and in the dated
records below also need `--features all-guests,all-personalities`. The Windows
library tests are now in the `rax-user-windows` package; run them with
`cargo +stable test --locked -p rax-user-windows --lib`.

Host: AArch64 macOS; Rust stable 1.98.1. The initial core group's combined run
(semantic commit 77e09436),
`cargo +stable test --locked --no-default-features --lib --test user_windows --test ci_actions_pinned -- --test-threads=4 --quiet`,
passed 6,403 library tests, all 25 Windows integration tests, and all 10 CI
contract tests. The library
ignored two optional microkernel tests; no Windows integration test was ignored
or filtered. A separate final serial Windows integration run passed all 25.
The library includes 131 Windows unit tests and 49 PE parser tests.

Linux regression passed 36 tests and ignored its Docker oracle test, which was
not executed. This run preceded the final Windows-only loader/context changes;
it does not establish native Linux or Windows oracle execution. Workspace
all-target checks were run with `--locked --no-default-features`, both without
additional features and with `--features x86_64-suite,smir-jit`. Compilation
does not establish runtime JIT, KVM, or HVF coverage.

Public-header compile probes passed 44 x86, 54 x64, and 35 ARM64 layout
assertions, plus 27 KUSER_SHARED_DATA assertions each for x86 and x64. These
were supplemented by three x64 and four ARM64 DISPATCHER_CONTEXT assertions.
All probes
used the recorded MinGW-w64 headers, not a native Windows SDK or private symbol
oracle. All 205 declared u32 NTSTATUS/Win32 constants matched the installed
MinGW-w64 headers. All 26 retained specification/header SHA-256 values matched
their provenance manifest. `cargo fmt --all --check` passed.

## Service-group verification record — 2026-09-27

The service group adds thread/APC/object waits, address-keyed synchronization,
handle duplication/flags and synchronous files for all three guest ABIs.
The frozen combined tree passed 6,454 library tests (two optional microkernel
tests ignored), all 30 Windows integration tests and all 10 CI contract tests.
The library registry contains 182 Windows unit tests. No Windows integration
test was ignored or filtered; a separate serial run also passed all 30 tests.
Three compiled service PE fixtures each executed at scheduler slices of 1 and
4,096 instructions; all six runs passed. Both workspace all-target
configurations above passed again for this group. All 58 retained
service-reference entries and all service fixture hashes passed.
Native Windows differential execution remains unknown. Exact commands, the
service Assumption Register, change-surface map, bounded findings and Quality
Gates are in [Windows handle/service integration](windows-services.md).

## DLL-lifecycle verification record — 2026-09-27

The DLL-lifecycle group adds checked native loading, initialization, forwarding,
failed-attach rollback/retry, counted/pinned module handles, unload, static TLS
publication and normal-versus-forced termination for all three guest ABIs.
The frozen portable combined run passed 6,490 library tests, all 41 Windows
integration tests and all 10 CI contract tests. The feature-enabled library run
passed 8,662 tests. Each library run ignored two optional microkernel tests;
neither filtered tests. The library registry contains 218 Windows units. A
separate serial Windows integration run passed all 41 tests, with none ignored
or filtered. Nine lifecycle CLI cases executed at two scheduler slices, giving
18 actual guest runs. All 81 retained service-reference entries and lifecycle
fixture hashes passed. Both workspace all-target builds, Clippy and formatting
passed; the doctest command executed zero tests and ignored five.
Native Windows lifecycle equivalence remains unknown. Exact commands, the
reconciled register, callback/ownership profiles, full change-surface map,
bounded findings and Quality Gates are in
[Windows DLL lifecycle integration](windows-dll-lifecycle.md).

## Fiber/FLS verification record — 2026-09-27

The fiber group adds conversion, creation, switching, synchronized migration,
deletion and FLS callbacks for all three guest ABIs. Fiber stacks honor initial
commitment, controlled guard growth and an exhausted emergency dispatch page;
ordinary-thread creation retains eager commitment. The frozen portable library
passed 6,517 tests and the feature-enabled library passed 8,689. Each ignored
two optional microkernel tests and filtered none. The library includes 245
Windows units. All 66 Windows integration tests and 10 CI contract tests passed
without skips/filters; the final serial Windows run also passed all 66.
The independent fiber graph executed 48 actual PE cases across three ABIs and
two slices. Both all-target workspace builds, Clippy and formatting passed;
doctests executed zero cases and ignored five. All 113 registered service-reference
entries and 35 fiber fixture checks passed. The observed emergency-page reversal
failed before restoration. Native Windows execution, exact private state and
callback ordering remain unknown; the full Windows objective is not complete.
Commands, seven-field F1–F9 register, affected/unaffected execution planes,
bounded findings, ownership and Quality Gates are in
[Windows fiber/FLS integration](windows-fibers.md).

## Dynamic unwind-table verification record — 2026-09-28

The fixed-table group registers guest-owned x64 and ARM64 unwind records with
`RtlAddFunctionTable`, consults them during exception search, and removes them
by original pointer with `RtlDeleteFunctionTable`. The final portable command,
`cargo +stable test --locked --no-default-features --lib --test user_windows -- --test-threads=4 --quiet`,
passed 7,256 library tests (two optional microkernel cases ignored) and all
536 Windows integration tests; no tests were filtered. Seven focused dynamic
unit tests and four compiled-PE integration tests passed; two of those
integration tests executed each guest at slices of 1 and 4,096 instructions.
A negative control that
suppressed dynamic lookup left the two fixture-identity tests green but made
both guest-execution tests fail; the source was restored byte-for-byte before
the final green run. The feature-enabled workspace all-target check and all
536 feature-enabled Windows integration tests passed with
`--no-default-features --features x86_64-suite,smir-jit`; formatting and
fixture-script syntax checks passed. These are software-interpreter runs on
an AArch64 macOS host, not native Windows or native JIT equivalence evidence.

## Public function-table lookup verification record — 2026-09-28

The x64/ARM64 `RtlLookupFunctionEntry` HLE returns the original guest record
pointer and writes the 8-byte base on a hit. Five focused units passed after
an export-absent negative control failed all five. They cover image and
dynamic entries, Add/Delete transitions, a cross-page atomic output fault,
non-NULL history-table rejection, and x86 export exclusion. The x64 and ARM64
compiled fixtures each exercise misses before registration and after deletion,
and exact record/base output while registered; all four fixture tests passed,
including guest execution at slices of 1 and 4,096 instructions. Source,
binary, import and unwind-metadata provenance checks passed.

The final portable run passed 7,272 library tests (two optional microkernel
cases ignored) and 536 Windows integration tests, with no tests filtered. The
feature-enabled workspace all-target check and all 536 feature-enabled Windows
integration tests passed with `--no-default-features --features
x86_64-suite,smir-jit`; formatting, fixture-script syntax and diff checks
passed. These tests establish the documented NULL-history-table/RAX miss-output
profile, not non-NULL history-table support or native Windows equivalence.

## Checked EHANDLER callback-setup verification record — 2026-09-28

The x64 one-shot-guard witness failed on the prior dispatcher path: one
filtered test ran and the selected callback was lost after the setup fault.
After the checked-call change, the focused retry suite passed 14 tests,
including nested `ContinueSearch`, exact private-frontier admission, context
abandonment, repeated guard rearming, persistent protection failure and the
ARM64 no-stack-write control. A separate post-repair invalid-disposition
negative control failed before the fail-closed guard; its two disposition
cases passed afterward. The 15 focused synthetic-SEH tests and the scheduler
private-trap fetch test passed.

The final portable run passed 7,282 library tests (two optional microkernel
cases ignored) and all 536 Windows integration tests, with none filtered. The
feature-enabled workspace all-target check and all 536 feature-enabled Windows
integration tests passed with `--no-default-features --features
x86_64-suite,smir-jit`; formatting and diff checks passed. These are
software-interpreter tests on an AArch64 macOS host. They do not establish
native Windows nested-exception ordering, status, or context equivalence.

## Checked dispatcher callbacks and exact-write preflight — 2026-09-28

VEH, VCH, unhandled-filter and x86 frame-search callbacks now use the retained
checked dispatcher-call continuation. Before the change, each focused x64
VEH/VCH/filter guard-setup witness failed at the pseudo-dispatcher terminal
path; seven of eight initial x86 retry tests failed for the same reason.
The ARM64 register-only VEH boundary also failed because a zero-byte stack
probe reported overflow. Two additional x64 preflight witnesses failed before
the shared-layout change: unused shadow-space guard setup terminated, and a
fifth stacked-argument fault was reported at the page boundary instead of its
actual write address. The focused retry selection passed 30 tests with 7,270
other library tests filtered; a separate x86/x64 first-write-priority selection
passed one test with 7,300 filtered.

The final portable run, `cargo +stable test --locked --no-default-features
--lib --test user_windows -- --test-threads=4 --quiet`, passed 7,299 library
tests, ignored two optional tests, and passed all 536 Windows integration
tests; neither binary filtered tests. The feature-enabled Windows integration
binary passed all 536 tests, and the feature-enabled workspace all-target
check passed, both with `--no-default-features --features
x86_64-suite,smir-jit`. Formatting and diff checks passed. No native Windows
comparison or compiled PE32/PE32+ guard-repair execution was performed; native
dispatcher precedence, SP/growth, preflight and private retry equivalence
remain unknown.

## Public VCH registration verification record — 2026-09-28

The public VCH group exposes Add/Remove imports through KERNEL32 and
KERNELBASE and reuses the existing process-owned continue-handler dispatch.
Focused HLE tests cover both export hosts and all three guest scalar ABIs,
first/last ordering, duplicate callbacks, family-specific removal, NULL
callbacks, x86 and 64-bit allocator exhaustion, and injected cross-family
handle collisions. The [compiled PE fixture](../../../tests/fixtures/user/windows/vch/README.md)
checks the actual KERNEL32 imports and callback sequence for x86, x64 and
ARM64 at scheduler slices of 1 and 4,096 instructions; its provenance test
checks source, tool and binary hashes and the exact import set. The
[retained primary references](../../specifications/windows/services/vch/README.md)
pin the consulted Microsoft API pages and publisher notices.

Before implementation, all five focused public-API units failed on the absent
VCH export, and each of the three compiled guests stopped at the unimplemented
`KERNEL32!AddVectoredContinueHandler` import. After implementation, seven
focused HLE units passed (7,301 other library tests filtered); the focused
four-test VCH integration selection passed, including six guest executions
and fixture-provenance verification (536 other Windows tests filtered).
The final portable run, `cargo +stable test --locked --no-default-features
--lib --test user_windows -- --test-threads=4 --quiet`, passed 7,306 library
tests, ignored two optional tests, and passed all 540 Windows integration
tests; neither binary filtered tests. The feature-enabled Windows integration
run passed all 540 tests with `--no-default-features --features
x86_64-suite,smir-jit`. The feature-enabled workspace all-target check and
Clippy passed. Formatting, diff, fixture-script ShellCheck, five retained
reference SHA-256 checks and two byte-identical fixture rebuilds passed.
Native Windows handle encoding, NULL-handler result, in-flight mutation
precedence and differential fixture execution remain unknown.

## x86 dispatcher-metadata retry verification record — 2026-09-28

With the original x86 ESP at `B + 0x350`, the offsets in bytes are
`0x350 - 0x2cc = 0x84` for the 0x2cc-byte `CONTEXT`,
`align_down_16(0x84 - 0x50) = 0x30` for the 0x50-byte `EXCEPTION_RECORD`,
and `align_down_16(0x30 - 0x8) = 0x20` for the two 4-byte pointers.
Subtracting the 0x20-byte dispatcher gap gives cursor `B`; initializing the
4-byte dispatcher word touches `B - 4`. A focused pre-fix regression ran one
test and failed at the
pseudo-dispatcher's terminal `STATUS_GUARD_PAGE_VIOLATION` path. After the
change, six `dispatcher_context`-selected unit tests passed, including three
new witnesses for retained TEB-handler identity despite registration mutation,
the selected synthetic scope, and preserved `STATUS_STACK_OVERFLOW` at the
consumed emergency guard. The latter two witnesses were added after the core
change and have green-only evidence. The unchanged selected-scope record-flags
write fault remains terminal, as tested by the existing all-ABI unit.

The final portable run passed 7,309 library tests with two optional tests
ignored and all 540 Windows integration tests; neither binary filtered tests.
The feature-enabled workspace all-target check, Clippy and all 540 Windows
integration tests passed with `--no-default-features --features
x86_64-suite,smir-jit`. Formatting and diff checks passed. No compiled PE32
guard-repair witness or native Windows x86 comparison was run; the scratch
layout, private retry frontier, nested-handler precedence and overflow recovery
are a tested RAX policy, not an established native equivalence claim.


The fixed HKLM `Software\Microsoft\OLE` subject uses the same complete
immutable subtree machinery. Both explicit views must agree on existence and
physical contents. Captured grants, child metadata and values remain owned by
guest handles after duplication and catalog replacement. Native acquisition
selects the compile-time OLE path, closes its HKEYs, and never forwards guest
registry arguments. [Independent controls and current validation scope](../../specifications/windows/native-ole-registry/README.md)
record 15,572 native open cases across ARM64, x64 and x86 on build 29695;
they do not cover other native profiles or the behavior of complete installed
programs.

`NtSetInformationKey` class 5 replaces the guest key body's 16-bit handle-tag
field after capturing exactly four input bytes. Duplicate handles share this
state; independent opens retain separate key bodies. The setter accepts a
zero-access handle, while the tag query still requires a nonzero grant.
Input faults and guard consumption precede handle validation. Other valid set
classes remain explicit unsupported boundaries, and guest arguments never reach
the host registry. [Native controls and scope](../../specifications/windows/native-key-set-information/README.md)
cover validation, unaligned and protected input, tag widths, and close lifetime.
Relative opens consume the replaced tags: native opens inherit key-body metadata,
while WoW64 selects or suppresses redirection, converts view tags, and rejects an
inherited contradictory view. Empty-name reopens own independent tag state.
Traversal through the captured CurrentControlSet alias resets native inheritance;
WoW64 can subsequently publish its converted tags. The fixed snapshot authority
and host registry access boundary remain unchanged.

`NtNotifyChangeKey` admits real pending requests against owned registry key
bodies. Each successful asynchronous request retains its event object; closing
and reusing a caller handle cannot retarget the completion. The final duplicate
key handle completes its requests, while an independent open has its own
lifetime. Ordinary requests retire with their issuing thread; thread-agnostic
requests survive it. Synchronous calls park on a private event without adding
a caller-visible handle. I/O APCs share the existing FIFO with ordinary APCs,
carry all three native callback arguments, and publish their IOSB/event at
delivery. Captured ARM64 and AMD64 kernels have distinct IOSB stores. ARM64
uses a pointer-sized status and an atomic 8-byte WoW64 record. AMD64 preserves
native64 status padding and publishes separate status/information fields,
including partial WoW64 stores before a late fault. Reached guards are consumed,
and store faults do not prevent event completion. The immutable native kernel
identity selects these recipes; the reported guest version does not.

The snapshot remains immutable: notifications do not import later host registry
changes, and this service adds no registry content writer. The public C ABI is
unchanged. The Rust thread APC payload now distinguishes ordinary and I/O
callbacks. [Native notification controls](../../specifications/windows/native-key-notify/README.md)
record probe order, filter bits, retained objects, thread exit, synchronous
cleanup, and callback arguments across the three Windows process ABIs.

`NtOpenEvent` opens an existing private Event through the captured selected
directories. Win32 creation, native state changes and waits share one object;
each additional handle retains its own rights and inheritance flag. The opening
service captures ABI-specific attributes, preserves measured fault/guard/store
order, distinguishes missing intermediate directories from missing final names,
and rolls back a handle if publication fails. Its separate tail export family
preserves prior synthetic NTDLL ordinals and trap addresses. No guest name is
forwarded to the host object manager. Explicit security/QoS and privilege policy
remain unsupported boundaries, and named native Event creation is separate.
[Native opening controls](../../specifications/windows/native-open-event/README.md)
retain 1,521 observations from ARM64, x64 and x86 processes on ARM64 kernel
10.0.29695, including actual mapped-provider hashes and finite-profile limits.

`NtQuerySystemInformation` class 164 exposes the selected native runtime's
immutable 32-byte code integrity policy record. Fixed read-only host acquisition
checks length, opposite-poison initialization and bounded sample agreement;
unavailable metadata stays explicit. Guest queries preserve independently
measured native64 probing and WoW64 conversion/copy order, including aliasing,
guard transitions and late faults. No guest pointer or length enters the host
query, and no policy mutation is added. The returned metadata does not establish
guest-loader signature enforcement.
[Native policy controls](../../specifications/windows/native-code-integrity-policy/README.md)
retain 14,580 cases: 8,748 from ARM64, x64 and x86 processes on one ARM64 kernel,
and 5,832 from x64 and x86 processes on one AMD64 kernel. CI adds fresh native
controls for the available Windows host architectures.

Class 189 (`SystemCodeIntegrityPoliciesFullInformation`) separately returns an
opaque, variable-length policy payload. Bounded fixed-class host acquisition
compares opposite-poison buffers and retains an immutable process-owned record;
unavailable data stays explicit. Native64 and WoW64 both probe the complete
declared output span and optional ReturnLength before size dispatch, then copy
exactly the captured payload and publish its required size. Guest arguments
never enter a host query, and no guest-length-sized host workspace is allocated.
[Full native policy controls](../../specifications/windows/native-code-integrity-policies/README.md)
retain 9,840 complete-arena observations across three process ABIs on one ARM64
kernel. These metadata queries do not implement policy mutation or signature
enforcement, and do not by themselves show that an installed program starts.

### Captured token statistics

`NtQueryInformationToken` class 10 serves immutable 56-byte statistics from the
same captured token subject as its SID, groups and privileges. Native64 and
WoW64 retain independently observed probe, rights, copy and ReturnLength order.
The WoW64 scratch check uses guest budgets and no guest-sized host allocation.
[Native source, complete-arena controls and boundaries](../../specifications/windows/native-token-statistics/README.md).
