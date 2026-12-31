# Mapped backing-file names

The independently captured Windows 10.0.29704 ARM64 qualification is documented
in [profile-29704.md](profile-29704.md): 1,359 original and 402 paired mapped-name
queries, physical provider identities, immutable compiler receipts, and 44,856
fresh modeled registry-copy cases per platform configuration. The profile records
verification commands and the 36 native enumeration rows outside the replay contract.

`NtQueryVirtualMemory` class 2 reads the backing-file identity of a guest image
or file mapping. It does not return the object-manager section name, a loader
basename, or a guessed DOS-to-device translation. Pagefile mappings return
`STATUS_FILE_INVALID`; private, free and ordinary reserved addresses return
`STATUS_INVALID_ADDRESS`. Query rights and caller-buffer validation retain the
native and WoW64 ordering captured below.

The loader retains the file it actually read through image admission. In native
mode, a separate read-only `SEC_IMAGE_NO_EXECUTE` view retains that file object
for filename queries. Selected kernel sections retain their existing section
handle instead. The native adapter queries only independently owned host views
with aligned, initialized, bounded host buffers. Guest handles, addresses and
output pointers remain in the common emulator. A rename changes the observed
name; closing the file handle or replacing its former pathname does not change
the mapped file identity. Allocation release retires the metadata before address
reuse. With installed libraries, explicit supplied bytes without a selected
file/section name remain an explicit unavailable input, rather than receiving an
invented device path. Without them, a loaded module that has no native name is
named after its guest path on the volume of its drive letter. These names have no
native capture.

The CLI uses the file-backed process constructor after its format preflight.
The new executable-name fixture compares its actual image filename with native
execution, including Unicode paths and spaces. The explicit `spawn_image` API
continues to represent supplied bytes and does not reopen its descriptive path.

## ABI and copy behavior

The record is `UNICODE_STRING` followed by UTF-16 units and a terminating NUL.
The header is 8 bytes for x86 and 16 bytes for x64/ARM64. The required size is
`header_bytes + 2 * (name_units + 1)` bytes. Native64 preserves its four padding
bytes. Short native buffers can contain a truncated name; the device-prefix
boundary also has a measured `STATUS_OBJECT_PATH_INVALID`/zero-length result.
WoW64 converts only a successful native record and publishes `ReturnLength`
after caller copy. Its initial optional-slot read consumes a reached guard;
a readable, read-only slot can fail at the final store instead. An incomplete
copy can retain a temporary pointer in the header. The emulator gives that
pointer guest-owned temporary storage and retires it on every copy outcome.
The completed stores depend on the captured kernel, string length and caller
alignment; the measured profiles below preserve their precise order.

Common query work is O(L log A), excluding native filesystem metadata cost,
for L filename units and A allocations; retained metadata is O(A). Native name
buffers are bounded by the 16-bit NT string ceiling. WoW64 conversion backing
uses the guest memory manager and cannot allocate beyond its commitment budget.
The exact native allocation-failure profile for extreme caller lengths remains
unqualified; conversion-storage failures remain explicit emulator diagnostics.

## Windows 11 ARM64 build 26200 WoW64 local volumes

The release profile admits x86 class-2 queries for selected local
`\Device\HarddiskVolume<n>\…` mappings. The 32-bit copy publishes the
paired stores as a 32-byte unit across page boundaries. The native ARM64
header and its padding retain their separate behavior.

[Native run 45164298123](https://github.com/HexRaysSA/rax/actions/runs/45164298123)
ran [arm64-wow64-local-v1.c](arm64-wow64-local-v1.c) in three x86 launch modes.
It captured 4,760 results per mode from installed images and temporary local
file mappings. Default and explicitly disabled CHPE were byte-identical.
Explicit enablement selected a different kernel32 image name in 70 results,
with the same status, length, protection and pointer disposition.

[The retained projection](profile-26200-wow64-local-v1.json) binds the raw log
and executable hashes. [Its projector](project-26200-wow64.py) checks every
captured byte, then compacts equivalent adjacent conditions. The dispatch
test checks status, returned length, guard consumption, caller bytes, and
retirement of the temporary conversion allocation. The measured terminated
name sizes span 80 to 402 bytes.

## Frozen native evidence

Every executed versioned C probe and runner is immutable after execution.
They record Windows 10.0.29695 ARM64, x64 compatibility, and x86 compatibility
observations. The x86 control's loaded system-image family can differ from the
emulator's explicitly selected pure-x86 file family; file identity comparisons
therefore use the selected physical file rather than that control's basename.

| Version | Cases per ABI | Purpose |
| --- | ---: | --- |
| 1 | 48 | Images, data/pagefile mappings, rights, lengths, guards, aliases, rename, close and deletion |
| 2 | 18 | Zero-length probes, read-only optional slots and short headers |
| 3 | 11 | Small native string buffers |
| 4 | 19 | Partial names and the device-prefix boundary |
| 5 | 28 | Every byte length across that boundary |
| 6 | 9 | Partial caller copies, crossing optional slots and string aliases |
| 7 | 48 | First-group queries with deletion result/error captured before the query |
| 8 | 64 | Every 1-32-byte writable prefix before no-access and guard boundaries |

The 399 retained observations include source and executable SHA-256 identities.
`project-v1.py` removes duplicated JSON stdout while preserving every parsed
observation, and binds the original receipt's canonical JSON by SHA-256. Raw
receipts and build logs are retained separately in task evidence. Reproduce a
version with `run-vN.py --compiler-env <saved-environment> --output <in-tree-dir>`.
`run-amd64-v2.py` runs the six case groups on native AMD64 and WoW64 and writes
394 observations: the original 266 plus 128 byte-boundary controls. It uses `probe-v7.c` for the first group, preserving versions
1-6 unchanged. Version 7 records both the result and error of the mapped-file
deletion attempt and then always executes the filename query. The original
version 1 stopped before that query when deletion failed on Windows 2022
(build 20348, x64, case 44, exit 94). Failed deletion does not imply that the
filename query is unavailable; its returned name is compared with the same
strict service replay. `run-v7.py` captures this corrected setup on all three
ABIs of the ARM64 host. `probe-v8.c`/`run-v8.py` cover 1-32 caller bytes before
a no-access or guard boundary. Each receipt binds its actual probe source hash. The existing Windows 2022/2025 jobs replay those fresh native
results through service dispatch using `RAX_NATIVE_MAPPED_FILENAME_OBSERVATIONS`.
The ordinary three-platform matrix replays the retained corpus. No jobs are added.

Additional Windows tests compare the filename adapter with
`K32GetMappedFileNameW` after close, rename and replacement, and execute installed
NTDLL query leaves for the host ISA and the selected pure-x86 catalog. x64
startup through ARM64X projections on an ARM64 host remains a separate process
runtime frontier; this change does not silently substitute another file family.

## Assumption register and scope

| ID | Assumption and dependent result | Basis | Stress test / falsification probe | Status |
| --- | --- | --- | --- | --- |
| A1 | Mapping names belong to backing-file identity; allocation-owned metadata is required | Native image/data/pagefile, rename and close controls | Reopen a replaced pathname and compare both live mappings | Confirmed on the captured host; native regression also exercises replacement |
| A2 | A single kernel-copy profile can describe native64 and WoW64 publication | Original ARM64-host observations | Fresh native AMD64/x86 matrices and complete byte comparisons | Falsified; kernel-specific padding and validation order are modeled below |
| A3 | Copy operations follow the admitted kernel routine, including length and destination alignment | Long/short-name byte sweeps and installed ARM64 NTDLL code | All 1-128-byte writable prefixes with guard/no-access boundaries on both native AMD64 kernels | Confirmed for the named captured profiles |

Caller permissions are captured before conversion-storage allocation. A dedicated
regression rejects an initially invalid destination even when its address would
be reused for the next temporary allocation.

The feature concerns the Windows personality and its native input acquisition.
Linux/Linux and macOS/macOS process paths, public C ABI, dependency pins, feature
defaults and package contents are unchanged. General file-data section creation,
unimplemented NT information classes, and complete CMD startup remain separate
frontiers. These are high-impact outstanding parts of the full process goal,
not completion claims from this bounded query implementation.

Primary ABI provenance (accessed 2026-10-28):

- [Microsoft NtQueryVirtualMemory signature](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/nf-ntifs-ntqueryvirtualmemory);
  its public description covers class 0, not this private class's copy behavior.
- [PHNT memory information classes](https://github.com/winsiderss/phnt/blob/master/ntmmapi.h),
  `MemoryMappedFilenameInformation = 2`, returning `UNICODE_STRING`.
- [Microsoft CreateFileMappingW](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-createfilemappingw),
  `SEC_IMAGE_NO_EXECUTE` with `PAGE_READONLY` for a non-executed image view.

The status, padding, copy, guard and lifecycle claims above come from the retained
native observations and executable comparisons, rather than the class-0 prose.

## Validation and actual process frontier

Rust 1.95.0 with default features disabled, on the feature source:

| Host | Query tests | Wider virtual-memory tests | CLI | C API | Existing Windows integration |
| --- | ---: | ---: | ---: | ---: | ---: |
| macOS ARM64 | 3 | 51 | 8 | 191 | 544 |
| Linux x86-64 container | 3 | 51 | 8 | 191 | 544 |
| Windows ARM64 10.0.29695 | 5 | 57 | 10 | 191 | Not run on this host |

All rows above passed with zero failures or skips in the named selections.
The Linux container runs through host translation and is not independent
physical AMD64 evidence. Native AMD64/WoW64 qualification is owned by the two
existing Windows profile lanes. All-target checks passed on macOS and Linux;
the production library also passed Clippy with warnings denied on macOS.
An exploratory all-target Clippy command with all warnings denied failed on
pre-existing unused imports/dead code in unrelated integration targets; the
ordinary all-target Clippy command passed. No unrelated warning suppression
was added.

The actual installed ARM64 `cmd.exe /d /c echo RAX_MAPPED_FILENAME_CMD`, launched
without a separate sysroot, now passes class 2 and reaches unsupported
`NtOpenThread` (service `0x139`). Native execution exits 0 and writes the marker;
the emulator still exits 125 before writing it. The executable SHA-256 is
`d0f47e2d32ab33e593e5b49592d3dcfa3c8c5f9f9b345d512ef7269bca6b481a`;
the tested CLI SHA-256 is
`a3ea6b02e03a8fe2811cc6f14fb04f61801e64dc4ed2f1b0a6311964ebe8085e`.
Both stayed unchanged across the comparison. The complete three-platform
process objective remains active and incomplete.

The first fresh AMD64 qualification also falsified the assumption that native
string padding and WoW64 copy blocks generalize from the ARM64 kernel. Build
26100 zeros the four padding bytes on successful native64 queries, preserves
them on short results, and reaches further into partial WoW64 destinations.
The original exact replay failed and prompted the measured corrections below.
The retained byte comparisons include padding, skipped stores and partial
publication throughout qualification.

The added retained inputs are 144 ARM64-host version-7 rows, 192 ARM64-host
version-8 rows, and all 266 first-run AMD64 build-26100 rows in
`amd64-26100-projected-v1.json`. The first AMD64 run and ZIP digest are recorded
in that corpus. Those captures expose the profile differences corrected below; acquisition
and passing replay remain separate evidence.

Version 9 repeats the byte-boundary campaign with the installed KERNEL32 image
as the subject and every 1-128-byte writable prefix. It distinguishes filename
length from kernel architecture when selecting a WoW64 copy profile. The v3
AMD64 runner retains all preceding controls and adds 512 short-name rows
(906 native observations per kernel). This acquisition supplied the length-dependent copy model below.

## Measured kernel-copy profiles

Fresh AMD64 observations falsified the original assumption that the ARM64
padding and copy rules generalize to other native kernels. The corrected model
selects its profile from the admitted installation identity, independently of
spoofable guest version fields:

| Kernel | Native64 padding on success | High-address/output-alignment order | WoW64 string stores |
| --- | --- | --- | --- |
| ARM64 10.0.29695 / 10.0.29698 | Preserve four bytes | Address first | Length-dependent ARM64 vector stores, including overlapping tail stores |
| ARM64 10.0.26200, native local-volume filenames | Zero four bytes | Output alignment first | Unmeasured |
| AMD64 10.0.20348 / 10.0.26100 | Zero four bytes | Output alignment first | First vector, destination-aligned vectors, then final-tail/remaining-vector order |

Short native results preserve padding on both families. The common synthetic
profile keeps its existing ARM64-derived behavior. An unmeasured native kernel
identity produces an explicit unsupported-profile diagnostic.

The ARM64 store plan is checked against the installed NTDLL `memcpy` body:
2,048 captured bytes with SHA-256
`d779beba1878b623d2c80284f3fe1ba8677c44a5b54d01e3708465baea3a2352`.
Its medium-length path stores the trailing middle vectors before the head;
paired vector stores expose the completed first 16-byte element when the
second faults. The native AMD64 byte sweeps establish destination alignment
and final-tail precedence on both captured kernels. The emulator retains that
order, including gaps in partially written destinations, and checks caller
permissions before allocating temporary conversion storage.

The pre-29698 exact replay evaluates 3,437 retained rows: 399 original ARM64-host
rows, 192 long-name boundary rows, 768 short-name boundary rows, 266 first-run
AMD64 rows, 788 corrected AMD64 setup/boundary rows and 1,024 AMD64 short-name
rows. The additional 144 version-7 ARM64-host setup receipts retain deletion
result/error evidence. The v3 runner also verifies `IsWow64Process2` reports a
native AMD64 kernel and a native observer process, then adds 906 fresh rows in
each existing Windows profile lane. Every byte comparison remains exact except
the explicitly checked ASLR pointer field.

The corrected model passes all 3,437 retained rows and both allocation
regressions on macOS, Linux and native Windows ARM64. The wider VM selections
pass 51, 51 and 57 tests respectively. macOS also passes 8 CLI tests, 191 C API
tests, all-target checks and production-library Clippy with warnings denied;
Linux passes its 8 CLI and 191 C API tests. The existing Windows profile jobs
qualify installed native AMD64 leaves, the whole original hardware-fault fixture,
CLI behavior and 906 fresh native observations against this implementation.
Those CI results are separate from the retained-corpus and ARM64 runtime gates.

The executable-filename CLI fixture uses an explicit 256 MiB arena. The separate
installed-library CLI oracle retains the 16 GiB default. Windows installs the
arena's private extents with `MEM_COMMIT`; two simultaneous default-size
oracles request 32 GiB of host commitment and can exhaust a CI runner's limit.
The bounded filename fixture preserves every exit/status/byte assertion and
its 60 s timeout; the original hardware-fault fixture is unchanged.

## ARM64 kernel 26200 local-volume qualification

The native ARM64 comparison queries the installed `KERNEL32.dll` image in
the observer and a read-only image view of the installed `cmd.exe`. The
probe compares every declared length from zero through one byte beyond each
complete record, plus null optional outputs and alignment controls, under
both `0xA5` and `0x5A` fills. The projection retains all 500 rows from
[the hosted capture](https://github.com/HexRaysSA/rax/actions/runs/44729495789).
Each replay checks the exact status, ReturnLength, output bytes and relative
inline Buffer pointer. Native success zeros the four header padding bytes.
Short results retain them. When both the address and output alignment are
invalid, native ARM64 checks output alignment first on this build.

This selection requires a native ARM64 guest, the installed ARM64 kernel
identity and a canonical `\Device\HarddiskVolumeN\...` filename. Registry
copy and compatibility execution views retain their independent profile
checks. The query reads allocation-owned mappings using the existing guest
authorization checks.

## ARM64 kernel 29698 qualification

The exact ARM64 10.0.29698 kernel profile is independently qualified by
`profile-29698-v1.json`. Eight unchanged C producers were compiled and
executed on ARM64, x64 compatibility and x86 compatibility: 24 images and
1,359 measured query rows. The version-7 producer supplies the corrected
first-group deletion setup. Its replay cases retain the version-1 semantics;
every recorded deletion result/error remains checked. Each producer also
performs its own initial executable-size query.

A separate capture records 24 full-name queries from those same images:
21 executable names and three KERNEL32 names. These supply independent input
identities to the replay. The new capture does not infer an NT device path
from a DOS path or substitute the older capture's directory layout. Version 5
sets its query length to `case - 46`, so baseline case 4142 requests 4096
bytes. Version 9 always selects KERNEL32; its earlier executable-size
measurement and the actual query's ReturnLength refer to different subjects.
Both values are preserved. Failed predecessor baseline captures are retained
separately; producer sources and output assertions were not edited.

| Retained archive | Bytes | SHA-256 |
|---|---:|---|
| `mapped-filename-29698-native-artifacts-v1.zip` | 6949185 | `de828f8572fac50fa9a07f8884873fe869073b70282065cc4d36b8106b54e6f0` |
| `mapped-filename-29698-baselines-native-artifacts-v3.zip` | 5319816 | `ecf26399764d454f9a707b60c55ed691dc4b33a7a25db16c496eee4d705f8cc0` |
| `memcpy-29698-native-artifacts-v1.zip` | 2231128 | `13b67c99ce22bcc4fda5a62986a593c34ec20c776e57924eb2dd6a95a865e4c2` |

The main archive retains every raw output, source, actual image, compiler
identity, build input and physical NTDLL provider. ARM64 and x64 compatibility
bind to `System32/ntdll.dll`; x86 compatibility binds to `SyChpe32/ntdll.dll`.
Source, image and provider identities are checked before and after execution.
These compatibility observations do not qualify a physical AMD64 build-29698
kernel.

The native ARM64 `memcpy` export at RVA `0x3390C0` begins with a branch thunk.
The observed loaded branch targets RVA `0x17B860`. The initial 2048-byte
export snapshot is retained, without interpreting its padding as the function
body. The bounded observer in `memcpy-body-v1/` follows direct ARM64 branches
within the same image and captures the implementation. Two separately
executed compiled observations and the independent Python observation agree
on its 2048 bytes, SHA-256
`9b4b8dbbb13fc3d68140abb744393bbddf12ef7e07965472be6adee392d32a13`.
Independent LLVM 23.1.3 decoding confirms the branch and load/store stream.
The body differs from the older capture's full hash; admission follows the
fresh exact behavioral replay rather than an assumption of code identity.

Verify local frozen sources and the projection:

```sh
python3 -I -B docs/specifications/windows/native-mapped-filename/check-29698.py
```

With the three archives available, verify raw bytes, PE machines, provider
bindings, all query rows, independent names and compiled body captures:

```sh
python3 -I -B docs/specifications/windows/native-mapped-filename/check-29698.py \
  path/to/mapped-filename-29698-native-artifacts-v1.zip \
  path/to/mapped-filename-29698-baselines-native-artifacts-v3.zip \
  path/to/memcpy-29698-native-artifacts-v1.zip
```

Use `python` on Windows. The no-argument mode does not check the separately
retained raw archives. Native reproduction uses the exact archived compiler
and execution commands. The standalone body observer's frozen CMake input
is also provided under `memcpy-body-v1/`; it requires native ARM64 Windows.

The pre-fix shared regression fails at the explicit unmeasured-copy-profile
boundary. With exact 29698 admission, all 1,359 fresh rows and the 3,437 older
rows pass together on macOS, retaining exact output bytes except the existing
checked ASLR pointer field. Nine unsupported identities across all three
guest ABIs preserve caller bytes, handle counts and commitment. All five
selected filename tests pass with zero failures or ignores. Whole-library
and installed Windows-leaf qualification of this amended source remain
separate gates.

| ID | Assumption | Basis | Dependent result | Stress test | Falsification probe | Status |
|---|---|---|---|---|---|---|
| MF98-1 | The recorded 29698 ARM64 copy policy retains the modeled native64/WoW64 behavior. | Frozen native query matrix, independent names and exact service replay. | Admit exactly 29698 with captured native machine 0xAA64. | Guards, aliases, partial copies, padding and 1-128-byte caller boundaries. | Any differing status, returned length, output byte, guard or ownership result. | Confirmed for recorded native inputs and shared macOS replay; installed-runtime qualification remains separate. |
| MF98-2 | An exported address directly identifies the implementation body. | Initial auxiliary snapshot. | Direct code-identity comparison. | Decode the export and follow bounded same-image branches. | A thunk or different target. | Falsified; the original snapshot is preserved and the followed body is captured separately. |

High-impact remaining scope includes independent AMD64 build 29698, other
native kernels and full installed-process startup. The full Windows library
run also identified separate prefetch, notification and flush-metadata
admission gaps; this copy profile does not admit those contracts.
