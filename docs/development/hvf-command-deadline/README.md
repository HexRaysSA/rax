[← Documentation home](../../../README.md)

# Native Intel command deadlines

Native run [42189441259](https://github.com/HexRaysSA/rax/actions/runs/42189441259)
compiled and signed the combined 968-case consumer at
`550ff80d0f53af53dfb17e5ec323a459469f6425`. Its build artifact independently
matches all 4,509 engine inputs and four consumer files. The job then exceeded
its 3,600 s limit during the execution step. No execution artifact was uploaded;
the workflow log ZIP is empty and the individual job log returns HTTP 404.
The last guest phase, case and hardware behavior are unknown. This run provides
build evidence and zero qualified guest cases.

A separate subprocess fixture demonstrates an unbounded supervisor path: a
parent exits after starting a new session whose child retains stderr. The old
relay thread waits for that pipe after the command deadline. A 0.3 s deadline
still leaves the supervisor live at the 3 s outer observation bound; only the
fixture's recorded process groups are terminated. `baseline.json` retains the
observed result. This counterexample does not establish the cause of the native
SDK stall.

The command supervisor now reads stderr through a nonblocking selector. Process
completion and pipe drainage share the original command deadline. On timeout or
interruption it signals the owned process group, gives direct-child reaping a
5 s limit and drains immediately available stderr for at most 0.1 s. An unreaped
child is recorded explicitly. Raw stderr remains byte-for-byte output; the live
UTF-8 relay preserves characters split across reads. The original exception
propagates, and no timeout or cancellation can qualify guest execution.

The workflow separately limits compilation to 2,100 s and native verification to
1,800 s. The 4,500 s job limit leaves 600 s beyond those step budgets for setup,
upload and cleanup. These are supervision limits; process creation, host I/O and
OS scheduling do not constitute a hard real-time guarantee.

A repeat of the combined 968-case profile on
`d186b56e5f3d79b9d50e01fa22528b449b0cb5d4` also retained its signed build
before guest entry. Artifact `14772756462` matched published SHA-256
`f6103613736aa56688b84f009bcc96ac5fba7d4ebcf01820b8306a01ca9ea2c5`.
Its 4,884 engine inputs and 17 consumer inputs matched that revision.
The executable passed strict signature verification and carried the
Hypervisor entitlement.

GitHub marked the job failed 2,898 s after the guest step started and
reported that the runner lost communication with the server. The guest
step retained its last in-progress status. The execution observations
upload remained pending and the job log returned HTTP 404. The last guest
case, native failure mechanism, and firing of the local deadline are
unknown. The run qualifies zero guest cases.
[GitHub Actions job and runner annotation](https://github.com/HexRaysSA/rax/actions/runs/45068548473/job/137350093187)

| ID | Assumption | Basis / dependent result | Stress test | Falsification probe | Status |
|---|---|---|---|---|---|
| D1 | A stderr writer may outlive its parent or move to a separate session | Owned subprocess fixture; old timeout path | Parent exits, descendant retains stderr | Supervisor remains live beyond the outer observation bound | Confirmed counterexample; corrected complete harness passes |
| D2 | A newly created process group identifies this invocation's normal descendants | `start_new_session=True`; scoped termination | Live parent, exited parent, and interruption | A fixture outside the group is signalled | Existing group controls pass; the separate-session fixture is cleaned explicitly by its test owner |
| D3 | Native execution remains unqualified without complete observations | Strict 16/952/968 profile admission | Cancelled run with signed build only | A build or partial profile is accepted as guest success | Confirmed; no execution qualification claimed |
| D4 | The CI policy source is std-only | Initial isolated compiler assumption | Compile the exact complete source | Unresolved `toml` dependency | Falsified; locked `toml` is built with Cargo and linked explicitly |

All 52 Python harness tests pass. All 16 tests from the exact CI policy target
source pass unfiltered, compiled directly with `rustc --test` and the locked
`toml` dependency built using `cargo build --locked -p toml`. No RAX library or
C/C++ build is repeated for this Python/workflow-only group. The earlier complete
MMIO/owner and library qualification remains attached to its original source.

For b stderr bytes, relay work is O(b) with a 65,536 B read buffer and constant
auxiliary decoder state. Log storage is O(b).

Primary API contracts are retained under `primary/` with URLs and SHA-256:
Python `Popen.wait(timeout)`, nonblocking pipe I/O and selector timeouts.
`qualification.json` records commands and source hashes.

High-impact remaining work: identify the native execution stall using a new
exact-source run with preserved partial output; complete the original A32-FP,
C-STATE, C-SMP and C-HVF requirements. Medium-impact limits: kernel/host failures
can prevent reaping, and escaped sessions require their explicit owner's cleanup.
No low-impact adjacent implementation is included. All four findings remain
partial.

## MMIO case progression

The combined run's job page retains the supervisor's guest-start marker at
line 30. It has no individual guest case marker. The native consumer now
emits the first case ordinal of each MMIO case group to stderr before it
enters that group. The existing supervisor streams this diagnostic output
to the job log as well as recording it beside the observation file.
The final MMIO marker follows all 952 cases and precedes the optional
coherence profile. The execution artifact and complete verified observations
remain the qualification boundary.
[Combined guest step](https://github.com/HexRaysSA/rax/actions/runs/45068548473/job/137350093187#step:8:30)

A standalone Rust control parsed all 17 diagnostic marker names and validated
their fields. The complete Intel-target consumer type-checked, and all 54
Python harness tests passed. Native execution of the instrumented consumer
requires a separate hosted run.

## Instrumented combined repeat

Run `45076954543` used the instrumented 968-case combined consumer at
`e0be5c9b78251667ecab9749a131860a727d8cfc`. The job transcript retains 15
MMIO case-group markers. The last marks the start of the port-I/O debug
matrix at case ordinal 482. The next expected marker, at ordinal 928, is
absent. The number of completed cases within the port group is unknown.
[Guest step transcript](https://github.com/HexRaysSA/rax/actions/runs/45076954543/job/137376216372#step:8:45)

GitHub reported that the runner lost communication with the server. The
job ended 2,899 s after the guest step started. No execution artifact was
retained, so this repeat qualifies zero guest cases. The runner-loss
cause is unknown. The previous standalone MMIO run completed the same
port matrix within its 952 verified observations.
[Standalone MMIO run](https://github.com/HexRaysSA/rax/actions/runs/45074482995/job/137368539126)

Build artifact `14775922260` matched its published SHA-256
`74bf3387276e60061d9e361142b13de1d849e2a1fd2d4f648acd7ef8b2040ba5`.
The build verification checked 4,884 engine inputs and 17 consumer
inputs against Git, confirmed the strict signature and hypervisor
entitlement, and matched executable SHA-256
`cdd2580c832ef103027369b070853110a0b00c6043d94264fc10ac753eac1398`.

## Standalone port-I/O debug profile

The `port-debug` profile runs the existing port matrix independently. Its
446 cases cover 12 encodings, 384 debug-priority cases, 48 negative controls,
and 14 malformed-input completions. Both the standalone and combined consumers
log the first case ordinal, direction, width, and I/O port for each encoding
before running its cases. These markers diagnose the last visible boundary.
Qualification requires the complete execution artifact.

An independent replay of the retained 952-case observations verified the 12
encoding boundaries and their exact marker fields. The complete native Intel
consumer type-checked. All 54 Python harness tests and all 16 unfiltered
`ci_actions_pinned` cases passed.

The first standalone native run at `51cf0733f2e3b0d1fd9d82b036844b77ac6a07d4`
reached case zero and failed when it tried to append to an observation file
that the standalone path had never created. Its execution artifact contains
zero result rows. The standalone path now creates the file exclusively before
guest entry. A regression control exercises the append on a fresh path and
verifies that a second invocation preserves existing output.
[First standalone execution](https://github.com/HexRaysSA/rax/actions/runs/45084572463/job/137400146230)

Run `45086281007` at `ec5264da6c445a0aae3dd7fc8f4062a9987369a7` passed all
446 cases in 7.898 s of guest command time on untranslated Intel in a hosted
macOS 15.7.9 VM with SDK 15.5. All 12 live markers match the expected encoding
boundaries. After subtracting the original matrix's starting case ordinal 482,
all 446 decoded observation rows match run `45074482995`. The build and
execution archives `14779508873` and `14780060914` match their published
SHA-256 digests. Verification matched all 4,886 engine inputs and 17 consumer
inputs to Git and checked the signed executable and its hypervisor entitlement.
The observations SHA-256 is
`32205445dee3e633179cb9646806ff13379ec5b1c484b8fea8a42258bba8c034`.
The earlier combined runner loss remains unexplained.
[Qualified standalone execution](https://github.com/HexRaysSA/rax/actions/runs/45086281007/job/137405535862)

## Backpressure on the live log

A subprocess fixture writes 2,097,152 B to stderr and then sleeps. Its caller
keeps the supervisor's stderr pipe unread. The previous supervisor remained
blocked at the 8 s outer deadline despite a 2 s command deadline. In the
corrected run, the result records the timeout and SIGKILL exit and the
diagnostic artifact contains the full 2,097,152 B.

The supervisor captures raw stderr before offering decoded chunks to a bounded
live-log queue. If the runner falls behind, live chunks can be omitted. The
command deadline, process-group cleanup and result file proceed independently
of the live writer. The queue holds at most eight chunks, with one additional
chunk in the writer and one under capture. No connection between this
reproducer and an earlier hosted runner loss has been established.

All 55 harness tests passed on macOS arm64 and Intel Linux. The retained
SHA-256 digests are
`a33f47a5f86dc8b6349faff7c2448ec6a9e067c5f2082bcb6ecde460dc50aa87`
for the failing regression,
`c4b09b9a2547b4975cb998023654114e4d8599750335361c83fd2921fe525ddf`
for the macOS suite, and
`8637543c9cf5e039ef63e993981f0c75b91d44740bce83ac432a554df4545f57`
for the Linux suite.
