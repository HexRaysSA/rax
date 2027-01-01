# rax-user Linux fixtures

Static Linux programs that exercise the `rax-user` Linux personality, with
the output a real Linux kernel produced for each of them. The
`user_linux` test target (`tests/suites/user/linux/`) runs every case on
every recorded architecture and compares decoded stdout text and exit status.
The runner uses UTF-8 lossy decoding; this is a textual-output corpus, not
an arbitrary-binary-output equality test. Each run gets a
`TMPDIR` of its own, and with it a fresh namespace for the objects
`rax-user` processes share (System V and POSIX IPC, abstract socket names,
the emulated inotify hub), as each recording ran in a fresh container:
runs in parallel must not see each other's queues and identifiers.
`uringio` also creates files with fixed names in `/tmp`, which all runs share.
The runner therefore holds a lock in the host's temporary folder while this
program runs, so that not even another test process runs it at the same time.

The execution matrix is x86-64, AArch64, and RV64 for every case, and
i386 for the cases whose programs `build.sh` builds for it: those that run
as compatibility tasks, and the cases of `cases-i386.txt`, whose
programs are built for i386 alone (`sigframes`: the i386 signal frames, printed
relative to a fixed alternate stack; `futex32`: the 32-bit robust list and
futex timeouts; `ipc32`: System V IPC's direct calls, the `ipc`
multiplexer's old structures, and its other forms that libc does not
use; `mq32`, `aio32`, and `select32`: the 32-bit structures, counts, and
timeouts of message queues, asynchronous I/O, and `select`, `pselect6`, and
`ppoll`; `seccomp32`: `struct compat_sock_fprog` and the `struct
seccomp_data` of a 32-bit call; `ptrace32`: a 32-bit tracer's words and
structures, the i386 register view, and a stop ended by `SIGKILL`). The i386
results come from
Linux 6.19 for x86-64 itself (see [Provenance](#provenance)); the
library tests under `crates/user/linux/src/tests/i386/` cover the conversions
call by call. `build.sh` explains why `iovec`, `ptrace`, `ptracestops`,
`ptraceregs`, `ptraceblock`, `sockets`, and `fdinfo` have no i386 build.
`process`, `timers`, `hostsig`, `events`, `seccomp`, `admin`, `kcmp`, and
`rseq` have none either, and no reason is recorded for them.

ARM EABI (hard-float, A32 code) runs the cases whose programs `build.sh`
builds for it, as compatibility tasks of Linux 6.19 for arm64, which recorded
them, and the cases of `cases-arm.txt`, whose programs are
built for ARM alone (`armframes`: the AArch32 signal frames, printed
relative to a fixed alternate stack, the frame, or the `[sigpage]`, with
their VFP record, return code, edited context, and fault records, the
one-word mask calls, and a bad frame); `crates/user/linux/src/tests/arm/` covers
its conversions and signal frames call by call. The same programs built as
Thumb-2 code (`thumb`: T32 throughout, the C library included, entered at
an odd address) run the ARM cases again, recorded in the same kernel
boots.

| Path | Content |
|---|---|
| `src/*.c` | Self-checking C sources. Each check prints `ok <name>` or `FAIL <name>: ...`. |
| `src/closed_linux_*.c`, `src/installed_pipe.c`, `src/installed_spawn.c` | Sources for the C API process tests. `build.sh` does not build them, and they have no recorded case. |
| `build.sh` | Rebuilds `bin/` and `manifest.toml`. |
| `bin/<arch>/<program>` | Static, stripped executables for `x86_64`, `aarch64`, and `riscv64`, and for `i386`, `arm`, and `thumb` (subsets). |
| `manifest.toml` | Toolchain, flags, and SHA-256 of every binary (checked by the test). |
| `cases.txt` | Case table: program, standard-input file, and arguments. |
| `cases-i386.txt` | The same for the i386-only programs, which have no 64-bit builds. |
| `cases-arm.txt` | The same for the ARM-only programs. |
| `input/` | Standard-input files referenced by `cases.txt`. |
| `record-expected.sh` | Records `expected/` on Linux through Docker. |
| `oracle-overrides.txt` | Cases whose expectation for one architecture is another architecture's real-kernel result, a QEMU user-mode run, or the Linux 6.19 kernel oracle's, with the reason. |
| `expected/<arch>/<case>.{stdout,status}` | Recorded results. |
| `expected/ORACLE` | Kernel, Docker server, binfmt handlers, overrides, and recording time of the oracle run. |
| `expected/ORACLE-i386`, `expected/ORACLE-arm`, `expected/ORACLE-thumb` | Kernel, its build, QEMU, machine, and recording time of the i386, ARM, and Thumb-2 recordings. |
| `oracle/` | The kernel oracle: `build-kernel.sh` (Linux 6.19 for x86-64 with `CONFIG_IA32_EMULATION`, or for arm64 with `CONFIG_COMPAT`), `vminit.c` (its init: one container-like run per case), and `record-kernel.sh` (records `expected/i386`, or `expected/arm` and `expected/thumb`). |
| `programs/` | The morok program corpus: 97 whole C and C++ programs with their own build, recordings, and README. |

## Programs

| Program | Covers |
|---|---|
| `hello` | `argc`/`argv`/`envp`, exit status |
| `fileio` | `open` flags and errors, `read`/`write`/`pread`/`lseek`, `O_APPEND`, `ftruncate`, `stat` family, `rename`/`link`/`symlink`/`readlink`, directories and `getdents64`, `*at` calls with a directory descriptor, pipes, `dup2`/`dup3`, `fcntl` descriptor and status flags, non-blocking pipes |
| `memory` | `malloc` across the mmap threshold, `brk`, anonymous and private file mappings, `mprotect`, `madvise(MADV_DONTNEED)`, `munmap` holes, `mincore`, `MAP_FIXED`/`MAP_FIXED_NOREPLACE`, `mremap` with move, argument errors |
| `mman` | Per-VMA `madvise` (`DONTNEED` on private and shared memory, `FREE`, `REMOVE`, `POPULATE_READ`/`WRITE`, holes, a refusing VMA ending the walk), `mprotect` validation order, partial application up to a hole, `PROT_GROWSDOWN` on the stack, shared mappings of read-only files, `personality` |
| `process` | IDs, `uname`, auxiliary vector, clocks and `nanosleep`, resource limits, affinity, `getrandom`, `prctl`, `umask`, `/proc/self/exe`, `/proc/self/maps`, `unshare` (nothing to unshare, an unknown flag, a network namespace without privilege), `ENOSYS`/`EBADF`/`EFAULT` |
| `timers` | `alarm` and `pause`, a periodic `ITIMER_REAL`, `getitimer`, `nanosleep` interrupted with the time left, a pipe `read` interrupted (`EINTR`) and restarted (`SA_RESTART`), `poll` not restarted, `pselect6` writing back the time left, `sigtimedwait` taking a timer's `SIGALRM`, `clock_nanosleep` on the thread CPU clock (`EOPNOTSUPP`) and the monotonic clock |
| `threads` | `pthread_create`/`join` and thread IDs, mutex/condition-variable/barrier/rwlock correctness under contention, thread-local storage, detached threads, timed waits (`sem_timedwait`, `pthread_cond_timedwait`, `pthread_mutex_timedlock`), `pthread_kill`, a process signal taken by the only thread not blocking it, `sigwait` in a dedicated thread, robust mutexes (`EOWNERDEAD`), priority-inheritance mutexes, cancellation of threads blocked in `read`, `pthread_cond_wait`, and `sleep`, `/proc/self/task` and per-thread names, `clone`/`clone3` validation, and `futex`/`futex_waitv` operations directly (value checks, timeouts, requeue and wake-op counts, PI ownership words) |
| `threadexit` | How a multithreaded process ends (argument): the last thread's code after the leader exits (`leader`, 9), `exit_group` from a thread (`group`, 5), a fault in a thread (`segv`, 139), and `SIGTERM` taken by a thread (`kill`, 143) |
| `exec` | A chain of `execve` stages: kept descriptors, closed close-on-exec ones, reset handlers, kept ignored signals, mask, pending signals, and interval timers, a cleared alternate stack, `AT_EXECFN` and `comm`; the error order (missing file, directory, no execute permission, unknown format, bad `#!` lines, a missing interpreter, a script loop, a bad `argv`, an over-long argument, bad `execveat` flags); a `#!` script run with its interpreter's arguments; `execveat` through a descriptor; `execve` from a second thread |
| `fork` | `fork`, `vfork` (resuming at `execve`), `posix_spawn`, `clone` with a non-`SIGCHLD` exit signal, and `fork` in a second thread (whose child, once the thread exits, the main thread waits for with `__WNOTHREAD`); `waitpid`/`waitid` for exits, signal deaths, faults, stops, and continuations (each reported once), `WNOHANG`, `WNOWAIT`, `__WCLONE`, and `ECHILD`; `SIGCHLD` `siginfo`, `SA_NOCLDSTOP`, and automatic reaping; pipes between processes; `kill(0)` to the process group; 100 children killed the moment they exist |
| `events` | `eventfd` counters and semaphores (limits, sizes, `lseek`/`pread`, readiness, a blocking read ended by another thread, one counter shared with a child process); `timerfd` one-shot and periodic ticks, `gettime`/`settime` old values, absolute times, `TFD_IOC_SET_TICKS`, blocking reads, and `TFD_TIMER_CANCEL_ON_SET`; `signalfd` reads of blocked signals with their `siginfo`, mask updates, `SIGKILL`/`SIGSTOP` in a mask, and a blocking read ended by another process's signal; POSIX timers with each notification kind, one queued signal and its overrun count, a stale signal dropped after `timer_settime`, `SIGEV_THREAD_ID`, and timers not inherited by a child; the error cases of each call |
| `epoll` | Instances and their checks; level-triggered, edge-triggered, and one-shot items over pipes, `eventfd`, `timerfd`, and `signalfd`; hang-up and error; the ready-list order and `maxevents` rotation; items that outlive a `dup`'d descriptor's close; nested instances, loops, and the depth limit; a wait ended by another thread, by a timeout, and by a handler (`EINTR` despite `SA_RESTART`); `epoll_pwait`'s mask and `epoll_pwait2`'s timeout; an instance in `poll` |
| `sockets` | Socket creation and its checks (families, types, flags, protocols), `SO_TYPE`/`SO_DOMAIN`/`SO_PROTOCOL`, a socket's `fstat` and `/proc` name; Unix streams on paths (the socket node, names in use, refused and repeated connections, peer names and credentials, end of file) and in the abstract namespace, autobind; Unix datagrams (boundaries, truncation, `MSG_TRUNC`, `MSG_PEEK`); `socketpair` (descriptors written before a refusal), `shutdown`, `POLLRDHUP`, `SIGPIPE` and `MSG_NOSIGNAL`; TCP on the loopback (a non-blocking connect, `accept4`, `MSG_PEEK`/`MSG_WAITALL`/`MSG_DONTWAIT`, `TCP_NODELAY`, `SO_RCVTIMEO`, `SO_RCVBUF` doubling, a port in use, a refused connection, sending unconnected); UDP (`EDESTADDRREQ`, `sendto`/`recvfrom` names, `connect`); `SCM_RIGHTS` with `MSG_CMSG_CLOEXEC` |
| `sockmsg` | Readiness through each shutdown and close (Unix, TCP, datagram, a listener); message headers (truncation flags, name and vector checks, a truncated name, a vanished destination); a descriptor passed from a forked child; `SO_PASSCRED` credentials and a refused foreign claim; `sendmmsg`/`recvmmsg` (`MSG_WAITFORONE`, an invalid timeout); IPv6 on the loopback where the host has it; a blocking `accept` woken by another thread; a receive ended by a signal (`EINTR` with a timeout set despite `SA_RESTART`) and one restarted without |
| `shmem` | Shared memory: anonymous and `/dev/zero` shared mappings shared with forked children (a private one copied); a shared file mapping's stores reaching the file and the file's changes reaching the mapping (`pwrite`, another process's mapping, a second mapping), kept after `munmap`, `msync`; read-only files mapped shared for reading only; `mremap` duplicating a shared mapping (not a private one, not without `MREMAP_MAYMOVE`) and growing one past its object (`SIGBUS`); `MADV_DONTNEED` and `MADV_REMOVE` on shared pages; the `/proc/self/maps` line of shared anonymous memory; a page past a truncated end (`SIGBUS`) and the zeroed tail of a partial page |
| `memfd` | `memfd_create`'s flag and name checks; the file's status flags, mode, links, size, and `/proc` names; data through `write`, `pread`, and a shared mapping; the initial seals of each creation mode; `F_SEAL_SHRINK`/`F_SEAL_GROW` at `ftruncate`, `pwrite` (a write stopped at the chunk that would grow the file), and `fallocate`; `F_SEAL_WRITE` refused while a shared mapping may write and then refusing writes, writable shared mappings, and `mprotect`; `F_SEAL_FUTURE_WRITE` leaving a writable mapping; `MADV_REMOVE` refused by access and by seal; `F_SEAL_EXEC` implying the write seals and guarding the execute bits; the seal commands on another file; seals and pages shared with a forked child |
| `pidfd` | `pidfd_open`'s checks and the file it makes (status flags, close-on-exec, mode and owner, name, one inode per task, `F_SETFL` keeping `PIDFD_THREAD`, `PID_FS_MAGIC`); the operations a pidfd refuses (`read`, `write`, `pread`, `lseek`, `fchmod`, `fchown`, `ftruncate`, `fallocate`, `fsync`, `mmap`, `FIONREAD`) and an `eventfd`'s `fchmod`; `FS_IOC_GETVERSION` and `PIDFD_GET_INFO` (identifiers, credentials, dumpability, structure sizes, request checks); a thread's pidfd (`ENOENT` without `PIDFD_THREAD`, a thread-group signal through it, a sleeping `poll` woken by its exit, its exit information); a child's pidfd through exit, zombie, and reaping, with `waitid(P_PIDFD)` non-blocking (`EAGAIN`), with `WNOWAIT`, and blocking; `pidfd_send_signal`'s flag, signal, record, and descriptor checks, the `siginfo` of each scope, `PIDFD_SELF_*`, a `/proc/self` directory, and a signal's sender seen by a child; `pidfd_getfd`; `CLONE_PIDFD` from `clone3` (the child without the pidfd, an unwritable word refused before any child exists) and `clone`; an `epoll` on a pidfd; a pidfd of a sibling inherited by a forked child |
| `fdinfo` | `/proc/self/fdinfo`: position, status flags with `O_CLOEXEC`, a mount ID, and the inode number of a file (after `lseek`), a close-on-exec file, a directory, both ends of a non-blocking pipe, and a socket; the directory listing and a closed descriptor; a pidfd's `Pid`/`NSpid` (its own, a child's, `-1` once reaped); an `eventfd`'s count, ID, and semaphore flag; a `timerfd` disarmed, armed (remaining time, interval), and fired (`TFD_TIMER_ABSTIME`); a `signalfd`'s mask; an `epoll` item's line and its removal with its file |
| `nodes` | `mknod`: a directory (`EPERM`) and an unknown type (`EINVAL`) refused, a type-less mode making a regular file, a FIFO that works, a socket node, `mknodat`, the umask, a device node only with `CAP_MKNOD`, and the name checks (existing names and links, trailing slashes, a missing or non-directory parent, a bad pointer); `utimensat` setting and omitting times, doing nothing for two `UTIME_OMIT`, looking the path up before checking the times, the flag and null-path checks, descriptors (an `O_PATH` one refused, through `AT_EMPTY_PATH`, a pipe, an `eventfd` refused), `AT_SYMLINK_NOFOLLOW`, a file the owner cannot read, a `/proc/self/fd` link, and the current time; the C library's `utimes` and `utime`, and on x86-64 the raw `utimes`, `futimesat` (by directory and by descriptor), and `utime`; the modes of new files, directories, and FIFOs under umask 0, and an existing file's kept |
| `xattr` | `user.*` names set, got, listed, and removed on a file and a directory (`XATTR_CREATE`/`XATTR_REPLACE`, an empty value, size queries, too small a buffer, a missing name, the longest name); the name checks (empty, over-long, a bare prefix, unknown and `system.*` namespaces) and a value over `XATTR_SIZE_MAX`; `trusted.*`, `security.*`, and a sticky directory without privilege; symbolic links (the `l` forms, and following one), a FIFO, a pipe, an `eventfd`, and sockets (`system.sockprotoname` for Unix stream and datagram, TCP, and UDP sockets, and the list it is in); the `f` forms, an `O_PATH` descriptor, bad pointers, and a missing path; `setxattrat`, `getxattrat`, `listxattrat`, and `removexattrat` with their `struct xattr_args` checks and null or empty paths |
| `misc` | `getgroups` (the count, a small or bad buffer, a negative size) and the `Groups:` line of `/proc/self/status`; `setgroups` for root (sorting, the invalid gid, `NGROUPS_MAX`, a bad buffer, clearing) and refused without `CAP_SETGID`; `readahead` on a file, a `/proc` file, and refused files (write-only, `O_PATH`, closed, a directory, a pipe, a socket); `sync_file_range`'s flag, range, and file checks; `fsync` and `fdatasync` (a file and a directory; `EINVAL` for a pipe, a socket, an `eventfd`, `/dev/null`, and a `/proc` file; `EBADF` for `O_PATH`) and `syncfs` (every kind of file; `EBADF` for `O_PATH` and a closed descriptor) |
| `locks` | `flock`: conflicts between descriptions, a duplicate and a forked child sharing a description's lock, release with the last descriptor, a conversion that would wait losing the old lock; POSIX record locks: `F_GETLK` reporting the owner's PID and range, a partial unlock splitting a lock, locks to the end of the file, shared read locks, a child inheriting none and conflicting with its parent's, release by closing a duplicate or another description of the file but not by `munmap`; `F_SETLKW` and `flock` waiting for another process, and ended by a signal (`EINTR`) |
| `netlink` | Route sockets: creation checks, port IDs (the process's, then negative ones) and binding; acknowledgements, errors carrying the request or capped, requests that are not requests, several messages in one send, privilege; a link dump with a loopback (`NLMSG_DONE` alone, one dump at a time), the loopback by index and by name; IPv4 addresses with 127.0.0.1/8 at host scope, dumps by family; `MSG_PEEK`, `MSG_TRUNC`, timeouts; group membership and the `SOL_NETLINK` options; `NETLINK_PKTINFO`; the calls netlink lacks; readiness; a forked child's requests; musl's `getifaddrs` and `if_nameindex` |
| `ifreq` | Interface requests on IPv4, Unix, and netlink sockets: `SIOCGIFCONF` (the length alone, entries with the loopback's 127.0.0.1, whole entries only, a negative length); a device by name and by index, flags, MTU, metric, map, hardware address (the bytes past it untouched), an alias's `:` kept and the name's 16th byte cleared; IPv4 address, netmask, destination, and broadcast on an IPv4 socket (`ENOTTY` elsewhere), an alias without an address; unknown devices, `SIOCGIFSLAVE`, `SIOCGIFMEM`, `SIOCGIFPFLAGS`, a bad pointer; changes without `CAP_NET_ADMIN`; musl's `if_nametoindex` and `if_indextoname` |
| `sysvshm` | System V shared memory: a segment's creation and status; attaches seeing each other's stores; attaches counted by mapping (a split counts twice and is not merged back); `shmdt` and `munmap`; a forked child's inherited attach and its exit; read-only attaches; `SHM_RND` and `SHM_REMAP`; keys (sizes, `IPC_EXCL`, `ENOENT`); access for another user; `IPC_SET`, `SHM_STAT`, `IPC_INFO`, `SHM_INFO`; removal while attached (`SHM_DEST`, the key private, still attachable) and at the last detach, also a dying process's; `/proc/self/maps` |
| `sysvsem` | System V semaphores: sets and values (`SETVAL`, `SETALL`, `GETALL`, `GETPID`, the limits and errors); operation lists applied all or none and in order; waits across processes, counted by `GETNCNT` and `GETZCNT` and ended by a value, a timeout, a removal (`EIDRM`), or a signal (`EINTR`); `SEM_UNDO` undone at exit (a killed process's too, and clamped at 0); `IPC_STAT`, `SEM_STAT`, `IPC_INFO`, `SEM_INFO`, `IPC_SET`; access for another user |
| `seccomp` | Seccomp: the operations and their checks in order; installing (no_new_privs or `CAP_SYS_ADMIN`, the program checks, the chain bound counted in eBPF instructions, exactly at the boundary, the mode rules) with `prctl` and `seccomp`; what filters decide (errno, capped; the lowest action winning, the newest on a tie; `TRACE` and `USER_NOTIF` with no tracer asking or listener) and see (the architecture, the number, the arguments); `SECCOMP_RET_TRAP`'s `SIGSYS`, fatal when blocked or ignored; the kill actions against the number of threads; strict mode for the process and for one thread; inheritance by threads, children, and executed programs; `TSYNC`; the `/proc` status lines |
| `inotify` | inotify: the calls and their checks in order; the events of every file call (creation, opens, reads and vectored reads at the end of a file, writes, truncation, `fallocate`, listings, renames, links, attribute and time changes, symbolic links, FIFOs, removal) and their order; a file watching itself through removal while open and closed and through renames over another; merging; one-shot, `IN_EXCL_UNLINK`, and `IN_MASK_ADD` watches; closes at the last reference (a duplicate, a mapping, a forked child, an exit without close); a forked and an executed child's calls; an executable opened by `execve`; waiting readers, woken by a child or ended by a signal (in a directory under `/dev/shm` when there is one: an overlayfs file hands its mapping another file) |
| `sysvmsg` | System V message queues: `msgsnd`'s and `msgrcv`'s checks in order; message types (the first, a given type, any but a type, the least type up to a bound); `E2BIG` and `MSG_NOERROR`; `ENOMSG`; a full queue (`EAGAIN`, and a sender waiting for room); receivers waiting across processes, ended by a message, a removal (`EIDRM`), or a handled signal (`EINTR`, even with `SA_RESTART`); the sender and receiver processes in the status; `MSG_STAT`, `IPC_INFO`, `MSG_INFO`, `IPC_SET`; access for another user; `MSG_COPY` (the copy of the buffer first, a message at a position left queued, `E2BIG`, and the copy's `EINVAL`) |
| `admin` | Machine administration without privilege (the caller drops to `nobody` when root): each call's checks in the kernel's order up to its capability check (`EPERM`) for swap, `reboot`, `acct`, the host and domain names, `vhangup`, the module calls, `syslog` with `dmesg_restrict`, and `chroot`; kexec absent (`ENOSYS`); `settimeofday`, `clock_settime` (the clocks without a setter, CPU-time clocks never set), `adjtimex` (reading the NTP state; the modes' checks; the structure written back whatever the result) and `clock_adjtime` (not written back on failure); the mount calls (`mount`'s strings, options, and mount point, `umount2`'s flags and lookup, `may_mount`, `fsconfig` finding no context, the attribute sizes of `mount_setattr` and `open_tree_attr`); `open_tree` without a clone as an `O_PATH` open, taking its descriptor first. Only cases on which Linux 6.19 and the oracle's 7.0 agree are checked |
| `mqueue` | POSIX message queues: `mq_open`'s checks in order and the namespace's limits and attributes (as `nobody` when run as root); messages by priority; the queue file (status line, position, metadata, flags); sizes, access, non-blocking calls, timeouts, and a message taken although its copy faults; `mq_unlink` and a queue living on while open; a receiver waiting in another process handed a message; a sender waiting until another process frees a slot; notification across processes (`SI_MESGQ` with the sender and value), `EBUSY`, removal by closing, and none while a receiver waits; a signal ending a wait (`EINTR`) or restarting it; `mq_getsetattr`. Queue names carry the process ID, and nothing depending on the user's other queues is printed |
| `sched` | Scheduling attributes without privilege (as `nobody` when run as root): policies and their checks in order, `sched_setattr` and `sched_getattr` (sizes, flags, the slice, keeping the policy or the parameters, `SCHED_IDLE`'s priority), nice values with `setpriority` and `getpriority` (a thread, the group, the user, a partial failure), `SCHED_RESET_ON_FORK`, inheritance by threads and children, timer slack, the priority ranges, `/proc/<pid>/task/<tid>/stat`'s priority fields, and I/O priorities. The default slice and time slices depend on the machine and are not printed |
| `procmem` | A process's memory through a task's ID (as `nobody` when run as root): `process_vm_readv` and `process_vm_writev` (the checks in order, vector import with `access_ok` and `MAX_RW_COUNT`, transfers by page needing `VM_READ` or `VM_WRITE`, partial transfers at a remote or local fault, a thread's ID), `/proc/self/maps` and `MADV_POPULATE_READ` for mappings without `PROT_READ`, `process_madvise` (the checks, advice by vector, empty and misaligned vectors, pidfds), a leader that exited while its threads run, and init's memory, which another user may not reach |
| `kcmp` | `kcmp` and what tasks share by their clone flags (as `nobody` when run as root): the checks in order, open file descriptions (duplicates, `O_PATH`, the index as an `unsigned int`, a total order), the address space, tables, and signal handlers threads share, I/O contexts and semaphore undo lists shared only by `CLONE_IO` and `CLONE_SYSVSEM` (bare `clone` threads, `rawthread.h`), epoll items by descriptor and offset, an exited leader, and init |
| `iovec` | Vector import as the vectored transfers use it (`readv`, `writev`, `preadv`, `pwritev`, their `2` forms, `sendmsg`, `recvmsg`): each of several vectors checked at its full length before anything moves, a single one capped at `MAX_RW_COUNT` first, the count an `unsigned int` (a message header's a `size_t`, `EMSGSIZE` past `UIO_MAXIOV`), negative lengths and faults in vector order, and a file position left alone by a refused import |
| `mlock` | Memory locking (as `nobody` when run as root, changing only the soft `RLIMIT_MEMLOCK`): `mlock`, `mlock2`, and `munlock` (the right, the limit less what a range already holds locked, holes, `PROT_NONE`, whole pages, the kernel's length arithmetic), populating or not (`MLOCK_ONFAULT`), `madvise`'s refusals on locked memory, `mlockall` and `MCL_FUTURE` for `mmap`, `brk`, and `mremap` (a `MREMAP_DONTUNMAP` move leaving its old pages counted), `MAP_LOCKED`, `VmLck`, and a child, which inherits no lock |
| `mseal` | Memory sealing: `mseal`'s checks in order (flags, alignment, the rounded length, holes) and what a seal refuses: `munmap` and the unmapping behind `mmap(MAP_FIXED)`, `shmat(SHM_REMAP)`, and `mremap(MREMAP_FIXED)` (nothing changed), `mremap` of the sealed VMA, `mprotect` VMA by VMA, and discarding advice on private anonymous memory that cannot be written; a shrinking `brk` keeps the break, `shmdt` leaves a sealed attach mapped, and `mlock`, harmless advice, file mappings, and a child's copy behave as usual |
| `rseq` | Restartable sequences: registration's checks (the flags, the size and alignment, a second registration, the signature), the fields it writes and the IDs the return to user mode fills in, unregistering, a critical section aborted by a signal delivered while it runs and by a preemption by another thread on the same CPU (each resuming at the abort handler, `rseq_cs` cleared), an interrupted IP outside the section only clearing `rseq_cs`, a wrong signature killing the task with `SIGSEGV`, no registration in a new thread, and a forked child keeping it. The critical sections are inline assembly for each architecture; the checks Linux 7.0 changed (it accepts flag 2, writes `flags`, and resets `cpu_id_start` to 0) are left out |
| `aio` | Linux AIO: `io_setup`'s checks (the limit read from `/proc/sys/fs/aio-max-nr`) and the ring it maps (header, `/proc/self/maps`, never locked, `aio-nr`), `io_submit`'s checks in order (descriptors, `IOCB_FLAG_RESFD`, `RWF_*` flags, files without reads, buffer and vector ranges, positions, the count before a failure), reads, writes, vectors, and syncs, a buffer that faults only in the transfer, pipes without data (`O_NONBLOCK`, a signal), `-EPIPE` with and without `RWF_NOSIGNAL`, `IOCB_CMD_POLL` at once, waiting (completing with a pipe's and a socket's wake-up key, or with the events of a hang-up) and cancelled, `io_getevents` and `io_pgetevents` (checks, a timeout, a fault leaving events in the ring), the ring's capacity and reaping by the process, a clobbered ring ID, `mremap` of the ring (refused growth, duplication, and `MREMAP_DONTUNMAP`; a move moving the context, which a forked child cannot do), and `io_destroy`. The ring's size and slot count depend on the CPUs and are not printed |
| `uring` | io_uring through its calls, with NOP and `IORING_OP_FILES_UPDATE` requests (`src/uring.h` holds the helpers `uringio`, `uringpoll`, `uringtimeout`, `uringnet`, and `uringbuf` share): `io_uring_setup`'s checks and rounding (`IORING_SETUP_CQSIZE`, `CLAMP`, `NO_SQARRAY`, `CQE32`, `ATTACH_WQ`, the flags that need others, the reserved words), the ring offsets and features it reports, the descriptor (`O_RDWR`, close-on-exec, `anon_inode:[io_uring]`, an inode of its own), the ring mappings and what they refuse (an address, an unknown offset, a short SQE mapping), no `read`/`write`/`lseek`; submission order, the NOP flags (injected results, a missing file or buffer failing the request, 32-byte CQEs), links, hard links, `IOSQE_CQE_SKIP_SUCCESS`, requests failing `io_init_req`'s checks (alone and in a link, with and without `IORING_SETUP_SUBMIT_ALL`), a dropped SQ index, CQ overflow and its flush, deferred task work, drains and async requests, waits (a timeout, an absolute one, a signal, the argument's size, the count before the wait's error), `poll` of the ring, registration (probe, personalities, eventfds, enabling a disabled ring, registered ring descriptors), registered files and buffers (refusals, sparse tables, updates, tags as nodes are released, a node held by a pending request, a registered file keeping its pipe end open, NOP's lookups, `IORING_OP_FILES_UPDATE` and allocation within `IORING_REGISTER_FILE_ALLOC_RANGE`, pinning refusals, `VmPin`, the `RLIMIT_MEMLOCK` charge of an unprivileged user in a child, cloning buffers, and fdinfo's listings with `seq_file_path` escapes), and `/proc/self/fdinfo`; recorded on the Linux 6.19 kernel oracle (see `oracle-overrides.txt`) |
| `uringio` | io_uring requests that do I/O: transfers on a tmpfs file (at an offset and the file position, short ones failing links, vectored and registered-buffer ones and their refusals, the request and file checks), reads and writes waiting for pipes (a write's wake-up, `RWF_NOWAIT`, links, room to write, deferring rings), a write without readers, registered files held by waiting requests, `FSYNC`, `SYNC_FILE_RANGE`, `FALLOCATE`, `FADVISE`, `MADVISE`, `FTRUNCATE`, opens into descriptors and registered slots (`O_LARGEFILE`, `EMFILE` before the lookup, `ENXIO` for a FIFO without a reader, the name read at preparation), `OPENAT2`, `FIXED_FD_INSTALL`, `CLOSE`, `PIPE`, the path operations and `STATX`, and extended attributes (of a file and a path, `XATTR_CREATE`, the checks of preparation, the value read at preparation); every request an async worker could reorder is waited for alone; recorded on the Linux 6.19 kernel oracle |
| `uringpoll` | io_uring poll requests: one-shot ones (waiting, woken by a write, ready at once, `IO_POLL_UNMASK`'s hang-up, `IOSQE_CQE_SKIP_SUCCESS`), files without a wait queue (`DEFAULT_POLLMASK` at once, `EINVAL`, `EBADF`), preparation, multishot ones (each write, no read, a removal, ready at once, the hang-up), removals and updates (none, a waiting request, events, user data, both, the newest of two), the order in which one wake-up completes two requests, `EALREADY` on a deferring ring, links, the async workers, fdinfo's `PollList` by hash bucket for 16 and 128 CQ entries, and a registered eventfd's `EPOLL_URING_WAKE` ending a multishot poll; recorded on the Linux 6.19 kernel oracle |
| `uringtimeout` | io_uring timeouts and cancellation: expiry and counts of completions (a timeout's own CQE left out, the list's order), an expiry ending a wait for more, links and `IORING_TIMEOUT_ETIME_SUCCESS`, multishot timeouts (each expiry ending a wait), preparation (a 32-bit caller's `tv_nsec` is its low word), removals and updates (a count dropped, an absolute time past, the link-timeout flag alone), linked timeouts (expiring first, cancelled first, the rest of the link, bounding a timeout, updated, on a deferring ring finding nothing to cancel), `ASYNC_CANCEL` by user data, all, any (the poll table's order, then the timeouts), file, registered file, and operation, `IORING_REGISTER_SYNC_CANCEL`, and timers expiring while the process sleeps in `poll`; every expiry is waited for; recorded on the Linux 6.19 kernel oracle |
| `uringnet` | io_uring socket requests: sends and receives on a Unix pair (data left as `IORING_CQE_F_SOCK_NONEMPTY`, waiting and woken, `MSG_DONTWAIT`, `IORING_RECVSEND_POLL_FIRST`, `EPIPE` without `SIGPIPE`), `MSG_WAITALL` in parts and cancelled in part, messages (vectors, `MSG_TRUNC`, the header read at preparation, a truncation failing the link), preparation, `ENOTSOCK`, buffer selection without buffers, `SHUTDOWN` (its error keeping the link), Unix sockets made, bound, listened, connected, and accepted (the peer, the flags, `IORING_ACCEPT_DONTWAIT`), accepts into registered slots, multishot ones until the table is full, and TCP on loopback (background connects, the accept queue, data left, and after the peer's FIN); recorded on the Linux 6.19 kernel oracle |
| `uringbuf` | io_uring provided buffers: `PROVIDE_BUFFERS` and `REMOVE_BUFFERS` (the checks of preparation, counts, the 65535-buffer limit), selection by `READ` and `READV` (in order, a read keeping its buffer while it waits and reporting it as it fails, `ENOBUFS`), receives handing theirs back and sends keeping theirs, buffer rings (registration's checks, `EEXIST`, the head in `IORING_REGISTER_PBUF_STATUS`, mappings of `IOU_PBUF_RING_MMAP` rings and their refusals, unregistration, the `RLIMIT_MEMLOCK` charge of an unprivileged user in a child), rings taking a buffer as the request completes or at once (a file without a wait queue, a send cutting the entry's length), `IOU_PBUF_RING_INC`, bundles (retries, a cut buffer ending the mapping, the vector array a ring's cached message state brings, a bundle send and `IOSQE_ASYNC`'s `ECANCELED`), multishot `RECV` (a full CQ ending it) and `RECVMSG` (`struct io_uring_recvmsg_out`, names, `MSG_TRUNC`, `EFAULT`), and `READ_MULTISHOT`; recorded on the Linux 6.19 kernel oracle |
| `splice` | `splice` and `vmsplice`: the checks in order (a zero length before anything, the flags, the descriptors, a pipe's offsets before either offset is read, `*off_out` before `*off_in`, the access modes, two files, a pipe to itself, `O_APPEND`, positions where a file has none, `rw_verify_area`, an eventfd, a directory, `/dev/null` as a source), transfers from a file to a pipe and back at an offset or the file's position, pipe to pipe, sockets both ways, `/dev/zero` and `/dev/null`, each moving what there is; `SPLICE_F_NONBLOCK` and `O_NONBLOCK` on either end, a full pipe, a transfer sleeping until a child writes and one a signal ends, the end of a pipe's data, `EPIPE` with `SIGPIPE`; `vmsplice` into and out of a pipe with faults. Byte counts stay below any pipe's capacity; `tee` is left out (the unit tests cover it) |
| `sendfault` | A send whose data faults part way: a Unix stream sends the skbs it copied whole before the fault (`SO_SNDBUF` sizing them) and none of the one the fault cut short, from `sendmsg`, `writev`, and `sendto`; a Unix datagram faults whole, from `writev` as from `sendmsg`; TCP's first copy faults whole; nothing sent is `EFAULT` |
| `ptrace` | Process tracing between parent and child: the checks in order (a missing task, the caller's own process, a task not traced or not stopped, `PTRACE_SEIZE`'s address and options, a resumption's signal, register sets, signal masks, options), `PTRACE_TRACEME` once and `TracerPid`, a signal-delivery-stop reported by `waitpid` without `WUNTRACED` and by `SIGCHLD` with `CLD_TRAPPED`, `PTRACE_GETSIGINFO`, `PEEKDATA` and `POKEDATA` (into read-only text too), the general registers (checked per architecture, not printed), the signal mask, `PTRACE_CONT` cancelling or changing the signal, a fatal signal stopped before it kills, `PTRACE_ATTACH`'s `SIGSTOP` and `PTRACE_DETACH`, a running tracee killed with `PTRACE_KILL`, `execve`'s `SIGTRAP` and `PTRACE_EVENT_EXEC` stop, and a child attaching to its parent while the parent waits for it |
| `ptracestops` | System-call stops and single steps between parent and child: `PTRACE_SYSCALL`'s entry and exit stops with `PTRACE_O_TRACESYSGOOD` and their messages, each architecture's entry view (the result register at entry, AArch64's `x7`; checked per architecture, not printed), `PTRACE_GET_SYSCALL_INFO` (sizes, a short buffer, a fault), a number changed and a call skipped at entry, a result and an error set at exit, `PTRACE_SET_SYSCALL_INFO`'s checks in order, a signal left at an entry stop sent from the kernel after the call, a stop without `TRACESYSGOOD`, `PTRACE_SYSEMU` (the call not made even when resumed with `PTRACE_CONT`), single steps (`TRAP_TRACE` at the next instruction, a stepped system call's report, the stop entering a handler), RISC-V's refusals, and `execve`'s entry, event, and exit stops in order |
| `ptraceregs` | A stopped tracee's other registers and queues: the floating-point registers (`NT_PRFPREG` in each architecture's layout, a vector register and the rounding mode read and written, set between the child's own assembly and read back by it, a length that is not whole registers; x86-64's whole-area and MXCSR rules and `PTRACE_GETFPREGS`, a prefix elsewhere), the thread pointer (`PTRACE_ARCH_PRCTL`, `NT_ARM_TLS`, RISC-V's `tp`), x86-64's `NT_X86_XSTATE` (absent elsewhere), `PTRACE_PEEKSIGINFO` over the thread's and the process's queues (order, values, offsets, flags, a negative count, faults), and `PTRACE_GET_RSEQ_CONFIGURATION` with a short buffer |
| `ptracejobs` | A seized tracee's job control, its child blocked in a pipe read: `PTRACE_INTERRUPT` (a `PTRACE_EVENT_STOP` trap with `SIGTRAP` and its siginfo, the tracer's `SIGCHLD` with `CLD_STOPPED`; another trap when interrupted while stopped), `PTRACE_LISTEN` (refused at a signal-delivery-stop; the listening tracee hidden from `waitpid` and other requests; `PTRACE_INTERRUPT` and `SIGCONT` trapping it again), a group stop (the signal-delivery-stop with `CLD_TRAPPED`, then the trap with the signal and `CLD_STOPPED`), `SIGCONT`'s own stop after its trap, the interrupted read restarted, and an attached tracee refusing both requests; each stop's `SIGCHLD` is taken with `sigtimedwait` (a stop is visible to `waitpid` a moment before its signal) |
| `ptraceevents` | Events of a traced child: `PTRACE_EVENT_CLONE` for a new thread (the new thread's ID as the message, the thread traced from its first instruction with `SIGSTOP`), `PTRACE_EVENT_EXIT` for the thread and the process (`exit_group`'s code, a fatal signal's number) and the tracer reaping the thread only after the group began to exit (the group's code, `wait_task_zombie`), `PTRACE_EVENT_SECCOMP` (`SECCOMP_RET_TRACE`'s data, `PTRACE_GET_SYSCALL_INFO`'s seccomp view, the call made once resumed, skipped when the tracer makes its number -1, `ENOSYS` once the tracer stops asking) |
| `ptracefork` | Forks of a traced child: `PTRACE_EVENT_FORK`, `PTRACE_EVENT_VFORK` then `PTRACE_EVENT_VFORK_DONE`, and `PTRACE_EVENT_CLONE` for a process clone without an exit signal (the new PID as the message), the grandchild traced by the tracer from its first instruction (`SIGSTOP`, `PTRACE_PEEKDATA`), the tracer reaping it (its exit status), then the traced parent's signal-delivery-stop for its `SIGCHLD` (`CLD_EXITED`, the grandchild's PID and status; none for the clone) and the parent reaping it too |
| `ptraceseccomp` | Seccomp under tracing without `CAP_SYS_ADMIN` (root drops to 65534 first): `PTRACE_O_SUSPEND_SECCOMP` refused by `PTRACE_SETOPTIONS` and `PTRACE_SEIZE` (`EPERM`, after unknown options: `EINVAL`, and `EIO` for `PTRACE_SEIZE`), `PTRACE_SECCOMP_GET_FILTER` and `PTRACE_SECCOMP_GET_METADATA` refused (`EACCES`) before their arguments count and after `ptrace_check_attach` (`ESRCH` for a running tracee), and the tracee's filter still in force |
| `ptraceblock` | x86-64's block steps: `PTRACE_SINGLEBLOCK` trapping (`SIGTRAP`, `TRAP_TRACE`, at the target) only after instructions that branch (not a `nop` or a `jz` not taken; a `jmp` and a `jz` taken to the very next instruction, a `call`, a `ret`, a `jmp`), then an `int3`'s own `SIGTRAP`; x86-64's `NT_386_IOPERM` (`ENXIO` to read, `EOPNOTSUPP` to write) and `NT_X86_SHSTK` (`ENODEV`); elsewhere `PTRACE_SINGLEBLOCK` refused (`EIO`) with the tracee left stopped and neither set there (`EINVAL`) |
| `hostsig` | Not a recorded case: the `user_linux` `host_signals` tests send it host signals and follow its output (`siginfo` of a `kill`, a blocking `read` of standard input interrupted by a handler, death by `SIGTERM`) |
| `signals` | Handlers with `siginfo` from `raise`/`kill`/`sigqueue`, the mask during and after a handler, `SA_NODEFER`, `SA_RESETHAND`, delivery order of several unblocked signals, real-time queueing with `sigtimedwait`, `sigsuspend`, ignored signals, `SA_ONSTACK` alternate stacks, recovering from `SIGSEGV` (MAPERR, ACCERR), `SIGBUS`, and traps with `siglongjmp`, a handler editing the saved PC to skip a faulting store, `SIGPIPE`, and `abort()` after its handler returns (status 134) |
| `stdin` | Reading standard input to end of file |
| `segv` | Fatal `SIGSEGV` (status 139) |
| `abort` | `abort()` → `tgkill(SIGABRT)` (status 134) |
| `trap` | `__builtin_trap()`: `SIGILL` on x86-64, RISC-V, and ARM (`UDF`) (132), `SIGTRAP` on AArch64 (`BRK`, 133) |

## Provenance

- Toolchain: Zig 0.16.0 (`zig cc`, bundled clang and musl 1.2.5), Homebrew
  bottle `zig 0.16.0_1` on macOS 27 arm64.
- Flags: `-static -Os -s -fno-sanitize=all -fno-stack-protector
  -ffile-prefix-map=<dir>=.`, targets `x86_64-linux-musl`,
  `aarch64-linux-musl`, `riscv64-linux-musl`, `x86-linux-musl` (i386), and
  `arm-linux-musleabihf` with `-mcpu=cortex_a9-neon-d32` (ARM EABI: ARMv7-A
  with VFPv3-D16 and no Advanced SIMD; the manifest records the CPU), and
  `thumb-linux-musleabihf` with the same CPU (the same ABI, compiled to
  Thumb-2).
- The build is reproducible: running `build.sh` twice produces identical
  `manifest.toml` hashes, and adding a program leaves the others' hashes
  unchanged.
- `threads`, `locks`, `mqueue`, `sysvmsg`, and `sysvsem` were rebuilt in
  December 2026, when their checks stopped depending on the machine's load,
  with Zig 0.16.0 from ziglang.org. It contains LLVM 21.1.0 instead of the
  bottle's 21.1.8, which `.comment` names; `build.sh` with the bottle
  therefore gives other hashes for these five. From the sources before the
  change, both builds produce the same loaded sections of the last four on
  every architecture. The checks print the same lines as before, so the
  recordings of real kernels were kept.
- `epoll` and `events` followed in January 2027 with the same compiler, for
  the same reason: they read the clock before they start a timer or a
  thread, and measure the time left of a timer of 30 s. From the sources
  before the change, both builds have the same loaded segments except on
  riscv64. `events` keeps the line numbers of its checks up to
  `timerfd-set-ticks`, because that check fails on a real kernel for ARM
  tasks and the recording contains its line.
- Size: 348 binaries (61 programs × 3 architectures, 54 for i386, eight
  of them i386-only, 56 for ARM, one of them ARM-only, and 55 for
  Thumb-2), about 14,000 KiB in total (`du -k`); each
  is stripped and statically linked so that no guest sysroot is needed.
- The expected results were recorded with `record-expected.sh` on the
  Linux kernel named in `expected/ORACLE` (OrbStack Linux 7.0.14, arm64).
  AArch64 binaries ran natively on that kernel. x86-64 binaries ran through
  a `binfmt_misc` translator (both Rosetta and `qemu-x86_64` are registered;
  `expected/ORACLE` lists them); their `mman` results are identical to the
  native AArch64 run, so their system calls reached the kernel. RV64
  binaries ran through `qemu-riscv64` user mode, which emulates some system
  calls itself (for example, it ignores most `madvise` advice). Where that
  emulation diverges from Linux in architecture-independent kernel code,
  `oracle-overrides.txt` substitutes the native result and says why.
  Where the x86-64 translator (Rosetta) diverges, the case runs under
  `qemu-x86_64` user mode installed in the container instead (its version
  is in `expected/ORACLE`): Rosetta resets an `SA_RESETHAND` disposition
  before running the handler. Where both translators lack a call the
  fixture checks (`clone3` and `futex_waitv` in Rosetta and QEMU, robust
  futex lists in QEMU, whose `/proc/self/task` also lists its own
  threads), or runs executed programs through `binfmt_misc` (`exec`), or
  mishandles process exit signals and `SA_NOCLDSTOP` (QEMU, `fork`), or
  lacks `TFD_IOC_SET_TICKS`, `signalfd4`'s mask-size check, and the
  kernel's POSIX timer IDs (QEMU, `events`), or converts
  `struct epoll_event` itself and faults on a bad pointer (Rosetta,
  `epoll`), or does not apply `epoll_pwait`'s mask during the wait (QEMU,
  `epoll`), or drops unknown socket type flags, writes `socketpair`'s
  descriptors only on success, and ignores `recvmmsg`'s timeout (QEMU,
  `sockets` and `sockmsg`), or cannot duplicate a mapping with `mremap`
  (Rosetta traps; QEMU checks the zero length first) and lacks
  `MADV_REMOVE` (QEMU, `shmem` and `memfd`), or lacks `pidfd_getfd`
  (Rosetta) or the pidfd `ioctl`s (QEMU) (`pidfd`), or leaves the host
  kernel's AArch64 status-flag encoding in `fdinfo` (both, `fdinfo`), or
  faults on `utime` with an unmapped buffer (Rosetta, `nodes`) or on
  `getxattr` with an unmapped path (Rosetta, `xattr`), or lacks the
  `*xattrat` calls (QEMU, `xattr`), or translates netlink messages itself
  (QEMU, `netlink`), or returns 1 from a failed `shmat` (Rosetta,
  `sysvshm`) or converts the IPC structures itself (QEMU, `sysvshm` and
  `sysvmsg`), or refuses seccomp (both, `seccomp`), or does not translate
  `INOTIFY_IOC_SETNEXTWD` (QEMU, `inotify`), or lacks `mount_setattr` and
  `open_tree_attr` (Rosetta, `admin`), or reads pointer arguments before
  the kernel's checks, makes `settimeofday` succeed, and lacks the module
  and file-system context calls (QEMU, `admin`), or mishandles queue names
  and lacks `mq_notify` (QEMU, `mqueue`), or converts `struct sched_attr`
  itself and runs threads of its own in the process (QEMU, `sched`), or
  lacks `process_madvise` (Rosetta, `procmem`), or lacks
  `process_vm_readv` and `process_vm_writev` and populates a mapping
  without `PROT_READ` for reading (QEMU, `procmem`), or cannot run a bare
  `CLONE_THREAD` clone (QEMU, `kcmp`), or converts vector arrays itself
  (QEMU, `iovec`), or cannot run under a small `RLIMIT_MEMLOCK` with
  `MCL_FUTURE` (Rosetta, `mlock`), or lacks `mlock2`, translates the
  `EPERM` and `EAGAIN` of locked mappings, and ignores advice on locked
  ones (QEMU, `mlock`), or lacks `mseal` (both, `mseal`) or `rseq`
  (both, `rseq`) or the AIO calls (QEMU, `aio`), or reads a pipe's offset
  pointer before the kernel refuses it (QEMU, `splice`), or sends the
  vectors of a message before an unmapped one itself (QEMU, `sendfault`),
  or traces its
  translated processes itself (Rosetta, `ptrace`) or lacks `ptrace`
  (QEMU, `ptrace`), the native
  AArch64
  result is used for architecture-independent kernel code. Rosetta has
  once, in about ten recordings, lost a stopped child continued by
  `SIGCONT` (`fork`); a recording is kept only when it matches the native
  AArch64 result.
- The i386 results were recorded with `oracle/record-kernel.sh` on Linux
  6.19 for x86-64 (`CONFIG_IA32_EMULATION`), built by
  `oracle/build-kernel.sh` and booted under `qemu-system-x86_64` (TCG)
  with `nopku`, so that protection keys look as they do to `rax-user`'s
  tasks (CPUID's PKU without OSPKE; with them on, the kernel makes
  `PROT_EXEC`-only mappings execute-only); `expected/ORACLE-i386` names
  the kernel, its hash, QEMU, and the command line. No Docker
  host here runs i386 programs on an x86-64 kernel: Rosetta has no 32-bit
  mode, and the registered `qemu-i386` user-mode handler emulates a 32-bit
  kernel on the arm64 one, which differs from a compatibility task where
  the fixtures look (a 64-bit kernel's `access_ok`, zero-extended lengths,
  `utimes` and `futimesat` by descriptor, `mlock2` and `mseal`). The
  oracle's init gives each case what a Docker container gives it: fresh
  IPC, mount, UTS, and network namespaces with a fresh `/tmp`,
  `/dev/shm` (without exec), `/dev/mqueue`, and `/dev/pts`, the loopback
  up, root with Docker's default capabilities, and the recordings'
  environment. Run over the x86-64 cases, it reproduces 50 of the 56
  Docker recordings byte for byte, including many that Rosetta cannot run
  (so those take the AArch64 result); the six others differ through the
  oracle's configuration (no modules; `HZ` 250), its emulated CPU (shadow
  stacks, `XSTATE`, block stepping), a race (`fdinfo`'s `timerfd` check
  on the emulated machine), and one kernel difference: Linux 6.19
  refuses `MSG_CMSG_COMPAT` from a 64-bit `recvmsg` (`EINVAL`), which the
  Docker kernel (7.0.14) does not.
- The ARM results were recorded the same way on Linux 6.19 for arm64
  (`CONFIG_COMPAT`), built by `oracle/build-kernel.sh ... arm64` as the
  compatibility task `rax-user` models: kuser helpers, no compat vDSO,
  CP15 barrier instructions emulated, `SWP` emulation built but off, no
  `SETEND`, and no event stream; booted under `qemu-system-aarch64` (TCG,
  `virt`, Cortex-A72); `expected/ORACLE-arm` names the kernel, its hash,
  and QEMU. Apple silicon has no AArch32 state, and the registered
  `qemu-arm` handler emulates a 32-bit kernel. Four recordings in a row
  were identical. Run over the AArch64 cases, the oracle reproduces 51
  of the 56 Docker recordings byte for byte; the five others differ
  through its configuration (no modules, `HZ` 250), a race (`fdinfo`),
  `MSG_CMSG_COMPAT` (as above), and one defect of Linux 6.19 for arm64:
  its entry code never notes an interrupt from user mode
  (`el0_interrupt` calls `enter_from_user_mode`, not
  `irqentry_enter_from_user_mode`), so no signal or preemption aborts an
  `rseq` critical section there, as they do on the Docker kernel. The
  ARM matrix leaves those programs out, and `iovec` (64-bit-only code;
  `build.sh` names each).
- The `uring`, `uringio`, `uringpoll`, `uringtimeout`, `uringnet`, and `uringbuf` cases' native results come from the Linux 6.19
  kernel oracles' `compare` runs (`expected/ORACLE-kernel-aarch64` and
  `expected/ORACLE-kernel-x86_64`; RV64's copied from AArch64): io_uring
  changed after 6.19 (the Docker kernel, 7.0, reports other ring offsets
  and puts a failed NOP's error in its CQE), and neither the x86-64 nor the
  RV64 binfmt handler translates its calls (`ENOSYS`). The five recordings
  (the native two, i386, ARM, and Thumb-2) are identical for each case except
  `uringtimeout`. There, the 32-bit recordings check that a 32-bit caller's
  `tv_nsec` is its low word, and the 64-bit ones check a negative `tv_nsec`.
- The Thumb-2 results were recorded in the same boots of a rebuilt kernel
  (same script and configuration; `expected/ORACLE-thumb`), which
  reproduced every ARM recording byte for byte; four recordings in a row
  were identical. They equal the A32 results except `procmem`'s
  `count-unsigned-int`, whose count `(1UL << 32) | 1` is undefined in
  32-bit C and compiles to a different value in each build. `ptracestops`
  shows the kernel keeping a Thumb handler's bit 0 in the PC a tracer
  reads at the signal's delivery (`compat_setup_return`); the return to
  user mode clears it.
- Containers ran with `--init` so the fixture was not the PID-namespace
  init (the kernel ignores default-action signals sent to an init, which
  would make `abort()` loop), and with `--security-opt seccomp=unconfined`
  so Docker's default seccomp profile did not refuse valid arguments (it
  returns `EPERM` for `personality(READ_IMPLIES_EXEC)`).
- License: the binaries statically link musl libc (MIT) and Zig's
  compiler-rt (MIT); the sources in `src/` are part of RAX (MIT).

## Updating

1. Edit `src/`, then run `./build.sh` (requires Zig 0.16.0).
2. Record the kernel oracle's cases first (step 3, with `compare`, which
   also records the native cases `oracle-overrides.txt` gives the `kernel`
   source, into `expected/<arch>` with `expected/ORACLE-kernel-<arch>`).
   Then run `./record-expected.sh` on a host with Docker able to execute
   all three architectures, which leaves those cases alone and copies them
   where another architecture names them, and review the diff under
   `expected/`.
3. For the i386 cases, build the kernel once with
   `oracle/build-kernel.sh <linux-v6.19-checkout> <out>` (Docker), then run
   `oracle/record-kernel.sh <out>/bzImage` (`qemu-system-x86_64`, Zig) and
   review the diff under `expected/i386`. Adding a program to
   `build.sh`'s `i386_programs` adds its cases to the i386 matrix; an
   i386-only program's cases go in `cases-i386.txt`. For the ARM cases,
   build `oracle/build-kernel.sh <linux-v6.19-checkout> <out> arm64` and
   run `oracle/record-kernel.sh <out>/Image arm64`
   (`qemu-system-aarch64`), which records `expected/arm` and
   `expected/thumb`; `arm_programs` is the ARM matrix (built again as
   Thumb-2 code), and an ARM-only program's cases go in `cases-arm.txt`.
4. Run `cargo test --no-default-features --features all-guests,all-personalities,x86_64-suite,smir-jit
   --test user_linux`.

A check must not depend on how fast another process or thread gets somewhere:
on a busy machine that takes any time. Wait for the state itself (`GETNCNT`
in `sysvsem`), let the other side report through a pipe that it is about to
wait (`sysvmsg`), and repeat a signal that has to end a wait until it did.

A case added to `cases.txt` is picked up by the test automatically; a new
program must also be added to `build.sh`. An override must name its source
and a reason; the test checks that the overridden files equal the source
architecture's recording, that a QEMU run's version is recorded, and that
`expected/ORACLE-kernel-<arch>` names the kernel and the case.
