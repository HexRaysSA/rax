[← Documentation home](../../../README.md) · [User-mode overview](../user-mode.md)

# Linux files and notifications

Path resolution, open file descriptions, metadata, attributes, locks, and inotify.

Unless explicitly marked i386, Linux syscall and signal-frame coverage here
refers to x86-64, AArch64, and RV64 (`LinuxAbi::ALL`). Host and ABI
qualifications remain in [Status and limitations](../../reference/status-and-limitations.md#required-user-mode-qualifications).

## Files

Guest paths resolve through the sysroot overlay; host files are opened with `std`
and wrapped as Linux open file descriptions (shared by `dup`, with per-descriptor
close-on-exec). `/proc` entries about the process are synthesized from personality
state; `/proc/<pid>/fdinfo` (`fdinfo`) prints what `seq_show` does (position, status
flags with `O_CLOEXEC`, a mount ID per file system, the inode number) and the lines
of the pidfd, `eventfd`, `timerfd`, `signalfd`, and `epoll` `show_fdinfo`
operations.

## Mapping sources

The [shared page sources](../../../crates/user/core/src/mm/source.rs) read
immutable bytes or a retained host file at a guest mapping's offset. The
[descriptor owner](../../../crates/user/core/src/mm/mapped_file/mod.rs) keeps the
file identity and calls the registered retirement hook on drop. Private and
shared mappings use the same owner so that closing a mapping can respect
guest record locks. The [runtime](../../../crates/user/core/src/mm/backing.rs) decides
which pages are accessible and zero-fills the end of a partial page.

[Supplied entries](../../../crates/user/core/src/supplied_fs/entry.rs) provide a guest
inode identity independent of the underlying mapping source.

## Supplied immutable files

`LinuxConfig::supplied_files = Some(supplied_fs::Files)` selects a closed file
namespace. The executable bytes passed to `LinuxProcess::spawn` are inserted at
its guest executable path; a duplicate supplied path is rejected. A host
`sysroot` cannot be combined with this namespace. `cwd` must name an inferred
supplied directory (use `/` for a fresh namespace).

File keys are canonical absolute UTF-8 POSIX guest paths, independent of the
host's separators and case rules: no empty, `.` or `..` components, trailing
slash, or embedded NUL. Keys and lookup paths are at most 4095 bytes, and each
component at most 255 bytes. Invalid UTF-8 executable names, `PT_INTERP`, and
script-interpreter names return `EINVAL` instead of aliasing a replacement-
character key. Lookup accepts redundant separators and `.`/`..`,
but checks each intermediate directory first: `/regular/../other` is
`ENOTDIR`, and `/missing/../other` is `ENOENT`. Inferred directories and supplied
files have distinct deterministic inode numbers within the immutable namespace.
Files/directories are root-owned with mode `0555`; their times are zero.

The ELF `PT_INTERP` resolver, ordinary opens, positional reads, directory
enumeration, metadata, `chdir`, and private file mappings all use this namespace.
`execve`/`execveat`, including `#!` interpreters and open supplied-file
descriptors, retain it across image replacement. Payloads are shared `Arc`
references, so opening or mapping a file does not copy its complete input.
Guest modifications to private mappings do not change supplied bytes.
Read-only shared mappings cannot gain write permission through `mprotect`;
`O_PATH` descriptors return `EBADF` before mapping-length validation, following
[`ksys_mmap_pgoff`](https://github.com/torvalds/linux/blob/master/mm/mmap.c) and
[`fget`](https://github.com/torvalds/linux/blob/master/fs/file.c); positioned reads of directories return
`EISDIR`. Supplied `statfs` reports read-only
[`RAMFS_MAGIC`](https://github.com/torvalds/linux/blob/master/include/uapi/linux/magic.h).
Supplied files have no xattrs or inotify watch support.

`Vfs::host_path` returns `EPERM` for this namespace, including when an identical
host filename exists. A missing supplied path returns `ENOENT`; it never falls
back to the host. Existing synthesized `/proc` entries remain available from
guest state when no supplied entry resolves the name. Main/interpreter image
records carry no host path. The metadata and bytes of files supplied as bytes
never come from a host object. Host files and runtime roots that the caller
selects are read on demand from the retained host file. Default CLI
configurations retain their original host/sysroot behavior.

The closed namespace synthesizes each task's `/proc/<pid>/mountinfo` and
`/proc/<pid>/mounts`; `/proc/mounts` is a relative link to `self/mounts`.
The tables describe the read-only supplied root, procfs, and the visible
writable workspace volumes at `/tmp` and `/dev/shm`. If an explicit caller
entry hides a workspace volume, its mount is omitted. Mount IDs for open
files on these volumes agree with `fdinfo`. Read-only host library
projections are part of the supplied root. The host mount table is never
used for this view.

When a closed Linux process executes an ELF image from the writable workspace,
`/proc/self/exe` retains the selected directory entry. Its link text follows
renames and appends ` (deleted)` after unlink. Following the proc link with
`open`, `stat`, or `execve` still reaches the loaded inode even when a new file
takes the old pathname. A fork inherits the retained executable until its next
successful exec. Opening any alias for writing, or truncating it by path,
returns `ETXTBSY` while the inode is executing. Execution also returns
`ETXTBSY` while a writable description exists, including one retained by a
private or shared mapping after the descriptor closes. Read-only descriptions
and `O_PATH` do not acquire write access.

This is a filesystem component of embedding, not the closed process profile:
console routing, host identity, signals, networking, process creation, IPC,
notifications, and asynchronous syscall services require their separate gates
in the [closed Linux profile](embedding.md).
The closed Linux and Darwin profiles use supplied files on Windows, macOS, and
Linux hosts. CI runs their library tests and the shared `supplied_fs` tests on
all three. Only the host-service profiles need a Unix host.

| ID | Assumption | Basis | Dependent result | Stress test | Falsification probe | Status |
| --- | --- | --- | --- | --- | --- | --- |
| SF1 | A closed filesystem can resolve every image and file solely from supplied immutable bytes. | ELF/image and descriptor layers already accept shared byte sources. | Linux supplied namespace and loader route. | Host and supplied files with the same path; a valid host ELF interpreter omitted from supplied inputs; `..` after regular/missing components; scripts and private/shared mappings. | Run `cargo test -p rax-user-core supplied_fs::` and `cargo test -p rax-user-linux --lib tests::filesystem::supplied::`; host bytes returned, a host interpreter loaded, or supplied bytes changed falsify the invariant. | Confirmed on macOS; native CI validation tracked separately. |
| SF2 | Existing synthetic mmap permission checks already match read-only host file checks. | Previously inferred from the common mmap handler. | Immutable supplied mappings. | Request `MAP_SHARED | PROT_WRITE`, then attempt upgrading a read-only shared mapping. | The initial supplied-file test returned a mapping instead of `EACCES`. | Falsified and fixed: synthetic mappings now check descriptor readability and preserve `DENY_WRITE`. |

High-impact boundary: this filesystem alone does not restrict unrelated host
services. The C API exposes supplied files as part of the closed Linux process
profile since ABI 1.9.

## Nodes, times, and the umask

Implementation: `syscall::path` (nodes and umask) and `syscall::utimes` (file
times).

`mknod` and `mknodat` follow `do_mknodat`: the type, then the name, then the
privilege (device nodes need a privileged guest); FIFOs and device nodes are host
nodes, and a socket node is a bound Unix socket where the host refuses to make one
(macOS, for other users than root). `utimensat` looks the path up before it checks
the times, and `utime`, `utimes`, and `futimesat` convert to it as `fs/utimes.c`
does. The guest has its own umask, inherited from the host at start; a new file or
directory gets the mode that umask leaves even where the host's stripped more bits.

## Extended attributes

Implementation: `filesystem::xattr`, `syscall::xattr`.

The `*xattr` calls and the `*xattrat` calls check in `fs/xattr.c`'s order (flags,
name, value, object, then the namespace's permission) and give host files the
handlers of a disk file system mounted without POSIX ACLs: `user.*` on regular files
and directories only, `trusted.*` for a privileged guest, `security.*` set only by
one, and `EOPNOTSUPP` for other names, `system.posix_acl_*` included. The attributes
are the host file's; a macOS host stores a name it cannot hold (not UTF-8, or longer
than 127 bytes) under a hashed `rax.x.` name whose value begins with the full name,
and its own names are not shown. Sockets have `sockfs`'s `system.sockprotoname`;
pipes, anonymous inodes, and synthesized `/proc` files have none.

## File locks

Implementation: `filesystem::locks`, `syscall::locks`.

With host services, guest processes are host processes and each open file
description owns one host descriptor, so guest locks are host locks with Linux's
owners: `flock` locks and OFD record locks belong to the description (shared by `dup`
and `fork`), POSIX record locks to the process; they also exclude other host programs.
In the closed profile, workspace files use a private lock table shared by the guest
process family. `fs/locks.c`'s checks
come first (the command, the descriptor, then `flock64_to_posix_lock`'s range, the
type, and the access mode).

Closing any descriptor of a file releases the process's POSIX locks on it
(`locks_remove_posix`), also when the description stays open through another
descriptor; the descriptors the emulator keeps for mappings of such a file are kept
open until then, since closing one would release the locks on the host while
`munmap` releases none on Linux.

A conversion that would wait loses the old `flock` lock, as `flock_lock_inode`
removes it first (a macOS host keeps it; it is removed there).

With host services, a waiting call (`flock` without `LOCK_NB`, `F_SETLKW`,
`F_OFD_SETLKW`) tries again every 2 ms while other guest threads run. In the closed
profile, a waiting call on a workspace file wakes when the locks of that file change.
In both profiles, a signal ends the wait with `-ERESTARTSYS`.

## Groups, read-ahead, and range sync

Implementation: `syscall::process` (groups) and `syscall::io` (`readahead`,
`sync_file_range`).

Supplementary groups start as the host's; `setgroups` needs a privileged guest and
sorts them as `groups_sort` does, and `/proc/<pid>/status` lists them. `readahead`
checks the descriptor and the file's type as `ksys_readahead` does;
`sync_file_range` checks its flags, then the range, then the file as `fs/sync.c`
does, and writing a range (`SYNC_FILE_RANGE_WRITE`) writes the host file's data.

## File-system notification

Implementation: `fsnotify`, `syscall::inotify`, `syscall::notify`.

An inotify instance is the host's on Linux hosts (`fsnotify::Backend::Host`): the
host kernel reports what any process does to the files, `rax-user`'s own host calls
included, which follow the guest's (a vectored read that finds nothing makes a
zero-length host `readv`, `truncate` truncates by path).

Elsewhere it is emulated (`Backend::Emulated`): the file calls report what they did,
in the order of `include/linux/fsnotify.h`'s hooks, to a namespace every `rax-user`
process of the host user shares — a directory holding the watches (the marks) in a
mapped index with a hash of the watched inodes, each instance's queue in a mapped
file, and a FIFO per instance that holds a byte while its queue is not empty — so
that a child's writes reach its parent's instance.

Delivery follows `fsnotify`, `send_to_group`, and `inotify_handle_inode_event` (a
directory hears of a child before the child itself; names only for entry changes;
`IN_ISDIR`; the special-file and `IN_EXCL_UNLINK` exclusions; one-shot watches), and
the queue `fsnotify_insert_event` (merging with the last event, one `IN_Q_OVERFLOW`
past `max_queued_events`).

An open file carries a token whose last reference reports its close: its mappings
hold it (`vm_file`), a forked process shares it through a count in the namespace,
exit releases it, and an inode whose last link went while it was open ends
(`IN_DELETE_SELF`) at its last close. `execve` opens the executable and interpreter
(`IN_OPEN`, `IN_ACCESS`) for as long as the image runs. Nothing costs more than two
loads while nothing is watched.

## Evidence and related contracts

[Linux files and notifications tests](../../development/testing/user-mode.md#files-and-notifications)
record the unit, differential, and host-specific evidence for these contracts.
