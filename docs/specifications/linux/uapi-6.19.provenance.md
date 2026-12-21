# Linux 6.19 user-space API headers provenance

- Canonical title: Linux kernel user-space API (UAPI) headers, as exported by
  `make headers_install`
- Issuing organization: the Linux kernel project
- Revision: Linux 6.19.0 (`LINUX_VERSION_CODE` 398080 in
  `any-linux-any/linux/version.h`)
- Distribution used: the sanitized per-architecture header trees vendored by
  Zig 0.16.0 under `lib/zig/libc/include/` (Homebrew bottle
  `zig 0.16.0_1`); the directory names `x86-linux-any`, `aarch64-linux-any`,
  `riscv-linux-any`, `arm-linux-any`, and `any-linux-any` are Zig's and are
  preserved verbatim.
- Upstream source: https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git
  (tag `v6.19`), paths `include/uapi/`, `arch/*/include/uapi/`, and the
  generated `asm/unistd_{32,64}.h` tables.
- Retrieved: 24 September 2026 (`arm-linux-any/asm/{unistd,ptrace,statfs,posix_types}.h`:
  27 September 2026)
- Integrity: `uapi-6.19.sha256` lists the SHA-256 of every imported file.
- License: the headers carry `GPL-2.0 WITH Linux-syscall-note` (94 files),
  `GPL-2.0-only WITH Linux-syscall-note` (5 files), or
  `GPL-2.0+ WITH Linux-syscall-note` (11 files) SPDX identifiers. Thirteen
  files have no SPDX line: the six generated syscall tables and the
  generated `linux/version.h`, derived from kernel sources under the same
  terms; `linux/membarrier.h`, whose upstream header has none; and
  `any-linux-any/asm/{socket,ipcbuf,shmbuf,sembuf,msgbuf}.h`, Zig's
  one-line wrappers that include the `asm-generic/` headers of those
  names. The license and exception texts are the
  kernel tree's `LICENSES/preferred/GPL-2.0` and
  `LICENSES/exceptions/Linux-syscall-note`. The Linux-syscall-note states that user programs using kernel services by
  normal system calls are not derived works of the kernel.

## Use in RAX

The `rax-user` Linux personality (`crates/user/linux/src/`) is an independent
implementation of the Linux system-call ABI for emulated user-space programs.
These headers are the normative reference for:

- system-call numbers per guest ABI (`asm/unistd_64.h` for x86-64, AArch64,
  and RV64; `asm/unistd_32.h` for i386 and RV32; `asm/unistd-eabi.h` for
  ARM EABI, with `asm/unistd.h`'s ARM private calls such as `set_tls`);
- `errno` values (`asm-generic/errno-base.h`, `asm-generic/errno.h`);
- open, `fcntl`, `mmap`, `clone`, `futex`, `prctl`, timer/event/signal
  descriptor (`timerfd.h`, `eventfd.h`, `signalfd.h`), `memfd.h`, `pidfd.h`, `xattr.h` (with the `limits.h` bounds), and signal constant
  encodings, including the ARM/AArch64 `O_DIRECTORY`/`O_NOFOLLOW`/`O_DIRECT`/
  `O_LARGEFILE` divergence from `asm-generic/fcntl.h`;
- structure layouts marshalled across the ABI (`struct stat`, `struct statx`,
  i386's `struct stat64`, `struct __old_kernel_stat`, and `struct statfs64`
  (`x86-linux-any/asm/{stat,statfs}.h`, the latter packing
  `struct compat_statfs64`),
  `struct timespec`, `struct rlimit`, `struct utsname`,
  `struct signalfd_siginfo`, socket addresses and options (`linux/socket.h`,
  `linux/un.h`, `linux/in.h`, `linux/in6.h`, `linux/tcp.h`,
  `asm-generic/socket.h`), signal frames);
- netlink and rtnetlink messages, attributes, groups, and options
  (`linux/netlink.h`, `linux/rtnetlink.h`, `linux/if_link.h`,
  `linux/if_addr.h`, `linux/if_arp.h`, `linux/if.h`), and the interface
  requests (`linux/sockios.h`, with `struct ifreq` and `struct ifconf` in
  `linux/if.h`);
- System V IPC commands, flags, limits, and the `struct ipc64_perm`,
  `shmid64_ds`, `semid64_ds`, `msqid64_ds`, `shminfo64`, `shm_info`,
  `seminfo`, and `msginfo` layouts (`linux/{ipc,shm,sem,msg}.h`,
  `asm-generic/{ipcbuf,shmbuf,sembuf,msgbuf}.h`, and x86-64's own
  `asm/{shmbuf,sembuf,msgbuf}.h`, whose `semid64_ds` keeps padding after
  each time);
- seccomp filters and their results (`linux/seccomp.h`, `struct sock_filter`
  and `struct sock_fprog` in `linux/filter.h`, the instruction encoding in
  `linux/bpf_common.h`) and the `AUDIT_ARCH_*` identifiers a filter sees
  (`linux/audit.h`);
- inotify's event bits, watch flags, `struct inotify_event`, and
  `INOTIFY_IOC_SETNEXTWD` (`linux/inotify.h`);
- auxiliary-vector tags and per-architecture `AT_HWCAP` bits.

`tests/suites/user/linux/abi_tables.rs` (Cargo target `user_linux`) parses the syscall and errno tables in
this directory and compares them with the Rust tables, so the numbering is
checked against this primary source on every test run without requiring a
cross toolchain.

The files are reference inputs; do not reformat or edit them. To move to a
newer kernel, import a complete new `uapi-<version>/` tree with its own
provenance record and update the consuming test.
