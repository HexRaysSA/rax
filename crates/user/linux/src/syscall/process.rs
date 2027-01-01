//! Process-level system calls: identity, limits, and process attributes.

use super::super::abi::errno::Errno;
use super::super::abi::errno_table::*;
use super::super::abi::types::{Encoder, SysInfo, encode_utsname};
use super::super::abi::{LinuxAbi, Sysno};
use super::super::arch::GuestCpu;
use super::super::host;
use super::super::process::RLIM_INFINITY;
use super::task::{self, Task};
use super::{Ctx, SysResult};

fn is_self(c: &Ctx<'_>, pid: i32) -> bool {
    pid == 0 || pid == c.p.pid || c.is_own_tid(pid)
}

/// Returns `value` for the calling process (`pid` 0 or its own ID), else
/// `ESRCH`.
pub fn for_self(c: &mut Ctx<'_>, pid: i32, value: u64) -> SysResult {
    if pid < 0 {
        return Err(Errno(EINVAL));
    }
    if is_self(c, pid) {
        Ok(value)
    } else {
        Err(Errno(ESRCH))
    }
}

/// `getppid`: the embedded parent is part of the virtual process identity.
pub fn getppid(c: &Ctx<'_>) -> u64 {
    #[cfg(unix)]
    if c.p.config.host_services {
        return host::ppid() as u64;
    }
    c.p.ppid as u64
}

/// `getresuid`/`getresgid`.
pub fn getres(c: &mut Ctx<'_>, r: u64, e: u64, s: u64, user: bool) -> SysResult {
    let (real, eff) = if user {
        (c.p.creds.0, c.p.creds.1)
    } else {
        (c.p.creds.2, c.p.creds.3)
    };
    c.write_u32(r, real)?;
    c.write_u32(e, eff)?;
    c.write_u32(s, eff)?;
    Ok(0)
}

/// `getgroups`: the number of supplementary groups, and with a nonzero
/// `size` the groups themselves (`EINVAL` if they do not fit).
pub fn getgroups(c: &mut Ctx<'_>, size: i32, list: u64) -> SysResult {
    if size < 0 {
        return Err(Errno(EINVAL));
    }
    let n = c.p.groups.len();
    if size != 0 {
        if n > size as usize {
            return Err(Errno(EINVAL));
        }
        let b: Vec<u8> = c.p.groups.iter().flat_map(|g| g.to_le_bytes()).collect();
        c.write_mem(list, &b)?;
    }
    Ok(n as u64)
}

/// `setgroups`: with `CAP_SETGID` (root here), replaces the supplementary
/// groups with the `size` IDs at `list`, sorted (`groups_sort`); at most
/// `NGROUPS_MAX`, none of them `-1`.
pub fn setgroups(c: &mut Ctx<'_>, size: i32, list: u64) -> SysResult {
    set_groups(c, size, |c, i| c.read_u32(list + 4 * i))
}

/// `setgroups` with entry `i` of the caller's list read by `entry`.
pub(super) fn set_groups(
    c: &mut Ctx<'_>,
    size: i32,
    entry: impl Fn(&Ctx<'_>, u64) -> Result<u32, Errno>,
) -> SysResult {
    const NGROUPS_MAX: u32 = 65536;
    if c.p.creds.1 != 0 {
        return Err(Errno(EPERM));
    }
    if size as u32 > NGROUPS_MAX {
        return Err(Errno(EINVAL));
    }
    let mut groups = Vec::with_capacity(size as usize);
    for i in 0..size as u64 {
        let g = entry(c, i)?;
        if g == u32::MAX {
            return Err(Errno(EINVAL));
        }
        groups.push(g);
    }
    groups.sort_unstable();
    c.p.groups = groups;
    Ok(0)
}

/// The `set*id` family. An unprivileged process may only switch among its
/// current real and effective IDs (`-1` leaves an ID unchanged); a
/// privileged process may set any value.
pub fn setid(c: &mut Ctx<'_>, s: Sysno, a: [u64; 6]) -> SysResult {
    let (uid, euid, gid, egid) = c.p.creds;
    let privileged = euid == 0;
    let arg = |i: usize| a[i] as u32;
    let allowed = |v: u32, cur: (u32, u32)| v == u32::MAX || privileged || v == cur.0 || v == cur.1;
    let pick = |v: u32, old: u32| if v == u32::MAX { old } else { v };
    match s {
        Sysno::Setuid => {
            let v = arg(0);
            if v == u32::MAX {
                return Err(Errno(EINVAL));
            }
            if !allowed(v, (uid, euid)) {
                return Err(Errno(EPERM));
            }
            if privileged {
                c.p.creds.0 = v;
            }
            c.p.creds.1 = v;
        }
        Sysno::Setgid => {
            let v = arg(0);
            if v == u32::MAX {
                return Err(Errno(EINVAL));
            }
            if !allowed(v, (gid, egid)) {
                return Err(Errno(EPERM));
            }
            if privileged {
                c.p.creds.2 = v;
            }
            c.p.creds.3 = v;
        }
        Sysno::Setreuid | Sysno::Setresuid => {
            let (r, e) = (arg(0), arg(1));
            if !allowed(r, (uid, euid)) || !allowed(e, (uid, euid)) {
                return Err(Errno(EPERM));
            }
            c.p.creds.0 = pick(r, uid);
            c.p.creds.1 = pick(e, euid);
        }
        Sysno::Setregid | Sysno::Setresgid => {
            let (r, e) = (arg(0), arg(1));
            if !allowed(r, (gid, egid)) || !allowed(e, (gid, egid)) {
                return Err(Errno(EPERM));
            }
            c.p.creds.2 = pick(r, gid);
            c.p.creds.3 = pick(e, egid);
        }
        _ => return Err(Errno(ENOSYS)),
    }
    if !c.p.config.host_services && (c.p.creds.0, c.p.creds.1) != (uid, euid) {
        c.p.children.guest_update_uid(c.p.creds.0, c.p.creds.1);
    }
    #[cfg(unix)]
    if euid != c.p.creds.1
        && let Some(forked) = &c.p.forked
    {
        forked.effective_uid(c.p.creds.1);
    }
    Ok(0)
}

fn closed_group(c: &Ctx<'_>, pid: i32) -> Result<(i32, i32), Errno> {
    let tid = if pid == 0 { c.p.pid } else { pid };
    c.p.children.guest_group(tid).ok_or(Errno(ESRCH))
}

/// `getpgid`.
pub fn getpgid(c: &mut Ctx<'_>, pid: i32) -> SysResult {
    if !c.p.config.host_services {
        return closed_group(c, pid).map(|(pgid, _)| pgid as u64);
    }
    // A thread of this process names the process (find_task_by_vpid).
    #[cfg(unix)]
    {
        let pid = if c.is_own_tid(pid) { 0 } else { pid };
        host::getpgid(pid).map(|g| g as u64)
    }
    #[cfg(not(unix))]
    Err(Errno(EPERM))
}

/// `getsid`.
pub fn getsid(c: &mut Ctx<'_>, pid: i32) -> SysResult {
    if !c.p.config.host_services {
        return closed_group(c, pid).map(|(_, sid)| sid as u64);
    }
    #[cfg(unix)]
    {
        let pid = if c.is_own_tid(pid) { 0 } else { pid };
        host::getsid(pid).map(|g| g as u64)
    }
    #[cfg(not(unix))]
    Err(Errno(EPERM))
}

/// `setpgid`: a thread other than the leader is `EINVAL`.
pub fn setpgid(c: &mut Ctx<'_>, pid: i32, pgid: i32) -> SysResult {
    if pgid < 0 {
        return Err(Errno(EINVAL));
    }
    if !c.p.config.host_services {
        return c.p.children.guest_setpgid(pid, pgid).map(|()| 0);
    }
    #[cfg(unix)]
    {
        let pid = if pid == c.p.pid {
            0
        } else if c.is_own_tid(pid) {
            return Err(Errno(EINVAL));
        } else {
            pid
        };
        host::setpgid(pid, pgid).map(|()| 0)
    }
    #[cfg(not(unix))]
    Err(Errno(EPERM))
}

/// Start a session as its leader and the leader of its first process group.
pub fn setsid(c: &Ctx<'_>) -> SysResult {
    if !c.p.config.host_services {
        return c.p.children.guest_setsid().map(|sid| sid as u64);
    }
    #[cfg(unix)]
    return host::setsid().map(|sid| sid as u64);
    #[cfg(not(unix))]
    Err(Errno(EPERM))
}

/// `uname`.
pub fn uname(c: &mut Ctx<'_>, buf: u64) -> SysResult {
    let fields = utsname(c);
    let b = encode_utsname(fields.each_ref().map(String::as_str));
    c.write_mem(buf, &b)?;
    Ok(0)
}

/// `PER_LINUX32`: the personality whose `uname` shows the 32-bit machine.
const PER_LINUX32: u32 = 0x0008;

/// The fields of `struct new_utsname`. `override_architecture` shows
/// `COMPAT_UTS_MACHINE` to a task whose personality is `PER_LINUX32`,
/// 64-bit or not: `i686` on x86-64, `armv8l` on arm64
/// (`arch/arm64/include/asm/compat.h`). RISC-V has none.
fn utsname(c: &Ctx<'_>) -> [String; 6] {
    use rax_user_cpu::Isa;
    let machine = if let Some(isa) = c.t.cpu.configured_arm_isa()
        && isa != rax_core::guest::Aarch32Isa::V8A32
    {
        crate::arch::arm_prev6::uts_machine_for_isa(isa)
    } else {
        match c.p.abi.isa() {
            _ if c.p.persona & 0xff != PER_LINUX32 => c.p.abi.machine(),
            Isa::X86_64 => "i686",
            Isa::Aarch64 | Isa::Arm => "armv8l",
            Isa::Riscv64 => c.p.abi.machine(),
        }
    };
    let nodename = "rax-embedded".to_owned();
    #[cfg(unix)]
    let nodename = if c.p.config.host_services {
        host::hostname()
    } else {
        nodename
    };
    [
        "Linux".into(),
        nodename,
        c.p.config.kernel_release.clone(),
        "#1 SMP PREEMPT_DYNAMIC rax-user".into(),
        machine.into(),
        "(none)".into(),
    ]
}

/// `uname` of the old ABI (`sys_uname`, `struct old_utsname`): the first
/// five fields of 65 bytes each, without the domain name; and (`width` 9)
/// the oldest one (`sys_olduname`, `struct oldold_utsname`): 8 bytes of
/// each and a NUL. A null buffer is `EFAULT`.
pub fn old_uname(c: &mut Ctx<'_>, buf: u64, width: usize) -> SysResult {
    if buf == 0 {
        return Err(Errno(EFAULT));
    }
    let fields = utsname(c);
    let mut b = vec![0u8; 5 * width];
    for (i, f) in fields[..5].iter().enumerate() {
        let n = f.len().min(width - 1);
        b[i * width..i * width + n].copy_from_slice(&f.as_bytes()[..n]);
    }
    c.write_mem(buf, &b)?;
    Ok(0)
}

/// `sysinfo`: memory figures describe the guest arena.
pub fn sysinfo(c: &mut Ctx<'_>, buf: u64) -> SysResult {
    let total = c.p.config.arena_bytes;
    let used = c.p.space.resident_pages() * 4096;
    let (uptime, _) = host::clock_gettime(host::HostClock::Monotonic);
    let info = SysInfo {
        uptime,
        totalram: total,
        freeram: total.saturating_sub(used),
        procs: 1,
        mem_unit: 1,
        ..Default::default()
    };
    let b = if c.compat {
        info.encode_compat()
    } else {
        info.encode()
    };
    c.write_mem(buf, &b)?;
    Ok(0)
}

/// `prlimit64` (and `getrlimit`/`setrlimit` with `pid` 0): the new
/// `struct rlimit` read first (`EFAULT`), then `do_prlimit`, then the old
/// limits stored.
pub fn prlimit(c: &mut Ctx<'_>, pid: i32, resource: u32, new: u64, old: u64) -> SysResult {
    let requested = if new != 0 {
        let b = c.read_mem(new, 16)?;
        let word = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        Some((word(0), word(8)))
    } else {
        None
    };
    let current = do_prlimit(c, pid, resource, requested)?;
    if old != 0 {
        let mut e = Encoder::new();
        e.u64(current.0).u64(current.1);
        c.write_mem(old, &e.finish())?;
    }
    Ok(0)
}

/// `do_prlimit` for the calling process (`pid` 0 or its own): the
/// resource (`EINVAL`), the task (`ESRCH`), and a new `(cur, max)` pair's
/// checks (`EINVAL` for a soft limit over the hard one, `EPERM` for a
/// raised hard limit without privilege or a descriptor limit past
/// `nr_open`); returns the limits before the change.
pub(super) fn do_prlimit(
    c: &mut Ctx<'_>,
    pid: i32,
    resource: u32,
    new: Option<(u64, u64)>,
) -> Result<(u64, u64), Errno> {
    const RLIMIT_NOFILE: usize = 7;
    const NR_OPEN: u64 = 1 << 20;
    if resource >= 16 {
        return Err(Errno(EINVAL));
    }
    if !is_self(c, pid) {
        return Err(Errno(ESRCH));
    }
    let r = resource as usize;
    let current = c.p.rlimits[r];
    if let Some((cur, max)) = new {
        if cur > max {
            return Err(Errno(EINVAL));
        }
        if max > current.1 && c.p.creds.1 != 0 {
            return Err(Errno(EPERM));
        }
        if r == RLIMIT_NOFILE && max != RLIM_INFINITY && max > NR_OPEN {
            return Err(Errno(EPERM));
        }
        c.p.rlimits[r] = (cur, max);
        if !c.p.config.host_services && r == super::super::priority::RLIMIT_NICE {
            c.p.children.guest_update_nice_limit(cur);
        }
    }
    Ok(current)
}

/// `getrusage`: use the closed guest's counters or the hosted profile's
/// existing process accounting.
pub fn getrusage(c: &mut Ctx<'_>, who: i32, buf: u64) -> SysResult {
    const RUSAGE_SELF: i32 = 0;
    const RUSAGE_CHILDREN: i32 = -1;
    const RUSAGE_THREAD: i32 = 1;
    let usage = match who {
        RUSAGE_SELF if !c.p.config.host_services => c.p.rusage(c.p.cpu_usage),
        RUSAGE_THREAD if !c.p.config.host_services => c.p.rusage(c.t.cpu_usage),
        RUSAGE_CHILDREN if !c.p.config.host_services => c.p.children.reaped,
        RUSAGE_SELF | RUSAGE_THREAD => host::rusage_self(),
        RUSAGE_CHILDREN => (0, 0, 0),
        _ => return Err(Errno(EINVAL)),
    };
    c.write_mem(buf, &rusage_bytes(c, usage))?;
    Ok(0)
}

/// A `struct rusage` with user and system microseconds and the maximum
/// resident size: 144 bytes, or for a 32-bit call `struct compat_rusage`
/// (72 bytes: `old_timeval32`s and `compat_long_t`s, `put_compat_rusage`).
pub(super) fn rusage_bytes(c: &Ctx<'_>, (user, system, maxrss): (u64, u64, u64)) -> Vec<u8> {
    let mut e = Encoder::new();
    for us in [user, system] {
        e.bytes(&c.timeval_bytes((us / 1_000_000) as i64, (us % 1_000_000) as i64));
    }
    if c.compat {
        e.u32(maxrss as u32).zeros(13 * 4);
        debug_assert_eq!(e.len(), 72);
    } else {
        e.u64(maxrss).zeros(13 * 8);
        debug_assert_eq!(e.len(), 144);
    }
    e.finish()
}

/// `times`: returns clock ticks (`USER_HZ` = 100) since an arbitrary point.
/// A 32-bit call's `struct compat_tms` holds `compat_clock_t`s made
/// through jiffies (`clock_t_to_compat_clock_t`: `USER_HZ` 100, `HZ` 250),
/// which can round a value down by a tick.
pub fn times(c: &mut Ctx<'_>, buf: u64) -> SysResult {
    const HZ: u64 = 250;
    const USER_HZ: u64 = 100;
    if buf != 0 {
        let (own, children) = if c.p.config.host_services {
            let (user, system, _) = host::rusage_self();
            ((user, system), (0, 0))
        } else {
            let (user, system, _) = c.p.children.reaped;
            (c.p.cpu_usage.micros(), (user, system))
        };
        let ticks = [own.0, own.1, children.0, children.1]
            .map(|us| us / super::super::process::usage::MICROS_PER_USER_TICK);
        let mut e = Encoder::new();
        for t in ticks {
            if c.compat {
                e.u32((t * HZ / USER_HZ * USER_HZ / HZ) as u32);
            } else {
                e.u64(t);
            }
        }
        c.write_mem(buf, &e.finish())?;
    }
    let (s, ns) = host::clock_gettime(host::HostClock::Monotonic);
    Ok((s as u64) * 100 + (ns as u64) / 10_000_000)
}

/// `prctl`.
pub fn prctl(c: &mut Ctx<'_>, option: i32, a2: u64, a3: u64, a4: u64, a5: u64) -> SysResult {
    const PR_SET_PDEATHSIG: i32 = 1;
    const PR_GET_PDEATHSIG: i32 = 2;
    const PR_GET_DUMPABLE: i32 = 3;
    const PR_SET_DUMPABLE: i32 = 4;
    const PR_GET_KEEPCAPS: i32 = 7;
    const PR_SET_KEEPCAPS: i32 = 8;
    const PR_SET_NAME: i32 = 15;
    const PR_GET_NAME: i32 = 16;
    const PR_GET_SECCOMP: i32 = 21;
    const PR_SET_SECCOMP: i32 = 22;
    const PR_GET_TSC: i32 = 25;
    const PR_SET_TSC: i32 = 26;
    const PR_TSC_ENABLE: u64 = 1;
    const PR_TSC_SIGSEGV: u64 = 2;
    const PR_CAPBSET_READ: i32 = 23;
    const PR_SET_TIMERSLACK: i32 = 29;
    const PR_GET_TIMERSLACK: i32 = 30;
    const PR_SET_CHILD_SUBREAPER: i32 = 36;
    const PR_GET_CHILD_SUBREAPER: i32 = 37;
    const PR_SET_NO_NEW_PRIVS: i32 = 38;
    const PR_GET_NO_NEW_PRIVS: i32 = 39;
    const PR_GET_TID_ADDRESS: i32 = 40;
    const PR_SET_THP_DISABLE: i32 = 41;
    const PR_GET_THP_DISABLE: i32 = 42;
    const PR_GET_AUXV: i32 = 0x4155_5856;
    const PR_SET_PTRACER: i32 = 0x5961_6d61;
    let _ = (a4, a5);
    match option {
        PR_SET_PTRACER => super::super::ptrace::family::set_ptracer(c, a2),
        PR_SET_PDEATHSIG => {
            if a2 > 64 {
                return Err(Errno(EINVAL));
            }
            c.p.pdeathsig = a2 as i32;
            Ok(0)
        }
        PR_GET_PDEATHSIG => c.write_u32(a2, c.p.pdeathsig as u32).map(|_| 0),
        PR_GET_DUMPABLE => Ok(c.p.dumpable),
        PR_SET_DUMPABLE => {
            if a2 > 1 {
                return Err(Errno(EINVAL));
            }
            c.p.dumpable = a2;
            Ok(0)
        }
        PR_GET_KEEPCAPS => Ok(0),
        PR_SET_KEEPCAPS => {
            if a2 > 1 {
                return Err(Errno(EINVAL));
            }
            Ok(0)
        }
        PR_SET_NAME => {
            // strncpy_from_user of at most 15 bytes: no NUL is required.
            let mut name = match c.p.space.read_cstr(a2, 15) {
                Ok(Some(s)) => s,
                Ok(None) => c.read_mem(a2, 15)?,
                Err(_) => return Err(Errno(EFAULT)),
            };
            name.truncate(15);
            if c.t.tid == c.p.pid {
                c.p.comm = name.clone();
            }
            c.t.comm = name;
            Ok(0)
        }
        PR_GET_NAME => {
            let mut b = c.t.comm.clone();
            b.resize(16, 0);
            c.write_mem(a2, &b)?;
            Ok(0)
        }
        PR_GET_SECCOMP => Ok(u64::from(c.t.seccomp.mode)),
        PR_SET_SECCOMP => super::seccomp::prctl_set(c, a2, a3),
        // get_tsc_mode and set_tsc_mode (x86); other architectures define
        // neither (EINVAL).
        PR_GET_TSC | PR_SET_TSC if c.p.abi.isa() != rax_user_cpu::Isa::X86_64 => Err(Errno(EINVAL)),
        PR_GET_TSC => {
            let mode = if c.t.notsc {
                PR_TSC_SIGSEGV
            } else {
                PR_TSC_ENABLE
            };
            c.write_u32(a2, mode as u32).map(|_| 0)
        }
        PR_SET_TSC => {
            // set_tsc_mode takes an unsigned int.
            let mode = u64::from(a2 as u32);
            if mode != PR_TSC_ENABLE && mode != PR_TSC_SIGSEGV {
                return Err(Errno(EINVAL));
            }
            c.t.notsc = mode == PR_TSC_SIGSEGV;
            c.t.cpu.set_tsc_disabled(c.t.notsc);
            Ok(0)
        }
        PR_CAPBSET_READ => {
            if a2 > 63 {
                return Err(Errno(EINVAL));
            }
            Ok(u64::from(a2 <= 40))
        }
        PR_SET_TIMERSLACK => {
            // A real-time or deadline task has no slack to set.
            let mut s = c.t.sched.lock().unwrap();
            if !(super::super::priority::rt(s.policy) || super::super::priority::dl(s.policy)) {
                s.timer_slack = if a2 == 0 { s.default_timer_slack } else { a2 };
            }
            Ok(0)
        }
        PR_GET_TIMERSLACK => Ok(c.t.sched.lock().unwrap().timer_slack),
        PR_SET_CHILD_SUBREAPER => Ok(0),
        PR_GET_CHILD_SUBREAPER => c.write_u32(a2, 0).map(|_| 0),
        PR_SET_NO_NEW_PRIVS => {
            if a2 != 1 || a3 != 0 || a4 != 0 || a5 != 0 {
                return Err(Errno(EINVAL));
            }
            c.t.no_new_privs = true;
            Ok(0)
        }
        PR_GET_NO_NEW_PRIVS => {
            if a2 != 0 || a3 != 0 || a4 != 0 || a5 != 0 {
                return Err(Errno(EINVAL));
            }
            Ok(u64::from(c.t.no_new_privs))
        }
        PR_GET_TID_ADDRESS => c.write_u64(a2, c.t.clear_child_tid).map(|_| 0),
        PR_SET_THP_DISABLE | PR_GET_THP_DISABLE => Ok(0),
        PR_GET_AUXV => {
            if a4 != 0 || a5 != 0 {
                return Err(Errno(EINVAL));
            }
            let bytes = super::super::procfs::auxv(c.p);
            let n = bytes.len().min(a3 as usize);
            c.write_mem(a2, &bytes[..n])?;
            Ok(bytes.len() as u64)
        }
        _ => Err(Errno(EINVAL)),
    }
}

/// `arch_prctl` (x86-64).
pub fn arch_prctl(c: &mut Ctx<'_>, code: u32, addr: u64) -> SysResult {
    const ARCH_SET_GS: u32 = 0x1001;
    const ARCH_SET_FS: u32 = 0x1002;
    const ARCH_GET_FS: u32 = 0x1003;
    const ARCH_GET_GS: u32 = 0x1004;
    const ARCH_GET_CPUID: u32 = 0x1011;
    const ARCH_SET_CPUID: u32 = 0x1012;
    const ARCH_GET_XCOMP_SUPP: u32 = 0x1021;
    const ARCH_GET_XCOMP_PERM: u32 = 0x1022;
    // A 32-bit call has the options common to both (in_ia32_syscall).
    if c.compat
        && !matches!(
            code,
            ARCH_GET_CPUID | ARCH_SET_CPUID | ARCH_GET_XCOMP_SUPP | ARCH_GET_XCOMP_PERM
        )
    {
        return Err(Errno(EINVAL));
    }
    let GuestCpu::X86_64(cpu) = &mut c.t.cpu else {
        return Err(Errno(ENOSYS));
    };
    let task_size_max = LinuxAbi::X86_64.task_size();
    match code {
        ARCH_SET_FS | ARCH_SET_GS => {
            if addr >= task_size_max {
                return Err(Errno(EPERM));
            }
            if code == ARCH_SET_FS {
                cpu.vcpu_mut().set_fs_base(addr);
            } else {
                cpu.vcpu_mut().set_gs_base(addr);
            }
            Ok(0)
        }
        ARCH_GET_FS | ARCH_GET_GS => {
            let v = if code == ARCH_GET_FS {
                cpu.vcpu().fs_base()
            } else {
                cpu.vcpu().gs_base()
            };
            c.write_u64(addr, v)?;
            Ok(0)
        }
        // CPUID faulting is not available on the emulated CPU.
        ARCH_GET_CPUID => Ok(1),
        ARCH_SET_CPUID => {
            if addr != 0 {
                Ok(0)
            } else {
                Err(Errno(ENODEV))
            }
        }
        ARCH_GET_XCOMP_SUPP | ARCH_GET_XCOMP_PERM => {
            let xcr0 = cpu.vcpu().xcr0();
            c.write_u64(addr, xcr0)?;
            Ok(0)
        }
        _ => Err(Errno(EINVAL)),
    }
}

/// `personality`: returns the previous value and, unless the argument is
/// `0xffffffff`, installs the new one. `PER_LINUX` is the only execution
/// domain; `READ_IMPLIES_EXEC` is honored by `mmap` and `mprotect`, and
/// `ADDR_NO_RANDOMIZE` changes nothing because the layout is never
/// randomized.
pub fn personality(c: &mut Ctx<'_>, persona: u32) -> SysResult {
    let old = c.p.persona;
    if persona != u32::MAX {
        c.p.persona = persona;
    }
    Ok(u64::from(old))
}

/// `getrandom`.
pub fn getrandom(c: &mut Ctx<'_>, buf: u64, len: u64, flags: u32) -> SysResult {
    const GRND_NONBLOCK: u32 = 1;
    const GRND_RANDOM: u32 = 2;
    const GRND_INSECURE: u32 = 4;
    if flags & !(GRND_NONBLOCK | GRND_RANDOM | GRND_INSECURE) != 0
        || flags & (GRND_RANDOM | GRND_INSECURE) == GRND_RANDOM | GRND_INSECURE
    {
        return Err(Errno(EINVAL));
    }
    let len = len.min(i32::MAX as u64) as usize;
    let mut done = 0usize;
    let mut chunk = vec![0u8; len.min(1 << 16)];
    while done < len {
        let n = (len - done).min(chunk.len());
        c.p.entropy.fill(&mut chunk[..n])?;
        if c.write_mem(buf + done as u64, &chunk[..n]).is_err() {
            return if done > 0 {
                Ok(done as u64)
            } else {
                Err(Errno(EFAULT))
            };
        }
        done += n;
    }
    Ok(done as u64)
}

/// `sched_getaffinity`: one CPU (CPU 0) executes every guest thread.
pub fn sched_getaffinity(c: &mut Ctx<'_>, pid: i32, len: u32, mask: u64) -> SysResult {
    getaffinity(c, pid, len, mask, 8)
}

/// `cpumask_size()`: one `unsigned long` of the one CPU.
const CPUMASK_SIZE: u32 = 8;

/// `sched_getaffinity` with masks of `unit`-byte words (8, or 4 for
/// `compat_sys_sched_getaffinity`): the length first (`EINVAL`: fewer bits
/// than CPUs, or not whole words), then the task (`ESRCH`); the mask's
/// first `min(len, cpumask_size())` bytes, and that length returned.
pub(super) fn getaffinity(c: &mut Ctx<'_>, pid: i32, len: u32, mask: u64, unit: u32) -> SysResult {
    if len == 0 || len % unit != 0 {
        return Err(Errno(EINVAL));
    }
    if !is_self(c, pid) {
        return Err(Errno(ESRCH));
    }
    let online = c.p.cpu_slots.online_mask();
    let tid = if pid == 0 { c.t.tid } else { pid };
    let aff = if tid == c.t.tid {
        c.t.cpu_affinity
    } else if let Some(t) = c
        .peers
        .lo
        .iter()
        .chain(c.peers.hi.iter())
        .find(|t| t.tid == tid)
    {
        t.cpu_affinity
    } else if let Some(m) = &c.p.parallel_inboxes {
        m.get_affinity(tid).unwrap_or(online)
    } else {
        online
    };
    let effective = {
        let m = aff & online;
        if m == 0 { online } else { m }
    };
    let n = len.min(CPUMASK_SIZE) as usize;
    let mask_bytes = effective.to_le_bytes();
    c.write_mem(mask, &mask_bytes[..n])?;
    Ok(n as u64)
}

/// `sched_setaffinity`: the mask must include at least one online CPU.
pub fn sched_setaffinity(c: &mut Ctx<'_>, pid: i32, len: u32, mask: u64) -> SysResult {
    setaffinity(c, pid, len, mask, 8)
}

/// `sched_setaffinity` with masks of `unit`-byte words: the mask read
/// first (`get_user_cpu_mask`: at most `cpumask_size()` bytes;
/// `compat_get_user_cpu_mask` in whole 32-bit words), then the task
/// (`ESRCH`); a mask without an online CPU leaves no CPU (`EINVAL`).
pub(super) fn setaffinity(c: &mut Ctx<'_>, pid: i32, len: u32, mask: u64, unit: u32) -> SysResult {
    let n = len.min(CPUMASK_SIZE);
    let read = if unit == 4 { n.div_ceil(4) * 4 } else { n };
    let bytes = if read == 0 {
        Vec::new()
    } else {
        c.read_mem(mask, read as usize)?
    };
    if !is_self(c, pid) {
        return Err(Errno(ESRCH));
    }
    let mut req_mask = 0u64;
    for (i, &byte) in bytes.iter().take(8).enumerate() {
        req_mask |= u64::from(byte) << (i * 8);
    }
    let effective = req_mask & c.p.cpu_slots.online_mask();
    if effective == 0 {
        return Err(Errno(EINVAL));
    }
    let tid = if pid == 0 { c.t.tid } else { pid };
    if tid == c.t.tid {
        c.t.cpu_affinity = effective;
        if let Some(inboxes) = &c.p.parallel_inboxes {
            inboxes.set_affinity(tid, effective);
        }
    } else {
        let (p, mut th) = c.split();
        if let Some(t) = th.get_mut(tid) {
            t.cpu_affinity = effective;
        }
        if let Some(inboxes) = &p.parallel_inboxes {
            inboxes.set_affinity(tid, effective);
        }
    }
    Ok(0)
}

/// `getcpu`.
pub fn getcpu(c: &mut Ctx<'_>, cpu: u64, node: u64) -> SysResult {
    if cpu != 0 {
        c.write_u32(cpu, c.t.cpu_id)?;
    }
    if node != 0 {
        c.write_u32(node, 0)?;
    }
    Ok(0)
}

/// Current guest capabilities follow RAX's uid model; external tasks use the
/// Linux host's capability sets.
pub fn capget(c: &mut Ctx<'_>, hdr: u64, data: u64) -> SysResult {
    const V1: u32 = 0x1998_0330;
    const V2: u32 = 0x2007_1026;
    const V3: u32 = 0x2008_0522;
    let version = c.read_u32(hdr)?;
    let words = match version {
        V1 => 1,
        V2 | V3 => 2,
        _ => {
            c.write_u32(hdr, V3)?;
            return if data == 0 { Ok(0) } else { Err(Errno(EINVAL)) };
        }
    };
    if data == 0 {
        return Ok(0);
    }

    let pid_addr = hdr.checked_add(4).ok_or(Errno(EFAULT))?;
    let pid = c.read_u32(pid_addr)? as i32;
    if pid < 0 {
        return Err(Errno(EINVAL));
    }
    let guest_capabilities = |euid: u32| {
        let bits = if euid == 0 {
            u64::from(u32::MAX) | (u64::from(0x1ffu32) << 32)
        } else {
            0
        };
        (bits, bits, 0)
    };
    let host_capabilities = || {
        #[cfg(target_os = "linux")]
        {
            host::capget(pid)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(Errno(ENOSYS))
        }
    };
    let (effective, permitted, inheritable) = if pid == 0 {
        guest_capabilities(c.p.creds.1)
    } else if let Some(euid) = c.p.children.guest_effective_uid(pid) {
        guest_capabilities(euid)
    } else {
        match task::find(c, pid) {
            Ok(Task::Own(_) | Task::ExitedLeader) => guest_capabilities(c.p.creds.1),
            Ok(Task::Other { .. }) if c.p.config.host_services => host_capabilities()?,
            Ok(Task::Other { .. }) => return Err(Errno(ESRCH)),
            // `find` deliberately limits foreign tasks to thread-group
            // leaders; Linux `capget` can name any visible host TID.
            #[cfg(target_os = "linux")]
            Err(e) if e == Errno(ESRCH) && c.p.config.host_services && c.p.config.processes => {
                host_capabilities()?
            }
            Err(e) => return Err(e),
        }
    };
    let mut e = Encoder::new();
    for i in 0..words {
        let shift = 32 * i;
        e.u32((effective >> shift) as u32)
            .u32((permitted >> shift) as u32)
            .u32((inheritable >> shift) as u32);
    }
    c.write_mem(data, &e.finish())?;
    Ok(0)
}

/// `riscv_hwprobe`.
pub fn riscv_hwprobe(
    c: &mut Ctx<'_>,
    pairs: u64,
    count: u64,
    _cpusetsize: u64,
    _cpus: u64,
    flags: u32,
) -> SysResult {
    let GuestCpu::Riscv64(cpu) = &c.t.cpu else {
        return Err(Errno(ENOSYS));
    };
    if flags != 0 {
        return Err(Errno(EINVAL));
    }
    let isa = cpu.core().config().isa;
    let mut ext = 0u64;
    let mut set = |on: bool, bit: u32| {
        if on {
            ext |= 1 << bit;
        }
    };
    set(isa.f && isa.d, 0);
    set(isa.c, 1);
    set(isa.v, 2);
    set(isa.zba, 3);
    set(isa.zbb, 4);
    set(isa.zbs, 5);
    set(isa.zicboz, 6);
    set(isa.zbc, 7);
    set(isa.zbkb, 8);
    set(isa.zbkx, 10);
    set(isa.zknd, 11);
    set(isa.zkne, 12);
    set(isa.zknh, 13);
    set(isa.zksed, 14);
    set(isa.zksh, 15);
    set(isa.zfh, 27);
    set(isa.zihintntl, 29);
    set(isa.zfa, 32);
    set(isa.zacas, 34);
    set(isa.zicond, 35);
    set(isa.zihintpause, 36);
    set(isa.c, 43);
    set(isa.zcb, 44);
    set(isa.c && isa.d, 45);
    set(isa.zawrs, 48);
    set(isa.zicbom, 55);
    set(isa.a, 56);
    set(isa.a, 57);
    set(isa.zicbop, 60);
    let task = c.p.abi.task_size();
    for i in 0..count {
        let addr = pairs + i * 16;
        let key = c.read_u64(addr)? as i64;
        let value: Option<u64> = match key {
            0..=2 => Some(0),
            3 => Some(1),
            4 => Some(ext),
            // Misaligned-access performance is unknown for an emulator.
            5 | 9 | 10 => Some(0),
            6 | 12 | 15 => Some(64),
            7 => Some(task - 1),
            8 => Some(rax_user_cpu::riscv64::TIMEBASE_HZ),
            _ => None,
        };
        match value {
            Some(v) => c.write_u64(addr + 8, v)?,
            None => {
                c.write_u64(addr, u64::MAX)?;
                c.write_u64(addr + 8, 0)?;
            }
        }
    }
    Ok(0)
}

/// `riscv_flush_icache`: every thread of the process executes what was stored
/// before, wherever that was. The range is not looked at, as in Linux. With
/// `SYS_RISCV_FLUSH_ICACHE_LOCAL`, only the caller has to, and it does so when
/// it returns to the guest.
pub fn riscv_flush_icache(c: &Ctx<'_>, flags: u64) -> SysResult {
    const LOCAL: u64 = 1;
    if flags & !LOCAL != 0 {
        return Err(Errno(EINVAL));
    }
    if flags & LOCAL == 0 {
        c.p.space.synchronize_cpus(true);
    }
    Ok(0)
}

/// `membarrier`: each thread that runs in the guest passes a memory barrier
/// before the call returns. A thread outside of it does so when it enters.
pub fn membarrier(c: &Ctx<'_>, cmd: i32, flags: u32) -> SysResult {
    const QUERY: i32 = 0;
    const GLOBAL: i32 = 1 << 0;
    const GLOBAL_EXPEDITED: i32 = 1 << 1;
    const REGISTER_GLOBAL_EXPEDITED: i32 = 1 << 2;
    const PRIVATE_EXPEDITED: i32 = 1 << 3;
    const REGISTER_PRIVATE_EXPEDITED: i32 = 1 << 4;
    const PRIVATE_EXPEDITED_SYNC_CORE: i32 = 1 << 5;
    const REGISTER_PRIVATE_EXPEDITED_SYNC_CORE: i32 = 1 << 6;
    const SUPPORTED: i32 = GLOBAL
        | GLOBAL_EXPEDITED
        | REGISTER_GLOBAL_EXPEDITED
        | PRIVATE_EXPEDITED
        | REGISTER_PRIVATE_EXPEDITED
        | PRIVATE_EXPEDITED_SYNC_CORE
        | REGISTER_PRIVATE_EXPEDITED_SYNC_CORE;
    if flags != 0 {
        return Err(Errno(EINVAL));
    }
    match cmd {
        QUERY => return Ok(SUPPORTED as u64),
        GLOBAL | GLOBAL_EXPEDITED | PRIVATE_EXPEDITED => c.p.space.synchronize_cpus(false),
        PRIVATE_EXPEDITED_SYNC_CORE => c.p.space.synchronize_cpus(true),
        REGISTER_GLOBAL_EXPEDITED
        | REGISTER_PRIVATE_EXPEDITED
        | REGISTER_PRIVATE_EXPEDITED_SYNC_CORE => {}
        _ => return Err(Errno(EINVAL)),
    }
    Ok(0)
}
