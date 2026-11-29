//! Process-table queries in the closed Darwin namespace.

use super::tree::Row;
use super::{Req, project_kern_proc};
use crate::user::darwin::{
    abi::Errno,
    process::family::{ProcessRecord, ProcessState},
    syscall::Ctx,
};

const SUBTREE: [i32; 2] = [1, 14];
const ALL: i32 = 0;
const PID_QUERY: i32 = 1;
const PGRP: i32 = 2;
const TTY: i32 = 4;
const UID: i32 = 5;
const RUID: i32 = 6;

const fn node(oid: &'static [i32], name: &'static str) -> Row {
    Row {
        oid,
        name,
        kind: 0x8080_0001, // CTLTYPE_NODE | CTLFLAG_RD | CTLFLAG_LOCKED
        fmt: "N",
        descr: "",
    }
}

pub(super) static ROWS: &[Row] = &[
    node(&SUBTREE, "kern.proc"),
    node(&[1, 14, ALL], "kern.proc.all"),
    node(&[1, 14, PID_QUERY], "kern.proc.pid"),
    node(&[1, 14, PGRP], "kern.proc.pgrp"),
    node(&[1, 14, TTY], "kern.proc.tty"),
    node(&[1, 14, UID], "kern.proc.uid"),
    node(&[1, 14, RUID], "kern.proc.ruid"),
];

const SIZE: usize = 648;
const SIZE_QUERY_SLACK: usize = 5 * SIZE;

// The arm64 and x86-64 user64_kinfo_proc layouts have the same offsets.
const FLAGS: usize = 32;
const STATUS: usize = 36;
const PID: usize = 40;
const STACK: usize = 56;
const COMMAND: usize = 243;
const XSTATUS: usize = 280;
const REAL_UID: usize = 392;
const REAL_GID: usize = 400;
const EFFECTIVE_UID: usize = 420;
const GROUP_COUNT: usize = 424;
const FIRST_GROUP: usize = 428;
const PARENT: usize = 560;
const GROUP_PID: usize = 564;
const TERMINAL_DEVICE: usize = 572;
const TERMINAL_GROUP: usize = 576;
const EPROC_FLAGS: usize = 612;
const P_LP64: u32 = 0x0000_0004;
const P_EXEC: u32 = 0x0000_4000;
const EPROC_SLEADER: u32 = 2;

enum Selector {
    All,
    Pid(i32),
    Group(i32),
    Terminal,
    Uid(u32),
    Ruid(u32),
}

impl Selector {
    fn parse(args: &[i32]) -> Result<Self, Errno> {
        match args {
            [] => Err(Errno::EISDIR),
            [ALL] | [ALL, _] => Ok(Self::All),
            [PID_QUERY, pid] => Ok(Self::Pid(*pid)),
            [PGRP, group] => Ok(Self::Group(*group)),
            [TTY, _] => Ok(Self::Terminal),
            [UID, uid] => Ok(Self::Uid(*uid as u32)),
            [RUID, uid] => Ok(Self::Ruid(*uid as u32)),
            [ALL | PID_QUERY | PGRP | TTY | UID | RUID, ..] => Err(Errno::EINVAL),
            _ => Err(Errno::ENOENT),
        }
    }

    /// XNU filters by PID and group while walking the process lists.
    fn selected(&self, record: &ProcessRecord) -> bool {
        match *self {
            Self::Pid(pid) => record.pid == pid,
            Self::Group(group) => record.identity.group == group,
            _ => true,
        }
    }

    /// Credential and terminal filters run only if there is room to copy
    /// another record. Closed processes have no controlling terminal.
    fn visible(&self, record: &ProcessRecord) -> bool {
        match *self {
            Self::Uid(uid) => record.image.creds.1 == uid,
            Self::Ruid(uid) => record.image.creds.0 == uid,
            Self::Terminal => false,
            _ => true,
        }
    }
}

pub(super) fn lookup(ctx: &Ctx<'_>, oid: &[i32], req: &mut Req) -> Option<Result<(), Errno>> {
    let args = oid.strip_prefix(&SUBTREE)?;
    Some(Selector::parse(args).and_then(|selector| query(ctx, req, selector)))
}

fn query(ctx: &Ctx<'_>, req: &mut Req, selector: Selector) -> Result<(), Errno> {
    if req.newptr != 0 {
        return Err(Errno::EPERM);
    }
    let caller = &ctx.proc;
    let family = caller.family.as_ref().ok_or(Errno::ESRCH)?;
    let records = family.process_table(caller);
    let selected = records.iter().filter(|record| selector.selected(record));
    if req.oldptr == 0 {
        req.oldidx = (selected.count() * SIZE + SIZE_QUERY_SLACK) as u64;
        return Ok(());
    }
    for process in selected {
        if req.oldlen - req.oldidx < SIZE as u64 {
            // The XNU handler has copied complete records but has not yet
            // advanced the sysctl request index when it returns ENOMEM.
            req.oldidx = 0;
            return Err(Errno::ENOMEM);
        }
        if selector.visible(process) {
            req.out(ctx, &encode(ctx, process))?;
        }
    }
    Ok(())
}

fn encode(ctx: &Ctx<'_>, process: &ProcessRecord) -> [u8; SIZE] {
    let (ruid, euid, rgid, egid) = process.image.creds;
    let (status, xstatus) = match process.state {
        ProcessState::Running => (2, 0),              // SRUN
        ProcessState::Stopped(signal) => (4, signal), // SSTOP
        ProcessState::Zombie(status) => (5, status),  // SZOMB
    };
    let mut record = [0; SIZE];
    let flags = P_LP64 | if process.execed { P_EXEC } else { 0 };
    record[FLAGS..FLAGS + 4].copy_from_slice(&flags.to_le_bytes());
    record[STATUS] = status;
    record[PID..PID + 4].copy_from_slice(&process.pid.to_le_bytes());
    record[STACK..STACK + 8].copy_from_slice(&process.image.stack_top.to_le_bytes());
    record[COMMAND..COMMAND + process.image.command.len()].copy_from_slice(&process.image.command);
    record[XSTATUS..XSTATUS + 2].copy_from_slice(&(xstatus as u16).to_le_bytes());
    record[REAL_UID..REAL_UID + 4].copy_from_slice(&ruid.to_le_bytes());
    record[REAL_GID..REAL_GID + 4].copy_from_slice(&rgid.to_le_bytes());
    record[EFFECTIVE_UID..EFFECTIVE_UID + 4].copy_from_slice(&euid.to_le_bytes());
    record[GROUP_COUNT..GROUP_COUNT + 2].copy_from_slice(&1u16.to_le_bytes());
    record[FIRST_GROUP..FIRST_GROUP + 4].copy_from_slice(&egid.to_le_bytes());
    record[PARENT..PARENT + 4].copy_from_slice(&process.parent.to_le_bytes());
    record[GROUP_PID..GROUP_PID + 4].copy_from_slice(&process.identity.group.to_le_bytes());
    record[TERMINAL_DEVICE..TERMINAL_DEVICE + 4].copy_from_slice(&(-1i32).to_le_bytes());
    record[TERMINAL_GROUP..TERMINAL_GROUP + 4].copy_from_slice(&(-1i32).to_le_bytes());
    if process.pid == process.identity.session {
        record[EPROC_FLAGS..EPROC_FLAGS + 4].copy_from_slice(&EPROC_SLEADER.to_le_bytes());
    }

    project_kern_proc(&mut record, |pid| {
        let proc = &ctx.proc;
        let (traced, original, parent, exit) =
            super::super::ptrace::known_process_info(&proc.tracing, proc.pid, proc.ppid, pid)?;
        let signal = super::super::ptrace::known_signal_status(&proc.tracing, proc.pid, pid);
        Some((traced, original, signal, parent, exit))
    });
    record
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::user::darwin::{
        abi::{DarwinAbi, tables::nr},
        arch::Rv,
        process::bounded_tests::process_with_profile,
        syscall::bsd,
    };

    #[test]
    fn closed_self_pid_reports_guest_identity_and_native_copyout() {
        for abi in [DarwinAbi::Arm64, DarwinAbi::X86_64] {
            let mut run = process_with_profile(abi, true);
            let proc = &mut run.proc;
            proc.creds = (1234, 1235, 34, 35);
            proc.ppid = 123;
            let (_, mut thread) = proc.threads.pop_first().unwrap();
            let stack = thread.cpu.sp();
            let mib = stack - 64;
            let length = stack - 80;
            let output = stack - 1024;
            let mut ctx = Ctx {
                proc,
                thread: &mut thread,
                nr: i64::from(nr::SYSCTL),
                pc: 0,
            };
            let pid = ctx.proc.pid;
            for (index, word) in [1, 14, 1, pid].into_iter().enumerate() {
                ctx.write_u32(mib + 4 * index as u64, word as u32).unwrap();
            }
            let call = |ctx: &mut Ctx<'_>, old, new| {
                bsd::call(ctx, nr::SYSCTL, &[mib, 4, old, length, new, 4, 0, 0])
            };
            ctx.write_u64(length, 0).unwrap();
            assert_eq!(call(&mut ctx, 0, 0), Ok(Rv::one(0)));
            assert_eq!(ctx.read_u64(length).unwrap(), 3888);
            for room in [0, SIZE - 1] {
                ctx.write(output, &[0xa5; SIZE + 1]).unwrap();
                ctx.write_u64(length, room as u64).unwrap();
                assert_eq!(call(&mut ctx, output, 0), Err(Errno::ENOMEM));
                assert_eq!(ctx.read_u64(length).unwrap(), 0);
                assert_eq!(ctx.read(output, SIZE + 1).unwrap(), [0xa5; SIZE + 1]);
            }
            ctx.write_u64(length, SIZE as u64).unwrap();
            assert_eq!(call(&mut ctx, output, mib), Err(Errno::EPERM));
            assert_eq!(ctx.read_u64(length).unwrap(), SIZE as u64);
            assert_eq!(ctx.read(output, SIZE + 1).unwrap(), [0xa5; SIZE + 1]);
            assert_eq!(call(&mut ctx, output, 0), Ok(Rv::one(0)));
            assert_eq!(ctx.read_u64(length).unwrap(), SIZE as u64);
            assert_eq!(
                ctx.read_u32(output + FLAGS as u64).unwrap(),
                P_LP64 | P_EXEC
            );
            assert_eq!(ctx.read_u32(output + PID as u64).unwrap(), pid as u32);
            assert_eq!(ctx.read_u32(output + 560).unwrap(), 123);
            assert_eq!(ctx.read_u32(output + GROUP_PID as u64).unwrap(), pid as u32);
            assert_eq!(ctx.read_u32(output + REAL_UID as u64).unwrap(), 1234);
            assert_eq!(ctx.read_u32(output + EFFECTIVE_UID as u64).unwrap(), 1235);
            assert_eq!(ctx.read_u32(output + FIRST_GROUP as u64).unwrap(), 35);
            assert_eq!(ctx.read(output + SIZE as u64, 1).unwrap(), [0xa5]);
        }
    }
}
