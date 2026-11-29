//! System V semaphore sets owned by a closed Darwin process family.

mod state;

use std::sync::{Arc, Mutex};

use super::super::{Ctx, sleep_no_restart};
use super::sysv_ipc::{Caller, IPC_RMID, IPC_SET, IPC_STAT, timestamp};
use crate::user::darwin::abi::{Errno, tables::nr};
use crate::user::darwin::arch::{Rv, SysResult};
use crate::user::darwin::wait::Wait;
pub(crate) use state::Namespace;
use state::{Blocker, Outcome, SetRef};

const SEM_ALLOC: u16 = 0o1000;
const IPC_NOWAIT: i16 = 0o4000;
const SEM_UNDO: i16 = 0o10000;
const STAT_BYTES: usize = 72;
const MAX_OPERATIONS: usize = 5;

const GETNCNT: i32 = 3;
const GETPID: i32 = 4;
const GETVAL: i32 = 5;
const GETALL: i32 = 6;
const GETZCNT: i32 = 7;
const SETVAL: i32 = 8;
const SETALL: i32 = 9;

#[derive(Clone, Copy, Default)]
struct Operation {
    index: u16,
    delta: i16,
    flags: i16,
}

#[derive(Clone, Copy, Default)]
struct Batch {
    operations: [Operation; MAX_OPERATIONS],
    count: usize,
}

impl Batch {
    fn read(ctx: &Ctx<'_>, address: u64, count: u64) -> Result<Self, Errno> {
        let count = count as i32;
        if !(0..=MAX_OPERATIONS as i32).contains(&count) {
            return Err(Errno::E2BIG);
        }
        let count = count as usize;
        let mut bytes = [0; MAX_OPERATIONS * 6];
        ctx.read_into(address, &mut bytes[..count * 6])?;
        let mut operations = [Operation::default(); MAX_OPERATIONS];
        for (op, record) in operations
            .iter_mut()
            .zip(bytes[..count * 6].chunks_exact(6))
        {
            op.index = u16::from_le_bytes(record[..2].try_into().unwrap());
            op.delta = i16::from_le_bytes(record[2..4].try_into().unwrap());
            op.flags = i16::from_le_bytes(record[4..6].try_into().unwrap());
        }
        Ok(Self { operations, count })
    }
}

pub(crate) struct PendingWait {
    namespace: Arc<Mutex<Namespace>>,
    key: SetRef,
    batch: Batch,
    blocker: Blocker,
    revision: u64,
}

impl PendingWait {
    pub(crate) fn ready(&self) -> bool {
        self.namespace
            .lock()
            .unwrap()
            .set(self.key)
            .map_or(true, |set| set.revision != self.revision)
    }
}

impl Drop for PendingWait {
    fn drop(&mut self) {
        self.namespace
            .lock()
            .unwrap()
            .unregister(self.key, self.blocker);
    }
}

fn read_stat(ctx: &Ctx<'_>, argument: u64, set: &mut state::Set) -> Result<(), Errno> {
    let mut bytes = [0; STAT_BYTES];
    ctx.read_into(argument, &mut bytes)?;
    set.permissions.user = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    set.permissions.group = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    set.permissions.mode = u16::from_le_bytes(bytes[16..18].try_into().unwrap()) & 0o777;
    set.changed_at = timestamp();
    Ok(())
}

fn write_stat(ctx: &Ctx<'_>, argument: u64, set: &state::Set, key: SetRef) -> Result<(), Errno> {
    let mut bytes = [0; STAT_BYTES];
    bytes[..24].copy_from_slice(&set.permissions.encode(key.generation(), SEM_ALLOC));
    bytes[28..30].copy_from_slice(&(set.semaphores.len() as u16).to_le_bytes());
    bytes[32..40].copy_from_slice(&set.operated_at.to_le_bytes());
    bytes[44..52].copy_from_slice(&set.changed_at.to_le_bytes());
    ctx.write(argument, &bytes)
}

fn transfer_values(
    ctx: &Ctx<'_>,
    set: &mut state::Set,
    command: i32,
    argument: u64,
    pid: i32,
) -> Result<(), Errno> {
    for index in 0..set.semaphores.len() {
        let address = argument
            .checked_add(index as u64 * 2)
            .ok_or(Errno::EFAULT)?;
        if command == SETALL {
            let mut value = [0; 2];
            ctx.read_into(address, &mut value)?;
            set.update(index, u16::from_le_bytes(value), pid);
        } else {
            ctx.write(address, &set.semaphores[index].value.to_le_bytes())?;
        }
    }
    Ok(())
}

fn control(ctx: &Ctx<'_>, namespace: &mut Namespace, who: Caller, args: &[u64; 8]) -> SysResult {
    let key = namespace.lookup(args[0] as i32)?;
    let index = args[1] as i32 as usize;
    let command = args[2] as i32;
    let argument = args[3];
    let set = namespace.set_mut(key)?;
    match command {
        IPC_RMID => {
            set.permissions.modify(who)?;
            namespace.remove(key);
        }
        IPC_SET => {
            set.permissions.modify(who)?;
            read_stat(ctx, argument, set)?;
        }
        IPC_STAT => {
            set.permissions.access(who, 0o400)?;
            write_stat(ctx, argument, set, key)?;
        }
        GETNCNT | GETPID | GETVAL | GETZCNT => {
            set.permissions.access(who, 0o400)?;
            let sem = set.semaphores.get(index).ok_or(Errno::EINVAL)?;
            let value = match command {
                GETNCNT => u64::from(sem.decrease_waiters),
                GETPID => sem.pid as u64,
                GETVAL => u64::from(sem.value),
                _ => u64::from(sem.zero_waiters),
            };
            return Ok(Rv::one(value));
        }
        GETALL | SETALL => {
            set.permissions
                .access(who, if command == SETALL { 0o200 } else { 0o400 })?;
            let result = transfer_values(ctx, set, command, argument, who.pid);
            // Darwin clears the undo records even if an array copy faults
            // after changing a prefix of the set.
            if command == SETALL {
                namespace.clear_undo(key, None);
            }
            result?;
        }
        SETVAL => {
            set.permissions.access(who, 0o200)?;
            if index >= set.semaphores.len() {
                return Err(Errno::EINVAL);
            }
            let value = argument as u32;
            if value > i16::MAX as u32 {
                return Err(Errno::ERANGE);
            }
            set.update(index, value as u16, who.pid);
            namespace.clear_undo(key, Some(index as u16));
        }
        _ => return Err(Errno::EINVAL),
    }
    Ok(Rv::one(0))
}

fn operate(
    ctx: &mut Ctx<'_>,
    namespace: Arc<Mutex<Namespace>>,
    who: Caller,
    args: &[u64; 8],
) -> SysResult {
    let resume = ctx
        .thread
        .sysv_sem_wait
        .take()
        .map(|wait| (wait.key, wait.batch));
    if resume.is_some()
        && crate::user::darwin::signal::sleep_interruption(ctx.proc, ctx.thread).is_some()
    {
        return Err(Errno::EINTR);
    }
    let mut sets = namespace.lock().unwrap();
    let (key, batch) = if let Some(resume) = resume {
        resume
    } else {
        let key = sets.lookup(args[0] as i32)?;
        sets.set(key)?.permissions.access(who, 0o200)?;
        (key, Batch::read(ctx, args[1], args[2])?)
    };
    let blocker = match sets.operate(key, &batch.operations[..batch.count], who.pid)? {
        Outcome::Applied => return Ok(Rv::one(0)),
        Outcome::Blocked(blocker) => blocker,
    };
    let revision = sets.register(key, blocker)?;
    drop(sets);

    let wait = PendingWait {
        namespace,
        key,
        batch,
        blocker,
        revision,
    };
    let result = sleep_no_restart(ctx, Wait::until(None));
    if ctx.thread.wait.is_some() {
        ctx.thread.sysv_sem_wait = Some(wait);
    }
    result
}

pub(super) fn call(ctx: &mut Ctx<'_>, number: u32, args: &[u64; 8]) -> SysResult {
    let namespace = ctx
        .proc
        .family
        .as_ref()
        .ok_or(Errno::EPERM)?
        .sysv_semaphores();
    let (uid, gid) = ctx
        .thread
        .assumed
        .unwrap_or((ctx.proc.creds.1, ctx.proc.creds.3));
    let who = Caller {
        uid,
        gid,
        pid: ctx.proc.pid,
    };
    match number {
        nr::SEMGET => {
            let id = namespace.lock().unwrap().get(
                args[0] as i32,
                args[1] as i32,
                args[2] as i32,
                who,
            )?;
            Ok(Rv::one(id as u64))
        }
        nr::SEMCTL => control(ctx, &mut namespace.lock().unwrap(), who, args),
        nr::SEMOP => operate(ctx, namespace, who, args),
        _ => Err(Errno::ENOSYS),
    }
}
