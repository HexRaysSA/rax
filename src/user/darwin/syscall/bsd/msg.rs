//! Closed Darwin System V message queues (`msgget`, `msgctl`, `msgsnd`, `msgrcv`).

mod queue;

use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;

use super::super::{Ctx, sleep_no_restart};
use crate::user::darwin::abi::{Errno, tables::nr};
use crate::user::darwin::arch::{Rv, SysResult};
use crate::user::darwin::wait::Wait;
pub(crate) use queue::Namespace;
use queue::{Caller, IPC_NOWAIT, Message};

const IPC_RMID: i32 = 0;
const IPC_SET: i32 = 1;
const IPC_STAT: i32 = 2;
const MSG_NOERROR: i32 = 0o10000;
const STAT_BYTES: usize = 116;

#[derive(Clone, Copy)]
enum Operation {
    Send { bytes: u64, ticket: Option<u64> },
    Receive { selector: i64 },
}

pub(crate) struct PendingWait {
    namespace: Arc<Mutex<Namespace>>,
    id: i32,
    operation: Operation,
}

impl PendingWait {
    pub(crate) fn ready(&self) -> bool {
        let namespace = self.namespace.lock().unwrap();
        match self.operation {
            Operation::Send { bytes, ticket } => namespace.send_ready(self.id, bytes, ticket),
            Operation::Receive { selector } => namespace.receive_ready(self.id, selector),
        }
        // Removal or a capacity now smaller than the message ends the wait.
        .unwrap_or(true)
    }
}

impl Drop for PendingWait {
    fn drop(&mut self) {
        if let Operation::Send {
            ticket: Some(ticket),
            ..
        } = self.operation
        {
            self.namespace.lock().unwrap().drop_sender(self.id, ticket);
        }
    }
}

fn timestamp() -> u64 {
    crate::host::time::system_now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn control(
    ctx: &mut Ctx<'_>,
    namespace: &mut Namespace,
    who: Caller,
    id: i32,
    command: i32,
    buffer: u64,
) -> SysResult {
    match command {
        IPC_RMID => namespace.remove(id, who)?,
        IPC_SET => {
            namespace.modify(id, who)?;
            let data = ctx.read(buffer, STAT_BYTES)?;
            let uid = u32::from_le_bytes(data[0..4].try_into().unwrap());
            let gid = u32::from_le_bytes(data[4..8].try_into().unwrap());
            let mode = u16::from_le_bytes(data[16..18].try_into().unwrap());
            let bytes = u64::from_le_bytes(data[48..56].try_into().unwrap());
            namespace.set(id, who, (uid, gid), mode, bytes, timestamp())?;
        }
        IPC_STAT => ctx.write(buffer, &namespace.stat(id, who)?)?,
        _ => return Err(Errno::EINVAL),
    }
    Ok(Rv::one(0))
}

fn transfer(
    ctx: &mut Ctx<'_>,
    namespace: Arc<Mutex<Namespace>>,
    number: u32,
    who: Caller,
    args: &[u64; 8],
) -> SysResult {
    let entered = ctx.thread.sysv_msg_wait.take();
    let id = args[0] as i32;
    let address = args[1];
    let length = args[2];
    let sending = number == nr::MSGSND || number == nr::MSGSND_NOCANCEL;
    let flags = args[if sending { 3 } else { 4 }] as i32;
    let mut operation = match entered.as_ref() {
        Some(wait) => {
            if crate::user::darwin::signal::sleep_interruption(ctx.proc, ctx.thread).is_some() {
                return Err(Errno::EINTR);
            }
            wait.operation
        }
        None if sending => Operation::Send {
            bytes: length,
            ticket: None,
        },
        None => Operation::Receive {
            selector: args[3] as i64,
        },
    };

    // The lock must drop before an entered sender releases its reservation.
    let mut queues = namespace.lock().unwrap();
    if entered.is_some() {
        queues.exists(id).map_err(|_| Errno::EIDRM)?;
    } else {
        queues.access(id, who, if sending { 0o200 } else { 0o400 })?;
    }
    match operation {
        Operation::Send { bytes, ticket } => {
            if queues.send_ready(id, bytes, ticket)? {
                let kind = ctx.read_u64(address)? as i64;
                if kind < 1 {
                    return Err(Errno::EINVAL);
                }
                let data = if bytes == 0 {
                    Vec::new()
                } else {
                    ctx.read(address.checked_add(8).ok_or(Errno::EFAULT)?, bytes as usize)?
                };
                queues.push(id, Message { kind, data }, who, timestamp())?;
                return Ok(Rv::one(0));
            }
            if flags & IPC_NOWAIT != 0 {
                return Err(Errno::EAGAIN);
            }
            if ticket.is_none() {
                operation = Operation::Send {
                    bytes,
                    ticket: Some(queues.wait_sender(id)?),
                };
            }
        }
        Operation::Receive { selector } => {
            if let Some(message) = queues.pop(
                id,
                selector,
                length,
                flags & MSG_NOERROR != 0,
                who,
                timestamp(),
            )? {
                // XNU consumes the message before copying to the recipient.
                ctx.write_u64(address, message.kind as u64)?;
                if !message.data.is_empty() {
                    ctx.write(address.checked_add(8).ok_or(Errno::EFAULT)?, &message.data)?;
                }
                return Ok(Rv::one(message.data.len() as u64));
            }
            if flags & IPC_NOWAIT != 0 {
                return Err(Errno::ENOMSG);
            }
        }
    }

    drop(queues);
    let wait = entered.unwrap_or_else(|| PendingWait {
        namespace,
        id,
        operation,
    });
    let result = sleep_no_restart(ctx, Wait::until(None));
    if ctx.thread.wait.is_some() {
        ctx.thread.sysv_msg_wait = Some(wait);
    }
    result
}

pub(super) fn call(ctx: &mut Ctx<'_>, number: u32, args: &[u64; 8]) -> SysResult {
    let namespace = ctx
        .proc
        .family
        .as_ref()
        .ok_or(Errno::EPERM)?
        .message_queues();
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
        nr::MSGGET => {
            let id =
                namespace
                    .lock()
                    .unwrap()
                    .get(args[0] as i32, args[1] as i32, who, timestamp())?;
            Ok(Rv::one(id as u64))
        }
        nr::MSGCTL => control(
            ctx,
            &mut namespace.lock().unwrap(),
            who,
            args[0] as i32,
            args[1] as i32,
            args[2],
        ),
        _ => transfer(ctx, namespace, number, who, args),
    }
}
