//! XNU's LP64 System V IPC inspection protocol. The command is passed as
//! the sysctl's new value. It names a separate guest buffer for the record;
//! iteration returns the updated command through the ordinary old value.

use super::{Req, bytes, tree::Row};
use crate::user::darwin::abi::Errno;
use crate::user::darwin::syscall::Ctx;
use crate::user::darwin::syscall::bsd::{msg, sysv_sem, sysv_shm};

const COMMAND_BYTES: usize = 24;
const MAGIC: i32 = 1;
const SHM: i32 = 100;
const SEM: i32 = 101;
const MSG: i32 = 102;

const fn command_row(
    id: i32,
    name: &'static str,
    oid: &'static [i32],
    fmt: &'static str,
    descr: &'static str,
) -> (i32, Row) {
    (
        id,
        Row {
            oid,
            name,
            kind: 0xd0e0_0000,
            fmt,
            descr,
        },
    )
}

const COMMANDS: [(i32, Row); 3] = [
    command_row(
        SHM,
        "kern.sysv.ipcs.shm",
        &[1, 42, 100, SHM],
        "S,IPCS_shm_command",
        "ipcs shm command interface",
    ),
    command_row(
        SEM,
        "kern.sysv.ipcs.sem",
        &[1, 42, 100, SEM],
        "S,IPCS_sem_command",
        "ipcs sem command interface",
    ),
    command_row(
        MSG,
        "kern.sysv.ipcs.msg",
        &[1, 42, 100, MSG],
        "S,IPCS_msg_command",
        "ipcs msg command interface",
    ),
];

const NODES: [Row; 2] = [
    Row {
        oid: &[1, 42],
        name: "kern.sysv",
        kind: 0xd0e0_0001,
        fmt: "N",
        descr: "SYSV",
    },
    Row {
        oid: &[1, 42, 100],
        name: "kern.sysv.ipcs",
        kind: 0xd0e0_0001,
        fmt: "N",
        descr: "SYSVIPCS",
    },
];

pub(super) fn rows() -> impl Iterator<Item = &'static Row> {
    NODES.iter().chain(COMMANDS.iter().map(|(_, row)| row))
}

pub(super) fn lookup(oid: &[i32]) -> Option<Result<i32, Errno>> {
    let (id, row) = COMMANDS.iter().find(|(_, row)| oid.starts_with(row.oid))?;
    Some(if oid == row.oid {
        Ok(*id)
    } else {
        Err(Errno::EISDIR)
    })
}

struct Command {
    raw: [u8; COMMAND_BYTES],
    op: i32,
    cursor: i32,
    len: i32,
    data: u64,
}

impl Command {
    fn read(ctx: &Ctx<'_>, req: &Req) -> Result<Self, Errno> {
        if req.newptr == 0 || req.newlen < COMMAND_BYTES as u64 {
            return Err(Errno::EINVAL);
        }
        let mut raw = [0; COMMAND_BYTES];
        ctx.read_into(req.newptr, &mut raw)?;
        let field = |start| i32::from_le_bytes(raw[start..start + 4].try_into().unwrap());
        if field(0) != MAGIC {
            return Err(Errno::EINVAL);
        }
        Ok(Self {
            raw,
            op: field(4),
            cursor: field(8),
            len: field(12),
            data: u64::from_le_bytes(raw[16..].try_into().unwrap()),
        })
    }

    fn configuration(&self, ctx: &Ctx<'_>, scope: i32, data: &[u8]) -> Result<(), Errno> {
        if self.len != data.len() as i32 {
            return Err(if scope == SHM && self.cursor != 0 {
                Errno::ENOMEM
            } else {
                Errno::ERANGE
            });
        }
        if scope != SHM && self.cursor != 0 {
            return Err(Errno::EINVAL);
        }
        ctx.write(self.data, data)
    }

    fn iterate<const N: usize>(
        mut self,
        ctx: &Ctx<'_>,
        req: &mut Req,
        capacity: i32,
        next: impl FnOnce(usize) -> Option<(usize, [u8; N])>,
    ) -> Result<(), Errno> {
        if !(0..capacity).contains(&self.cursor) {
            return Err(Errno::ERANGE);
        }
        if self.len != N as i32 {
            return Err(Errno::EINVAL);
        }
        let (slot, record) = next(self.cursor as usize).ok_or(Errno::ENOENT)?;
        ctx.write(self.data, &record)?;
        let cursor = slot as i32 + 1;
        self.raw[8..12].copy_from_slice(&cursor.to_le_bytes());
        req.out(ctx, &self.raw)
    }
}

pub(super) fn handle(ctx: &Ctx<'_>, req: &mut Req, scope: i32) -> Result<(), Errno> {
    let command = Command::read(ctx, req)?;
    let family = ctx.proc.family.as_ref().ok_or(Errno::EPERM)?;
    match (scope, command.op) {
        (SHM, 0x001) => command.configuration(
            ctx,
            scope,
            sysv_shm::Namespace::IPCS_LIMITS
                .map(u64::to_le_bytes)
                .as_flattened(),
        ),
        (SHM, 0x002) => command.iterate::<{ sysv_shm::STAT_BYTES }>(
            ctx,
            req,
            sysv_shm::Namespace::IPCS_LIMITS[2] as i32,
            |start| family.sysv_segments().lock().unwrap().next_stat(start),
        ),
        (SEM, 0x010) => {
            let config = family
                .sysv_semaphores()
                .lock()
                .unwrap()
                .ipcs_configuration();
            command.configuration(ctx, scope, &bytes(&config))
        }
        (SEM, 0x020) => {
            let semaphores = family.sysv_semaphores();
            let namespace = semaphores.lock().unwrap();
            let capacity = namespace.ipcs_configuration()[1];
            command.iterate::<{ sysv_sem::STAT_BYTES }>(ctx, req, capacity, move |start| {
                namespace.next_stat(start)
            })
        }
        (MSG, 0x100) => command.configuration(ctx, scope, &bytes(&msg::Namespace::IPCS_LIMITS)),
        (MSG, 0x200) => command.iterate::<{ msg::STAT_BYTES }>(
            ctx,
            req,
            msg::Namespace::IPCS_LIMITS[1],
            |start| family.message_queues().lock().unwrap().next_stat(start),
        ),
        _ => Err(Errno::EINVAL),
    }
}
