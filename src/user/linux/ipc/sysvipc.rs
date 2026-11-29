//! The Linux IPC namespace's procfs sequence files (`ipc/util.c`).

use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

use super::super::abi::errno::Errno;
use super::super::abi::errno_table::EIO;
use super::{ClosedTables, Namespace, Storage};

#[derive(Clone, Copy, Debug)]
enum Kind {
    Message,
    Semaphore,
    SharedMemory,
}

/// A read-only view pinned to the namespace of the process that opened it.
#[derive(Clone, Debug)]
pub struct SysvipcFile {
    tables: Arc<ClosedTables>,
    kind: Kind,
    sequence: Arc<Mutex<Sequence>>,
}

#[derive(Debug, Default)]
struct Sequence {
    next: u64,
    bytes: Vec<u8>,
}

impl Namespace {
    pub(in crate::user::linux) fn sysvipc(&self, name: &str) -> Option<SysvipcFile> {
        let Storage::Closed(tables) = &self.0 else {
            return None;
        };
        let kind = match name {
            "msg" => Kind::Message,
            "sem" => Kind::Semaphore,
            "shm" => Kind::SharedMemory,
            _ => return None,
        };
        Some(SysvipcFile {
            tables: Arc::clone(tables),
            kind,
            sequence: Default::default(),
        })
    }
}

impl SysvipcFile {
    pub(in crate::user::linux) fn read_at(
        &self,
        buf: &mut [u8],
        offset: u64,
    ) -> Result<usize, Errno> {
        if buf.is_empty() {
            return Ok(0);
        }
        let mut seq = self.sequence.lock().map_err(|_| Errno(EIO))?;
        // seq_read_iter starts at the header on the first read and on
        // rewind, and traverses again when a positional read moves the cursor.
        if offset == 0 || seq.next != offset {
            seq.bytes = match self.kind {
                Kind::Message => messages(&self.tables)?,
                Kind::Semaphore => semaphores(&self.tables)?,
                Kind::SharedMemory => shared_memory(&self.tables)?,
            };
        }
        let start = offset.min(seq.bytes.len() as u64) as usize;
        let length = buf.len().min(seq.bytes.len() - start);
        buf[..length].copy_from_slice(&seq.bytes[start..start + length]);
        seq.next = offset + length as u64;
        Ok(length)
    }
}

fn messages(tables: &ClosedTables) -> Result<Vec<u8>, Errno> {
    let table = tables.messages.lock().map_err(|_| Errno(EIO))?;
    let mut rows: Vec<_> = table.queues.iter().collect();
    rows.sort_unstable_by_key(|queue| queue.idx);
    let mut text = String::from(concat!(
        "       key      msqid perms      cbytes       qnum lspid lrpid",
        "   uid   gid  cuid  cgid      stime      rtime      ctime\n",
    ));
    for queue in rows {
        let ds = queue.ds();
        let p = ds.perm;
        writeln!(
            text,
            "{:10} {:10}  {:4o}  {:10} {:10} {:5} {:5} {:5} {:5} {:5} {:5} {:10} {:10} {:10}",
            p.key,
            queue.id(),
            p.mode,
            ds.cbytes,
            ds.qnum,
            ds.lspid,
            ds.lrpid,
            p.uid,
            p.gid,
            p.cuid,
            p.cgid,
            ds.stime,
            ds.rtime,
            ds.ctime,
        )
        .unwrap();
    }
    Ok(text.into_bytes())
}

fn semaphores(tables: &ClosedTables) -> Result<Vec<u8>, Errno> {
    let table = tables.semaphores.lock().map_err(|_| Errno(EIO))?;
    let mut rows: Vec<_> = table.sets.iter().collect();
    rows.sort_unstable_by_key(|set| set.idx);
    let mut text = String::from(concat!(
        "       key      semid perms      nsems",
        "   uid   gid  cuid  cgid      otime      ctime\n",
    ));
    for set in rows {
        let ds = set.ds();
        let p = ds.perm;
        writeln!(
            text,
            "{:10} {:10}  {:4o} {:10} {:5} {:5} {:5} {:5} {:10} {:10}",
            p.key,
            set.id(),
            p.mode,
            ds.nsems,
            p.uid,
            p.gid,
            p.cuid,
            p.cgid,
            ds.otime,
            ds.ctime,
        )
        .unwrap();
    }
    Ok(text.into_bytes())
}

fn shared_memory(tables: &ClosedTables) -> Result<Vec<u8>, Errno> {
    let table = tables.shared_memory.lock().map_err(|_| Errno(EIO))?;
    let mut rows: Vec<_> = table.segs.iter().collect();
    rows.sort_unstable_by_key(|segment| segment.idx);
    // The proc column width is that of the virtual kernel, including for
    // a compatibility task. Segment size, residency and swap are in bytes.
    let mut text = String::from(concat!(
        "       key      shmid perms                  size  cpid  lpid nattch",
        "   uid   gid  cuid  cgid      atime      dtime      ctime",
        "                   rss                  swap\n",
    ));
    for segment in rows {
        let ds = segment.ds();
        let p = ds.perm;
        let rss = segment.closed_resident_bytes();
        writeln!(
            text,
            "{:10} {:10}  {:4o} {:21} {:5} {:5}  {:5} {:5} {:5} {:5} {:5} {:10} {:10} {:10} {:21} {:21}",
            p.key, segment.id(), p.mode, ds.segsz, ds.cpid, ds.lpid, ds.nattch, p.uid,
            p.gid, p.cuid, p.cgid, ds.atime, ds.dtime, ds.ctime, rss, 0,
        )
        .unwrap();
    }
    Ok(text.into_bytes())
}
