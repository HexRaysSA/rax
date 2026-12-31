//! Bulk attribute records for directories in the closed Darwin filesystem, and
//! of a Linux host.
use super::{
    Ctx, END_OF_DIRECTORY, EmbeddedFile, Errno, FileKind, Rv, SysResult, read_descriptor_slots,
};
use crate::abi::types::Stat;
use crate::fd::DescriptorDirectoryBulk;
use crate::filesystem::ClosedVolume;
use crate::syscall::bsd::path::attributes::{self, FSOPT_ATTR_CMN_EXTENDED};
use crate::syscall::bsd::path::embedded::{check_search, describe_descriptor, entry_stat};

const RETURNED: u32 = 0x8000_0000;
const NAME: u32 = 0x0000_0001;
const DEVID: u32 = 0x0000_0002;
const OBJTYPE: u32 = 0x0000_0008;
const CRTIME: u32 = 0x0000_0200;
const MODTIME: u32 = 0x0000_0400;
const CHGTIME: u32 = 0x0000_0800;
const ACCTIME: u32 = 0x0000_1000;
const OWNERID: u32 = 0x0000_8000;
const GRPID: u32 = 0x0001_0000;
const ACCESSMASK: u32 = 0x0002_0000;
const FLAGS: u32 = 0x0004_0000;
const FILEID: u32 = 0x0200_0000;
const COMMON: u32 = RETURNED
    | NAME
    | DEVID
    | OBJTYPE
    | CRTIME
    | MODTIME
    | CHGTIME
    | ACCTIME
    | OWNERID
    | GRPID
    | ACCESSMASK
    | FLAGS
    | FILEID;

const LINKCOUNT: u32 = 0x01;
const ALLOCSIZE: u32 = 0x04;
const IOBLOCKSIZE: u32 = 0x08;
const DEVTYPE: u32 = 0x20;
const DATALENGTH: u32 = 0x200;
const FILE: u32 = LINKCOUNT | ALLOCSIZE | IOBLOCKSIZE | DEVTYPE | DATALENGTH;

const PACK_INVAL_ATTRS: u64 = 0x08;
const MAX_BUFFER: u64 = 16 << 20;

struct Request {
    common: u32,
    file: u32,
}

enum SuppliedRequest {
    Basic(Request),
    Extended(attributes::Request),
}

impl Request {
    fn read(ctx: &Ctx<'_>, attrlist: u64, options: u64) -> Result<Self, Errno> {
        let data = ctx.read(attrlist, 24)?;
        let word = |start: usize| {
            u32::from_le_bytes(data[start..start + 4].try_into().expect("attrlist field"))
        };
        let common = word(4);
        let file = word(16);
        if u16::from_le_bytes(data[..2].try_into().expect("attrlist bitmap count")) != 5
            || common & (RETURNED | NAME) != (RETURNED | NAME)
            || common & !COMMON != 0
            || file & !FILE != 0
            || word(8) != 0
            || word(12) != 0
            || word(20) != 0
            || options & !PACK_INVAL_ATTRS != 0
        {
            return Err(Errno::EINVAL);
        }
        Ok(Self { common, file })
    }

    fn append_record(&self, out: &mut Vec<u8>, name: impl AsRef<[u8]>, stat: Stat) {
        let object_type = stat.vnode_type();
        // Native directory records omit the file group even with
        // FSOPT_PACK_INVAL_ATTRS.
        let file = if object_type == 2 { 0 } else { self.file };
        let start = self.pack_record(out, name, stat, object_type, file);
        Self::finish_record(out, start, usize::MAX);
    }

    fn pack_record(
        &self,
        out: &mut Vec<u8>,
        name: impl AsRef<[u8]>,
        stat: Stat,
        object_type: u32,
        file: u32,
    ) -> usize {
        let name = name.as_ref();
        let start = out.len();
        out.extend_from_slice(&0u32.to_le_bytes()); // Overall record length.
        for mask in [self.common, 0, 0, file, 0] {
            out.extend_from_slice(&mask.to_le_bytes());
        }
        let reference = out.len();
        out.extend_from_slice(&[0; 8]); // Name offset and terminated byte length.
        for (bit, bytes) in [
            (DEVID, stat.dev.to_le_bytes().as_slice()),
            (OBJTYPE, object_type.to_le_bytes().as_slice()),
            (CRTIME, stat.birthtime.bytes().as_slice()),
            (MODTIME, stat.mtime.bytes().as_slice()),
            (CHGTIME, stat.ctime.bytes().as_slice()),
            (ACCTIME, stat.atime.bytes().as_slice()),
            (OWNERID, stat.uid.to_le_bytes().as_slice()),
            (GRPID, stat.gid.to_le_bytes().as_slice()),
            (ACCESSMASK, u32::from(stat.mode).to_le_bytes().as_slice()),
            (FLAGS, stat.flags.to_le_bytes().as_slice()),
            (FILEID, stat.ino.to_le_bytes().as_slice()),
        ] {
            if self.common & bit != 0 {
                out.extend_from_slice(bytes);
            }
        }
        for (bit, bytes) in [
            (LINKCOUNT, u32::from(stat.nlink).to_le_bytes().as_slice()),
            (
                ALLOCSIZE,
                stat.blocks.saturating_mul(512).to_le_bytes().as_slice(),
            ),
            (IOBLOCKSIZE, stat.blksize.to_le_bytes().as_slice()),
            (DEVTYPE, stat.rdev.to_le_bytes().as_slice()),
            (DATALENGTH, stat.size.to_le_bytes().as_slice()),
        ] {
            if file & bit != 0 {
                out.extend_from_slice(bytes);
            }
        }
        let offset = (out.len() - reference) as u32;
        let name_len = (name.len() + 1) as u32;
        out[reference..reference + 4].copy_from_slice(&offset.to_le_bytes());
        out[reference + 4..reference + 8].copy_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(name);
        out.resize((out.len() + 1).next_multiple_of(4), 0);
        start
    }

    fn finish_record(out: &mut Vec<u8>, start: usize, limit: usize) {
        let padded = out.len().next_multiple_of(8);
        if padded <= limit {
            out.resize(padded, 0);
        }
        let length = (out.len() - start) as u32;
        out[start..start + 4].copy_from_slice(&length.to_le_bytes());
    }
}

pub(in crate::syscall::bsd) fn getattrlistbulk(
    ctx: &Ctx<'_>,
    fd: i32,
    attrlist: u64,
    buffer: u64,
    size: u64,
    options: u64,
) -> SysResult {
    let file = ctx.proc.fds.file(fd);
    if size == 0 {
        return Err(
            if file.as_ref().is_ok_and(|file| {
                matches!(
                    file.kind,
                    FileKind::Embedded(EmbeddedFile::Supplied {
                        descriptor_bulk: Some(_),
                        ..
                    })
                )
            }) {
                Errno::ERANGE
            } else {
                Errno::EINVAL
            },
        );
    }
    let file = file?;
    let FileKind::Embedded(data) = &file.kind else {
        return Err(Errno::EBADF);
    };
    if data.search_only() {
        return Err(Errno::EBADF);
    }
    let EmbeddedFile::Supplied {
        entry,
        cursor,
        descriptor_bulk,
        ..
    } = data
    else {
        return Err(Errno::ENOTDIR);
    };
    check_search(ctx, entry)?;
    let limit = size.min(MAX_BUFFER) as usize;
    if let Some(bulk) = descriptor_bulk {
        let request = Request::read(ctx, attrlist, options)?;
        let mut cursor = cursor.lock().map_err(|_| Errno::EIO)?;
        let mut bulk = bulk.lock().map_err(|_| Errno::EIO)?;
        return descriptor_bulk_records(ctx, &request, buffer, limit, &mut cursor, &mut bulk);
    }
    let request = if options & FSOPT_ATTR_CMN_EXTENDED != 0 {
        SuppliedRequest::Extended(attributes::Request::read_bulk(ctx, attrlist, options)?)
    } else {
        SuppliedRequest::Basic(Request::read(ctx, attrlist, options)?)
    };
    let current_path = entry.workspace_path()?;
    let path = current_path
        .as_deref()
        .map(str::as_bytes)
        .or(file.path.as_deref())
        .ok_or(Errno::EIO)?;
    let path = std::str::from_utf8(path).map_err(|_| Errno::EIO)?;
    let files = ctx.proc.vfs.files().ok_or(Errno::EIO)?;
    let mut cursor = cursor.lock().map_err(|_| Errno::EIO)?;
    if *cursor == END_OF_DIRECTORY {
        return Ok(Rv::one(0));
    }
    let entries = files.directory_entries(path, entry)?;
    // The shared directory index includes '.' and '..', which bulk reads omit.
    let first = usize::try_from(*cursor).unwrap_or(usize::MAX).max(2);
    let mut next = first;
    let mut output = Vec::new();
    for (name, child) in entries.iter().skip(first) {
        let start = output.len();
        let child_path = format!("{}/{name}", path.trim_end_matches('/'));
        let stat = entry_stat(&child_path, child.clone())?;
        match &request {
            SuppliedRequest::Basic(request) => request.append_record(&mut output, name, stat),
            SuppliedRequest::Extended(request) => {
                let raw_path = child_path.as_bytes();
                let volume = ClosedVolume::for_entry(Some(raw_path), Some(child));
                output.extend(attributes::pack(
                    request,
                    raw_path,
                    stat,
                    volume,
                    child_path == volume.mountpoint(files),
                    attributes::ForkSizes::default(),
                ));
                Request::finish_record(&mut output, start, limit);
            }
        }
        if output.len() > limit {
            output.truncate(start);
            if output.is_empty() {
                return Err(Errno::ERANGE);
            }
            break;
        }
        next += 1;
    }
    ctx.write(buffer, &output)?;
    *cursor = if next >= entries.len() {
        END_OF_DIRECTORY
    } else {
        next as u64
    };
    Ok(Rv::one((next - first) as u64))
}

/// `getattrlistbulk` for a host directory: records from the descriptor's
/// position on, which moves past the entries that fit.
#[cfg(target_os = "linux")]
pub(in crate::syscall::bsd) fn getattrlistbulk_host(
    ctx: &Ctx<'_>,
    fd: i32,
    attrlist: u64,
    buffer: u64,
    size: u64,
    options: u64,
) -> SysResult {
    use crate::host;
    let dir = ctx.proc.fds.file(fd)?.host_fd().ok_or(Errno::EBADF)?;
    if size == 0 {
        return Err(Errno::EINVAL);
    }
    if Stat::from_host(&host::fstat(dir)?).vnode_type() != 2 {
        return Err(Errno::ENOTDIR);
    }
    let limit = size.min(MAX_BUFFER) as usize;
    let request = if options & FSOPT_ATTR_CMN_EXTENDED != 0 {
        SuppliedRequest::Extended(attributes::Request::read_bulk(ctx, attrlist, options)?)
    } else {
        SuppliedRequest::Basic(Request::read(ctx, attrlist, options)?)
    };
    let volume = host::linux::statfs(&ctx.proc.vfs, dir)?;
    let path = host::fd_path(dir).map(|path| ctx.proc.vfs.guest_path(&path));
    let (mut output, mut count) = (Vec::new(), 0);
    // A batch is read ahead of the entries that turn out to fit.
    // SAFETY: lseek takes no pointers.
    let rewind = |position| unsafe { libc::lseek(dir, position, libc::SEEK_SET) };
    'fill: loop {
        let (records, mut position) = host::linux::dirents(dir, 32 << 10)?;
        if records.is_empty() {
            break;
        }
        let mut rest = records.as_slice();
        while !rest.is_empty() {
            let (record, following) =
                rest.split_at(usize::from(u16::from_le_bytes([rest[16], rest[17]])));
            rest = following;
            let next = i64::from_le_bytes(record[8..16].try_into().expect("8 bytes"));
            let name = &record[21..21 + usize::from(u16::from_le_bytes([record[18], record[19]]))];
            if matches!(name, b"." | b"..") {
                position = next;
                continue;
            }
            let host_name = std::ffi::CString::new(name).map_err(|_| Errno::EIO)?;
            let stat = match host::fstatat(dir, &host_name, libc::AT_SYMLINK_NOFOLLOW) {
                Ok(stat) => Stat::from_host(&stat),
                // Removed since the directory was read.
                Err(Errno::ENOENT) => {
                    position = next;
                    continue;
                }
                Err(error) => {
                    rewind(position);
                    return Err(error);
                }
            };
            let start = output.len();
            match &request {
                SuppliedRequest::Basic(request) => request.append_record(&mut output, name, stat),
                SuppliedRequest::Extended(request) => {
                    let mut child = path.clone().ok_or(Errno::ENOENT)?;
                    if child.last() != Some(&b'/') {
                        child.push(b'/');
                    }
                    child.extend_from_slice(name);
                    output.extend(attributes::pack(
                        request,
                        &child,
                        stat,
                        &volume,
                        false,
                        attributes::ForkSizes::default(),
                    ));
                    Request::finish_record(&mut output, start, limit);
                }
            }
            if output.len() > limit {
                output.truncate(start);
                rewind(position);
                if count == 0 {
                    return Err(Errno::ERANGE);
                }
                break 'fill;
            }
            position = next;
            count += 1;
        }
    }
    ctx.write(buffer, &output)?;
    Ok(Rv::one(count))
}

fn descriptor_bulk_records(
    ctx: &Ctx<'_>,
    request: &Request,
    buffer: u64,
    limit: usize,
    cursor: &mut u64,
    bulk: &mut DescriptorDirectoryBulk,
) -> SysResult {
    const DIRENTRY_BUFFER: usize = 1048;
    const MIN_RECORD_HEADER: usize = 32;
    if *cursor == 0 {
        *bulk = DescriptorDirectoryBulk::default();
    }
    let mut record = Vec::new();
    let mut count = 0;
    let mut written = 0;
    while limit - written > MIN_RECORD_HEADER {
        if bulk.descriptors.is_empty() {
            if bulk.eof {
                break;
            }
            let (entries, offset) =
                read_descriptor_slots(&ctx.proc.fds, bulk.read_offset, DIRENTRY_BUFFER)?;
            if entries.is_empty() {
                bulk.eof = true;
                break;
            }
            bulk.descriptors = entries;
            bulk.read_offset = offset;
        }
        let fd = *bulk.descriptors.front().expect("refilled descriptor batch");
        let stat = match describe_descriptor(ctx, fd) {
            Ok(stat) => stat,
            Err(Errno::EBADF) => {
                bulk.descriptors.pop_front();
                continue;
            }
            Err(error) => return Err(error),
        };
        let name = fd.to_string();
        // The directory entry is a VNON vnode with the open file's metadata.
        record.clear();
        request.pack_record(&mut record, &name, stat, 0, request.file);
        if record.len() > limit - written {
            break;
        }
        Request::finish_record(&mut record, 0, limit - written);
        let copyout = buffer
            .checked_add(written as u64)
            .ok_or(Errno::EFAULT)
            .and_then(|address| ctx.write(address, &record));
        if let Err(error) = copyout {
            if count == 0 {
                return Err(error);
            }
            break;
        }
        bulk.descriptors.pop_front();
        written += record.len();
        count += 1;
    }
    if count == 0 {
        return if bulk.eof {
            Ok(Rv::one(0))
        } else {
            Err(Errno::ERANGE)
        };
    }
    *cursor = bulk.read_offset;
    Ok(Rv::one(count))
}
