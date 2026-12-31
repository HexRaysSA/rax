//! Single-object attribute records in the closed guest namespace, and of host
//! files on a Linux host.
use super::{Ctx, Errno, Rv, SysResult, embedded};
use crate::abi::types::Stat;
use crate::fd::FileKind;
use crate::filesystem::ClosedVolume;
use crate::host::{AT_SYMLINK_NOFOLLOW, AT_SYMLINK_NOFOLLOW_ANY};
use rax_user_core::supplied_fs::{Entry, Error};

const NAME: u32 = 0x0000_0001;
const DEVID: u32 = 0x0000_0002;
const FSID: u32 = 0x0000_0004;
const OBJTYPE: u32 = 0x0000_0008;
const OBJID: u32 = 0x0000_0020;
const CRTIME: u32 = 0x0000_0200;
const MODTIME: u32 = 0x0000_0400;
const CHGTIME: u32 = 0x0000_0800;
const ACCTIME: u32 = 0x0000_1000;
const OWNERID: u32 = 0x0000_8000;
const GRPID: u32 = 0x0001_0000;
const ACCESSMASK: u32 = 0x0002_0000;
const FLAGS: u32 = 0x0004_0000;
const GEN_COUNT: u32 = 0x0008_0000;
const DOCUMENT_ID: u32 = 0x0010_0000;
const FILEID: u32 = 0x0200_0000;
const FULLPATH: u32 = 0x0800_0000;
const ADDEDTIME: u32 = 0x1000_0000;
const ERROR: u32 = 0x2000_0000;
const DATA_PROTECT_FLAGS: u32 = 0x4000_0000;
const RETURNED: u32 = 0x8000_0000;
const COMMON: u32 = NAME
    | DEVID
    | FSID
    | OBJTYPE
    | OBJID
    | CRTIME
    | MODTIME
    | CHGTIME
    | ACCTIME
    | OWNERID
    | GRPID
    | ACCESSMASK
    | FLAGS
    | FILEID
    | FULLPATH
    | RETURNED;
const COMMON_UNAVAILABLE: u32 = GEN_COUNT | DOCUMENT_ID | ADDEDTIME | DATA_PROTECT_FLAGS;

const VOL_MOUNTFLAGS: u32 = 0x0000_4000;
const VOL_CAPABILITIES: u32 = 0x0002_0000;
const VOL_ATTRIBUTES: u32 = 0x4000_0000;
const VOL_INFO: u32 = 0x8000_0000;
const LINKCOUNT: u32 = 0x0000_0001;
const DATALENGTH: u32 = 0x0000_0200;
const DATAALLOCSIZE: u32 = 0x0000_0400;
const RSRCLENGTH: u32 = 0x0000_1000;
const RSRCALLOCSIZE: u32 = 0x0000_2000;
const FORK_SIZES: u32 = DATALENGTH | DATAALLOCSIZE | RSRCLENGTH | RSRCALLOCSIZE;
const DIR_MOUNTSTATUS: u32 = 0x0000_0004;
const REALDEVID: u32 = 0x0000_0040;
const EXT_FLAGS: u32 = 0x0000_0200;

const FSOPT_NOFOLLOW: u64 = 0x0001;
const FSOPT_REPORT_FULLSIZE: u64 = 0x0004;
const FSOPT_PACK_INVAL_ATTRS: u64 = 0x0008;
pub(in crate::syscall::bsd) const FSOPT_ATTR_CMN_EXTENDED: u64 = 0x0020;
const FSOPT_NOFOLLOW_ANY: u64 = 0x0800;

pub(in crate::syscall::bsd) struct Request {
    common: u32,
    volume: u32,
    dir: u32,
    file: u32,
    extended: u32,
    pack_invalid: bool,
}

impl Request {
    pub(in crate::syscall::bsd) fn read_bulk(
        ctx: &Ctx<'_>,
        addr: u64,
        options: u64,
    ) -> Result<Self, Errno> {
        if options & !(FSOPT_ATTR_CMN_EXTENDED | FSOPT_PACK_INVAL_ATTRS) != 0 {
            return Err(Errno::EINVAL);
        }
        let request = Self::read(&ctx.read(addr, 24)?, options)?;
        if request.volume != 0 || request.common & (RETURNED | NAME) != (RETURNED | NAME) {
            return Err(Errno::EINVAL);
        }
        // Bulk results follow separate vnode-attr support rules.
        if request.file & FORK_SIZES != 0 {
            return Err(Errno::ENOTSUP);
        }
        Ok(request)
    }

    fn read(data: &[u8], options: u64) -> Result<Self, Errno> {
        let word = |offset| {
            u32::from_le_bytes(data[offset..offset + 4].try_into().expect("attribute word"))
        };
        let count = u16::from_le_bytes(data[..2].try_into().expect("attrlist count"));
        let common = word(4);
        let volume = word(8);
        let dir = word(12);
        let file = word(16);
        let extended = word(20);
        let pack_invalid = options & FSOPT_PACK_INVAL_ATTRS != 0;
        let has_extended = options & FSOPT_ATTR_CMN_EXTENDED != 0;
        if count != 5
            || pack_invalid && common & RETURNED == 0
            || !has_extended && (extended != 0 || common & (GEN_COUNT | DOCUMENT_ID) != 0)
        {
            return Err(Errno::EINVAL);
        }
        if options
            & !(FSOPT_NOFOLLOW
                | FSOPT_REPORT_FULLSIZE
                | FSOPT_PACK_INVAL_ATTRS
                | FSOPT_ATTR_CMN_EXTENDED
                | FSOPT_NOFOLLOW_ANY)
            != 0
            || common & !(COMMON | COMMON_UNAVAILABLE | ERROR) != 0
            || dir & !(LINKCOUNT | DIR_MOUNTSTATUS) != 0
            || file & !(LINKCOUNT | FORK_SIZES) != 0
            || extended & !(REALDEVID | EXT_FLAGS) != 0
            || common & RETURNED == 0
                && (common & COMMON_UNAVAILABLE != 0 || extended & EXT_FLAGS != 0)
            || volume != 0
                && (volume & !(VOL_INFO | VOL_MOUNTFLAGS | VOL_CAPABILITIES | VOL_ATTRIBUTES) != 0
                    || common & !RETURNED != 0
                    || dir != 0
                    || file != 0
                    || extended != 0)
        {
            return Err(Errno::ENOTSUP);
        }
        Ok(Self {
            common,
            volume,
            dir,
            file,
            extended,
            pack_invalid,
        })
    }
}

pub(in crate::syscall::bsd) fn get(
    ctx: &Ctx<'_>,
    dirfd: i32,
    path: Option<u64>,
    attrlist: u64,
    buffer: u64,
    size: u64,
    options: u64,
) -> SysResult {
    let request = Request::read(&ctx.read(attrlist, 24)?, options)?;

    let (path, stat, volume, forks) = if let Some(addr) = path {
        let mut flags = 0;
        if options & FSOPT_NOFOLLOW != 0 {
            flags |= AT_SYMLINK_NOFOLLOW;
        }
        if options & FSOPT_NOFOLLOW_ANY != 0 {
            flags |= AT_SYMLINK_NOFOLLOW_ANY;
        }
        let (resolved, entry) = embedded::lookup(ctx, dirfd, addr, embedded::link_policy(flags))?;
        let volume = ClosedVolume::for_entry(Some(resolved.as_bytes()), Some(&entry));
        let stat = embedded::entry_stat(&resolved, entry.clone())?;
        let forks = ForkSizes::read(request.file, stat, Some(&entry))?;
        (Some(resolved.into_bytes()), stat, volume, forks)
    } else {
        let file = ctx.proc.fds.file(dirfd)?;
        let FileKind::Embedded(object) = &file.kind else {
            return Err(Errno::EBADF);
        };
        let entry = object.entry();
        let path = match entry {
            Some(entry) => entry.workspace_path()?.map(String::into_bytes),
            None => None,
        }
        .or_else(|| file.path.clone());
        let volume = ClosedVolume::for_entry(path.as_deref(), entry);
        let stat = object.stat_at_path(path.as_deref())?;
        let forks = ForkSizes::read(
            request.file,
            stat,
            entry.filter(|_| object.resource().is_none()),
        )?;
        (path, stat, volume, forks)
    };

    if size < 4 {
        return Err(Errno::ERANGE);
    }
    if request.common & (NAME | FULLPATH) != 0 && path.is_none() {
        return Err(Errno::ENOTSUP);
    }
    let files = ctx.proc.vfs.files().ok_or(Errno::ENOTSUP)?;
    let path = path.as_deref().unwrap_or_default();
    let record = pack(
        &request,
        path,
        stat,
        volume,
        path == volume.mountpoint(files).as_bytes(),
        forks,
    );
    // The installed APFS attribute calls report the full record length and
    // copy only the bytes that fit in the caller's buffer.
    let copied = size.min(record.len() as u64) as usize;
    ctx.write(buffer, &record[..copied])?;
    Ok(Rv::one(0))
}

/// What a record says about the object's volume.
#[derive(Clone, Copy)]
pub(in crate::syscall::bsd) struct Volume {
    fsid: [i32; 2],
    mount_flags: u32,
}

impl From<ClosedVolume> for Volume {
    fn from(volume: ClosedVolume) -> Self {
        Self {
            fsid: volume.fsid(),
            mount_flags: volume.mount_flags(),
        }
    }
}

#[cfg(target_os = "linux")]
impl From<&crate::abi::types::Statfs> for Volume {
    fn from(volume: &crate::abi::types::Statfs) -> Self {
        Self {
            fsid: volume.fsid,
            mount_flags: volume.flags,
        }
    }
}

/// The record for an attribute list `data` that asks for the sizes of a
/// volume and nothing else.
#[cfg(target_os = "linux")]
fn volume_space(data: &[u8], volume: &crate::abi::types::Statfs) -> Option<Vec<u8>> {
    let word = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().expect("4 bytes"));
    let sizes = [
        (0x04, volume.blocks),                                   // ATTR_VOL_SIZE
        (0x08, volume.bfree),                                    // ATTR_VOL_SPACEFREE
        (0x10, volume.bavail),                                   // ATTR_VOL_SPACEAVAIL
        (0x80_0000, volume.blocks.saturating_sub(volume.bfree)), // ATTR_VOL_SPACEUSED
    ];
    let known = sizes.iter().fold(VOL_INFO, |known, (bit, _)| known | bit);
    let wanted = word(8);
    if data[..2] != 5u16.to_le_bytes()
        || [4, 12, 16, 20].iter().any(|&at| word(at) != 0)
        || wanted & VOL_INFO == 0
        || wanted & !known != 0
    {
        return None;
    }
    let mut record = vec![0; 4];
    for (bit, blocks) in sizes {
        if wanted & bit != 0 {
            record.extend_from_slice(&(blocks * u64::from(volume.bsize)).to_le_bytes());
        }
    }
    Some(finish(record))
}

/// `getattrlistat` for a host file: `path` relative to `dirfd`, or the file
/// open at `dirfd`.
#[cfg(target_os = "linux")]
pub(in crate::syscall::bsd) fn get_host(
    ctx: &Ctx<'_>,
    dirfd: i32,
    path: Option<u64>,
    attrlist: u64,
    buffer: u64,
    size: u64,
    options: u64,
) -> SysResult {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    let attributes = ctx.read(attrlist, 24)?;
    let opened;
    let fd = if let Some(addr) = path {
        let (_, path) = super::guest_path(ctx, addr)?;
        let dir = crate::host::dirfd(&ctx.proc.fds, dirfd)?;
        let nofollow = if options & (FSOPT_NOFOLLOW | FSOPT_NOFOLLOW_ANY) != 0 {
            libc::O_NOFOLLOW
        } else {
            0
        };
        let flags = libc::O_PATH | libc::O_CLOEXEC | nofollow;
        // SAFETY: `path` is NUL-terminated; O_PATH opens without access rights.
        let fd = crate::host::check(unsafe { libc::openat(dir, path.as_ptr(), flags) })?;
        // SAFETY: `fd` is new and has no other owner.
        opened = unsafe { OwnedFd::from_raw_fd(fd) };
        opened.as_raw_fd()
    } else {
        ctx.proc.fds.file(dirfd)?.host_fd().ok_or(Errno::EBADF)?
    };
    let stat = Stat::from_host(&crate::host::fstat(fd)?);
    let volume = crate::host::linux::statfs(&ctx.proc.vfs, fd)?;
    if size < 4 {
        return Err(Errno::ERANGE);
    }
    let record = if let Some(record) = volume_space(&attributes, &volume) {
        record
    } else {
        let request = Request::read(&attributes, options)?;
        let path = crate::host::fd_path(fd).map(|path| ctx.proc.vfs.guest_path(&path));
        if request.common & (NAME | FULLPATH) != 0 && path.is_none() {
            return Err(Errno::ENOTSUP);
        }
        let path = path.unwrap_or_default();
        let forks = ForkSizes::read(request.file, stat, None)?;
        let mountpoint = path == volume.mntonname;
        pack(&request, &path, stat, &volume, mountpoint, forks)
    };
    let copied = size.min(record.len() as u64) as usize;
    ctx.write(buffer, &record[..copied])?;
    Ok(Rv::one(0))
}

pub(in crate::syscall::bsd) fn pack(
    request: &Request,
    path: &[u8],
    stat: Stat,
    volume: impl Into<Volume>,
    mountpoint: bool,
    forks: ForkSizes,
) -> Vec<u8> {
    let Volume { fsid, mount_flags } = volume.into();
    let requested = request.common;
    let report_mask = requested & RETURNED != 0;
    let pack_error = requested & ERROR != 0 && (!report_mask || request.pack_invalid);
    let common = (requested & COMMON) | if pack_error { ERROR } else { 0 };
    let dir = if stat.vnode_type() == 2 {
        request.dir
    } else {
        0
    };
    let file = if stat.vnode_type() == 2 {
        0
    } else {
        request.file
    };
    let mut record = vec![0; 4];
    if report_mask {
        for mask in [
            common,
            request.volume & !VOL_INFO,
            dir,
            file,
            request.extended & REALDEVID,
        ] {
            record.extend_from_slice(&mask.to_le_bytes());
        }
    }
    if request.volume != 0 {
        // The virtual volumes preserve case and support attribute queries.
        const CASE_SENSITIVE: u32 = 0x100;
        const CASE_PRESERVING: u32 = 0x200;
        const ATTRLIST: u32 = 0x2;
        if request.volume & VOL_MOUNTFLAGS != 0 {
            record.extend_from_slice(&mount_flags.to_le_bytes());
        }
        if request.volume & VOL_CAPABILITIES != 0 {
            let supported = [CASE_SENSITIVE | CASE_PRESERVING, ATTRLIST, 0, 0];
            for word in supported.into_iter().chain(supported) {
                record.extend_from_slice(&word.to_le_bytes());
            }
        }
        if request.volume & VOL_ATTRIBUTES != 0 {
            let supported = [
                COMMON | ERROR,
                VOL_INFO | VOL_MOUNTFLAGS | VOL_CAPABILITIES | VOL_ATTRIBUTES,
                LINKCOUNT | DIR_MOUNTSTATUS,
                LINKCOUNT | FORK_SIZES,
                REALDEVID,
            ];
            for word in supported.into_iter().chain(supported) {
                record.extend_from_slice(&word.to_le_bytes());
            }
        }
        return finish(record);
    }
    if pack_error {
        record.extend_from_slice(&[0; 4]);
    }
    let name_offset = record.len();
    if requested & NAME != 0 {
        record.extend_from_slice(&[0; 8]);
    }
    let mut fsid_bytes = [0; 8];
    fsid_bytes[..4].copy_from_slice(&fsid[0].to_le_bytes());
    fsid_bytes[4..].copy_from_slice(&fsid[1].to_le_bytes());
    let packed_common = if request.pack_invalid {
        requested
    } else {
        common
    };
    for (attribute, bytes) in [
        (DEVID, stat.dev.to_le_bytes().as_slice()),
        (FSID, fsid_bytes.as_slice()),
        (OBJTYPE, stat.vnode_type().to_le_bytes().as_slice()),
        (OBJID, stat.ino.to_le_bytes().as_slice()),
        (CRTIME, stat.birthtime.bytes().as_slice()),
        (MODTIME, stat.mtime.bytes().as_slice()),
        (CHGTIME, stat.ctime.bytes().as_slice()),
        (ACCTIME, stat.atime.bytes().as_slice()),
        (OWNERID, stat.uid.to_le_bytes().as_slice()),
        (GRPID, stat.gid.to_le_bytes().as_slice()),
        (ACCESSMASK, u32::from(stat.mode).to_le_bytes().as_slice()),
        (FLAGS, stat.flags.to_le_bytes().as_slice()),
        (GEN_COUNT, [0; 4].as_slice()),
        (DOCUMENT_ID, [0; 4].as_slice()),
        (FILEID, stat.ino.to_le_bytes().as_slice()),
    ] {
        if packed_common & attribute != 0 {
            record.extend_from_slice(bytes);
        }
    }
    let fullpath_offset = record.len();
    if requested & FULLPATH != 0 {
        record.extend_from_slice(&[0; 8]);
    }
    if request.pack_invalid && requested & ADDEDTIME != 0 {
        record.extend_from_slice(&[0; 16]);
    }
    if request.pack_invalid && requested & DATA_PROTECT_FLAGS != 0 {
        record.extend_from_slice(&[0; 4]);
    }
    if (dir | file) & LINKCOUNT != 0 {
        record.extend_from_slice(&u32::from(stat.nlink).to_le_bytes());
    }
    if dir & DIR_MOUNTSTATUS != 0 {
        record.extend_from_slice(&u32::from(mountpoint).to_le_bytes());
    }
    forks.append(&mut record, file);
    if request.extended & REALDEVID != 0 {
        record.extend_from_slice(&fsid[0].to_le_bytes());
    }
    if request.pack_invalid && request.extended & EXT_FLAGS != 0 {
        record.extend_from_slice(&[0; 8]);
    }
    if requested & NAME != 0 {
        let name = if path == b"/" {
            path
        } else {
            path.rsplit(|&byte| byte == b'/')
                .next()
                .expect("path component")
        };
        append_string(&mut record, name_offset, name);
    }
    if requested & FULLPATH != 0 {
        append_string(&mut record, fullpath_offset, path);
    }
    finish(record)
}

#[derive(Clone, Copy, Default)]
pub(in crate::syscall::bsd) struct ForkSizes {
    data: i64,
    data_allocated: i64,
    resource: u64,
}

impl ForkSizes {
    fn read(file: u32, stat: Stat, entry: Option<&Entry>) -> Result<Self, Errno> {
        if file & FORK_SIZES == 0 || stat.vnode_type() == 2 {
            return Ok(Self::default());
        }
        let workspace = entry.and_then(Entry::workspace_file);
        let data_blocks = match workspace {
            Some(workspace) if file & DATAALLOCSIZE != 0 => workspace
                .darwin_data_allocated_blocks()?
                .unwrap_or(stat.blocks),
            _ => stat.blocks,
        };
        let resource = if file & (RSRCLENGTH | RSRCALLOCSIZE) != 0
            && workspace.is_some()
            && let Some(entry) = entry
        {
            match entry.workspace_xattrs(0, (0, 0), &[])?.resource_size() {
                Ok(size) => size,
                Err(Error::NotFound) => 0,
                Err(error) => return Err(error.into()),
            }
        } else {
            0
        };
        Ok(Self {
            data: stat.size,
            data_allocated: data_blocks.saturating_mul(512),
            resource,
        })
    }

    fn append(self, output: &mut Vec<u8>, attrs: u32) {
        // XNU rounds the resource fork length to a filesystem allocation unit.
        let resource_allocated = self
            .resource
            .next_multiple_of(u64::from(super::CLOSED_FS_BLOCK_SIZE));
        for (bit, bytes) in [
            (DATALENGTH, self.data.to_le_bytes()),
            (DATAALLOCSIZE, self.data_allocated.to_le_bytes()),
            (RSRCLENGTH, self.resource.to_le_bytes()),
            (RSRCALLOCSIZE, resource_allocated.to_le_bytes()),
        ] {
            if attrs & bit != 0 {
                output.extend_from_slice(&bytes);
            }
        }
    }
}

fn finish(mut record: Vec<u8>) -> Vec<u8> {
    let length = record.len() as u32;
    record[..4].copy_from_slice(&length.to_le_bytes());
    record
}

fn append_string(record: &mut Vec<u8>, reference: usize, value: &[u8]) {
    let relative = (record.len() - reference) as u32;
    let length = (value.len() + 1) as u32;
    record[reference..reference + 4].copy_from_slice(&relative.to_le_bytes());
    record[reference + 4..reference + 8].copy_from_slice(&length.to_le_bytes());
    record.extend_from_slice(value);
    record.resize((record.len() + 1).next_multiple_of(4), 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(masks: [u32; 5], options: u64) -> Result<Request, Errno> {
        let mut data = vec![5, 0, 0, 0];
        for mask in masks {
            data.extend_from_slice(&mask.to_le_bytes());
        }
        Request::read(&data, options)
    }

    fn word(bytes: &[u8], offset: usize) -> u32 {
        u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn volume_sizes_are_in_bytes_and_in_bit_order() {
        let volume = crate::abi::types::Statfs {
            bsize: 4096,
            blocks: 10,
            bfree: 4,
            bavail: 3,
            ..Default::default()
        };
        let list = |common: u32, volume: u32| {
            let mut data = vec![5, 0, 0, 0];
            for mask in [common, volume, 0, 0, 0] {
                data.extend_from_slice(&mask.to_le_bytes());
            }
            data
        };
        // What df asks for.
        let record = volume_space(&list(0, VOL_INFO | 0x80_0000), &volume).unwrap();
        assert_eq!(
            record,
            [&12u32.to_le_bytes()[..], &24576u64.to_le_bytes()].concat()
        );
        let record = volume_space(&list(0, VOL_INFO | 0x80_001c), &volume).unwrap();
        assert_eq!(word(&record, 0), 36);
        assert_eq!(
            [4, 12, 20, 28].map(|at| word(&record, at) / 4096),
            [10, 4, 3, 6]
        );
        // Anything else is for the general packer.
        assert!(volume_space(&list(NAME, VOL_INFO | 0x04), &volume).is_none());
        assert!(volume_space(&list(0, 0x04), &volume).is_none());
        assert!(volume_space(&list(0, VOL_INFO | VOL_CAPABILITIES), &volume).is_none());
    }

    #[test]
    fn directory_attribute_records_describe_the_guest_mount() {
        let selected = RETURNED | NAME | FSID | OBJTYPE | MODTIME;
        let requested = selected | COMMON_UNAVAILABLE | ERROR;
        let masks = [
            requested,
            0,
            LINKCOUNT | DIR_MOUNTSTATUS,
            LINKCOUNT,
            REALDEVID | EXT_FLAGS,
        ];
        let volume = ClosedVolume::Root;
        let stat = Stat {
            mode: 0o40555,
            nlink: 3,
            ..Stat::default()
        };
        let path = b"/Developer/Toolchains";
        let compact = request(masks, FSOPT_ATTR_CMN_EXTENDED).unwrap();
        let record = pack(&compact, path, stat, volume, false, ForkSizes::default());
        assert_eq!(word(&record, 0), 84);
        for (offset, expected) in [
            (4, selected),
            (12, LINKCOUNT | DIR_MOUNTSTATUS),
            (16, 0),
            (20, REALDEVID),
            (24, 48),
            (28, 11),
            (32, 0x524158),
            (36, 1),
            (40, 2),
            (60, 3),
            (64, 0),
            (68, 0x524158),
        ] {
            assert_eq!(word(&record, offset), expected, "offset {offset}");
        }
        assert_eq!(&record[72..83], b"Toolchains\0");

        let packed = request(masks, FSOPT_ATTR_CMN_EXTENDED | FSOPT_PACK_INVAL_ATTRS).unwrap();
        let record = pack(&packed, path, stat, volume, true, ForkSizes::default());
        assert_eq!(word(&record, 0), 124);
        assert_eq!(word(&record, 4), selected | ERROR);
        assert_eq!(word(&record, 20), REALDEVID);
        assert_eq!(word(&record, 24), 0);
        assert_eq!(word(&record, 28), 84);
        assert_eq!(word(&record, 100), 0x524158);
        assert_eq!(word(&record, 96), 1);
        assert_eq!(&record[104..112], &[0; 8]);
        assert_eq!(&record[112..123], b"Toolchains\0");

        let file = Stat {
            mode: 0o100444,
            nlink: 1,
            ..Stat::default()
        };
        let record = pack(
            &compact,
            b"/usr/bin/true",
            file,
            volume,
            false,
            ForkSizes::default(),
        );
        assert_eq!(word(&record, 12), 0);
        assert_eq!(word(&record, 16), LINKCOUNT);
        assert_eq!(word(&record, 40), 1);
        assert_eq!(word(&record, 60), 1);
    }

    #[test]
    fn volume_capabilities_only_advertise_guest_behavior() {
        let volume = VOL_INFO | VOL_CAPABILITIES;
        let query = request([0, volume, 0, 0, 0], 0).unwrap();
        let record = pack(
            &query,
            b"/",
            Stat::default(),
            ClosedVolume::Root,
            true,
            ForkSizes::default(),
        );
        assert_eq!(word(&record, 0), 36);
        assert_eq!(&record[4..20], &record[20..36]);
        assert_eq!(word(&record, 4), 0x300);
        assert_eq!(word(&record, 8), 2);

        let query = request([RETURNED, volume, 0, 0, 0], 0).unwrap();
        let record = pack(
            &query,
            b"/",
            Stat::default(),
            ClosedVolume::Root,
            true,
            ForkSizes::default(),
        );
        assert_eq!(word(&record, 0), 56);
        assert_eq!(word(&record, 4), RETURNED);
        assert_eq!(word(&record, 8), VOL_CAPABILITIES);
        assert_eq!(word(&record, 24), 0x300);

        let query = request([0, VOL_CAPABILITIES, 0, 0, 0], 0).unwrap();
        let capabilities = pack(
            &query,
            b"/",
            Stat::default(),
            ClosedVolume::Root,
            true,
            ForkSizes::default(),
        );
        assert_eq!(&record[24..], &capabilities[4..]);

        let query = request(
            [0, VOL_INFO | VOL_ATTRIBUTES, 0, 0, 0],
            FSOPT_ATTR_CMN_EXTENDED,
        )
        .unwrap();
        let record = pack(
            &query,
            b"/",
            Stat::default(),
            ClosedVolume::Root,
            true,
            ForkSizes::default(),
        );
        assert_eq!(word(&record, 0), 44);
        assert_eq!(&record[4..24], &record[24..44]);
        assert_eq!(word(&record, 20), REALDEVID);
    }

    #[test]
    fn single_file_records_pack_both_forks_and_advertise_their_sizes() {
        let query = request([RETURNED, 0, 0, FORK_SIZES, 0], 0).unwrap();
        let file = Stat {
            mode: 0o100444,
            size: 4,
            blocks: 8,
            ..Stat::default()
        };
        let forks = ForkSizes {
            data: 4,
            data_allocated: 4096,
            resource: 5,
        };
        let record = pack(
            &query,
            b"/tmp/file",
            file,
            ClosedVolume::Workspace,
            false,
            forks,
        );
        assert_eq!(word(&record, 0), 56);
        assert_eq!(word(&record, 16), FORK_SIZES);
        let sizes: Vec<_> = record[24..]
            .chunks_exact(8)
            .map(|field| u64::from_le_bytes(field.try_into().unwrap()))
            .collect();
        assert_eq!(sizes, [4, 4096, 5, 4096]);

        let directory = Stat {
            mode: 0o40755,
            ..file
        };
        let record = pack(
            &query,
            b"/tmp",
            directory,
            ClosedVolume::Workspace,
            true,
            forks,
        );
        assert_eq!(word(&record, 0), 24);
        assert_eq!(word(&record, 16), 0);

        let volume = request(
            [
                RETURNED,
                VOL_INFO | VOL_MOUNTFLAGS | VOL_ATTRIBUTES,
                0,
                0,
                0,
            ],
            0,
        )
        .unwrap();
        for (kind, flags) in [
            (ClosedVolume::Root, 0x1001),
            (ClosedVolume::Workspace, 0x1000),
        ] {
            let record = pack(&volume, b"/", directory, kind, true, ForkSizes::default());
            assert_eq!(word(&record, 24), flags);
            assert_eq!(word(&record, 40), FORK_SIZES | LINKCOUNT);
            assert_eq!(word(&record, 60), FORK_SIZES | LINKCOUNT);
        }
    }

    #[test]
    fn extended_option_is_valid_with_or_without_extended_fields() {
        let masks = [RETURNED | DEVID | OBJTYPE | FULLPATH, 0, 0, 0, 0];
        let options = FSOPT_NOFOLLOW | FSOPT_PACK_INVAL_ATTRS | FSOPT_ATTR_CMN_EXTENDED;
        assert!(request(masks, options).is_ok());
        assert!(matches!(
            request([RETURNED, 0, 0, 0, REALDEVID], 0),
            Err(Errno::EINVAL)
        ));
        assert!(matches!(
            request([0, 0, 0, 0, EXT_FLAGS], options),
            Err(Errno::EINVAL)
        ));
    }
}
