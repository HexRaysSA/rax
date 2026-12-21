//! Resize supplied and host files and invalidate the affected mappings.

use super::*;

pub(super) fn resize_workspace(c: &mut Ctx<'_>, file: &WorkspaceFile, len: u64) -> SysResult {
    file.resize(len)?;
    c.p.space
        .truncated(rax_user_core::mm::PageSource::identity(file), len);
    Ok(0)
}

/// `truncate`.
pub fn truncate(c: &mut Ctx<'_>, path: u64, len: i64) -> SysResult {
    if len < 0 {
        return Err(Errno(EINVAL));
    }
    if c.p.vfs.supplied().is_some() {
        let (entry, descriptor) = match resolve(c, AT_FDCWD, path, 0, true)? {
            Target::Supplied(entry, _)
            | Target::Proc(ProcEntry::WorkspaceExecutable { file: entry, .. }, _) => (entry, None),
            Target::Proc(ProcEntry::Descriptor { file, .. }, _) => {
                let FileObject::Supplied(entry) = &file.object else {
                    return Err(Errno(EINVAL));
                };
                (entry.clone(), Some(file))
            }
            Target::Proc(ProcEntry::Dir(_), _) => return Err(Errno(EISDIR)),
            _ => return Err(Errno(EINVAL)),
        };
        if entry.is_dir() {
            return Err(Errno(EISDIR));
        }
        if entry.device().is_some() {
            return Err(Errno(EINVAL));
        }
        let workspace = entry.workspace_file().ok_or(Errno(EROFS))?;
        supplied_entry_access(c, &entry, 2, (c.p.creds.1, c.p.creds.3))?;
        let _writer = workspace.linux_write().ok_or(Errno(ETXTBSY))?;
        let _operation = descriptor
            .as_deref()
            .map(OpenFile::lock_workspace_memfd)
            .transpose()?;
        let len = len as u64;
        let old_len = entry.len();
        if let Some(memfd) = descriptor.as_ref().and_then(|file| file.memfd.as_ref()) {
            memfd.check_resize(old_len, len)?;
        }
        if len > old_len && len > c.p.rlimits[1].0 {
            c.send_signal_to_caller(crate::signal::SIGXFSZ);
            return Err(Errno(EFBIG));
        }
        return resize_workspace(c, workspace, len);
    }
    #[cfg(not(unix))]
    return Err(Errno(ENOSYS));
    #[cfg(unix)]
    {
        let host = host_target(c, AT_FDCWD, path, true)?;
        let m = std::fs::metadata(&host)?;
        if m.is_dir() {
            return Err(Errno(EISDIR));
        }
        // By path, as the guest asked: an open of the file would be one more
        // thing a host watcher sees.
        let p = std::ffi::CString::new(host.as_os_str().as_encoded_bytes())
            .map_err(|_| Errno(EINVAL))?;
        // SAFETY: a NUL-terminated path and a length.
        if unsafe { libc::truncate(p.as_ptr(), len) } != 0 {
            return Err(Errno::from(std::io::Error::last_os_error()));
        }
        use std::os::unix::fs::MetadataExt;
        let identity = rax_user_core::mm::SourceIdentity {
            dev: m.dev(),
            ino: m.ino(),
        };
        c.p.space.truncated(identity, len as u64);
        crate::syscall::notify::changed(c, &host, true, IN_MODIFY);
        Ok(0)
    }
}
