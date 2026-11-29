//! Open-time guest namespace selection is independent of host path mechanics.
use crate::user::windows::fs::{FileNameOrigin, full_path};
use crate::user::windows::hle::Ctx;
use crate::user::windows::objects::Object;
use std::path::Path;

pub(in crate::user::windows::dll) fn win32(c: &Ctx, path: &str) -> Result<FileNameOrigin, String> {
    absolute(c, &path.encode_utf16().collect::<Vec<_>>(), None)
}

pub(super) fn nt(
    c: &Ctx,
    root: u64,
    name: Option<&[u16]>,
    installed_path: Option<&Path>,
) -> Result<FileNameOrigin, String> {
    if root != 0 {
        if let Some(origin) = c.p.objects.file_name_origin(root) {
            return origin.clone();
        }
        return match c.p.objects.get(root) {
            Some(Object::File(file)) => absolute(
                c,
                &file.path.encode_utf16().collect::<Vec<_>>(),
                installed_path,
            ),
            _ => Err("file name root is not a retained file object".into()),
        };
    }
    absolute(
        c,
        name.ok_or("file name has no captured DOS volume")?,
        installed_path,
    )
}

fn absolute(
    c: &Ctx,
    name: &[u16],
    installed_path: Option<&Path>,
) -> Result<FileNameOrigin, String> {
    let colon = name
        .iter()
        .position(|u| *u == u16::from(b':'))
        .filter(|i| *i > 0 && name.get(*i + 1) == Some(&u16::from(b'\\')))
        .ok_or("file name has no captured DOS volume")?;
    let unit = name[colon - 1];
    if !matches!(unit, 65..=90 | 97..=122) {
        return Err("invalid file name volume".into());
    }
    let drive = char::from(unit as u8);
    if let Some(installed_path) = installed_path {
        let runtime =
            c.p.native
                .as_ref()
                .ok_or("installed-library namespace is unavailable")?;
        let mapped = full_path(&runtime.guest_directory, "C:\\")
            .and_then(|path| c.p.cfg.drives.resolve(&path))
            .and_then(|path| path.canonicalize().ok());
        if mapped.as_ref() != Some(&runtime.directory) {
            let (root, guest) = if installed_path.starts_with(&runtime.directory) {
                (
                    runtime.directory.as_path(),
                    runtime.guest_directory.as_str(),
                )
            } else {
                let windows = runtime
                    .directory
                    .parent()
                    .filter(|root| installed_path.starts_with(root))
                    .ok_or("selected file lies outside the installed Windows directory")?;
                (windows, runtime.guest_root.as_str())
            };
            let prefix = guest
                .split_once(':')
                .ok_or("installed-library directory has no DOS volume")?
                .1;
            return FileNameOrigin::capture(root, prefix.encode_utf16().collect())
                .map_err(|e| format!("retained installed-library naming root: {e}"));
        }
    }
    let root =
        c.p.cfg
            .drives
            .root(drive)
            .ok_or("file name volume is not mapped")?;
    FileNameOrigin::capture(root, Vec::new()).map_err(|e| format!("retained naming root: {e}"))
}
