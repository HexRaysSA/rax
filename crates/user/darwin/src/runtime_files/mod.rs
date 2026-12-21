//! Read-only selection of the macOS host's dyld, caches, on-disk dylibs, and
//! system metadata, including timezone and locale data, the file-type and
//! terminal databases, character-conversion tables, the system firmlink
//! manifest, system TLS defaults, and
//! selected CoreText and AppKit resources, system framework manifests, and
//! framework-bundled XPC service files, system sandbox profiles, and the
//! installed AppleScript and JavaScript OSA components.
//! Installed Perl and Ruby modules,
//! executables, and shebang scripts are available in the same guest namespace.
//! Installed Command Line Tools and Xcode supply their tools and SDK resources
//! at their fixed paths. Guest environment changes can select either package.
//!
//! Selection happens before guest execution. The supplied namespace also
//! contains guest devices and account records. Cache pages are read on demand
//! through retained read-only handles.
use rax_user_core::supplied_fs::{Device, Files};
use std::io;

#[cfg(any(target_os = "macos", test))]
use rax_user_core::mm::HostFileSource;
#[cfg(any(target_os = "macos", test))]
use std::sync::Arc;

#[cfg(any(target_os = "macos", test))]
mod dylibs;

#[cfg(any(target_os = "macos", all(test, unix)))]
mod xcode_license;

#[cfg(any(target_os = "macos", test))]
const SYSTEM_VERSION_PLIST: &str = "/System/Library/CoreServices/SystemVersion.plist";

#[cfg(any(target_os = "macos", test))]
const FILE_MAGIC_DATABASE: &str = "/usr/share/file/magic.mgc";

#[cfg(any(target_os = "macos", test))]
const FIRMLINK_MANIFEST: &str = "/usr/share/firmlinks";

#[cfg(any(target_os = "macos", test))]
const LAST_RESORT_FONT: &str = "/System/Library/Fonts/LastResort.otf";

#[cfg(any(target_os = "macos", test))]
const APPKIT_APPEARANCE_ROOT: &str =
    "/System/Library/CoreServices/SystemAppearance.bundle/Contents";

#[cfg(any(target_os = "macos", test))]
const OPENSSL_CONFIG: &str = "/private/etc/ssl/openssl.cnf";

#[cfg(any(target_os = "macos", test))]
const OPENSSL_TEMPLATE: &str = "System/Library/Templates/Data/private/etc/ssl/openssl.cnf";

#[cfg(any(target_os = "macos", test))]
const OPENSSL_CA_BUNDLE: &str = "/private/etc/ssl/cert.pem";

#[cfg(any(target_os = "macos", test))]
const OPENSSL_CA_TEMPLATE: &str = "System/Library/Templates/Data/private/etc/ssl/cert.pem";

#[cfg(any(target_os = "macos", test))]
const SHELL_SELECTOR: &str = "/private/var/select/sh";

#[cfg(any(target_os = "macos", test))]
const DEVELOPER_SELECTOR: &str = "/var/db/xcode_select_link";

#[cfg(any(target_os = "macos", test))]
const COMMAND_LINE_TOOLS: &str = "/Library/Developer/CommandLineTools";

#[cfg(any(target_os = "macos", test))]
const XCODE_BUNDLE: &str = "/Applications/Xcode.app";

#[cfg(any(target_os = "macos", test))]
const XCODE_CONTENTS: &str = "/Applications/Xcode.app/Contents";

#[cfg(any(target_os = "macos", test))]
const XCODE_DEVELOPER: &str = "/Applications/Xcode.app/Contents/Developer";

#[cfg(any(target_os = "macos", test))]
const PROGRAM_ROOTS: [&str; 4] = ["/bin", "/usr/bin", "/sbin", "/usr/sbin"];

#[cfg(any(target_os = "macos", test))]
const ZONEINFO_PATHS: [&str; 2] = ["/var/db/timezone/zoneinfo", "/usr/share/zoneinfo"];

#[cfg(any(target_os = "macos", test))]
const LOCALE_ROOT: &str = "/usr/share/locale";

#[cfg(any(target_os = "macos", test))]
const TERMINFO_ROOT: &str = "/usr/share/terminfo";

#[cfg(any(target_os = "macos", test))]
const CHARSET_ESDB_ROOT: &str = "/usr/share/i18n/esdb";

#[cfg(any(target_os = "macos", test))]
const CHARSET_MAPPER_ROOT: &str = "/usr/share/i18n/csmapper";

#[cfg(any(target_os = "macos", test))]
const SANDBOX_PROFILE_ROOT: &str = "/System/Library/Sandbox/Profiles";

#[cfg(any(target_os = "macos", test))]
const APPLE_SCRIPT_ROOT: &str = "/System/Library/Components/AppleScript.component/Contents";

#[cfg(any(target_os = "macos", test))]
const JAVASCRIPT_ROOT: &str = "/System/Library/Components/JavaScript.component/Contents";

#[cfg(any(target_os = "macos", test))]
const DATA_ROOTS: [&str; 7] = [
    APPLE_SCRIPT_ROOT,
    JAVASCRIPT_ROOT,
    TERMINFO_ROOT,
    CHARSET_ESDB_ROOT,
    CHARSET_MAPPER_ROOT,
    APPKIT_APPEARANCE_ROOT,
    SANDBOX_PROFILE_ROOT,
];

#[cfg(any(target_os = "macos", test))]
const PERL_ROOT: &str = "/System/Library/Perl";

#[cfg(any(target_os = "macos", test))]
const RUBY_VERSIONS: &str = "/System/Library/Frameworks/Ruby.framework/Versions";

const FRAMEWORK_ROOTS: [&str; 6] = [
    "/System/Library/Frameworks",
    "/System/Library/PrivateFrameworks",
    "/System/Cryptexes/OS/System/Library/Frameworks",
    "/System/Cryptexes/OS/System/Library/PrivateFrameworks",
    "/System/Volumes/Preboot/Cryptexes/OS/System/Library/Frameworks",
    "/System/Volumes/Preboot/Cryptexes/OS/System/Library/PrivateFrameworks",
];

/// Derive the XPC service directory for a standard installed framework image.
pub(super) fn framework_service_directory(image: &str) -> Option<String> {
    let relative = FRAMEWORK_ROOTS
        .iter()
        .find_map(|root| image.strip_prefix(root)?.strip_prefix('/'))?;
    let (framework, suffix) = relative.split_once('/')?;
    let name = framework.strip_suffix(".framework")?;
    if name.is_empty()
        || suffix
            .rsplit('/')
            .any(|part| matches!(part, "" | "." | ".."))
    {
        return None;
    }
    let (dir, executable) = image.rsplit_once('/')?;
    if executable != name {
        return None;
    }
    let versioned = suffix
        .strip_prefix("Versions/")
        .and_then(|tail| tail.split_once('/'))
        .is_some_and(|(_, executable)| executable == name);
    (suffix == name || versioned).then(|| format!("{dir}/XPCServices"))
}

/// Public kernel version strings collected when selecting the installed runtime.
#[derive(Clone, Debug)]
pub struct NativeKernelInfo {
    pub(crate) release: Vec<u8>,
    pub(crate) version: Vec<u8>,
    pub(crate) apple_silicon: bool,
}

impl NativeKernelInfo {
    pub(crate) fn capture() -> io::Result<Self> {
        #[cfg(target_os = "macos")]
        {
            Ok(Self {
                release: native_kernel_string(libc::KERN_OSRELEASE)?,
                version: native_kernel_string(libc::KERN_VERSION)?,
                apple_silicon: native_apple_silicon(),
            })
        }
        #[cfg(not(target_os = "macos"))]
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "native Darwin kernel information requires a macOS host",
        ))
    }
}

#[cfg(target_os = "macos")]
fn native_apple_silicon() -> bool {
    if cfg!(target_arch = "aarch64") {
        return true;
    }
    // An x86-64 host process may itself be running under Rosetta.
    let mut value = 0i32;
    let mut size = std::mem::size_of_val(&value);
    // SAFETY: the fixed name is NUL-terminated and the output is a writable i32.
    let status = unsafe {
        libc::sysctlbyname(
            c"hw.optional.arm64".as_ptr(),
            (&mut value as *mut i32).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    status == 0 && size == std::mem::size_of_val(&value) && value == 1
}

/// Capture one fixed, public CTL_KERN string before execution.
#[cfg(target_os = "macos")]
fn native_kernel_string(node: libc::c_int) -> io::Result<Vec<u8>> {
    let mut mib = [libc::CTL_KERN, node];
    let mut output = [0u8; 1024];
    let mut size = output.len();
    // SAFETY: mib and output have the respective lengths passed to sysctl.
    let status = unsafe {
        libc::sysctl(
            mib.as_mut_ptr(),
            mib.len() as libc::c_uint,
            output.as_mut_ptr().cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if status != 0 {
        return Err(io::Error::last_os_error());
    }
    let value = output
        .get(..size)
        .and_then(|bytes| std::ffi::CStr::from_bytes_with_nul(bytes).ok())
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "invalid Darwin kernel string")
        })?;
    Ok(value.to_bytes().to_vec())
}

/// Add the native macOS runtime, preserving explicit supplied-file overrides.
/// A different host cannot supply its own runtime for a Darwin guest.
pub fn native(files: &Files) -> io::Result<Files> {
    native_for_executable(files, None, false)
}

pub(super) fn native_for_executable(
    files: &Files,
    executable: Option<&str>,
    guest_accounts: bool,
) -> io::Result<Files> {
    #[cfg(target_os = "macos")]
    {
        let root = std::path::Path::new("/");
        let selected = select_native_root(files, root, executable)?;
        let selected = select_shell_variant(selected, root, executable)?;
        if guest_accounts {
            select_guest_accounts(selected, executable)
        } else {
            Ok(selected)
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (files, executable, guest_accounts);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "native Darwin runtime files require a macOS host",
        ))
    }
}

#[cfg(any(target_os = "macos", test))]
fn select_native_root(
    files: &Files,
    root: &std::path::Path,
    executable: Option<&str>,
) -> io::Result<Files> {
    use std::path::Path;

    let files = select(
        files,
        &root.join("usr/lib/dyld"),
        &[
            root.join("System/Library/dyld"),
            // dyld opens the mounted Cryptex path after discovering its root.
            root.join("System/Cryptexes/OS/System/Library/dyld"),
            root.join("System/Volumes/Preboot/Cryptexes/OS/System/Library/dyld"),
            root.join("System/Cryptexes/Rosetta/System/Library/dyld"),
            root.join("System/Volumes/Preboot/Cryptexes/Rosetta/System/Library/dyld"),
            root.join("System/Cryptexes/Rosetta/System/x86Support/System/Library/dyld"),
            root.join(
                "System/Volumes/Preboot/Cryptexes/Rosetta/System/x86Support/System/Library/dyld",
            ),
        ],
    )?;
    let files = select_system_file(
        files,
        SYSTEM_VERSION_PLIST,
        &root.join(SYSTEM_VERSION_PLIST.trim_start_matches('/')),
    )?;
    let files = select_system_file(
        files,
        FILE_MAGIC_DATABASE,
        &root.join(FILE_MAGIC_DATABASE.trim_start_matches('/')),
    )?;
    // The system volume provides the stock LibreSSL configuration and trust roots.
    let mut files = select_system_file(files, OPENSSL_CONFIG, &root.join(OPENSSL_TEMPLATE))?;
    for (guest, relative) in [
        (OPENSSL_CA_BUNDLE, OPENSSL_CA_TEMPLATE),
        // libfakelink reads this manifest when normalizing FSEvents paths.
        (FIRMLINK_MANIFEST, FIRMLINK_MANIFEST.trim_start_matches('/')),
        (LAST_RESORT_FONT, LAST_RESORT_FONT.trim_start_matches('/')),
    ] {
        if !overlaps_executable(guest, executable) {
            files = select_system_file(files, guest, &root.join(relative))?;
        }
    }
    let files = files
        .with_device(Device::Null)
        .and_then(|files| files.with_device(Device::Zero))
        .and_then(|files| files.with_darwin_descriptor_names())
        .map_err(io::Error::other)?;
    let command_line_tools = installed_developer_mount(root, COMMAND_LINE_TOOLS, executable);
    let xcode = installed_developer_mount(root, XCODE_CONTENTS, executable);
    #[cfg(unix)]
    let files = if xcode.is_some() {
        xcode_license::select(files, root, executable)?
    } else {
        files
    };
    // libxcselect gives each guest command's DEVELOPER_DIR precedence over
    // this link. Snapshot the default independently of the initial environment.
    let selector = std::fs::read_link(root.join(DEVELOPER_SELECTOR.trim_start_matches('/')))
        .ok()
        .filter(|_| !overlaps_executable(DEVELOPER_SELECTOR, executable))
        .and_then(|path| {
            if command_line_tools.is_some() && path == Path::new(COMMAND_LINE_TOOLS) {
                Some(COMMAND_LINE_TOOLS)
            } else if xcode.is_some()
                && (path == Path::new(XCODE_BUNDLE) || path == Path::new(XCODE_DEVELOPER))
            {
                Some(XCODE_DEVELOPER)
            } else {
                None
            }
        });
    let roots = [
        "/usr/lib",
        // Perl installs its dylib beside its versioned language runtime.
        PERL_ROOT,
        RUBY_VERSIONS,
        "/System/Cryptexes/OS/usr/lib",
        "/System/Cryptexes/OS/System/Library/Perl",
        "/System/Volumes/Preboot/Cryptexes/OS/usr/lib",
        "/System/Volumes/Preboot/Cryptexes/OS/System/Library/Perl",
        "/System/Cryptexes/Rosetta/usr/lib",
        "/System/Cryptexes/Rosetta/System/Library/Perl",
        "/System/Volumes/Preboot/Cryptexes/Rosetta/usr/lib",
        "/System/Volumes/Preboot/Cryptexes/Rosetta/System/Library/Perl",
        "/System/Cryptexes/Rosetta/System/x86Support/usr/lib",
        "/System/Cryptexes/Rosetta/System/x86Support/System/Library/Perl",
        "/System/Volumes/Preboot/Cryptexes/Rosetta/System/x86Support/usr/lib",
        "/System/Volumes/Preboot/Cryptexes/Rosetta/System/x86Support/System/Library/Perl",
    ]
    .into_iter()
    .chain(FRAMEWORK_ROOTS)
    .chain(ZONEINFO_PATHS)
    .chain([LOCALE_ROOT])
    .chain(PROGRAM_ROOTS.into_iter().chain(DATA_ROOTS).filter(|mount| {
        // The main image is inserted after native selection. It can replace
        // a data or program directory or one of its ancestors in the guest namespace.
        !executable.is_some_and(|image| {
            image == *mount
                || mount
                    .strip_prefix(image)
                    .is_some_and(|tail| tail.starts_with('/'))
        })
    }))
    .filter_map(|guest| {
        let host = root.join(guest.trim_start_matches('/'));
        let directory = if PROGRAM_ROOTS.contains(&guest) || DATA_ROOTS.contains(&guest) {
            host.symlink_metadata().is_ok_and(|info| info.is_dir())
        } else {
            host.is_dir()
        };
        directory.then(|| (guest.to_owned(), host))
    })
    .chain(command_line_tools.map(|host| (COMMAND_LINE_TOOLS.into(), host)))
    .chain(xcode.map(|host| (XCODE_CONTENTS.into(), host)))
    .collect();
    let files = files.with_native_library_roots(
        roots,
        Some(accept_runtime_file),
        &[
            LOCALE_ROOT,
            TERMINFO_ROOT,
            CHARSET_ESDB_ROOT,
            CHARSET_MAPPER_ROOT,
            APPKIT_APPEARANCE_ROOT,
            APPLE_SCRIPT_ROOT,
            JAVASCRIPT_ROOT,
            SANDBOX_PROFILE_ROOT,
            PERL_ROOT,
            RUBY_VERSIONS,
            COMMAND_LINE_TOOLS,
            XCODE_CONTENTS,
            PROGRAM_ROOTS[0],
            PROGRAM_ROOTS[1],
            PROGRAM_ROOTS[2],
            PROGRAM_ROOTS[3],
        ],
        &PROGRAM_ROOTS,
    )?;
    let files = if let Some(developer) = selector {
        files
            .with_native_symlink(DEVELOPER_SELECTOR, developer)
            .map_err(io::Error::other)?
    } else {
        files
    };
    rax_user_core::supplied_fs::timezone::select_default(files, root)
}

#[cfg(any(target_os = "macos", test))]
fn select_guest_accounts(mut files: Files, executable: Option<&str>) -> io::Result<Files> {
    let (uid, gid) = rax_user_core::supplied_fs::DARWIN_GUEST_OWNER;
    // Libinfo selects passwd or master.passwd based on effective UID. The
    // virtual user owns the workspace and uses its private /tmp as home.
    // The conventional root and wheel entries carry no host data.
    let accounts = [
        (
            "/etc/passwd",
            format!(
                "root:*:0:0:System Administrator:/var/root:/bin/sh\n\
                 rax:*:{uid}:{gid}:RAX Guest:/tmp:/bin/sh\n"
            ),
        ),
        (
            "/etc/master.passwd",
            format!(
                "root:*:0:0::0:0:System Administrator:/var/root:/bin/sh\n\
                 rax:*:{uid}:{gid}::0:0:RAX Guest:/tmp:/bin/sh\n"
            ),
        ),
        ("/etc/group", format!("wheel:*:0:root\nrax:*:{gid}:rax\n")),
    ];
    for (path, record) in accounts {
        if !overlaps_executable(path, executable)
            && files
                .default_runtime_entry_available(path, None)
                .map_err(io::Error::other)?
        {
            files = files
                .with_file(path.into(), Arc::from(record.into_bytes()))
                .map_err(io::Error::other)?;
        }
    }
    Ok(files)
}

#[cfg(any(target_os = "macos", test))]
fn installed_developer_mount(
    root: &std::path::Path,
    mount: &str,
    executable: Option<&str>,
) -> Option<std::path::PathBuf> {
    // The main image can shadow individual tools. A parent image blocks the mount.
    if executable.is_some_and(|image| {
        image == mount
            || mount
                .strip_prefix(image)
                .is_some_and(|tail| tail.starts_with('/'))
    }) {
        return None;
    }

    // Admit the package at its fixed installation path. Resolving a symlink
    // in that path must never turn an unrelated directory into a toolchain.
    let host = root
        .canonicalize()
        .ok()?
        .join(mount.trim_start_matches('/'));
    if !host.is_dir() || host.canonicalize().ok()? != host {
        return None;
    }
    if mount == XCODE_CONTENTS
        && (!host.join("Developer").symlink_metadata().ok()?.is_dir()
            || !host.join("Info.plist").symlink_metadata().ok()?.is_file())
    {
        return None;
    }
    Some(host)
}

#[cfg(any(target_os = "macos", test))]
fn accept_runtime_file(
    guest: &str,
    host: &std::path::Path,
    file: &std::fs::File,
) -> io::Result<bool> {
    use rax_user_core::image::macho::{MH_BUNDLE, MH_DYLIB, MH_EXECUTE};

    if [COMMAND_LINE_TOOLS, XCODE_CONTENTS]
        .into_iter()
        .any(|root| {
            guest
                .strip_prefix(root)
                .is_some_and(|name| name.starts_with('/'))
        })
    {
        // The confined package includes Mach-O images, SDK data, and scripts.
        return Ok(true);
    }

    if PROGRAM_ROOTS.into_iter().any(|root| {
        guest
            .strip_prefix(root)
            .is_some_and(|tail| tail.starts_with('/'))
    }) {
        return Ok(has_execute_permission(file)? && dylibs::accept(file, MH_EXECUTE)?);
    }

    if let Some(module) = guest
        .strip_prefix(PERL_ROOT)
        .and_then(|tail| tail.strip_prefix('/'))
    {
        if module.ends_with(".pm") {
            return Ok(true);
        }
        if module.ends_with(".bundle") && module.split('/').any(|part| part == "auto") {
            return dylibs::accept(file, MH_BUNDLE);
        }
    }
    if let Some((_, module)) = guest
        .strip_prefix(RUBY_VERSIONS)
        .and_then(|tail| tail.strip_prefix('/'))
        .and_then(|path| path.split_once("/usr/lib/ruby/"))
        .filter(|(version, _)| !version.contains('/'))
    {
        if module.ends_with(".rb") || module.ends_with(".gemspec") {
            return Ok(true);
        }
        if module.ends_with(".bundle") {
            return dylibs::accept(file, MH_BUNDLE);
        }
    }
    if let Some(locale_path) = guest
        .strip_prefix(LOCALE_ROOT)
        .and_then(|tail| tail.strip_prefix('/'))
    {
        let mut parts = locale_path.split('/');
        let _locale = parts.next();
        let category = parts.next();
        let member = parts.next();
        return Ok(match (category, member) {
            (Some("LC_CTYPE" | "LC_COLLATE" | "LC_MONETARY" | "LC_NUMERIC" | "LC_TIME"), None) => {
                true
            }
            (Some("LC_MESSAGES"), Some("LC_MESSAGES")) => parts.next().is_none(),
            _ => false,
        });
    }
    for root in [APPLE_SCRIPT_ROOT, JAVASCRIPT_ROOT] {
        if let Some(entry) = guest
            .strip_prefix(root)
            .and_then(|tail| tail.strip_prefix('/'))
        {
            return match (root, entry) {
                (APPLE_SCRIPT_ROOT, "MacOS/AppleScript")
                | (JAVASCRIPT_ROOT, "MacOS/JavaScript") => dylibs::accept(file, MH_BUNDLE),
                (_, "Info.plist" | "version.plist" | "_CodeSignature/CodeResources")
                | (
                    APPLE_SCRIPT_ROOT,
                    "Resources/AppleScript.rsrc"
                    | "Resources/en.lproj/Localized.rsrc"
                    | "Resources/Localizable.loctable",
                )
                | (JAVASCRIPT_ROOT, "Resources/JavaScript.rsrc" | "Resources/InfoPlist.loctable") => {
                    Ok(true)
                }
                _ => Ok(false),
            };
        }
    }
    if let Some(entry) = guest
        .strip_prefix(APPKIT_APPEARANCE_ROOT)
        .and_then(|tail| tail.strip_prefix('/'))
    {
        return Ok(entry == "Info.plist"
            || entry
                .strip_prefix("Resources/")
                .is_some_and(|catalog| !catalog.contains('/') && catalog.ends_with(".car")));
    }
    if let Some(entry) = guest
        .strip_prefix(SANDBOX_PROFILE_ROOT)
        .and_then(|tail| tail.strip_prefix('/'))
    {
        let profile_name = |name: &str| {
            name.strip_suffix(".sb").is_some_and(|stem| {
                !stem.is_empty()
                    && stem.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_')
                    })
            })
        };
        return Ok(profile_name(entry)
            && host.parent().is_some_and(|parent| {
                parent.ends_with(SANDBOX_PROFILE_ROOT.trim_start_matches('/'))
            })
            && host
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(profile_name));
    }
    if let Some(entry) = guest
        .strip_prefix(TERMINFO_ROOT)
        .and_then(|tail| tail.strip_prefix('/'))
    {
        return rax_user_core::supplied_fs::terminfo::accepts(entry, file);
    }
    for root in [CHARSET_ESDB_ROOT, CHARSET_MAPPER_ROOT] {
        if let Some(entry) = guest
            .strip_prefix(root)
            .and_then(|tail| tail.strip_prefix('/'))
        {
            return accept_charset_resource(root, entry, file);
        }
    }
    if let Some((bundle, path, kind)) = framework_file(guest) {
        let same_path = resolved_framework_file(host, bundle) == Some(path);
        match kind {
            FrameworkFile::Manifest => return Ok(same_path),
            FrameworkFile::Executable if same_path && has_execute_permission(file)? => {
                return dylibs::accept_xpc_program_or_dylib(file);
            }
            FrameworkFile::Executable => {}
        }
    }
    if ZONEINFO_PATHS.into_iter().any(|root| {
        guest
            .strip_prefix(root)
            .is_some_and(|suffix| suffix.starts_with('/'))
    }) {
        rax_user_core::supplied_fs::timezone::has_tzif_header(file)
    } else {
        dylibs::accept(file, MH_DYLIB)
    }
}

#[cfg(any(target_os = "macos", test))]
fn has_execute_permission(file: &std::fs::File) -> io::Result<bool> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        Ok(file.metadata()?.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        let _ = file;
        Ok(true)
    }
}

#[cfg(any(target_os = "macos", test))]
enum FrameworkFile {
    Manifest,
    Executable,
}

#[cfg(any(target_os = "macos", test))]
fn framework_file(guest: &str) -> Option<(&str, &std::path::Path, FrameworkFile)> {
    use std::path::Path;

    let relative = FRAMEWORK_ROOTS.iter().find_map(|root| {
        guest
            .strip_prefix(root)
            .and_then(|suffix| suffix.strip_prefix('/'))
    })?;
    let (bundle, entry) = relative.split_once('/')?;
    if !bundle.ends_with(".framework") {
        return None;
    }
    let path = framework_version_contents(Path::new(entry))?;
    if path == Path::new("Resources/Info.plist") {
        return Some((bundle, path, FrameworkFile::Manifest));
    }
    let mut service = path.strip_prefix("XPCServices").ok()?.components();
    if !service.next()?.as_os_str().to_str()?.ends_with(".xpc") {
        return None;
    }
    let entry = service.as_path();
    if entry == Path::new("Contents/Info.plist") {
        Some((bundle, path, FrameworkFile::Manifest))
    } else if entry
        .strip_prefix("Contents/MacOS")
        .is_ok_and(|name| name.components().count() == 1)
    {
        Some((bundle, path, FrameworkFile::Executable))
    } else {
        None
    }
}

#[cfg(any(target_os = "macos", test))]
fn framework_version_contents(path: &std::path::Path) -> Option<&std::path::Path> {
    if let Ok(version) = path.strip_prefix("Versions") {
        let mut parts = version.components();
        parts.next()?;
        Some(parts.as_path())
    } else {
        Some(path)
    }
}

#[cfg(any(target_os = "macos", test))]
fn resolved_framework_file<'a>(
    host: &'a std::path::Path,
    framework: &str,
) -> Option<&'a std::path::Path> {
    use std::ffi::OsStr;

    // The standard aliases may resolve through Versions/Current and the
    // Cryptex. Retain the framework and within-version path as the identity.
    let bundle = host.ancestors().find(|dir| {
        dir.file_name() == Some(OsStr::new(framework))
            && dir.parent().is_some_and(|root| {
                FRAMEWORK_ROOTS
                    .iter()
                    .any(|known| root.ends_with(known.trim_start_matches('/')))
            })
    })?;
    framework_version_contents(host.strip_prefix(bundle).ok()?)
}

#[cfg(any(target_os = "macos", test))]
fn accept_charset_resource(root: &str, entry: &str, mut file: &std::fs::File) -> io::Result<bool> {
    use std::io::Read;

    let table = entry
        .split_once('/')
        .and_then(|(_, name)| (!name.contains('/')).then_some(name));
    let signature = match (root, entry) {
        (CHARSET_ESDB_ROOT, "esdb.alias" | "esdb.dir")
        | (CHARSET_MAPPER_ROOT, "mapper.dir" | "charset.pivot") => return Ok(true),
        (CHARSET_ESDB_ROOT, "esdb.alias.db" | "esdb.dir.db")
        | (CHARSET_MAPPER_ROOT, "mapper.dir.db") => b"LOOKUP\0\0",
        (CHARSET_MAPPER_ROOT, "charset.pivot.pvdb") => b"CSPIVOT\0",
        (CHARSET_ESDB_ROOT, _) if table.is_some_and(|name| name.ends_with(".esdb")) => {
            b"ESDB\0\0\0\0"
        }
        (CHARSET_MAPPER_ROOT, _) if table.is_some_and(|name| name.ends_with(".mps")) => {
            b"MAPPER\0\0"
        }
        (CHARSET_MAPPER_ROOT, _)
            if entry.starts_with("ISO646/") && table.is_some_and(|name| name.ends_with(".646")) =>
        {
            return Ok(true);
        }
        _ => return Ok(false),
    };
    let mut header = [0; 8];
    match file.read_exact(&mut header) {
        Ok(()) => Ok(&header == signature),
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(error) => Err(error),
    }
}

#[cfg(any(target_os = "macos", test))]
fn select_system_file(files: Files, path: &str, host: &std::path::Path) -> io::Result<Files> {
    use rax_user_core::supplied_fs::Error;

    if !matches!(files.lookup(path), Err(Error::NotFound)) {
        return Ok(files);
    }
    // Keep adjacent files and symlink targets outside the supplied namespace.
    match std::fs::symlink_metadata(host) {
        Ok(metadata) if metadata.is_file() => files.with_host_files_using(
            std::collections::BTreeMap::from([(path.into(), host.to_path_buf())]),
            open_installed_backing,
        ),
        Ok(_) => Ok(files),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(files),
        Err(error) => Err(error),
    }
}

#[cfg(any(target_os = "macos", test))]
fn open_installed_backing(host: &std::path::Path) -> io::Result<Arc<HostFileSource>> {
    Files::open_host_backing(host)
        .map(HostFileSource::for_darwin_installed)
        .map(Arc::new)
}

#[cfg(any(target_os = "macos", test))]
fn overlaps_executable(path: &str, executable: Option<&str>) -> bool {
    let descends = |child: &str, parent: &str| {
        child
            .strip_prefix(parent)
            .is_some_and(|tail| tail.starts_with('/'))
    };
    // The main executable is inserted after native runtime selection.
    executable.is_some_and(|image| image == path || descends(image, path) || descends(path, image))
}

#[cfg(any(target_os = "macos", test))]
fn select_shell_variant(
    files: Files,
    root: &std::path::Path,
    executable: Option<&str>,
) -> io::Result<Files> {
    if overlaps_executable(SHELL_SELECTOR, executable) {
        return Ok(files);
    }
    // The installed /bin/sh wrapper recognizes these guest paths. Retain
    // the link bytes. The destination is resolved inside the guest namespace.
    let host = root.join(SHELL_SELECTOR.trim_start_matches('/'));
    let Ok(target) = std::fs::read_link(host) else {
        return Ok(files);
    };
    match target.to_str() {
        Some(target @ ("/bin/bash" | "/bin/dash" | "/bin/zsh")) => files
            .with_native_symlink(SHELL_SELECTOR, target)
            .map_err(io::Error::other),
        _ => Ok(files),
    }
}

#[cfg(any(target_os = "macos", test))]
fn select(
    files: &Files,
    dyld: &std::path::Path,
    directories: &[std::path::PathBuf],
) -> io::Result<Files> {
    use rax_user_core::mm::PageSource;
    use std::collections::BTreeMap;
    use std::sync::{Mutex, Weak};

    type Backings = BTreeMap<(u64, u64), Weak<HostFileSource>>;
    static INSTALLED_BACKINGS: Mutex<Backings> = Mutex::new(BTreeMap::new());

    let mut selected = BTreeMap::new();
    if files.lookup("/usr/lib/dyld").is_err() {
        selected.insert("/usr/lib/dyld".to_string(), dyld.to_path_buf());
    }
    let mut count = 0;
    for directory in directories {
        let entries = match std::fs::read_dir(directory) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        for entry in entries {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if !name.starts_with("dyld_shared_cache_")
                || name.ends_with(".map")
                || name.ends_with(".atlas")
            {
                continue;
            }
            if !entry.file_type()?.is_file() {
                continue;
            }
            count += 1;
            if count > 256 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "native Darwin runtime exceeds 256 cache files",
                ));
            }
            let host = entry.path();
            // dyld probes the system directory as well as the Cryptex path.
            // Aliases retain one file handle and have distinct guest inode keys.
            let mut paths = vec![format!("/System/Library/dyld/{name}")];
            // A native Windows path has no meaning in the POSIX guest namespace.
            // The generic selection fixture still uses the explicit guest alias.
            if let Some(guest) = host.to_str().filter(|path| path.starts_with('/')) {
                paths.push(guest.to_owned());
            }
            for path in paths {
                if files.lookup(&path).is_err() {
                    selected.insert(path, host.clone());
                }
            }
        }
    }
    if count == 0 {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "no native Darwin shared cache files found",
        ));
    }
    let mut backings = INSTALLED_BACKINGS
        .lock()
        .map_err(|_| io::Error::other("Darwin runtime backing table is poisoned"))?;
    backings.retain(|_, source| source.strong_count() != 0);
    files.with_host_files_using(selected, |host| {
        // Open through this selection's path before sharing. A replaced file
        // gets its own backing, and a weak entry never keeps a descriptor open.
        let source = open_installed_backing(host)?;
        let identity = source.identity();
        let entry = backings.entry((identity.dev, identity.ino)).or_default();
        if let Some(existing) = entry.upgrade() {
            return Ok(existing);
        }
        *entry = Arc::downgrade(&source);
        Ok(source)
    })
}

#[cfg(test)]
mod tests;
