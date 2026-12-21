//! POSIX guest files selected by an embedder and optional session workspaces.
//!
//! File keys are canonical absolute UTF-8 guest paths. Directories are inferred;
//! supplied entries are read-only and have no unselected host fallback. Directory
//! roots allow on-demand lookup; their host symlinks must target selected roots.
//! Open files can back entries without copying their entire contents. Lookup
//! walks components before interpreting `..`, so `/file/../other` is `NotDirectory`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::mm::HostFileSource;

mod entry;
mod error;
mod roots;
#[cfg(any(
    target_os = "linux",
    target_os = "macos",
    test,
    feature = "test-instrumentation"
))]
pub mod terminfo;
#[cfg(any(
    target_os = "linux",
    target_os = "macos",
    test,
    feature = "test-instrumentation"
))]
pub mod timezone;
mod workspace;

pub use entry::Device;
pub use entry::{Entry, Kind};
use roots::Roots;
pub use workspace::Capacity as WorkspaceCapacity;
pub use workspace::{
    DARWIN_GUEST_OWNER, EntryKind as WorkspaceEntryKind, LinuxAccess, MAX_XATTR_VALUE,
    RESOURCE_FORK, SetTime as WorkspaceSetTime, SetXattr, TimeUpdate as WorkspaceTimeUpdate,
    Timestamp as WorkspaceTimestamp, Timestamps as WorkspaceTimestamps, Xattrs,
};
pub use workspace::{Directory as WorkspaceDirectory, WorkspaceFile, WorkspaceSocket};
use workspace::{Node, Workspace};
pub use workspace::{Rename as WorkspaceRename, WorkspaceFlavor};

const TEMP_DIRECTORY: &str = "/tmp";

/// Canonical paths and types changed by a committed rename.
pub struct WorkspaceRenameResult {
    pub old_path: String,
    pub new_path: String,
    pub source: WorkspaceEntryKind,
    pub target: Option<WorkspaceEntryKind>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum MissingLast {
    Reject,
    File,
    Directory,
}

enum WalkEnd {
    Found(Entry),
    Missing { parent: Entry },
}

#[derive(Clone, Copy)]
struct WalkOptions<'a> {
    policy: LinkPolicy,
    access: Option<WorkspaceAccess<'a>>,
    missing_last: MissingLast,
    beneath: Option<(&'a str, &'a Entry)>,
}

impl WalkEnd {
    fn found(self) -> Result<Entry, Error> {
        match self {
            Self::Found(entry) => Ok(entry),
            Self::Missing { .. } => Err(Error::NotFound),
        }
    }
}

/// Maximum path bytes, including the terminating NUL in a guest syscall.
pub const PATH_MAX: usize = 4096;
/// Maximum UTF-8 bytes in one guest filename component.
pub const NAME_MAX: usize = 255;

pub use error::Error;

/// A closed namespace. Clones share copied bytes or selected read-only handles.
#[derive(Clone, Debug)]
pub struct Files {
    entries: Arc<BTreeMap<String, Entry>>,
    caller_roots: Option<Arc<Roots>>,
    native_libraries: Option<Arc<Roots>>,
    workspace: Option<Arc<Workspace>>,
}
impl Default for Files {
    fn default() -> Self {
        Self::new(BTreeMap::new()).expect("empty supplied namespace is valid")
    }
}

fn validate(path: &str) -> Result<(), Error> {
    if path.is_empty() {
        return Err(Error::NotFound);
    }
    if path.len() >= PATH_MAX || path.split('/').any(|component| component.len() > NAME_MAX) {
        return Err(Error::TooLong);
    }
    if !path.starts_with('/') || path.as_bytes().contains(&0) {
        return Err(Error::InvalidPath);
    }
    Ok(())
}

fn workspace_name(path: &str) -> &str {
    path.rsplit('/').next().expect("guest path components")
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LinkPolicy {
    Follow,
    NoFollowLast,
    NoFollowAny,
    NoFollowAncestors,
}

pub struct WorkspaceCloneDestination<'a> {
    pub path: &'a str,
    pub policy: LinkPolicy,
    pub search_from: Option<(&'a str, &'a Arc<WorkspaceDirectory>)>,
    pub ids: (u32, u32),
    pub copy_owner: bool,
}

type WorkspaceAccess<'a> = ((u32, u32), &'a [u32]);

/// A relative walk anchored at its held guest directory.
#[derive(Clone, Copy)]
pub struct Beneath<'a> {
    pub relative: &'a str,
    pub base: &'a str,
    pub directory: Option<&'a Arc<WorkspaceDirectory>>,
    pub search_granted: bool,
}

/// Form an absolute guest path while preserving a removed base directory's
/// identity. Only dot and dot-dot can traverse a detached directory. The
/// optional entry is present when the path still ends at a detached directory.
pub fn relative_workspace_path(
    base: &str,
    directory: Option<&Arc<WorkspaceDirectory>>,
    path: &str,
    ids: (u32, u32),
    groups: &[u32],
) -> Result<(String, Option<Entry>), Error> {
    let mut rest = path;
    let mut directory = directory.cloned();
    while let Some(detached) = directory.as_ref().filter(|directory| !directory.linked()) {
        rest = rest.trim_start_matches('/');
        if rest.is_empty() {
            return Ok((
                detached.path()?,
                Some(Entry {
                    ino: detached.ino,
                    kind: Kind::WorkspaceDirectory(detached.clone()),
                }),
            ));
        }
        if !detached.permits(1, ids, groups) {
            return Err(Error::AccessDenied);
        }
        let (name, tail) = rest.split_once('/').unwrap_or((rest, ""));
        match name {
            "." => {}
            ".." => {
                directory = detached.parent();
            }
            _ => return Err(Error::NotFound),
        }
        rest = tail;
    }
    let base = match directory {
        Some(dir) => dir.path()?,
        None => base.to_owned(),
    };
    if rest.is_empty() {
        Ok((base, None))
    } else {
        Ok((format!("{}/{rest}", base.trim_end_matches('/')), None))
    }
}

impl Files {
    /// File keys must be canonical: absolute, no empty, `.` or `..` components,
    /// no trailing slash. Reject file/directory collisions before publication.
    /// For N final entries, K stored key bytes and maximum key length L,
    /// construction is bounded by O(K L log(N+1)) time and O(K+N) space.
    /// Payload bytes remain shared.
    pub fn new(files: BTreeMap<String, Arc<[u8]>>) -> Result<Self, Error> {
        Self::from_kinds(
            files
                .into_iter()
                .map(|(path, bytes)| (path, Kind::File(bytes)))
                .collect(),
        )
    }

    fn from_kinds(files: BTreeMap<String, Kind>) -> Result<Self, Error> {
        let mut entries = BTreeMap::new();
        entries.insert(
            "/".to_string(),
            Entry {
                ino: 0,
                kind: Kind::Directory,
            },
        );
        for (path, kind) in files {
            validate(&path)?;
            let components: Vec<_> = path[1..].split('/').collect();
            if components
                .iter()
                .any(|c| c.is_empty() || *c == "." || *c == "..")
            {
                return Err(Error::InvalidPath);
            }
            let mut parent = String::new();
            for component in &components[..components.len() - 1] {
                parent.push('/');
                parent.push_str(component);
                match entries.get(&parent) {
                    Some(entry) if !entry.is_dir() => return Err(Error::Exists),
                    Some(_) => {}
                    None => {
                        entries.insert(
                            parent.clone(),
                            Entry {
                                ino: 0,
                                kind: Kind::Directory,
                            },
                        );
                    }
                }
            }
            if entries.insert(path, Entry { ino: 0, kind }).is_some() {
                return Err(Error::Exists);
            }
        }
        for (index, entry) in entries.values_mut().enumerate() {
            entry.ino = 0x5241_5900 + index as u64;
        }
        Ok(Self {
            entries: Arc::new(entries),
            caller_roots: None,
            native_libraries: None,
            workspace: None,
        })
    }

    /// Produces a new namespace with an additional file. Used to include the
    /// executable itself before starting a process; existing paths are refused.
    pub fn with_file(&self, path: String, bytes: Arc<[u8]>) -> Result<Self, Error> {
        self.with_kind(path, Kind::File(bytes))
    }

    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        test,
        feature = "test-instrumentation"
    ))]
    pub fn with_device(&self, device: Device) -> Result<Self, Error> {
        let (path, kind) = match device {
            Device::Null => ("/dev/null", Kind::NullDevice),
            Device::Zero => ("/dev/zero", Kind::ZeroDevice),
            Device::Urandom => ("/dev/urandom", Kind::UrandomDevice),
        };
        if self.caller_roots.as_ref().is_some_and(|roots| {
            roots
                .paths()
                .any(|root| root == "/" || root == "/dev" || root == path)
        }) {
            return Ok(self.clone());
        }
        match self.lookup(path) {
            Err(Error::NotFound) => self.with_kind(path.into(), kind),
            Ok(_) | Err(Error::NotDirectory) => Ok(self.clone()),
            Err(error) => Err(error),
        }
    }

    /// Add an installed link whose absolute target is resolved in the guest.
    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        test,
        feature = "test-instrumentation"
    ))]
    pub fn with_native_symlink(&self, path: &str, target: &str) -> Result<Self, Error> {
        validate(target)?;
        if self.default_runtime_entry_available(path, Some(target.as_bytes()))? {
            return self.with_kind(path.into(), Kind::Symlink(Arc::from(target.as_bytes())));
        }
        Ok(self.clone())
    }

    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        test,
        feature = "test-instrumentation"
    ))]
    pub fn default_runtime_entry_available(
        &self,
        path: &str,
        known_native_link: Option<&[u8]>,
    ) -> Result<bool, Error> {
        if self.caller_roots.as_ref().is_some_and(|roots| {
            roots.paths().any(|root| {
                root == "/"
                    || root == path
                    || path
                        .strip_prefix(root)
                        .is_some_and(|tail| tail.starts_with('/'))
            })
        }) {
            return Ok(false);
        }
        match self.lookup_with_follow(path, false) {
            Err(Error::NotFound) => Ok(true),
            Ok((_, entry)) => Ok(known_native_link.is_some_and(|target| {
                !self.entries.contains_key(path)
                    && entry.link_target() == Some(target)
                    && self
                        .native_libraries
                        .as_ref()
                        .is_some_and(|roots| roots.owns(&entry))
            })),
            Err(Error::NotDirectory) => Ok(false),
            Err(error) => Err(error),
        }
    }

    #[cfg(any(target_os = "macos", test, feature = "test-instrumentation"))]
    pub fn with_darwin_descriptor_names(&self) -> Result<Self, Error> {
        let mut names = Vec::new();
        if self.default_runtime_entry_available("/dev/fd", None)? {
            names.push(("/dev/fd".into(), Kind::DarwinDescriptorDirectory));
        }
        for (path, target) in [
            ("/dev/stdin", b"fd/0".as_slice()),
            ("/dev/stdout", b"fd/1".as_slice()),
            ("/dev/stderr", b"fd/2".as_slice()),
        ] {
            if self.default_runtime_entry_available(path, None)? {
                names.push((path.into(), Kind::Symlink(Arc::from(target))));
            }
        }
        if names.is_empty() {
            return Ok(self.clone());
        }
        self.with_kinds(names)
    }

    /// Resolve a failed ordinary lookup through the guest's own /dev/fd
    /// directory. Only the owning Darwin process can resolve the number.
    pub fn darwin_descriptor_number(
        &self,
        path: &str,
        policy: LinkPolicy,
        ids: (u32, u32),
        search_from: Option<(&str, &Arc<WorkspaceDirectory>)>,
    ) -> Option<i32> {
        if !self
            .entries
            .get("/dev/fd")
            .is_some_and(|entry| matches!(entry.kind, Kind::DarwinDescriptorDirectory))
        {
            return None;
        }
        let mut links_left = self.symlink_limit();
        let (path, end) = self
            .walk(
                path,
                policy,
                &mut links_left,
                Some((ids, &[])),
                MissingLast::Directory,
                search_from,
            )
            .ok()?;
        Self::descriptor_at_end(&path, end)
    }

    pub fn darwin_descriptor_number_beneath(
        &self,
        scope: Beneath<'_>,
        policy: LinkPolicy,
        ids: (u32, u32),
    ) -> Option<i32> {
        let (path, end) = self
            .walk_beneath(scope, policy, ids, MissingLast::Directory)
            .ok()?;
        Self::descriptor_at_end(&path, end)
    }

    fn descriptor_at_end(path: &str, end: WalkEnd) -> Option<i32> {
        let WalkEnd::Missing { parent } = end else {
            return None;
        };
        if !matches!(parent.kind, Kind::DarwinDescriptorDirectory) {
            return None;
        }
        let number = path.rsplit_once('/')?.1;
        if !number.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        number.parse().ok()
    }

    /// Select exactly one host file as read-only guest backing. No host path is
    /// exposed to the guest and missing guest names never trigger host lookup.
    /// The open handle remains shared across clones and namespace extensions.
    /// Backing bytes are live, not a snapshot: external in-place writes/truncation
    /// remain observable. Atomic pathname replacement does not retarget the handle.
    pub fn with_host_file(&self, path: String, host: &std::path::Path) -> std::io::Result<Self> {
        self.with_host_files(BTreeMap::from([(path, host.to_path_buf())]))
    }

    /// Atomically extend a namespace with caller-selected read-only host files.
    /// Aliases of the same supplied host path share one open handle.
    pub fn with_host_files(
        &self,
        selected: BTreeMap<String, std::path::PathBuf>,
    ) -> std::io::Result<Self> {
        self.with_host_files_using(selected, |host| Self::open_host_backing(host).map(Arc::new))
    }

    pub fn open_host_backing(host: &std::path::Path) -> std::io::Result<HostFileSource> {
        let mut options = std::fs::OpenOptions::new();
        options.read(true);
        // A caller-selected FIFO must be rejected rather than blocking open.
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NONBLOCK);
        }
        let file = options.open(host)?;
        if !file.metadata()?.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "guest backing must be a regular file",
            ));
        }
        HostFileSource::new(file)
    }

    pub fn with_host_files_using(
        &self,
        selected: BTreeMap<String, std::path::PathBuf>,
        mut open: impl FnMut(&std::path::Path) -> std::io::Result<Arc<HostFileSource>>,
    ) -> std::io::Result<Self> {
        let mut files: BTreeMap<_, _> = self
            .entries
            .iter()
            .filter_map(|(path, entry)| {
                (!entry.is_dir() || matches!(entry.kind, Kind::DarwinDescriptorDirectory))
                    .then(|| (path.clone(), entry.kind.clone()))
            })
            .collect();
        let mut sources: BTreeMap<std::path::PathBuf, Arc<HostFileSource>> = BTreeMap::new();
        for (path, host) in selected {
            if self.entries.contains_key(&path) {
                return Err(std::io::Error::other(Error::Exists));
            }
            let source = if let Some(source) = sources.get(&host) {
                source.clone()
            } else {
                let source = open(&host)?;
                sources.insert(host, source.clone());
                source
            };
            files.insert(path, Kind::Backed(source));
        }
        let mut next = Self::from_kinds(files).map_err(std::io::Error::other)?;
        next.caller_roots = self.caller_roots.clone();
        next.native_libraries = self.native_libraries.clone();
        next.workspace = self.workspace.clone();
        next.restore_roots().map_err(std::io::Error::other)?;
        Ok(next)
    }

    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        test,
        feature = "test-instrumentation"
    ))]
    pub fn with_selected_backings(
        &self,
        files: BTreeMap<String, Arc<HostFileSource>>,
    ) -> Result<Self, Error> {
        if files.is_empty() {
            return Ok(self.clone());
        }
        self.with_kinds(
            files
                .into_iter()
                .map(|(path, source)| (path, Kind::Backed(source))),
        )
    }

    fn with_kind(&self, path: String, kind: Kind) -> Result<Self, Error> {
        self.with_kinds([(path, kind)])
    }

    fn with_kinds(
        &self,
        additions: impl IntoIterator<Item = (String, Kind)>,
    ) -> Result<Self, Error> {
        let mut files: BTreeMap<_, _> = self
            .entries
            .iter()
            .filter_map(|(path, entry)| {
                (!entry.is_dir() || matches!(entry.kind, Kind::DarwinDescriptorDirectory))
                    .then(|| (path.clone(), entry.kind.clone()))
            })
            .collect();
        for (path, kind) in additions {
            if self.entries.contains_key(&path) {
                return Err(Error::Exists);
            }
            files.insert(path, kind);
        }
        let mut next = Self::from_kinds(files)?;
        next.caller_roots = self.caller_roots.clone();
        next.native_libraries = self.native_libraries.clone();
        next.workspace = self.workspace.clone();
        next.restore_roots()?;
        Ok(next)
    }

    /// Select read-only library directory roots. Missing names outside these
    /// roots still have no host fallback. Symlink targets must stay within the
    /// union of canonical selected roots. Explicit files take precedence.
    /// Exact guest spelling is checked against host directory entries. Linux
    /// search-only directories retain native name lookup if listing is denied.
    pub fn with_host_roots(
        &self,
        roots: BTreeMap<String, std::path::PathBuf>,
    ) -> std::io::Result<Self> {
        if self.caller_roots.is_some() {
            return Err(std::io::Error::other(Error::Exists));
        }
        let mut next = self.clone();
        next.caller_roots = Some(Arc::new(Roots::new(roots, roots::Origin::CALLER)?));
        next.restore_roots().map_err(std::io::Error::other)?;
        Ok(next)
    }

    /// Add installed native library mounts behind explicit entries and caller mounts.
    #[cfg(any(target_os = "macos", test, feature = "test-instrumentation"))]
    pub fn with_native_library_roots(
        &self,
        roots: BTreeMap<String, std::path::PathBuf>,
        accept: Option<roots::AcceptFile>,
        confined_mounts: &'static [&'static str],
        mounts_omitting_unreadable_files: &'static [&'static str],
    ) -> std::io::Result<Self> {
        self.with_library_roots(
            roots,
            roots::Origin::darwin_installed(
                accept,
                confined_mounts,
                mounts_omitting_unreadable_files,
            ),
        )
    }

    #[cfg(any(target_os = "linux", test, feature = "test-instrumentation"))]
    pub fn with_linux_library_roots(
        &self,
        roots: BTreeMap<String, std::path::PathBuf>,
        accept: Option<roots::AcceptFile>,
        confined_mounts: &'static [&'static str],
        jointly_confined_mounts: &'static [&'static str],
    ) -> std::io::Result<Self> {
        self.with_library_roots(
            roots,
            roots::Origin::linux_installed(accept, confined_mounts, jointly_confined_mounts),
        )
    }

    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        test,
        feature = "test-instrumentation"
    ))]
    fn with_library_roots(
        &self,
        mut roots: BTreeMap<String, std::path::PathBuf>,
        origin: roots::Origin,
    ) -> std::io::Result<Self> {
        if self.native_libraries.is_some() {
            return Ok(self.clone());
        }
        let mut blocked = Vec::new();
        for path in roots.keys() {
            // A supplied file or caller mount can occupy this mount point
            // or one of its ancestors.
            let mut ancestor = path.as_str();
            while !ancestor.is_empty() {
                match self.entry(ancestor, true) {
                    Ok(entry) => {
                        if !entry.is_dir() {
                            blocked.push(path.clone());
                        }
                        break;
                    }
                    Err(Error::NotDirectory) => {
                        blocked.push(path.clone());
                        break;
                    }
                    Err(Error::NotFound) => {}
                    Err(error) => return Err(std::io::Error::other(error)),
                }
                let Some((parent, _)) = ancestor.rsplit_once('/') else {
                    break;
                };
                ancestor = parent;
            }
        }
        for path in blocked {
            roots.remove(&path);
        }
        if roots.is_empty() {
            return Ok(self.clone());
        }
        let mut next = self.clone();
        next.native_libraries = Some(Arc::new(Roots::new(roots, origin)?));
        next.restore_roots().map_err(std::io::Error::other)?;
        Ok(next)
    }

    fn restore_roots(&mut self) -> Result<(), Error> {
        let entries = Arc::make_mut(&mut self.entries);
        for roots in self.caller_roots.iter().chain(&self.native_libraries) {
            for root in roots.paths() {
                let mut parent = String::new();
                for component in root.split('/').filter(|s| !s.is_empty()) {
                    parent.push('/');
                    parent.push_str(component);
                    match entries.get(&parent) {
                        Some(entry) if !entry.is_dir() => return Err(Error::Exists),
                        Some(_) => {}
                        None => {
                            entries.insert(
                                parent.clone(),
                                Entry {
                                    ino: roots.directory_ino(&parent)?,
                                    kind: Kind::Directory,
                                },
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Enable ephemeral storage for closed native-runtime sessions.
    /// Explicit files and mounts retain their contents and precedence.
    pub fn with_temp_workspace(&self, flavor: WorkspaceFlavor) -> Self {
        Self {
            workspace: Some(Arc::new(Workspace::new(flavor))),
            ..self.clone()
        }
    }

    pub fn fresh_session(&self) -> Self {
        if let Some(workspace) = &self.workspace {
            self.with_temp_workspace(workspace.flavor)
        } else {
            self.clone()
        }
    }

    pub fn has_workspace(&self) -> bool {
        self.workspace.is_some()
    }

    fn workspace_root(&self, path: &str) -> Option<&Arc<WorkspaceDirectory>> {
        self.workspace
            .as_ref()?
            .roots()
            .find(|root| root.root_path == path)
            .filter(|_| self.workspace_at(path).is_some())
            .filter(|_| self.entries.get(path).is_none_or(Entry::is_dir))
    }

    /// The first visible scratch mount, used as the canonical Darwin volume.
    pub fn workspace_mount(&self) -> Option<&str> {
        self.workspace.as_ref()?.roots().find_map(|root| {
            let path = root.root_path;
            self.workspace_root(path)?;
            let (parent, _) = path.rsplit_once('/')?;
            let parent = if parent.is_empty() { "/" } else { parent };
            let (resolved, entry) = self.lookup(parent).ok()?;
            (resolved == parent && entry.is_dir()).then_some(path)
        })
    }

    pub fn create_workspace_detached(
        &self,
        display_path: String,
        mode: u32,
        owner: (u32, u32),
    ) -> Result<Entry, Error> {
        let workspace = self.workspace.as_ref().ok_or(Error::ReadOnly)?;
        let file = workspace.create_detached(display_path, mode, owner)?;
        Ok(Entry {
            ino: file.ino(),
            kind: Kind::Workspace(file),
        })
    }

    pub fn create_workspace_tmpfile(
        &self,
        directory: &Arc<WorkspaceDirectory>,
        mode: u32,
        ids: (u32, u32),
        groups: &[u32],
        exclusive: bool,
    ) -> Result<Entry, Error> {
        let workspace = self.workspace.as_ref().ok_or(Error::ReadOnly)?;
        let file = workspace.create_tmpfile(directory, mode, ids, groups, exclusive)?;
        Ok(Entry {
            ino: file.ino(),
            kind: Kind::Workspace(file),
        })
    }

    pub fn workspace_capacity(&self) -> Result<WorkspaceCapacity, Error> {
        self.workspace.as_ref().ok_or(Error::ReadOnly)?.capacity()
    }

    fn workspace_at(&self, path: &str) -> Option<&Workspace> {
        self.workspace.as_deref().filter(|_| {
            !self
                .caller_roots
                .iter()
                .chain(&self.native_libraries)
                .flat_map(|mounts| mounts.paths())
                .any(|mount| {
                    mount == "/"
                        || path == mount
                        || path
                            .strip_prefix(mount)
                            .is_some_and(|tail| tail.starts_with('/'))
                })
        })
    }

    fn workspace_destination(
        &self,
        path: &str,
        ids: (u32, u32),
        groups: &[u32],
    ) -> Result<(&Workspace, String, Arc<WorkspaceDirectory>), Error> {
        validate(path)?;
        let (parent, name) = path.rsplit_once('/').expect("validated absolute path");
        if name.is_empty() {
            return Err(Error::IsDirectory);
        }
        let parent = if parent.is_empty() { "/" } else { parent };
        let (parent, entry) = self.lookup_for_guest(parent, LinkPolicy::Follow, ids, groups)?;
        if !entry.is_dir() {
            return Err(Error::NotDirectory);
        }
        if matches!(name, "." | "..") {
            return Err(Error::Exists);
        }
        let directory = entry.workspace_directory().ok_or(Error::ReadOnly)?.clone();
        if !directory.permits(3, ids, groups) {
            return Err(Error::AccessDenied);
        }
        let path = format!("{parent}/{name}");
        let workspace = self.workspace_at(&path).ok_or(Error::ReadOnly)?;
        Ok((workspace, path, directory))
    }

    pub fn create_workspace_file(
        &self,
        path: &str,
        mode: u32,
        ids: (u32, u32),
        groups: &[u32],
        exclusive: bool,
    ) -> Result<(String, Entry), Error> {
        let (path, entry, _) =
            self.create_workspace_file_with_status(path, mode, ids, groups, exclusive)?;
        Ok((path, entry))
    }

    pub fn create_workspace_file_with_status(
        &self,
        path: &str,
        mode: u32,
        ids: (u32, u32),
        groups: &[u32],
        exclusive: bool,
    ) -> Result<(String, Entry, bool), Error> {
        let (workspace, path, directory) = self.workspace_destination(path, ids, groups)?;
        self.publish_workspace_file(workspace, path, &directory, mode, ids, exclusive)
    }

    fn publish_workspace_file(
        &self,
        workspace: &Workspace,
        path: String,
        directory: &Arc<WorkspaceDirectory>,
        mode: u32,
        ids: (u32, u32),
        exclusive: bool,
    ) -> Result<(String, Entry, bool), Error> {
        if self.entries.contains_key(&path) {
            return Err(if exclusive {
                Error::Exists
            } else {
                Error::ReadOnly
            });
        }
        let owner = directory.child_owner(workspace.flavor, ids);
        let name = workspace_name(&path);
        let (file, created) =
            workspace.create(name.to_owned(), mode, owner, exclusive, directory)?;
        Ok((
            path,
            Entry {
                ino: file.ino(),
                kind: Kind::Workspace(file),
            },
            created,
        ))
    }

    pub fn create_workspace_socket(
        &self,
        path: &str,
        mode: u32,
        ids: (u32, u32),
        groups: &[u32],
    ) -> Result<Arc<WorkspaceSocket>, Error> {
        validate(path)?;
        let name = path.trim_end_matches('/');
        match self.lookup_for_guest(
            if name.is_empty() { path } else { name },
            LinkPolicy::NoFollowLast,
            ids,
            groups,
        ) {
            Ok(_) => return Err(Error::Exists),
            Err(Error::NotFound) => {}
            Err(error) => return Err(error),
        }
        if path.ends_with('/') {
            return Err(Error::NotFound);
        }
        let (workspace, path, directory) = self.workspace_destination(path, ids, groups)?;
        let owner = directory.child_owner(workspace.flavor, ids);
        workspace.create_socket(&directory, workspace_name(&path), mode, owner)
    }

    pub fn create_workspace_directory(
        &self,
        path: &str,
        mode: u32,
        ids: (u32, u32),
        groups: &[u32],
    ) -> Result<(String, u64), Error> {
        validate(path)?;
        let name_path = path.trim_end_matches('/');
        if name_path.is_empty() {
            return Err(Error::Exists);
        }
        let flavor = self.workspace.as_ref().ok_or(Error::ReadOnly)?.flavor;
        let lookup_path = if flavor == WorkspaceFlavor::Darwin {
            path
        } else {
            name_path
        };
        match self.lookup_for_guest(lookup_path, LinkPolicy::NoFollowLast, ids, groups) {
            Ok(_) => return Err(Error::Exists),
            Err(Error::NotFound) => {}
            Err(error) => return Err(error),
        }
        let resolved;
        let name_path = if flavor == WorkspaceFlavor::Darwin && path.ends_with('/') {
            resolved = self.resolve_create_path(path, ids, groups, MissingLast::Directory)?;
            &resolved
        } else {
            name_path
        };
        let (workspace, path, directory) = self.workspace_destination(name_path, ids, groups)?;
        let owner = directory.child_owner(flavor, ids);
        let mode = match flavor {
            WorkspaceFlavor::Linux => (mode & 0o1777) | (directory.attributes.mode() & 0o2000),
            WorkspaceFlavor::Darwin => mode & 0o777,
        };
        let ino = workspace.create_directory(
            workspace_name(&path).to_owned(),
            mode,
            owner,
            &directory,
        )?;
        Ok((path, ino))
    }

    pub fn create_workspace_symlink(
        &self,
        path: &str,
        target: Vec<u8>,
        umask: u32,
        ids: (u32, u32),
        groups: &[u32],
    ) -> Result<String, Error> {
        let flavor = self.workspace.as_ref().ok_or(Error::ReadOnly)?.flavor;
        if target.is_empty() && flavor == WorkspaceFlavor::Linux {
            return Err(Error::NotFound);
        }
        validate(path)?;
        let trimmed = path.trim_end_matches('/');
        let lookup_path = if flavor == WorkspaceFlavor::Linux && !trimmed.is_empty() {
            trimmed
        } else {
            path
        };
        match self.lookup_for_guest(lookup_path, LinkPolicy::NoFollowLast, ids, groups) {
            Ok(_) => return Err(Error::Exists),
            Err(Error::NotFound) => {}
            Err(error) => return Err(error),
        }
        if path.ends_with('/') {
            return Err(Error::NotFound);
        }
        let (workspace, name, directory) = self.workspace_destination(path, ids, groups)?;
        let owner = directory.child_owner(flavor, ids);
        let mode = match flavor {
            WorkspaceFlavor::Linux => 0o777,
            WorkspaceFlavor::Darwin => 0o777 & !umask,
        };
        workspace.create_symlink(
            workspace_name(&name).into(),
            target,
            mode,
            owner,
            &directory,
        )?;
        Ok(name)
    }

    pub fn unlink_workspace_file(
        &self,
        path: &str,
        ids: (u32, u32),
        groups: &[u32],
    ) -> Result<(String, WorkspaceEntryKind), Error> {
        validate(path)?;
        let trailing_slash = path.ends_with('/');
        let name = path.trim_end_matches('/');
        let darwin = self
            .workspace
            .as_ref()
            .is_some_and(|ws| ws.flavor == WorkspaceFlavor::Darwin);
        let (path, entry) = self.lookup_for_guest(
            if darwin || name.is_empty() {
                path
            } else {
                name
            },
            LinkPolicy::NoFollowLast,
            ids,
            groups,
        )?;
        if !entry.is_dir() && trailing_slash {
            return Err(Error::NotDirectory);
        }
        if entry.is_dir() {
            return Err(Error::IsDirectory);
        }
        if entry.workspace_leaf_links().is_none() {
            return Err(Error::ReadOnly);
        }
        let (workspace, path, directory) = self.workspace_destination(&path, ids, groups)?;
        let kind = workspace.unlink(workspace_name(&path), ids.0, &directory)?;
        Ok((path, kind))
    }

    pub fn clone_workspace_leaf(
        &self,
        source: &Entry,
        target: WorkspaceCloneDestination<'_>,
        opened_for_read: bool,
    ) -> Result<(), Error> {
        let source = match &source.kind {
            Kind::Workspace(file) => Node::File(file.clone()),
            Kind::WorkspaceSymlink(link) => Node::Symlink(link.clone()),
            Kind::WorkspaceDirectory(_) => return Err(Error::IsDirectory),
            Kind::Directory | Kind::File(_) | Kind::Backed(_) | Kind::Symlink(_) => {
                return Err(Error::CrossDevice);
            }
            _ => return Err(Error::NotRegular),
        };
        let mut links_left = self.symlink_limit();
        let (path, end) = self.walk(
            target.path,
            target.policy,
            &mut links_left,
            Some((target.ids, &[])),
            MissingLast::File,
            target.search_from,
        )?;
        let WalkEnd::Missing { parent } = end else {
            return Err(Error::Exists);
        };
        let directory = parent.workspace_directory().ok_or(Error::CrossDevice)?;
        let workspace = self.workspace_at(&path).ok_or(Error::CrossDevice)?;
        if !directory.permits(2, target.ids, &[]) {
            return Err(Error::AccessDenied);
        }
        workspace.clone_leaf(
            &source,
            directory,
            workspace_name(&path).into(),
            target.ids,
            target.copy_owner,
            opened_for_read,
        )
    }

    pub fn link_workspace_entry(
        &self,
        source: Entry,
        path: &str,
        ids: (u32, u32),
        groups: &[u32],
    ) -> Result<(), Error> {
        let source = match source.kind {
            Kind::Workspace(file) => Node::File(file),
            Kind::WorkspaceSocket(socket) => Node::Socket(socket),
            Kind::WorkspaceSymlink(link) => Node::Symlink(link),
            Kind::Directory | Kind::WorkspaceDirectory(_) => {
                return Err(Error::PermissionDenied);
            }
            _ => return Err(Error::CrossDevice),
        };
        validate(path)?;
        let linux = self
            .workspace
            .as_ref()
            .is_some_and(|ws| ws.flavor == WorkspaceFlavor::Linux);
        let lookup = if linux && !path.trim_end_matches('/').is_empty() {
            path.trim_end_matches('/')
        } else {
            path
        };
        match self.lookup_for_guest(lookup, LinkPolicy::NoFollowLast, ids, groups) {
            Ok(_) => return Err(Error::Exists),
            Err(Error::NotFound) => {}
            Err(error) => return Err(error),
        }
        if path.ends_with('/') {
            return Err(Error::NotFound);
        }
        let (workspace, path, directory) = self.workspace_destination(path, ids, groups)?;
        workspace.link(
            &source,
            &directory,
            workspace_name(&path).into(),
            ids,
            groups,
        )
    }

    pub fn remove_workspace_directory(
        &self,
        path: &str,
        ids: (u32, u32),
        groups: &[u32],
    ) -> Result<(String, u64), Error> {
        validate(path)?;
        let trimmed = path.trim_end_matches('/');
        if trimmed.is_empty() {
            return Err(Error::Busy);
        }
        match trimmed.rsplit('/').next() {
            Some(".") => return Err(Error::InvalidPath),
            Some("..") => {
                return Err(
                    if self
                        .workspace
                        .as_ref()
                        .is_some_and(|ws| ws.flavor == WorkspaceFlavor::Linux)
                    {
                        Error::NotEmpty
                    } else {
                        Error::InvalidPath
                    },
                );
            }
            _ => {}
        }
        let darwin = self
            .workspace
            .as_ref()
            .is_some_and(|ws| ws.flavor == WorkspaceFlavor::Darwin);
        let lookup = if darwin { path } else { trimmed };
        let (path, entry) = self.lookup_for_guest(lookup, LinkPolicy::NoFollowLast, ids, groups)?;
        if !entry.is_dir() {
            return Err(Error::NotDirectory);
        }
        if entry.workspace_directory().is_none() || self.workspace_root(&path).is_some() {
            return Err(Error::ReadOnly);
        }
        let (workspace, path, directory) = self.workspace_destination(&path, ids, groups)?;
        let ino = workspace.remove_directory(workspace_name(&path), ids.0, &directory)?;
        Ok((path, ino))
    }

    /// Rename workspace entries atomically, retaining open inode identities.
    pub fn rename_workspace_entry(
        &self,
        from: &str,
        to: &str,
        ids: (u32, u32),
        groups: &[u32],
        how: WorkspaceRename,
    ) -> Result<Option<WorkspaceRenameResult>, Error> {
        validate(from)?;
        validate(to)?;
        let old = from.trim_end_matches('/');
        let new = to.trim_end_matches('/');
        if old.is_empty() || new.is_empty() {
            return Err(Error::Busy);
        }
        if [old, new]
            .iter()
            .any(|path| matches!(workspace_name(path), "." | ".."))
        {
            return Err(Error::InvalidPath);
        }
        let darwin = self
            .workspace
            .as_ref()
            .is_some_and(|ws| ws.flavor == WorkspaceFlavor::Darwin);
        let old_lookup = if darwin { from } else { old };
        let (old, entry) =
            self.lookup_for_guest(old_lookup, LinkPolicy::NoFollowLast, ids, groups)?;
        if !entry.is_dir() && from.ends_with('/') {
            return Err(Error::NotDirectory);
        }
        if entry.workspace_leaf_links().is_none() && entry.workspace_directory().is_none() {
            return Err(Error::ReadOnly);
        }
        if !entry.is_dir() && to.ends_with('/') {
            return Err(Error::NotDirectory);
        }
        let resolved;
        let new = if to.ends_with('/') {
            if darwin {
                resolved = self.resolve_create_path(to, ids, groups, MissingLast::Directory)?;
                &resolved
            } else {
                match self.lookup_for_guest(new, LinkPolicy::NoFollowLast, ids, groups) {
                    Ok((_, entry)) if !entry.is_dir() => return Err(Error::NotDirectory),
                    Ok(_) | Err(Error::NotFound) => {}
                    Err(error) => return Err(error),
                }
                new
            }
        } else {
            new
        };
        let (_, old_path, old_parent) = self.workspace_destination(&old, ids, groups)?;
        let (workspace, new_path, new_parent) = self.workspace_destination(new, ids, groups)?;
        let name = workspace_name(&new_path);
        if name.len() > NAME_MAX {
            return Err(Error::TooLong);
        }
        if self.entries.contains_key(&new_path) {
            return Err(if how == WorkspaceRename::Exclusive {
                Error::Exists
            } else {
                Error::ReadOnly
            });
        }
        let renamed = workspace.rename(
            (&old_parent, workspace_name(&old_path)),
            (&new_parent, name),
            ids.0,
            how,
        )?;
        Ok(renamed.map(|(source, target)| WorkspaceRenameResult {
            old_path,
            new_path,
            source,
            target,
        }))
    }

    fn entry(&self, path: &str, follow: bool) -> Result<Entry, Error> {
        if let Some(root) = self.workspace_root(path) {
            return Ok(Entry {
                ino: root.ino,
                kind: Kind::WorkspaceDirectory(root.clone()),
            });
        }
        if let Some(entry) = self.entries.get(path) {
            if !follow
                && let Some(roots) = &self.native_libraries
                && roots.owns(entry)
                && let Some(link) = roots.mount_link(path)?
            {
                return Ok(link);
            }
            return Ok(entry.clone());
        }
        if path == "/var" && self.workspace_root(workspace::DARWIN_FOLDERS).is_some() {
            return Ok(Entry {
                ino: workspace::DARWIN_VAR_INODE,
                kind: Kind::Directory,
            });
        }
        if let Some(scratch) = &self.workspace
            && let Some((root, name)) = scratch.roots().find_map(|root| {
                let name = path.strip_prefix(root.root_path)?.strip_prefix('/')?;
                Some((root, name))
            })
            && self.workspace_at(path).is_some()
            && let Some(entry) = scratch.get(root, name)?
        {
            return Ok(match entry {
                Node::File(file) => Entry {
                    ino: file.ino(),
                    kind: Kind::Workspace(file),
                },
                Node::Socket(socket) => Entry {
                    ino: socket.ino(),
                    kind: Kind::WorkspaceSocket(socket),
                },
                Node::Symlink(link) => Entry {
                    ino: link.ino(),
                    kind: Kind::WorkspaceSymlink(link),
                },
                Node::Directory(directory) => Entry {
                    ino: directory.ino,
                    kind: Kind::WorkspaceDirectory(directory),
                },
            });
        }
        for roots in self.caller_roots.iter().chain(&self.native_libraries) {
            if !follow && let Some(link) = roots.symlink(path)? {
                return Ok(link);
            }
            match roots.lookup(path) {
                Err(Error::NotFound) => continue,
                result => return result,
            }
        }
        Err(Error::NotFound)
    }

    /// Whether an entry in the resolved guest namespace came from the
    /// installed library mounts. Caller replacements have different inodes.
    pub fn is_installed_entry(&self, entry: &Entry) -> bool {
        self.native_libraries
            .as_ref()
            .is_some_and(|roots| roots.owns(entry))
    }

    /// Resolves an absolute guest path, retaining directory checks before `..`.
    /// Returns its canonical guest name and a shared entry; never a host path.
    pub fn lookup(&self, path: &str) -> Result<(String, Entry), Error> {
        self.lookup_with_follow(path, true)
    }

    pub fn lookup_with_follow(
        &self,
        path: &str,
        follow_last: bool,
    ) -> Result<(String, Entry), Error> {
        let policy = if follow_last {
            LinkPolicy::Follow
        } else {
            LinkPolicy::NoFollowLast
        };
        self.lookup_with_policy(path, policy)
    }

    pub fn lookup_with_policy(
        &self,
        path: &str,
        policy: LinkPolicy,
    ) -> Result<(String, Entry), Error> {
        self.lookup_with_access(path, policy, None)
    }

    pub fn lookup_for_guest(
        &self,
        path: &str,
        policy: LinkPolicy,
        ids: (u32, u32),
        groups: &[u32],
    ) -> Result<(String, Entry), Error> {
        self.lookup_with_access(path, policy, Some((ids, groups)))
    }

    fn lookup_with_access(
        &self,
        path: &str,
        policy: LinkPolicy,
        access: Option<WorkspaceAccess<'_>>,
    ) -> Result<(String, Entry), Error> {
        let mut links_left = self.symlink_limit();
        let (path, entry) = self.walk(
            path,
            policy,
            &mut links_left,
            access,
            MissingLast::Reject,
            None,
        )?;
        Ok((path, entry.found()?))
    }

    /// A Darwin search descriptor authorizes the first traversal from its held
    /// directory. A later traversal must check the current guest permissions.
    pub fn lookup_from_workspace_search(
        &self,
        path: &str,
        relative: &str,
        directory: &Arc<WorkspaceDirectory>,
        policy: LinkPolicy,
        ids: (u32, u32),
    ) -> Result<(String, Entry), Error> {
        let mut links_left = self.symlink_limit();
        let (path, entry) = self.walk(
            path,
            policy,
            &mut links_left,
            Some((ids, &[])),
            MissingLast::Reject,
            Some((relative, directory)),
        )?;
        Ok((path, entry.found()?))
    }

    pub fn create_from_workspace_search(
        &self,
        path: &str,
        search_from: (&str, &Arc<WorkspaceDirectory>),
        policy: LinkPolicy,
        mode: u32,
        ids: (u32, u32),
        exclusive: bool,
    ) -> Result<(String, Entry, bool), Error> {
        let mut links_left = self.symlink_limit();
        let (path, end) = self.walk(
            path,
            policy,
            &mut links_left,
            Some((ids, &[])),
            MissingLast::File,
            Some(search_from),
        )?;
        self.create_at_end(path, end, mode, ids, exclusive)
    }

    pub fn lookup_beneath(
        &self,
        scope: Beneath<'_>,
        policy: LinkPolicy,
        ids: (u32, u32),
    ) -> Result<(String, Entry), Error> {
        let (path, end) = self.walk_beneath(scope, policy, ids, MissingLast::Reject)?;
        Ok((path, end.found()?))
    }

    pub fn create_beneath(
        &self,
        scope: Beneath<'_>,
        policy: LinkPolicy,
        mode: u32,
        ids: (u32, u32),
        exclusive: bool,
    ) -> Result<(String, Entry, bool), Error> {
        let (path, end) = self.walk_beneath(scope, policy, ids, MissingLast::File)?;
        self.create_at_end(path, end, mode, ids, exclusive)
    }

    fn create_at_end(
        &self,
        path: String,
        end: WalkEnd,
        mode: u32,
        ids: (u32, u32),
        exclusive: bool,
    ) -> Result<(String, Entry, bool), Error> {
        let parent = match end {
            WalkEnd::Found(_) if exclusive => return Err(Error::Exists),
            WalkEnd::Found(entry) => return Ok((path, entry, false)),
            WalkEnd::Missing { parent } => parent,
        };
        let directory = parent.workspace_directory().ok_or(Error::ReadOnly)?;
        // The walk has already applied the search permission (or the descriptor's grant).
        if !directory.permits(2, ids, &[]) {
            return Err(Error::AccessDenied);
        }
        let workspace = self.workspace_at(&path).ok_or(Error::ReadOnly)?;
        self.publish_workspace_file(workspace, path, directory, mode, ids, exclusive)
    }

    fn walk_beneath(
        &self,
        scope: Beneath<'_>,
        policy: LinkPolicy,
        ids: (u32, u32),
        missing_last: MissingLast,
    ) -> Result<(String, WalkEnd), Error> {
        if scope.relative.starts_with('/') {
            return Err(Error::OutsideDirectory);
        }
        if scope.relative.is_empty() {
            return Err(Error::NotFound);
        }
        let (base, entry) = match scope.directory {
            Some(dir) => (
                dir.path()?,
                Entry {
                    ino: dir.ino,
                    kind: Kind::WorkspaceDirectory(dir.clone()),
                },
            ),
            None => self.lookup_for_guest(scope.base, LinkPolicy::Follow, ids, &[])?,
        };
        validate(&format!(
            "{}/{}",
            base.trim_end_matches('/'),
            scope.relative
        ))?;
        let anchor = (&*base, &entry);
        self.walk_from(
            scope.relative,
            base.clone(),
            entry.clone(),
            &mut self.symlink_limit(),
            scope.search_granted,
            WalkOptions {
                policy,
                access: Some((ids, &[])),
                missing_last,
                beneath: Some(anchor),
            },
        )
    }

    /// Resolve the final component of a followed create, including a dangling link target.
    pub fn workspace_create_path(
        &self,
        path: &str,
        ids: (u32, u32),
        groups: &[u32],
    ) -> Result<String, Error> {
        self.resolve_create_path(path, ids, groups, MissingLast::File)
    }

    fn resolve_create_path(
        &self,
        path: &str,
        ids: (u32, u32),
        groups: &[u32],
        missing: MissingLast,
    ) -> Result<String, Error> {
        let mut links_left = self.symlink_limit();
        let (path, _) = self.walk(
            path,
            LinkPolicy::Follow,
            &mut links_left,
            Some((ids, groups)),
            missing,
            None,
        )?;
        Ok(path)
    }

    fn symlink_limit(&self) -> u8 {
        if self
            .workspace
            .as_ref()
            .is_some_and(|ws| ws.flavor == WorkspaceFlavor::Linux)
        {
            40
        } else {
            32
        }
    }

    fn walk(
        &self,
        path: &str,
        policy: LinkPolicy,
        links_left: &mut u8,
        access: Option<WorkspaceAccess<'_>>,
        missing_last: MissingLast,
        search_from: Option<(&str, &Arc<WorkspaceDirectory>)>,
    ) -> Result<(String, WalkEnd), Error> {
        validate(path)?;
        let (relative, current, entry) = match search_from {
            Some((relative, directory)) => {
                let base = path
                    .strip_suffix(relative)
                    .and_then(|prefix| prefix.strip_suffix('/'))
                    .ok_or(Error::InvalidPath)?;
                let entry = Entry {
                    ino: directory.ino,
                    kind: Kind::WorkspaceDirectory(directory.clone()),
                };
                (relative, base.to_owned(), entry)
            }
            None => (path, String::from("/"), self.entry("/", true)?),
        };
        self.walk_from(
            relative,
            current,
            entry,
            links_left,
            search_from.is_some(),
            WalkOptions {
                policy,
                access,
                missing_last,
                beneath: None,
            },
        )
    }

    fn walk_from(
        &self,
        path: &str,
        mut current: String,
        mut entry: Entry,
        links_left: &mut u8,
        skip_initial_search: bool,
        options: WalkOptions<'_>,
    ) -> Result<(String, WalkEnd), Error> {
        let WalkOptions {
            policy,
            access,
            missing_last,
            beneath,
        } = options;
        let reject_traversal = matches!(
            policy,
            LinkPolicy::NoFollowAny | LinkPolicy::NoFollowAncestors
        );
        let follow_last = matches!(policy, LinkPolicy::Follow | LinkPolicy::NoFollowAny);
        let mut components = path
            .split('/')
            .filter(|c| !c.is_empty())
            .enumerate()
            .peekable();
        while let Some((index, component)) = components.next() {
            if !entry.is_dir() {
                return Err(Error::NotDirectory);
            }
            if let Some((ids, groups)) = access
                && let Some(directory) = entry.workspace_directory()
                && (index != 0 || !skip_initial_search)
                && !directory.permits(1, ids, groups)
            {
                return Err(Error::AccessDenied);
            }
            let follow = match component {
                "." if beneath.is_some() => continue,
                "." => true,
                ".." => {
                    if beneath.is_some_and(|(base, _)| current == base) {
                        return Err(Error::OutsideDirectory);
                    }
                    if beneath.is_none()
                        && let Some(roots) = &self.native_libraries
                        && roots.owns(&entry)
                        && let Some(parent) = roots.parent_after_following(&current)?
                    {
                        current = parent;
                    } else {
                        let end = current.rfind('/').expect("absolute path");
                        current.truncate(end.max(1));
                    }
                    if let Some((base, anchor)) = beneath
                        && current == base
                    {
                        entry = anchor.clone();
                        continue;
                    }
                    true
                }
                name => {
                    if beneath.is_some()
                        && entry.workspace_directory().is_some_and(|dir| !dir.linked())
                    {
                        return Err(Error::NotFound);
                    }
                    if current != "/" {
                        current.push('/');
                    }
                    current.push_str(name);
                    follow_last || components.peek().is_some() || path.ends_with('/')
                }
            };
            if current.len() >= PATH_MAX {
                return Err(Error::TooLong);
            }
            let missing = if components.peek().is_some()
                || (missing_last == MissingLast::File && path.ends_with('/'))
            {
                MissingLast::Reject
            } else {
                missing_last
            };
            let next = match self.entry(&current, follow && !reject_traversal && beneath.is_none())
            {
                Err(Error::NotFound) if missing != MissingLast::Reject => {
                    return Ok((current, WalkEnd::Missing { parent: entry }));
                }
                result => result?,
            };
            if follow && let Some(target) = next.link_target() {
                if reject_traversal {
                    return Err(Error::LinkLoop);
                }
                *links_left = links_left.checked_sub(1).ok_or(Error::LinkLoop)?;
                let target = std::str::from_utf8(target).map_err(|_| Error::InvalidPath)?;
                if target.is_empty() {
                    return Err(Error::NotFound);
                }
                let (resolved, target) = if beneath.is_some() {
                    if target.starts_with('/') {
                        return Err(Error::OutsideDirectory);
                    }
                    let (parent, _) = current.rsplit_once('/').expect("absolute link path");
                    let parent = if parent.is_empty() { "/" } else { parent };
                    validate(&format!("{}/{}", parent.trim_end_matches('/'), target))?;
                    self.walk_from(
                        target,
                        parent.to_owned(),
                        entry,
                        links_left,
                        false,
                        WalkOptions {
                            policy: LinkPolicy::Follow,
                            missing_last: missing,
                            ..options
                        },
                    )?
                } else {
                    let target = if target.starts_with('/') {
                        std::borrow::Cow::Borrowed(target)
                    } else {
                        let (parent, _) = current.rsplit_once('/').expect("absolute link path");
                        std::borrow::Cow::Owned(format!("{parent}/{target}"))
                    };
                    self.walk(
                        &target,
                        LinkPolicy::Follow,
                        links_left,
                        access,
                        missing,
                        None,
                    )?
                };
                current = resolved;
                match target {
                    WalkEnd::Found(target) => entry = target,
                    missing @ WalkEnd::Missing { .. } => return Ok((current, missing)),
                }
            } else {
                entry = next;
            }
        }
        if path.ends_with('/') && !entry.is_dir() {
            return Err(Error::NotDirectory);
        }
        Ok((current, WalkEnd::Found(entry)))
    }

    pub fn read(&self, path: &str) -> Result<Arc<[u8]>, Error> {
        self.lookup(path)?.1.bytes()
    }

    pub fn directory_entries(
        &self,
        path: &str,
        entry: &Entry,
    ) -> Result<Vec<(String, Entry)>, Error> {
        if entry
            .workspace_directory()
            .is_some_and(|directory| !directory.linked())
        {
            return Ok(Vec::new());
        }
        let current;
        let path = match entry.workspace_directory() {
            Some(directory) => {
                current = directory.path()?;
                &current
            }
            None => path,
        };
        let parent = self.lookup(&format!("{path}/.."))?.1;
        let mut entries = vec![(".".to_owned(), entry.clone()), ("..".to_owned(), parent)];
        entries.extend(self.children(path)?);
        Ok(entries)
    }

    /// Immediate children in byte-sorted name order, excluding `.` and `..`.
    pub fn children(&self, path: &str) -> Result<Vec<(String, Entry)>, Error> {
        let (canonical, entry) = self.lookup(path)?;
        if !entry.is_dir() {
            return Err(Error::NotDirectory);
        }
        let prefix = if canonical == "/" {
            "/".to_owned()
        } else {
            format!("{canonical}/")
        };
        let mut names: BTreeSet<String> = self
            .entries
            .range(prefix.clone()..)
            .take_while(|(key, _)| key.starts_with(&prefix))
            .filter_map(|(key, _)| {
                let name = &key[prefix.len()..];
                (!name.is_empty() && !name.contains('/')).then(|| name.to_string())
            })
            .collect();
        if let Some(scratch) = self.workspace_at(&canonical) {
            for root in scratch.roots() {
                if let Some(suffix) = root.root_path.strip_prefix(&prefix)
                    && self.workspace_root(root.root_path).is_some()
                {
                    let component = suffix.split('/').next().expect("absolute workspace path");
                    names.insert(component.to_owned());
                }
            }
            if let Some(directory) = entry.workspace_directory() {
                names.extend(scratch.children(directory)?);
            }
        }
        for roots in self.caller_roots.iter().chain(&self.native_libraries) {
            names.extend(roots.children(prefix.trim_end_matches('/'))?);
        }
        let mut children = Vec::new();
        for name in names {
            match self.entry(&format!("{prefix}{name}"), false) {
                Ok(entry) => children.push((name, entry)),
                Err(Error::NotFound) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(children)
    }
}

#[cfg(test)]
use crate::test_support::backing as test_backing;
#[cfg(test)]
mod tests;
