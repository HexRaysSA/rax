//! Namespace entries, metadata and page sources with guest inode identities.

use super::*;
use crate::user::mm::{BytesSource, PageSource, SourceIdentity};
use workspace::Attributes;

#[derive(Clone, Debug)]
pub enum Kind {
    File(Arc<[u8]>),
    /// Read-only backing selected by the embedder, never by a guest pathname.
    Backed(Arc<HostFileSource>),
    /// A regular file created by this guest session.
    Workspace(Arc<WorkspaceFile>),
    WorkspaceSocket(Arc<WorkspaceSocket>),
    WorkspaceSymlink(Arc<workspace::WorkspaceSymlink>),
    WorkspaceDirectory(Arc<WorkspaceDirectory>),
    Directory,
    /// The Darwin runtime's directory of process-local descriptor names.
    DarwinDescriptorDirectory,
    /// The closed runtime's synthetic null character device.
    NullDevice,
    /// The closed runtime's synthetic zero-filled character device.
    ZeroDevice,
    /// The closed Linux runtime's synthetic guest entropy device.
    UrandomDevice,
    /// Link bytes from a selected runtime namespace.
    Symlink(Arc<[u8]>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Device {
    Null,
    Zero,
    Urandom,
}

impl Device {
    pub(crate) fn read_constant(self, buffer: &mut [u8]) -> Option<usize> {
        match self {
            Self::Null => Some(0),
            Self::Zero => {
                buffer.fill(0);
                Some(buffer.len())
            }
            Self::Urandom => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Entry {
    /// Stable within this namespace; static entries use sorted path order and
    /// mounted entries use a disjoint, shared allocation sequence.
    pub ino: u64,
    pub kind: Kind,
}

impl Entry {
    pub fn is_dir(&self) -> bool {
        matches!(
            self.kind,
            Kind::Directory | Kind::DarwinDescriptorDirectory | Kind::WorkspaceDirectory(_)
        )
    }

    pub(crate) fn device(&self) -> Option<Device> {
        match self.kind {
            Kind::NullDevice => Some(Device::Null),
            Kind::ZeroDevice => Some(Device::Zero),
            Kind::UrandomDevice => Some(Device::Urandom),
            _ => None,
        }
    }

    pub(crate) fn workspace_file(&self) -> Option<&WorkspaceFile> {
        match &self.kind {
            Kind::Workspace(file) => Some(file),
            _ => None,
        }
    }

    pub(crate) fn workspace_socket(&self) -> Option<&WorkspaceSocket> {
        match &self.kind {
            Kind::WorkspaceSocket(socket) => Some(socket),
            _ => None,
        }
    }

    pub(crate) fn workspace_directory(&self) -> Option<&Arc<WorkspaceDirectory>> {
        match &self.kind {
            Kind::WorkspaceDirectory(directory) => Some(directory),
            _ => None,
        }
    }

    pub(crate) fn is_linux_shared_memory(&self) -> bool {
        let device = match &self.kind {
            Kind::WorkspaceDirectory(directory) => directory.device(),
            Kind::Workspace(file) => file.device(),
            Kind::WorkspaceSocket(socket) => socket.device(),
            Kind::WorkspaceSymlink(link) => link.device(),
            _ => return false,
        };
        device == workspace::LINUX_SHM_DEVICE
    }

    pub(crate) fn workspace_path(&self) -> Result<Option<String>, Error> {
        match &self.kind {
            Kind::WorkspaceDirectory(directory) => directory.path().map(Some),
            Kind::Workspace(file) => file.path().map(Some),
            Kind::WorkspaceSocket(socket) => socket.path().map(Some),
            Kind::WorkspaceSymlink(link) => link.path().map(Some),
            _ => Ok(None),
        }
    }

    fn workspace_attributes(&self) -> Option<&Attributes> {
        match &self.kind {
            Kind::WorkspaceDirectory(directory) => Some(&directory.attributes),
            Kind::Workspace(file) => Some(file.attributes()),
            Kind::WorkspaceSocket(socket) => Some(socket.attributes()),
            Kind::WorkspaceSymlink(link) => Some(link.attributes()),
            _ => None,
        }
    }

    pub(crate) fn workspace_mode(&self) -> Option<u32> {
        self.workspace_attributes().map(Attributes::mode)
    }

    pub(in crate::user) fn workspace_xattrs(
        &self,
        need: u32,
        ids: (u32, u32),
        groups: &[u32],
    ) -> Result<&Arc<workspace::Xattrs>, Error> {
        self.workspace_attributes()
            .ok_or(Error::ReadOnly)?
            .xattrs(need, ids, groups)
    }

    pub(in crate::user) fn workspace_xattrs_changed(&self) {
        if let Some(attributes) = self.workspace_attributes() {
            attributes.xattrs_changed();
        }
    }

    pub(crate) fn workspace_owner(&self) -> Option<(u32, u32)> {
        self.workspace_attributes().map(Attributes::owner)
    }

    pub(crate) fn workspace_timestamps(&self) -> Option<WorkspaceTimestamps> {
        self.workspace_attributes().map(Attributes::timestamps)
    }

    pub(crate) fn set_workspace_mode(
        &self,
        mode: u32,
        ids: (u32, u32),
        groups: &[u32],
    ) -> Result<(), Error> {
        self.workspace_attributes()
            .ok_or(Error::ReadOnly)?
            .set_mode(mode, ids, groups)
    }

    pub(in crate::user) fn set_workspace_times(
        &self,
        update: WorkspaceTimeUpdate,
        ids: (u32, u32),
        groups: &[u32],
    ) -> Result<(), Error> {
        self.workspace_attributes()
            .ok_or(Error::ReadOnly)?
            .set_times(update, ids, groups)
    }

    pub(crate) fn link_target(&self) -> Option<&[u8]> {
        match &self.kind {
            Kind::Symlink(target) => Some(target),
            Kind::WorkspaceSymlink(link) => Some(link.target()),
            _ => None,
        }
    }

    pub(crate) fn workspace_leaf_links(&self) -> Option<u32> {
        match &self.kind {
            Kind::Workspace(file) => Some(file.link_count()),
            Kind::WorkspaceSocket(socket) => Some(socket.link_count()),
            Kind::WorkspaceSymlink(link) => Some(link.link_count()),
            _ => None,
        }
    }

    pub fn bytes(&self) -> Result<Arc<[u8]>, Error> {
        self.bytes_with_limit(64 << 20)
    }

    pub(in crate::user) fn bytes_with_limit(
        &self,
        max_backed_bytes: u64,
    ) -> Result<Arc<[u8]>, Error> {
        match &self.kind {
            Kind::File(bytes) => Ok(bytes.clone()),
            Kind::Workspace(file) => file.snapshot(),
            Kind::Backed(source) => {
                // Image parsers require contiguous bytes; mapping and descriptor
                // reads use source() instead and do not impose this copy bound.
                let len = source.len();
                if len > max_backed_bytes {
                    return Err(Error::TooLarge);
                }
                let len = usize::try_from(len).map_err(|_| Error::TooLarge)?;
                let mut bytes = Vec::new();
                bytes.try_reserve_exact(len).map_err(|_| Error::TooLarge)?;
                bytes.resize(len, 0);
                let mut done = 0;
                while done < bytes.len() {
                    let n = source
                        .read_at(done as u64, &mut bytes[done..])
                        .map_err(|_| Error::Io)?;
                    if n == 0 || n > bytes.len() - done {
                        return Err(Error::Io);
                    }
                    done += n;
                }
                Ok(bytes.into())
            }
            Kind::Directory | Kind::DarwinDescriptorDirectory | Kind::WorkspaceDirectory(_) => {
                Err(Error::IsDirectory)
            }
            Kind::WorkspaceSocket(_)
            | Kind::NullDevice
            | Kind::ZeroDevice
            | Kind::UrandomDevice => Err(Error::NotRegular),
            Kind::Symlink(_) | Kind::WorkspaceSymlink(_) => Err(Error::LinkLoop),
        }
    }

    /// File or link length without materializing its contents. Directories have size zero.
    pub fn len(&self) -> u64 {
        match &self.kind {
            Kind::File(bytes) => bytes.len() as u64,
            Kind::Backed(source) => source.len(),
            Kind::Workspace(file) => file.len(),
            Kind::Directory
            | Kind::DarwinDescriptorDirectory
            | Kind::WorkspaceDirectory(_)
            | Kind::WorkspaceSocket(_)
            | Kind::NullDevice
            | Kind::ZeroDevice
            | Kind::UrandomDevice => 0,
            Kind::Symlink(target) => target.len() as u64,
            Kind::WorkspaceSymlink(link) => link.target().len() as u64,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Selected read-only handle for native runtime metadata operations.
    /// The guest descriptor table never publishes this host descriptor.
    pub(crate) fn host_file(&self) -> Option<&std::fs::File> {
        match &self.kind {
            Kind::Backed(source) => Some(source.file()),
            _ => None,
        }
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn darwin_installed_file(&self) -> Option<&std::fs::File> {
        match &self.kind {
            Kind::Backed(source) => source.darwin_installed_file(),
            _ => None,
        }
    }

    /// Read-only backing with namespace identity, sharing any selected file handle.
    pub fn source(&self) -> Result<Arc<dyn PageSource>, Error> {
        let source: Arc<dyn PageSource> = match &self.kind {
            Kind::File(bytes) => Arc::new(BytesSource::new(bytes.clone())),
            Kind::Backed(source) => source.clone(),
            Kind::Workspace(file) => return Ok(file.clone()),
            Kind::Directory | Kind::DarwinDescriptorDirectory | Kind::WorkspaceDirectory(_) => {
                return Err(Error::IsDirectory);
            }
            Kind::WorkspaceSocket(_)
            | Kind::NullDevice
            | Kind::ZeroDevice
            | Kind::UrandomDevice => {
                return Err(Error::NotRegular);
            }
            Kind::Symlink(_) | Kind::WorkspaceSymlink(_) => return Err(Error::LinkLoop),
        };
        Ok(Arc::new(GuestSource {
            source,
            ino: self.ino,
        }))
    }
}

#[derive(Debug)]
struct GuestSource {
    source: Arc<dyn PageSource>,
    ino: u64,
}

impl PageSource for GuestSource {
    fn len(&self) -> u64 {
        self.source.len()
    }

    fn identity(&self) -> SourceIdentity {
        SourceIdentity {
            dev: 0x524158,
            ino: self.ino,
        }
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> std::io::Result<usize> {
        self.source.read_at(offset, out)
    }
}
