//! Compatibility imports for the supplied POSIX filesystem.

pub use rax_user_core::supplied_fs::{
    Entry, Error, Files, Kind, NAME_MAX, PATH_MAX, WorkspaceDirectory, WorkspaceFile,
    WorkspaceSocket,
};

pub(super) use rax_user_core::supplied_fs::{
    Beneath, DARWIN_GUEST_OWNER, Device, LinkPolicy, LinuxAccess, MAX_XATTR_VALUE, RESOURCE_FORK,
    SetXattr, WorkspaceCapacity, WorkspaceCloneDestination, WorkspaceEntryKind, WorkspaceFlavor,
    WorkspaceRename, WorkspaceRenameResult, WorkspaceSetTime, WorkspaceTimeUpdate,
    WorkspaceTimestamp, WorkspaceTimestamps, Xattrs, relative_workspace_path,
};
#[cfg(any(target_os = "linux", target_os = "macos", test))]
pub(super) use rax_user_core::supplied_fs::{terminfo, timezone};
#[cfg(test)]
pub(crate) use rax_user_core::test_support::backing as test_backing;
