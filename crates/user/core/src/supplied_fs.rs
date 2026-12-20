//! Errors shared by the supplied filesystem and guest error translators.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidPath,
    TooLong,
    Exists,
    NotFound,
    NotDirectory,
    NotEmpty,
    Busy,
    CrossDevice,
    IsDirectory,
    NotRegular,
    LinkLoop,
    OutsideDirectory,
    Io,
    TooLarge,
    ReadOnly,
    PermissionDenied,
    AccessDenied,
    NoSpace,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidPath => "invalid supplied guest path",
            Self::TooLong => "supplied guest path exceeds PATH_MAX",
            Self::Exists => "conflicting supplied file or directory",
            Self::NotFound => "guest path is not supplied",
            Self::NotDirectory => "guest path component is not a directory",
            Self::NotEmpty => "guest directory contains entries",
            Self::Busy => "guest mount or root directory is busy",
            Self::CrossDevice => "hard links cannot cross guest filesystems",
            Self::IsDirectory => "guest path is a directory",
            Self::NotRegular => "guest path does not refer to a regular file",
            Self::LinkLoop => "guest pathname encountered a symbolic link without following it",
            Self::OutsideDirectory => "guest pathname leaves its starting directory",
            Self::Io => "selected guest backing file read failed",
            Self::TooLarge => "guest file exceeds its size limit",
            Self::ReadOnly => "the selected guest backing is read-only",
            Self::PermissionDenied => "guest identity cannot remove the workspace entry",
            Self::AccessDenied => "guest identity cannot modify the workspace directory",
            Self::NoSpace => "the private guest workspace is full",
        })
    }
}

impl std::error::Error for Error {}
