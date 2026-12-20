//! Process mapping sources and host descriptor lifetime.

mod mapped_file;
mod source;
#[cfg(windows)]
mod windows_file;
#[cfg(any(windows, test))]
mod windows_identity;

pub use mapped_file::{Keep, MappedFile, set_retire};
pub use source::{BytesSource, HostFileSource, PageSource, SourceIdentity};
