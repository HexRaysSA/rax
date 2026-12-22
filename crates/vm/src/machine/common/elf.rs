//! ELF parsing shared by the board loaders.

use rax_elf::ElfFile;

use crate::error::{Error, Result};

#[cfg(test)]
pub(crate) mod fixture;
#[cfg(test)]
mod tests;

/// Parses a guest image. Loading needs only the file header and the program
/// headers, so damage elsewhere is logged and ignored.
pub(crate) fn parse(bytes: &[u8]) -> Result<ElfFile<'_>> {
    #[cfg(test)]
    fixture::install_recorder();

    let elf = ElfFile::parse(bytes)
        .map_err(|error| Error::KernelLoad(format!("ELF parse error: {error}")))?;

    let defects = elf.metadata_defects();
    if let Some(first) = defects.first() {
        tracing::warn!(%first, defects = defects.len(), "ignoring damaged ELF metadata");
    }
    Ok(elf)
}
