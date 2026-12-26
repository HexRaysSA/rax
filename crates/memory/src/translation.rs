use rax_core::error::{GuestMemoryFault, MemoryAccessKind};

/// Linear-address translation supplied by a process-level (user-mode)
/// emulator.
///
/// A vCPU with a flat translation installed does not walk guest paging
/// structures. Each guest linear access is translated by this object, which
/// also enforces per-page read, write, and execute permission, and the
/// returned address indexes the vCPU's guest memory. The translation is
/// consulted one page at a time: `linear` and the returned address share the
/// same offset within the 4 KiB page, so the caller splits page-crossing
/// accesses.
///
/// Implementations must be internally synchronized (`Sync`): several vCPUs of
/// one guest process share a translation.
pub trait FlatTranslation: Send + Sync {
    /// Translates `linear` for an access of kind `access`, returning the
    /// guest-memory address or the fault an ordinary user access would raise.
    fn translate(
        &self,
        linear: u64,
        access: MemoryAccessKind,
    ) -> std::result::Result<u64, GuestMemoryFault>;

    /// Return a direct host pointer to the 4 KiB RAM page at `va_page`
    /// (`va_page & 0xFFF == 0`) when the page is already populated and
    /// permitted. For writes, the page must also be one whose stores the
    /// translation does not have to see: not COW, not private-copy-tracked, and
    /// not executable if the translation reports changes of code. Returns `None`
    /// by default (fail closed) so callers fall back to
    /// [`FlatTranslation::translate`].
    fn jit_ram_page_host_ptr(&self, _va_page: u64, _write: bool) -> Option<*mut u8> {
        None
    }
}
