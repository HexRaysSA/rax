//! `ProcessPrng`, the per-process generator of Windows 10 and later.

use std::io;

// The SDK has no import library for this DLL, so the linker makes the import
// itself. x86 needs the name without its stdcall decoration.
#[cfg_attr(
    target_arch = "x86",
    link(
        name = "bcryptprimitives",
        kind = "raw-dylib",
        import_name_type = "undecorated"
    )
)]
#[cfg_attr(
    not(target_arch = "x86"),
    link(name = "bcryptprimitives", kind = "raw-dylib")
)]
unsafe extern "system" {
    fn ProcessPrng(data: *mut u8, length: usize) -> i32;
}

pub(super) fn fill(buffer: &mut [u8]) -> io::Result<()> {
    // SAFETY: `buffer` is writable for its whole length during the call, which
    // does not keep the pointer.
    if unsafe { ProcessPrng(buffer.as_mut_ptr(), buffer.len()) } == 0 {
        // The function is documented to succeed and sets no error code.
        return Err(io::Error::other("ProcessPrng failed"));
    }

    Ok(())
}
