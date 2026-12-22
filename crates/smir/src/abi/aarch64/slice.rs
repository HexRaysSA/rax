//! State of a bounded AArch64 slice on x86-64.

use super::Aarch64GuestRegs;
use std::mem::offset_of;

#[repr(C)]
pub struct Aarch64NativeSlice {
    // Existing memory helpers receive a pointer to this field and use its
    // unchanged layout. Only slice-specific generated code reads the rest.
    pub regs: Aarch64GuestRegs,
    /// Instructions that may still retire.
    pub remaining: u64,
    /// Called with the slice, guest PC and instruction word before each
    /// instruction. Zero ends the slice at that PC.
    pub guard: Option<unsafe extern "sysv64" fn(*mut Self, u64, u32) -> u64>,
    pub guard_context: *mut (),
}

impl Aarch64NativeSlice {
    pub const REMAINING_OFFSET: i32 = offset_of!(Self, remaining) as i32;
    pub const GUARD_OFFSET: i32 = offset_of!(Self, guard) as i32;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn native_slice_layout_extends_the_register_file() {
        assert_eq!(offset_of!(Aarch64NativeSlice, regs), 0);
        assert_eq!(Aarch64NativeSlice::REMAINING_OFFSET, 1120);
        assert_eq!(Aarch64NativeSlice::GUARD_OFFSET, 1128);
        assert_eq!(offset_of!(Aarch64NativeSlice, guard_context), 1136);
        assert_eq!(size_of::<Aarch64NativeSlice>(), 1144);
    }
}
