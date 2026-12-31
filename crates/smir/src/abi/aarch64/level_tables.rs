//! What depends on the exception level in the register file of native code.

use std::mem::offset_of;

use super::Aarch64GuestRegs;

/// The values that `Aarch64GuestRegs` has while native code runs at one exception
/// level. Native code that changes the level copies them, see
/// `ArmRuntimeOp::SelectLevel`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct A64LevelTables {
    /// `Aarch64GuestRegs::read_tlb_ptr` and `write_tlb_ptr`.
    pub read_tlb: u64,
    pub write_tlb: u64,
    /// `Aarch64GuestRegs::user_read_tlb_ptr` and `user_write_tlb_ptr`.
    pub user_read_tlb: u64,
    pub user_write_tlb: u64,
    /// `Aarch64GuestRegs::jump_table_ptr`, for the FP and SIMD state that native
    /// code has now.
    pub jump_table: u64,
    /// `Aarch64GuestRegs::pauth_environment`.
    pub pauth_environment: u64,
    /// Address of the event register of the CPU, one byte that is 0 or 1.
    pub event_register: u64,
}

impl A64LevelTables {
    /// Offset of each value that is copied, and of its place in the register file.
    pub const COPIES: [(i32, i32); 6] = [
        (
            offset_of!(Self, read_tlb) as i32,
            Aarch64GuestRegs::READ_TLB_PTR_OFFSET,
        ),
        (
            offset_of!(Self, write_tlb) as i32,
            Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET,
        ),
        (
            offset_of!(Self, user_read_tlb) as i32,
            Aarch64GuestRegs::USER_READ_TLB_PTR_OFFSET,
        ),
        (
            offset_of!(Self, user_write_tlb) as i32,
            Aarch64GuestRegs::USER_WRITE_TLB_PTR_OFFSET,
        ),
        (
            offset_of!(Self, jump_table) as i32,
            Aarch64GuestRegs::JUMP_TABLE_PTR_OFFSET,
        ),
        (
            offset_of!(Self, pauth_environment) as i32,
            Aarch64GuestRegs::PAUTH_ENVIRONMENT_OFFSET,
        ),
    ];
    pub const EVENT_REGISTER_OFFSET: i32 = offset_of!(Self, event_register) as i32;
    pub const BYTES: usize = std::mem::size_of::<Self>();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_value_but_the_event_register_is_copied() {
        assert_eq!(
            A64LevelTables::BYTES,
            8 * (A64LevelTables::COPIES.len() + 1)
        );
        for (index, (offset, slot)) in A64LevelTables::COPIES.into_iter().enumerate() {
            assert_eq!(offset, 8 * index as i32);
            let others = A64LevelTables::COPIES.iter();
            assert_eq!(others.filter(|(_, other)| *other == slot).count(), 1);
        }
    }
}
