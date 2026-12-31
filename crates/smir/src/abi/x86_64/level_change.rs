//! Changes of the privilege level between two regions.

use super::GuestRegs;

/// Instruction of 64-bit code that has an entry of its own in
/// [`GuestRegs::chain_table`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum X86LevelChange {
    Syscall = 0,
    /// SYSRET to 64-bit code.
    Sysret = 1,
    Iretq = 2,
}

impl X86LevelChange {
    pub const ALL: [Self; 3] = [Self::Syscall, Self::Sysret, Self::Iretq];

    /// The value of `number`, which is one of the discriminants.
    pub fn from_number(number: u64) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|change| *change as u64 == number)
    }
}

/// Function in [`GuestRegs::level_change_fn`]: execute the instruction `change`,
/// an [`X86LevelChange`], at `guest_pc`.
///
/// All general registers and the flags are in the state, and no vector register
/// belongs to the guest. The function sets `exit_pc` in any case. It returns
/// whether native code can go on there with the current table and limits.
/// Otherwise the instruction has not been executed, or the run loop has to see
/// the new state.
#[cfg(target_arch = "x86_64")]
pub type X86LevelChangeFn =
    unsafe extern "sysv64" fn(state: *mut GuestRegs, guest_pc: u64, change: u64) -> u64;
/// The function on a host whose compiler does not know the System V ABI of
/// x86-64.
#[cfg(not(target_arch = "x86_64"))]
pub type X86LevelChangeFn =
    unsafe extern "C" fn(state: *mut GuestRegs, guest_pc: u64, change: u64) -> u64;
