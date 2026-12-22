//! Cell indices of the packet frame. The general registers start at cell zero.

use rax_model_hexagon::hardware::MAX_THREADS;

/// P0..P3, one byte per cell. Writes in the packet update these cells.
pub(crate) const PRED: usize = 32;
/// P0..P3 as they were at packet entry.
pub(crate) const OLD_PRED: usize = 36;
/// Registers claimed so far by checked writes, R in bits 31:0 and V in bits 63:32.
pub(crate) const CLAIMS: usize = 40;
/// Nonzero after a second claim of the same register.
pub(crate) const CONFLICT: usize = 41;
/// Next packet address if it is not a constant.
pub(crate) const NEXT_PC: usize = 42;
/// USR bits to set at the end of the packet.
pub(crate) const STICKY: usize = 43;
/// C0..C31, indexed by control register number.
pub(crate) const CONTROL: usize = 44;
/// Nonzero if the end of hardware loop 0 wrote P3.
pub(crate) const P3_SELECTED: usize = CONTROL + 32;

/// Temporaries of a single operation. Every read follows a write in that
/// operation, even when reusing the vCPU's frame.
pub(crate) const SCRATCH: usize = P3_SELECTED + 1;

/// Address and enable checked by the alignment guard of a scalar access.
pub(crate) const GUARD_ADDRESS: usize = SCRATCH + 12;
pub(crate) const GUARD_ENABLED: usize = GUARD_ADDRESS + 1;
/// Request issued by the vCPU between two leaves. `VALUE` carries store data
/// out and the reply back.
pub(crate) const ADDRESS: usize = GUARD_ENABLED + 1;
pub(crate) const ENABLED: usize = ADDRESS + 1;
pub(crate) const VALUE: usize = ENABLED + 1;

/// Nonzero after an allocframe below FRAMELIMIT.
pub(crate) const FRAME_FAULT: usize = VALUE + 1;
/// Slot 3 owns either a register pair or one cell per hardware thread.
pub(crate) const SYSTEM_IN: usize = FRAME_FAULT + 1;
pub(crate) const SYSTEM_OUT: usize = SYSTEM_IN + MAX_THREADS;
/// Exception return address supplied by the vCPU.
pub(crate) const RETURN_PC: usize = SYSTEM_OUT + MAX_THREADS;
/// First cell allocated separately for each packet.
pub(crate) const FIRST_TEMP: usize = RETURN_PC + 1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_cells_keep_their_fixed_offsets() {
        assert_eq!([PRED, OLD_PRED], [32, 36]);
        assert_eq!([CLAIMS, CONFLICT, NEXT_PC, STICKY], [40, 41, 42, 43]);
        assert_eq!([CONTROL, P3_SELECTED, SCRATCH], [44, 76, 77]);
        assert_eq!([GUARD_ADDRESS, GUARD_ENABLED], [89, 90]);
        assert_eq!([ADDRESS, ENABLED, VALUE], [91, 92, 93]);
        assert_eq!([FRAME_FAULT, SYSTEM_IN, SYSTEM_OUT], [94, 95, 101]);
        assert_eq!([RETURN_PC, FIRST_TEMP], [107, 108]);
    }
}
