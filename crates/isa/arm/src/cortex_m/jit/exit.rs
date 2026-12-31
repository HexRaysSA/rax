//! Where native code can leave a region, and what it reports.
//!
//! Regions branch to each other, so native code can end in another region than
//! the one it was entered at. The 64-bit guest PC it reports is one of these:
//!
//! - the key of a [`Loc`] at which any region can start;
//! - the same with [`ENDED`], when the caller has to act first;
//! - the address of an interworking branch with bit 0 inverted, which is the key
//!   of the target if the branch sets EPSR.T, and an odd number otherwise;
//! - a number with [`INSIDE`], for an exit in front of an instruction in the
//!   middle of a block. It selects the [`ExitInfo`] of one region.

use rax_smir::abi::aarch64::Aarch64GuestRegs;

use super::kind::Decoded;
use super::plan::Loc;

/// The run ends here: the caller may have to take an exception, or the state
/// that regions are specialized for has changed.
const ENDED: u64 = 1 << 40;
/// The rest of the PC identifies an instruction of a region.
const INSIDE: u64 = 1 << 41;
/// Native code has done nothing of the instruction. Without this bit one of its
/// accesses was refused.
const REPLAY: u64 = 1 << 42;
const REGION_SHIFT: u32 = 44;
/// The regions that [`InstructionKey`] can tell apart.
pub(super) const REGION_LIMIT: usize = 1 << 16;

/// Where N and Z are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Result32 {
    /// In NZCV.
    Host,
    /// Those of the 32-bit value in this register.
    Register(u8),
}

/// Where C is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Carry {
    /// In NZCV.
    Host,
    /// Bit 0 of this register; the other bits are zero.
    Register(u8),
    Known(bool),
}

/// How to complete the guest state at an exit in the middle of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ExitInfo {
    pub loc: Loc,
    /// Instructions retired before the exit that the retirement counter does
    /// not include. Negative when it already includes later ones.
    pub uncounted: i64,
    pub nz: Result32,
    pub carry: Carry,
    /// The instruction, which the runtime executes unless an access of it has
    /// faulted.
    pub decoded: Decoded,
    /// Whether an access that is not aligned makes the instruction
    /// UNPREDICTABLE instead of a fault.
    pub is_unpredictable_unaligned: bool,
}

impl ExitInfo {
    /// The condition flags in their xPSR positions, from the registers native
    /// code left.
    pub fn flags(&self, registers: &Aarch64GuestRegs) -> u32 {
        let host = registers.nzcv as u32;
        let nz = match self.nz {
            Result32::Host => host & 0xC000_0000,
            Result32::Register(n) => {
                let result = registers.x[usize::from(n)] as u32;
                (result & 1 << 31) | u32::from(result == 0) << 30
            }
        };
        let carry = match self.carry {
            Carry::Host => host & 1 << 29,
            Carry::Register(n) => (registers.x[usize::from(n)] as u32 & 1) << 29,
            Carry::Known(set) => u32::from(set) << 29,
        };
        nz | carry | (host & 1 << 28)
    }
}

/// The guest PC of the operations of one instruction. The lowerers count the
/// instructions of a block by the difference of these numbers, which grow by 4
/// from each instruction to the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct InstructionKey(u64);

impl InstructionKey {
    /// Instruction `number` of the region with index `region`.
    pub fn new(region: usize, number: u32) -> Self {
        debug_assert!(region < REGION_LIMIT);
        InstructionKey(INSIDE | (region as u64) << REGION_SHIFT | u64::from(number) << 2)
    }

    /// What native code reports when an access is refused.
    pub fn refused(self) -> u64 {
        self.0
    }

    /// What native code reports when the runtime has to execute the
    /// instruction.
    pub fn replay(self) -> u64 {
        self.0 | REPLAY
    }

    /// The instructions from `first` of the same block to this one.
    pub fn since(self, first: InstructionKey) -> i64 {
        (self.0 - first.0) as i64 / 4
    }
}

/// The PC for an exit to `loc` after which the run ends.
pub(super) fn ending(loc: Loc) -> u64 {
    loc.key() | ENDED
}

/// Where native code stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Place {
    /// After an instruction, with the EPSR.T that the next one executes with.
    After { loc: Loc, thumb: bool, ended: bool },
    /// Before an instruction of the region with this index.
    Inside { region: usize },
}

impl Place {
    /// What `pc` stands for.
    pub fn from_pc(pc: u64) -> Self {
        if pc & INSIDE != 0 {
            return Place::Inside {
                region: (pc >> REGION_SHIFT) as usize,
            };
        }
        Place::After {
            loc: Loc::from_key(pc & !1),
            thumb: pc & 1 == 0,
            ended: pc & ENDED != 0,
        }
    }
}
