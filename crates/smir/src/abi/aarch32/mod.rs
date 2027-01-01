//! Scalar AArch32 and Thumb state shared by native host adapters.

pub mod links;
pub mod recent_pages;
pub mod region;

use super::aarch64::Aarch64GuestRegs;
use std::mem::offset_of;

/// AArch32 scalar register file used by the AArch64 and x86-64 JITs.
///
/// AArch64 maps R0-R15 to W0-W15 for admitted register-only regions.
/// Both hosts transfer only NZCV (bits 31:28) through the flag field.
/// Interworking exits may also change CPSR.T. All other CPSR bits survive
/// the call unchanged.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Aarch32GuestRegs {
    /// A32 r0-r15, with r15 holding the dispatcher PC snapshot.
    pub r: [u32; 16],
    /// Complete AArch32 CPSR.
    pub cpsr: u32,
}

/// Control-flow result from an AArch32 native region.
///
/// `exited` distinguishes a valid exit to guest address zero from an ordinary
/// SMIR `Return`; `pc` is the zero-extended 32-bit dispatcher target when an
/// exit occurred.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Aarch32NativeExit {
    pub exited: bool,
    pub pc: u64,
}

/// Runtime-helper configuration for an AArch32 native region.
///
/// The callbacks use the host calling convention of [`Aarch64GuestRegs`].
/// A load returns the value and a success flag. A store returns a success
/// flag. A zero flag exits at the faulting operation before the destination
/// or writeback is committed.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Aarch32MemHelpers {
    /// Opaque helper context pointer.
    pub ctx: u64,
    /// Address of `extern "C" fn(ctx, addr, size, signed) -> (value, ok)`.
    pub load_fn: u64,
    /// Address of `extern "C" fn(ctx, addr, value, size) -> ok`.
    pub store_fn: u64,
}

/// State of a bounded ARM or Thumb slice on x86-64.
///
/// The slice receives a pointer to this record and reads `regs` through it,
/// so `regs` stays at offset zero.
#[repr(C)]
pub struct Aarch32NativeSlice {
    pub regs: Aarch64GuestRegs,
    /// Instructions that may still retire.
    pub remaining: u32,
    /// Byte size of the last retired instruction.
    pub last_size: u32,
}

impl Aarch32NativeSlice {
    pub const REMAINING_OFFSET: i32 = offset_of!(Self, remaining) as i32;
    pub const LAST_SIZE_OFFSET: i32 = offset_of!(Self, last_size) as i32;
}

impl Aarch32GuestRegs {
    const NZCV: u32 = 0xf000_0000;
    const CPSR_T: u32 = 1 << 5;

    /// Run one region using the common Arm register and callback layout.
    pub fn with_native_state(
        &mut self,
        helpers: Option<Aarch32MemHelpers>,
        execute: impl FnOnce(&mut Aarch64GuestRegs),
    ) -> Aarch32NativeExit {
        let mut state = Aarch64GuestRegs::default();

        for (dst, src) in state.x.iter_mut().zip(self.r) {
            *dst = u64::from(src);
        }
        state.nzcv = u64::from(self.cpsr & Self::NZCV);

        if let Some(helpers) = helpers {
            state.ctx = helpers.ctx;
            state.load_fn = helpers.load_fn;
            state.store_fn = helpers.store_fn;
        }

        execute(&mut state);

        for (dst, src) in self.r.iter_mut().zip(&state.x) {
            *dst = *src as u32;
        }

        self.cpsr = (self.cpsr & !Self::NZCV) | (state.nzcv as u32 & Self::NZCV);
        if state.exit_flags & Aarch64GuestRegs::EXIT_AARCH32_T_VALID != 0 {
            self.cpsr &= !Self::CPSR_T;
            if state.exit_flags & Aarch64GuestRegs::EXIT_AARCH32_T != 0 {
                self.cpsr |= Self::CPSR_T;
            }
        }

        Aarch32NativeExit {
            exited: state.exit_flags & Aarch64GuestRegs::EXIT_VALID != 0,
            pc: state.pc,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn native_slice_layout_extends_the_register_file() {
        let registers = size_of::<Aarch64GuestRegs>();
        assert_eq!(offset_of!(Aarch32NativeSlice, regs), 0);
        assert_eq!(offset_of!(Aarch32NativeSlice, remaining), registers);
        assert_eq!(offset_of!(Aarch32NativeSlice, last_size), registers + 4);
        assert_eq!(size_of::<Aarch32NativeSlice>(), registers + 8);
    }

    #[test]
    fn native_return_preserves_mode_and_ignores_unqualified_thumb_changes() {
        let mut regs = Aarch32GuestRegs {
            cpsr: 0xa80f_0230,
            ..Aarch32GuestRegs::default()
        };
        regs.r[15] = u32::MAX;

        let exit = regs.with_native_state(None, |state| {
            assert_eq!(state.nzcv, 0xa000_0000);
            assert_eq!(state.x[15], 0xffff_ffff);
            state.x[15] = 0x1_0000_0004;
            state.nzcv = 0x5fff_ffff;
        });

        assert!(!exit.exited);
        assert_eq!(regs.cpsr, 0x580f_0230);
        assert_eq!(regs.r[15], 4);
    }

    #[test]
    fn interworking_exit_to_zero_can_clear_thumb_state() {
        let mut regs = Aarch32GuestRegs {
            cpsr: 0x30,
            ..Aarch32GuestRegs::default()
        };
        let helpers = Aarch32MemHelpers {
            ctx: 1,
            load_fn: 2,
            store_fn: 3,
        };

        let exit = regs.with_native_state(Some(helpers), |state| {
            assert_eq!((state.ctx, state.load_fn, state.store_fn), (1, 2, 3));
            state.pc = 0;
            state.exit_flags =
                Aarch64GuestRegs::EXIT_VALID | Aarch64GuestRegs::EXIT_AARCH32_T_VALID;
        });

        assert!(exit.exited);
        assert_eq!(exit.pc, 0);
        assert_eq!(regs.cpsr, 0x10);
    }
}
