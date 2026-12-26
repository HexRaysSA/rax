//! Stack addressing of the helpers that run whole stack instructions.

use crate::cpu::X86_64Vcpu;
use crate::execute::system::is_canonical_48;

/// Base and pointer width of the guest stack.
#[derive(Clone, Copy)]
pub(in crate::cpu::jit) struct GuestStack {
    base: u64,
    pointer_mask: u64,
}

impl GuestStack {
    pub(in crate::cpu::jit) fn of(vcpu: &X86_64Vcpu) -> Self {
        Self {
            base: vcpu.stack_segment_base(),
            pointer_mask: match vcpu.stack_address_size() {
                2 => 0xFFFF,
                4 => 0xFFFF_FFFF,
                _ => u64::MAX,
            },
        }
    }

    fn is_long(self) -> bool {
        self.pointer_mask == u64::MAX
    }

    /// Stack offset that a register holds.
    pub(in crate::cpu::jit) fn offset(self, register: u64) -> u64 {
        register & self.pointer_mask
    }

    pub(in crate::cpu::jit) fn below(self, offset: u64, bytes: u64) -> u64 {
        offset.wrapping_sub(bytes) & self.pointer_mask
    }

    pub(in crate::cpu::jit) fn above(self, offset: u64, bytes: u64) -> u64 {
        offset.wrapping_add(bytes) & self.pointer_mask
    }

    /// Linear address of `size` bytes at a stack offset. `None` leaves the
    /// access to the interpreter: the range is not canonical, or it continues
    /// at address 0.
    pub(in crate::cpu::jit) fn linear(self, offset: u64, size: u32) -> Option<u64> {
        let tail = u64::from(size) - 1;
        if self.is_long() {
            let last = offset.checked_add(tail)?;
            return (is_canonical_48(offset) && is_canonical_48(last)).then_some(offset);
        }
        let address = self.base.wrapping_add(offset) & 0xFFFF_FFFF;
        (address + tail <= 0xFFFF_FFFF).then_some(address)
    }

    /// `register` with a new stack offset. A 16-bit stack pointer leaves the
    /// rest of the register as it was.
    pub(in crate::cpu::jit) fn update(self, register: u64, offset: u64) -> u64 {
        if self.pointer_mask == 0xFFFF {
            register & !0xFFFF | offset
        } else {
            offset
        }
    }
}

#[cfg(test)]
mod tests {
    use super::GuestStack;

    const LONG: GuestStack = GuestStack {
        base: 0,
        pointer_mask: u64::MAX,
    };
    const WIDE: GuestStack = GuestStack {
        base: 0xFFFF_0000,
        pointer_mask: 0xFFFF_FFFF,
    };
    const NARROW: GuestStack = GuestStack {
        base: 0x12_3400,
        pointer_mask: 0xFFFF,
    };

    #[test]
    fn offsets_wrap_at_the_width_of_the_stack_pointer() {
        assert_eq!(NARROW.offset(0xAAAA_BBBB_CCCC_0001), 1);
        assert_eq!(NARROW.below(1, 2), 0xFFFF);
        assert_eq!(NARROW.above(0xFFFE, 4), 2);
        assert_eq!(
            NARROW.update(0xAAAA_BBBB_CCCC_0001, 0xFFFF),
            0xAAAA_BBBB_CCCC_FFFF
        );
        assert_eq!(WIDE.offset(0xAAAA_BBBB_CCCC_0001), 0xCCCC_0001);
        assert_eq!(WIDE.below(1, 2), 0xFFFF_FFFF);
        assert_eq!(WIDE.update(0xAAAA_BBBB_CCCC_0001, 0xFFFF), 0xFFFF);
        assert_eq!(LONG.below(1, 2), u64::MAX);
        assert_eq!(LONG.update(5, 0xFFFF), 0xFFFF);
    }

    #[test]
    fn linear_addresses_have_the_segment_base_and_end_below_4_gib() {
        assert_eq!(NARROW.linear(0xFFFF, 2), Some(0x13_33FF));
        assert_eq!(WIDE.linear(0x1_0000, 4), Some(0));
        assert_eq!(WIDE.linear(0xFFFC, 4), Some(0xFFFF_FFFC));
        assert_eq!(WIDE.linear(0xFFFD, 4), None);
        assert_eq!(LONG.linear(0x7FFF_FFFF_FFF8, 8), Some(0x7FFF_FFFF_FFF8));
        assert_eq!(LONG.linear(0x7FFF_FFFF_FFF9, 8), None);
        assert_eq!(LONG.linear(0x8000_0000_0000, 2), None);
        assert_eq!(LONG.linear(u64::MAX, 2), None);
    }
}
