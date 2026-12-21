//! AArch64 virt address map shared by device-tree construction and software execution.

use rax_core::error::{Error, Result};

/// UART base address for the PL011 (ARM PrimeCell UART)
pub const AARCH64_UART_BASE: u64 = 0x0900_0000;
/// Size of the PL011 register window in bytes.
pub const UART_SIZE: u64 = 0x1000;
/// PL011 interrupt: SPI 1 = GIC INTID 33
pub const AARCH64_UART_IRQ: u32 = 33;
/// GICv3 distributor base
pub const AARCH64_GICD_BASE: u64 = 0x0800_0000;
/// GICv3 redistributor region base
pub const AARCH64_GICR_BASE: u64 = 0x080A_0000;

/// Additional redistributors are outside RAM and the low UART/device aperture.
pub const AARCH64_GICR_HIGH_BASE: u64 = 0x40_0000_0000;

/// RAM base address
pub const AARCH64_RAM_BASE: u64 = 0x4000_0000;

/// GICv3 distributor frame size advertised in the device tree.
pub const GICD_SIZE: u64 = 0x1_0000;
/// GICv3 redistributor frame size per CPU (RD + SGI frames).
pub const GICR_SIZE_PER_CPU: u64 = 0x2_0000;

const MAX_REDISTRIBUTOR_BYTES: u64 = u8::MAX as u64 * GICR_SIZE_PER_CPU;

/// Choose the first frame-aligned high address outside guest RAM.
pub fn aarch64_redist_high_base(ram_end: u64) -> Result<u64> {
    let aligned = ram_end
        .checked_next_multiple_of(GICR_SIZE_PER_CPU)
        .ok_or_else(|| {
            Error::InvalidConfig("AArch64 RAM end overflows redistributor alignment".into())
        })?;
    let base = aligned.max(AARCH64_GICR_HIGH_BASE);
    base.checked_add(MAX_REDISTRIBUTOR_BYTES)
        .ok_or_else(|| Error::InvalidConfig("AArch64 high redistributor range overflows".into()))?;
    Ok(base)
}

/// A restored base must obey the same alignment and capacity rules as a new one.
pub fn valid_high_redist_base(base: u64) -> bool {
    base >= AARCH64_GICR_HIGH_BASE
        && base.is_multiple_of(GICR_SIZE_PER_CPU)
        && base.checked_add(MAX_REDISTRIBUTOR_BYTES).is_some()
}

/// Return the low and high redistributor windows as (base, length) byte pairs.
pub fn aarch64_redist_regions(count: u8, high_base: u64) -> [(u64, u64); 2] {
    let stride = GICR_SIZE_PER_CPU;
    let low_capacity = (AARCH64_UART_BASE - AARCH64_GICR_BASE) / stride;
    let low = u64::from(count).min(low_capacity);
    [
        (AARCH64_GICR_BASE, low * stride),
        (high_base, (u64::from(count) - low) * stride),
    ]
}

/// Resolve a byte address to its CPU index and offset inside the frame.
pub fn aarch64_redist_frame(addr: u64, count: u8, high_base: u64) -> Option<(usize, u64)> {
    let mut first_cpu = 0;
    for (base, size) in aarch64_redist_regions(count, high_base) {
        if addr >= base && addr - base < size {
            let offset = addr - base;
            return Some((
                first_cpu + (offset / GICR_SIZE_PER_CPU) as usize,
                offset % GICR_SIZE_PER_CPU,
            ));
        }
        first_cpu += (size / GICR_SIZE_PER_CPU) as usize;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redistributors_skip_the_uart_and_reach_the_last_cpu() {
        let high = AARCH64_GICR_HIGH_BASE;
        let count = u8::MAX;
        let frame = |address| aarch64_redist_frame(address, count, high);

        // 123 frames of 128 KiB fit from 0x080a0000 to the PL011 window.
        assert_eq!(frame(AARCH64_UART_BASE - 1), Some((122, 0x1_ffff)));
        assert_eq!(frame(AARCH64_UART_BASE), None);
        assert_eq!(frame(high - 1), None);
        assert_eq!(frame(high), Some((123, 0)));
        assert_eq!(frame(high + 132 * 0x2_0000 - 1), Some((254, 0x1_ffff)));
        assert_eq!(frame(high + 132 * 0x2_0000), None);
        assert_eq!(aarch64_redist_frame(high, 123, high), None);
    }

    #[test]
    fn high_region_must_fit_after_alignment() {
        let high = AARCH64_GICR_HIGH_BASE;
        assert_eq!(aarch64_redist_high_base(0).unwrap(), high);
        assert_eq!(aarch64_redist_high_base(high + 1).unwrap(), high + 0x2_0000);
        assert!(!valid_high_redist_base(high - 1));
        assert!(!valid_high_redist_base(high + 1));

        let last = u64::MAX - 0x1ff_ffff;
        assert!(valid_high_redist_base(last));
        assert_eq!(aarch64_redist_high_base(last).unwrap(), last);
        assert!(aarch64_redist_high_base(last + 1).is_err());
        assert!(aarch64_redist_high_base(u64::MAX).is_err());
    }
}
