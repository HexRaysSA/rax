//! Guest-visible capacity and host backing allocation limits.

use rax_core::Result;

pub const PAGE_SIZE: u64 = 4096;
pub const GUEST_MEMORY_PADDING: u64 = 4 * 1024 * 1024 * 1024u64;
pub const MAX_GUEST_MEMORY_BYTES: u64 = 64 * 1024 * 1024 * 1024u64;

pub fn align_up(value: u64, align: u64) -> u64 {
    if align == 0 {
        return value;
    }
    let mask = align - 1;
    (value + mask) & !mask
}

fn checked_align_up(value: u64, align: u64) -> Option<u64> {
    if align == 0 {
        return Some(value);
    }
    let mask = align.checked_sub(1)?;
    value.checked_add(mask).map(|v| v & !mask)
}

pub fn align_down(value: u64, align: u64) -> u64 {
    if align == 0 {
        return value;
    }
    value & !(align - 1)
}

pub fn validate_guest_memory_size(size_bytes: u64) -> Result<()> {
    let _ = checked_guest_memory_sizes(size_bytes)?;
    Ok(())
}

pub fn checked_guest_memory_sizes(size_bytes: u64) -> Result<(u64, u64)> {
    let reported_size = checked_align_up(size_bytes, PAGE_SIZE).ok_or_else(|| {
        rax_core::error::Error::InvalidConfig("guest memory size overflow".to_string())
    })?;

    if reported_size > MAX_GUEST_MEMORY_BYTES {
        return Err(rax_core::error::Error::InvalidConfig(format!(
            "guest memory must not exceed {} GiB",
            MAX_GUEST_MEMORY_BYTES >> 30
        )));
    }

    let padded = reported_size
        .checked_add(GUEST_MEMORY_PADDING)
        .ok_or_else(|| {
            rax_core::error::Error::InvalidConfig("guest memory size overflow".to_string())
        })?;
    let actual_size = checked_align_up(padded, PAGE_SIZE).ok_or_else(|| {
        rax_core::error::Error::InvalidConfig("guest memory size overflow".to_string())
    })?;

    if actual_size > usize::MAX as u64 {
        return Err(rax_core::error::Error::InvalidConfig(
            "guest memory does not fit in host address size".to_string(),
        ));
    }

    Ok((reported_size, actual_size))
}
