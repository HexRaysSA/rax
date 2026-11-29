//! AArch32 register-pair transfers through the shared physical monitor.

use vm_memory::{GuestMemoryError, GuestMemoryMmap};

use crate::vm::memory::reservations::{Monitor, preflight_read};

pub(crate) fn load(
    monitor: &Monitor,
    memory: &GuestMemoryMmap,
    pa: u32,
    size: u8,
    big_endian: bool,
) -> Result<u64, GuestMemoryError> {
    let address = u64::from(pa);
    let width = usize::from(size);
    preflight_read(memory, address, width)?;
    let bytes = monitor.read_exclusive(memory, address, width)?;
    Ok(match size {
        1 => u64::from(bytes[0]),
        2 => {
            let halfword: [u8; 2] = bytes[..2].try_into().unwrap();
            u64::from(if big_endian {
                u16::from_be_bytes(halfword)
            } else {
                u16::from_le_bytes(halfword)
            })
        }
        4 => u64::from(read_word(&bytes, big_endian)),
        8 => {
            let first = read_word(&bytes[..4], big_endian);
            let second = read_word(&bytes[4..], big_endian);
            u64::from(first) | (u64::from(second) << 32)
        }
        _ => unreachable!("invalid AArch32 exclusive width"),
    })
}

pub(crate) fn store(
    monitor: &Monitor,
    memory: &GuestMemoryMmap,
    pa: u32,
    size: u8,
    value: u64,
    big_endian: bool,
) -> Result<bool, GuestMemoryError> {
    let mut bytes = [0; 8];
    match size {
        1 => bytes[0] = value as u8,
        2 => {
            let halfword = value as u16;
            bytes[..2].copy_from_slice(&if big_endian {
                halfword.to_be_bytes()
            } else {
                halfword.to_le_bytes()
            });
        }
        4 | 8 => {
            bytes[..4].copy_from_slice(&write_word(value as u32, big_endian));
            if size == 8 {
                bytes[4..].copy_from_slice(&write_word((value >> 32) as u32, big_endian));
            }
        }
        _ => unreachable!("invalid AArch32 exclusive width"),
    }
    monitor.write_exclusive(memory, u64::from(pa), &bytes[..usize::from(size)])
}

fn read_word(bytes: &[u8], big_endian: bool) -> u32 {
    let word = bytes.try_into().unwrap();
    if big_endian {
        u32::from_be_bytes(word)
    } else {
        u32::from_le_bytes(word)
    }
}

fn write_word(value: u32, big_endian: bool) -> [u8; 4] {
    if big_endian {
        value.to_be_bytes()
    } else {
        value.to_le_bytes()
    }
}
