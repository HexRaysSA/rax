//! Linux ARM ATAG boot parameter list builder (`Documentation/arch/arm/booting.rst`).
//!
//! Constructs little-endian word-aligned tag lists starting with `ATAG_CORE` (`0x5441_0001`),
//! `ATAG_MEM` (`0x5441_0002`), optional `ATAG_INITRD2` (`0x5442_0005`), optional
//! `ATAG_CMDLINE` (`0x5441_0009`), and terminating with `ATAG_NONE` (`0x0000_0000`).

pub const ATAG_NONE: u32 = 0x0000_0000;
pub const ATAG_CORE: u32 = 0x5441_0001;
pub const ATAG_MEM: u32 = 0x5441_0002;
pub const ATAG_INITRD2: u32 = 0x5442_0005;
pub const ATAG_CMDLINE: u32 = 0x5441_0009;

/// Default physical offset from `ram_base` for the ATAG list (`0x100`).
pub const ATAGS_RAM_OFFSET: u64 = 0x0000_0100;

/// Build a complete little-endian ATAG byte buffer for a 32-bit ARM board.
pub fn build_atags(
    ram_base: u32,
    ram_size: u32,
    initrd: Option<(u32, u32)>,
    cmdline: Option<&str>,
) -> Vec<u8> {
    let mut words = Vec::with_capacity(64);

    // 1. ATAG_CORE (size = 5 words: flags=0, pagesize=4096, rootdev=0)
    words.extend_from_slice(&[5, ATAG_CORE, 0, 4096, 0]);

    // 2. ATAG_MEM (size = 4 words: size, start)
    words.extend_from_slice(&[4, ATAG_MEM, ram_size, ram_base]);

    // 3. Optional ATAG_INITRD2 (size = 4 words: start, size)
    if let Some((start, size)) = initrd
        && size > 0
    {
        words.extend_from_slice(&[4, ATAG_INITRD2, start, size]);
    }

    // 4. Optional ATAG_CMDLINE (size = 2 + ceil((len + 1) / 4) words)
    if let Some(cmd) = cmdline {
        let trimmed = cmd.trim_end_matches('\0');
        if !trimmed.is_empty() {
            let mut str_bytes = Vec::with_capacity(trimmed.len() + 4);
            str_bytes.extend_from_slice(trimmed.as_bytes());
            str_bytes.push(0);
            while str_bytes.len() % 4 != 0 {
                str_bytes.push(0);
            }
            let tag_words = 2 + (str_bytes.len() / 4) as u32;
            words.push(tag_words);
            words.push(ATAG_CMDLINE);
            for chunk in str_bytes.chunks_exact(4) {
                words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
    }

    // 5. Terminator: size = 0, tag = ATAG_NONE
    words.extend_from_slice(&[0, ATAG_NONE]);

    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}
