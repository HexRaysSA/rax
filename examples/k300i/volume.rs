//! Minimal empty SEMC volume for the R2AE033 guest. All addresses below
//! refer to the unmodified raw image mapped at 0x44000000.
const BLOCK: usize = 1024;
const PARTITION: u32 = 2;
const BLOCKS: u32 = 18070; // Guest reports 18072 usable logical blocks, including 0 and 1.
const INODES: u16 = 128;
const LINKS: u16 = 170;
// Two superblocks, eight 128-byte inodes per block, 85 links per block.
const FIRST_DATA: u32 = 2 + INODES as u32 / 8 + LINKS as u32 / 85;

type Block = [u8; BLOCK];

// 0x44beea20 starts the 16-bit sum at the byte count.
fn checksum(bytes: &[u8]) -> u16 {
    bytes.iter().fold(bytes.len() as u16, |sum, &byte| {
        sum.wrapping_add(u16::from(byte))
    })
}

// The first 256 KiB flash block has one mapping page and 255 data pages.
// 0x44be7d4c scans 24-bit little-endian IDs followed by their state.
pub(super) fn initialize(region: &mut [u8]) {
    let mut pages = region[..256 * BLOCK].chunks_exact_mut(BLOCK);
    let map = pages.next().expect("fixed mapping page");
    map.fill(0xff);
    map[3] = 0x1f;
    for entry in map[4..].chunks_exact_mut(4) {
        entry[3] = 0x7f;
    }
    let mut entries = map[4..].chunks_exact_mut(4);
    let mut publish = |id: u32, data: &Block| {
        let entry = entries.next().expect("fixed volume fits first flash block");
        entry.copy_from_slice(&(0x1f00_0000 | id).to_le_bytes());
        pages
            .next()
            .expect("one page per entry")
            .copy_from_slice(data);
    };

    // 0x44be8e74 and 0x44be8efc read a 4-byte header and eight
    // 84-byte partition records. Only the UTF-16LE root name is present.
    let mut config = [0; BLOCK];
    config[0] = 2;
    config[2] = 20;
    config[8..10].copy_from_slice(&LINKS.to_le_bytes());
    config[10..12].copy_from_slice(&INODES.to_le_bytes());
    config[12] = b'/';
    config[76..80].copy_from_slice(&PARTITION.to_le_bytes());
    config[80..84].copy_from_slice(&BLOCKS.to_le_bytes());
    config[84] = 1; // clean mount
    publish(1, &config);

    // Empty directory inode 0, no extents. The remaining records are erased.
    let mut root = [0xff; BLOCK];
    root[..24].fill(0);
    root[4] = 2;
    let sum = checksum(&root[2..128]);
    root[..2].copy_from_slice(&sum.to_le_bytes());
    publish(PARTITION + 2, &root);
    for relative in 3..FIRST_DATA {
        publish(PARTITION + relative, &[0xff; BLOCK]);
    }

    // Match the descending free-list rebuild at 0x44beab1c and the
    // 255-entry spill chain at 0x44bed1e0. Entry zero links to the next page.
    let mut free = [0xff; BLOCK];
    let mut head = 0usize;
    for relative in (FIRST_DATA..BLOCKS).rev() {
        if head == 255 {
            publish(PARTITION + relative, &free);
            free.fill(0xff);
            head = 0;
        } else {
            head += 1;
        }
        free[head * 4..head * 4 + 4].copy_from_slice(&relative.to_le_bytes());
    }
    let mut header = [0; BLOCK];
    header[4] = head as u8;
    header[10..12].copy_from_slice(&(INODES - 1).to_le_bytes());
    let count = (BLOCKS - FIRST_DATA).to_le_bytes();
    header[20..24].copy_from_slice(&count);
    header[24..28].copy_from_slice(&count);
    let sum = checksum(&header[2..164]).wrapping_add(checksum(&free));
    header[..2].copy_from_slice(&sum.to_le_bytes());
    publish(PARTITION, &header);
    publish(PARTITION + 1, &free);
}

#[cfg(test)]
mod tests {
    use super::initialize;
    use std::collections::BTreeMap;

    #[test]
    fn free_chain_covers_all_data_blocks_once() {
        let mut region = vec![0xff; 256 * 1024];
        initialize(&mut region);
        let mut pages = BTreeMap::new();
        for (index, entry) in region[..1024].chunks_exact(4).enumerate().skip(1) {
            if entry[3] == 0x1f {
                let id = u32::from_le_bytes([entry[0], entry[1], entry[2], 0]);
                assert!(pages.insert(id, &region[index * 1024..][..1024]).is_none());
            } else {
                assert_eq!(entry, [255, 255, 255, 127]);
            }
        }
        let header = pages[&2];
        let mut free = pages[&3];
        let mut head = header[4] as usize;
        let mut sum = 1186u32;
        for &byte in header[2..164].iter().chain(free) {
            sum += u32::from(byte);
        }
        assert_eq!(u16::from_le_bytes([header[0], header[1]]), sum as u16);
        for expected in 20..18070u32 {
            let value = u32::from_le_bytes(free[4 * head..4 * head + 4].try_into().unwrap());
            assert_eq!(value, expected);
            if head == 0 {
                free = pages[&(value + 2)];
                head = 255;
            } else {
                head -= 1;
            }
        }
        assert_eq!(head, 0);
        assert_eq!(&free[..4], &[255; 4]);
        assert_eq!(&pages[&4][..6], &[24, 104, 0, 0, 2, 0]);
    }
}
