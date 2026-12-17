//! Observed layout of K300 R2BA010 FS EMEA 6 RED36. This is deliberately
//! image-specific. The digest identifies the fixture, it does not verify a signature.
use sha2::{Digest, Sha256};

const HASH: &str = "13056d7ff45548124a9cca31e2b7e21696f9ec802f5df6460681d43fc366cdd9";
const START: usize = 0x3cd;
const SIZE: usize = 0x10000;
const COUNT: usize = 76;

pub(super) fn load(flash: &mut [u8], image: &[u8]) -> Result<(), String> {
    if format!("{:x}", Sha256::digest(image)) != HASH {
        return Err(format!(
            "expected K300 R2BA010 FS EMEA 6 RED36 FBN SHA-256 {HASH}"
        ));
    }
    load_records(flash, image)
}

fn load_records(flash: &mut [u8], image: &[u8]) -> Result<(), String> {
    let end = START + COUNT * (SIZE + 8);
    // The final record is a four-byte write immediately after sector 75.
    if image.get(end..end + 12) != Some(&[0, 0, 0x2c, 0x45, 4, 0, 0, 0, 0x54, 0x12, 0xcd, 0xab]) {
        return Err("missing FBN end record".into());
    }
    let records = image[START..end].chunks_exact(SIZE + 8);
    for (i, record) in records.clone().enumerate() {
        let address = if i < 32 {
            0x44d0_0000 + i as u32 * SIZE as u32
        } else {
            0x4500_0000 + (i - 32) as u32 * SIZE as u32
        };
        if record[..4] != address.to_le_bytes() || record[4..8] != (SIZE as u32).to_le_bytes() {
            return Err(format!("invalid FBN sector {i}"));
        }
    }
    for record in records {
        let offset = (u32::from_le_bytes(record[..4].try_into().unwrap()) - super::FLASH) as usize;
        flash[offset..offset + SIZE].copy_from_slice(&record[8..]);
    }
    flash[0x12c0000..0x12c0004].copy_from_slice(&image[end + 8..end + 12]);
    // A separate blank GDFS. 0x44670e20 describes eight physical blocks.
    // 0x44670020 reads the logical indices. Leave one erased spare.
    for index in 0..7 {
        let offset = 0xf00000 + index * 0x20000;
        flash[offset..offset + 4].copy_from_slice(&[15, index as u8, 0, 0]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sector_boundaries_gap_and_short_record() {
        let mut image = vec![0; START];
        for i in 0..COUNT {
            let address = 0x44d00000u32 + (i as u32 + if i >= 32 { 16 } else { 0 }) * 65536;
            image.extend(address.to_le_bytes());
            image.extend(65536u32.to_le_bytes());
            image.resize(image.len() + SIZE, i as u8);
        }
        image.extend([0, 0, 0x2c, 0x45, 4, 0, 0, 0, 0x54, 0x12, 0xcd, 0xab]);
        let mut flash = vec![0xff; 32 << 20];
        assert!(load(&mut flash, &image).is_err());
        assert!(load_records(&mut flash, &image[..image.len() - 1]).is_err());
        image[START + 75 * (SIZE + 8) + 2] ^= 1;
        assert!(load_records(&mut flash, &image).is_err());
        assert_eq!(flash[0xd00000], 0xff);
        image[START + 75 * (SIZE + 8) + 2] ^= 1;
        load_records(&mut flash, &image).unwrap();
        assert_eq!(flash[0xcfffff], 0xff);
        assert_eq!(flash[0xd00000], 0);
        assert_eq!(flash[0xefffff], 31);
        assert_eq!(&flash[0xfc0000..0xfc0005], &[15, 6, 0, 0, 255]);
        assert!(flash[0xfe0000..0x1000000].iter().all(|&b| b == 255));
        assert_eq!(flash[0x1000000], 32);
        assert_eq!(flash[0x12bffff], 75);
        assert_eq!(&flash[0x12c0000..0x12c0004], &[0x54, 0x12, 0xcd, 0xab]);
        assert_eq!(flash[0x12c0004], 255);
    }
}
