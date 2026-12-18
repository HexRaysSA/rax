//! User DMA version 1. Qualcomm hexagon-arch-tests test_dma.rs documents
//! the linear 16-byte and Type 0 rectangular 32-byte records.
use super::{Engine, Port};

const DONE: u32 = 1 << 31;
const BURST: usize = 256;

struct Region {
    rows: u32,
    width: u32,
    source_stride: u32,
    destination_stride: u32,
}

impl Region {
    fn decode(words: [u32; 8]) -> Option<Self> {
        let size = (words[1] >> 24) & 3;
        let width = words[5] & 0xffff;
        let source_stride = words[6] & 0xffff;
        let destination_stride = words[6] >> 16;
        match size {
            0 => Some(Self {
                rows: 1,
                width: words[1] & 0xff_ffff,
                source_stride: 0,
                destination_stride: 0,
            }),
            1 if words[4] == 0
                && words[7] == 0
                && width <= source_stride
                && width <= destination_stride =>
            {
                Some(Self {
                    rows: words[5] >> 16,
                    width,
                    source_stride,
                    destination_stride,
                })
            }
            _ => None,
        }
    }
}

fn page_remaining(address: u32) -> usize {
    4096 - (address as usize & 4095)
}

impl Engine {
    /// One scheduling quantum moves at most one row fragment. The cursor
    /// advances after the destination write. A subsequent fault on DONE
    /// retries only that store. Re-read the link on every visit so software
    /// can append to the active tail.
    pub(super) fn advance<P: Port>(&mut self, port: &mut P) -> Result<(), P::Error> {
        let address = self.state & !15;
        let big = port.big_endian();
        let mut bytes = [0u8; 32];
        port.read(address, &mut bytes[..16])?;
        port.writable(address, 16)?;
        let decode = |i: usize, bytes: &[u8; 32]| {
            let word = bytes[i * 4..i * 4 + 4].try_into().unwrap();
            if big {
                u32::from_be_bytes(word)
            } else {
                u32::from_le_bytes(word)
            }
        };
        let info = decode(1, &bytes);
        let rectangle = info >> 24 & 3 == 1;
        if info & DONE != 0 || rectangle && address & 31 != 0 {
            self.reject(address);
            return Ok(());
        }
        if rectangle {
            port.read(address + 16, &mut bytes[16..])?;
        }
        let words = std::array::from_fn(|i| decode(i, &bytes));
        let Some(region) = Region::decode(words) else {
            self.reject(address);
            return Ok(());
        };
        // At most (2^16 - 1)^2 bytes or one 24-bit linear length.
        let total = region.width * region.rows;
        if self.cursor > total {
            self.reject(address);
            return Ok(());
        }
        if self.cursor < total {
            let row = self.cursor / region.width;
            let col = self.cursor % region.width;
            let src = words[2]
                .wrapping_add(row * region.source_stride)
                .wrapping_add(col);
            let dst = words[3]
                .wrapping_add(row * region.destination_stride)
                .wrapping_add(col);
            let len = BURST
                .min((region.width - col) as usize)
                .min(page_remaining(src))
                .min(page_remaining(dst));
            let mut payload = [0; BURST];
            port.read(src, &mut payload[..len])?;
            port.write(dst, &payload[..len])?;
            self.cursor += len as u32;
        }
        if self.cursor == total {
            let done = info | DONE;
            let bytes = if big {
                done.to_be_bytes()
            } else {
                done.to_le_bytes()
            };
            port.write(address + 4, &bytes)?;
            self.start(words[0]);
        }
        Ok(())
    }
}
