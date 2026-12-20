/// Zero-dependency FxHash-style non-cryptographic hasher for internal SMIR
/// compiler/optimizer/regalloc maps (`VReg`, `VirtualId`, `BlockId`, `ArchReg`,
/// etc.). Eliminates `SipHash-1-3` and `RandomState` initialization overhead
/// during hot JIT region compilation.
#[derive(Default)]
pub struct FastHasher {
    state: u64,
}

impl FastHasher {
    const K: u64 = 0x517cc1b727220a95;

    #[inline(always)]
    fn mix(&mut self, word: u64) {
        self.state = (self.state.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl std::hash::Hasher for FastHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline(always)]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let (chunk, rest) = bytes.split_at(8);
            self.mix(u64::from_ne_bytes(chunk.try_into().unwrap()));
            bytes = rest;
        }
        if bytes.len() >= 4 {
            let (chunk, rest) = bytes.split_at(4);
            self.mix(u64::from(u32::from_ne_bytes(chunk.try_into().unwrap())));
            bytes = rest;
        }
        if bytes.len() >= 2 {
            let (chunk, rest) = bytes.split_at(2);
            self.mix(u64::from(u16::from_ne_bytes(chunk.try_into().unwrap())));
            bytes = rest;
        }
        if let Some(&b) = bytes.first() {
            self.mix(u64::from(b));
        }
    }

    #[inline(always)]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline(always)]
    fn write_u16(&mut self, i: u16) {
        self.mix(u64::from(i));
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }

    #[inline(always)]
    fn write_i32(&mut self, i: i32) {
        self.mix(i as u64);
    }

    #[inline(always)]
    fn write_i64(&mut self, i: i64) {
        self.mix(i as u64);
    }
}

pub type FastBuildHasher = std::hash::BuildHasherDefault<FastHasher>;
pub type FastHashMap<K, V> = std::collections::HashMap<K, V, FastBuildHasher>;
pub type FastHashSet<K> = std::collections::HashSet<K, FastBuildHasher>;
