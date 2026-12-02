//! ARMv6 JIT dispatch. Instructions requiring the architectural executor
//! keep a byte-verified decoded entry, including privileged instructions.

use std::collections::HashMap;
use std::sync::Arc;

use crate::isa::arm::Decoder;
use crate::isa::arm::decoder::DecodedInsn;

const CAPACITY: usize = 4096;

struct DecodedEntry {
    raw: u32,
    len: usize,
    insn: Option<Arc<DecodedInsn>>,
}

pub(super) struct Jit {
    pub(super) enabled: bool,
    decoded: HashMap<(u32, bool), DecodedEntry>,
}

impl Jit {
    pub(super) fn new() -> Self {
        Self {
            enabled: std::env::var_os("RAX_NO_JIT").is_none(),
            decoded: HashMap::new(),
        }
    }

    pub(super) fn clear(&mut self) {
        self.decoded.clear();
    }

    pub(super) fn decode(
        &mut self,
        decoder: &mut Decoder,
        pc: u32,
        thumb: bool,
        raw: u32,
        bytes: &[u8],
    ) -> Option<Arc<DecodedInsn>> {
        let key = (pc, thumb);
        if let Some(entry) = self.decoded.get(&key) {
            if entry.raw == raw && entry.len == bytes.len() {
                return entry.insn.clone();
            }
        } else if self.decoded.len() >= CAPACITY {
            self.decoded.clear();
        }
        let insn = decoder.decode(bytes).ok().map(Arc::new);
        self.decoded.insert(
            key,
            DecodedEntry {
                raw,
                len: bytes.len(),
                insn: insn.clone(),
            },
        );
        insn
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helper_entries_are_byte_verified_and_cache_system_instructions() {
        let mut jit = Jit::new();
        let mut decoder = Decoder::new_aarch32();
        let pc = 0x5000_8000;
        let read_cp15 = 0xee10_0f10u32;
        let add = 0xe280_0001u32;
        let mut decode = |raw: u32| {
            jit.decode(&mut decoder, pc, false, raw, &raw.to_le_bytes())
                .unwrap()
        };
        let system = decode(read_cp15);
        assert!(Arc::ptr_eq(&system, &decode(read_cp15)));
        assert_eq!(decode(add).raw, add);
        assert!(!Arc::ptr_eq(&system, &decode(read_cp15)));
    }
}
