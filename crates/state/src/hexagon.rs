use serde::{Deserialize, Serialize};

/// Hexagon general and control registers.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HexagonRegisters {
    pub r: [u32; 32],
    /// Predicate registers P0..P3. Each is an 8-bit register (hardware width);
    /// scalar compares write 0x00/0xff, vector compares set per-lane bits, and
    /// conditional execution tests only the least-significant bit.
    pub p: [u8; 4],
    pub c: [u32; 32],
    /// HVX vector registers V0..V31. Each is 1024-bit (128 bytes), stored as 32
    /// little-endian u32 words.
    pub v: [[u32; 32]; 32],
    /// HVX vector predicate registers Q0..Q3 (128-bit, one bit per vector byte),
    /// stored as 4 u32 words each.
    pub q: [[u32; 4]; 4],
}

impl Default for HexagonRegisters {
    fn default() -> Self {
        HexagonRegisters {
            r: [0u32; 32],
            p: [0u8; 4],
            c: [0u32; 32],
            v: [[0u32; 32]; 32],
            q: [[0u32; 4]; 4],
        }
    }
}

impl HexagonRegisters {
    pub fn pc(&self) -> u32 {
        self.c[9]
    }

    pub fn set_pc(&mut self, pc: u32) {
        self.c[9] = pc;
    }

    pub fn usr(&self) -> u32 {
        self.c[8]
    }

    pub fn set_usr(&mut self, value: u32) {
        self.c[8] = value;
    }

    pub fn predicate(&self, index: usize) -> u8 {
        self.p[index]
    }

    pub fn set_predicate(&mut self, index: usize, value: u8) {
        self.p[index] = value;
        self.c[4] = self.pack_predicates();
    }

    pub fn control(&self, index: usize) -> u32 {
        if index == 4 {
            self.pack_predicates()
        } else if index == 11 {
            // V69 Table 2-8. Raw register images may contain low GP bits.
            self.c[index] & !0x3f
        } else {
            self.c[index]
        }
    }

    pub fn set_control(&mut self, index: usize, value: u32) {
        if index == 4 {
            self.unpack_predicates(value);
        } else if index == 11 {
            // GP (C11): the low 6 bits are hardwired to zero (64-byte aligned).
            self.c[11] = value & !0x3f;
        } else {
            self.c[index] = value;
        }
    }

    fn pack_predicates(&self) -> u32 {
        let mut value = 0u32;
        for (idx, byte) in self.p.iter().enumerate() {
            value |= (*byte as u32) << (8 * idx);
        }
        value
    }

    fn unpack_predicates(&mut self, value: u32) {
        for idx in 0..self.p.len() {
            self.p[idx] = (value >> (8 * idx)) as u8;
        }
        self.c[4] = value;
    }
}

/// Complete Hexagon CPU state snapshot.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HexagonCpuState {
    pub regs: HexagonRegisters,
}
