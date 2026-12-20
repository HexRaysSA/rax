/// RISC-V register state
#[derive(Clone, Debug)]
pub struct RiscVRegState {
    /// Integer registers x0-x31 (x0 is hardwired to 0)
    pub x: [u64; 32],
    /// Floating-point registers f0-f31
    pub f: [u64; 32],
    /// Program counter
    pub pc: u64,
    /// Floating-point CSR
    pub fcsr: u32,
    /// Vector registers v0-v31 (VLEN = 128 → 16 bytes each, little-endian).
    pub v: [[u8; 16]; 32],
    /// Vector length CSR (`vl`): active element count.
    pub vl: u64,
    /// Vector type CSR (`vtype`): SEW/LMUL/ta/ma/vill encoding.
    pub vtype: u64,
    /// Vector start index CSR (`vstart`).
    pub vstart: u64,
    /// Packed `vcsr` = {vxrm[2:1], vxsat[0]} (fixed-point rounding/saturation).
    pub vcsr: u64,
    /// Zcmt jump-vector-table CSR (`jvt`).
    pub jvt: u64,
}

impl Default for RiscVRegState {
    fn default() -> Self {
        Self::new()
    }
}

impl RiscVRegState {
    pub fn new() -> Self {
        RiscVRegState {
            x: [0; 32],
            f: [0; 32],
            pc: 0,
            fcsr: 0,
            v: [[0; 16]; 32],
            vl: 0,
            vtype: 0,
            vstart: 0,
            vcsr: 0,
            jvt: 0,
        }
    }

    /// Get integer register (x0 always returns 0)
    pub fn get_x(&self, n: u8) -> u64 {
        if n == 0 { 0 } else { self.x[n as usize & 0x1F] }
    }

    /// Set integer register (writes to x0 are ignored)
    pub fn set_x(&mut self, n: u8, val: u64) {
        if n != 0 {
            self.x[n as usize & 0x1F] = val;
        }
    }
}
