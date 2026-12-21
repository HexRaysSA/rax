//! Register and processor state for one Hexagon thread.

use rax_smir::ir::context::VecValue;

#[cfg(feature = "guest-hexagon")]
use rax_isa_hexagon::HexagonCore;

/// Hexagon register state
#[derive(Clone, Debug, Default)]
pub struct HexagonRegState {
    /// Host-controlled ISDB enable. A guest BRKPT is inert by default.
    pub isdb_enabled: bool,
    /// Host destinations and ETM permission for this guest thread.
    pub trace_ports: rax_model_hexagon::HexagonTracePorts,
    /// Guest mode is opt-in. The ordinary Hexagon interpreter uses flat memory.
    pub hvm: Option<rax_model_hexagon::HexagonHvm>,
    /// Hardware Monitor state and virtualized HVM state are mutually exclusive.
    pub hardware: Option<Box<rax_model_hexagon::HexagonHardware>>,
    /// Optional shared Monitor processor, paired with a hardware thread file.
    #[cfg(feature = "guest-hexagon")]
    pub core: Option<HexagonCore>,
    /// The DMA engine belongs to this Hexagon thread.
    pub dma: rax_model_hexagon::HexagonDma,
    /// General purpose registers R0-R31
    pub r: [u32; 32],
    /// Predicate registers P0-P3 (full 8-bit value: 0x00/0xff for scalar
    /// compares, per-lane masks for vector compares — matches the Hexagon
    /// byte-granular predicate model).
    pub p: [u8; 4],
    /// Program counter
    pub pc: u32,
    /// User general pointer (C10), including low bits.
    pub ugp: u32,
    /// Opaque C5 storage, also the high word of C5:4.
    pub c5: u32,
    pub frame_limit: u32,
    pub frame_key: u32,
    /// Hardware packet count, independent of the interpreter budget.
    pub packet_count: u64,
    pub upcycle: u64,
    pub utimer: u64,
    pub clocks: rax_model_hexagon::HexagonClockControls,
    /// None selects flat/Comet defaults for User accesses to C19:18.
    pub user_packet_count_access: Option<bool>,
    /// Global pointer
    pub gp: u32,
    /// Link register (R31)
    pub lr: u32,
    /// Stack pointer (R29)
    pub sp: u32,
    /// Frame pointer (R30)
    pub fp: u32,
    /// Loop count registers
    pub lc: [u32; 2],
    /// Loop start address registers
    pub sa: [u32; 2],
    /// User status register
    pub usr: u32,
    /// Effective five-bit FP enable mask if USR[29:25] awaits isync.
    /// A newly initialized register file uses USR directly.
    pub fp_trap_enables: Option<u8>,
    /// HVX vector registers V0-V31 (1024-bit each)
    pub v: [VecValue; 32],
    /// HVX vector predicate registers Q0-Q3 (128-bit; stored in lanes 0-1)
    pub q: [VecValue; 4],
    /// Modifier registers M0/M1
    pub m: [u32; 2],
    /// Circular-buffer start registers CS0/CS1
    pub cs: [u32; 2],
}

impl HexagonRegState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_r(&self, n: u8) -> u32 {
        self.r[n as usize & 0x1F]
    }

    pub fn set_r(&mut self, n: u8, val: u32) {
        self.r[n as usize & 0x1F] = val;
        match n & 0x1f {
            29 => self.sp = val,
            30 => self.fp = val,
            31 => self.lr = val,
            _ => {}
        }
    }

    pub fn get_v(&self, n: u8) -> VecValue {
        self.v[n as usize & 0x1F]
    }

    pub fn set_v(&mut self, n: u8, val: VecValue) {
        self.v[n as usize & 0x1F] = val;
    }

    pub fn get_q(&self, n: u8) -> VecValue {
        self.q[n as usize & 0x3]
    }

    pub fn set_q(&mut self, n: u8, val: VecValue) {
        self.q[n as usize & 0x3] = val;
    }
}
