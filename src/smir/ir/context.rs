//! Execution context and architecture dispatch for SMIR.

use crate::smir::ir::flags::{FlagState, MaterializedFlags};
use crate::smir::ir::memory::{ExclusiveMonitor, SmirMemory};
use crate::smir::ir::types::*;

pub use rax_smir::ir::context::*;

/// Architecture-specific register state
#[derive(Clone, Debug)]
pub enum ArchRegState {
    X86_64(X86RegState),
    Aarch64(Aarch64RegState),
    Hexagon(HexagonRegState),
    RiscV(RiscVRegState),
    Ebpf(EbpfRegState),
}

impl ArchRegState {
    /// Get the program counter
    pub fn pc(&self) -> GuestAddr {
        match self {
            ArchRegState::X86_64(x86) => x86.rip,
            ArchRegState::Aarch64(arm) => arm.pc,
            ArchRegState::Hexagon(hex) => hex.pc as u64,
            ArchRegState::RiscV(rv) => rv.pc,
            ArchRegState::Ebpf(ebpf) => ebpf.pc,
        }
    }

    /// Set the program counter
    pub fn set_pc(&mut self, pc: GuestAddr) {
        match self {
            ArchRegState::X86_64(x86) => x86.rip = pc,
            ArchRegState::Aarch64(arm) => arm.pc = pc,
            ArchRegState::Hexagon(hex) => hex.pc = pc as u32,
            ArchRegState::RiscV(rv) => rv.pc = pc,
            ArchRegState::Ebpf(ebpf) => ebpf.pc = pc,
        }
    }

    /// Get the stack pointer
    pub fn sp(&self) -> u64 {
        match self {
            ArchRegState::X86_64(x86) => x86.gpr[4], // RSP
            ArchRegState::Aarch64(arm) => arm.sp,
            ArchRegState::Hexagon(hex) => hex.sp as u64,
            ArchRegState::RiscV(rv) => rv.x[2],     // x2 = sp
            ArchRegState::Ebpf(ebpf) => ebpf.r[10], // r10 = fp
        }
    }

    /// Set the stack pointer
    pub fn set_sp(&mut self, sp: u64) {
        match self {
            ArchRegState::X86_64(x86) => x86.gpr[4] = sp,
            ArchRegState::Aarch64(arm) => arm.sp = sp,
            ArchRegState::Hexagon(hex) => hex.sp = sp as u32,
            ArchRegState::RiscV(rv) => rv.x[2] = sp,
            ArchRegState::Ebpf(ebpf) => ebpf.r[10] = sp,
        }
    }
}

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
    pub core: Option<crate::isa::hexagon::HexagonCore>,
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

/// Execution context for SMIR
pub struct SmirContext {
    /// Source architecture
    pub source_arch: SourceArch,
    /// Virtual register file
    pub vregs: VRegFile,
    /// Architecture-specific register state
    pub arch_regs: ArchRegState,
    /// Flag state
    pub flags: FlagState,
    /// Current program counter (guest)
    pub pc: GuestAddr,
    /// Instruction count
    pub insn_count: u64,
    /// Cycle count (estimated)
    pub cycle_count: u64,
    /// Exit reason (when execution stops)
    pub exit_reason: Option<ExitReason>,
    /// Debug state
    pub debug: DebugState,
    /// Exclusive monitor (for ARM LL/SC)
    pub exclusive_monitor: ExclusiveMonitor,
}

impl SmirContext {
    /// Create a new x86_64 context
    pub fn new_x86_64() -> Self {
        SmirContext {
            source_arch: SourceArch::X86_64,
            vregs: VRegFile::new(),
            arch_regs: ArchRegState::X86_64(X86RegState::new()),
            flags: FlagState::new(),
            pc: 0,
            insn_count: 0,
            cycle_count: 0,
            exit_reason: None,
            debug: DebugState::new(),
            exclusive_monitor: ExclusiveMonitor::new(),
        }
    }

    /// Create a new AArch64 context
    pub fn new_aarch64() -> Self {
        SmirContext {
            source_arch: SourceArch::Aarch64,
            vregs: VRegFile::new(),
            arch_regs: ArchRegState::Aarch64(Aarch64RegState::new()),
            flags: FlagState {
                materialized: MaterializedFlags::from_nzcv(0),
                ..FlagState::new()
            },
            pc: 0,
            insn_count: 0,
            cycle_count: 0,
            exit_reason: None,
            debug: DebugState::new(),
            exclusive_monitor: ExclusiveMonitor::new(),
        }
    }

    /// Create a new Hexagon context
    pub fn new_hexagon() -> Self {
        SmirContext {
            source_arch: SourceArch::Hexagon,
            vregs: VRegFile::new(),
            arch_regs: ArchRegState::Hexagon(HexagonRegState::new()),
            flags: FlagState::new(),
            pc: 0,
            insn_count: 0,
            cycle_count: 0,
            exit_reason: None,
            debug: DebugState::new(),
            exclusive_monitor: ExclusiveMonitor::new(),
        }
    }

    /// Create a new RISC-V context
    pub fn new_riscv() -> Self {
        SmirContext {
            source_arch: SourceArch::RiscV64,
            vregs: VRegFile::new(),
            arch_regs: ArchRegState::RiscV(RiscVRegState::new()),
            flags: FlagState::new(),
            pc: 0,
            insn_count: 0,
            cycle_count: 0,
            exit_reason: None,
            debug: DebugState::new(),
            exclusive_monitor: ExclusiveMonitor::new(),
        }
    }

    /// Create a new eBPF / Solana SBPF context
    pub fn new_ebpf() -> Self {
        SmirContext {
            source_arch: SourceArch::Ebpf,
            vregs: VRegFile::new(),
            arch_regs: ArchRegState::Ebpf(EbpfRegState::new()),
            flags: FlagState::new(),
            pc: 0,
            insn_count: 0,
            cycle_count: 0,
            exit_reason: None,
            debug: DebugState::new(),
            exclusive_monitor: ExclusiveMonitor::new(),
        }
    }

    /// Create an eBPF context with explicit stack, depth, and text policies.
    pub fn new_ebpf_with_config(config: rax_model_ebpf::EbpfConfig) -> Self {
        let mut ctx = Self::new_ebpf();
        ctx.arch_regs = ArchRegState::Ebpf(EbpfRegState::with_config(config));
        ctx
    }

    /// Read a virtual register
    pub fn read_vreg(&self, vreg: VReg) -> u64 {
        match vreg {
            VReg::Virtual(id) => self.vregs.get(id),
            VReg::Imm(val) => val as u64,
            VReg::Arch(reg) => self.read_arch_reg(reg),
        }
    }

    /// Write a virtual register
    pub fn write_vreg(&mut self, vreg: VReg, value: u64) {
        match vreg {
            VReg::Virtual(id) => self.vregs.set(id, value),
            VReg::Imm(_) => {} // Ignore writes to immediates
            VReg::Arch(reg) => self.write_arch_reg(reg, value),
        }
    }

    /// Read an architecture register
    pub fn read_arch_reg(&self, reg: ArchReg) -> u64 {
        match (&self.arch_regs, reg) {
            (ArchRegState::X86_64(x86), ArchReg::X86(r)) => x86.get_gpr_by_reg(r),
            (ArchRegState::Aarch64(arm), ArchReg::Arm(r)) => match r {
                ArmReg::X(n) => arm.get_x(n),
                ArmReg::Sp => arm.sp,
                ArmReg::Pc => arm.pc,
                ArmReg::Nzcv => arm.nzcv as u64,
                ArmReg::Fpcr => arm.fpcr as u64,
                ArmReg::Fpsr => arm.fpsr as u64,
                ArmReg::V(n) => arm.v[n as usize][0],
                ArmReg::Pstate => arm.pstate_bits(),
                ArmReg::SpEl(el) => arm.sp_bank(el).unwrap_or(0),
                ArmReg::SysReg(encoding) => arm.read_system_register(encoding).unwrap_or(0),
            },
            (ArchRegState::Hexagon(hex), ArchReg::Hexagon(r)) => match r {
                HexagonReg::R(n) => hex.get_r(n) as u64,
                HexagonReg::P(n) => hex.p[n as usize] as u64,
                HexagonReg::Pc => hex.pc as u64,
                HexagonReg::Ugp => hex.ugp as u64,
                HexagonReg::C5 => hex.c5 as u64,
                HexagonReg::FrameLimit => hex.frame_limit as u64,
                HexagonReg::FrameKey => hex.frame_key as u64,
                HexagonReg::PktCountLo | HexagonReg::PktCountHi => {
                    if !rax_model_hexagon::counters::Policy::new(
                        hex.hvm.as_ref(),
                        hex.hardware.as_deref(),
                        hex.user_packet_count_access,
                    )
                    .accessible
                    {
                        0
                    } else if matches!(r, HexagonReg::PktCountHi) {
                        hex.packet_count >> 32
                    } else {
                        hex.packet_count & 0xffff_ffff
                    }
                }
                HexagonReg::UpCycleLo
                | HexagonReg::UpCycleHi
                | HexagonReg::UTimerLo
                | HexagonReg::UTimerHi => {
                    let timer = matches!(r, HexagonReg::UTimerLo | HexagonReg::UTimerHi);
                    if (!timer && hex.hardware.as_deref().is_some_and(|hw| !hw.cycle_access()))
                        || !hex.clocks.accessible(hex.hvm.as_ref(), timer)
                    {
                        0
                    } else {
                        let ticks = if timer { hex.utimer } else { hex.upcycle };
                        if matches!(r, HexagonReg::UpCycleHi | HexagonReg::UTimerHi) {
                            ticks >> 32
                        } else {
                            ticks & 0xffff_ffff
                        }
                    }
                }
                HexagonReg::Gp => u64::from(hex.gp & !0x3f),
                HexagonReg::Lr => hex.lr as u64,
                HexagonReg::Sp => hex.sp as u64,
                HexagonReg::Fp => hex.fp as u64,
                HexagonReg::Lc0 => hex.lc[0] as u64,
                HexagonReg::Lc1 => hex.lc[1] as u64,
                HexagonReg::Sa0 => hex.sa[0] as u64,
                HexagonReg::Sa1 => hex.sa[1] as u64,
                HexagonReg::Usr => hex.usr as u64,
                HexagonReg::M(n) => hex.m[n as usize & 1] as u64,
                HexagonReg::Cs(n) => hex.cs[n as usize & 1] as u64,
                // Vector regs are accessed via read_vec; scalar read returns low 64 bits.
                HexagonReg::V(n) => hex.get_v(n)[0],
                HexagonReg::Q(n) => hex.get_q(n)[0],
            },
            (ArchRegState::RiscV(rv), ArchReg::RiscV(r)) => match r {
                RiscVReg::X(n) => rv.get_x(n),
                RiscVReg::F(n) => rv.f[n as usize],
                RiscVReg::Pc => rv.pc,
                // Vector register: low 64 bits (the opaque RvVector op accesses
                // the full 128-bit `rv.v` directly).
                RiscVReg::V(n) => {
                    u64::from_le_bytes(rv.v[n as usize & 0x1f][0..8].try_into().unwrap())
                }
                // Floating-point CSRs alias `fcsr` (fflags[4:0], frm[7:5]).
                RiscVReg::Csr(0x001) => (rv.fcsr & 0x1f) as u64, // fflags
                RiscVReg::Csr(0x002) => ((rv.fcsr >> 5) & 0x7) as u64, // frm
                RiscVReg::Csr(0x003) => rv.fcsr as u64,          // fcsr
                // Vector CSRs.
                RiscVReg::Csr(0x008) => rv.vstart,   // vstart
                RiscVReg::Csr(0x009) => rv.vcsr & 1, // vxsat
                RiscVReg::Csr(0x00a) => (rv.vcsr >> 1) & 3, // vxrm
                RiscVReg::Csr(0x00f) => rv.vcsr,     // vcsr
                RiscVReg::Csr(0x017) => rv.jvt,      // jvt
                RiscVReg::Csr(0xc20) => rv.vl,       // vl
                RiscVReg::Csr(0xc21) => rv.vtype,    // vtype
                RiscVReg::Csr(0xc22) => 16,          // vlenb = VLEN/8 (VLEN=128)
                _ => 0,
            },
            (ArchRegState::Ebpf(ebpf), ArchReg::Ebpf(r)) => match r {
                EbpfReg::R(n) => ebpf.get_r(n),
                EbpfReg::Pc => ebpf.pc,
            },
            _ => 0, // Architecture mismatch
        }
    }

    /// Write an architecture register
    pub fn write_arch_reg(&mut self, reg: ArchReg, value: u64) {
        match (&mut self.arch_regs, reg) {
            (ArchRegState::X86_64(x86), ArchReg::X86(r)) => x86.set_gpr_by_reg(r, value),
            (ArchRegState::Aarch64(arm), ArchReg::Arm(r)) => match r {
                ArmReg::X(n) => arm.set_x(n, value),
                ArmReg::Sp => arm.set_sp_value(value),
                ArmReg::Pc => arm.pc = value,
                ArmReg::Nzcv => {
                    arm.nzcv = value as u32;
                    self.flags.lazy = None;
                    self.flags.materialized = MaterializedFlags::from_nzcv(arm.nzcv);
                }
                ArmReg::Fpcr => arm.fpcr = value as u32,
                ArmReg::Fpsr => arm.fpsr = value as u32,
                ArmReg::V(n) => arm.v[n as usize][0] = value,
                ArmReg::Pstate => {
                    if !arm.set_pstate_value(value) {
                        self.exit_reason = Some(ExitReason::Unsupported {
                            addr: self.pc,
                            operation: "AArch64 PSTATE state",
                        });
                    } else {
                        self.flags.lazy = None;
                        self.flags.materialized = MaterializedFlags::from_nzcv(arm.nzcv);
                    }
                }
                ArmReg::SpEl(el) => {
                    arm.set_sp_bank(el, value);
                }
                ArmReg::SysReg(encoding) => {
                    arm.write_system_register(encoding, value);
                }
            },
            (ArchRegState::Hexagon(hex), ArchReg::Hexagon(r)) => match r {
                HexagonReg::R(n) => hex.set_r(n, value as u32),
                HexagonReg::P(n) => hex.p[n as usize] = value as u8,
                HexagonReg::Pc => hex.pc = value as u32,
                HexagonReg::Ugp => hex.ugp = value as u32,
                HexagonReg::C5 => hex.c5 = value as u32,
                HexagonReg::FrameLimit => hex.frame_limit = value as u32,
                HexagonReg::FrameKey => hex.frame_key = value as u32,
                HexagonReg::PktCountLo => {
                    hex.packet_count =
                        (hex.packet_count & 0xffff_ffff_0000_0000) | (value & 0xffff_ffff)
                }
                HexagonReg::PktCountHi => {
                    hex.packet_count = (hex.packet_count & 0xffff_ffff) | (value << 32)
                }
                // This is the host register interface. A guest control
                // transfer to either clock lifts to a read-only no-op.
                HexagonReg::UpCycleLo
                | HexagonReg::UpCycleHi
                | HexagonReg::UTimerLo
                | HexagonReg::UTimerHi => {
                    let target = if matches!(r, HexagonReg::UTimerLo | HexagonReg::UTimerHi) {
                        &mut hex.utimer
                    } else {
                        hex.clocks.reseed();
                        &mut hex.upcycle
                    };
                    *target = if matches!(r, HexagonReg::UpCycleHi | HexagonReg::UTimerHi) {
                        (*target & 0xffff_ffff) | (value << 32)
                    } else {
                        (*target & 0xffff_ffff_0000_0000) | (value & 0xffff_ffff)
                    };
                }
                HexagonReg::Gp => hex.gp = value as u32 & !0x3f,
                HexagonReg::Lr => hex.set_r(31, value as u32),
                HexagonReg::Sp => hex.set_r(29, value as u32),
                HexagonReg::Fp => hex.set_r(30, value as u32),
                HexagonReg::Lc0 => hex.lc[0] = value as u32,
                HexagonReg::Lc1 => hex.lc[1] = value as u32,
                HexagonReg::Sa0 => hex.sa[0] = value as u32,
                HexagonReg::Sa1 => hex.sa[1] = value as u32,
                HexagonReg::Usr => hex.usr = value as u32,
                HexagonReg::M(n) => hex.m[n as usize & 1] = value as u32,
                HexagonReg::Cs(n) => hex.cs[n as usize & 1] = value as u32,
                // Vector regs are written via write_vec; scalar write sets low 64 bits.
                HexagonReg::V(n) => {
                    let mut v = hex.get_v(n);
                    v[0] = value;
                    hex.set_v(n, v);
                }
                HexagonReg::Q(n) => {
                    let mut q = hex.get_q(n);
                    q[0] = value;
                    hex.set_q(n, q);
                }
            },
            (ArchRegState::RiscV(rv), ArchReg::RiscV(r)) => match r {
                RiscVReg::X(n) => rv.set_x(n, value),
                RiscVReg::F(n) => rv.f[n as usize] = value,
                RiscVReg::Pc => rv.pc = value,
                // Vector register: write the low 64 bits.
                RiscVReg::V(n) => {
                    rv.v[n as usize & 0x1f][0..8].copy_from_slice(&value.to_le_bytes())
                }
                // Floating-point CSRs alias `fcsr` (fflags[4:0], frm[7:5]).
                RiscVReg::Csr(0x001) => rv.fcsr = (rv.fcsr & !0x1f) | (value as u32 & 0x1f),
                RiscVReg::Csr(0x002) => rv.fcsr = (rv.fcsr & !0xe0) | ((value as u32 & 0x7) << 5),
                RiscVReg::Csr(0x003) => rv.fcsr = value as u32 & 0xff,
                // Vector CSRs.
                RiscVReg::Csr(0x008) => rv.vstart = value,
                RiscVReg::Csr(0x00f) => rv.vcsr = value,
                RiscVReg::Csr(0x017) => rv.jvt = value & !0x3f,
                RiscVReg::Csr(0xc20) => rv.vl = value,
                RiscVReg::Csr(0xc21) => rv.vtype = value,
                _ => {}
            },
            (ArchRegState::Ebpf(ebpf), ArchReg::Ebpf(r)) => match r {
                EbpfReg::R(n) => ebpf.set_r(n, value),
                EbpfReg::Pc => ebpf.pc = value,
            },
            _ => {} // Architecture mismatch
        }
    }

    /// Request an exit
    pub fn request_exit(&mut self, reason: ExitReason) {
        self.exit_reason = Some(reason);
    }

    /// Clear the vregs (for new block)
    pub fn clear_vregs(&mut self) {
        self.vregs.clear();
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_x86_context() {
        let mut ctx = SmirContext::new_x86_64();

        // Write via arch reg
        ctx.write_arch_reg(ArchReg::X86(X86Reg::Rax), 42);
        assert_eq!(ctx.read_arch_reg(ArchReg::X86(X86Reg::Rax)), 42);

        // Write via vreg
        let vreg = VReg::Arch(ArchReg::X86(X86Reg::Rbx));
        ctx.write_vreg(vreg, 100);
        assert_eq!(ctx.read_vreg(vreg), 100);

        // Opmask register
        let kreg = VReg::Arch(ArchReg::X86(X86Reg::K(3)));
        ctx.write_vreg(kreg, 0x55aa);
        assert_eq!(ctx.read_vreg(kreg), 0x55aa);

        // Virtual register
        let virt = VReg::Virtual(VirtualId(0));
        ctx.write_vreg(virt, 999);
        assert_eq!(ctx.read_vreg(virt), 999);

        // Immediate
        assert_eq!(ctx.read_vreg(VReg::Imm(123)), 123);
    }

    #[test]
    fn x86_x87_state_defaults_and_environment_resets_preserve_raw_registers() {
        let mut state = X86X87State::default();
        assert_eq!(state.control_word, 0x037F);
        assert_eq!(state.status_word, 0);
        assert_eq!(state.tag_word, 0xFFFF);
        assert_eq!(state.top(), 0);

        let raw = [0xFF, 0, 1, 2, 3, 4, 5, 6, 0xFE, 0x7F];
        state.regs[5] = raw;
        state.control_word = 0;
        state.status_word = 0xFFFF;
        state.tag_word = 0;
        state.data_ptr = u64::MAX;
        state.instr_ptr = u64::MAX;
        state.last_opcode = 0x07FF;
        state.clear_exceptions();
        assert_eq!(state.status_word, 0x7F00);
        assert_eq!(state.top(), 7);

        state.init();
        assert_eq!(
            state,
            X86X87State {
                regs: state.regs,
                ..Default::default()
            }
        );
        assert_eq!(state.regs[5], raw);
    }

    #[test]
    fn x86_x87_abridged_tags_use_physical_order_and_reconstruct_classes() {
        fn raw(significand: u64, exponent: u16) -> [u8; 10] {
            let mut value = [0u8; 10];
            value[..8].copy_from_slice(&significand.to_le_bytes());
            value[8..].copy_from_slice(&exponent.to_le_bytes());
            value
        }

        let mut state = X86X87State::default();
        state.regs[0] = raw(0x8000_0000_0000_0000, 0x3FFF); // valid 1.0
        state.regs[1] = raw(0, 0); // zero
        state.regs[2] = raw(0x8000_0000_0000_0000, 0x7FFF); // infinity: special
        state.regs[3] = raw(1, 1); // unnormal: special
        state.tag_word = 0;
        state.tag_word |= 0 << 0;
        state.tag_word |= 1 << 2;
        state.tag_word |= 2 << 4;
        state.tag_word |= 2 << 6;
        for physical in 4..8 {
            state.tag_word |= 3 << (physical * 2);
        }
        assert_eq!(state.abridged_tag_word(), 0x0F);

        state.tag_word = 0;
        state.restore_abridged_tag_word(0x0F);
        assert_eq!(state.tag_word & 0x00FF, 0b10_10_01_00);
        assert_eq!(state.tag_word & 0xFF00, 0xFF00);
    }

    #[test]
    fn test_aarch64_context() {
        let mut ctx = SmirContext::new_aarch64();

        // X0
        ctx.write_arch_reg(ArchReg::Arm(ArmReg::X(0)), 42);
        assert_eq!(ctx.read_arch_reg(ArchReg::Arm(ArmReg::X(0))), 42);

        // X31 (ZR) should always read as 0
        ctx.write_arch_reg(ArchReg::Arm(ArmReg::X(31)), 100);
        assert_eq!(ctx.read_arch_reg(ArchReg::Arm(ArmReg::X(31))), 0);
    }

    #[test]
    fn test_riscv_context() {
        let mut ctx = SmirContext::new_riscv();

        // x1 (ra)
        ctx.write_arch_reg(ArchReg::RiscV(RiscVReg::X(1)), 42);
        assert_eq!(ctx.read_arch_reg(ArchReg::RiscV(RiscVReg::X(1))), 42);

        // x0 should always read as 0
        ctx.write_arch_reg(ArchReg::RiscV(RiscVReg::X(0)), 100);
        assert_eq!(ctx.read_arch_reg(ArchReg::RiscV(RiscVReg::X(0))), 0);
    }
}
