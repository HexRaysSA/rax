//! RISC-V hart state, stepping and state transfer.
//!
//! [`RiscVCpu`] owns the architectural register files, CSRs and PC, and a
//! [`Memory`] backing store. [`step`](RiscVCpu::step) fetches, decodes and
//! executes exactly one instruction, returning a [`RiscVExit`] describing how
//! control left the instruction (normal retire, environment call, breakpoint,
//! wait-for-interrupt, or a synchronous trap).

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use rax_core::attempt::{AttemptLog, Tables};
use rax_memory::log::AccessLog;
use rax_model_riscv::{Insn, MemError, Memory, Xlen};

pub mod checkpoint;
mod identity;
pub(crate) mod spin_wait;
mod state_transfer;
mod stepping;
mod user_mode;

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use crate::jit::{NativeOutcome, NativeRun, RiscVJitStats, SliceOptions, SliceTime};
pub use rax_model_riscv::vector::{VLEN, VLENB};
pub use rax_model_riscv::{Priv, RiscVConfig, RiscVExit, Trap, cause};

/// Hasher for the 12-bit CSR numbers. Trap handlers access these registers so
/// often that the default hasher would dominate the access.
#[derive(Default)]
pub(crate) struct CsrHasher(u64);

impl Hasher for CsrHasher {
    fn finish(&self) -> u64 {
        // Spread the number over the bits that the table uses.
        self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 << 8) | u64::from(byte);
        }
    }

    fn write_u16(&mut self, number: u16) {
        self.0 = u64::from(number);
    }
}

/// A single RISC-V hart.
pub struct RiscVCpu {
    pub(crate) cfg: RiscVConfig,
    /// Integer registers `x0..x31` (`x0` is hardwired zero).
    pub(crate) x: [u64; 32],
    /// Floating-point registers `f0..f31` (raw bits, NaN-boxed for single).
    pub(crate) f: [u64; 32],
    /// Program counter.
    pub(crate) pc: u64,
    /// Floating-point control/status (`frm` in [7:5], `fflags` in [4:0]).
    pub(crate) fcsr: u32,
    /// Current privilege level.
    pub(crate) priv_: Priv,
    /// Most recent LR virtual address; shared backing monitors own validity.
    pub(crate) reservation: Option<u64>,

    // ---- machine-mode trap CSRs (subset) ----
    pub(crate) mstatus: u64,
    pub(crate) mtvec: u64,
    pub(crate) mepc: u64,
    pub(crate) sepc: u64,
    pub(crate) mcause: u64,
    pub(crate) mtval: u64,
    pub(crate) mscratch: u64,
    pub(crate) mie: u64,
    pub(crate) mip: u64,
    pub(crate) external_seip: bool,
    pub(crate) medeleg: u64,
    pub(crate) mideleg: u64,
    pub(crate) mcounteren: u64,
    pub(crate) scounteren: u64,
    pub(crate) mhartid: u64,
    pub(crate) jvt: u64,

    // ---- supervisor-mode CSRs without a machine-mode view ----
    pub(crate) sscratch: u64,
    pub(crate) stvec: u64,
    pub(crate) scause: u64,
    pub(crate) stval: u64,
    /// Zero unless it selects a translation.
    pub(crate) satp: u64,

    // ---- counters ----
    pub(crate) cycle: u64,
    pub(crate) time: u64,
    pub(crate) instret: u64,

    // ---- vector state (V extension) ----
    pub(crate) vl: u64,
    pub(crate) vtype: u64,
    pub(crate) vstart: u64,
    pub(crate) vxrm: u64,
    pub(crate) vxsat: u64,
    /// Vector register file: 32 registers of VLEN bits, stored as a flat byte
    /// array (register `r` element-byte `b` at `v[r*VLENB + b]`), so LMUL groups
    /// and element strides index naturally.
    pub(crate) v: [u8; 32 * VLENB as usize],

    /// The unmodeled CSR addresses of Xsoteria, which include that of `satp`.
    pub(crate) ext_csr: HashMap<u16, u64, BuildHasherDefault<CsrHasher>>,

    /// Guest memory.
    pub(crate) mem: Box<dyn Memory>,

    /// Asynchronous host wakeup / JIT safepoint kick handle.
    pub(crate) kick: std::sync::Arc<rax_core::sync::kick::VcpuKick>,

    /// Scheduling of the host thread, without architectural effect.
    pub(crate) spin_wait: spin_wait::SpinWait,

    /// What the interpreter attempts, for an owner that observes execution.
    pub(crate) attempts: AttemptLog,
    /// What it loads and stores.
    pub(crate) access_log: AccessLog,
    /// The page tables of the data accesses of machine mode, for the log.
    pub(crate) machine_data_tables: Option<Tables>,

    /// Opt-in SMIR JIT cache for single-step blocks and bounded run regions. The
    /// ordinary [`step`](Self::step) and [`run`](Self::run) paths never consult it.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(crate) jit: crate::jit::RiscVJitCache,
}

impl RiscVCpu {
    /// Create a hart with the given configuration and memory.
    pub fn new(cfg: RiscVConfig, mem: Box<dyn Memory>) -> Self {
        RiscVCpu {
            cfg,
            x: [0; 32],
            f: [0; 32],
            pc: 0,
            fcsr: 0,
            priv_: Priv::Machine,
            reservation: None,
            mstatus: 0,
            mtvec: 0,
            mepc: 0,
            sepc: 0,
            mcause: 0,
            mtval: 0,
            mscratch: 0,
            mie: 0,
            mip: 0,
            external_seip: false,
            medeleg: 0,
            mideleg: 0,
            mcounteren: 0,
            scounteren: 0,
            mhartid: 0,
            jvt: 0,
            sscratch: 0,
            stvec: 0,
            scause: 0,
            stval: 0,
            satp: 0,
            cycle: 0,
            time: 0,
            instret: 0,
            vl: 0,
            vtype: 0,
            vstart: 0,
            vxrm: 0,
            vxsat: 0,
            v: [0; 32 * VLENB as usize],
            ext_csr: HashMap::default(),
            mem,
            kick: std::sync::Arc::new(rax_core::sync::kick::VcpuKick::new()),
            spin_wait: spin_wait::SpinWait::default(),
            attempts: AttemptLog::default(),
            access_log: AccessLog::default(),
            machine_data_tables: None,
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            jit: crate::jit::RiscVJitCache::default(),
        }
    }

    /// The log of the instructions that [`step`](Self::step) attempts.
    pub fn attempt_log(&mut self) -> &mut AttemptLog {
        &mut self.attempts
    }

    /// Access this hart's asynchronous wakeup / JIT safepoint kick handle.
    pub fn kick(&self) -> &std::sync::Arc<rax_core::sync::kick::VcpuKick> {
        &self.kick
    }

    /// Replace this hart's asynchronous wakeup / JIT safepoint kick handle.
    pub fn set_kick(&mut self, kick: std::sync::Arc<rax_core::sync::kick::VcpuKick>) {
        self.kick = kick;
    }

    /// Warm-reset architectural state to power-on values and jump to `entry`,
    /// keeping the configuration and guest memory (and thus MMIO-backed device
    /// state) intact. Models a self-triggered SoC reset for embedded firmware
    /// that reboots itself as part of its boot sequence. Counters are preserved
    /// for diagnostics.
    pub fn reset(&mut self, entry: u64) {
        self.x = [0; 32];
        self.f = [0; 32];
        self.pc = entry;
        self.fcsr = 0;
        self.priv_ = Priv::Machine;
        self.clear_reservation();
        self.mstatus = 0;
        self.mtvec = 0;
        self.mepc = 0;
        self.sepc = 0;
        self.mcause = 0;
        self.mtval = 0;
        self.mscratch = 0;
        self.mie = 0;
        // The external controller continues driving its SEIP line across a hart reset.
        self.mip = 0;
        self.medeleg = 0;
        self.mideleg = 0;
        self.mcounteren = 0;
        self.scounteren = 0;
        self.jvt = 0;
        self.sscratch = 0;
        self.stvec = 0;
        self.scause = 0;
        self.stval = 0;
        self.satp = 0;
        self.vl = 0;
        self.vtype = 0;
        self.vstart = 0;
        self.vxrm = 0;
        self.vxsat = 0;
        self.v = [0; 32 * VLENB as usize];
        self.ext_csr.clear();
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        self.jit.clear();
    }

    /// Read the raw 16-byte contents of vector register `i`.
    pub fn vreg(&self, i: u8) -> [u8; VLENB as usize] {
        let base = (i as usize & 31) * VLENB as usize;
        let mut out = [0u8; VLENB as usize];
        out.copy_from_slice(&self.v[base..base + VLENB as usize]);
        out
    }

    /// Write the raw 16-byte contents of vector register `i`.
    pub fn set_vreg(&mut self, i: u8, val: &[u8; VLENB as usize]) {
        let base = (i as usize & 31) * VLENB as usize;
        self.v[base..base + VLENB as usize].copy_from_slice(val);
    }

    /// Current `vl` / `vtype` (for the vector execution path and tests).
    pub fn vl(&self) -> u64 {
        self.vl
    }
    pub fn vtype(&self) -> u64 {
        self.vtype
    }
    pub fn set_vl_vtype(&mut self, vl: u64, vtype: u64) {
        self.vl = vl;
        self.vtype = vtype;
    }

    /// Read `vcsr` = {vxrm[2:1], vxsat[0]}.
    #[inline]
    pub fn vcsr(&self) -> u64 {
        (self.vxrm << 1) | self.vxsat
    }
    /// Write `vcsr`, splitting it into the `vxrm`/`vxsat` CSRs.
    #[inline]
    pub fn set_vcsr(&mut self, v: u64) {
        self.vxsat = v & 1;
        self.vxrm = (v >> 1) & 3;
    }

    // ---------------------------------------------------------------
    // Public accessors (used by tests, the diff oracle, and embedders).
    // ---------------------------------------------------------------

    /// Read integer register `i` (raw XLEN value, zero-extended on RV32).
    #[inline]
    pub fn x(&self, i: u8) -> u64 {
        self.x[(i & 31) as usize]
    }

    /// Write integer register `i` (writes to `x0` are ignored).
    #[inline]
    pub fn set_x(&mut self, i: u8, v: u64) {
        let i = (i & 31) as usize;
        if i != 0 {
            self.x[i] = v & self.cfg.xlen.mask();
        }
    }

    /// Read floating-point register `i` (raw 64-bit storage).
    #[inline]
    pub fn f(&self, i: u8) -> u64 {
        self.f[(i & 31) as usize]
    }

    /// Write floating-point register `i` (raw 64-bit storage).
    #[inline]
    pub fn set_f(&mut self, i: u8, bits: u64) {
        self.f[(i & 31) as usize] = bits;
    }

    /// Current program counter.
    #[inline]
    pub fn pc(&self) -> u64 {
        self.pc
    }

    /// Set the program counter.
    #[inline]
    pub fn set_pc(&mut self, pc: u64) {
        self.pc = pc;
    }

    /// Render the instruction at the current PC as assembly, for tracing.
    /// Returns a marker string if the fetch faults.
    pub fn disasm_pc(&self) -> String {
        match self.inspect_instruction(self.pc) {
            Ok(insn) => format!("{insn}"),
            Err(_) => "<fetch fault>".to_string(),
        }
    }

    /// Read the `fcsr` register.
    #[inline]
    pub fn fcsr(&self) -> u32 {
        self.fcsr & 0xff
    }

    /// Write the `fcsr` register.
    #[inline]
    pub fn set_fcsr(&mut self, v: u32) {
        self.fcsr = v & 0xff;
    }

    /// Read the `vstart` CSR.
    #[inline]
    pub fn vstart(&self) -> u64 {
        self.vstart
    }

    /// Write the `vstart` CSR.
    #[inline]
    pub fn set_vstart(&mut self, v: u64) {
        self.vstart = v;
    }

    /// Execute a single already-decoded instruction at `pc` (no fetch). Used by
    /// callers that manage instruction fetch and retirement separately.
    pub fn execute_insn(&mut self, insn: &Insn, pc: u64) -> Result<RiscVExit, Trap> {
        self.execute(insn, pc)
    }

    /// Current privilege level.
    pub fn privilege(&self) -> Priv {
        self.priv_
    }

    /// Set the current privilege level.
    pub fn set_privilege(&mut self, p: Priv) {
        self.priv_ = p;
    }

    /// Retired instruction count.
    pub fn instret(&self) -> u64 {
        self.instret
    }

    /// Configuration.
    pub fn config(&self) -> &RiscVConfig {
        &self.cfg
    }

    /// Borrow guest memory.
    pub fn memory(&self) -> &dyn Memory {
        self.mem.as_ref()
    }

    /// Mutably borrow guest memory.
    pub fn memory_mut(&mut self) -> &mut dyn Memory {
        self.mem.as_mut()
    }

    /// Write bytes to guest memory.
    pub fn write_memory(&mut self, addr: u64, data: &[u8]) -> Result<(), MemError> {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        self.jit.invalidate_code();
        self.mem.write(addr, data)
    }

    /// Read bytes from guest memory.
    pub fn read_memory(&self, addr: u64, buf: &mut [u8]) -> Result<(), MemError> {
        self.mem.read(addr, buf)
    }

    /// Read a little-endian doubleword from guest memory.
    pub fn mem_read_u64(&self, addr: u64) -> Result<u64, MemError> {
        self.mem.read_u64(addr)
    }

    /// Decode and disassemble the instruction at `addr` (for tracing /
    /// diagnostics). Returns `<unreadable>` if the fetch faults.
    pub fn disassemble_at(&self, addr: u64) -> String {
        match self.inspect_instruction(addr) {
            Ok(insn) => insn.to_string(),
            Err(_) => "<unreadable>".to_string(),
        }
    }

    // ---------------------------------------------------------------
    // XLEN helpers.
    // ---------------------------------------------------------------

    #[inline]
    pub(crate) fn rv32(&self) -> bool {
        self.cfg.xlen == Xlen::Rv32
    }
    #[inline]
    pub(crate) fn xbits(&self) -> u32 {
        self.cfg.xlen.bits()
    }
    #[inline]
    pub(crate) fn xmask(&self) -> u64 {
        self.cfg.xlen.mask()
    }
    /// Sign-extend a stored register value from the XLEN MSB.
    #[inline]
    pub(crate) fn sx(&self, v: u64) -> i64 {
        if self.rv32() {
            v as u32 as i32 as i64
        } else {
            v as i64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{RiscVConfig, RiscVCpu, Xlen};
    use rax_model_riscv::{FlatMemory, Isa};

    #[test]
    fn warm_reset_clears_arch_state_keeps_nothing() {
        let cfg = RiscVConfig {
            xlen: Xlen::Rv32,
            isa: Isa::ti50(),
        };
        let mut c = RiscVCpu::new(cfg, Box::new(FlatMemory::new(0, 0x1_0000)));
        c.set_x(5, 0x1234);
        c.set_pc(0x9999);
        c.csr_write(0x7c0, 0xabcd).unwrap();
        c.reset(0x956b2);
        assert_eq!(c.pc(), 0x956b2);
        assert_eq!(c.x(5), 0);
        // Vendor scratch CSRs are cleared by reset.
        assert_eq!(c.csr_read(0x7c0).unwrap(), 0);
    }
}
