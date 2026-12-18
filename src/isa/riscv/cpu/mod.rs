//! RISC-V hart state and the decode/execute interpreter loop.
//!
//! [`RiscVCpu`] owns the architectural register files, CSRs and PC, and a
//! [`Memory`] backing store. [`step`](RiscVCpu::step) fetches, decodes and
//! executes exactly one instruction, returning a [`RiscVExit`] describing how
//! control left the instruction (normal retire, environment call, breakpoint,
//! wait-for-interrupt, or a synchronous trap).

use std::collections::HashMap;

use super::crypto;
use super::csr::Csr;
use super::decode::{Insn, Op, decode_with_parcel_fetch};
use super::float::RoundingMode;
use super::memory::{MemError, Memory};
use super::{Isa, Xlen};

mod atomics;
pub(crate) mod checkpoint;
mod csr_ops;
mod dispatch;
mod execution;
mod floating_point;
mod fp_moves;
mod identity;
mod integer;
mod interrupts;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod jit;
#[cfg(test)]
mod privileged_admission_tests;
mod state_transfer;
mod sv39;
#[cfg(test)]
mod sv39_tests;
mod translated_access;
mod user_mode;
mod vector;
mod vector_config;
mod vector_conversion;
mod vector_mask;
mod vector_memory;
mod vector_permute;
mod vector_validation;

pub use rax_model_riscv::{Priv, RiscVConfig, RiscVExit, Trap, cause};

/// Application vector length source for `vsetvl*`.
enum Avl {
    /// `rs1 == x0 && rd == x0`: keep the current `vl`.
    Keep,
    /// `rs1 == x0 && rd != x0`: set `vl` to `VLMAX`.
    Max,
    /// AVL from a register or immediate.
    Reg(u64),
}

/// Observable counters for the opt-in host-native RISC-V SMIR execution path.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RiscVJitStats {
    /// Compiled and interpreter-only entries currently retained in the cache.
    pub cache_entries: usize,
    /// Cache lookups that reused an existing decision or native block.
    pub cache_hits: u64,
    /// Cache lookups that required a new native-admission decision.
    pub cache_misses: u64,
    /// Successfully entered native blocks, including blocks that faulted.
    pub native_executions: u64,
    /// Instructions executed by the interpreter because the JIT boundary did
    /// not admit them or because native execution requested a safe replay.
    pub interpreter_fallbacks: u64,
}

/// A single RISC-V hart.
pub struct RiscVCpu {
    cfg: RiscVConfig,
    /// Integer registers `x0..x31` (`x0` is hardwired zero).
    x: [u64; 32],
    /// Floating-point registers `f0..f31` (raw bits, NaN-boxed for single).
    f: [u64; 32],
    /// Program counter.
    pc: u64,
    /// Floating-point control/status (`frm` in [7:5], `fflags` in [4:0]).
    fcsr: u32,
    /// Current privilege level.
    priv_: Priv,
    /// Most recent LR virtual address; shared backing monitors own validity.
    reservation: Option<u64>,

    // ---- machine-mode trap CSRs (subset) ----
    mstatus: u64,
    mtvec: u64,
    mepc: u64,
    sepc: u64,
    mcause: u64,
    mtval: u64,
    mscratch: u64,
    mie: u64,
    mip: u64,
    external_seip: bool,
    medeleg: u64,
    mideleg: u64,
    mcounteren: u64,
    scounteren: u64,
    mhartid: u64,
    jvt: u64,

    // ---- counters ----
    cycle: u64,
    time: u64,
    instret: u64,

    // ---- vector state (V extension) ----
    vl: u64,
    vtype: u64,
    vstart: u64,
    vxrm: u64,
    vxsat: u64,
    /// Vector register file: 32 registers of VLEN bits, stored as a flat byte
    /// array (register `r` element-byte `b` at `v[r*VLENB + b]`), so LMUL groups
    /// and element strides index naturally.
    v: [u8; 32 * VLENB as usize],

    /// Sparse supervisor trap CSRs and optional vendor registers. Existing
    /// contexts already use this table for Xsoteria's unmodeled CSR addresses.
    ext_csr: HashMap<u16, u64>,

    /// Guest memory.
    mem: Box<dyn Memory>,

    /// Asynchronous host wakeup / JIT safepoint kick handle.
    kick: std::sync::Arc<crate::vm::sync::kick::VcpuKick>,

    /// Opt-in SMIR JIT cache for single-step blocks and bounded run regions. The
    /// ordinary [`step`](Self::step) and [`run`](Self::run) paths never consult it.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    jit: jit::RiscVJitCache,
}

/// Vector register length in bits (matches the qemu-riscv64 default).
pub const VLEN: u64 = 128;
/// Vector register length in bytes.
pub const VLENB: u64 = VLEN / 8;
const SSTATUS_BASE_MASK: u64 = (1 << 1) // SIE
    | (1 << 5) // SPIE
    | (1 << 6) // UBE
    | (1 << 8) // SPP
    | (0b11 << 9) // VS
    | (0b11 << 13) // FS
    | (0b11 << 15) // XS
    | (1 << 18) // SUM
    | (1 << 19); // MXR
const MIP_SEIP: u64 = 1 << cause::INT_S_EXTERNAL;
const S_INTERRUPT_MASK: u64 = (1 << cause::INT_S_SOFTWARE) | (1 << cause::INT_S_TIMER) | MIP_SEIP;
const MSTATUS_SIE: u64 = 1 << 1;
const MSTATUS_MIE: u64 = 1 << 3;
const MSTATUS_SPIE: u64 = 1 << 5;
const MSTATUS_SPP: u64 = 1 << 8;
const MSTATUS_TVM: u64 = 1 << 20;
const MSTATUS_TW: u64 = 1 << 21;
const MIP_MSIP: u64 = 1 << cause::INT_M_SOFTWARE;
const MIP_MTIP: u64 = 1 << cause::INT_M_TIMER;
const MIP_MEIP: u64 = 1 << cause::INT_M_EXTERNAL;
const M_INTERRUPT_MASK: u64 = MIP_MSIP | MIP_MTIP | MIP_MEIP;
const IMPLEMENTED_INTERRUPT_MASK: u64 = M_INTERRUPT_MASK | S_INTERRUPT_MASK;
const DELEGATABLE_EXCEPTION_MASK: u64 = (1 << cause::INSTR_MISALIGNED)
    | (1 << cause::INSTR_ACCESS_FAULT)
    | (1 << cause::ILLEGAL_INSTR)
    | (1 << cause::BREAKPOINT)
    | (1 << cause::LOAD_MISALIGNED)
    | (1 << cause::LOAD_ACCESS_FAULT)
    | (1 << cause::STORE_MISALIGNED)
    | (1 << cause::STORE_ACCESS_FAULT)
    | (1 << cause::ECALL_U)
    | (1 << cause::ECALL_S)
    | (1 << cause::INSTR_PAGE_FAULT)
    | (1 << cause::LOAD_PAGE_FAULT)
    | (1 << cause::STORE_PAGE_FAULT);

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
            cycle: 0,
            time: 0,
            instret: 0,
            vl: 0,
            vtype: 0,
            vstart: 0,
            vxrm: 0,
            vxsat: 0,
            v: [0; 32 * VLENB as usize],
            ext_csr: HashMap::new(),
            mem,
            kick: std::sync::Arc::new(crate::vm::sync::kick::VcpuKick::new()),
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            jit: jit::RiscVJitCache::default(),
        }
    }

    /// Access this hart's asynchronous wakeup / JIT safepoint kick handle.
    pub fn kick(&self) -> &std::sync::Arc<crate::vm::sync::kick::VcpuKick> {
        &self.kick
    }

    /// Replace this hart's asynchronous wakeup / JIT safepoint kick handle.
    pub fn set_kick(&mut self, kick: std::sync::Arc<crate::vm::sync::kick::VcpuKick>) {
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
    /// the SMIR `RvVector` op to drive the verified vector engine over a
    /// transient CPU loaded with the SMIR machine state. Returns the trap on an
    /// illegal/faulting instruction (caller leaves state unchanged).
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

    /// Deliver the `ECALL` left pending by [`RiscVExit::Ecall`].
    pub fn deliver_ecall_trap(&mut self) {
        let trap = Trap {
            cause: match self.priv_ {
                Priv::User => cause::ECALL_U,
                Priv::Supervisor => cause::ECALL_S,
                Priv::Machine => cause::ECALL_M,
            },
            tval: 0,
        };
        self.deliver_trap(trap, self.pc);
    }

    /// Deliver the breakpoint left pending by [`RiscVExit::Ebreak`].
    pub(crate) fn deliver_ebreak_trap(&mut self) {
        let trap = Trap {
            cause: cause::BREAKPOINT,
            tval: self.pc,
        };
        self.deliver_trap(trap, self.pc);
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
    fn rv32(&self) -> bool {
        self.cfg.xlen == Xlen::Rv32
    }
    #[inline]
    fn xbits(&self) -> u32 {
        self.cfg.xlen.bits()
    }
    #[inline]
    fn xmask(&self) -> u64 {
        self.cfg.xlen.mask()
    }
    /// Sign-extend a stored register value from the XLEN MSB.
    #[inline]
    fn sx(&self, v: u64) -> i64 {
        if self.rv32() {
            v as u32 as i32 as i64
        } else {
            v as i64
        }
    }

    fn deliver_trap(&mut self, trap: Trap, epc: u64) {
        if self.priv_ != Priv::Machine
            && trap.cause < u64::from(u64::BITS)
            && self.medeleg & DELEGATABLE_EXCEPTION_MASK & (1 << trap.cause) != 0
        {
            self.enter_supervisor_trap(trap, epc);
        } else {
            self.enter_machine_trap(trap, epc);
        }
    }

    fn enter_supervisor_trap(&mut self, trap: Trap, epc: u64) {
        self.sepc = epc;
        self.ext_csr.insert(Csr::Scause as u16, trap.cause);
        self.ext_csr.insert(Csr::Stval as u16, trap.tval);
        let sie = self.mstatus & MSTATUS_SIE != 0;
        let supervisor = self.priv_ == Priv::Supervisor;
        self.mstatus = (self.mstatus & !(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP))
            | (u64::from(sie) * MSTATUS_SPIE)
            | (u64::from(supervisor) * MSTATUS_SPP);
        self.priv_ = Priv::Supervisor;
        let vector = self.ext_csr.get(&(Csr::Stvec as u16)).copied().unwrap_or(0);
        self.pc = self.trap_entry_pc(vector, trap.cause);
    }

    fn enter_machine_trap(&mut self, trap: Trap, epc: u64) {
        self.mepc = epc;
        self.mcause = trap.cause;
        self.mtval = trap.tval;
        // mstatus: MPIE <- MIE, MIE <- 0, MPP <- current priv.
        let mie = (self.mstatus >> 3) & 1;
        self.mstatus &= !(1 << 7); // clear MPIE
        self.mstatus |= mie << 7; // MPIE = MIE
        self.mstatus &= !(1 << 3); // MIE = 0
        self.mstatus &= !(0b11 << 11); // clear MPP
        self.mstatus |= (self.priv_ as u64 & 0b11) << 11;
        self.priv_ = Priv::Machine;
        self.pc = self.trap_entry_pc(self.mtvec, trap.cause);
    }

    fn trap_entry_pc(&self, vector: u64, cause: u64) -> u64 {
        let base = vector & !0b11;
        let interrupt_bit = self.interrupt_cause_bit();
        if cause & interrupt_bit != 0 && vector & 0b11 == 1 {
            base.wrapping_add(4 * (cause & !interrupt_bit)) & self.xmask()
        } else {
            base & self.xmask()
        }
    }

    fn interrupt_cause_bit(&self) -> u64 {
        1u64 << (self.xbits() - 1)
    }
}

/// Sign-extend the five-bit immediate shared by OPIVI and indexed memory operations.
#[inline]
fn sext5(field: u8) -> u64 {
    (((field << 3) as i8) >> 3) as i64 as u64
}

/// Flip the sign bit of a single-precision bit pattern.
#[inline]
fn neg32(bits: u64) -> u64 {
    bits ^ 0x8000_0000
}
/// Flip the sign bit of a double-precision bit pattern.
#[inline]
fn neg64(bits: u64) -> u64 {
    bits ^ 0x8000_0000_0000_0000
}
/// Flip the sign bit of a half-precision bit pattern.
#[inline]
fn neg16(bits: u64) -> u64 {
    bits ^ 0x8000
}

/// Sign-extend the low `size` bytes of `raw` to 64 bits.
#[inline]
fn sign_extend(raw: u64, size: usize) -> u64 {
    match size {
        1 => raw as u8 as i8 as i64 as u64,
        2 => raw as u16 as i16 as i64 as u64,
        4 => raw as u32 as i32 as i64 as u64,
        _ => raw,
    }
}

fn andes_bitfield(a: u64, msb: u8, lsb: u8, signed: bool) -> u64 {
    if msb < lsb {
        return 0;
    }
    let width = (msb - lsb + 1) as u32;
    let mask = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let v = (a >> lsb) & mask;
    if signed && width > 0 && width < 64 && (v & (1u64 << (width - 1))) != 0 {
        v | !mask
    } else {
        v
    }
}

fn andes_byte_scan(op: Op, a: u64, b: u64, rv32: bool) -> u64 {
    let n = if rv32 { 4 } else { 8 };
    let byte = |v: u64, i: usize| ((v >> (i * 8)) & 0xff) as u8;
    let no_match = n as u64;
    match op {
        Op::NdsFfb => {
            let needle = (b & 0xff) as u8;
            (0..n)
                .find(|&i| byte(a, i) == needle)
                .map(|i| i as u64)
                .unwrap_or(no_match)
        }
        Op::NdsFfmism => (0..n)
            .find(|&i| byte(a, i) != byte(b, i))
            .map(|i| i as u64)
            .unwrap_or(no_match),
        Op::NdsFfzmism => (0..n)
            .find(|&i| {
                let ax = byte(a, i);
                let bx = byte(b, i);
                ax == 0 || bx == 0 || ax != bx
            })
            .map(|i| i as u64)
            .unwrap_or(no_match),
        Op::NdsFlmism => (0..n)
            .rev()
            .find(|&i| byte(a, i) != byte(b, i))
            .map(|i| i as u64)
            .unwrap_or(no_match),
        _ => unreachable!(),
    }
}

#[derive(Clone, Copy)]
struct TheadMemKind {
    load: bool,
    size: usize,
    signed: bool,
    pre: bool,
}

impl TheadMemKind {
    const fn load(size: usize, signed: bool) -> Self {
        Self {
            load: true,
            size,
            signed,
            pre: false,
        }
    }

    const fn store(size: usize) -> Self {
        Self {
            load: false,
            size,
            signed: false,
            pre: false,
        }
    }

    const fn auto_load(size: usize, signed: bool, pre: bool) -> Self {
        Self {
            load: true,
            size,
            signed,
            pre,
        }
    }

    const fn auto_store(size: usize, pre: bool) -> Self {
        Self {
            load: false,
            size,
            signed: false,
            pre,
        }
    }
}

fn thead_auto_mem(op: Op) -> Option<TheadMemKind> {
    use Op::*;
    Some(match op {
        ThLbia => TheadMemKind::auto_load(1, true, false),
        ThLbib => TheadMemKind::auto_load(1, true, true),
        ThLbuia => TheadMemKind::auto_load(1, false, false),
        ThLbuib => TheadMemKind::auto_load(1, false, true),
        ThLhia => TheadMemKind::auto_load(2, true, false),
        ThLhib => TheadMemKind::auto_load(2, true, true),
        ThLhuia => TheadMemKind::auto_load(2, false, false),
        ThLhuib => TheadMemKind::auto_load(2, false, true),
        ThLwia => TheadMemKind::auto_load(4, true, false),
        ThLwib => TheadMemKind::auto_load(4, true, true),
        ThLwuia => TheadMemKind::auto_load(4, false, false),
        ThLwuib => TheadMemKind::auto_load(4, false, true),
        ThLdia => TheadMemKind::auto_load(8, false, false),
        ThLdib => TheadMemKind::auto_load(8, false, true),
        ThSbia => TheadMemKind::auto_store(1, false),
        ThSbib => TheadMemKind::auto_store(1, true),
        ThShia => TheadMemKind::auto_store(2, false),
        ThShib => TheadMemKind::auto_store(2, true),
        ThSwia => TheadMemKind::auto_store(4, false),
        ThSwib => TheadMemKind::auto_store(4, true),
        ThSdia => TheadMemKind::auto_store(8, false),
        ThSdib => TheadMemKind::auto_store(8, true),
        _ => return None,
    })
}

fn thead_reg_mem(op: Op) -> Option<TheadMemKind> {
    use Op::*;
    Some(match op {
        ThLrb | ThLurb => TheadMemKind::load(1, true),
        ThLrbu | ThLurbu => TheadMemKind::load(1, false),
        ThLrh | ThLurh => TheadMemKind::load(2, true),
        ThLrhu | ThLurhu => TheadMemKind::load(2, false),
        ThLrw | ThLurw => TheadMemKind::load(4, true),
        ThLrwu | ThLurwu => TheadMemKind::load(4, false),
        ThLrd | ThLurd => TheadMemKind::load(8, false),
        ThSrb | ThSurb => TheadMemKind::store(1),
        ThSrh | ThSurh => TheadMemKind::store(2),
        ThSrw | ThSurw => TheadMemKind::store(4),
        ThSrd | ThSurd => TheadMemKind::store(8),
        _ => return None,
    })
}

fn thead_pair_mem(op: Op) -> Option<TheadMemKind> {
    use Op::*;
    Some(match op {
        ThLdd => TheadMemKind::load(8, false),
        ThLwd => TheadMemKind::load(4, true),
        ThLwud => TheadMemKind::load(4, false),
        ThSdd => TheadMemKind::store(8),
        ThSwd => TheadMemKind::store(4),
        _ => return None,
    })
}

fn thead_fmem(op: Op) -> Option<TheadMemKind> {
    use Op::*;
    Some(match op {
        ThFlrd | ThFlurd => TheadMemKind::load(8, false),
        ThFlrw | ThFlurw => TheadMemKind::load(4, false),
        ThFsrd | ThFsurd => TheadMemKind::store(8),
        ThFsrw | ThFsurw => TheadMemKind::store(4),
        _ => return None,
    })
}

fn thead_extract(a: u64, msb: u8, lsb: u8, xbits: u32, signed: bool) -> u64 {
    if msb < lsb || lsb as u32 >= xbits {
        return 0;
    }
    let hi = (msb as u32).min(xbits - 1);
    let lo = lsb as u32;
    let width = hi - lo + 1;
    let mask = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let v = (a >> lo) & mask;
    if signed && width < 64 && (v & (1u64 << (width - 1))) != 0 {
        v | !mask
    } else {
        v
    }
}

fn thead_ff(a: u64, xbits: u32, one: bool) -> u64 {
    if xbits == 32 {
        let v = a as u32;
        if one {
            v.leading_zeros() as u64
        } else {
            (!v).leading_zeros() as u64
        }
    } else if one {
        a.leading_zeros() as u64
    } else {
        (!a).leading_zeros() as u64
    }
}

fn thead_tstnbz(a: u64, rv32: bool) -> u64 {
    let n = if rv32 { 4 } else { 8 };
    let mut out = 0u64;
    for i in 0..n {
        if ((a >> (i * 8)) & 0xff) == 0 {
            out |= 0xffu64 << (i * 8);
        }
    }
    out
}

fn thead_mac(op: Op, rd: u64, a: u64, b: u64) -> u64 {
    match op {
        Op::ThMula => rd.wrapping_add(a.wrapping_mul(b)),
        Op::ThMuls => rd.wrapping_sub(a.wrapping_mul(b)),
        Op::ThMulah => {
            let p = (a as i16 as i32).wrapping_mul(b as i16 as i32) as u32;
            word((rd as u32).wrapping_add(p))
        }
        Op::ThMulsh => {
            let p = (a as i16 as i32).wrapping_mul(b as i16 as i32) as u32;
            word((rd as u32).wrapping_sub(p))
        }
        Op::ThMulaw => {
            let p = (a as i32 as i64).wrapping_mul(b as i32 as i64) as u32;
            word((rd as u32).wrapping_add(p))
        }
        Op::ThMulsw => {
            let p = (a as i32 as i64).wrapping_mul(b as i32 as i64) as u32;
            word((rd as u32).wrapping_sub(p))
        }
        _ => unreachable!(),
    }
}

fn thead_packl(a: u64, b: u64, xbits: u32) -> u64 {
    let half = xbits / 2;
    let mask = if half >= 64 {
        u64::MAX
    } else {
        (1u64 << half) - 1
    };
    ((b & mask) << half) | (a & mask)
}

fn thead_packhl(a: u64, b: u64, xbits: u32) -> u64 {
    let half = xbits / 2;
    let q = half / 2;
    let mask = if q >= 64 { u64::MAX } else { (1u64 << q) - 1 };
    ((b & mask) << q) | ((a >> half) & mask)
}

#[inline]
fn mask_bytes(size: usize) -> u64 {
    if size >= 8 {
        u64::MAX
    } else {
        (1u64 << (size * 8)) - 1
    }
}

/// Sign-extend a 32-bit value to 64 bits (RV64 "W"-op result canonicalization).
#[inline]
fn word(v: u32) -> u64 {
    v as i32 as i64 as u64
}

#[inline]
fn acc_fault(store: bool, addr: u64) -> Trap {
    Trap {
        cause: if store {
            cause::STORE_ACCESS_FAULT
        } else {
            cause::LOAD_ACCESS_FAULT
        },
        tval: addr,
    }
}

fn zcmp_reg_count(rlist: u8) -> Option<usize> {
    match rlist {
        4 => Some(1),
        5 => Some(2),
        6 => Some(3),
        7..=14 => Some((rlist - 3) as usize),
        15 => Some(13),
        _ => None,
    }
}

fn zcmp_reg_at(slot: usize) -> Option<u8> {
    match slot {
        0 => Some(1),                          // ra
        1 => Some(8),                          // s0/fp
        2 => Some(9),                          // s1
        3..=12 => Some(18 + (slot as u8 - 3)), // s2..s11
        _ => None,
    }
}

/// 32-bit word division/remainder (RV64 DIVW/DIVUW/REMW/REMUW), sign-extended.
fn divw(a: u32, b: u32, signed: bool, rem: bool) -> u64 {
    if signed {
        let (x, y) = (a as i32, b as i32);
        let r = if rem {
            if y == 0 {
                x
            } else if x == i32::MIN && y == -1 {
                0
            } else {
                x % y
            }
        } else if y == 0 {
            -1
        } else if x == i32::MIN && y == -1 {
            i32::MIN
        } else {
            x / y
        };
        r as i64 as u64
    } else {
        let r = if rem {
            if b == 0 { a } else { a % b }
        } else if b == 0 {
            u32::MAX
        } else {
            a / b
        };
        r as i32 as i64 as u64
    }
}

/// `ctz`/`clz` of a 32-bit value with the all-zero special case (== 32).
fn clz_ctz_w(v: u32, ctz: bool) -> u64 {
    if ctz {
        v.trailing_zeros() as u64
    } else {
        v.leading_zeros() as u64
    }
}

/// Zbb `orc.b`: each byte becomes 0xFF if any of its bits are set, else 0x00.
fn orc_b(a: u64, xmask: u64) -> u64 {
    let mut out = 0u64;
    for i in 0..8 {
        let byte = (a >> (i * 8)) & 0xff;
        if byte != 0 {
            out |= 0xffu64 << (i * 8);
        }
    }
    out & xmask
}

/// Xsoteria `grev`/`grevi`: 32-bit generalized bit-reverse (standard RISC-V
/// bitmanip GREV). The control takes the low 5 bits; each stage conditionally
/// swaps bit groups of width 1, 2, 4, 8, 16. `grev32(x, 31)` is a full bit
/// reverse; `grev32(x, 24)` is `rev8` (whole-word byte swap).
fn grev32(rs1: u32, ctrl: u32) -> u32 {
    let mut x = rs1;
    let s = ctrl & 31;
    if s & 1 != 0 {
        x = ((x & 0x5555_5555) << 1) | ((x & 0xAAAA_AAAA) >> 1);
    }
    if s & 2 != 0 {
        x = ((x & 0x3333_3333) << 2) | ((x & 0xCCCC_CCCC) >> 2);
    }
    if s & 4 != 0 {
        x = ((x & 0x0F0F_0F0F) << 4) | ((x & 0xF0F0_F0F0) >> 4);
    }
    if s & 8 != 0 {
        x = ((x & 0x00FF_00FF) << 8) | ((x & 0xFF00_FF00) >> 8);
    }
    if s & 16 != 0 {
        x = (x << 16) | (x >> 16);
    }
    x
}

/// Xsoteria `fls`: find last (most-significant) set bit, 1-based; `fls(0) == 0`,
/// `fls(1) == 1`, `fls(0x8000_0000) == 32`. Equivalent to `32 - clz`.
fn fls32(rs1: u32) -> u64 {
    (32 - rs1.leading_zeros()) as u64
}

/// Zbb `rev8`: reverse byte order across the whole register.
fn rev8(a: u64, rv32: bool) -> u64 {
    if rv32 {
        (a as u32).swap_bytes() as u64
    } else {
        a.swap_bytes()
    }
}

/// Zbkb `brev8`: reverse the bit order within each byte.
fn brev8(a: u64) -> u64 {
    let mut out = 0u64;
    for i in 0..8 {
        let byte = ((a >> (i * 8)) & 0xff) as u8;
        out |= (byte.reverse_bits() as u64) << (i * 8);
    }
    out
}

/// Zbkb `zip` for RV32: lower-half bits go to even positions, upper-half bits
/// go to odd positions.
fn zip32(a: u32) -> u32 {
    let mut out = 0u32;
    for i in 0..16 {
        out |= ((a >> i) & 1) << (i * 2);
        out |= ((a >> (i + 16)) & 1) << (i * 2 + 1);
    }
    out
}

/// Zbkb `unzip`, the inverse of [`zip32`].
fn unzip32(a: u32) -> u32 {
    let mut out = 0u32;
    for i in 0..16 {
        out |= ((a >> (i * 2)) & 1) << i;
        out |= ((a >> (i * 2 + 1)) & 1) << (i + 16);
    }
    out
}

/// Carry-less multiply (low XLEN bits).
fn clmul(a: u64, b: u64, xbits: u32) -> u64 {
    let mut out: u64 = 0;
    for i in 0..xbits {
        if (b >> i) & 1 != 0 {
            out ^= a << i;
        }
    }
    mask_xbits(out, xbits)
}

/// Carry-less multiply high (bits [2*XLEN-1 : XLEN]).
fn clmulh(a: u64, b: u64, xbits: u32) -> u64 {
    let mut out: u64 = 0;
    for i in 1..xbits {
        if (b >> i) & 1 != 0 {
            out ^= a >> (xbits - i);
        }
    }
    mask_xbits(out, xbits)
}

/// Carry-less multiply reversed.
fn clmulr(a: u64, b: u64, xbits: u32) -> u64 {
    let mut out: u64 = 0;
    for i in 0..xbits {
        if (b >> i) & 1 != 0 {
            out ^= a >> (xbits - i - 1);
        }
    }
    mask_xbits(out, xbits)
}

#[inline]
fn mask_xbits(v: u64, xbits: u32) -> u64 {
    if xbits >= 64 {
        v
    } else {
        v & ((1u64 << xbits) - 1)
    }
}

#[cfg(test)]
mod tests;
