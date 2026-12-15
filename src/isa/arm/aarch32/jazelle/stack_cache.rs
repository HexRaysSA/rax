//! Jazelle DBX 4-slot circular operand-stack cache (`R0..R3`, `R4`, `R6` `JSP`)
//! and fault-atomic staged memory transaction layer.
//!
//! Register conventions in `CPSR.J = 1`:
//! - `R0..R3`: 4-word circular top-of-stack cache.
//! - `R4`: `bits[1:0]` = `top` (`0..=3`, next free slot / oldest slot when `depth == 4`),
//!   `bits[4:2]` = `depth` (`0..=4`, valid cached words).
//! - `R5`: Handler table base (`[R5 + opcode * 4]`, negative offsets `-4`, `-8`, `-12`).
//! - `R6`: `JSP` (upward-growing spilled Java operand stack pointer in memory).
//! - `R7`: `JVars` (Java local variable array base pointer in memory).

use crate::isa::arm::aarch32::cpu::{ArmMemory, Armv7Cpu, MemoryError};
use crate::isa::arm::aarch32::profile::UnalignedModel;

/// Distinguishes instruction-fetch faults from data-memory faults during a Jazelle step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum JazelleAccessError {
    Prefetch {
        addr: u32,
        err: MemoryError,
    },
    Data {
        addr: u32,
        write: bool,
        err: MemoryError,
    },
}

/// Read a 32-bit data word following the active pre-v6 / ARM926EJ-S alignment model.
pub(crate) fn jazelle_read_word<M: ArmMemory>(
    cpu: &Armv7Cpu,
    mem: &M,
    addr: u32,
) -> Result<u32, JazelleAccessError> {
    if (addr & 3) != 0 {
        let profile = cpu.core_profile();
        if cpu.cp15.sctlr.a() {
            return Err(JazelleAccessError::Data {
                addr,
                write: false,
                err: MemoryError::Unaligned(addr),
            });
        }
        if profile.unaligned == UnalignedModel::PreV6RotateAndAlign
            && !mem.linux_user_unaligned_fixup()
        {
            let aligned = addr & !3;
            let word = mem
                .read_word(aligned)
                .map_err(|err| JazelleAccessError::Data {
                    addr,
                    write: false,
                    err,
                })?;
            return Ok(word.rotate_right((addr & 3) * 8));
        }
    }
    mem.read_word(addr).map_err(|err| JazelleAccessError::Data {
        addr,
        write: false,
        err,
    })
}

/// Write a 32-bit data word following the active pre-v6 / ARM926EJ-S alignment model.
pub(crate) fn jazelle_write_word<M: ArmMemory>(
    cpu: &Armv7Cpu,
    mem: &mut M,
    addr: u32,
    value: u32,
) -> Result<(), JazelleAccessError> {
    let target_addr = if (addr & 3) != 0 {
        let profile = cpu.core_profile();
        if cpu.cp15.sctlr.a() {
            return Err(JazelleAccessError::Data {
                addr,
                write: true,
                err: MemoryError::Unaligned(addr),
            });
        }
        if profile.unaligned == UnalignedModel::PreV6RotateAndAlign
            && !mem.linux_user_unaligned_fixup()
        {
            addr & !3
        } else {
            addr
        }
    } else {
        addr
    };
    mem.write_word(target_addr, value)
        .map_err(|err| JazelleAccessError::Data {
            addr,
            write: true,
            err,
        })
}

/// Staged transaction over the 4-slot circular operand-stack cache (`R0..R3`, `R4`, `R6`)
/// and up to 8 deferred 32-bit memory writes (stack spills + local variable stores).
///
/// All CPU registers (`R0..R7`, `R14`, `R15`, `CPSR`) remain unmodified until
/// [`StackCacheTx::commit`] succeeds after every memory read and write completes.
pub(crate) struct StackCacheTx {
    cache: [u32; 4],
    top: usize,
    depth: usize,
    jsp: u32,
    jvars: u32,
    pending_writes: [(u32, u32); 8],
    pending_len: usize,
}

impl StackCacheTx {
    /// Construct a transaction from the live `Armv7Cpu` Jazelle registers.
    /// Returns `None` if `R4[4:2]` encodes an illegal `depth > 4`.
    pub(crate) fn from_cpu(cpu: &Armv7Cpu) -> Option<Self> {
        let r4 = cpu.regs[4];
        let top = (r4 & 0b11) as usize;
        let depth = ((r4 >> 2) & 0b111) as usize;
        if depth > 4 {
            return None;
        }
        Some(Self {
            cache: [cpu.regs[0], cpu.regs[1], cpu.regs[2], cpu.regs[3]],
            top,
            depth,
            jsp: cpu.regs[6],
            jvars: cpu.regs[7],
            pending_writes: [(0, 0); 8],
            pending_len: 0,
        })
    }

    #[inline]
    fn record_write(&mut self, addr: u32, value: u32) {
        debug_assert!(self.pending_len < self.pending_writes.len());
        self.pending_writes[self.pending_len] = (addr, value);
        self.pending_len += 1;
    }

    /// Pop a 32-bit Java operand stack word (filling from `Mem32[JSP - 4]` when `depth == 0`).
    pub(crate) fn pop_u32<M: ArmMemory>(
        &mut self,
        cpu: &Armv7Cpu,
        mem: &M,
    ) -> Result<u32, JazelleAccessError> {
        if self.depth > 0 {
            self.top = (self.top + 3) & 3;
            self.depth -= 1;
            Ok(self.cache[self.top])
        } else {
            let addr = self.jsp.wrapping_sub(4);
            let val = jazelle_read_word(cpu, mem, addr)?;
            self.jsp = addr;
            Ok(val)
        }
    }

    /// Push a 32-bit Java operand stack word (spilling oldest `R[top]` to `Mem32[JSP]` when `depth == 4`).
    pub(crate) fn push_u32(&mut self, val: u32) {
        if self.depth == 4 {
            let oldest = self.cache[self.top];
            self.record_write(self.jsp, oldest);
            self.jsp = self.jsp.wrapping_add(4);
            self.cache[self.top] = val;
            self.top = (self.top + 1) & 3;
        } else {
            self.cache[self.top] = val;
            self.top = (self.top + 1) & 3;
            self.depth += 1;
        }
    }

    /// Push a 64-bit Java `long`/`double` (`lo` word pushed first, `hi` word pushed second / TOS).
    #[inline]
    pub(crate) fn push_u64(&mut self, val: u64) {
        self.push_u32(val as u32);
        self.push_u32((val >> 32) as u32);
    }

    /// Pop a 64-bit Java `long`/`double` (`hi` word popped from TOS first, then `lo` word).
    #[inline]
    pub(crate) fn pop_u64<M: ArmMemory>(
        &mut self,
        cpu: &Armv7Cpu,
        mem: &M,
    ) -> Result<u64, JazelleAccessError> {
        let hi = self.pop_u32(cpu, mem)?;
        let lo = self.pop_u32(cpu, mem)?;
        Ok((u64::from(hi) << 32) | u64::from(lo))
    }

    /// Read 32-bit local variable `local[idx]` at `[R7 + idx * 4]`.
    #[inline]
    pub(crate) fn read_local_u32<M: ArmMemory>(
        &self,
        cpu: &Armv7Cpu,
        mem: &M,
        idx: u32,
    ) -> Result<u32, JazelleAccessError> {
        let addr = self.jvars.wrapping_add(idx.wrapping_mul(4));
        jazelle_read_word(cpu, mem, addr)
    }

    /// Stage a 32-bit write to local variable `local[idx]` at `[R7 + idx * 4]`.
    #[inline]
    pub(crate) fn write_local_u32(&mut self, idx: u32, val: u32) {
        let addr = self.jvars.wrapping_add(idx.wrapping_mul(4));
        self.record_write(addr, val);
    }

    /// Flush all `depth` cached words from oldest to newest into `[JSP]` (`R6 += 4 * depth`, `R4 = 0`).
    pub(crate) fn flush_to_jsp(&mut self) {
        if self.depth > 0 {
            let oldest = (self.top + 4 - self.depth) & 3;
            for i in 0..self.depth {
                let slot = (oldest + i) & 3;
                self.record_write(self.jsp, self.cache[slot]);
                self.jsp = self.jsp.wrapping_add(4);
            }
            self.depth = 0;
            self.top = 0;
        } else {
            self.top = 0;
        }
    }

    /// Validate and execute all staged memory writes, then commit `R0..R4`, `R6`, `R14`, `R15`
    /// for a retired hardware bytecode advancing to `next_jpc`.
    pub(crate) fn commit_hardware<M: ArmMemory>(
        &self,
        cpu: &mut Armv7Cpu,
        mem: &mut M,
        next_jpc: u32,
    ) -> Result<(), JazelleAccessError> {
        self.flush_pending_writes(cpu, mem)?;
        cpu.regs[0] = self.cache[0];
        cpu.regs[1] = self.cache[1];
        cpu.regs[2] = self.cache[2];
        cpu.regs[3] = self.cache[3];
        cpu.regs[4] = ((self.depth as u32) << 2) | (self.top as u32);
        cpu.regs[6] = self.jsp;
        cpu.regs[14] = next_jpc;
        cpu.regs[15] = next_jpc;
        Ok(())
    }

    /// Commit a software-handler trap after flushing the stack cache and loading `handler`.
    /// Sets `R4 = 0`, `R6 = flushed JSP`, `R14 = trap_jpc`, `CPSR.J = 0, CPSR.T = 0`,
    /// and `R15 = handler & !3`.
    pub(crate) fn commit_trap_to_arm<M: ArmMemory>(
        &mut self,
        cpu: &mut Armv7Cpu,
        mem: &mut M,
        trap_jpc: u32,
        handler_vec_addr: u32,
    ) -> Result<u32, JazelleAccessError> {
        self.flush_to_jsp();
        // Read handler pointer BEFORE writing flushed stack words so a bad R5 handler table
        // faults cleanly without touching guest stack memory!
        let handler = jazelle_read_word(cpu, mem, handler_vec_addr)?;
        self.flush_pending_writes(cpu, mem)?;
        cpu.regs[0] = self.cache[0];
        cpu.regs[1] = self.cache[1];
        cpu.regs[2] = self.cache[2];
        cpu.regs[3] = self.cache[3];
        cpu.regs[4] = 0;
        cpu.regs[6] = self.jsp;
        cpu.regs[14] = trap_jpc;
        cpu.cpsr.j = false;
        cpu.cpsr.t = false;
        let target = handler & !3;
        cpu.regs[15] = target;
        Ok(target)
    }

    fn flush_pending_writes<M: ArmMemory>(
        &self,
        cpu: &Armv7Cpu,
        mem: &mut M,
    ) -> Result<(), JazelleAccessError> {
        if self.pending_len > 1 {
            // Pre-check alignment on all pending stores before mutating memory so an
            // unaligned JSP/JVars store under SCTLR.A=1 faults with zero partial writes.
            if cpu.cp15.sctlr.a() {
                for &(addr, _) in &self.pending_writes[..self.pending_len] {
                    if (addr & 3) != 0 {
                        return Err(JazelleAccessError::Data {
                            addr,
                            write: true,
                            err: MemoryError::Unaligned(addr),
                        });
                    }
                }
            }
        }
        for &(addr, val) in &self.pending_writes[..self.pending_len] {
            jazelle_write_word(cpu, mem, addr, val)?;
        }
        Ok(())
    }
}
