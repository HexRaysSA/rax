//! Bounded memory trace and store undo log kept while a region is verified.

use crate::cpu::X86_64Vcpu;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use rax_core::error::Error;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64", not(test)))]
pub(in crate::cpu::jit) const JIT_VERIFY_MEM_LOG_LIMIT: usize = 1_000_000;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64", not(test)))]
pub(in crate::cpu::jit) const JIT_VERIFY_MEM_TRACE_LIMIT: usize = 1_000_000;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64", test))]
pub(in crate::cpu::jit) const JIT_VERIFY_MEM_LOG_LIMIT: usize = 4;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64", test))]
pub(in crate::cpu::jit) const JIT_VERIFY_MEM_TRACE_LIMIT: usize = 4;

impl X86_64Vcpu {
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(crate) fn push_jit_mem_trace(&mut self, access: (u8, u64, u8, u64)) {
        let over_limit = match self.jit_mem_trace.as_ref() {
            Some(trace) => trace.len() >= JIT_VERIFY_MEM_TRACE_LIMIT,
            None => false,
        };
        if over_limit {
            self.jit_mem_trace = None;
            return;
        }
        if let Some(trace) = self.jit_mem_trace.as_mut() {
            trace.push(access);
        }
    }

    #[inline(always)]
    pub(crate) fn jit_mem_trace_active(&self) -> bool {
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        {
            self.jit_mem_trace.is_some()
        }
        #[cfg(not(all(feature = "smir-jit", target_arch = "x86_64")))]
        {
            false
        }
    }

    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(crate) fn push_jit_mem_log(&mut self, access: (u64, u8, u64)) {
        let over_limit = match self.jit_mem_log.as_ref() {
            Some(log) => log.len() >= JIT_VERIFY_MEM_LOG_LIMIT,
            None => false,
        };
        if over_limit {
            self.jit_mem_log = None;
            return;
        }
        if let Some(log) = self.jit_mem_log.as_mut() {
            log.push(access);
        }
    }

    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline(always)]
    pub(crate) fn jit_mem_log_active(&self) -> bool {
        self.jit_mem_log.is_some()
    }

    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    pub(in crate::cpu) fn record_jit_step_undo_scalar(
        &mut self,
        addr: u64,
        size: u8,
    ) -> Option<(u64, u8, u64)> {
        if !self.jit_step_undo_log || self.jit_mem_log.is_none() {
            return None;
        }
        let saved_trace = self.jit_mem_trace.take();
        let old = match size {
            1 => self.mmu.read_u8(addr, &self.sregs).map(u64::from),
            2 => self.mmu.read_u16(addr, &self.sregs).map(u64::from),
            4 => self.mmu.read_u32(addr, &self.sregs).map(u64::from),
            8 => self.mmu.read_u64(addr, &self.sregs),
            _ => Err(Error::Emulator(format!("invalid undo size {size}"))),
        };
        self.jit_mem_trace = saved_trace;
        match old {
            Ok(v) => Some((addr, size, v)),
            Err(_) => {
                self.jit_mem_log = None;
                None
            }
        }
    }
}
