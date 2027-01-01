//! Lockstep `RAX_JIT_VERIFY=1` differential verifier for multi-block AArch64
//! guest JIT regions.
//!
//! Snapshots pre-execution CPU registers, runs the compiled region for a single
//! acyclic pass (`loop_budget = 1`, fast TLB disabled so every store logs its
//! pre-image in `verify_mem_undo`), captures post-native state and exact retired
//! instruction count `K`, undoes memory writes, restores pre-state, steps the
//! direct interpreter `K` instructions, and asserts bit-exact parity across
//! `X0..X30`, `SP`, `PC`, `NZCV`, `BTYPE`, `FPCR`, `FPSR`, and `V0..V31`.

use std::sync::{Arc, OnceLock};

use super::compile::MultiBlockRegion;
use super::run::JitBurstResult;
use super::*;
use crate::aarch64::execute::math::{mask_fpcr, mask_fpsr};
use crate::aarch64::{NUM_GPRS, NUM_SIMD_REGS};

#[derive(Clone, Debug, PartialEq, Eq)]
struct A64VerifySnapshot {
    x: [u64; NUM_GPRS],
    sp: u64,
    pc: u64,
    nzcv: u8,
    /// PSTATE.BTYPE.
    btype: u8,
    fpcr: u32,
    fpsr: u32,
    v: [u128; NUM_SIMD_REGS],
}

impl A64VerifySnapshot {
    fn capture(cpu: &AArch64Cpu) -> Self {
        Self {
            x: cpu.x,
            sp: cpu.current_sp(),
            pc: cpu.pc,
            nzcv: cpu.nzcv,
            btype: cpu.btype,
            fpcr: mask_fpcr(cpu.fpcr),
            fpsr: mask_fpsr(cpu.fpsr),
            v: cpu.v,
        }
    }

    fn restore(&self, cpu: &mut AArch64Cpu) {
        cpu.x = self.x;
        cpu.set_current_sp(self.sp);
        cpu.pc = self.pc;
        cpu.nzcv = self.nzcv;
        cpu.btype = self.btype;
        cpu.fpcr = self.fpcr;
        cpu.fpsr = self.fpsr;
        cpu.v = self.v;
    }
}

pub(super) fn jit_verify_enabled() -> bool {
    static VERIFY: OnceLock<bool> = OnceLock::new();
    *VERIFY.get_or_init(|| std::env::var_os("RAX_JIT_VERIFY").is_some())
}

impl AArch64Cpu {
    /// Whether to compare the next run with the interpreter. Other CPUs or
    /// threads could see its stores before they are undone, and could change
    /// memory before the interpreter repeats it.
    pub(super) fn jit_verifies_run(&self) -> bool {
        jit_verify_enabled() && !self.is_smp() && !self.memory.has_concurrent_writers()
    }

    /// Execute one multi-block region in lockstep against the direct interpreter
    /// when `RAX_JIT_VERIFY=1` is set.
    pub(super) fn jit_run_region_verified(
        &mut self,
        region: &Arc<MultiBlockRegion>,
        user_mode: bool,
    ) -> JitBurstResult {
        let pre = A64VerifySnapshot::capture(self);
        let pre_insn_count = self.insn_count;
        let pre_cycle_count = self.cycle_count;
        let pre_mode = self.jit_mode_tag();

        // Enable store undo logging and run a single pass with fast TLB disabled.
        self.jit.verify_mem_undo = Some(Vec::new());
        self.jit.verify_fallback_dirty = false;
        self.jit.verify_earlier_reservation = true;
        let native_res =
            self.jit_run_single_region_native(region, 1, region.max_slice_insns, user_mode, false);
        let has_reserved = !self.jit.verify_earlier_reservation;
        self.jit.verify_earlier_reservation = false;
        self.jit_count(|stats| {
            stats.native_instructions += native_res.attempts;
            stats.bursts += 1;
            stats.hops += 1;
        });
        let undo_log = self.jit.verify_mem_undo.take().unwrap_or_default();
        let fallback_dirty = self.jit.verify_fallback_dirty || region.writes_cpu;

        // If native execution retired 0 instructions (immediate fault/MMIO bail),
        // produced a fallback exit/error, wrote a field of the CPU, stored with a
        // reservation from before the run, or ran a fallback instruction directly
        // through the interpreter (which may have written RAM outside the undo
        // log), keep the exact result without replaying.
        if native_res.attempts == 0 || native_res.fallback_exit.is_some() || fallback_dirty {
            // Note: fallback blocks already ran through the direct interpreter
            // directly, so if a region contains fallbacks and exited cleanly we
            // still keep the exact native result without double-stepping. The first
            // instruction can also end with an exit or a fault, which leaves the
            // registers as the interpreter does. Otherwise the CPU executes it.
            if native_res.attempts == 0 && native_res.fallback_exit.is_none() {
                for (addr, size, old_bytes) in undo_log.into_iter().rev() {
                    for (i, &b) in old_bytes[..usize::from(size)].iter().enumerate() {
                        let _ = self.mem_write_u8(addr.wrapping_add(i as u64), b);
                    }
                }
                pre.restore(self);
                self.insn_count = pre_insn_count;
                self.cycle_count = pre_cycle_count;
            }
            return native_res;
        }

        let post_native = A64VerifySnapshot::capture(self);
        let k = native_res.attempts;

        // Undo every guest memory write performed during the native pass.
        for (addr, size, old_bytes) in undo_log.into_iter().rev() {
            for (i, &b) in old_bytes[..usize::from(size)].iter().enumerate() {
                let _ = self.mem_write_u8(addr.wrapping_add(i as u64), b);
            }
        }
        pre.restore(self);
        self.insn_count = pre_insn_count;
        self.cycle_count = pre_cycle_count;
        // A reservation from before the run is still there for the code behind the
        // region, unless a store of the region ended it.
        if has_reserved {
            self.memory.clear_exclusive();
        }

        // Step the direct interpreter strictly K instructions.
        for step_idx in 0..k {
            let step_res = if user_mode {
                self.step_user_interpreted()
            } else {
                self.execute_instruction(true)
            };
            match step_res {
                Ok(CpuExit::Continue) => {}
                other => {
                    panic!(
                        "[RAX_JIT_VERIFY] AArch64 interpreter diverged with exit {other:?} \
                         at step {step_idx}/{k} (entry={:#x}, mode={pre_mode:?})",
                        region.entry_pc
                    );
                }
            }
        }

        let post_interp = A64VerifySnapshot::capture(self);
        if post_native != post_interp {
            let mut diffs = Vec::new();
            if post_native.pc != post_interp.pc {
                diffs.push(format!(
                    "PC: native={:#x} interp={:#x}",
                    post_native.pc, post_interp.pc
                ));
            }
            if post_native.sp != post_interp.sp {
                diffs.push(format!(
                    "SP: native={:#x} interp={:#x}",
                    post_native.sp, post_interp.sp
                ));
            }
            if post_native.nzcv != post_interp.nzcv {
                diffs.push(format!(
                    "NZCV: native={:#x} interp={:#x}",
                    post_native.nzcv, post_interp.nzcv
                ));
            }
            if post_native.btype != post_interp.btype {
                diffs.push(format!(
                    "BTYPE: native={:#x} interp={:#x}",
                    post_native.btype, post_interp.btype
                ));
            }
            if post_native.fpcr != post_interp.fpcr {
                diffs.push(format!(
                    "FPCR: native={:#x} interp={:#x}",
                    post_native.fpcr, post_interp.fpcr
                ));
            }
            if post_native.fpsr != post_interp.fpsr {
                diffs.push(format!(
                    "FPSR: native={:#x} interp={:#x}",
                    post_native.fpsr, post_interp.fpsr
                ));
            }
            for i in 0..NUM_GPRS {
                if post_native.x[i] != post_interp.x[i] {
                    diffs.push(format!(
                        "X{i}: native={:#x} interp={:#x}",
                        post_native.x[i], post_interp.x[i]
                    ));
                }
            }
            for i in 0..NUM_SIMD_REGS {
                if post_native.v[i] != post_interp.v[i] {
                    diffs.push(format!(
                        "V{i}: native={:#034x} interp={:#034x}",
                        post_native.v[i], post_interp.v[i]
                    ));
                }
            }
            panic!(
                "[RAX_JIT_VERIFY] AArch64 JIT state mismatch at entry={:#x} after {k} insns:\n  {}",
                region.entry_pc,
                diffs.join("\n  ")
            );
        }

        // Interpreter state & RAM now identically match the native pass!
        self.insn_count = pre_insn_count.wrapping_add(k);
        self.cycle_count = pre_cycle_count.wrapping_add(k);
        native_res
    }
}
