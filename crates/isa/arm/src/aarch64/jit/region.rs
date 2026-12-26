//! Direct compilation and entry of one single-window region, for tests that
//! check native admission without the promotion heuristics.

use super::JitRegion;
use crate::aarch64::cpu::AArch64Cpu;
use rax_model_arm::aarch64::pauth_instruction::PauthInstruction;
use rax_model_arm::common::features::ArmFeatures;

impl AArch64Cpu {
    /// Run a compiled region over the current state. FP/SIMD regions take the
    /// V-register-marshaling trampoline; integer-only regions the cheaper one.
    /// Return false without changing architectural state when FP access must
    /// be interpreted. Callers then resume at the unchanged guest PC.
    pub(crate) fn jit_run_region(&mut self, region: &JitRegion) -> bool {
        if self.execution.native_fault.is_some()
            || self.fp_traps_enabled()
            || self.alternates_fp()
            || self.instruction_debug_armed()
        {
            return false;
        }
        if let Some(raw) = region.pauth_instruction {
            return self.jit_run_pauth_instruction(region, raw);
        }
        if self.il
            || (self.btype != 0 && self.config.features.contains(ArmFeatures::BTI))
            || !region.fp_access.permitted(self.fp_access_controls())
            || !self.config.features.contains(region.fp_features)
            || (region.uses_memory && self.sp_alignment_enabled())
        {
            return false;
        }
        // A denied or remapped source page might be on an untaken path.
        // Interpret from the entry PC to preserve precise fault delivery.
        for &(va, pa) in &region.source_pages {
            if self.translate_address(va, false, true).ok() != Some(pa) {
                return false;
            }
        }
        let mut gr = self.jit_marshal_to();
        gr.ctx = self as *mut AArch64Cpu as u64; // mutable ctx for the store helper
        // SAFETY: The cached entry and FP mode come from the same lowering.
        // The CPU and marshalled helper state stay live until return.
        unsafe {
            #[cfg(target_arch = "aarch64")]
            if region.uses_fp {
                region
                    .exec
                    .run_aarch64_identity_fp(region.entry_offset, &mut gr);
            } else {
                region
                    .exec
                    .run_aarch64_identity(region.entry_offset, &mut gr);
            }
            #[cfg(target_arch = "x86_64")]
            region.exec.run_aarch64(region.entry_offset, &mut gr);
        }
        self.jit_marshal_from(&gr);
        true
    }

    /// Read up to `max` bytes of guest instruction stream from `entry`, stopping
    /// at the first unmapped word (fault-free; tolerates a short mapped tail).
    pub(crate) fn jit_read_window(&self, entry: u64, max: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(max);
        let mut a = entry;
        while bytes.len() + 4 <= max {
            match self.read_instruction_word(a) {
                Ok(w) => {
                    bytes.extend_from_slice(&w.to_le_bytes());
                    a = a.wrapping_add(4);
                }
                Err(_) => break,
            }
        }
        bytes
    }

    /// Lift+optimize+lower the region at the current PC. `None` if ineligible
    /// (lift/lower failure, no frontier, entry-is-frontier, clobber-unsafe, or
    /// a relocation slipped through).
    pub(crate) fn jit_compile_region(&mut self) -> Option<JitRegion> {
        if self.aarch32.is_some() {
            return None;
        }
        let raw = self.fetch_instruction().ok()?;
        if PauthInstruction::decode(raw).is_some() {
            return self.jit_compile_pauth_instruction(raw);
        }
        use rax_smir::ir::Terminator;
        use rax_smir::ir::memory::MemoryError;
        use rax_smir::ir::types::SourceArch;
        use rax_smir::lift::arm::aarch64::Aarch64Lifter;
        use rax_smir::lift::{LiftContext, MemoryReader, SmirLifter};
        use rax_smir::lower::SmirLowerer;
        #[cfg(target_arch = "aarch64")]
        use rax_smir::lower::aarch64::Aarch64Lowerer;
        use rax_smir::lower::aarch64::uses_aarch64_fp_trampoline;
        #[cfg(target_arch = "x86_64")]
        use rax_smir::lower::cross::arm::aarch64::x86_64::Aarch64X86_64Lowerer;
        use rax_smir::optimize::{OptLevel, optimize_function};
        #[cfg(target_arch = "aarch64")]
        use rax_smir::runtime::admission::is_aarch64_native_clobber_safe_excluding;
        #[cfg(target_arch = "x86_64")]
        use rax_smir::runtime::admission::is_aarch64_x86_64_native_safe_excluding;
        use rax_smir::runtime::executable_memory::ExecutableMemory;

        let entry = self.pc;
        const WINDOW: usize = 512;
        let bytes = self.jit_read_window(entry, WINDOW);
        if bytes.len() < 4 {
            return None;
        }
        let last_byte = entry.checked_add(bytes.len() as u64 - 1)?;
        let mut source_pages = Vec::new();
        for page in ((entry & !0xfff)..=(last_byte & !0xfff)).step_by(4096) {
            source_pages.push((page, self.translate_address(page, false, true).ok()?));
        }

        struct Win {
            base: u64,
            bytes: Vec<u8>,
        }
        impl MemoryReader for Win {
            fn read(&self, addr: u64, size: usize) -> core::result::Result<Vec<u8>, MemoryError> {
                let off = addr
                    .checked_sub(self.base)
                    .filter(|&o| (o as usize) < self.bytes.len())
                    .ok_or(MemoryError::OutOfBounds { addr })? as usize;
                let n = (self.bytes.len() - off).min(size);
                Ok(self.bytes[off..off + n].to_vec())
            }
        }
        let reader = Win { base: entry, bytes };

        let mut lifter = Aarch64Lifter::new();
        lifter.set_memory_tagging(self.config.features.has_mte());
        lifter.set_alternate_fp(self.has_alternate_fp());
        let mut lctx = LiftContext::new(SourceArch::Aarch64);
        let mut func = lifter.lift_function(entry, &reader, &mut lctx).ok()?;
        let (fp_access, fp_features) = self.native_requirements(&func, entry, &reader.bytes)?;

        // A refused access continues in the interpreter at its own address.
        func.attrs.precise_memory_exits = true;
        if std::env::var_os("RAX_JIT_NO_OPT").is_none() {
            optimize_function(&mut func, OptLevel::O2);
        }

        // Frontier terminals become native-exit stubs (resume = block start PC);
        // internal Branch/CondBranch edges stay native (loops, if/else).
        let mut exits: std::collections::HashMap<_, u64> = std::collections::HashMap::new();
        for b in &func.blocks {
            let frontier = matches!(
                &b.terminator,
                Terminator::Trap { .. }
                    | Terminator::Return { .. }
                    | Terminator::IndirectBranch { .. }
                    | Terminator::Switch { .. }
                    | Terminator::Call { .. }
                    | Terminator::Unreachable
            );
            if frontier {
                exits.insert(b.id, b.guest_pc);
            }
        }
        // No frontier ⇒ spin loop (never returns); entry itself a frontier ⇒ no
        // native work. Either way, decline.
        if exits.is_empty() || exits.contains_key(&func.entry) {
            return None;
        }

        // The current IR does not encode instruction-level SP alignment checks.
        // Keep memory instructions in the interpreter while SA/SA0 is enabled.
        let allow_mem = self.execution.mem && !self.sp_alignment_enabled();
        let uses_memory = func.blocks.iter().any(|block| {
            block
                .ops
                .iter()
                .any(|op| op.kind.reads_memory() || op.kind.writes_memory())
        });

        let uses_fp = uses_aarch64_fp_trampoline(&func);
        if !fp_access.permitted(self.fp_access_controls())
            || !self.config.features.contains(fp_features)
        {
            return None;
        }

        #[cfg(target_arch = "aarch64")]
        let (entry_offset, code) = {
            if !is_aarch64_native_clobber_safe_excluding(&func, &exits, allow_mem) {
                return None;
            }
            let mut lowerer = Aarch64Lowerer::new();
            lowerer.set_native_exits(exits);
            lowerer.set_mem_helpers(allow_mem);
            let res = lowerer.lower_function(&func).ok()?;
            if !res.relocations.is_empty() {
                return None; // self-contained regions only (no external fixups)
            }
            (res.entry_offset, lowerer.finalize().ok()?)
        };
        #[cfg(target_arch = "x86_64")]
        let (entry_offset, code) = {
            if !is_aarch64_x86_64_native_safe_excluding(&func, &exits, allow_mem) {
                return None;
            }
            let mut lowerer = Aarch64X86_64Lowerer::new();
            lowerer.set_native_exits(exits);
            lowerer.set_atomic_helpers(allow_mem);
            let res = lowerer.lower_function(&func).ok()?;
            if !res.relocations.is_empty() {
                return None; // self-contained regions only (no external fixups)
            }
            (res.entry_offset, lowerer.finalize().ok()?)
        };
        let exec = ExecutableMemory::new(&code).ok()?;

        Some(JitRegion {
            exec,
            entry_offset,
            uses_fp,
            fp_access,
            fp_features,
            uses_memory,
            source_pages,
            pauth_instruction: None,
            bounded_instruction: None,
        })
    }
}
