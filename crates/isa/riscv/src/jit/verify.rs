//! Compares native bursts with the interpreter for `RAX_JIT_VERIFY`.

use rax_model_riscv::RiscVExit;
use rax_model_riscv::vector::VLEN;

use super::context::Overwritten;
use super::plan::completes_in_parts;
use super::region::Region;
use super::runtime::{NativeOutcome, NativeRun, Policy};
use crate::cpu::RiscVCpu;
use crate::cpu::checkpoint::CoreContext;

/// Longest compared burst. It bounds the log of overwritten memory.
const MAX_BURST: u64 = 256;

impl RiscVCpu {
    /// Run one region natively, undo it, repeat its instructions with the
    /// interpreter and compare registers, CSRs, counters and stored bytes.
    ///
    /// Atomic instructions, instructions that the runtime executes and device
    /// accesses cannot be undone. Native code leaves before them. Accessed and
    /// dirty bits of page table entries stay set by the native run.
    pub(super) fn run_verified(
        &mut self,
        region: *const Region,
        budget: u64,
        policy: &Policy,
    ) -> NativeRun {
        // SAFETY: The cache owns the region and is not changed before the run.
        let code = unsafe { &(*region).code };
        let (entry_pc, entry_instructions) = (code.entry_pc, code.entry_instructions);
        let before = self.checkpoint_state();
        let policy = Policy {
            defers_devices: true,
            ..*policy
        };
        let (run, log) = self.run_logged(region, budget.min(MAX_BURST), &policy);
        let native_vstart = self.vstart;
        let native = self.checkpoint_state();
        let native_memory = self.logged_memory(&log);
        let left_in_instruction =
            run.outcome == NativeOutcome::Interpret && self.completes_instruction_in_parts();

        for entry in log.iter().rev() {
            // The bytes were read from this location, so it is writable RAM.
            let _ = self
                .mem
                .write(entry.physical, &entry.bytes[..usize::from(entry.size)]);
        }
        before.install_architectural(self);
        if left_in_instruction {
            // The effects of its first accesses belong to no complete
            // instruction. With this budget native code ends before it.
            self.jit.left = None;
            if run.consumed < entry_instructions {
                return NativeRun::INTERPRET;
            }
            return self.run_verified(region, run.consumed, &policy);
        }
        self.repeat(entry_pc, &run, &policy);
        if run.outcome == NativeOutcome::Interpret
            && self.vstart == 0
            && self.skips_elements_before(native_vstart)
        {
            // The runtime will resume the access where native code waits.
            self.vstart = native_vstart;
        }

        let interpreted = self.checkpoint_state();
        if native != interpreted {
            let first = self.inspect_instruction(entry_pc);
            panic!(
                "[RAX_JIT_VERIFY] RISC-V state differs after {} instructions from {entry_pc:#x} \
                 (`{}`, {:?} before `{}`):\n{}",
                run.consumed,
                first.map_or_else(|_| "<fetch fault>".to_string(), |insn| insn.to_string()),
                run.outcome,
                self.disasm_pc(),
                differences(&native, &interpreted)
            );
        }
        let interpreted_memory = self.logged_memory(&log);
        if let Some(index) =
            (0..log.len()).find(|&index| native_memory[index] != interpreted_memory[index])
        {
            panic!(
                "[RAX_JIT_VERIFY] RISC-V memory at physical {:#x} differs after {} instructions \
                 from {entry_pc:#x}: native={:02x?} interpreter={:02x?}",
                log[index].physical, run.consumed, native_memory[index], interpreted_memory[index]
            );
        }
        run
    }

    fn repeat(&mut self, entry_pc: u64, run: &NativeRun, policy: &Policy) {
        // The interpreter does not take the place of native code here.
        let stats = self.jit.stats;
        for step in 1..=run.consumed {
            let exit = self.interpret(policy.deliver);
            let expected = match run.outcome {
                NativeOutcome::Exit(exit) if step == run.consumed => exit,
                _ => RiscVExit::Continue,
            };
            if exit != expected {
                panic!(
                    "[RAX_JIT_VERIFY] RISC-V interpreter ended instruction {step} of {} from \
                     {entry_pc:#x} with {exit:?}, native code with {expected:?}",
                    run.consumed
                );
            }
        }
        self.jit.stats = stats;
    }

    fn completes_instruction_in_parts(&self) -> bool {
        self.inspect_instruction(self.pc)
            .is_ok_and(|insn| completes_in_parts(insn.op))
    }

    /// Whether the instruction at the PC is a masked vector access whose
    /// elements before `element` are all inactive. Generated code skips these
    /// and calls the runtime with `vstart` naming the first active element.
    fn skips_elements_before(&self, element: u64) -> bool {
        let Ok(insn) = self.inspect_instruction(self.pc) else {
            return false;
        };
        // The other widths of these opcodes belong to scalar accesses.
        let is_vector_access =
            matches!(insn.raw & 0x7f, 0x07 | 0x27) && matches!((insn.raw >> 12) & 7, 0 | 5..=7);
        let is_masked = insn.raw & (1 << 25) == 0;
        let is_active = |element: u64| self.v[(element / 8) as usize] >> (element % 8) & 1 != 0;
        is_vector_access && is_masked && element < VLEN && !(0..element).any(is_active)
    }

    fn logged_memory(&self, log: &[Overwritten]) -> Vec<Vec<u8>> {
        log.iter()
            .map(|entry| {
                let mut bytes = vec![0; usize::from(entry.size)];
                let _ = self.mem.read(entry.physical, &mut bytes);
                bytes
            })
            .collect()
    }
}

/// The lines of the formatted states that differ.
fn differences(native: &CoreContext, interpreted: &CoreContext) -> String {
    let native = format!("{native:#x?}");
    let interpreted = format!("{interpreted:#x?}");
    native
        .lines()
        .zip(interpreted.lines())
        .enumerate()
        .filter(|(_, (native, interpreted))| native != interpreted)
        .map(|(line, (native, interpreted))| {
            format!(
                "  line {line}: native {} interpreter {}",
                native.trim(),
                interpreted.trim()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}
