//! Instructions of a native block that the CPU's semantic functions execute.
//!
//! A callout ends its block and repeats the fetch, the debug checks and the entry
//! checks of a step. An instruction here is part of a block. The region has
//! already fetched it, native code does not run while debug events are armed, and
//! the planner has made the entry checks. [`rax_a64_instruction_helper`] then
//! does what is left of the instruction. The functions in `vector_functions`,
//! `float_functions` and `streaming`, events and authentication codes need
//! neither the decoder nor the registers in the CPU. System instructions do
//! without the decoder and the vector registers.

use super::callout::{CONTINUE, LEAVE};
use super::pauth_results::{is_authenticated_load, may_change_pauth_environment};
use super::system::is_system_function;
use super::words::is_scalable;
use super::*;
use crate::aarch64::cpu::AArch64Cpu;
use rax_smir::abi::aarch64::Aarch64GuestRegs;

/// What an instruction can change besides registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reach {
    /// Nothing.
    Registers,
    /// Memory and devices, or controls of the CPU.
    System,
}

impl Reach {
    fn of(word: u32) -> Self {
        let group = word >> 25 & 15;
        let memory = group & 0b0101 == 0b0100 || group == 0b0010 && word >> 31 != 0;
        // The hints that sign and authenticate only use registers. So do the
        // authenticated branches, whose group they share.
        let system = word & 0xffc0_0000 == 0xd500_0000
            && !(word & 0xffff_f01f == 0xd503_201f
                && matches!(word >> 5 & 0x7f, 7 | 8 | 10 | 12 | 14 | 24..=31));
        if memory || system {
            Self::System
        } else {
            Self::Registers
        }
    }
}

/// Whether `word` is an authenticated branch, whose PSTATE.BTYPE depends on the
/// page it is in.
fn is_authenticated_branch(word: u32) -> bool {
    word & 0xfe9f_f800 == 0xd61f_0800
}

impl AArch64Cpu {
    /// Execute `word` at the PC in a region that has retired `retired`
    /// instructions since it was entered.
    fn execute_for_region(
        &mut self,
        word: u32,
        reach: Reach,
        retired: u64,
    ) -> Result<CpuExit, ArmError> {
        use std::sync::atomic::Ordering;

        if reach == Reach::System {
            self.synchronize_burst_clock(retired)?;
            if self.jit.verify_mem_undo.is_some() {
                self.jit.verify_fallback_dirty = true;
            }
        }
        self.jit_count(|stats| stats.count_helped(word));
        self.last_instruction_size = 4;
        self.tbi_tag.store(0, Ordering::Relaxed);
        self.last_fault_level.store(0, Ordering::Relaxed);
        if is_authenticated_branch(word) {
            // Records whether the page is guarded. The region is still mapped.
            let _ = self.translate_address(self.pc, false, true);
        }

        // As for a callout, see `interpret_callout`.
        let counts = (self.insn_count, self.cycle_count);
        self.insn_count = counts.0.wrapping_add(retired);
        self.cycle_count = counts.1.wrapping_add(retired);
        self.jit.multi_block_active = false;
        let honor_wait_controls = !self.jit.multi_block_user_mode;
        let result = if self.sve_vl != 128 && is_scalable(word) {
            // The planner has checked that the CPU has the instruction.
            self.complete_instruction(|cpu| cpu.exec_wide_sve(word))
        } else if is_system_function(word) {
            self.complete_instruction(|cpu| cpu.exec_exception_system(word))
        } else {
            self.execute_fetched_instruction(word, honor_wait_controls)
        };
        self.jit.multi_block_active = true;
        (self.insn_count, self.cycle_count) = counts;
        if reach == Reach::System {
            self.jit_drop_revoked_stores();
        }
        result
    }
}

/// Execute the instruction `word` at `guest_pc` in the middle of a block, after
/// `completed` instructions of it.
///
/// Returns 1 if native code continues after the instruction, or at `state.pc` if
/// it is a branch. Returns 0 if native code has to leave with the state in
/// `state`, whose `retired_count` then includes the `completed` instructions, and
/// this one if it retired. Faults and exits are kept in `jit.fallback_exit`.
///
/// # Safety
///
/// `state` is the register file of the running region, and its `ctx` points to
/// the CPU that entered the region. The CPU may execute `word` at `guest_pc`.
pub(crate) unsafe extern "C" fn rax_a64_instruction_helper(
    state: *mut Aarch64GuestRegs,
    guest_pc: u64,
    completed: u64,
    word: u64,
) -> u64 {
    // SAFETY: The region passes its own register file, which no other reference
    // uses while native code waits for this call. `ctx` is the CPU that entered
    // the region, which gave up its own access until native code returns.
    let (registers, cpu) = unsafe {
        let registers = &mut *state;
        let cpu = &mut *(registers.ctx as *mut AArch64Cpu);
        (registers, cpu)
    };
    let word = word as u32;
    if cpu.execute_recorded_pauth(registers, word, guest_pc)
        || cpu.execute_vector_function(registers, word)
        || cpu.execute_float_function(registers, word)
        || cpu.execute_streaming_function(registers, word)
        || cpu.execute_event_hint(word)
    {
        return CONTINUE;
    }
    cpu.jit.lose_host_monitor();
    let reach = Reach::of(word);
    let retired = registers.retired_count.saturating_add(completed);

    let with_fp = cpu.jit.native_fp && !is_system_function(word);
    cpu.jit_publish_with_fp(registers, with_fp);
    cpu.pc = guest_pc;
    let before = (reach == Reach::System).then(|| cpu.region_conditions(guest_pc));
    let elements = cpu.accessed_elements(word);
    let result = cpu.execute_for_region(word, reach, retired);
    if reach == Reach::System {
        // The instruction may have selected another address space.
        cpu.jit_provide_user_tables(registers);
    }
    cpu.load_native_registers(registers, with_fp);
    if may_change_pauth_environment(word) {
        cpu.jit_select_pauth_results(registers);
    }

    let completes = !matches!(result, Err(_) | Ok(CpuExit::Undefined(_)));
    if matches!(result, Ok(CpuExit::Continue)) {
        if let Some(elements) = &elements {
            cpu.jit_cache_elements(elements);
        }
        // Native code must not leave after an instruction that only reaches the
        // registers: for `ArmHost`, the optimizer has removed the flags that only
        // an exit would show.
        let continues = before.is_none_or(|before| {
            cpu.region_conditions(guest_pc) == before
                && cpu.region_may_continue(cpu.jit.multi_block_user_mode)
        });
        // The CPU has completed a load of which native code only wanted the
        // address.
        if continues && !is_authenticated_load(word) {
            return CONTINUE;
        }
    } else {
        cpu.jit.fallback_exit = Some(result);
        cpu.jit.exit_pc = guest_pc;
    }
    registers.retired_count = retired.saturating_add(u64::from(completes));
    registers.exit_reason = Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL;
    LEAVE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_accesses_and_system_instructions_reach_beyond_the_registers() {
        for (word, reach) in [
            (0xd503_233f, Reach::Registers), // paciasp
            (0xd503_20ff, Reach::Registers), // xpaclri
            (0xdac1_0020, Reach::Registers), // pacia x0, x1
            (0xd65f_0bff, Reach::Registers), // retaa
            (0x0420_0000, Reach::Registers), // add z0.b, z0.b, z0.b
            (0xce63_c041, Reach::Registers), // sm3partw1 v1.4s, v2.4s, v3.4s
            (0x9181_0c20, Reach::Registers), // addg x0, x1, #16, #3
            (0xd503_209f, Reach::System),    // sev
            (0xd503_205f, Reach::System),    // wfe
            (0xa400_4000, Reach::System),    // ld1b {z0.b}, p0/z, [x0, x0]
            (0xf840_0861, Reach::System),    // ldtr x1, [x3]
            (0xd920_0020, Reach::System),    // stg x0, [x1]
            (0xd50b_7420, Reach::System),    // dc zva, x0
            (0xd538_4100, Reach::System),    // mrs x0, sp_el0
            (0xd503_4fff, Reach::System),    // msr daifclr, #15
        ] {
            assert_eq!(Reach::of(word), reach, "{word:#010x}");
        }
    }
}
