//! Interpreter callouts: one instruction of a region that the interpreter runs.
//!
//! Native code publishes the complete state, calls [`rax_a64_exec_fallback_insn`]
//! and continues with the state that the interpreter left. The region goes on
//! only if everything that native code relies on still holds. Otherwise it ends
//! after the instruction, and the dispatcher looks at the new state.
//!
//! Under system semantics a callout also keeps the time that the interpreter
//! would have at this instruction. The dispatcher advances the timers once per
//! burst, so an instruction in the middle first catches up. A burst never runs
//! past the next timer deadline, and it ends when the instruction moved the
//! deadline or made an interrupt deliverable.

use super::interpreted::LeftAccess;
use super::*;
use crate::aarch64::execute::math::mask_fpsr;
use crate::aarch64::{NUM_GPRS, NUM_SIMD_REGS};
use rax_smir::abi::aarch64::Aarch64GuestRegs;

/// Native code continues at the next instruction.
pub(super) const CONTINUE: u64 = 1;
/// Native code returns to the dispatcher at `state.pc`.
pub(super) const LEAVE: u64 = 0;

/// How far the timers have advanced within a burst of native code.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BurstClock {
    /// Instructions of the burst that the timers already include.
    pub(super) ticked: u64,
    /// Instructions of the burst before the current region.
    pub(super) attempts: u64,
}

impl BurstClock {
    /// The clock of a burst whose first instruction the dispatcher has already
    /// counted.
    pub(super) fn start() -> Self {
        Self {
            ticked: 1,
            attempts: 0,
        }
    }
}

/// State that a region was compiled for or entered with.
#[derive(PartialEq, Eq)]
pub(super) struct RegionConditions {
    mode: JitModeTag,
    exception_level: u8,
    aarch32: bool,
    /// Which TLB the unprivileged accesses of native code use.
    user_access_override: bool,
    /// Whether the mapping of the region's own code may have changed.
    mapping_generation: u64,
    /// Deadlines and enables of the timers, which bound the length of a burst.
    timers: [u64; 5],
}

impl AArch64Cpu {
    pub(super) fn region_conditions(&self, pc: u64) -> RegionConditions {
        RegionConditions {
            mode: self.jit_mode_tag(),
            exception_level: self.current_el,
            aarch32: self.aarch32.is_some(),
            user_access_override: self.uao,
            mapping_generation: self.jit.mapping_generation(pc),
            timers: self.timer_controls(),
        }
    }

    /// Deadlines and enables of the timers.
    pub(super) fn timer_controls(&self) -> [u64; 5] {
        let timers = &self.sysregs;
        [
            timers.cntp_ctl_el0,
            timers.cntp_cval_el0,
            timers.cntv_ctl_el0,
            timers.cntv_cval_el0,
            timers.cntvoff_el2,
        ]
    }

    /// Whether native code may go on after an interpreted instruction, apart
    /// from the conditions it was entered with.
    pub(super) fn region_may_continue(&mut self, user_mode: bool) -> bool {
        !self.jit.stale_code.is_pending()
            && !self.kick.is_pending()
            && !self.il
            && !self.fp_traps_enabled()
            && !self.instruction_debug_armed()
            && (user_mode || !self.jit_poll_interrupts())
    }

    /// Find out for native code which interrupts are pending. Returns whether the
    /// burst has to end because of one.
    pub(super) fn jit_poll_interrupts(&mut self) -> bool {
        const ALL: u8 = 0b111;

        let pending = self.pending_interrupts(true).ok();
        self.jit.pending_interrupts = pending.as_ref().map_or(ALL, |pending| pending.masks());
        // The dispatcher reports a controller that cannot be asked.
        pending.is_none_or(|pending| pending.deliverable(self).is_some())
    }

    /// Advance the timers to the instruction after the `retired` ones of the
    /// current region.
    pub(super) fn synchronize_burst_clock(&mut self, retired: u64) -> Result<(), ArmError> {
        let Some(clock) = &mut self.jit.burst_clock else {
            return Ok(());
        };
        let attempts = clock.attempts.saturating_add(retired).saturating_add(1);
        let behind = attempts.saturating_sub(clock.ticked);
        if behind == 0 {
            return Ok(());
        }
        clock.ticked = attempts;
        self.tick_system(behind * Self::TIMER_TICKS_PER_INSN)
    }

    /// Interpret the instruction at the PC in a region that has retired
    /// `retired` instructions since it was entered.
    pub(super) fn interpret_callout(&mut self, retired: u64) -> Result<CpuExit, ArmError> {
        self.synchronize_burst_clock(retired)?;
        let callout = self.jit_start_callout();
        if self.jit.verify_mem_undo.is_some() {
            self.jit.verify_fallback_dirty = true;
        }

        // Counters that software can read include the instructions before this
        // one. The dispatcher adds them to the totals when the region ends.
        let counts = (self.insn_count, self.cycle_count);
        self.insn_count = counts.0.wrapping_add(retired);
        self.cycle_count = counts.1.wrapping_add(retired);
        // The interpreter must not take this for an access of native code.
        self.jit.multi_block_active = false;
        let result = if self.jit.multi_block_user_mode {
            self.step_user_interpreted()
        } else {
            self.execute_instruction(true)
        };
        self.jit_end_callout(callout, &result);
        self.jit.multi_block_active = true;
        (self.insn_count, self.cycle_count) = counts;
        self.jit_drop_revoked_stores();
        result
    }

    /// Copy the architectural registers to the native register file, the vector
    /// registers and their controls only `with_fp`.
    pub(super) fn load_native_registers(&self, registers: &mut Aarch64GuestRegs, with_fp: bool) {
        registers.x[..NUM_GPRS].copy_from_slice(&self.x);
        registers.sp = self.current_sp();
        registers.pc = self.pc;
        registers.nzcv = u64::from(self.nzcv & 0xf) << 28;
        if !with_fp {
            return;
        }
        registers.fpcr = self.native_fpcr();
        registers.fpsr = u64::from(mask_fpsr(self.fpsr));
        for (index, value) in self.v.iter().enumerate().take(NUM_SIMD_REGS) {
            registers.v[2 * index] = *value as u64;
            registers.v[2 * index + 1] = (*value >> 64) as u64;
        }
    }
}

/// Interpret the instruction at `guest_pc` for a region.
///
/// Returns 1 if native code continues at `next_pc`. Returns 0 if it has to
/// leave with the state in `state`: the instruction faulted, produced an exit,
/// branched, or changed something that native code relies on. Faults and exits
/// are kept in `jit.fallback_exit`.
///
/// # Safety
///
/// `state` is the register file of the running region, and its `ctx` is zero or
/// points to the CPU that entered the region.
pub(crate) unsafe extern "C" fn rax_a64_exec_fallback_insn(
    state: *mut Aarch64GuestRegs,
    guest_pc: u64,
    next_pc: u64,
    _alternative_pc: u64,
    _has_alternative: u64,
) -> u64 {
    // SAFETY: The region passes its own register file, which no other reference
    // uses while native code waits for this call.
    let registers = unsafe { &mut *state };
    if registers.ctx == 0 {
        registers.pc = guest_pc;
        registers.exit_reason = Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL;
        return LEAVE;
    }
    // SAFETY: `ctx` is the CPU that entered the region. The entry gave up its
    // own access to the CPU until native code returns.
    let cpu = unsafe { &mut *(registers.ctx as *mut AArch64Cpu) };
    cpu.jit.lose_host_monitor();

    let with_fp = cpu.jit.native_fp;
    cpu.jit_publish_with_fp(registers, with_fp);
    cpu.pc = guest_pc;
    cpu.jit.exit_pc = guest_pc;
    let before = cpu.region_conditions(guest_pc);
    let result = cpu.interpret_callout(registers.retired_count);
    // The instruction may have selected another address space.
    cpu.jit_provide_user_tables(registers);
    cpu.load_native_registers(registers, with_fp);
    cpu.jit_select_pauth_results(registers);
    cpu.jit_open_levels();

    match result {
        Ok(CpuExit::Continue) => {
            registers.retired_count = registers.retired_count.saturating_add(1);
            let continues = cpu.pc == next_pc
                && cpu.region_conditions(guest_pc) == before
                && cpu.region_may_continue(cpu.jit.multi_block_user_mode);
            if continues {
                return CONTINUE;
            }
        }
        Ok(exit) => {
            // An undefined instruction is not retired.
            if !matches!(exit, CpuExit::Undefined(_)) {
                registers.retired_count = registers.retired_count.saturating_add(1);
            }
            cpu.jit.fallback_exit = Some(Ok(exit));
        }
        Err(error) => cpu.jit.fallback_exit = Some(Err(error)),
    }
    registers.exit_reason = Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL;
    LEAVE
}

/// Complete the load or store at `guest_pc` in the middle of a block, after
/// `completed` instructions of it. The block counts all its instructions when it
/// ends, so `state.retired_count` includes these and the access only if native
/// code leaves.
///
/// Later accesses to the pages of the `bytes` bytes at `addr` can be inline.
/// `access` has the `Aarch64GuestRegs::ACCESS_*` bits. If they permit it and the
/// TLB only lacked the page, the result is `Aarch64GuestRegs::ACCESS_REPEATS`.
/// Otherwise, the interpreter executes the instruction.
///
/// # Safety
///
/// As [`rax_a64_exec_fallback_insn`].
pub(crate) unsafe extern "C" fn rax_a64_access_callout(
    state: *mut Aarch64GuestRegs,
    guest_pc: u64,
    completed: u64,
    addr: u64,
    bytes: u64,
    access: u64,
) -> u64 {
    // SAFETY: The region waits for this call, and the references are not used
    // after the next ones are created. A nonzero `ctx` is the CPU that entered
    // the region, which gave up its own access until native code returns.
    let counted = unsafe {
        let registers = &mut *state;
        if let Some(cpu) = (registers.ctx as *mut AArch64Cpu).as_mut() {
            cpu.jit.lose_host_monitor();
            if access & Aarch64GuestRegs::ACCESS_REPEATABLE != 0 {
                if cpu.jit_prepare_host_monitor(registers, addr, bytes) {
                    return Aarch64GuestRegs::ACCESS_REPEATS;
                }
            } else if cpu.jit_move_structures_across_pages(registers, guest_pc, addr, bytes) {
                return CONTINUE;
            }
        }
        if let Some(cpu) = (registers.ctx as *mut AArch64Cpu).as_mut() {
            let left = LeftAccess {
                address: addr,
                bytes,
                is_write: access & Aarch64GuestRegs::ACCESS_WRITES != 0,
            };
            let unprivileged = access & Aarch64GuestRegs::ACCESS_UNPRIVILEGED != 0;
            if access & Aarch64GuestRegs::ACCESS_RETRIES != 0
                && cpu.jit_provide_left_page(left, unprivileged)
            {
                cpu.jit_count(|stats| stats.access_calls += 1);
                return Aarch64GuestRegs::ACCESS_REPEATS;
            }
            cpu.jit_count_left_access(left);
        }
        let counted = registers.retired_count;
        registers.retired_count = counted.saturating_add(completed);
        counted
    };
    // SAFETY: The caller's conditions are those of the callee.
    let outcome =
        unsafe { rax_a64_exec_fallback_insn(state, guest_pc, guest_pc.wrapping_add(4), 0, 0) };
    // SAFETY: As above.
    let registers = unsafe { &mut *state };
    if outcome != CONTINUE {
        return outcome;
    }
    registers.retired_count = counted;
    // SAFETY: As above. The interpreter only continues with a CPU in `ctx`.
    let cpu = unsafe { &mut *(registers.ctx as *mut AArch64Cpu) };
    cpu.jit_take_over_monitor(registers, guest_pc, addr);
    if cpu.jit.verify_mem_undo.is_none() {
        let write = access & Aarch64GuestRegs::ACCESS_WRITES != 0;
        let unprivileged = access & Aarch64GuestRegs::ACCESS_UNPRIVILEGED != 0;
        let last = addr.wrapping_add(bytes.saturating_sub(1));
        cpu.jit_cache_page(addr, write, unprivileged);
        if (addr ^ last) >> 12 != 0 {
            cpu.jit_cache_page(last, write, unprivileged);
        }
    }
    CONTINUE
}
