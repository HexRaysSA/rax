//! Native A32 and T32 regions under the retirement accounting of a board.
//!
//! A board moves its device clocks by one instruction and samples its
//! interrupt lines before each instruction. Native code does neither, so
//! [`run`] enters it only for as many instructions as no interrupt can reach
//! ([`NativeBoard::quiet`]) and moves the clocks by the number that native
//! code completed. An instruction that native code leaves to the board, such
//! as an access to a device, runs with all effects of a board step, at its
//! exact time.

use std::sync::Arc;

use rax_contracts::budget as generic;
use rax_contracts::{RetirementRun, RetirementStop, StopRanges, VCpu, VcpuExit};
use rax_core::Result;
use rax_isa_arm::aarch32::cpu::Armv7Cpu;
use rax_isa_arm::aarch32::jit::physical::{Backing, PhysicalPages};
use rax_isa_arm::aarch32::jit::system::Outcome;
use rax_isa_arm::aarch32::jit::{
    CodeChanges, DataUse, PAGE_SIZE, RegionEnv, RegionJit, SingleAccess, Step, TranslationScope,
};
use rax_isa_arm::aarch32::memory::mmu_v6::{V6Access, V6Translation};
use rax_model_arm::decoder::DecodedInsn;
use vm_memory::GuestMemoryMmap;

/// The kind of an access whose page is translated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PageUse {
    Fetch,
    Data(DataUse),
}

impl PageUse {
    /// Whether the access has the permissions of User mode although the
    /// current mode is another one.
    pub(super) fn is_as_user(self) -> bool {
        matches!(self, PageUse::Data(usage) if usage.as_user)
    }

    /// The access whose permission an ARMv6 board checks. Instruction fetches
    /// take the read permission.
    pub(super) fn of_v6(self) -> V6Access {
        match self {
            PageUse::Data(usage) if usage.is_store => V6Access::Write,
            PageUse::Fetch | PageUse::Data(_) => V6Access::Read,
        }
    }
}

/// The state of a board's address decoder, and the host addresses of memory
/// that only the CPU accesses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct MemoryMap {
    pub(super) decoder: u32,
    pub(super) private: [usize; 3],
}

/// The page that a guest page is translated to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PhysicalPage {
    pub(super) backing: Backing,
    pub(super) scope: TranslationScope,
}

impl From<V6Translation> for PhysicalPage {
    fn from(translation: V6Translation) -> Self {
        PhysicalPage {
            backing: Backing::Ram(u64::from(translation.pa)),
            scope: TranslationScope {
                is_page: translation.is_small_page,
                global_domain: translation.global_domain,
            },
        }
    }
}

/// The native code of a board CPU.
pub(super) struct NativeExecution {
    /// Absent while it runs the CPU.
    regions: Option<Box<RegionJit>>,
    pages: PhysicalPages,
    is_allowed: bool,
    /// The conditions under which the cached translations were made.
    memory_map: MemoryMap,
    has_private_stores: bool,
    /// The addresses where the last run had to end. No region contains one of
    /// them.
    stops: Option<Arc<StopRanges>>,
}

impl NativeExecution {
    pub(super) fn new(memory: Arc<GuestMemoryMmap>) -> Self {
        NativeExecution {
            regions: Some(Box::default()),
            pages: PhysicalPages::new(memory),
            is_allowed: false,
            memory_map: MemoryMap::default(),
            has_private_stores: false,
            stops: None,
        }
    }

    /// Selects whether [`run`] uses native code. Only an owner that reports
    /// its own stores to guest RAM, through [`rax_memory::reservations`] or
    /// [`forget_memory`](Self::forget_memory), may allow it.
    pub(super) fn set_allowed(&mut self, is_allowed: bool) {
        self.is_allowed = is_allowed;
    }

    pub(super) fn is_allowed(&self) -> bool {
        self.is_allowed
    }

    /// Whether [`run`] uses native code.
    pub(super) fn is_active(&self) -> bool {
        let enabled = |regions: &RegionJit| regions.enabled() && RegionJit::supported();
        self.is_allowed && self.regions.as_deref().is_some_and(enabled)
    }

    /// Compares all compiled code with memory before the next run and
    /// translates all addresses again, after memory or the CPU state were
    /// changed from outside.
    pub(super) fn forget_memory(&mut self) {
        self.pages.recheck();
        if let Some(regions) = &mut self.regions {
            regions.flush_translations();
        }
    }

    /// Instructions that native code completed.
    #[cfg(any(test, feature = "test-instrumentation"))]
    pub(super) fn native_instructions(&self) -> u64 {
        self.regions
            .as_ref()
            .map_or(0, |regions| regions.stats().native_instructions)
    }

    #[cfg(all(test, feature = "smir-jit"))]
    pub(super) fn stats(&self) -> rax_isa_arm::aarch32::jit::RegionStats {
        self.regions
            .as_ref()
            .map_or_else(Default::default, |regions| regions.stats())
    }

    /// Enables native code whatever the environment says.
    #[cfg(all(test, feature = "smir-jit"))]
    pub(super) fn force(&mut self) {
        self.is_allowed = true;
        if let Some(regions) = &mut self.regions {
            regions.set_enabled(true);
        }
    }

    /// Compares native code with the interpreter from now on.
    #[cfg(all(test, feature = "smir-jit"))]
    pub(super) fn verify(&mut self) {
        if let Some(regions) = &mut self.regions {
            regions.set_verify(true);
        }
    }

    /// Native instructions after which the interpreter had the same state.
    #[cfg(all(test, feature = "smir-jit"))]
    pub(super) fn verified_instructions(&self) -> u64 {
        self.regions
            .as_ref()
            .map_or(0, |regions| regions.stats().verified_instructions)
    }
}

/// What a board knows about the instructions that follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Quiet {
    /// The number of instructions that can run in this state, beginning with
    /// the next one, before an interrupt can be taken or the board has to
    /// step for another reason. Masking an interrupt does not change it, and
    /// neither does unmasking one that is not pending.
    pub(super) instructions: u64,
    /// The interrupts that the board asserts, in the positions of CPSR.I and
    /// CPSR.F.
    pub(super) pending_interrupts: u32,
}

impl Quiet {
    /// The board has to step.
    pub(super) const NONE: Self = Quiet {
        instructions: 0,
        pending_interrupts: 0,
    };

    /// `instructions` can run while the lines stay as they are, or none if
    /// the CPU takes one of the interrupts.
    pub(super) fn new(instructions: u64, irq: bool, fiq: bool, cpu: &Armv7Cpu) -> Self {
        let is_interrupted = irq && !cpu.cpsr.i || fiq && !cpu.cpsr.f;
        if is_interrupted {
            return Self::NONE;
        }
        Quiet {
            instructions,
            pending_interrupts: u32::from(irq) << 7 | u32::from(fiq) << 6,
        }
    }
}

/// A CPU with its board, as native regions need it.
pub(super) trait NativeBoard: VCpu {
    fn native(&mut self) -> &mut NativeExecution;

    fn cpu(&mut self) -> &mut Armv7Cpu;

    /// Moves the board's clocks, delivers a pending interrupt or runs the
    /// next instruction.
    fn step_board(&mut self) -> Result<Option<VcpuExit>>;

    /// Does what [`step_board`](Self::step_board) does for the instruction at
    /// the PC, whose decoding is `insn`.
    fn step_board_decoded(&mut self, insn: &DecodedInsn) -> Result<Option<VcpuExit>>;

    /// Does what [`step_board_decoded`](Self::step_board_decoded) does for an
    /// instruction that does `access` and changes only core registers besides.
    /// If the access is done, the result of [`SingleAccess::run`] is in
    /// `result`, and the caller writes the core registers.
    fn step_board_access(
        &mut self,
        insn: &DecodedInsn,
        access: SingleAccess,
        result: &mut Option<u32>,
    ) -> Result<Option<VcpuExit>>;

    /// Does what [`step_board_decoded`](Self::step_board_decoded) does for a
    /// load or store that the core has in its current state, with
    /// [`transfer`](rax_isa_arm::aarch32::jit::system::transfer).
    fn step_board_transfer(&mut self, insn: &DecodedInsn) -> Result<Option<VcpuExit>>;

    /// Does what [`step_board_decoded`](Self::step_board_decoded) does for an
    /// instruction whose condition holds and that the core does not have in its
    /// current state. It raises the exception.
    fn step_board_undefined(&mut self, insn: &DecodedInsn) -> Result<Option<VcpuExit>>;

    /// Does what [`RegionEnv::execute_system`] describes. The instruction
    /// touches no device, and [`retire`](Self::retire) counts it.
    fn execute_system(&mut self, insn: &DecodedInsn) -> Outcome;

    /// Moves the board's clocks and counters by completed instructions that
    /// touched only registers and RAM.
    fn retire(&mut self, instructions: u32);

    /// Whether the CPU has changed something that a device outside the board
    /// sees, so that its lines are not known until [`sample`](Self::sample).
    fn needs_sample(&self) -> bool {
        false
    }

    /// Shows such a device the state of the CPU at the time of the next
    /// instruction, as [`step_board`](Self::step_board) does before it.
    fn sample(&mut self) -> Result<()> {
        Ok(())
    }

    /// How far native code can go in the current state.
    fn quiet(&mut self) -> Quiet;

    /// The physical page behind the guest page at `page`, if the current mode
    /// may access all of it in this way, with the permissions that `access`
    /// asks for, and that has no effect outside the page. The query has no
    /// architectural effect.
    fn physical_page(&mut self, page: u32, access: PageUse) -> Option<PhysicalPage>;

    /// Whether loads at `page` read the page `code`, which is the one that
    /// instructions there are fetched from.
    fn reads_code(&mut self, page: u32, code: PhysicalPage) -> bool {
        self.physical_page(page, PageUse::Data(DataUse::LOAD)) == Some(code)
    }

    /// The address of the CPU's exclusive reservation, if it has one.
    fn exclusive_address(&self) -> Option<u32>;

    /// Opens the exclusive monitor as an exclusive load of `size` bytes of
    /// RAM at `address` does.
    fn open_exclusive(&mut self, address: u32, size: u8);

    /// Ends the reservation as `CLREX` does.
    fn close_exclusive(&mut self);

    /// Whether data accesses are big-endian in the CPU's current state.
    fn big_endian_data(&self) -> bool;

    /// A value that changes when physical addresses change their meaning or
    /// a [private page](Backing::Private) moves.
    fn memory_map(&self) -> MemoryMap {
        MemoryMap::default()
    }

    /// Counts the writes of [`step_board`](Self::step_board) and
    /// [`execute_system`](Self::execute_system) to private memory.
    fn private_writes(&self) -> u64 {
        0
    }

    /// Whether [`step_board`](Self::step_board) does something other than
    /// execute the instruction at this address.
    fn is_hooked(&self, _address: u32) -> bool {
        false
    }
}

/// Retires up to `budget` instructions, natively where that is possible. The
/// result is that of [`rax_contracts::budget::run`], or, with `stops`, that of
/// [`VCpu::run_retirement_budget_until`].
pub(super) fn run<B: NativeBoard>(
    board: &mut B,
    budget: u64,
    stops: Option<&Arc<StopRanges>>,
) -> Result<RetirementRun> {
    let is_active = budget > 1 && board.native().is_active();
    let regions = is_active.then(|| board.native().regions.take()).flatten();
    let stops = stops.filter(|stops| !stops.is_empty());
    let Some(mut regions) = regions else {
        return match stops {
            Some(stops) => generic::run_until(board, budget, stops),
            None => generic::run(board, budget, generic::ErrorRetirement::NoRetirement),
        };
    };

    if board.native().stops.as_ref() != stops {
        board.native().stops = stops.cloned();
        regions.clear();
    }
    let has_private_stores = board.native().pages.has_private_stores();
    if board.native().has_private_stores != has_private_stores {
        board.native().has_private_stores = has_private_stores;
        regions.flush_data();
    }

    let start = board.instruction_count();
    let mut env = BoardEnv {
        board,
        allowance: 0,
        pending_interrupts: 0,
        stops,
        is_first: true,
        stop: None,
        last_page: None,
    };
    let (retired, stop) = loop {
        let retired = env.board.instruction_count().wrapping_sub(start);
        if let Some(stop) = env.stop.take() {
            break (retired, stop);
        }
        if retired >= budget {
            break (retired, RetirementStop::BudgetExhausted);
        }
        let memory_map = env.board.memory_map();
        if env.board.native().memory_map != memory_map {
            env.board.native().memory_map = memory_map;
            regions.flush_translations();
        }
        if let Err(error) = env.sample() {
            break (retired, RetirementStop::Fault(error));
        }
        // The last instruction is a step, so that a device which keeps the
        // time of its last clock event ends as in the interpreter.
        let quiet = env.board.quiet();
        env.pending_interrupts = quiet.pending_interrupts;
        env.allowance = quiet.instructions.min(budget - retired - 1);
        if env.allowance == 0 {
            env.step();
        } else {
            let slice = u32::try_from(env.allowance).unwrap_or(u32::MAX);
            regions.run(&mut env, slice);
        }
    };
    board.native().regions = Some(regions);
    Ok(RetirementRun { retired, stop })
}

/// A board as [`RegionJit`] sees it.
struct BoardEnv<'a, B> {
    board: &'a mut B,
    /// Instructions left before the board has to be asked again.
    allowance: u64,
    /// [`Quiet::pending_interrupts`] after the last step.
    pending_interrupts: u32,
    /// The run ends in front of these addresses, unless it begins there.
    stops: Option<&'a Arc<StopRanges>>,
    is_first: bool,
    /// The reason why the whole run ends.
    stop: Option<RetirementStop>,
    /// The page of the last translation.
    last_page: Option<PhysicalPage>,
}

impl<B: NativeBoard> BoardEnv<'_, B> {
    /// The memory behind `page`.
    fn translate(&mut self, page: u32, access: PageUse) -> Option<Backing> {
        self.last_page = self.board.physical_page(page, access);
        self.last_page.map(|page| page.backing)
    }

    /// Whether the run has to end in front of the next instruction.
    fn is_at_stop(&self) -> bool {
        let is_stop = |stops: &Arc<StopRanges>| stops.contains(self.board.code_address());
        !self.is_first && self.stops.is_some_and(is_stop)
    }

    /// Does what [`NativeBoard::sample`] describes if it is necessary. A run
    /// that ends here leaves it to the next one, as it does with a step.
    fn sample(&mut self) -> Result<()> {
        if self.board.needs_sample() && !self.is_at_stop() {
            self.board.sample()
        } else {
            Ok(())
        }
    }

    /// Runs `step`, which attempts one instruction, and accounts for it.
    fn attempt(&mut self, step: impl FnOnce(&mut B) -> Result<Option<VcpuExit>>) -> Step {
        if self.is_at_stop() {
            self.stop = Some(RetirementStop::BudgetExhausted);
            return Step::Stop;
        }
        self.is_first = false;
        let before = self.board.instruction_count();
        let result = step(self.board);
        let retired = self.board.instruction_count().wrapping_sub(before);
        rax_core::timing::record_retirement(retired);
        self.allowance = self.allowance.saturating_sub(1);
        self.stop = match result {
            Err(error) => Some(RetirementStop::Fault(error)),
            Ok(Some(exit)) => Some(RetirementStop::Exit(exit)),
            // The step entered an exception instead.
            Ok(None) if retired == 0 => Some(RetirementStop::StateChange),
            Ok(None) => None,
        };
        if self.stop.is_some() {
            return Step::Stop;
        }
        self.look_ahead()
    }

    /// Whether the run can go on within its allowance after an instruction
    /// that can have unmasked an interrupt, raised one, moved a deadline or
    /// changed the memory map.
    fn look_ahead(&mut self) -> Step {
        // After the last instruction, `run` asks the board.
        if self.allowance == 0 {
            return Step::Continue;
        }
        if let Err(error) = self.sample() {
            self.stop = Some(RetirementStop::Fault(error));
            return Step::Stop;
        }
        let quiet = self.board.quiet();
        self.pending_interrupts = quiet.pending_interrupts;
        let is_unchanged = quiet.instructions >= self.allowance
            && self.board.memory_map() == self.board.native().memory_map;
        if is_unchanged {
            Step::Continue
        } else {
            Step::Resync
        }
    }
}

impl<B: NativeBoard> RegionEnv for BoardEnv<'_, B> {
    fn cpu(&mut self) -> &mut Armv7Cpu {
        self.board.cpu()
    }

    fn step(&mut self) -> Step {
        self.attempt(B::step_board)
    }

    fn step_decoded(&mut self, insn: &DecodedInsn) -> Step {
        self.attempt(|board| board.step_board_decoded(insn))
    }

    fn step_access(&mut self, insn: &DecodedInsn, access: SingleAccess) -> (Step, Option<u32>) {
        let mut result = None;
        let step = self.attempt(|board| board.step_board_access(insn, access, &mut result));
        (step, result)
    }

    fn step_transfer(&mut self, insn: &DecodedInsn) -> Step {
        self.attempt(|board| board.step_board_transfer(insn))
    }

    fn step_undefined(&mut self, insn: &DecodedInsn) -> Step {
        self.attempt(|board| board.step_board_undefined(insn))
    }

    fn execute_system(&mut self, insn: &DecodedInsn) -> Outcome {
        self.board.execute_system(insn)
    }

    fn allows_native_state_changes(&self) -> bool {
        true
    }

    fn has_unseen_output(&self) -> bool {
        self.board.needs_sample()
    }

    fn sample_inputs(&mut self) -> Step {
        self.look_ahead()
    }

    fn retire(&mut self, instructions: u32) {
        self.is_first = false;
        self.board.retire(instructions);
        rax_core::timing::record_retirement(u64::from(instructions));
        self.allowance = self.allowance.saturating_sub(u64::from(instructions));
    }

    fn code_identity(&mut self, page: u32) -> Option<u64> {
        let page = self.translate(page, PageUse::Fetch)?;
        self.board.native().pages.host(page, false)?;
        Some(page.identity())
    }

    fn code_page(&mut self, page: u32, bytes: &mut [u8; PAGE_SIZE]) -> Option<u64> {
        let page = self.translate(page, PageUse::Fetch)?;
        let is_read = self.board.native().pages.read(page, bytes);
        is_read.then_some(page.identity())
    }

    fn loads_code(&mut self, page: u32) -> bool {
        let code = self.last_page;
        code.is_some_and(|code| self.board.reads_code(page, code))
    }

    fn ram_page(&mut self, page: u32, usage: DataUse) -> Option<*mut u8> {
        let page = self.translate(page, PageUse::Data(usage))?;
        self.board.native().pages.host(page, usage.is_store)
    }

    fn is_ram(&mut self, page: u32, usage: DataUse) -> bool {
        self.translate(page, PageUse::Data(usage))
            .is_some_and(|page| self.board.native().pages.is_ram(page, usage.is_store))
    }

    fn last_translation(&self) -> TranslationScope {
        self.last_page.map(|page| page.scope).unwrap_or_default()
    }

    fn code_changes(&mut self) -> CodeChanges {
        let writes = self.board.private_writes();
        let pages = &mut self.board.native().pages;
        pages.follow_private_writes(writes);
        pages.changes()
    }

    fn track_code(&mut self, identity: u64) {
        self.board.native().pages.track(identity);
    }

    fn untrack_code(&mut self, identity: u64) {
        self.board.native().pages.untrack(identity);
    }

    fn pending_interrupts(&mut self) -> u32 {
        self.pending_interrupts
    }

    fn exclusive_address(&mut self) -> Option<u32> {
        self.board.exclusive_address()
    }

    fn open_exclusive(&mut self, address: u32, size: u8) {
        self.board.open_exclusive(address, size);
    }

    fn close_exclusive(&mut self) {
        self.board.close_exclusive();
    }

    fn big_endian_data(&mut self) -> bool {
        self.board.big_endian_data()
    }

    fn is_hooked(&self, address: u32) -> bool {
        let is_stop = |stops: &Arc<StopRanges>| stops.contains(address.into());
        self.board.is_hooked(address) || self.stops.is_some_and(is_stop)
    }

    /// The devices of a board transfer data on the thread of its CPU, during
    /// interpreted instructions.
    fn has_foreign_stores(&self) -> bool {
        false
    }
}
