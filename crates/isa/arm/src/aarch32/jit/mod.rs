//! Native execution of A32 and T32 code.
//!
//! [`RegionJit`] compiles regions of basic blocks with
//! `rax_smir::lower::cross::arm::aarch32::region`, chains them through a jump
//! cache and serves what the emitted code cannot do itself. User-mode CPUs
//! and machines share it. An embedding describes itself with [`RegionEnv`]:
//! how one instruction runs in the interpreter, where guest RAM is and how
//! instructions are counted.
//!
//! The owner of the CPU has every effect outside the CPU and its RAM. An
//! instruction with such an effect runs through [`RegionEnv::step_decoded`] at
//! its exact place in the instruction stream, with the architectural state
//! written back, and the region goes on after it. A load or store of one core
//! register, such as an access to a device register, needs no interpreter for
//! that ([`RegionEnv::step_access`]), and the other loads and stores need no
//! decoder ([`RegionEnv::step_transfer`]). The instructions of the system level
//! and the accesses to RAM that emitted code does not do have no such effect.
//! They run through [`RegionEnv::execute_system`], and native code goes on
//! after them wherever they lead, for example in the handler of a supervisor
//! call.

use super::cpu::{ArmMemory, Armv7Cpu, MemoryError};
use rax_model_arm::decoder::DecodedInsn;
use system::Outcome;

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod cache;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod config;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod coprocessor;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod discover;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod jumps;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod links;
#[cfg(feature = "vcpu")]
pub mod physical;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod rehearsal;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod run;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod scattered;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod state;
pub mod system;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod transfer;
#[cfg(not(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
mod unavailable;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod verify;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod views;

#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(crate) mod tests;

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub use run::RegionJit;
#[cfg(not(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
pub use unavailable::RegionJit;

/// Bytes of a code or data page as the runtime tracks them.
pub const PAGE_SIZE: usize = 4096;

/// What an interpreted instruction means for the run that contains it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The CPU goes on with the next instruction.
    Continue,
    /// The CPU goes on, but [`RegionJit::run`] has to return first, because
    /// the instruction changed something outside the CPU that decides how
    /// many instructions may run.
    Resync,
    /// The run is over.
    Stop,
}

/// Why [`RegionJit::run`] returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunExit {
    /// The budget is spent.
    Budget,
    /// An instruction returned [`Step::Resync`].
    Resync,
    /// An instruction returned [`Step::Stop`], or
    /// [`RegionEnv::is_interrupted`] returned `true`.
    Stop,
}

/// Code that changed since the last query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodeChanges {
    None,
    /// Any code can have changed.
    All,
    /// Start and length of each changed range, as addresses in the space of
    /// the page identities that [`RegionEnv::code_page`] returns.
    Ranges(Vec<(u64, u64)>),
}

/// Host addresses that native code got earlier and must not use any more.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StaleAddresses {
    None,
    /// Those for stores.
    Writes,
    All,
    /// All, and the identities of the code pages as well, because another CPU
    /// has ended the use of translations.
    Translations,
}

/// Where a translation holds. The default makes no promise.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TranslationScope {
    /// Whether the page has a descriptor of its own, so that TLB maintenance
    /// for other pages does not end the translation.
    pub is_page: bool,
    /// The domain of a global mapping. A TLB uses it in every address space
    /// in which the DACR has the same field for this domain.
    pub global_domain: Option<u8>,
}

/// What data accesses do with a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DataUse {
    /// Whether they write the page. Otherwise they read it.
    pub is_store: bool,
    /// Whether they have the permissions of User mode, whatever the current
    /// mode is.
    pub as_user: bool,
}

impl DataUse {
    /// Loads with the permissions of the current mode.
    pub const LOAD: Self = DataUse {
        is_store: false,
        as_user: false,
    };
    /// Stores with the permissions of the current mode.
    pub const STORE: Self = DataUse {
        is_store: true,
        as_user: false,
    };

    /// [`STORE`](Self::STORE) or [`LOAD`](Self::LOAD).
    pub const fn of(is_store: bool) -> Self {
        DataUse {
            is_store,
            as_user: false,
        }
    }
}

/// The access of a load or store of one core register, which can write its base
/// register back and does nothing else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SingleAccess {
    /// A multiple of `size`.
    pub address: u32,
    /// 1, 2 or 4 bytes.
    pub size: u8,
    /// The value of the register for a store, or `None` for a load.
    pub stored: Option<u32>,
    /// Whether it has the permissions of User mode although the current mode
    /// is another one.
    pub as_user: bool,
}

impl SingleAccess {
    /// Does the access once. The result of a load has the bytes in its low
    /// bits, and that of a store is zero.
    pub fn run<M: ArmMemory>(self, memory: &mut M) -> Result<u32, MemoryError> {
        if !self.as_user {
            return self.access(memory);
        }
        memory.set_user_access(true);
        let result = self.access(memory);
        memory.set_user_access(false);
        result
    }

    fn access<M: ArmMemory>(self, memory: &mut M) -> Result<u32, MemoryError> {
        let address = self.address;
        match (self.size, self.stored) {
            (1, None) => memory.read_byte(address).map(u32::from),
            (2, None) => memory.read_halfword(address).map(u32::from),
            (_, None) => memory.read_word(address),
            (1, Some(value)) => memory.write_byte(address, value as u8).map(|()| 0),
            (2, Some(value)) => memory.write_halfword(address, value as u16).map(|()| 0),
            (_, Some(value)) => memory.write_word(address, value).map(|()| 0),
        }
    }
}

/// The CPU and memory that native code runs against.
pub trait RegionEnv {
    fn cpu(&mut self) -> &mut Armv7Cpu;

    /// Runs one instruction in the interpreter, with its accounting and all
    /// its effects outside the CPU.
    fn step(&mut self) -> Step;

    /// Runs an instruction of a region as [`step`](Self::step) does. `insn`
    /// is the decoding of the bytes at the PC, which have not changed since
    /// the last code change that [`code_changes`](Self::code_changes)
    /// reported.
    fn step_decoded(&mut self, _insn: &DecodedInsn) -> Step {
        self.step()
    }

    /// Does what [`step_decoded`](Self::step_decoded) does for an instruction
    /// that does `access` and changes only core registers besides.
    ///
    /// If the access is done, the PC and the state of an IT block are those
    /// after the instruction, and the second value is the result of
    /// [`SingleAccess::run`]. The caller then writes the core registers.
    /// If the second value is `None`, the CPU is as after
    /// [`step_decoded`](Self::step_decoded), for example at the vector of an
    /// exception.
    fn step_access(&mut self, insn: &DecodedInsn, _access: SingleAccess) -> (Step, Option<u32>) {
        (self.step_decoded(insn), None)
    }

    /// Does what [`step_decoded`](Self::step_decoded) does for an instruction
    /// that loads or stores, reaches a device or faults, and changes only the
    /// CPU besides. [`system::transfer`] executes it. An embedding whose runs
    /// end with a fault gains nothing from that.
    fn step_transfer(&mut self, insn: &DecodedInsn) -> Step {
        self.step_decoded(insn)
    }

    /// Does what [`step_decoded`](Self::step_decoded) does for an instruction
    /// whose condition holds and that the core does not have in its current
    /// state. If the guest has a handler for that, the function can take the
    /// exception without another look at the instruction.
    fn step_undefined(&mut self, insn: &DecodedInsn) -> Step {
        self.step_decoded(insn)
    }

    /// Executes the instruction at the PC, whose decoding is `insn`, with
    /// [`system::execute`]. The instruction changes only the CPU and
    /// [RAM](Self::is_ram), and it is accounted for like a native one, in
    /// [`retire`](Self::retire).
    ///
    /// If it is not complete, [`step_decoded`](Self::step_decoded) has to run
    /// it. The registers are then those from before the call.
    fn execute_system(&mut self, _insn: &DecodedInsn) -> Outcome {
        Outcome::Incomplete
    }

    /// Whether [`execute_system`](Self::execute_system) has changed something
    /// that a device sees, such as a word of the debug channel. The device can
    /// answer before the next instruction, so the runtime accounts for all
    /// instructions up to there and calls
    /// [`sample_inputs`](Self::sample_inputs).
    fn has_unseen_output(&self) -> bool {
        false
    }

    /// Lets the devices see what the CPU has done and samples their interrupt
    /// lines, at the time of the next instruction. The result tells whether
    /// native code can go on there.
    fn sample_inputs(&mut self) -> Step {
        Step::Continue
    }

    /// Whether native code may take supervisor calls, return from exceptions and
    /// write the DACR, TTBR0 and CONTEXTIDR itself. That is right if
    /// [`execute_system`](Self::execute_system) does nothing for them but change
    /// the CPU. The other functions here see the new state of the CPU.
    fn allows_native_state_changes(&self) -> bool {
        false
    }

    /// Accounts for instructions that native code has completed. It is
    /// called before [`step`](Self::step) and before a run returns.
    fn retire(&mut self, instructions: u32);

    /// The identity of the page that instructions at `page` are fetched
    /// from, or `None` if they cannot be cached. Two addresses with the same
    /// identity have the same code. The query has no architectural effect.
    fn code_identity(&mut self, page: u32) -> Option<u64>;

    /// Reads the code page with its identity.
    fn code_page(&mut self, page: u32, bytes: &mut [u8; PAGE_SIZE]) -> Option<u64>;

    /// Whether loads of the current mode at the code page `page` read the
    /// memory that its instructions are fetched from, and have no other
    /// effect. Native code then contains the values that loads near the PC
    /// have. It asks for [`code_changes`](Self::code_changes) after each
    /// interpreted instruction, so every store to the page must be reported by
    /// then. The answer stays valid as long as the
    /// [identity](Self::code_identity), and the last query for an identity was
    /// about this page.
    fn loads_code(&mut self, _page: u32) -> bool {
        false
    }

    /// The host address of the RAM behind a guest page, if accesses with
    /// `usage` may reach all of it with no other effect. A page with compiled
    /// code must not be offered for writing. The query has no architectural
    /// effect, and the address stays valid until the next
    /// [`RegionJit::flush_data`], [`RegionJit::flush_translations`] or
    /// translation change, or until [`begin_access`](Self::begin_access)
    /// says otherwise.
    ///
    /// Like [`code_identity`](Self::code_identity) and
    /// [`loads_code`](Self::loads_code), it does no floating-point
    /// arithmetic, whose exceptions the guest would find in its FPSCR.
    fn ram_page(&mut self, page: u32, usage: DataUse) -> Option<*mut u8>;

    /// Whether accesses with `usage` may reach all of a guest page and nothing
    /// but RAM is behind it, so that no device has to see them at their time.
    /// Unlike [`ram_page`](Self::ram_page), it accepts stores that others need
    /// a report of, such as those to compiled code or to memory that other CPUs
    /// reserve. [`execute_system`](Self::execute_system) makes these reports.
    fn is_ram(&mut self, page: u32, usage: DataUse) -> bool {
        self.ram_page(page, usage).is_some()
    }

    /// Where the translation holds that [`code_identity`](Self::code_identity)
    /// or [`ram_page`](Self::ram_page) made last.
    fn last_translation(&self) -> TranslationScope {
        TranslationScope::default()
    }

    /// The code that changed since the last call.
    fn code_changes(&mut self) -> CodeChanges;

    /// Whether another thread wants the run to end. The run loop asks each time
    /// native code or a sequence of interpreted instructions has ended, which
    /// is after at most 262,144 instructions, or 4096 if the RAM is
    /// [shared](Self::is_shared).
    fn is_interrupted(&mut self) -> bool {
        false
    }

    /// Compiled code now depends on the page with this identity.
    fn track_code(&mut self, _identity: u64) {}

    /// No compiled code depends on the page any more.
    fn untrack_code(&mut self, _identity: u64) {}

    /// Whether this CPU has the instruction. It is asked about instructions
    /// that the core executes as their encoding describes.
    fn has_instruction(&mut self, _insn: &DecodedInsn) -> bool {
        true
    }

    /// The address of the CPU's exclusive reservation, if it has one. Stores
    /// to its page and exclusive stores then call the runtime.
    fn exclusive_address(&mut self) -> Option<u32>;

    /// Opens the exclusive monitor as an exclusive load of `size` bytes at
    /// `address` does. Native code has done such a load in a page that
    /// [`ram_page`](Self::ram_page) offers for writing, and no store followed
    /// it.
    fn open_exclusive(&mut self, address: u32, size: u8);

    /// Ends the reservation as `CLREX` does.
    fn close_exclusive(&mut self);

    /// Whether the interpreter's data accesses are big-endian in the CPU's
    /// current state. Native code then reverses the bytes of each element.
    fn big_endian_data(&mut self) -> bool {
        self.cpu().has_big_endian_data()
    }

    /// The interrupts that are taken once the CPU does not mask them, in the
    /// positions of CPSR.I and CPSR.F. The runtime leaves native code after
    /// an instruction that unmasks one, so that the next [`step`](Self::step)
    /// takes it. The answer holds until then.
    fn pending_interrupts(&mut self) -> u32 {
        0
    }

    /// Whether unaligned accesses behave as on ARMv6 whatever the core.
    fn unaligned_fixup(&self) -> bool {
        false
    }

    /// Whether [`step`](Self::step) does something other than execute the
    /// instruction at this address.
    fn is_hooked(&self, _address: u32) -> bool {
        false
    }

    /// Whether other CPUs can access the RAM while this one runs. Native code
    /// then calls [`end_access`](Self::end_access) after a few thousand
    /// instructions, and an exclusive load with its store is one atomic
    /// operation or uses the shared monitor in the runtime.
    fn is_shared(&self) -> bool {
        false
    }

    /// Whether anything but this CPU can store to the RAM while native code
    /// runs, such as a device that transfers data on another thread. Native
    /// code then asks for [`code_changes`](Self::code_changes) when it
    /// synchronizes the instruction stream.
    fn has_foreign_stores(&self) -> bool {
        true
    }

    /// Stores the low `size` bytes of `value` if the memory at `address`
    /// holds `expected`, in one access that also ends the reservations of
    /// other CPUs. The caller has loaded `expected` there, and `address` is a
    /// multiple of `size`. Both values are what the CPU's data accesses have,
    /// so their bytes are in the order of [`Self::big_endian_data`]. Eight
    /// bytes are two words, the one at `address` in the lower half. Tells
    /// whether the store happened.
    ///
    /// Returns `None` if the interpreter has to run the exclusive store. The
    /// monitor is then open if the memory still holds `expected`. Only an
    /// environment whose memory is [shared](Self::is_shared) is asked.
    fn store_if_unchanged(
        &mut self,
        _address: u32,
        _size: u8,
        _expected: u64,
        _value: u64,
    ) -> Option<bool> {
        None
    }

    /// Native code is about to use the host addresses from
    /// [`ram_page`](Self::ram_page) until [`end_access`](Self::end_access).
    /// Tells which ones from earlier it must not use any more.
    fn begin_access(&mut self) -> StaleAddresses {
        StaleAddresses::None
    }

    /// Native code uses no host address until the next
    /// [`begin_access`](Self::begin_access). It calls this before
    /// [`step`](Self::step) as well.
    fn end_access(&mut self) {}

    /// Reads a byte of RAM for the comparison of native code with the
    /// interpreter.
    fn peek(&mut self, address: u32) -> Option<u8> {
        let offset = address % PAGE_SIZE as u32;
        let page = self.ram_page(address - offset, DataUse::LOAD)?;
        // SAFETY: `ram_page` gives the address of a whole mapped page of RAM,
        // which stays valid at least until the next call for this
        // environment. A byte has no alignment and all its values are valid.
        Some(unsafe { std::ptr::read_volatile(page.wrapping_add(offset as usize)) })
    }
}

/// Counters of a [`RegionJit`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegionStats {
    /// Regions compiled so far.
    pub compiled: u64,
    /// Entries into native code from the run loop.
    pub entries: u64,
    /// Instructions that native code completed.
    pub native_instructions: u64,
    /// Instructions the run loop interpreted outside a region.
    pub interpreted_instructions: u64,
    /// Instructions a region had the interpreter run.
    pub callouts: u64,
    /// Loads and stores of a region for which [`RegionEnv::step_access`] or
    /// [`RegionEnv::step_transfer`] reached a device or took the exception.
    pub accesses: u64,
    /// Instructions of a region that the core does not have, for which the
    /// runtime raised the exception.
    pub exceptions: u64,
    /// Instructions outside native code after which it went on at another
    /// block, because they branched, took an exception or changed the state
    /// that code depends on.
    pub links: u64,
    /// Jumps for which native code asked the runtime, because its table did
    /// not have the target.
    pub finds: u64,
    /// Instructions a region ran through the floating-point helper.
    pub helpers: u64,
    /// Instructions of a region that the runtime executed from their decoding,
    /// with [`RegionEnv::execute_system`] or on the RAM behind two pages.
    pub system: u64,
    /// Inline translations filled.
    pub fills: u64,
    /// Regions removed because their code changed.
    pub invalidated: u64,
    /// Regions removed because one of their accesses was rarely in the last page of its
    /// base register, where native code looks first.
    pub scattered: u64,
    /// Instructions of a region after which `RAX_JIT_VERIFY` found the state
    /// of the interpreter.
    pub verified_instructions: u64,
}
