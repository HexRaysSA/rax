//! Native execution of A32 and T32 code.
//!
//! [`RegionJit`] compiles regions of basic blocks with
//! `rax_smir::lower::cross::arm::aarch32::region`, chains them through a jump
//! cache and serves what the emitted code cannot do itself. User-mode CPUs
//! and machines share it. An embedding describes itself with [`RegionEnv`]:
//! how one instruction runs in the interpreter, where guest RAM is and how
//! instructions are counted.
//!
//! The interpreter owns every effect outside the CPU and its RAM. An
//! instruction with such an effect runs through [`RegionEnv::step`] at its
//! exact place in the instruction stream, with the architectural state written
//! back, and the region goes on after it. The instructions of the system level
//! and the accesses to RAM that emitted code does not do have no such effect.
//! They run through [`RegionEnv::execute_system`], and native code goes on
//! after them wherever they lead, for example in the handler of a supervisor
//! call.

use super::cpu::Armv7Cpu;
use rax_model_arm::decoder::DecodedInsn;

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
mod discover;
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
mod tests;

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

    /// Executes the instruction at the PC, whose decoding is `insn`, with
    /// [`system::execute`]. The instruction changes only the CPU and
    /// [RAM](Self::is_ram), and it is accounted for like a native one, in
    /// [`retire`](Self::retire).
    ///
    /// Returns `false` if [`step_decoded`](Self::step_decoded) has to run it.
    /// The registers are then those from before the call.
    fn execute_system(&mut self, _insn: &DecodedInsn) -> bool {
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

    /// The host address of the RAM behind a guest page, if the current mode
    /// may access all of it with no other effect. A page with compiled code
    /// must not be offered for writing. The query has no architectural
    /// effect, and the address stays valid until the next
    /// [`RegionJit::flush_data`], [`RegionJit::flush_translations`] or
    /// translation change, or until [`begin_access`](Self::begin_access)
    /// says otherwise.
    ///
    /// Like [`code_identity`](Self::code_identity) and
    /// [`loads_code`](Self::loads_code), it does no floating-point
    /// arithmetic, whose exceptions the guest would find in its FPSCR.
    fn ram_page(&mut self, page: u32, write: bool) -> Option<*mut u8>;

    /// Whether the current mode may access all of a guest page and nothing but
    /// RAM is behind it, so that no device has to see the access at its time.
    /// Unlike [`ram_page`](Self::ram_page), it accepts stores that others need
    /// a report of, such as those to compiled code or to memory that other CPUs
    /// reserve. [`execute_system`](Self::execute_system) makes these reports.
    fn is_ram(&mut self, page: u32, write: bool) -> bool {
        self.ram_page(page, write).is_some()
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
    /// is after at most 65,536 instructions, or 4096 if the RAM is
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
        let page = self.ram_page(address - offset, false)?;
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
    /// Callouts and system instructions after which native code went on at
    /// another block, because the instruction branched or changed the state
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
    /// Instructions of a region after which `RAX_JIT_VERIFY` found the state
    /// of the interpreter.
    pub verified_instructions: u64,
}
