//! Native regions of A32 and T32 code on AArch64 and x86-64 hosts.
//!
//! A region is a set of basic blocks that direct branches connect. The
//! caller decodes the guest instructions, [`decode`] turns each one into an
//! [`op::Op`], and [`compile`] emits host code for the whole region. Nothing
//! here refuses a region: the runtime or the interpreter runs an instruction
//! without a native form, and the region goes on after it.
//!
//! The emitted code keeps its state in [`A32NativeState`] and calls the
//! runtime through one entry, [`A32NativeState::service`], which receives
//! the number of the instruction that needs it. `rax-isa-arm` implements the
//! runtime in `aarch32::jit`.

mod copies;
mod copy_state;
pub mod decode;
mod effects;
pub mod emit;
pub mod op;
mod pairs;
pub mod scalar;
pub mod simd;
pub mod vector;
mod windows;

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "x86_64")]
mod x86_64;

#[cfg(target_arch = "aarch64")]
use aarch64 as host;
#[cfg(target_arch = "x86_64")]
use x86_64 as host;

#[cfg(test)]
mod tests;

use crate::abi::aarch32::region::A32NativeState;
use op::{Insn, Op};
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

/// Properties of the CPU that are constant within a region.
///
/// Code compiled under one configuration is only entered under the same one,
/// so [`decode`] can resolve them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionConfig {
    pub profile: Aarch32CoreProfile,
    /// SCTLR.A: unaligned word and halfword accesses fault.
    pub strict_alignment: bool,
    /// SCTLR.L4: loads to the PC do not interwork on ARMv5T to ARMv6K.
    pub legacy_load_pc: bool,
    /// Unaligned accesses behave as ARMv6 and later whatever the core, as a
    /// Linux kernel's fixup makes them appear.
    pub unaligned_fixup: bool,
    /// CPSR.E: data accesses are big-endian.
    pub big_endian: bool,
    /// The mode has no SPSR (User or System).
    pub user_or_system: bool,
    /// The mode is not User.
    pub privileged: bool,
    /// The mode is Hyp.
    pub hypervisor: bool,
    /// The mode has an SP and an LR of its own and shares the other registers
    /// with User mode. Fast interrupts have more registers, and Hyp has fewer.
    pub banks_stack: bool,
    /// The SPSR of the mode. User and System mode have none.
    pub saved_status: Option<SavedStatus>,
    /// MSR to the status byte writes only GE: the core has none of SSBS,
    /// PAN and DIT.
    pub plain_status: bool,
    /// Other CPUs store to the memory while the region runs. Native code then
    /// makes no reservation. An exclusive load runs natively only with its
    /// store, as one atomic operation.
    pub shared: bool,
    /// Code can change while the region runs without a store of its CPU,
    /// through other CPUs or devices. Synchronization of the instruction
    /// stream then calls the runtime.
    pub foreign_code_changes: bool,
    /// BXJ can enter the Jazelle state, because JMCR.JE is one. Otherwise it is
    /// a BX.
    pub jazelle: bool,
    /// Native code uses no optional instruction of the host. Tests select this
    /// to execute the code for hosts without them.
    pub baseline_host: bool,
    /// Floating-point execution.
    pub fp: FpConfig,
}

/// The bits of an SPSR that instructions can access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedStatus {
    /// Those that MRS reads. The others read as zero.
    pub readable: u32,
    /// Those that MSR can change.
    pub writable: u32,
}

/// CPSR.A, the mask of asynchronous aborts.
pub const STATUS_A: u32 = 1 << 8;
/// CPSR.I, the mask of interrupts.
pub const STATUS_I: u32 = 1 << 7;
/// CPSR.F, the mask of fast interrupts.
pub const STATUS_F: u32 = 1 << 6;

/// FPSCR fields that select how instructions execute: AHP, DN, FZ, RMode,
/// Stride, FZ16, Len and the trap enables.
pub const FPSCR_MODES: u32 = 0x07ff_9f00;

/// The floating-point configuration of a region.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FpConfig {
    /// VFP instructions execute without an access check that could fail.
    pub enabled: bool,
    /// D16-D31 exist and are accessible.
    pub double_bank: bool,
    /// Advanced SIMD instructions execute without a check that could fail.
    pub simd: bool,
    /// FPSCR bits 26:22 and 19: AHP, DN, FZ, the rounding mode and FZ16.
    pub control: u32,
    /// The FPSCR bits that a VMSR can change.
    pub writable: u32,
    /// Scalar data processing runs without trap enables and short vectors.
    pub scalar: bool,
    /// The scalar unit is a VFP11, or a VFP9-S with the same rules for
    /// subnormal numbers and default NaNs.
    pub vfp11: bool,
}

impl RegionConfig {
    /// Whether a word or halfword access must be aligned to run inline.
    pub(crate) fn inline_requires_alignment(&self) -> bool {
        self.strict_alignment || self.rotates_unaligned()
    }

    /// Whether the core rotates unaligned words (before ARMv6).
    pub(crate) fn rotates_unaligned(&self) -> bool {
        use rax_model_arm::aarch32::profile::UnalignedModel;
        self.profile.unaligned == UnalignedModel::PreV6RotateAndAlign && !self.unaligned_fixup
    }
}

/// A basic block. Only its last instruction can branch.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    /// Address of the first instruction.
    pub pc: u32,
    /// The instructions are T32.
    pub thumb: bool,
    pub insns: Vec<Insn>,
}

impl Block {
    /// Address of the instruction after the block.
    pub fn end(&self) -> u32 {
        self.insns.last().map_or(self.pc, Insn::next)
    }

    /// Whether no code follows the last instruction. A served instruction that
    /// ends the region can still fall through, if its condition fails.
    pub fn is_closed(&self) -> bool {
        self.insns.last().is_some_and(|insn| {
            insn.condition.is_none()
                && insn.op.is_control()
                && !insn.op.is_served()
                && !matches!(insn.op, Op::CompareBranch { .. })
        })
    }
}

/// A region. A block that follows its predecessor in memory should follow it
/// here, which saves a jump.
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub blocks: Vec<Block>,
}

/// How an instruction is executed by emitted code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Class {
    /// Inline host instructions. A memory access uses the runtime when the
    /// inline translation does not cover it, and floating-point arithmetic
    /// when the host would treat an operand or a result differently.
    Native,
    /// A runtime function that implements the operation.
    Helper,
    /// The interpreter, after which the region goes on.
    Callout,
    /// The interpreter, after which the region has ended.
    Exit,
}

/// One instruction the runtime can be asked to serve. The number passed to
/// [`A32NativeState::service`] is the index of this record plus the base
/// given to [`compile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceSite {
    pub pc: u32,
    pub size: u8,
    pub thumb: bool,
    /// CPSR.IT before the instruction.
    pub it: op::ItState,
    /// Instructions of the block that have not started, including this one.
    /// The budget was charged for them when the block was entered.
    pub unretired: u16,
    /// Native code cannot go on after the instruction if it did not run it
    /// itself, for example because it writes the PC. The runtime must reply
    /// with an exit or a jump then.
    pub leaves: bool,
    pub kind: ServiceKind,
}

/// What the runtime does for a [`ServiceSite`]. It retains the decoding of each
/// instruction. "Execute" below is a runtime function that has the effects of
/// this decoding on the CPU and on RAM. The interpreter runs the instruction
/// if it has others, such as a fault or an access to a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceKind {
    /// Fill the inline translation for `size` bytes and retry, or execute the
    /// instruction, for example because the bytes are in two pages.
    Access { size: u16, write: bool },
    /// Fill the inline translation for an exclusive load of `size` bytes and
    /// retry, or execute the instruction. Native code can make a reservation
    /// only while the interpreter's monitor has none.
    Reserve { size: u8 },
    /// Close the interpreter's monitor, fill the inline translation for the
    /// exclusive load of a pair and retry, or execute the instruction and
    /// leave.
    PairedLoad { size: u8 },
    /// Fill the inline translation for the exclusive store of a pair and
    /// retry, or do what the inline code does: store if the memory still has
    /// [`A32NativeState::paired_value`]. `rd` receives the result.
    PairedStore { rd: u8, access: op::Exclusive },
    /// Execute an exclusive store that no exclusive load is paired with.
    /// Native code runs it only while there is no reservation.
    UnpairedStore,
    /// Run a register-only instruction.
    Helper,
    /// Execute an [`op::Op::System`], an exclusive load that no store is
    /// paired with, CLREX while the interpreter's monitor is open, or a write
    /// to a status register whose inline code does not cover the value. It can
    /// change what the PC, the mode and the address translation are, so the
    /// runtime also finds the code to go on with.
    System,
    /// The interpreter runs the instruction.
    Callout,
}

/// Host code of a region.
#[derive(Clone, Debug)]
pub struct CompiledRegion {
    pub code: Vec<u8>,
    /// Offset of the code of each block. Every block can be entered.
    pub blocks: Vec<usize>,
    /// The budget each block needs to start, in instructions.
    pub budgets: Vec<u32>,
    /// At most two for each instruction.
    pub sites: Vec<ServiceSite>,
    /// Class of each instruction, in block order.
    pub classes: Vec<Class>,
}

/// Emits host code for `region`.
///
/// `site_base` is added to every service number, so that the numbers of all
/// regions in one cache are distinct. The code is position independent.
pub fn compile(region: &Region, config: &RegionConfig, site_base: u32) -> CompiledRegion {
    emit::compile::<host::Emitter>(region, config, site_base)
}

/// Emits the code shared by all regions: entry, exit and the service call.
/// [`A32NativeState::link_runtime`] stores its addresses.
pub fn compile_runtime() -> RuntimeCode {
    host::compile_runtime()
}

/// The shared runtime code and its entry offsets.
#[derive(Clone, Debug)]
pub struct RuntimeCode {
    pub code: Vec<u8>,
    /// `extern "C" fn(*mut A32NativeState, *const u8)`: runs a region.
    pub enter: usize,
    /// Leaves with the target PC in the exit register.
    pub exit: usize,
    /// Calls [`A32NativeState::service`] with the guest state saved.
    pub service: usize,
}

/// Whether this host can run regions.
pub fn host_supported() -> bool {
    host::supported()
}

impl A32NativeState {
    /// Installs the entry points of the shared runtime code at `base`.
    pub fn link_runtime(&mut self, base: *const u8, runtime: &RuntimeCode) {
        let address = |offset: usize| base as u64 + offset as u64;
        self.exit = address(runtime.exit);
        self.service_thunk = address(runtime.service);
    }

    /// Adds the exceptions that native code has raised since the last call to
    /// [`Self::fp_raised`]. The host still has them when native code calls
    /// [`Self::service`].
    ///
    /// The service function calls this before it does floating-point
    /// arithmetic, before it hands the state to the interpreter and before it
    /// replies with an exit.
    pub fn collect_exceptions(&mut self) {
        self.fp_raised |= host::take_exceptions();
    }

    /// Has the host forget the exceptions that arithmetic of the service
    /// function has raised. They are not those of the guest, so the function
    /// calls this before native code goes on.
    pub fn forget_exceptions() {
        host::take_exceptions();
    }
}
