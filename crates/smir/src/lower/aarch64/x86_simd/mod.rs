//! Vector, floating-point, MMX and x87 instructions of x86-64 guest regions.
//!
//! The region emitter passes each guest instruction that contains a vector
//! operation to [`Aarch64Lowerer::lower_x86_vector_instruction`]. This module
//! lowers all operations of the instruction, also the scalar ones.
//!
//! # Register model
//!
//! | Register | Contents |
//! |---|---|
//! | X0..X15 | RAX..R15 |
//! | X16, X17, X30 | scratch within one step |
//! | X19..X22, X29 | scratch of the instruction |
//! | X23 | AF in bit 4 |
//! | X24 | a byte whose even parity is PF |
//! | X25, X26 | fast TLB for reads and for writes |
//! | X28 | [`Aarch64GuestRegs`](crate::abi::aarch64::Aarch64GuestRegs) |
//! | V0..V15 | XMM0..XMM15 |
//! | V16..V31 | scratch of the instruction, and [`kept`] values between instructions |
//! | NZCV | SF, ZF, CF and OF, where C equals CF |
//!
//! A 512-bit guest register is four 128-bit pieces. Bits 127:0 of XMM0..XMM15
//! are in host V0..V15. All other pieces, the opmask registers, MMX and x87
//! state are in the [`X86A64ExtState`] behind `Aarch64GuestRegs`, and native
//! code writes them back at the end of the instruction that changes them. No
//! sequence changes the flags unless the instruction defines guest flags.
//!
//! # How an instruction is lowered
//!
//! [`build`] executes the operations symbolically and creates a dataflow
//! [`graph`]. [`select`] chooses instructions for lane permutations, [`emit`]
//! assigns registers and emits the code. Everything that can leave the
//! instruction precedes the first write to guest state.
//!
//! If an operation has no inline sequence, the whole instruction calls the
//! [`X86A64OpHelper`], which executes it with the semantics of the SMIR
//! interpreter on the published register state. Inline code uses the same call
//! for rare operands that it does not handle. If the helper cannot complete the
//! instruction, for example because of a page fault, control leaves the
//! instruction through an [`X86VectorExit`]. The architectural state is then
//! that of the start of the instruction, and the direct interpreter can repeat
//! it.
//!
//! [`X86A64ExtState`]: crate::abi::aarch64::x86_guest::X86A64ExtState
//! [`X86A64OpHelper`]: crate::abi::aarch64::x86_guest::X86A64OpHelper

mod build;
mod classify;
mod emit;
mod encoding;
mod graph;
mod helper;
mod kept;
mod memory;
#[cfg(all(test, feature = "guest-x86_64"))]
mod regions;
mod select;
#[cfg(any(test, feature = "test-instrumentation"))]
mod standalone;
mod x87;
mod zero;

use crate::abi::aarch64::x86_guest::X86A64HelperOp;
use crate::ir::flags::FlagSet;
use crate::ir::ops::{OpKind, SmirOp};
use crate::lower::LowerError;

use super::Aarch64Lowerer;
use build::Builder;
pub use classify::is_x86_vector_op;
pub(super) use helper::vectors_written;
use helper::{DeferredHelper, Thunk};
pub(super) use kept::{KeptLoads, KeptUse, KeptValues, LoopValues};
use memory::DeferredAccess;
pub(super) use zero::ZeroParts;

/// Scratch registers of one step. `TMP2` is the link register, so it does not
/// survive a helper call.
const EXT: u8 = 16;
const TMP: u8 = 17;
const TMP2: u8 = 30;
/// Fast TLB pointers.
const READ_TLB: u8 = 25;
const WRITE_TLB: u8 = 26;
/// Homes of the auxiliary carry and the parity flag.
const AF_HOME: u8 = 23;
const PF_HOME: u8 = 24;
/// Scratch registers for scalar values.
const SCALAR_HOMES: [u8; 5] = [19, 20, 21, 22, 29];

/// Number of instructions that lowered to inline code and to helper calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct X86SimdStats {
    pub inline: usize,
    pub helper: usize,
}

/// A translation that code in front of the instruction has looked up for its memory
/// operand. The operand has the alignment that the instruction needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Pin {
    /// Offset in the state of the distance from guest to host addresses, plus the
    /// parts of the address below.
    pub(super) slot: usize,
    /// The value there contains the base register of the operand.
    pub(super) has_base: bool,
    /// The value there contains this part of the displacement.
    pub(super) displacement: i64,
}

/// What the region emitter provides for one vector instruction.
#[derive(Clone, Debug, Default)]
pub(super) struct X86VectorSite {
    /// Flags that later code reads. The others may become unspecified if the
    /// instruction defines flags.
    pub(super) live_flags: FlagSet,
    /// What is zero in front of the instruction.
    pub(super) zero: ZeroParts,
    /// What V16 to V31 hold in front of the instruction.
    pub(super) kept: KeptValues,
    /// The translation for the memory operand, if there is one.
    pub(super) pin: Option<Pin>,
    /// Identifies the instruction in [`X86VectorExit::id`].
    pub(super) id: u64,
}

/// A `CBZ` or `CBNZ` instruction with an empty offset field that leaves the
/// instruction before it has changed architectural state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct X86VectorExit {
    /// Offset of the branch in the code buffer.
    pub(super) site: usize,
    /// [`X86VectorSite::id`] of the instruction.
    pub(super) id: u64,
}

/// Properties of the code that was emitted for one instruction.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct X86VectorCode {
    /// What is zero after the instruction, on every path through it.
    pub(super) zero: ZeroParts,
    /// What V16 to V31 hold after the instruction.
    pub(super) kept: KeptValues,
    /// What the interpreter's path around the instruction has to load, so that
    /// `kept` applies to it too.
    pub(super) kept_loads: KeptLoads,
    pub(super) kept_use: KeptUse,
    /// Common operands need a helper call.
    pub(super) uses_helper: bool,
    /// [`Aarch64Lowerer::emit_x86_vector_tail`] can emit further exits.
    pub(super) has_cold_code: bool,
}

/// Configuration and state of the vector lowering.
#[derive(Default)]
pub(super) struct X86SimdState {
    settings: Settings,
    helper_only: bool,
    /// The instruction that is being lowered.
    insn: Instruction,

    helper_ops: Vec<Box<X86A64HelperOp>>,
    thunk_calls: Vec<(usize, Thunk)>,
    exits: Vec<X86VectorExit>,
    deferred_accesses: Vec<DeferredAccess>,
    deferred_helpers: Vec<DeferredHelper>,
    /// Literal loads with an empty offset field and their values.
    literals: Vec<(usize, [u8; 16])>,
    stats: X86SimdStats,
}

/// Lowering state of one instruction.
#[derive(Default)]
struct Instruction {
    id: u64,
    /// See [`X86VectorSite::pin`].
    pin: Option<Pin>,
    /// What V16 to V31 hold in front of the instruction and at the current
    /// position, and a bit mask of the V registers written since the former.
    kept_before: KeptValues,
    kept: KeptValues,
    written: u32,
    kept_use: KeptUse,
    /// Compare-and-branch sites that lead to the helper.
    helper_branches: Vec<usize>,
    /// Indices of the deferred accesses that can lead to the helper.
    helper_accesses: Vec<usize>,
    /// The same after floating-point operations, with the register that holds
    /// the previous FPSR.
    restart_branches: Vec<(usize, u8)>,
}

impl Instruction {
    /// Code of the instruction writes a V register.
    fn write_vector(&mut self, register: u8) {
        self.kept.forget_register(register);
        self.written |= 1 << register;
    }

    /// What a path from the start of the instruction to its end has to load.
    fn kept_loads(&self) -> KeptLoads {
        self.kept.missing_after(&self.kept_before, self.written)
    }
}

/// Properties of the host and of the guest state in which the code runs.
#[derive(Clone, Copy, Debug, Default)]
struct Settings {
    features: HostFeatures,
    /// MXCSR can unmask an exception.
    exact_fp: bool,
    /// Linear addresses have 32 bits.
    mode32: bool,
    /// CR0.EM and CR0.TS are clear, so x87 instructions do not check them.
    x87_enabled: bool,
}

/// Optional host instructions that the sequences use.
#[derive(Clone, Copy, Debug)]
struct HostFeatures {
    /// x86 floating-point behavior.
    afp: bool,
    /// `AXFLAG`.
    flagm2: bool,
    aes: bool,
    pmull: bool,
    sha2: bool,
    sha512: bool,
    dotprod: bool,
    i8mm: bool,
    frintts: bool,
    /// Half-precision arithmetic.
    fp16: bool,
}

impl Default for HostFeatures {
    fn default() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::is_aarch64_feature_detected;
            Self {
                afp: host_has_afp(),
                // FEAT_AFP is part of Armv8.7 and FEAT_FlagM2 of Armv8.5. The
                // detection macro has no stable name for the latter.
                flagm2: host_has_afp(),
                aes: is_aarch64_feature_detected!("aes"),
                pmull: is_aarch64_feature_detected!("pmull"),
                sha2: is_aarch64_feature_detected!("sha2"),
                sha512: is_aarch64_feature_detected!("sha3"),
                dotprod: is_aarch64_feature_detected!("dotprod"),
                i8mm: is_aarch64_feature_detected!("i8mm"),
                frintts: is_aarch64_feature_detected!("frintts"),
                fp16: is_aarch64_feature_detected!("fp16"),
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Self {
                afp: false,
                flagm2: false,
                aes: false,
                pmull: false,
                sha2: false,
                sha512: false,
                dotprod: false,
                i8mm: false,
                frintts: false,
                fp16: false,
            }
        }
    }
}

/// Whether the host has FEAT_AFP, the x86 floating-point behavior selected by
/// `FPCR.AH` and `FPCR.FIZ`.
///
/// `is_aarch64_feature_detected!` has no stable name for the feature. FPCR.AH is
/// writable at EL0 on hosts that have the feature and reads as zero on others.
pub fn host_has_afp() -> bool {
    #[cfg(any(test, feature = "test-instrumentation"))]
    if HIDES_AFP.get() {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    {
        detect_afp()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

#[cfg(target_arch = "aarch64")]
fn detect_afp() -> bool {
    use std::sync::OnceLock;
    static AFP: OnceLock<bool> = OnceLock::new();
    *AFP.get_or_init(|| {
        let result: u64;
        // SAFETY: the sequence restores FPCR before it ends and performs no
        // floating-point operation while the probe value is active. FPCR.AH is
        // RES0 without FEAT_AFP, where the write has no effect.
        unsafe {
            core::arch::asm!(
                "mrs {saved}, fpcr",
                "orr {probe}, {saved}, #2",
                "msr fpcr, {probe}",
                "mrs {probe}, fpcr",
                "msr fpcr, {saved}",
                saved = out(reg) _,
                probe = out(reg) result,
                options(nomem, nostack, preserves_flags),
            );
        }
        result & 2 != 0
    })
}

#[cfg(any(test, feature = "test-instrumentation"))]
thread_local! {
    /// Whether [`host_has_afp`] denies the feature on this thread.
    static HIDES_AFP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Call `run` on this thread as if the host had neither FEAT_AFP nor FEAT_FlagM2.
/// Code that has been lowered before must not run in the meantime, because it
/// needs another FPCR.
#[cfg(any(test, feature = "test-instrumentation"))]
pub fn without_afp_for_test<T>(run: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            HIDES_AFP.set(self.0);
        }
    }
    let _restore = Restore(HIDES_AFP.replace(true));
    run()
}

/// Whether the instruction replaces the exception masks.
fn loads_mxcsr(ops: &[SmirOp]) -> bool {
    ops.iter()
        .any(|op| matches!(op.kind, OpKind::X86LoadMxcsr { .. }))
}

/// Lengths of the lists that an instruction appends to.
struct Mark {
    code: usize,
    helper_ops: usize,
    thunk_calls: usize,
    exits: usize,
    deferred_accesses: usize,
    deferred_helpers: usize,
    literals: usize,
}

impl Aarch64Lowerer {
    /// Send all floating-point arithmetic to the helper. Regions that run with
    /// an unmasked SIMD floating-point exception need this, because only the
    /// helper detects the exception before it writes a result.
    pub fn set_x86_exact_fp(&mut self, exact: bool) {
        self.x86_simd.settings.exact_fp = exact;
    }

    /// Truncate linear addresses to 32 bits, as outside 64-bit mode.
    pub fn set_x86_vector_mode32(&mut self, mode32: bool) {
        self.x86_simd.settings.mode32 = mode32;
    }

    /// Omit the checks of CR0.EM and CR0.TS in front of x87 instructions and
    /// accesses to MXCSR, because the code runs only while both are clear.
    /// `FWAIT` still checks CR0.TS.
    pub fn set_x86_x87_enabled(&mut self, enabled: bool) {
        self.x86_simd.settings.x87_enabled = enabled;
    }

    /// Send every instruction to the helper.
    #[cfg(any(test, feature = "test-instrumentation"))]
    pub fn set_x86_helper_only_for_test(&mut self, enable: bool) {
        self.x86_simd.helper_only = enable;
    }

    /// Lower as if the host had neither FEAT_AFP nor FEAT_FlagM2.
    #[cfg(any(test, feature = "test-instrumentation"))]
    pub fn disable_x86_afp_for_test(&mut self) {
        self.x86_simd.settings.features.afp = false;
        self.x86_simd.settings.features.flagm2 = false;
    }

    /// Instruction descriptors that the emitted code points to. The caller must
    /// keep them alive for as long as the code can run.
    pub fn take_x86_helper_ops(&mut self) -> Vec<Box<X86A64HelperOp>> {
        std::mem::take(&mut self.x86_simd.helper_ops)
    }

    /// Instructions lowered so far.
    pub fn x86_simd_stats(&self) -> X86SimdStats {
        self.x86_simd.stats
    }

    /// Lower all operations of a guest instruction that contains at least one
    /// operation that [`is_x86_vector_op`] accepts and that does not transfer
    /// control.
    ///
    /// The caller must use the entry trampoline that transfers V registers, set
    /// FPCR from MXCSR with
    /// [`mxcsr_to_fpcr`](crate::abi::aarch64::x86_guest::mxcsr_to_fpcr) and
    /// [`host_has_afp`], and set all helper pointers of the extension state. The
    /// guest flags must be in their homes if the instruction reads them or
    /// defines only some of them, and they are in their homes afterwards.
    ///
    /// After an error the code buffer is as it was before the call.
    pub(super) fn lower_x86_vector_instruction(
        &mut self,
        ops: &[SmirOp],
        site: X86VectorSite,
    ) -> Result<X86VectorCode, LowerError> {
        let mark = self.x86_mark();
        self.x86_simd.insn = Instruction {
            id: site.id,
            pin: site.pin,
            kept_before: site.kept.clone(),
            kept: site.kept,
            ..Instruction::default()
        };
        let inline = if self.x86_simd.helper_only {
            None
        } else {
            self.lower_x86_inline(ops, site.live_flags, site.zero).ok()
        };
        let mut zero = inline.unwrap_or(site.zero);
        if inline.is_some() {
            self.x86_simd.stats.inline += 1;
        } else {
            self.x86_reset(&mark);
            let state = &self.x86_simd;
            if !state.helper_only && !state.settings.exact_fp && loads_mxcsr(ops) {
                // Only the inline sequence leaves the region if the new value
                // unmasks an exception.
                return Err(LowerError::UnsupportedOp {
                    op: "x86 MXCSR load without an inline sequence".to_string(),
                });
            }
            if let Err(error) = self.lower_x86_by_helper(ops) {
                self.x86_reset(&mark);
                return Err(error);
            }
            let written = vectors_written(ops);
            zero.forget(written);
            self.x86_simd.insn.kept.forget_vectors(written);
            self.x86_simd.stats.helper += 1;
        }
        let state = &mut self.x86_simd;
        Ok(X86VectorCode {
            zero,
            kept_loads: state.insn.kept_loads(),
            kept: std::mem::take(&mut state.insn.kept),
            kept_use: std::mem::take(&mut state.insn.kept_use),
            uses_helper: inline.is_none(),
            has_cold_code: state.deferred_accesses.len() != mark.deferred_accesses
                || state.deferred_helpers.len() != mark.deferred_helpers,
        })
    }

    /// Returns the parts of vector registers that are zero after the
    /// instruction.
    fn lower_x86_inline(
        &mut self,
        ops: &[SmirOp],
        live_flags: FlagSet,
        zero: ZeroParts,
    ) -> Result<ZeroParts, LowerError> {
        let mut builder = Builder::new(self.x86_simd.settings, live_flags, zero);
        builder.pin = self.x86_simd.insn.pin;
        let program = builder.build(ops).map_err(|_| LowerError::UnsupportedOp {
            op: "x86 vector instruction without an inline sequence".to_string(),
        })?;
        self.emit_x86_program(&program)?;
        self.finish_helper_branches(ops);
        Ok(program.zero)
    }

    fn x86_mark(&self) -> Mark {
        let state = &self.x86_simd;
        Mark {
            code: self.code.position(),
            helper_ops: state.helper_ops.len(),
            thunk_calls: state.thunk_calls.len(),
            exits: state.exits.len(),
            deferred_accesses: state.deferred_accesses.len(),
            deferred_helpers: state.deferred_helpers.len(),
            literals: state.literals.len(),
        }
    }

    /// Retract everything since `mark`.
    fn x86_reset(&mut self, mark: &Mark) {
        self.code.truncate(mark.code);
        let state = &mut self.x86_simd;
        state.insn.helper_branches.clear();
        state.insn.helper_accesses.clear();
        state.insn.restart_branches.clear();
        state.insn.kept.clone_from(&state.insn.kept_before);
        state.insn.written = 0;
        state.insn.kept_use = KeptUse::default();
        state.helper_ops.truncate(mark.helper_ops);
        state.thunk_calls.truncate(mark.thunk_calls);
        state.exits.truncate(mark.exits);
        state.deferred_accesses.truncate(mark.deferred_accesses);
        state.deferred_helpers.truncate(mark.deferred_helpers);
        state.literals.truncate(mark.literals);
    }

    /// The branches that leave instructions, in no particular order. The caller
    /// has to complete them. The result contains the exits since the last call.
    pub(super) fn take_x86_vector_exits(&mut self) -> Vec<X86VectorExit> {
        std::mem::take(&mut self.x86_simd.exits)
    }
}
