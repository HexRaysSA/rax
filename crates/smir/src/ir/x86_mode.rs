//! Execution mode of lifted x86 code.

/// Architectural execution mode for x86 instruction lifting.
///
/// The host lowerer checks source instruction bytes against this mode, so the
/// type stays available without the x86-64 lifter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum X86LiftMode {
    /// 64-bit long mode (`CS.L = 1`).
    #[default]
    Mode64,
    /// 32-bit compatibility or protected mode (`CR0.PE = 1`, `!CS.L`,
    /// `CS.DB = 1`, `!RFLAGS.VM`).
    Mode32,
    /// 16-bit real mode (`CR0.PE = 0`, `!CS.L`) or 16-bit protected mode
    /// (`CR0.PE = 1`, `!CS.L`, `!CS.DB`, `!RFLAGS.VM`).
    Mode16,
}
