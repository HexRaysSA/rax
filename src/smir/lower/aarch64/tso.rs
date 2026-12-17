//! Adaptive Cross-ISA Total Store Order (TSO) enforcement for x86-64 guests
//! executing natively on weakly ordered AArch64 hosts.
//!
//! x86-64 guarantees Total Store Order (loads never pass older loads, stores
//! never pass older loads or stores, and all stores are globally multi-copy
//! atomic). AArch64 permits Load-Load, Store-Store, and Load-Store reordering
//! on plain `LDR`/`STR` instructions.
//!
//! When running multi-threaded x86-64 code on an AArch64 host, RAX selects the
//! fastest sound strategy automatically ([`TsoPolicy::Auto`]):
//! 1. **Apple Silicon hardware TSO** (`kern.tso_enable` per-thread sysctl,
//!    verified via immediate readback so sandboxed/unentitled processes never
//!    silently assume TSO is active!).
//! 2. **ARMv8.3 `FEAT_LRCPC`** (`LDAPR` for guest loads, `STLR` for guest
//!    stores) — single-instruction RCpc acquire loads + release stores!
//! 3. **ARMv8.0 baseline** (`LDR + DMB ISHLD` for loads, `DMB ISHST + STR` for
//!    stores).
//! 4. **Relaxed** (zero extra overhead) — used automatically in single-threaded
//!    / deterministic mode or when explicitly requested via `--tso-policy relaxed`.

use super::Aarch64Lowerer;

/// User-configurable cross-ISA TSO enforcement policy (`--tso-policy`).
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    clap::ValueEnum,
    serde::Deserialize,
    serde::Serialize,
)]
#[serde(rename_all = "snake_case")]
pub enum TsoPolicy {
    /// Automatically pick hardware Apple TSO (if runtime-verified), else
    /// ARMv8.3 `LDAPR`/`STLR`, else ARMv8.0 `DMB ISHLD`/`DMB ISHST` when
    /// running multi-threaded; `Relaxed` when strictly single-threaded.
    #[default]
    Auto,
    /// Always enforce full x86 TSO semantics via software (`LDAPR`/`STLR` or
    /// `DMB`), even when single-threaded (useful for deterministic litmus testing).
    Strict,
    /// Disable cross-ISA TSO barriers (benchmark-only override; unsafe for
    /// lock-free multi-threaded x86-64 guests on AArch64 hosts).
    Relaxed,
}

/// Concrete codegen strategy resolved for one host worker thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResolvedTsoStrategy {
    /// Apple Silicon per-thread hardware TSO verified active on this thread.
    HardwareAppleTso,
    /// ARMv8.3 `FEAT_LRCPC`: emit `LDAPR` (or `LDR`+`DMB ISHLD` for helper/wide
    /// paths) for guest loads and `STLR` (or `DMB ISHST`+`STR`) for stores.
    SoftwareLrcpc,
    /// ARMv8.0 baseline: emit `LDR` + `DMB ISHLD` and `DMB ISHST` + `STR`.
    SoftwareDmb,
    /// No TSO barriers emitted (single-threaded / `--tso-policy relaxed`).
    #[default]
    Relaxed,
}

/// Detect whether the current AArch64 host supports ARMv8.3 `FEAT_LRCPC` (`LDAPR`).
#[inline]
pub fn host_supports_lrcpc() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("rcpc")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Attempt to enable Apple Silicon per-thread hardware TSO on the **calling
/// host thread**, returning `true` **only** after a readback confirms the
/// kernel actually activated `kern.tso_enable == 1`.
pub fn try_enable_thread_hardware_tso() -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        let mut enable: libc::c_int = 1;
        let rc = unsafe {
            libc::sysctlbyname(
                c"kern.tso_enable".as_ptr(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                (&mut enable as *mut libc::c_int).cast(),
                core::mem::size_of::<libc::c_int>(),
            )
        };
        if rc != 0 {
            return false;
        }
        // Readback verification: confirm this thread actually entered TSO mode.
        let mut current: libc::c_int = 0;
        let mut len = core::mem::size_of::<libc::c_int>();
        let rc2 = unsafe {
            libc::sysctlbyname(
                c"kern.tso_enable".as_ptr(),
                (&mut current as *mut libc::c_int).cast(),
                &mut len,
                core::ptr::null_mut(),
                0,
            )
        };
        rc2 == 0 && current == 1
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    {
        false
    }
}

/// Resolve the active TSO strategy for the calling worker thread.
pub fn resolve_tso_strategy(policy: TsoPolicy, multi_threaded: bool) -> ResolvedTsoStrategy {
    match policy {
        TsoPolicy::Relaxed => ResolvedTsoStrategy::Relaxed,
        TsoPolicy::Strict => {
            if host_supports_lrcpc() {
                ResolvedTsoStrategy::SoftwareLrcpc
            } else {
                ResolvedTsoStrategy::SoftwareDmb
            }
        }
        TsoPolicy::Auto => {
            if !multi_threaded {
                return ResolvedTsoStrategy::Relaxed;
            }
            if try_enable_thread_hardware_tso() {
                ResolvedTsoStrategy::HardwareAppleTso
            } else if host_supports_lrcpc() {
                ResolvedTsoStrategy::SoftwareLrcpc
            } else {
                ResolvedTsoStrategy::SoftwareDmb
            }
        }
    }
}

/// ARM64 `DMB ISHLD` (Inner Shareable Load-Load / Load-Store barrier).
pub const A64_DMB_ISHLD: u32 = 0xd503_39bf;
/// ARM64 `DMB ISHST` (Inner Shareable Store-Store barrier).
pub const A64_DMB_ISHST: u32 = 0xd503_3abf;
/// ARM64 `DMB ISH` (Inner Shareable full barrier, enforces Load-Store + Store-Store).
pub const A64_DMB_ISH: u32 = 0xd503_3bbf;

impl Aarch64Lowerer {
    /// Configure cross-ISA TSO enforcement strategy for x86-64 guest lowering.
    pub fn set_tso_strategy(&mut self, strategy: ResolvedTsoStrategy) {
        self.tso_strategy = strategy;
    }

    /// Current cross-ISA TSO enforcement strategy.
    #[inline]
    pub fn tso_strategy(&self) -> ResolvedTsoStrategy {
        self.tso_strategy
    }

    /// Encode ARMv8.3 `LDAPR{B,H,}` (`size` = 0..=3 for 1/2/4/8 bytes):
    /// `size[31:30] | 111000 | 101 | 11111 | 1100 | 00 | Rn[9:5] | Rt[4:0]`.
    #[inline]
    pub(crate) fn emit_ldapr(&mut self, rt: u8, rn: u8, size: u32) {
        let word = ((size & 3) << 30)
            | 0x38bf_c000
            | ((u32::from(rn) & 0x1f) << 5)
            | (u32::from(rt) & 0x1f);
        self.emit(word);
    }

    /// Emit the post-load TSO ordering barrier (when software TSO is active on
    /// a regular load path that could not be fused into `LDAPR`).
    #[inline]
    pub(crate) fn emit_tso_after_load(&mut self) {
        if matches!(
            self.tso_strategy,
            ResolvedTsoStrategy::SoftwareLrcpc | ResolvedTsoStrategy::SoftwareDmb
        ) {
            // Prevents later loads AND later stores from passing this load
            // (x86 TSO forbids both Load->Load and Load->Store reordering).
            self.emit(A64_DMB_ISHLD);
        }
    }

    /// Emit the pre-store TSO ordering barrier (prevents prior loads and prior
    /// stores from passing this store).
    #[inline]
    pub(crate) fn emit_tso_before_store(&mut self) {
        if matches!(
            self.tso_strategy,
            ResolvedTsoStrategy::SoftwareLrcpc | ResolvedTsoStrategy::SoftwareDmb
        ) {
            // Note: DMB ISHST orders Store->Store only; x86 TSO also forbids
            // Load->Store reordering (already covered by DMB ISHLD after loads,
            // so emitting DMB ISHST before stores completes the TSO matrix:
            // L->L (ISHLD), L->S (ISHLD), S->S (ISHST), while S->L remains
            // relaxed just like x86 hardware!).
            self.emit(A64_DMB_ISHST);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smir::lower::SmirLowerer;

    #[test]
    fn tso_strategy_resolution_respects_policy_and_thread_mode() {
        assert_eq!(
            resolve_tso_strategy(TsoPolicy::Relaxed, true),
            ResolvedTsoStrategy::Relaxed
        );
        assert_eq!(
            resolve_tso_strategy(TsoPolicy::Auto, false),
            ResolvedTsoStrategy::Relaxed
        );
        let strict = resolve_tso_strategy(TsoPolicy::Strict, false);
        assert!(matches!(
            strict,
            ResolvedTsoStrategy::SoftwareLrcpc | ResolvedTsoStrategy::SoftwareDmb
        ));
    }

    #[test]
    fn ldapr_encodings_match_armv8_3_specification() {
        let mut lowerer = Aarch64Lowerer::new();
        lowerer.emit_ldapr(0, 1, 0); // ldaprb w0, [x1] -> 0x38bfc020
        lowerer.emit_ldapr(0, 1, 1); // ldaprh w0, [x1] -> 0x78bfc020
        lowerer.emit_ldapr(0, 1, 2); // ldapr  w0, [x1] -> 0xb8bfc020
        lowerer.emit_ldapr(0, 1, 3); // ldapr  x0, [x1] -> 0xf8bfc020
        let code = lowerer.finalize().unwrap();
        let words: Vec<u32> = code
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            words,
            vec![0x38bf_c020, 0x78bf_c020, 0xb8bf_c020, 0xf8bf_c020]
        );
    }
}
