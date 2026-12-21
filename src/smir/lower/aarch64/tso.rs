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

pub use rax_smir::lower::aarch64::tso::*;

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
