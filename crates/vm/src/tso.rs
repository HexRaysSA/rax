//! Total store order for x86 guests on AArch64 hosts.
//!
//! [`rax_memory::ordering`] selects how a host thread keeps guest accesses in
//! order: hardware support of Apple Silicon if macOS grants it, `LDAPR` and
//! `STLR` with `FEAT_LRCPC`, or barriers. This module names the result as the
//! AArch64 lowerer does.

use rax_config::kinds::TsoPolicy;
use rax_memory::ordering::{HostOrdering, resolve};
use rax_smir::lower::aarch64::ResolvedTsoStrategy;

pub use rax_memory::ordering::{host_supports_lrcpc, try_enable_thread_hardware_tso};

/// Resolve the active TSO strategy for the calling worker thread.
pub fn resolve_tso_strategy(policy: TsoPolicy, multi_threaded: bool) -> ResolvedTsoStrategy {
    match resolve(policy, multi_threaded) {
        HostOrdering::Relaxed => ResolvedTsoStrategy::Relaxed,
        HostOrdering::HardwareTso => ResolvedTsoStrategy::HardwareAppleTso,
        HostOrdering::AcquireRelease => ResolvedTsoStrategy::SoftwareLrcpc,
        HostOrdering::Barriers => ResolvedTsoStrategy::SoftwareDmb,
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
