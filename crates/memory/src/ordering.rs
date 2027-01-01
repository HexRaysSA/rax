//! Total store order for guest accesses on hosts with a weaker memory model.
//!
//! An x86 CPU never reorders loads with other loads, stores with other stores,
//! or a load with a later store. An AArch64 host may do all three for plain
//! accesses. That matters only while CPUs of the same guest run on several host
//! threads or processes, so every thread that runs a CPU states whether that is
//! the case, and the CPU asks for the resulting [`HostOrdering`] when it starts
//! to run.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use rax_core::extensions::aarch64::{self as extensions, Extensions};
use rax_core::guest::TsoPolicy;

/// How the calling host thread keeps the accesses of a guest CPU in total store
/// order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HostOrdering {
    /// Nothing depends on the order.
    #[default]
    Relaxed,
    /// The host CPU runs this thread in total store order.
    HardwareTso,
    /// Loads have to acquire (`LDAPR`) and stores to release (`STLR`).
    AcquireRelease,
    /// Barriers have to follow loads and to precede stores.
    Barriers,
}

impl HostOrdering {
    /// Whether software has to order plain accesses.
    pub fn is_software(self) -> bool {
        matches!(self, Self::AcquireRelease | Self::Barriers)
    }
}

/// What the owner of a host thread has declared for the CPUs that it runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Declaration {
    /// The environment decides without a policy.
    policy: Option<TsoPolicy>,
    concurrent: bool,
}

thread_local! {
    static DECLARED: Cell<Declaration> = const {
        Cell::new(Declaration {
            policy: None,
            concurrent: false,
        })
    };
    /// Result for the last declaration, with its value of `concurrent`.
    static RESOLVED: Cell<Option<(TsoPolicy, bool, HostOrdering)>> = const { Cell::new(None) };
}

/// The guest has CPUs in more than one host process.
static SHARED_WITH_PROCESSES: AtomicBool = AtomicBool::new(false);

/// Restores the previous declaration of the thread.
#[must_use = "the declaration ends with the scope"]
#[derive(Debug)]
pub struct OrderingScope {
    previous: Declaration,
}

impl Drop for OrderingScope {
    fn drop(&mut self) {
        DECLARED.set(self.previous);
    }
}

/// Declare that the calling thread runs guest CPUs until the scope ends.
/// `concurrent` states that other threads run CPUs of the same guest. Without a
/// `policy`, the environment variable `RAX_TSO_POLICY` selects one.
pub fn run_guest(policy: Option<TsoPolicy>, concurrent: bool) -> OrderingScope {
    OrderingScope {
        previous: DECLARED.replace(Declaration { policy, concurrent }),
    }
}

/// Declare that the guest continues in several host processes, which can share
/// memory. This holds for all threads until the process ends.
pub fn share_with_processes() {
    SHARED_WITH_PROCESSES.store(true, Ordering::Relaxed);
}

/// Whether other threads or processes run CPUs of the guest that the calling
/// thread runs.
pub fn is_concurrent() -> bool {
    DECLARED.get().concurrent || SHARED_WITH_PROCESSES.load(Ordering::Relaxed)
}

/// The ordering that a guest CPU needs on the calling thread.
pub fn current() -> HostOrdering {
    let policy = DECLARED.get().policy.unwrap_or_else(environment_policy);
    let concurrent = is_concurrent();
    if !cfg!(target_arch = "aarch64") {
        // An x86-64 host runs every thread in total store order.
        return match policy {
            TsoPolicy::Relaxed => HostOrdering::Relaxed,
            TsoPolicy::Auto if !concurrent => HostOrdering::Relaxed,
            TsoPolicy::Auto | TsoPolicy::Strict => HostOrdering::HardwareTso,
        };
    }
    match RESOLVED.get() {
        Some((known, same, ordering)) if known == policy && same == concurrent => ordering,
        _ => {
            let ordering = resolve(policy, concurrent);
            RESOLVED.set(Some((policy, concurrent, ordering)));
            ordering
        }
    }
}

/// Policy in `RAX_TSO_POLICY`, which `rax-user --tso-policy` sets.
fn environment_policy() -> TsoPolicy {
    static POLICY: OnceLock<TsoPolicy> = OnceLock::new();
    *POLICY.get_or_init(|| parse_policy(std::env::var("RAX_TSO_POLICY").ok().as_deref()))
}

fn parse_policy(value: Option<&str>) -> TsoPolicy {
    match value {
        Some("strict") => TsoPolicy::Strict,
        Some("relaxed") => TsoPolicy::Relaxed,
        _ => TsoPolicy::Auto,
    }
}

/// Select the ordering for the calling thread, and enable total store order in
/// hardware if the policy permits that.
pub fn resolve(policy: TsoPolicy, concurrent: bool) -> HostOrdering {
    match policy {
        TsoPolicy::Relaxed => HostOrdering::Relaxed,
        TsoPolicy::Auto if !concurrent => HostOrdering::Relaxed,
        TsoPolicy::Auto if try_enable_thread_hardware_tso() => HostOrdering::HardwareTso,
        TsoPolicy::Auto | TsoPolicy::Strict if host_supports_lrcpc() => {
            HostOrdering::AcquireRelease
        }
        TsoPolicy::Auto | TsoPolicy::Strict => HostOrdering::Barriers,
    }
}

/// Whether native code can use `FEAT_LRCPC`, the acquiring loads that let an
/// earlier release to another address complete later, as x86 does.
pub fn host_supports_lrcpc() -> bool {
    extensions::host().contains(Extensions::RCPC)
}

/// Ask macOS to run the calling thread in total store order. Reads the setting
/// back, because a process may lack the permission to change it.
pub fn try_enable_thread_hardware_tso() -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        let mut enable: libc::c_int = 1;
        // SAFETY: the name is a C string, and the new value and its size
        // describe `enable`, which the kernel only reads.
        let status = unsafe {
            libc::sysctlbyname(
                c"kern.tso_enable".as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                (&raw mut enable).cast(),
                size_of::<libc::c_int>(),
            )
        };
        if status != 0 {
            return false;
        }
        let mut current: libc::c_int = 0;
        let mut length = size_of::<libc::c_int>();
        // SAFETY: the name is a C string. `current` has `length` bytes for the
        // value, and there is no new value.
        let status = unsafe {
            libc::sysctlbyname(
                c"kern.tso_enable".as_ptr(),
                (&raw mut current).cast(),
                &raw mut length,
                std::ptr::null_mut(),
                0,
            )
        };
        status == 0 && current == 1
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_policy_selects_the_ordering() {
        assert_eq!(
            resolve(TsoPolicy::Relaxed, true),
            HostOrdering::Relaxed,
            "relaxed"
        );
        assert_eq!(resolve(TsoPolicy::Auto, false), HostOrdering::Relaxed);
        assert_ne!(resolve(TsoPolicy::Auto, true), HostOrdering::Relaxed);
        for concurrent in [false, true] {
            assert!(resolve(TsoPolicy::Strict, concurrent).is_software());
        }
    }

    #[test]
    fn the_environment_names_a_policy() {
        assert_eq!(parse_policy(None), TsoPolicy::Auto);
        assert_eq!(parse_policy(Some("auto")), TsoPolicy::Auto);
        assert_eq!(parse_policy(Some("strict")), TsoPolicy::Strict);
        assert_eq!(parse_policy(Some("relaxed")), TsoPolicy::Relaxed);
    }

    #[test]
    fn a_scope_restores_the_previous_declaration() {
        let expected = |ordered: bool| {
            let is_ordered = if cfg!(target_arch = "aarch64") {
                current().is_software()
            } else {
                current() == HostOrdering::HardwareTso
            };
            assert_eq!(is_ordered, ordered);
        };
        let _outer = run_guest(Some(TsoPolicy::Relaxed), true);
        expected(false);
        {
            let _inner = run_guest(Some(TsoPolicy::Strict), false);
            expected(true);
            std::thread::spawn(|| {
                let _own = run_guest(Some(TsoPolicy::Auto), false);
                assert_eq!(current(), HostOrdering::Relaxed);
            })
            .join()
            .expect("thread without a guest");
        }
        expected(false);
    }
}
