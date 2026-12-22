//! Budgets, cancellation and cached exits of bounded slices.

use super::harness::{ENTRY, finish, process};
use crate::abi::DarwinAbi;
use crate::process::ExitStatus;
use crate::scheduling::RunStatus;
use crate::wait::{Wait, WaitKey};
use std::sync::atomic::{AtomicBool, Ordering};

#[test]
fn bounded_zero_cancel_resume_and_cached_exit_both_darwin_abis() {
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process(abi);
        let cancelled = AtomicBool::new(true);
        assert_eq!(p.run_slice(0, &cancelled), RunStatus::BudgetExhausted);
        assert_eq!(p.run_slice(10, &cancelled), RunStatus::Cancelled);
        assert_eq!(p.proc.threads.values().next().unwrap().cpu.pc(), ENTRY);
        cancelled.store(false, Ordering::Release);
        finish(&mut p);
        assert_eq!(
            p.run_slice(0, &cancelled),
            RunStatus::Complete(ExitStatus::Exited(37))
        );
        p.proc.exit = None;
        assert_eq!(p.run(), ExitStatus::Exited(37));
    }
}

#[test]
fn bounded_indefinite_wait_cancellation_and_posted_wake_both_darwin_abis() {
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process(abi);
        let tid = *p.proc.threads.keys().next().unwrap();
        let key = WaitKey::Address(0x1234);
        p.proc.threads.get_mut(&tid).unwrap().wait = Some(Wait::key(key, None));
        let cancelled = AtomicBool::new(false);
        assert_eq!(p.run_slice(u64::MAX, &cancelled), RunStatus::Blocked);
        assert!(p.proc.threads[&tid].wait.is_some());
        cancelled.store(true, Ordering::Release);
        assert_eq!(p.run_slice(10, &cancelled), RunStatus::Cancelled);
        assert!(p.proc.threads[&tid].wait.is_some());
        p.proc.post(key);
        cancelled.store(false, Ordering::Release);
        finish(&mut p);
    }
}
