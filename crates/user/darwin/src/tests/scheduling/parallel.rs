//! Threads that run on their own host threads.

use super::exclusive::{DATA, OTHER, Peer, add_peer, process, write_words};
use super::harness::ENTRY;
use crate::parallel::{ParallelOutcome, run_parallel};
use crate::process::ExitStatus;
use crate::scheduling::RunStatus;
use rax_core::sync::kick_bits;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// The slice of a thread that computes. It takes much longer than the test may.
const LONG_SLICE: u64 = 1 << 36;

/// The requests of a parallel run can remain in a CPU when that run is over.
#[test]
fn cooperative_slices_ignore_requests_of_an_ended_parallel_run() {
    let mut process = process();
    process.proc.config.slice_insns = LONG_SLICE;
    let thread = process.proc.threads.values().next().unwrap();
    let kick = thread.cpu.kick();
    kick.raise(kick_bits::STOP | kick_bits::QUIESCE);
    assert_eq!(
        process.run_slice(10, &AtomicBool::new(false)),
        RunStatus::Complete(ExitStatus::Exited(0))
    );
}

#[test]
fn a_system_call_ends_the_slice_of_a_computing_thread() {
    let mut process = process();
    process.proc.config.slice_insns = LONG_SLICE;
    process.proc.space.write(DATA, &[0; 4]).unwrap();
    write_words(
        &process,
        ENTRY,
        &[
            0xb940_0020, // ldr w0, [x1]
            0x34ff_ffe0, // cbz w0, .-4
            0xd280_0030, // mov x16, #1
            0xd280_04a0, // mov x0, #37
            0xd400_0001, // svc #0
        ],
    );
    let peer = add_peer(&mut process, Peer::User);
    write_words(
        &process,
        OTHER,
        &[
            0xb900_0022, // str w2, [x1]
            0x1400_0000, // b .
        ],
    );
    let peer = process.proc.threads.get_mut(&peer).unwrap();
    peer.cpu.set_reg(1, DATA);
    peer.cpu.set_reg(2, 1);

    let start = Instant::now();
    let outcome = run_parallel(&mut process, None);
    assert!(matches!(outcome, ParallelOutcome::Exited));
    assert_eq!(process.proc.exit, Some(ExitStatus::Exited(37)));
    // The exit waits until the other thread is at an instruction boundary.
    assert!(start.elapsed() < Duration::from_secs(10));
}
