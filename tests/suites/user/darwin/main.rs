//! `rax-user` Darwin personality integration tests.
//!
//! The oracle is the host itself: on a macOS host each fixture
//! (`tests/fixtures/user/darwin/src/*.c`) is compiled for its requested arm64,
//! arm64e, or x86_64 target
//! with the SDK's `clang`, run natively (x86_64 through Rosetta), and run
//! under `rax-user` against the host's `dyld` and shared cache; standard
//! output and exit status normally match byte for byte. The PT_KILL status
//! fixture checks two observed native signal snapshots and one exact guest
//! transcript. System programs also use byte-for-byte comparisons.
//! Elsewhere the comparisons have no oracle and
//! report themselves skipped.
//!
//! - `fixtures`: the C fixtures.
//! - `ptrace_exception_fixtures`: remote exception-port fixtures.
//! - `programs`: `/bin` and `/usr/bin` programs.
//! - `generators`: the checked-in generated tables equal what
//!   `tools/user/darwin/gen_abi.py` and `gen_mig.py` produce from the vendored
//!   sources.
//! - `layouts`: the signal-frame and thread-state layouts the personality
//!   writes equal the SDK's (a probe compiled with the SDK's `clang`).
//! - `strace`: `--strace` dumps the Mach messages a fixture sends and
//!   receives, and the PC and backtrace of each call.
//! - `recording`: `--record` stores the instructions that a text trace of the
//!   same run prints. It needs no oracle and runs on each Unix host.
//!
//! Run with:
//!
//! ```text
//! cargo test --no-default-features --features all-guests,all-personalities,x86_64-suite,smir-jit --test user_darwin
//! ```
#![cfg(unix)]

mod fixtures;
mod generators;
mod layouts;
mod pipe_drain;
mod programs;
mod ptrace_exception_fixtures;
mod ptrace_registry;
#[path = "../recorded.rs"]
mod recorded;
mod recording;
mod strace;
mod support;
