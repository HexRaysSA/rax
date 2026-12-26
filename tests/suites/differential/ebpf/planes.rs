//! The execution planes of the corpus replays: the interpreters of the oracle
//! support, and native code in builds that have it.

use rax::smir::ir::types::Endian;

use super::native::NativeEngine;
use super::rfc_oracle::{Engine, Helpers, RunResult, run_rfc9669, run_rfc9669_cpu};
use super::sbpf_oracle::{Outcome, RaxFixture, State};

/// Run an RFC 9669 program on every plane; the results are labelled.
pub fn rfc9669(
    endian: Endian,
    program: &[u8],
    input: &[u8],
    regs: [u64; 11],
    helpers: Helpers<'_>,
) -> Vec<(&'static str, RunResult)> {
    let mut results: Vec<_> = Engine::ALL
        .into_iter()
        .map(|engine| {
            let result = run_rfc9669(engine, endian, program, input, regs, helpers);
            (engine.name(), result)
        })
        .collect();
    if let Some(mut native) = NativeEngine::new() {
        let result = run_rfc9669_cpu(endian, program, input, regs, helpers, |cpu, memory| {
            native.run(cpu, memory)
        });
        // The interpreter completes only instructions that trap.
        let trapped = u64::from(result.exit.is_err());
        assert!(
            native.interpreted() <= trapped,
            "{} interpreted instructions of {program:02x?}",
            native.interpreted()
        );
        results.push(("native", result));
    }
    results
}

/// The planes of one SBPF program. Native code is compiled for the first
/// state and reused for the others.
pub struct SbpfPlanes<'a> {
    fixture: &'a RaxFixture,
    native: Option<NativeEngine>,
}

impl<'a> SbpfPlanes<'a> {
    pub fn new(fixture: &'a RaxFixture) -> Self {
        Self {
            fixture,
            native: NativeEngine::new(),
        }
    }

    /// Run from `state` on every plane; the outcomes are labelled.
    pub fn run(&mut self, state: &State) -> Vec<(&'static str, Outcome)> {
        let mut outcomes = Vec::from(self.fixture.planes(state));
        if let Some(native) = &mut self.native {
            let before = native.interpreted();
            let outcome = self
                .fixture
                .execute(state, |cpu, memory| native.run(cpu, memory));
            // The interpreter only runs a basic block that traps or that the
            // remaining budget does not cover.
            if outcome.result.is_ok() {
                assert_eq!(
                    native.interpreted(),
                    before,
                    "interpreted instructions of {:02x?}",
                    self.fixture.program
                );
            }
            outcomes.push(("native", outcome));
        }
        outcomes
    }
}
