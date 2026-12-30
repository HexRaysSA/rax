//! Recording of a machine, see [`rax_record::session`].
//!
//! Only a software CPU can tell which instructions it executes. While a
//! recording is active, the CPUs run single instructions here, with the same
//! turns as without it. When it is over, and where it needs no instruction,
//! they run at full speed.

use crate::config::{BackendKind, ThreadingMode, VmConfig};
use crate::vcpu::{DEFAULT_RETIREMENT_QUANTUM, RetirementRun, RetirementStop, VCpu, VcpuExit};
use rax_core::attempt::{Attempt, AttemptLog};
use rax_core::error::{Error, Result};
use rax_core::guest::ArchKind;
use rax_core::sync::kick_bits;
use rax_record::arch::{Architecture, Isa};
use rax_record::flow;
use rax_record::form::Flow;
use rax_record::session::{Context, Here, LaneKind, Outcome, skip, skipped};
pub use rax_record::session::{Settings, Totals, detach};
pub(super) use rax_record::session::{Worker, cancel, is_active};

/// Prepares `config` for a machine that is recorded. Returns whether its CPUs
/// take turns only because of that.
///
/// CPUs that take turns have one exact order. An explicit request for parallel
/// CPUs takes precedence. Then only the order of each CPU is known.
pub fn prepare(config: &mut VmConfig) -> Result<bool> {
    if config.backend != BackendKind::Emulator {
        return Err(Error::InvalidConfig(format!(
            "--record needs --backend emulator, because hardware virtualization ({:?}) does not \
             tell which instructions the guest executes",
            config.backend
        )));
    }
    let takes_turns = config.threading_mode == ThreadingMode::Auto && config.vcpus > 1;
    if takes_turns {
        config.threading_mode = ThreadingMode::Deterministic;
    }
    Ok(takes_turns)
}

impl super::Vmm {
    /// Starts to record this machine. [`detach`] completes the file after the
    /// last run.
    pub fn record(&mut self, mut settings: Settings) -> Result<()> {
        if self.vcpus.iter_mut().any(|cpu| cpu.attempt_log().is_none()) {
            return Err(Error::InvalidConfig(
                "the CPUs of this machine cannot be recorded".into(),
            ));
        }
        let count = self.vcpus.len();
        let numbers = &settings.filter.contexts;
        if let Some(number) = numbers.iter().find(|&&number| number >= count as u64) {
            return Err(Error::InvalidConfig(format!(
                "--record-cpu {number}: the machine has only the CPUs 0 to {}",
                count - 1
            )));
        }
        let is_parallel = self.should_run_parallel();
        let (lanes, threading) = match is_parallel {
            true => (LaneKind::Cpu, "parallel"),
            false => (LaneKind::Machine, "deterministic"),
        };
        settings.properties.extend([
            ("cpus".into(), count.to_string()),
            ("threading".into(), threading.into()),
        ]);
        let path = settings.path.clone();
        let architecture = Architecture::of(self.checkpoint_config.arch);
        rax_record::session::start(settings, architecture, lanes).map_err(|error| {
            Error::InvalidConfig(format!("cannot record to {}: {error}", path.display()))
        })
    }
}

/// [`VCpu::run_retirement_budget`] of the CPU with this `number`. An active
/// recording gets every instruction.
pub(super) fn run_budget(
    cpu: &mut dyn VCpu,
    arch: ArchKind,
    number: usize,
    budget: u64,
) -> Result<RetirementRun> {
    if !is_active() {
        return cpu.run_retirement_budget(budget);
    }
    rax_record::session::enter(Context {
        number: number as u64,
        ..Context::default()
    });
    log(cpu)?.set(true);
    let run = run_recorded(cpu, arch, budget);
    // The state of the CPU can have been replaced, but not its kind.
    log(cpu)?.set(false);
    let (mut run, left) = run?;
    if left != 0 {
        let rest = cpu.run_retirement_budget(left)?;
        run.retired += rest.retired;
        if !matches!(rest.stop, RetirementStop::BudgetExhausted) {
            run.stop = rest.stop;
        }
    }
    Ok(run)
}

fn log(cpu: &mut dyn VCpu) -> Result<&mut AttemptLog> {
    cpu.attempt_log()
        .ok_or_else(|| Error::Emulator("this CPU does not describe its instructions".into()))
}

/// Runs single instructions until a budget of `budget` would end, or until the
/// recording is over. Those that the recording does not need run together.
/// Returns also what is left of the budget, which is zero as long as the
/// recording is active. The run ends early after [`DEFAULT_RETIREMENT_QUANTUM`]
/// single instructions, because more of them would delay the console and the
/// clocks.
fn run_recorded(cpu: &mut dyn VCpu, arch: ArchKind, budget: u64) -> Result<(RetirementRun, u64)> {
    let isa = Isa::of(arch);
    let kick = cpu.kick_handle();
    let is_called = || {
        kick.as_ref()
            .is_some_and(|kick| kick.peek() & !kick_bits::RUN_NOTIFICATIONS != 0)
    };
    let mut retired = 0;
    let mut stop = RetirementStop::BudgetExhausted;
    let mut left = budget;
    let mut steps = DEFAULT_RETIREMENT_QUANTUM;
    while left != 0 && steps != 0 {
        if !is_active() {
            return Ok((RetirementRun { retired, stop }, left));
        }
        if left != budget && is_called() {
            stop = RetirementStop::StateChange;
            break;
        }
        let run = if let Some(skip) = skip(cpu.code_address(), left) {
            log(cpu)?.set(false);
            let run = cpu.run_retirement_budget_until(skip.count, &skip.stops);
            log(cpu)?.set(true);
            let run = run?;
            skipped(run.retired);
            run
        } else {
            steps -= 1;
            let run = cpu.run_retirement_budget(1);
            if let Some(attempt) = log(cpu)?.take() {
                report(isa, &attempt, run.as_ref().ok());
            }
            run?
        };
        // An instruction that does not retire uses the budget as well.
        left = left.saturating_sub(run.retired.max(1));
        retired += run.retired;
        match run.stop {
            RetirementStop::BudgetExhausted => {}
            // A Hexagon CPU goes on after a packet that has not retired, and
            // tells it at the end.
            RetirementStop::StateChange if arch == ArchKind::Hexagon => {
                stop = RetirementStop::StateChange;
            }
            other => {
                stop = other;
                break;
            }
        }
    }
    Ok((RetirementRun { retired, stop }, 0))
}

/// Tells the recording about an instruction that has ended with `run`, or with
/// an error.
fn report(isa: Isa, attempt: &Attempt, run: Option<&RetirementRun>) {
    let (address, mode) = (attempt.address, attempt.mode);
    let outcome = match run {
        Some(run) if run.retired != 0 => None,
        // ECALL and EBREAK raise an exception on request, but the counter of
        // retired instructions does not include them.
        _ if isa == Isa::Riscv64 && flow::classify(isa, mode, attempt.code()) == Flow::System => {
            None
        }
        // The packet waits for a device or for another CPU. A later step
        // describes it again.
        Some(RetirementRun {
            stop: RetirementStop::Exit(exit),
            ..
        }) if isa == Isa::Hexagon && waits(exit) => return,
        _ => Some(Outcome::Faulted),
    };
    let here = Here {
        isa,
        address,
        mode,
        code: None,
    };
    let step = rax_record::session::begin(here, |bytes| {
        *bytes = attempt.bytes;
        attempt.length.into()
    });
    if let Some(step) = step {
        let has_retired = run.is_some_and(|run| run.retired != 0);
        // Instructions that are not recorded count as in `RetirementRun`.
        let outcome = match step.is_recorded() || has_retired {
            true => outcome,
            false => Some(Outcome::Faulted),
        };
        step.end(outcome);
    }
}

fn waits(exit: &VcpuExit) -> bool {
    matches!(
        exit,
        VcpuExit::Hlt | VcpuExit::MmioRead { .. } | VcpuExit::MmioWrite { .. }
    )
}
