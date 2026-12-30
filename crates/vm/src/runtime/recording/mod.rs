//! Recording of a machine, see [`rax_record::session`].
//!
//! Only a software CPU can tell which instructions it executes. While a
//! recording is active, the CPUs run single instructions here, with the same
//! turns as without it. When it is over, and where it needs no instruction,
//! they run at full speed.

mod observer;
mod system_registers;
#[cfg(test)]
mod tests;

pub(super) use observer::Observer;

use crate::config::{BackendKind, ThreadingMode, VmConfig};
use crate::vcpu::{DEFAULT_RETIREMENT_QUANTUM, RetirementRun, RetirementStop, VCpu, VcpuExit};
use rax_core::attempt::{Attempt, AttemptLog, Change, Notice};
use rax_core::error::{Error, Result};
use rax_core::guest::ArchKind;
use rax_core::sync::kick_bits;
use rax_record::arch::{Architecture, Isa};
use rax_record::file::Capabilities;
use rax_record::flow;
use rax_record::form::Flow;
use rax_record::session::{self, Context, Here, LaneKind, Outcome, Step};
pub use rax_record::session::{Settings, Totals, detach};
pub(super) use rax_record::session::{Worker, cancel, is_active};
use rax_record::session::{has_entered, skip, skipped, tell};
use rax_record::system::{Cause, Exception, SystemEvent};
use std::sync::Arc;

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
    /// last run. Returns what the user should know if the recording lacks a part
    /// of its profile.
    pub fn record(&mut self, mut settings: Settings) -> Result<Option<String>> {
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
        let mut reports = Capabilities::DOMAINS.with(Capabilities::LIFECYCLE);
        // A Hexagon CPU does not tell which exceptions it takes.
        let arch = self.checkpoint_config.arch;
        if arch != ArchKind::Hexagon {
            reports = reports.with(Capabilities::EXCEPTIONS);
        }
        settings.reports = settings.reports.with(reports);
        if self.vcpus.iter().all(|cpu| cpu.read_registers(&mut [])) {
            settings.sources = settings
                .sources
                .with(Capabilities::REGISTERS)
                .with(Capabilities::VECTORS);
        }
        // The other CPUs do not tell their accesses yet.
        if self.vcpus.iter_mut().all(|cpu| cpu.access_log().is_some()) {
            settings.sources = settings
                .sources
                .with(Capabilities::READS)
                .with(Capabilities::WRITES)
                .with(Capabilities::TRANSLATIONS);
            // CPUs that run at the same time do not know when the others and the
            // devices store.
            if !is_parallel {
                settings.sources = settings.sources.with(Capabilities::EXTERNAL_WRITES);
            }
        }
        let holes = self.device_ranges()?;
        let path = settings.path.clone();
        let result = rax_record::session::start(settings, Architecture::of(arch), lanes);
        let advice = result.map_err(|error| {
            Error::InvalidConfig(format!("cannot record to {}: {error}", path.display()))
        })?;
        let observer = Observer::new(
            Isa::of(arch),
            (session::register_cells(), session::has_memory()),
            !is_parallel,
            Arc::new(self.guest_mem.memory().clone()),
            &holes,
        );
        for cpu in &mut self.vcpus {
            observer.watch(&mut **cpu, true)?;
            log(&mut **cpu)?.pause();
        }
        self.observer = Some(Arc::new(observer));
        Ok(advice)
    }

    /// Runs the CPU at `index` for a budget, see [`run_budget`].
    pub(super) fn run_cpu(&mut self, index: usize, budget: u64) -> Result<RetirementRun> {
        let observer = self.observer.clone().filter(|_| is_active());
        if let Some(observer) = &observer {
            // The machine can have completed something for the others.
            let others = self.vcpus.iter_mut().enumerate();
            let others = others.filter(|(number, _)| *number != index);
            others.for_each(|(_, cpu)| observer.collect(&mut **cpu));
        }
        run_budget(
            self.observer.as_deref(),
            &mut *self.vcpus[index],
            index,
            budget,
        )
    }

    /// The machine has done this with the CPU at `index`.
    pub(super) fn change_cpu(&mut self, index: usize, change: Change) {
        let cpu = &mut *self.vcpus[index];
        if is_active()
            && let Some(log) = cpu.attempt_log()
        {
            log.change(change);
            tell_changes(cpu, index);
        }
    }
}

/// Tells the recording what the machine has done with the CPU with this
/// `number`. Only the host thread that runs the CPU can do that. For the others,
/// the CPU remembers it.
pub(super) fn tell_changes(cpu: &mut dyn VCpu, number: usize) {
    if has_entered()
        && let Some(log) = cpu.attempt_log()
    {
        tell_changes_in(log, number);
    }
}

fn tell_changes_in(log: &mut AttemptLog, number: usize) {
    for change in log.take_changes() {
        let number = number as u64;
        tell(|| SystemEvent::Cpu { number, change });
    }
}

/// [`VCpu::run_retirement_budget`] of the CPU with this `number`. An active
/// recording gets every instruction.
pub(super) fn run_budget(
    observer: Option<&Observer>,
    cpu: &mut dyn VCpu,
    number: usize,
    budget: u64,
) -> Result<RetirementRun> {
    let Some(observer) = observer else {
        return cpu.run_retirement_budget(budget);
    };
    if !is_active() {
        // The recording has ended since the last run.
        if log(cpu)?.is_listening() {
            observer.watch(cpu, false)?;
            log(cpu)?.take_notices();
        }
        return cpu.run_retirement_budget(budget);
    }
    session::enter(Context {
        number: number as u64,
        ..Context::default()
    });
    tell_changes(cpu, number);
    observer.collect(cpu);
    observer.collect_transfers();
    let log_now = log(cpu)?;
    log_now.set(true);
    // The machine has delivered these interrupts since the last run.
    for (_, notice) in log_now.take_notices() {
        tell_notice(number, &notice);
    }
    let run = run_recorded(observer, cpu, number, budget);
    // The state of the CPU can have been replaced, but not its kind.
    match is_active() {
        true => log(cpu)?.pause(),
        false => observer.watch(cpu, false)?,
    }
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
fn run_recorded(
    observer: &Observer,
    cpu: &mut dyn VCpu,
    number: usize,
    budget: u64,
) -> Result<(RetirementRun, u64)> {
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
            observer.watch(cpu, false)?;
            let run = cpu.run_retirement_budget_until(skip.count, &skip.stops);
            observer.watch(cpu, true)?;
            let run = run?;
            skipped(run.retired);
            run
        } else {
            steps -= 1;
            let run = cpu.run_retirement_budget(1);
            observer.report(cpu, number, run.as_ref().ok())?;
            run?
        };
        // An instruction that does not retire uses the budget as well.
        left = left.saturating_sub(run.retired.max(1));
        retired += run.retired;
        match run.stop {
            RetirementStop::BudgetExhausted => {}
            // A Hexagon CPU goes on after a packet that has not retired, and
            // tells it at the end.
            RetirementStop::StateChange if observer.isa() == Isa::Hexagon => {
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

/// Tells the recording what the CPU with this `number` has done between two
/// instructions.
#[cold]
fn tell_notice(number: usize, notice: &Notice) {
    let context = number as u64;
    tell(|| match notice {
        Notice::Exception(exception) => SystemEvent::Exception(Exception {
            context,
            cause: match exception.is_interrupt {
                true => Cause::Interrupt,
                false => Cause::Instruction,
            },
            number: exception.number,
            name: String::new(),
            detail: exception.detail,
            address: exception.address,
            source: exception.source,
        }),
        Notice::Return => SystemEvent::Resumed { context },
    });
}

/// Announces an instruction that has already ended with `run`, or with an error.
/// Returns also its outcome.
fn begin(
    isa: Isa,
    attempt: &Attempt,
    run: Option<&RetirementRun>,
) -> Option<(Step, Option<Outcome>)> {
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
        }) if isa == Isa::Hexagon && waits(exit) => return None,
        _ => Some(Outcome::Faulted),
    };
    let here = Here {
        isa,
        address,
        mode,
        code: None,
        domain: Some(&attempt.domain),
    };
    let step = session::begin(here, |bytes| {
        *bytes = attempt.bytes;
        attempt.length.into()
    })?;
    let has_retired = run.is_some_and(|run| run.retired != 0);
    // Instructions that are not recorded count as in `RetirementRun`.
    let outcome = match step.is_recorded() || has_retired {
        true => outcome,
        false => Some(Outcome::Faulted),
    };
    Some((step, outcome))
}

fn waits(exit: &VcpuExit) -> bool {
    matches!(
        exit,
        VcpuExit::Hlt | VcpuExit::MmioRead { .. } | VcpuExit::MmioWrite { .. }
    )
}
