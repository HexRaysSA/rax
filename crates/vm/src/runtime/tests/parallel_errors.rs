//! Parallel runs that end with an error of one vCPU. The caller gets this error
//! and a VM with all of its vCPUs.
use super::fixture::Fixture;
use super::*;
use crate::vcpu::{RetirementRun, RetirementStop};
use std::sync::atomic::{AtomicU32, Ordering};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Failure {
    /// An exit that no device handles.
    Exit,
    /// An access of the guest to a port whose device refuses the reply.
    Reply,
    /// An error of the retirement budget itself, not of an instruction.
    Budget,
    /// An error in the timers of the CPU before it executes.
    Clock,
    /// An interrupt that the CPU cannot take.
    Interrupt,
    /// A panic in the thread of the CPU.
    Panic,
}

/// A CPU that fails in its third slice, and one that never ends by itself.
struct Model {
    id: u32,
    state: CpuState,
    failure: Option<Failure>,
    slices: Arc<AtomicU32>,
}

impl Model {
    fn fails_with(&self, failure: Failure) -> bool {
        self.failure == Some(failure) && self.slices.load(Ordering::Relaxed) >= 2
    }
}

impl VCpu for Model {
    fn run(&mut self) -> Result<VcpuExit> {
        unreachable!("the run loop uses budgets")
    }

    fn supports_stepping(&self) -> bool {
        true
    }

    fn run_retirement_budget(&mut self, _budget: u64) -> Result<RetirementRun> {
        self.slices.fetch_add(1, Ordering::Relaxed);
        if self.fails_with(Failure::Budget) {
            return Err(Error::Emulator("model: budget".into()));
        }
        if self.fails_with(Failure::Panic) {
            panic!("model: panic");
        }
        let stop = if self.fails_with(Failure::Exit) {
            RetirementStop::Exit(VcpuExit::InternalError)
        } else if self.fails_with(Failure::Reply) {
            RetirementStop::Exit(VcpuExit::IoIn {
                port: 0x80,
                size: 1,
            })
        } else {
            RetirementStop::BudgetExhausted
        };
        std::thread::yield_now();
        Ok(RetirementRun { retired: 1, stop })
    }

    fn poll_vm_clock(&mut self) -> Result<()> {
        if self.fails_with(Failure::Clock) {
            return Err(Error::Emulator("model: clock".into()));
        }
        Ok(())
    }

    fn can_inject_interrupt(&self) -> bool {
        self.fails_with(Failure::Interrupt)
    }

    fn inject_interrupt(&mut self, _vector: u8) -> Result<bool> {
        Err(Error::Emulator("model: interrupt".into()))
    }

    fn io_completion_result(&self) -> Result<()> {
        Err(Error::Emulator("model: reply".into()))
    }

    fn get_state(&self) -> Result<CpuState> {
        Ok(self.state.clone())
    }

    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        self.state = state.clone();
        Ok(())
    }

    fn complete_io_in(&mut self, _data: &[u8]) {}

    fn id(&self) -> u32 {
        self.id
    }
}

/// A VM with three online vCPUs, of which `failing` ends the run.
fn fixture(failing: u32, failure: Failure) -> Fixture {
    let mut fixture = Fixture::new(3);
    fixture.vm.vcpus = (0..3)
        .map(|id| {
            Box::new(Model {
                id,
                state: CpuState::x86_64(Default::default(), Default::default()),
                failure: (id == failing).then_some(failure),
                slices: Arc::default(),
            }) as Box<dyn VCpu>
        })
        .collect();
    fixture.vm.coordinator.online.fill(true);
    if failure == Failure::Interrupt {
        let mut lapic = fixture.vm.local_apics[failing as usize].lock().unwrap();
        lapic.write_register(0xf0, 0x1ff);
        lapic.set_irr(0x51);
    }
    fixture
}

fn check(failure: Failure, expected: &str) {
    for failing in 0..3 {
        let mut fixture = fixture(failing, failure);
        // The failing CPU ends a second run in its first slice.
        for run in 0..2 {
            let mut console = Console::spawn();
            let error = fixture.vm.run_parallel(&mut console).unwrap_err();
            assert!(
                error.to_string().contains(expected),
                "{failure:?} of CPU {failing}, run {run}: {error}"
            );
            let ids: Vec<u32> = fixture.vm.vcpus.iter().map(|cpu| cpu.id()).collect();
            assert_eq!(ids, [0, 1, 2], "{failure:?} of CPU {failing}, run {run}");
        }
        assert!(fixture.vm.coordinator.retired >= 1);
    }
}

#[test]
fn an_exit_that_nobody_handles_returns_every_vcpu() {
    check(Failure::Exit, "internal error");
}

#[test]
fn a_reply_that_the_vcpu_refuses_returns_every_vcpu() {
    check(Failure::Reply, "model: reply");
}

#[test]
fn an_error_of_the_budget_returns_every_vcpu() {
    check(Failure::Budget, "model: budget");
}

#[test]
fn an_error_of_the_vcpu_clock_returns_every_vcpu() {
    check(Failure::Clock, "model: clock");
}

#[test]
fn an_error_of_an_injected_interrupt_returns_every_vcpu() {
    check(Failure::Interrupt, "model: interrupt");
}

#[test]
fn a_panic_of_a_vcpu_ends_the_run() {
    let mut fixture = fixture(1, Failure::Panic);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut console = Console::spawn();
        fixture.vm.run_parallel(&mut console)
    }));
    assert!(result.is_err(), "the panic reaches the caller of the VM");
}
