//! The run loops of a PC while a device replaces native code.
//!
//! An x86 processor learns of new code through its [`VcpuKick`], which the run
//! loops use for their own requests as well. They must not take the notice of a
//! transfer that ends while the processor does not run.

use super::super::*;
use super::*;
use crate::config::{CliConfig, MemorySize};

/// A PC with `vcpus` processors at the start of `program`, of which the first
/// `online` are running.
fn pc(program: &Program, vcpus: u8, online: usize) -> (Vmm, Arc<GuestMemoryMmap>) {
    let mut config = VmConfig::from_sources(
        CliConfig {
            arch: Some(ArchKind::X86_64),
            backend: Some(BackendKind::Emulator),
            vcpus: Some(vcpus),
            // Resume skips loading; configuration still requires an existing file.
            kernel: Some(std::env::current_exe().unwrap()),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    config.memory = MemorySize(MEMORY_SIZE as u64);
    let mut vm = Vmm::new_resume(config).unwrap();
    let memory = Arc::new(vm.guest_mem.memory().clone());
    load(program, &memory);
    for (index, cpu) in vm.vcpus.iter_mut().enumerate() {
        prepare_x86_64(&mut **cpu, index as u32, &memory);
        vm.coordinator.online[index] = index < online;
    }
    (vm, memory)
}

/// A guest without stores of its own to the page. They would report the new
/// contents as well.
fn program_waiting_with(instruction: &[u8]) -> Program {
    let program = programs::x86(X86Sync::Cpuid).read_only();
    program.waiting_with(instruction)
}

/// The usual wait for a device: the processor halts, the transfer ends, and an
/// interrupt wakes the processor. The turns of the processor run on the thread
/// of the test, so each transfer ends between two of them.
fn sleep_during_transfers(vcpus: u8) {
    const HLT: [u8; 1] = [0xF4];
    let program = program_waiting_with(&HLT);
    let (mut vm, memory) = pc(&program, vcpus, 1);
    let device = DeviceMemory::new(memory.clone());
    let word = |address: u64| -> u32 { memory.read_obj(GuestAddress(address)).unwrap() };
    let mut compiled = false;
    for round in rounds(&program, false) {
        write_round(&device, &round);
        let deadline = Instant::now() + Duration::from_secs(60);
        while word(MAILBOXES[0] + 12) != round.request {
            assert!(Instant::now() < deadline, "request {}", round.request);
            // The processor may still have been on its way to HLT.
            vm.vcpus[0].wake();
            vm.execute_turn().unwrap();
        }
        let sum = word(MAILBOXES[0] + 8);
        assert_eq!(sum, round.sum, "request {}", round.request);
        compiled |= is_compiled(&memory, PAGE);
    }
    assert!(compiled || std::env::var_os("RAX_NO_JIT").is_some());
}

#[test]
fn a_sleeping_processor_executes_the_code_of_a_transfer() {
    sleep_during_transfers(1);
}

#[test]
fn a_sleeping_processor_of_several_executes_the_code_of_a_transfer() {
    sleep_during_transfers(2);
}

/// Two processors on their own threads, which leave the guest after each look
/// at their mailbox. Most transfers end while a processor is outside.
#[test]
fn parallel_processors_execute_the_code_of_transfers_between_their_slices() {
    /// `ud2` ends the run with a triple fault, because the machine has no
    /// interrupt table.
    const STOP: [u8; 2] = [0x0F, 0x0B];
    const OUT_0X80_AL: [u8; 2] = [0xE6, 0x80];
    let program = program_waiting_with(&OUT_0X80_AL);
    let (mut vm, memory) = pc(&program, 2, 2);
    let device = DeviceMemory::new(memory.clone());
    let stopped = AtomicBool::new(false);
    let failures = std::thread::scope(|scope| {
        let transfers = scope.spawn(|| {
            let is_running = |_| !stopped.load(Ordering::Relaxed);
            let rounds = rounds(&program, false);
            let deliver = |round: &Round| write_round(&device, round);
            let failures = hand_over(&memory, 2, is_running, &rounds, deliver);
            while is_running(0) {
                device
                    .write(PROGRAM + programs::X86_WAIT as u64, &STOP)
                    .unwrap();
                std::thread::sleep(Duration::from_millis(1));
            }
            failures
        });
        let end = vm.run().unwrap_err().to_string();
        stopped.store(true, Ordering::Relaxed);
        assert!(end.contains("triple fault"), "{end}");
        transfers.join().unwrap()
    });
    assert_eq!(failures, []);
}
