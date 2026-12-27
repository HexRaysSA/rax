//! Checkpoints, debugger connections and restarts of CPUs while the CPUs execute
//! short loops, which native code never leaves by itself. Each loop writes a
//! number that is part of its own code, so that code from before a change shows.
//!
//! Instruction bytes were produced with LLVM's assembler.
use super::fixture::{BSP, FLAGS, Fixture};
use super::*;
use std::time::{Duration, Instant};
use vm_memory::{GuestAddress, GuestMemoryMmap};

const CPUS: usize = 4;
/// A number for each CPU, which it copies from its code all the time.
const NUMBERS: u64 = FLAGS;
/// How often each CPU was started.
const STARTS: u64 = 0x7020;
/// The iterations of the loop of each CPU.
const COUNTERS: u64 = 0x7040;

fn load32(memory: &GuestMemoryMmap, address: u64) -> u32 {
    memory.read_obj(GuestAddress(address)).unwrap()
}

/// Starts the CPUs 1 to 3 in turn and changes the loop of each before it. The
/// INIT request meets the CPU in the loop of the round before.
fn restarting_program(rounds: u8) -> Vec<u8> {
    let mut code = vec![
        0xbe, 0x01, 0x00, 0x00, 0x00, // mov esi, 1
        // round:
        0xbb, 0x01, 0x00, 0x00, 0x00, // mov ebx, 1
        // cpu:
        0x89, 0xd8, // mov eax, ebx
        0xc1, 0xe0, 0x18, // shl eax, 24
        0xa3, 0x10, 0x03, 0xe0, 0xfe, // mov [ICR high], eax
        0xc7, 0x05, 0x00, 0x03, 0xe0, 0xfe, // mov dword [ICR low], INIT
        0x00, 0x45, 0x00, 0x00, //
        0x89, 0xd8, // mov eax, ebx
        0xc1, 0xe0, 0x0c, // shl eax, 12
        0x89, 0xb0, 0x46, 0x80, 0x00, 0x00, // mov [eax + 0x8046], esi
        0xc1, 0xe8, 0x0c, // shr eax, 12
        0x05, 0x08, 0x46, 0x00, 0x00, // add eax, SIPI + 8
        0xa3, 0x00, 0x03, 0xe0, 0xfe, // mov [ICR low], eax
        0xb9, 0x00, 0x00, 0x00, 0x10, // mov ecx, 0x10000000
        // wait:
        0x49, // dec ecx
        0x74, 0x35, // je end
        0x39, 0x34, 0x9d, 0x20, 0x70, 0x00, 0x00, // cmp [STARTS + 4 * ebx], esi
        0x75, 0xf4, // jne wait
        0x39, 0x34, 0x9d, 0x00, 0x70, 0x00, 0x00, // cmp [NUMBERS + 4 * ebx], esi
        0x75, 0xeb, // jne wait
        0x81, 0x3c, 0x9d, 0x40, 0x70, 0x00, 0x00, // cmp dword [COUNTERS + 4 * ebx],
        0x20, 0x4e, 0x00, 0x00, // 20000
        0x72, 0xde, // jb wait
        0x43, // inc ebx
        0x83, 0xfb, 0x04, // cmp ebx, 4
        0x72, 0xa7, // jb cpu
        0x46, // inc esi
        0x83, 0xfe,
    ];
    code.push(rounds); // cmp esi, rounds
    code.extend([
        0x76, 0x9c, // jbe round
        0xc7, 0x05, 0x00, 0x70, 0x00, 0x00, // mov dword [NUMBERS], 1
        0x01, 0x00, 0x00, 0x00, //
        // end: power off
        0x66, 0xba, 0x04, 0x06, // mov dx, 0x604
        0x66, 0xb8, 0x00, 0x20, // mov ax, 0x2000
        0x66, 0xef, // out dx, ax
        0xf4, // hlt
    ]);
    code
}

/// The program of a started CPU in the page at `page`.
fn restarted_program(page: u32) -> Vec<u8> {
    const FLAT: usize = 0x17;
    let mut code = vec![
        0x0f, 0x01, 0x16, 0x00, 0x72, // lgdt [0x7200]
        0x0f, 0x20, 0xc0, // mov eax, cr0
        0x66, 0x83, 0xc8, 0x01, // or eax, 1
        0x0f, 0x22, 0xc0, // mov cr0, eax
        0x66, 0xea, // jmp 8:flat
    ];
    code.extend((page + FLAT as u32).to_le_bytes());
    code.extend([0x08, 0x00]);
    assert_eq!(code.len(), FLAT);
    code.extend([
        0x66, 0xb8, 0x10, 0x00, // mov ax, 16
        0x66, 0x8e, 0xd8, // mov ds, ax
        0x66, 0x8e, 0xc0, // mov es, ax
        0x66, 0x8e, 0xd0, // mov ss, ax
        0x8b, 0x1d, 0x20, 0x00, 0xe0, 0xfe, // mov ebx, [APIC ID]
        0xc1, 0xeb, 0x18, // shr ebx, 24
        0xc7, 0x04, 0x9d, 0x40, 0x70, 0x00, 0x00, // mov dword [COUNTERS + 4 * ebx], 0
        0x00, 0x00, 0x00, 0x00, //
        0xff, 0x04, 0x9d, 0x20, 0x70, 0x00, 0x00, // inc dword [STARTS + 4 * ebx]
        // loop:
        0xc7, 0x04, 0x9d, 0x00, 0x70, 0x00, 0x00, // mov dword [NUMBERS + 4 * ebx], n
    ]);
    assert_eq!(code.len(), 0x46);
    code.extend([
        0x00, 0x00, 0x00, 0x00, //
        0xff, 0x04, 0x9d, 0x40, 0x70, 0x00, 0x00, // inc dword [COUNTERS + 4 * ebx]
        0xeb, 0xec, // jmp loop
    ]);
    code
}

/// CPUs are reset and started while they and the others execute native loops.
/// No request is lost, and no CPU continues with the code of the round before.
#[test]
fn a_cpu_restarts_while_the_others_run() {
    const ROUNDS: u8 = 30;
    let mut fixture = Fixture::new(CPUS as u8);
    fixture.write(BSP, &restarting_program(ROUNDS));
    for cpu in 1..CPUS as u64 {
        let page = BSP + cpu * 0x1000;
        fixture.write(page, &restarted_program(page as u32));
    }
    fixture.vm.run().unwrap();
    let memory = fixture.vm.guest_mem.memory();
    let words = |base: u64| [0, 1, 2, 3].map(|cpu| load32(memory, base + 4 * cpu));
    let rounds = u32::from(ROUNDS);
    assert_eq!(words(STARTS), [0, rounds, rounds, rounds]);
    assert_eq!(words(NUMBERS), [1, rounds, rounds, rounds]);
}

#[cfg(feature = "debug")]
mod requests {
    use super::*;
    use crate::debug::gdb::{GdbCommand, GdbResponse, create_channels};
    use crate::snapshot::SnapshotBundle;
    use std::path::PathBuf;
    use std::sync::mpsc::{Receiver, Sender};

    const PATIENCE: Duration = Duration::from_secs(120);
    /// A checkpoint hashes and compresses 4 GiB of padding. Without optimization,
    /// this has taken more than two minutes on a busy host.
    const CHECKPOINT_PATIENCE: Duration = Duration::from_secs(1800);
    /// The offset of the number in the loop.
    const NUMBER: u64 = 18;

    /// Counts in RAX and publishes the count and the number of the program.
    fn counting_loop(cpu: usize) -> Vec<u8> {
        let mut code = vec![0x48, 0xff, 0xc0]; // inc rax
        code.extend([0x48, 0x89, 0x04, 0x25]); // mov [COUNTERS + 8 * cpu], rax
        code.extend((COUNTERS as u32 + 8 * cpu as u32).to_le_bytes());
        code.extend([0xc7, 0x04, 0x25]); // mov dword [NUMBERS + 4 * cpu], n
        code.extend((NUMBERS as u32 + 4 * cpu as u32).to_le_bytes());
        assert_eq!(code.len() as u64, NUMBER);
        code.extend([0; 4]);
        code.extend([0xeb, 0xe8]); // jmp to the start
        code
    }

    fn program_of(cpu: usize) -> u64 {
        BSP + 256 * cpu as u64
    }

    /// Host requests to a VM that runs in another thread.
    struct Requests {
        memory: GuestMemoryMmap,
        commands: Sender<GdbCommand>,
        replies: Receiver<GdbResponse>,
        console: Sender<u8>,
        checkpoint: PathBuf,
        /// The number in the code of each CPU.
        numbers: [u32; CPUS],
        random: u64,
    }

    impl Drop for Requests {
        /// Ends the VM, also after a failure.
        fn drop(&mut self) {
            let _ = self.commands.send(GdbCommand::Kill);
        }
    }

    impl Requests {
        /// A number below `end` from a fixed sequence.
        fn random(&mut self, end: u64) -> u64 {
            self.random ^= self.random << 13;
            self.random ^= self.random >> 7;
            self.random ^= self.random << 17;
            self.random % end
        }

        fn random_cpu(&mut self) -> usize {
            self.random(CPUS as u64) as usize
        }

        fn send(&self, command: GdbCommand) {
            self.commands.send(command).unwrap();
        }

        fn reply(&self) -> GdbResponse {
            self.replies.recv_timeout(PATIENCE).unwrap()
        }

        fn counters(&self) -> [u64; CPUS] {
            [0, 1, 2, 3].map(|cpu| {
                let address = GuestAddress(COUNTERS + 8 * cpu);
                self.memory.read_obj(address).unwrap()
            })
        }

        /// All CPUs execute their current code, for long enough to compile it.
        fn wait_for_progress(&mut self) {
            let start = Instant::now();
            let before = self.counters();
            let least = 1 + self.random(20_000);
            loop {
                let now = self.counters();
                let has_progress = (0..CPUS).all(|cpu| now[cpu] >= before[cpu] + least);
                let numbers = [0, 1, 2, 3].map(|cpu| load32(&self.memory, NUMBERS + 4 * cpu));
                if has_progress && numbers == self.numbers {
                    return;
                }
                assert!(
                    start.elapsed() < PATIENCE,
                    "counters {before:?} to {now:?}, numbers {numbers:?} instead of {:?}",
                    self.numbers
                );
                std::thread::yield_now();
            }
        }

        /// Changes the loop of one CPU as a debugger does.
        fn write_number(&mut self) {
            let cpu = self.random_cpu();
            self.numbers[cpu] += 1;
            self.send(GdbCommand::WriteMemory {
                addr: program_of(cpu) + NUMBER,
                data: self.numbers[cpu].to_le_bytes().to_vec(),
            });
            assert!(matches!(self.reply(), GdbResponse::Ok));
        }

        fn attach(&self) {
            self.send(GdbCommand::Attach);
            assert!(matches!(self.reply(), GdbResponse::Attached));
        }

        fn detach(&mut self) {
            if self.random(2) == 0 {
                self.send(GdbCommand::Detach);
                assert!(matches!(self.reply(), GdbResponse::Detached));
            } else {
                self.send(GdbCommand::ConnectionClosed);
            }
        }

        /// Every CPU is between two instructions, and its registers and the
        /// memory belong to the same moment.
        fn take_checkpoint(&mut self) {
            for key in *b"\x01s" {
                self.console.send(key).unwrap();
            }
            let start = Instant::now();
            while !self.checkpoint.exists() {
                assert!(start.elapsed() < CHECKPOINT_PATIENCE, "no checkpoint");
                std::thread::sleep(Duration::from_millis(1));
            }
            let bundle = SnapshotBundle::load(&self.checkpoint).unwrap();
            std::fs::remove_file(&self.checkpoint).unwrap();
            let mut target = Fixture::new(CPUS as u8);
            target.vm.restore_snapshot_bundle(&bundle).unwrap();
            let saved = &target.vm;
            let memory = saved.guest_mem.memory();
            for (cpu, vcpu) in saved.vcpus.iter().enumerate() {
                let CpuState::X86_64(state) = vcpu.get_state().unwrap() else {
                    unreachable!()
                };
                let address = GuestAddress(COUNTERS + 8 * cpu as u64);
                let stored: u64 = memory.read_obj(address).unwrap();
                let offset = state.regs.rip - program_of(cpu);
                let expected = state.regs.rax - u64::from(offset == 3);
                assert_eq!(stored, expected, "CPU {cpu} at offset {offset}");
                let number = load32(memory, program_of(cpu) + NUMBER);
                assert_eq!(number, self.numbers[cpu], "CPU {cpu}");
            }
        }

        fn stop_at_a_breakpoint(&mut self) {
            let cpu = self.random_cpu();
            let addr = program_of(cpu);
            self.attach();
            self.send(GdbCommand::SetBreakpoint { addr });
            assert!(matches!(self.reply(), GdbResponse::Ok));
            for _ in 0..2 {
                self.send(GdbCommand::Continue);
                let GdbResponse::ThreadStop { signal: 5, index } = self.reply() else {
                    panic!("no stop at {addr:#x}");
                };
                assert_eq!(index, cpu);
            }
            if self.random(2) == 0 {
                self.send(GdbCommand::RemoveBreakpoint { addr });
                assert!(matches!(self.reply(), GdbResponse::Ok));
            }
            // Otherwise the end of the connection removes it.
            self.detach();
        }

        fn change_code(&mut self) {
            self.attach();
            for _ in 0..self.random(3) + 1 {
                self.write_number();
            }
            if self.random(2) == 0 {
                self.send(GdbCommand::Continue);
                self.wait_for_progress();
                self.send(GdbCommand::Interrupt);
                assert!(matches!(self.reply(), GdbResponse::ThreadStop { .. }));
                self.write_number();
            }
            self.detach();
        }

        fn step(&mut self) {
            self.attach();
            for _ in 0..self.random(5) + 1 {
                self.send(GdbCommand::Step);
                let reply = self.reply();
                assert!(matches!(reply, GdbResponse::ThreadStop { signal: 5, .. }));
            }
            self.detach();
        }

        fn run(mut self, rounds: u32) {
            for _ in 0..rounds {
                self.wait_for_progress();
                match self.random(12) {
                    // This takes long, see `CHECKPOINT_PATIENCE`.
                    0 => self.take_checkpoint(),
                    1..=4 => self.stop_at_a_breakpoint(),
                    5..=8 => self.change_code(),
                    _ => self.step(),
                }
            }
            self.wait_for_progress();
        }

        /// Connects as the server does, which drops the events of the connection
        /// before.
        fn attach_after_a_lost_connection(&self) {
            self.send(GdbCommand::Attach);
            while !matches!(self.reply(), GdbResponse::Attached) {}
        }

        /// Connections end at any moment of a step that they have requested.
        fn lose_connections(mut self, rounds: u32) {
            for _ in 0..rounds {
                self.attach_after_a_lost_connection();
                self.send(GdbCommand::Step);
                let delay = Duration::from_nanos(self.random(200_000));
                let start = Instant::now();
                while start.elapsed() < delay {
                    std::hint::spin_loop();
                }
                if self.random(2) == 0 {
                    self.send(GdbCommand::ConnectionClosed);
                } else {
                    self.attach_after_a_lost_connection();
                    self.send(GdbCommand::Threads);
                    let reply = self.reply();
                    assert!(matches!(reply, GdbResponse::Text(_)), "{reply:?}");
                    self.send(GdbCommand::ConnectionClosed);
                }
                self.wait_for_progress();
            }
        }
    }

    /// Runs `host` beside a VM with four CPUs in their loops.
    fn run_beside(host: impl FnOnce(Requests) + Send) {
        let mut fixture = Fixture::new(CPUS as u8);
        fixture.enter_long_mode();
        for cpu in 0..CPUS {
            fixture.write(program_of(cpu), &counting_loop(cpu));
        }
        let (debugger, channels) = create_channels();
        fixture.vm.gdb_channels = Some(channels);
        fixture.vm.snapshot_out = fixture.kernel.with_extension("rxc");
        let (console, input) = std::sync::mpsc::channel();
        let requests = Requests {
            memory: fixture.vm.guest_mem.memory().clone(),
            commands: debugger.cmd_tx,
            replies: debugger.resp_rx,
            console,
            checkpoint: fixture.vm.snapshot_out.clone(),
            numbers: [0; CPUS],
            random: 0x5eed_0000_0000_0001,
        };
        let mut console = Console::from_receiver(input);
        std::thread::scope(|scope| {
            let host = scope.spawn(move || host(requests));
            let result = fixture.vm.run_parallel(&mut console);
            host.join().unwrap();
            result.unwrap();
        });
    }

    /// Requests of the host reach CPUs that never leave their native loops. None
    /// is lost, none leaves a CPU stopped, and code that a debugger has changed
    /// is executed as soon as the CPUs run again.
    #[test]
    fn host_requests_interrupt_native_loops() {
        run_beside(|requests| requests.run(60));
    }

    /// A stop that a CPU reports after its connection has ended neither holds the
    /// machine nor reaches the next connection.
    #[test]
    fn a_stop_ends_with_its_connection() {
        run_beside(|requests| requests.lose_connections(300));
    }
}
