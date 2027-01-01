//! Requests of other threads to a CPU that runs: changes of the address space,
//! which the CPU answers itself, and everything else, which ends its run.
//!
//! Instruction bytes were produced with `llvm-mc`, as those of the parent module.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use rax_core::sync::{VcpuKick, kick_bits};
use rax_isa_riscv::RiscVConfig;
use rax_model_arm::common::cpu::ArmCpu;
use rax_user_core::mm::{AddressSpace, Mapping, PAGE_SIZE, Perms, SpaceConfig};

use super::{
    A32Exit, A32UserCpu, A64Exit, A64UserCpu, CODE, RESERVED_PHYS, RvExit, RvUserCpu, X86Exit,
    X86UserCpu, words,
};

const RW: Perms = Perms::READ.union(Perms::WRITE);
/// A word that says which contents of [`STORAGE`] were the last ones.
const FLAG: u64 = 0x2_0000;
const STORAGE: u64 = 0x10_0000;
const FINISHED: u32 = 1 << 31;

/// Native code needs many minutes for this number of instructions.
const FOREVER: u64 = 1 << 42;

/// Longest time between a call and its answer.
const PATIENCE: Duration = Duration::from_secs(20);

/// Multiplications in front of the two loads. They keep the loop away from its
/// branch, where native code looks for requests.
const LONG_FILLER: usize = 200;

/// With so few of them, the native code of all guests but AArch64 translates the
/// pages in front of the loop and keeps the translations for many iterations.
const SHORT_FILLER: usize = 2;

/// How a run has ended.
#[derive(Debug, PartialEq, Eq)]
enum End {
    /// The budget is spent or another thread has called.
    Yield,
    /// The system call after the loop.
    Finished,
}

/// The thread of one guest that executes a program at [`CODE`].
trait Thread: Send + Sized {
    const NAME: &'static str;

    /// ```text
    /// loop:   multiply                  ; `filler` times
    ///         flag = [FLAG]
    ///         load barrier
    ///         value = [STORAGE]
    ///         if value != 0 && value < flag goto end
    ///         if flag < FINISHED goto loop
    /// end:    system call
    /// ```
    fn observer(filler: usize) -> Vec<u8>;

    /// An instruction that branches to itself.
    fn endless_loop() -> Vec<u8>;

    fn new(space: &AddressSpace) -> Self;

    fn kick(&self) -> &Arc<VcpuKick>;

    /// The exit and, where the adapter tells it, the number of instructions.
    fn run(&mut self, budget: u64) -> (End, Option<u64>);

    /// The last flag of the observer.
    fn flag(&self) -> u32;

    /// The last value of the observer.
    fn value(&self) -> u32;
}

impl Thread for A64UserCpu {
    const NAME: &'static str = "aarch64";

    fn observer(filler: usize) -> Vec<u8> {
        let mut program = vec![0x9b0a_7d29; filler]; // mul x9, x9, x10
        let back = distance(filler + 6) & 0x3fff;
        program.extend([
            0xb940_01a5, // ldr w5, [x13]
            0xd503_39bf, // dmb ishld
            0xb940_01c6, // ldr w6, [x14]
            0x3400_0066, // cbz w6, .+12
            0x6b05_00df, // cmp w6, w5
            0x5400_0043, // b.lo .+8
        ]);
        program.push(0x36f8_0005 | back << 5); // tbz w5, #31, loop
        program.push(0xd400_0001); // svc #0
        words(&program)
    }

    fn endless_loop() -> Vec<u8> {
        words(&[0x1400_0000]) // b .
    }

    fn new(space: &AddressSpace) -> Self {
        let mut cpu = Self::new(space);
        cpu.core_mut().set_pc(CODE);
        for (register, value) in [(9, 3), (10, 5), (13, FLAG), (14, STORAGE)] {
            cpu.core_mut().set_x(register, value);
        }
        cpu
    }

    fn kick(&self) -> &Arc<VcpuKick> {
        self.kick()
    }

    fn run(&mut self, budget: u64) -> (End, Option<u64>) {
        let (exit, retired) = self.run_retired(budget);
        let end = match exit {
            A64Exit::Yield => End::Yield,
            A64Exit::Svc { imm: 0, .. } => End::Finished,
            exit => panic!("{exit:?}"),
        };
        (end, Some(retired))
    }

    fn flag(&self) -> u32 {
        self.core().get_x(5) as u32
    }

    fn value(&self) -> u32 {
        self.core().get_x(6) as u32
    }
}

impl Thread for A32UserCpu {
    const NAME: &'static str = "arm";

    fn observer(filler: usize) -> Vec<u8> {
        let mut program = vec![0xe001_0291; filler]; // mul r1, r1, r2
        // The PC is two instructions ahead.
        let back = distance(filler + 8 + 2) & 0x00ff_ffff;
        program.extend([
            0xe598_5000, // ldr r5, [r8]
            0xf57f_f05b, // dmb ish
            0xe599_6000, // ldr r6, [r9]
            0xe356_0000, // cmp r6, #0
            0x0a00_0001, // beq .+12
            0xe156_0005, // cmp r6, r5
            0x3a00_0001, // blo .+12
            0xe355_0000, // cmp r5, #0
        ]);
        program.push(0x5a00_0000 | back); // bpl loop
        program.push(0xef00_0000); // svc #0
        words(&program)
    }

    fn endless_loop() -> Vec<u8> {
        words(&[0xeaff_fffe]) // b .
    }

    fn new(space: &AddressSpace) -> Self {
        let mut cpu = Self::new(space);
        cpu.set_pc(CODE);
        for (register, value) in [(1, 3), (2, 5), (8, FLAG as u32), (9, STORAGE as u32)] {
            cpu.core_mut().regs[register] = value;
        }
        cpu
    }

    fn kick(&self) -> &Arc<VcpuKick> {
        self.kick()
    }

    fn run(&mut self, budget: u64) -> (End, Option<u64>) {
        let end = match self.run(budget) {
            A32Exit::Yield => End::Yield,
            A32Exit::Svc { imm: 0, .. } => End::Finished,
            exit => panic!("{exit:?}"),
        };
        (end, None)
    }

    fn flag(&self) -> u32 {
        self.core().regs[5]
    }

    fn value(&self) -> u32 {
        self.core().regs[6]
    }
}

impl Thread for RvUserCpu {
    const NAME: &'static str = "riscv64";

    fn observer(filler: usize) -> Vec<u8> {
        let mut program = vec![0x02a4_84b3; filler]; // mul x9, x9, x10
        let back = distance(4 * (filler + 5));
        // Bits 12 and 10:5 of the distance, and its bits 4:1 and 11.
        let high = (back >> 12 & 1) << 31 | (back >> 5 & 0x3f) << 25;
        let low = (back >> 1 & 0xf) << 8 | (back >> 11 & 1) << 7;
        program.extend([
            0x0006_a283, // lw x5, (x13)
            0x0220_000f, // fence r, r
            0x0007_2303, // lw x6, (x14)
            0x0003_0463, // beqz x6, .+8
            0x0053_6463, // bltu x6, x5, .+8
        ]);
        program.push(0x0002_d063 | high | low); // bgez x5, loop
        program.push(0x0000_0073); // ecall
        words(&program)
    }

    fn endless_loop() -> Vec<u8> {
        words(&[0x0000_006f]) // j .
    }

    fn new(space: &AddressSpace) -> Self {
        let mut cpu = Self::new(space, RiscVConfig::rv64gc());
        cpu.core_mut().set_pc(CODE);
        for (register, value) in [(9, 3), (10, 5), (13, FLAG), (14, STORAGE)] {
            cpu.core_mut().set_x(register, value);
        }
        cpu
    }

    fn kick(&self) -> &Arc<VcpuKick> {
        self.kick()
    }

    fn run(&mut self, budget: u64) -> (End, Option<u64>) {
        let end = match self.run(budget) {
            RvExit::Yield => End::Yield,
            RvExit::Ecall { .. } => End::Finished,
            exit => panic!("{exit:?}"),
        };
        (end, None)
    }

    fn flag(&self) -> u32 {
        self.core().x(5) as u32
    }

    fn value(&self) -> u32 {
        self.core().x(6) as u32
    }
}

impl Thread for X86UserCpu {
    const NAME: &'static str = "x86_64";

    fn observer(filler: usize) -> Vec<u8> {
        let mut program = [0x48, 0x0f, 0xaf, 0xc3].repeat(filler); // imul rax, rbx
        program.extend([
            0x44, 0x8b, 0x06, // mov r8d, [rsi]
            0x8b, 0x17, // mov edx, [rdi]
            0x85, 0xd2, // test edx, edx
            0x74, 0x05, // je .+7
            0x44, 0x39, 0xc2, // cmp edx, r8d
            0x72, 0x09, // jb .+11
            0x45, 0x85, 0xc0, // test r8d, r8d
            0x0f, 0x89, // jns loop
        ]);
        let end = program.len() + 4;
        program.extend(distance(end).to_le_bytes());
        program.extend([0x0f, 0x05]); // syscall, which changes rcx and r11
        program
    }

    fn endless_loop() -> Vec<u8> {
        vec![0xeb, 0xfe] // jmp .
    }

    fn new(space: &AddressSpace) -> Self {
        let mut cpu = Self::new(space);
        let regs = cpu.vcpu_mut().user_regs_mut();
        regs.rip = CODE;
        (regs.rax, regs.rbx) = (3, 5);
        (regs.rsi, regs.rdi) = (FLAG, STORAGE);
        // Unlike the other adapters, this one leaves it to the scheduler.
        space.register_kick(cpu.kick());
        cpu
    }

    fn kick(&self) -> &Arc<VcpuKick> {
        self.kick()
    }

    fn run(&mut self, budget: u64) -> (End, Option<u64>) {
        let (exit, retired) = self.run_budget_retired(budget);
        let end = match exit {
            X86Exit::Yield => End::Yield,
            X86Exit::Syscall { .. } => End::Finished,
            exit => panic!("{exit:?}"),
        };
        (end, Some(retired))
    }

    fn flag(&self) -> u32 {
        self.vcpu().user_regs().r8 as u32
    }

    fn value(&self) -> u32 {
        self.vcpu().user_regs().rdx as u32
    }
}

/// The distance of a branch back.
fn distance(back: usize) -> u32 {
    (back as u32).wrapping_neg()
}

fn space(program: &[u8]) -> AddressSpace {
    let space = AddressSpace::new(SpaceConfig {
        va_limit: 1 << 32,
        // A frame is not used again until the thread leaves its pinned section.
        arena_bytes: 32 << 20,
        reserved_phys: RESERVED_PHYS.to_vec(),
    })
    .unwrap();
    let mapping = Mapping::anonymous(Perms::READ | Perms::EXEC);
    space.map(CODE, PAGE_SIZE, mapping).unwrap();
    space.write_raw(CODE, program).unwrap();
    for address in [FLAG, STORAGE] {
        space
            .map(address, PAGE_SIZE, Mapping::anonymous(RW))
            .unwrap();
    }
    space
}

/// Ends the thread that runs when the test fails.
struct Finish<'a>(&'a AddressSpace, &'a Arc<VcpuKick>);

impl Drop for Finish<'_> {
    fn drop(&mut self) {
        self.0.write(FLAG, &FINISHED.to_le_bytes()).unwrap();
        if std::thread::panicking() {
            self.1.raise(kick_bits::STOP);
        }
    }
}

/// Another thread replaces a page, writes to the new page and announces it. A
/// thread that has seen the announcement does not see the old page any more,
/// though it uses the page all the time and nothing ends its run.
fn a_replaced_page_is_gone_when_the_call_returns<T: Thread>(filler: usize) {
    const REPLACEMENTS: u32 = 3000;
    let space = space(&T::observer(filler));
    let mut thread = T::new(&space);
    // The thread that replaces the page has a CPU as well. `RAX_JIT_VERIFY`
    // compares a run only while no other CPU can change the memory.
    let _caller = T::new(&space);
    let kick = thread.kick().clone();
    let participant = space.ebr_domain().register();
    participant.set_kick(&kick);
    let has_seen = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let runner = scope.spawn(|| {
            // An x86 CPU asks the thread whether others can change the memory.
            let _ordering = rax_user_core::sched::run_guest(None, true);
            // Long enough to compile the loop.
            let (end, _) = thread.run(2_000_000);
            has_seen.store(true, Ordering::Release);
            if end == End::Yield {
                let _pin = participant.pin();
                let (end, _) = thread.run(FOREVER);
                assert_eq!(end, End::Finished, "{}: the run was ended", T::NAME);
            }
            (thread.flag(), thread.value())
        });
        {
            let _finish = Finish(&space, &kick);
            while !has_seen.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(5));
            for number in 1..=REPLACEMENTS {
                if runner.is_finished() {
                    break;
                }
                let mapping = Mapping::anonymous(RW);
                space.map(STORAGE, PAGE_SIZE, mapping).unwrap();
                space.write(STORAGE, &number.to_le_bytes()).unwrap();
                space.write(FLAG, &number.to_le_bytes()).unwrap();
                // The next replacement meets the loop at another place.
                for _ in 0..number % 64 * 16 {
                    std::hint::spin_loop();
                }
            }
        }
        let (flag, value) = runner.join().unwrap();
        assert_eq!(
            flag,
            FINISHED,
            "{}: the page of number {value} was used after number {flag}",
            T::NAME
        );
    });
}

#[test]
fn a_replaced_page_is_gone_when_the_call_returns_aarch64() {
    a_replaced_page_is_gone_when_the_call_returns::<A64UserCpu>(LONG_FILLER);
}

#[test]
fn a_replaced_page_is_gone_when_the_call_returns_arm() {
    a_replaced_page_is_gone_when_the_call_returns::<A32UserCpu>(LONG_FILLER);
}

#[test]
fn a_replaced_page_is_gone_when_the_call_returns_riscv64() {
    a_replaced_page_is_gone_when_the_call_returns::<RvUserCpu>(LONG_FILLER);
}

#[test]
fn a_replaced_page_is_gone_when_the_call_returns_x86_64() {
    a_replaced_page_is_gone_when_the_call_returns::<X86UserCpu>(LONG_FILLER);
}

#[test]
fn a_short_loop_does_not_keep_a_replaced_page_aarch64() {
    a_replaced_page_is_gone_when_the_call_returns::<A64UserCpu>(SHORT_FILLER);
}

#[test]
fn a_short_loop_does_not_keep_a_replaced_page_arm() {
    a_replaced_page_is_gone_when_the_call_returns::<A32UserCpu>(SHORT_FILLER);
}

#[test]
fn a_short_loop_does_not_keep_a_replaced_page_riscv64() {
    a_replaced_page_is_gone_when_the_call_returns::<RvUserCpu>(SHORT_FILLER);
}

#[test]
fn a_short_loop_does_not_keep_a_replaced_page_x86_64() {
    a_replaced_page_is_gone_when_the_call_returns::<X86UserCpu>(SHORT_FILLER);
}

/// A thread that maps, uses and unmaps memory of its own interrupts none of the
/// others, unless they have used the memory.
fn a_change_of_other_memory_calls_nobody<T: Thread>() {
    const OTHER: u64 = 0x40_0000;
    let space = space(&T::observer(LONG_FILLER));
    let mut thread = T::new(&space);
    space.write(FLAG, &FINISHED.to_le_bytes()).unwrap();
    for has_run in [false, true] {
        if has_run {
            assert_eq!(thread.run(100_000).0, End::Finished, "{}", T::NAME);
        }
        thread.kick().take_all();
        for _ in 0..3 {
            space
                .map(OTHER, 16 * PAGE_SIZE, Mapping::anonymous(RW))
                .unwrap();
            space.write(OTHER, &[1; 2 * PAGE_SIZE as usize]).unwrap();
            space.protect(OTHER, PAGE_SIZE, Perms::READ).unwrap();
            space.discard(OTHER, 2 * PAGE_SIZE).unwrap();
            space.write(OTHER + PAGE_SIZE, &[1]).unwrap();
            space.unmap(OTHER, 16 * PAGE_SIZE).unwrap();
        }
        assert_eq!(thread.kick().take_all(), 0, "{}", T::NAME);
        // The program loads from the storage.
        space.write(STORAGE, &[0]).unwrap();
        space.discard(STORAGE, PAGE_SIZE).unwrap();
        let expected = if has_run { kick_bits::TLB } else { 0 };
        assert_eq!(thread.kick().take_all(), expected, "{}", T::NAME);
    }
}

#[test]
fn a_change_of_other_memory_calls_nobody_on_each_guest() {
    a_change_of_other_memory_calls_nobody::<A64UserCpu>();
    a_change_of_other_memory_calls_nobody::<A32UserCpu>();
    a_change_of_other_memory_calls_nobody::<RvUserCpu>();
    a_change_of_other_memory_calls_nobody::<X86UserCpu>();
}

/// A signal, a debugger or the end of the process gets the thread out of a loop
/// that calls nobody, and out of the interpreter.
fn a_call_of_another_thread_ends_the_run<T: Thread>() {
    let space = space(&T::endless_loop());
    let mut thread = T::new(&space);
    let kick = thread.kick().clone();
    for request in [
        kick_bits::SIGNAL,
        kick_bits::DEBUG,
        kick_bits::STOP,
        kick_bits::QUIESCE,
    ] {
        let elapsed = std::thread::scope(|scope| {
            let runner = scope.spawn(|| assert_eq!(thread.run(FOREVER).0, End::Yield));
            std::thread::sleep(Duration::from_millis(20));
            // Changes of memory do not concern the scheduler. A busy host can
            // take a long time to run the thread that answers.
            kick.raise(kick_bits::TLB | kick_bits::SMC);
            let start = Instant::now();
            while kick.peek() != 0 && !runner.is_finished() && start.elapsed() < PATIENCE {
                std::thread::sleep(Duration::from_millis(1));
            }
            std::thread::sleep(Duration::from_millis(20));
            // A failed assertion in front of the request would wait forever for
            // the end of the run.
            let (unanswered, has_ended) = (kick.peek(), runner.is_finished());
            let start = Instant::now();
            kick.raise(request);
            runner.join().unwrap();
            assert!(!has_ended, "{}: {request:#x}", T::NAME);
            assert_eq!(unanswered, 0, "{}: {request:#x}", T::NAME);
            start.elapsed()
        });
        let is_prompt = elapsed < PATIENCE;
        assert!(is_prompt, "{}: {elapsed:?}", T::NAME);
        // It stays until the scheduler takes it. Until then, each run makes
        // progress by one instruction at most.
        for budget in [1, 1000] {
            assert_eq!(kick.peek(), request, "{}", T::NAME);
            let (end, retired) = thread.run(budget);
            assert_eq!(end, End::Yield, "{}", T::NAME);
            assert!(retired.unwrap_or(0) <= 1, "{}: {retired:?}", T::NAME);
            assert!(budget != 1 || retired.unwrap_or(1) == 1, "{}", T::NAME);
        }
        assert_eq!(kick.take_all(), request, "{}", T::NAME);
        let (end, retired) = thread.run(1000);
        assert_eq!(
            (end, retired.unwrap_or(1000)),
            (End::Yield, 1000),
            "{}",
            T::NAME
        );
    }
}

#[test]
fn a_call_of_another_thread_ends_the_run_on_each_guest() {
    a_call_of_another_thread_ends_the_run::<A64UserCpu>();
    a_call_of_another_thread_ends_the_run::<A32UserCpu>();
    a_call_of_another_thread_ends_the_run::<RvUserCpu>();
    a_call_of_another_thread_ends_the_run::<X86UserCpu>();
}
