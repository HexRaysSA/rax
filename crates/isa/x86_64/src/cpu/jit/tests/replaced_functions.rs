//! A CPU replaces functions while another one compiles them, on both hosts.
//!
//! The writer stores through translations that it has looked up before the page
//! had code, so it does not know that it has to report its store. The reader
//! sees a flag that the writer sets behind the store, executes CPUID and calls
//! the function, as in the algorithm for cross-modifying code (Intel SDM Vol. 3A,
//! "Handling Self- and Cross-Modifying Code"). It must not execute the old one.
//!
//! `RAX_REPLACED_FUNCTIONS` is the number of replacements.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use rax_contracts::{VCpu, VcpuExit};
use rax_memory::code_pages::CodePageDirectory;
#[cfg(target_arch = "aarch64")]
use rax_memory::ordering::HostOrdering;
use vm_memory::{Bytes, GuestAddress, GuestMemory, GuestMemoryMmap};

use super::census::machine::{Machine, Mode};

const PAGE: u64 = 0x1000;
const READER: u64 = 0x10_0000;
const WRITER: u64 = 0x10_2000;
/// From the program of a CPU to the end of its stack, which is in a page without
/// code.
const STACK_DISTANCE: u64 = 0x5000;
/// A record of four 32-bit flags for each function: whether it exists, whether
/// it is replaced, whether the reader has finished with it, and whether the
/// writer has to replace it.
const RECORDS: u64 = 0x10_8000;
const RECORD_SIZE: u64 = 16;
const EXISTS: u64 = 0;
const IS_REPLACED: u64 = 4;
const IS_FINISHED: u64 = 8;
const IS_REQUESTED: u64 = 12;
/// One function at the start of each page.
const FUNCTIONS: u64 = 0x20_0000;
/// Functions of one pair of CPUs.
const COUNT: u64 = 448;

/// Divisions in a pass of the writer. It looks for requests of other CPUs
/// between the passes only, and a pass takes longer than the comparison with
/// which a compilation ends.
const PASS_LENGTH: usize = 400;

/// XOR EAX, EAX; CPUID.
const CPUID: [u8; 4] = [0x31, 0xC0, 0x0F, 0xA2];
/// CALL R12.
const CALL: [u8; 3] = [0x41, 0xFF, 0xD4];
/// ADD R12, 1000h; ADD R13, 10h; DEC R14D.
const NEXT_FUNCTION: [u8; 14] = [
    0x49, 0x81, 0xC4, 0x00, 0x10, 0x00, 0x00, 0x49, 0x83, 0xC5, 0x10, 0x41, 0xFF, 0xCE,
];
const HLT: u8 = 0xF4;

/// Second bytes of JZ and JNZ with a displacement of 32 bits.
const JZ: u8 = 0x84;
const JNZ: u8 = 0x85;

/// Append a conditional jump to the instruction at `target`.
fn jump_back(code: &mut Vec<u8>, condition: u8, target: usize) {
    let distance = target as i32 - (code.len() as i32 + 6);
    code.extend([0x0F, condition]);
    code.extend(distance.to_le_bytes());
}

/// Calls each function until it is replaced, and once more behind CPUID. Counts
/// in R15 how often that call returned the old number.
fn reader_code() -> Vec<u8> {
    let mut code = Vec::new();
    // L: MOV EAX, [R13]; TEST EAX, EAX; JZ L
    code.extend([0x41, 0x8B, 0x45, EXISTS as u8, 0x85, 0xC0]);
    jump_back(&mut code, JZ, 0);
    // C: MOV EBP, [R13+4]; CALL R12; TEST EBP, EBP; JZ C
    let call = code.len();
    code.extend([0x41, 0x8B, 0x6D, IS_REPLACED as u8]);
    code.extend(CALL);
    code.extend([0x85, 0xED]);
    jump_back(&mut code, JZ, call);
    code.extend(CPUID);
    code.extend(CALL);
    // CMP EAX, 2; JZ +3; INC R15D; MOV DWORD PTR [R13+8], 1
    code.extend([0x83, 0xF8, 0x02, 0x74, 0x03, 0x41, 0xFF, 0xC7]);
    code.extend([0x41, 0xC7, 0x45, IS_FINISHED as u8, 1, 0, 0, 0]);
    code.extend(NEXT_FUNCTION);
    jump_back(&mut code, JNZ, 0);
    code.push(HLT);
    code
}

/// Writes each function and replaces it behind the pass in which it finds the
/// request.
fn writer_code() -> Vec<u8> {
    // The function is 3 times NOP; MOV EAX, 1; RET.
    // MOV DWORD PTR [R12], B8909090h; MOV DWORD PTR [R12+4], 1
    let mut code = vec![0x41, 0xC7, 0x04, 0x24, 0x90, 0x90, 0x90, 0xB8];
    code.extend([0x41, 0xC7, 0x44, 0x24, 4, 1, 0, 0, 0]);
    // MOV DWORD PTR [R12+8], C3h; MOV DWORD PTR [R13], 1
    code.extend([0x41, 0xC7, 0x44, 0x24, 8, 0xC3, 0, 0, 0]);
    code.extend([0x41, 0xC7, 0x45, EXISTS as u8, 1, 0, 0, 0]);
    let pass = code.len();
    // DIV R8D. The remainder is less than R8D, so that the next one is possible.
    // Both hosts divide 64 bits by 32 without a helper, which would look for
    // requests of other CPUs.
    code.extend([0x41, 0xF7, 0xF0].repeat(PASS_LENGTH));
    // Store 2 to the number in the function if there is a request, and otherwise
    // to other data of the page, which stays in the TLB of the CPU:
    // LEA RDI, [R12+804h]; LEA RSI, [R12+4]; MOV ECX, [R13+12]
    code.extend([0x49, 0x8D, 0xBC, 0x24, 0x04, 0x08, 0x00, 0x00]);
    code.extend([0x49, 0x8D, 0x74, 0x24, 0x04]);
    code.extend([0x41, 0x8B, 0x4D, IS_REQUESTED as u8]);
    // TEST ECX, ECX; CMOVNZ RDI, RSI; MOV DWORD PTR [RDI], 2; JZ pass
    code.extend([0x85, 0xC9, 0x48, 0x0F, 0x45, 0xFE]);
    code.extend([0xC7, 0x07, 2, 0, 0, 0]);
    jump_back(&mut code, JZ, pass);
    // MOV DWORD PTR [R13+4], 1; F: MOV EAX, [R13+8]; TEST EAX, EAX; JZ F
    code.extend([0x41, 0xC7, 0x45, IS_REPLACED as u8, 1, 0, 0, 0]);
    let finished = code.len();
    code.extend([0x41, 0x8B, 0x45, IS_FINISHED as u8, 0x85, 0xC0]);
    jump_back(&mut code, JZ, finished);
    code.extend(NEXT_FUNCTION);
    jump_back(&mut code, JNZ, 0);
    code.push(HLT);
    code
}

/// Pseudorandom numbers (xorshift).
struct Random(u64);

impl Random {
    fn below(&mut self, limit: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) % limit
    }
}

/// When the writer gets the request to replace a function.
enum Moment {
    /// When the reader marks the page as code.
    Mark,
    /// Some time behind that.
    BehindMark(Duration),
    /// Some time behind the first call.
    BehindCall(Duration),
}

impl Moment {
    fn choose(random: &mut Random) -> Self {
        match random.below(8) {
            0 => Self::BehindMark(Duration::from_nanos(random.below(60_000))),
            1 => Self::BehindCall(Duration::from_nanos(random.below(300_000))),
            _ => Self::Mark,
        }
    }
}

/// Let one CPU replace [`COUNT`] functions of another one. Returns how often the
/// reader executed the old function, how many functions were replaced behind
/// their compilation, and how many of these stores the writer did not report.
fn run_pair(random: &mut Random) -> [u64; 3] {
    let memory = Arc::clone(&Machine::new(Mode::Long).memory);
    let write = |code: &[u8], address: u64| {
        memory.write_slice(code, GuestAddress(address)).unwrap();
    };
    write(&reader_code(), READER);
    write(&writer_code(), WRITER);
    let directory = CodePageDirectory::for_memory(&memory);
    let load = |address: u64| -> u32 {
        let address = GuestAddress(address);
        memory.load(address, Ordering::Acquire).unwrap()
    };

    let has_failed = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let threads = [READER, WRITER].map(|entry| {
            let (memory, has_failed) = (&memory, &has_failed);
            scope.spawn(move || run_cpu(memory, entry, has_failed))
        });
        let wait_until = |condition: &dyn Fn() -> bool| {
            while !condition() && !has_failed.load(Ordering::Relaxed) {
                std::hint::spin_loop();
            }
        };
        let (mut compiled, mut unreported) = (0, 0);
        for index in 0..COUNT {
            let record = RECORDS + index * RECORD_SIZE;
            let page = GuestAddress(FUNCTIONS + index * PAGE);
            let page = memory.get_host_address(page).unwrap() as usize;
            let has_code = || directory.is_code_page(page);
            wait_until(&|| load(record + EXISTS) != 0);
            let begin = Instant::now();
            match Moment::choose(random) {
                Moment::Mark => wait_until(&has_code),
                Moment::BehindMark(delay) => {
                    wait_until(&has_code);
                    let mark = Instant::now();
                    wait_until(&|| mark.elapsed() >= delay);
                }
                Moment::BehindCall(delay) => wait_until(&|| begin.elapsed() >= delay),
            }
            let epoch = has_code().then(|| directory.page_write_epoch(page));
            let request = GuestAddress(record + IS_REQUESTED);
            memory.store(1u32, request, Ordering::Release).unwrap();
            wait_until(&|| load(record + IS_FINISHED) != 0);
            if let Some(epoch) = epoch {
                compiled += 1;
                unreported += u64::from(directory.page_write_epoch(page) == epoch);
            }
        }
        let [reader, writer] = threads.map(|thread| thread.join().expect("a CPU runs"));
        assert_eq!(writer.cpu.regs.r14, 0, "the writer has finished");
        [reader.cpu.regs.r15, compiled, unreported]
    })
}

/// Run the program at `entry` until it halts.
fn run_cpu(memory: &Arc<GuestMemoryMmap>, entry: u64, has_failed: &AtomicBool) -> Machine {
    /// Ends the observation if the thread panics.
    struct Guard<'a>(&'a AtomicBool);
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            if std::thread::panicking() {
                self.0.store(true, Ordering::Relaxed);
            }
        }
    }

    let _guard = Guard(has_failed);
    let mut machine = Machine::with_memory(Mode::Long, Arc::clone(memory));
    let cpu = &mut machine.cpu;
    // The start of `run` must not hide a store that nobody has observed.
    cpu.set_owner_reports_stores(true);
    #[cfg(target_arch = "aarch64")]
    {
        cpu.mmu.set_host_ordering(HostOrdering::AcquireRelease);
        // The interpreter cannot repeat what the other thread observed.
        cpu.jit_host.verify = false;
    }
    let regs = &mut cpu.regs;
    (regs.rip, regs.r12, regs.r13, regs.r14, regs.r15) = (entry, FUNCTIONS, RECORDS, COUNT, 0);
    // The divisor and the first dividend of the writer.
    (regs.r8, regs.rdx) = (0x9E37_79B9_7F4A_7C15, 1);
    regs.rsp = entry + STACK_DISTANCE;
    while !cpu.halted {
        // The run loop also returns `Hlt` at the end of a time slice.
        let exit = cpu.run().unwrap();
        assert!(matches!(exit, VcpuExit::Hlt), "{exit:?}");
    }
    machine
}

#[test]
fn a_function_that_another_cpu_replaces_does_not_run_again() {
    let replacements = std::env::var("RAX_REPLACED_FUNCTIONS")
        .map_or(COUNT, |number| number.parse().expect("a number"));
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    let pairs = replacements.div_ceil(COUNT);
    let (mut stale, mut compiled, mut unreported) = (0, 0, 0);
    for _ in 0..pairs {
        let counts = run_pair(&mut random);
        stale += counts[0];
        compiled += counts[1];
        unreported += counts[2];
    }
    let total = pairs * COUNT;
    eprintln!(
        "{total} functions, {compiled} of them replaced behind their compilation, \
         {unreported} without a report"
    );
    assert_eq!(stale, 0, "old functions of {total}");
    assert!(compiled > total / 2, "only {compiled} of {total}");
    assert_ne!(unreported, 0, "the writer knows about the code");
}
