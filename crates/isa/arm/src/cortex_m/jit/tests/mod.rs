//! Native code against the interpreter.
//!
//! [`Pair`] holds two processors with equal registers and memory. One of them
//! compiles every address it jumps to at once; the other only interprets.
//! Both run the same number of steps, and everything is compared.

mod board;
mod calls;
mod census;
mod control;
mod devices;
mod encodings;
mod exclusive;
mod frames;
mod links;
mod memory;
mod runtime;
mod scattered;
mod semantics;
pub(in crate::cortex_m) mod stress;

use rax_model_arm::common::cpu::ArmCpu;
use rax_model_arm::common::memory::{ArmMemory, FlatMemory};

use super::{CHANGES_PER_REPORT, Jit, Stats};
use crate::cortex_m::cpu::run::Progress;
use crate::cortex_m::exception::number;
use crate::cortex_m::execute::XPSR_T;
use crate::cortex_m::system::scb::ccr;
use crate::cortex_m::{CortexMCpu, CortexMVariant};

const MEMORY_SIZE: usize = 0x1_0000;
/// Exception vectors, all of which point to [`HANDLER`].
const HANDLER: u32 = 0x0800;
const CODE: u32 = 0x1000;
/// The pages that hold no code.
const DATA: u32 = 0x4000;
const STACK: u32 = 0x9000;
const PROCESS_STACK: u32 = 0xA000;
const BKPT: u16 = 0xBE00;
const NOP: u16 = 0xBF00;

/// A small deterministic generator (xorshift64*).
#[derive(Clone)]
pub(in crate::cortex_m) struct Random(u64);

impl Random {
    /// The generator for `seed`, or another one with `RAX_A32_JIT_SEED`.
    pub fn new(seed: u64) -> Self {
        let offset = std::env::var("RAX_A32_JIT_SEED")
            .map_or(0, |offset| offset.parse::<u64>().expect("a decimal number"));
        println!("seed {seed:#x}, RAX_A32_JIT_SEED {offset}");
        Self::fixed(seed ^ offset << 32)
    }

    /// The generator for `seed`, for a test that knows its numbers.
    pub fn fixed(seed: u64) -> Self {
        Random(seed)
    }

    pub fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    pub fn below(&mut self, limit: u32) -> u32 {
        self.next() % limit
    }

    /// A register value: random, at a boundary, or an address in the data
    /// pages.
    fn value(&mut self) -> u32 {
        const EDGES: [u32; 16] = [
            0,
            1,
            2,
            3,
            31,
            32,
            33,
            0x7F,
            0x80,
            0xFF,
            0x7FFF_FFFF,
            0x8000_0000,
            0x8000_0001,
            0xFFFF_0000,
            0xFFFF_FFFE,
            0xFFFF_FFFF,
        ];
        match self.below(4) {
            0 => self.next(),
            1 => EDGES[self.below(16) as usize],
            2 => DATA + (self.below(0x4000) & !3),
            _ => DATA + self.below(0x4000),
        }
    }
}

/// Splits 32-bit encodings into halfwords.
fn wide(insn: u32) -> [u16; 2] {
    [(insn >> 16) as u16, insn as u16]
}

/// Drops the code of `cpu` and makes it compile every address at its first
/// use.
pub(in crate::cortex_m) fn compile_eagerly(cpu: &mut CortexMCpu) {
    let mut jit = Box::new(Jit::with_verification(false));
    jit.hot_arrivals = 1;
    if let Some(old) = &cpu.jit {
        jit.stats = old.stats;
    }
    cpu.jit = Some(jit);
    cpu.code = Default::default();
}

/// Makes `cpu` compile an address at the jump to it with the number
/// `arrivals`. Keeps its code and its addresses of RAM.
pub(in crate::cortex_m) fn compile_after(cpu: &mut CortexMCpu, arrivals: u32) {
    if let Some(jit) = &mut cpu.jit {
        jit.hot_arrivals = arrivals;
    }
}

/// Whether the last native run of `cpu` could write the page of `address`
/// without the memory object. `None` without native code.
pub(in crate::cortex_m) fn stores_directly(cpu: &mut CortexMCpu, address: u32) -> Option<bool> {
    let jit = cpu.jit.as_mut()?;
    Some(jit.tlb.write.host(address).is_some())
}

fn stats(cpu: &CortexMCpu) -> Stats {
    cpu.jit.as_ref().unwrap().stats
}

fn new_cpu(variant: CortexMVariant) -> CortexMCpu {
    new_cpu_with(variant, FlatMemory::new(0, MEMORY_SIZE))
}

/// A processor on `memory`, which has [`MEMORY_SIZE`] bytes at address 0.
fn new_cpu_with(variant: CortexMVariant, mut memory: impl ArmMemory + 'static) -> CortexMCpu {
    memory.write_u32(0, STACK).unwrap();
    for vector in 1..64 {
        memory.write_u32(4 * vector, HANDLER | 1).unwrap();
    }
    memory.write_u16(HANDLER.into(), BKPT).unwrap();
    let mut cpu = CortexMCpu::new(variant, Box::new(memory));
    cpu.reset();
    cpu.sp_process = PROCESS_STACK;
    cpu.set_pc(CODE.into());
    cpu
}

fn write_code(cpu: &mut CortexMCpu, address: u32, code: &[u16]) {
    let bytes: Vec<u8> = code.iter().flat_map(|half| half.to_le_bytes()).collect();
    cpu.memory_mut().write(address.into(), &bytes).unwrap();
}

/// Sets CCR.UNALIGN_TRP and CCR.DIV_0_TRP.
fn set_traps(cpu: &mut CortexMCpu, unaligned: bool, divide: bool) {
    let mut value = 0;
    if unaligned {
        value |= ccr::UNALIGN_TRP;
    }
    if divide {
        value |= ccr::DIV_0_TRP;
    }
    cpu.scb_mut().write(0x14, value);
}

/// Gives `cpu` random registers and flags, in a random mode.
pub(in crate::cortex_m) fn randomize(cpu: &mut CortexMCpu, random: &mut Random) {
    let handler = random.below(4) == 0;
    for register in &mut cpu.regs {
        *register = random.value();
    }
    cpu.lr = random.value();
    cpu.sp_main = STACK + (random.below(64) << 2);
    cpu.sp_process = PROCESS_STACK + (random.below(64) << 2);
    cpu.control = random.below(4) as u8;
    cpu.primask = random.below(4) == 0;
    cpu.faultmask = false;
    cpu.basepri = if random.below(4) == 0 {
        random.next() as u8
    } else {
        0
    };
    cpu.event_register = random.below(2) == 0;
    cpu.thread_mode = !handler;
    cpu.current_exception = if handler { number::SYS_TICK } else { 0 };
    cpu.active = [u64::from(handler) << number::SYS_TICK, 0, 0, 0, 0, 0, 0, 0];
    // N, Z, C, V, Q and GE.
    cpu.xpsr = XPSR_T | (random.next() & 0xF80F_0000) | u32::from(cpu.current_exception);
}

struct Pair {
    native: CortexMCpu,
    interpreted: CortexMCpu,
}

impl Pair {
    fn new(variant: CortexMVariant) -> Self {
        Self::of(new_cpu(variant), new_cpu(variant))
    }

    /// Two processors in the same state.
    fn of(mut native: CortexMCpu, mut interpreted: CortexMCpu) -> Self {
        compile_eagerly(&mut native);
        interpreted.jit = None;
        Pair {
            native,
            interpreted,
        }
    }

    /// A Cortex-M4 with `code` at [`CODE`].
    fn m4(code: &[u16]) -> Self {
        let mut pair = Self::new(CortexMVariant::CortexM4);
        pair.code(CODE, code);
        pair
    }

    fn both(&mut self, mut change: impl FnMut(&mut CortexMCpu)) {
        change(&mut self.native);
        change(&mut self.interpreted);
    }

    fn code(&mut self, address: u32, code: &[u16]) {
        self.both(|cpu| write_code(cpu, address, code));
    }

    fn set(&mut self, register: u8, value: u32) {
        self.both(|cpu| cpu.set_gpr(register, value.into()));
    }

    /// Resets both, fills the data pages with random bytes and puts `code` at
    /// [`CODE`], followed by BKPT. The registers are those of [`randomize`].
    fn prepare(&mut self, random: &mut Random, code: &[u16]) {
        let mut image = vec![0; MEMORY_SIZE];
        for (vector, entry) in image[..0x100].chunks_exact_mut(4).enumerate() {
            let value = if vector == 0 { STACK } else { HANDLER | 1 };
            entry.copy_from_slice(&value.to_le_bytes());
        }
        for word in image[DATA as usize..].chunks_exact_mut(4) {
            word.copy_from_slice(&random.next().to_le_bytes());
        }
        for bytes in image[HANDLER as usize..DATA as usize].chunks_exact_mut(2) {
            bytes.copy_from_slice(&BKPT.to_le_bytes());
        }
        for (bytes, half) in image[CODE as usize..].chunks_exact_mut(2).zip(code) {
            bytes.copy_from_slice(&half.to_le_bytes());
        }
        self.both(|cpu| {
            cpu.memory_mut().write(0, &image).unwrap();
            cpu.reset();
        });
        // Code that changes at the same address would be compiled more rarely.
        compile_eagerly(&mut self.native);
        self.randomize(random);
    }

    fn randomize(&mut self, random: &mut Random) {
        randomize(&mut self.interpreted, random);
        let registers = self.interpreted.snapshot();
        self.native.restore(registers);
    }

    /// Continues both at `address` with ITSTATE `it`.
    fn enter(&mut self, address: u32, it: u32) {
        self.both(|cpu| {
            cpu.set_pc(address.into());
            cpu.set_it_state(it);
        });
    }

    /// Runs both for at most `limit` steps and compares them.
    #[track_caller]
    fn run(&mut self, limit: u64) -> Progress {
        self.run_described(limit, || String::new())
    }

    /// [`Self::run`] with `context` in the message of a failure.
    #[track_caller]
    fn run_described(&mut self, limit: u64, context: impl Fn() -> String) -> Progress {
        let before = self.interpreted.snapshot();
        self.native.begin_run(None);
        let native = self.native.execute(limit, false);
        let interpreted = self.interpreted.execute(limit, false);
        let describe = |progress: &Progress| {
            (
                progress.steps,
                progress
                    .stop
                    .as_ref()
                    .map(|stop| (stop.before, stop.pc, stop.result.clone())),
            )
        };
        assert_eq!(
            describe(&native),
            describe(&interpreted),
            "progress (native left) from {before:x?} {}",
            context()
        );
        self.compare(&context);
        interpreted
    }

    #[track_caller]
    fn compare(&mut self, context: impl Fn() -> String) {
        assert_eq!(
            self.native.snapshot(),
            self.interpreted.snapshot(),
            "registers (native left) {}",
            context()
        );
        let native = memory_of(&self.native);
        let interpreted = memory_of(&self.interpreted);
        if native != interpreted {
            let address = (0..MEMORY_SIZE)
                .find(|&index| native[index] != interpreted[index])
                .unwrap();
            panic!(
                "memory at {address:#x}: native {:#x}, interpreted {:#x} {}",
                native[address],
                interpreted[address],
                context()
            );
        }
    }
}

fn memory_of(cpu: &CortexMCpu) -> Vec<u8> {
    let mut bytes = vec![0; MEMORY_SIZE];
    cpu.memory().read(0, &mut bytes).unwrap();
    bytes
}
