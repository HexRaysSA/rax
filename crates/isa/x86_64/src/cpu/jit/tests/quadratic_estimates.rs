//! Results of `VEXP2`, `VRCP28` and `VRSQRT28` for many operands. Every element of
//! a result depends on one element of the operand only, so a loop over an array
//! compares native code with the functions of the interpreter.

use super::super::profile::InsnClass;
use super::census::differential::Random;
use super::census::machine::{Machine, Mode};
use rax_contracts::{VCpu, VcpuExit};
use rax_smir_interpreter::interpret::SmirInterpreter;
use vm_memory::{Bytes, GuestAddress};

const SEED: u64 = 0x6573_7469;
/// Bytes of the array that one run of the loop replaces by its results.
const ARRAY_BYTES: usize = 0x10_0000;
/// Bits of the argument of a function below the number of its segment.
const POSITION_BITS: u32 = 22;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Function {
    Power,
    Reciprocal,
    ReciprocalRoot,
}

#[derive(Clone, Copy, Debug)]
struct Operation {
    function: Function,
    /// Whether the elements are FP64 numbers.
    wide: bool,
}

const OPERATIONS: [Operation; 6] = {
    use Function::{Power, Reciprocal, ReciprocalRoot};
    const fn operation(function: Function, wide: bool) -> Operation {
        Operation { function, wide }
    }
    [
        operation(Power, false),
        operation(Power, true),
        operation(Reciprocal, false),
        operation(Reciprocal, true),
        operation(ReciprocalRoot, false),
        operation(ReciprocalRoot, true),
    ]
};

impl Operation {
    fn element_bytes(self) -> usize {
        if self.wide { 8 } else { 4 }
    }

    fn fraction_bits(self) -> u32 {
        if self.wide { 52 } else { 23 }
    }

    fn exponents(self) -> u64 {
        if self.wide { 1 << 11 } else { 1 << 8 }
    }

    /// Bits of the argument of the function. The significand depends on nothing
    /// else, except that it is exact for powers of two.
    fn argument_bits(self) -> u32 {
        POSITION_BITS
            + match self.function {
                Function::Power => 6,
                Function::Reciprocal => 8,
                Function::ReciprocalRoot => 9,
            }
    }

    fn reference(self, bits: u64) -> u64 {
        match self.function {
            Function::Power => SmirInterpreter::x86_exp2_approx(bits, self.wide),
            Function::Reciprocal => SmirInterpreter::x86_approx28(bits, self.wide, false),
            Function::ReciprocalRoot => SmirInterpreter::x86_approx28(bits, self.wide, true),
        }
    }

    /// An operand with `argument`, and with the integer part or the exponent that
    /// `scale` selects.
    fn operand(self, argument: u64, scale: u64) -> u64 {
        if self.function == Function::Power {
            // The highest and lowest powers are infinite and zero.
            let magnitudes = if self.wide { 1030 } else { 130 };
            let integer = (scale % (2 * magnitudes)) as i64 - magnitudes as i64;
            let fraction = argument as f64 / (1u64 << self.argument_bits()) as f64;
            let number = integer as f64 + fraction;
            return if self.wide {
                number.to_bits()
            } else {
                (number as f32).to_bits().into()
            };
        }
        const FRACTION_BITS: u32 = 30;
        let digits = if self.wide {
            argument << (52 - FRACTION_BITS)
        } else {
            argument >> (FRACTION_BITS - 23)
        };
        let mut exponent = scale % self.exponents();
        if self.function == Function::ReciprocalRoot {
            // The argument contains the lowest bit of the exponent.
            exponent &= !1;
        }
        digits + (exponent << self.fraction_bits())
    }

    /// Replace the vectors at RSI by their results, RCX times.
    fn code(self) -> Vec<u8> {
        let opcode = match self.function {
            Function::Power => 0xC8,
            Function::Reciprocal => 0xCA,
            Function::ReciprocalRoot => 0xCC,
        };
        let width = if self.wide { 0xFD } else { 0x7D };
        let instructions: [&[u8]; 7] = [
            &[0x62, 0xF1, 0xFE, 0x48, 0x6F, 0x0E], // vmovdqu64 zmm1, [rsi]
            &[0x62, 0xF2, width, 0x48, opcode, 0xD1], // the operation, zmm2, zmm1
            &[0x62, 0xF1, 0xFE, 0x48, 0x7F, 0x16], // vmovdqu64 [rsi], zmm2
            &[0x48, 0x83, 0xC6, 0x40],             // add rsi, 64
            &[0xFF, 0xC9],                         // dec ecx
            &[0x75, 0xE6],                         // jnz to the start
            &[0xF4],                               // hlt
        ];
        instructions.concat()
    }
}

/// A guest with the loop of one operation.
struct Guest {
    operation: Operation,
    machine: Machine,
    pc: u64,
    compared: u64,
}

impl Guest {
    fn new(operation: Operation) -> Self {
        let mut machine = Machine::new(Mode::Long);
        let pc = machine.load(&operation.code());
        Self {
            operation,
            machine,
            pc,
            compared: 0,
        }
    }

    /// Whether native code contains the operation.
    fn is_native(&mut self) -> bool {
        const OPERATION: u64 = 6;
        let region = self
            .machine
            .cpu
            .jit_compile_region_with_options(false, true, None)
            .unwrap()
            .expect("a loop of vector instructions has a region");
        region.profile.class_at(self.pc + OPERATION) == Some(InsnClass::Native)
    }

    /// Compare the results for `operands`, of which there are any number.
    fn check(&mut self, mut operands: impl Iterator<Item = u64>) {
        let operation = self.operation;
        let size = operation.element_bytes();
        let start = GuestAddress(Mode::Long.data());
        let mut array = vec![0u8; ARRAY_BYTES];
        loop {
            let mut used = 0;
            for (element, bits) in array.chunks_exact_mut(size).zip(&mut operands) {
                element.copy_from_slice(&bits.to_le_bytes()[..size]);
                used += size;
            }
            if used == 0 {
                return;
            }
            self.machine.memory.write_slice(&array, start).unwrap();
            self.run(used.div_ceil(64) as u64);
            let mut results = vec![0u8; used];
            self.machine.memory.read_slice(&mut results, start).unwrap();
            for (operand, result) in array.chunks_exact(size).zip(results.chunks_exact(size)) {
                let (operand, result) = (number(operand), number(result));
                let expected = operation.reference(operand);
                assert_eq!(
                    result, expected,
                    "{operation:?} of {operand:#x}: {result:#x} instead of {expected:#x}"
                );
                self.compared += 1;
            }
        }
    }

    fn run(&mut self, vectors: u64) {
        self.machine.reset_cpu();
        let cpu = &mut self.machine.cpu;
        cpu.regs.rip = self.pc;
        cpu.regs.rsi = Mode::Long.data();
        cpu.regs.rcx = vectors;
        while !cpu.halted {
            // The run loop also returns `Hlt` at the end of a time slice.
            let exit = cpu.run().unwrap();
            assert!(matches!(exit, VcpuExit::Hlt), "{exit:?}");
        }
        assert_eq!(cpu.regs.rcx, 0);
    }
}

fn number(bytes: &[u8]) -> u64 {
    let mut number = [0; 8];
    number[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(number)
}

/// The ends of all segments, positions within them, and every exponent with
/// several fractions of either sign.
#[test]
fn every_segment_and_exponent_matches_the_interpreter() {
    const POSITIONS: u64 = 1 << POSITION_BITS;
    for operation in OPERATIONS {
        let mut guest = Guest::new(operation);
        assert!(guest.is_native(), "{operation:?} calls a helper");
        let mut random = Random(SEED);
        let mut operands = Vec::new();
        for segment in 0..1u64 << (operation.argument_bits() - POSITION_BITS) {
            let ends = [0, 1, 2, 3, POSITIONS - 3, POSITIONS - 2, POSITIONS - 1];
            let others: [u64; 57] = std::array::from_fn(|_| random.next() % POSITIONS);
            for position in ends.into_iter().chain(others) {
                let argument = segment << POSITION_BITS | position;
                operands.push(operation.operand(argument, random.next() >> 8));
            }
        }
        for exponent in 0..operation.exponents() {
            let fractions = (1u64 << operation.fraction_bits()) - 1;
            let quiet = fractions / 2 + 1;
            let ends = [0, 1, fractions, quiet, quiet - 1, quiet + 1];
            let others: [u64; 10] = std::array::from_fn(|_| random.next() & fractions);
            for fraction in ends.into_iter().chain(others) {
                for sign in 0..2 {
                    let high = sign * operation.exponents() | exponent;
                    operands.push(high << operation.fraction_bits() | fraction);
                }
            }
        }
        guest.check(operands.into_iter());
        println!("[quadratic] {operation:?} compared={}", guest.compared);
    }
}

/// Time for one pass of the loop, with a load and a store of 64 bytes. Runs only
/// if `RAX_ESTIMATE_PASSES` is set.
#[test]
#[ignore = "measurement, set RAX_ESTIMATE_PASSES"]
fn time_of_a_pass() {
    let Ok(passes) = std::env::var("RAX_ESTIMATE_PASSES") else {
        return;
    };
    let passes: u64 = passes.parse().unwrap();
    let vectors = (ARRAY_BYTES / 64) as u64;
    for operation in OPERATIONS {
        let mut guest = Guest::new(operation);
        let one = if operation.wide {
            1f64.to_bits()
        } else {
            u64::from(1f32.to_bits()) << 32 | u64::from(1f32.to_bits())
        };
        let array: Vec<u8> = (0..ARRAY_BYTES / 8)
            .flat_map(|_| one.to_le_bytes())
            .collect();
        let start = GuestAddress(Mode::Long.data());
        guest.machine.memory.write_slice(&array, start).unwrap();
        guest.run(vectors);
        let clock = std::time::Instant::now();
        let runs = passes.div_ceil(vectors);
        for _ in 0..runs {
            guest.run(vectors);
        }
        let time = clock.elapsed().as_nanos() as f64 / (runs * vectors) as f64;
        println!("[quadratic] {operation:?}: {time:.1} ns");
    }
}

/// Every FP32 operand, and every argument of the FP64 functions. Runs only if
/// `RAX_ALL_ESTIMATES` is set, and takes minutes.
#[test]
#[ignore = "exhaustive comparison, set RAX_ALL_ESTIMATES"]
fn all_operands_match_the_interpreter() {
    if std::env::var_os("RAX_ALL_ESTIMATES").is_none() {
        return;
    }
    const THREADS: u64 = 8;
    for operation in OPERATIONS {
        let count = if operation.wide {
            1u64 << operation.argument_bits()
        } else {
            1 << 32
        };
        let start = std::time::Instant::now();
        let compared: u64 = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..THREADS)
                .map(|worker| {
                    scope.spawn(move || {
                        let mut guest = Guest::new(operation);
                        let part = count / THREADS;
                        let mut random = Random(SEED ^ worker);
                        guest.check((worker * part..(worker + 1) * part).map(|number| {
                            if operation.wide {
                                operation.operand(number, random.next() >> 8)
                            } else {
                                number
                            }
                        }));
                        guest.compared
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|worker| worker.join().unwrap())
                .sum()
        });
        assert_eq!(compared, count);
        println!(
            "[quadratic] {operation:?} compared={compared} seconds={:.1}",
            start.elapsed().as_secs_f64()
        );
    }
}
