//! Random loops whose regions keep some of R8 to R15 in the state.
//!
//! A region that names all of these registers has none to lend for its accesses, unless
//! it keeps some of them in the words of R16 to R31. The loops name all of them, as data,
//! base, index and counter. They have calls of every form, so that regions with different
//! registers in the state follow one another without the run loop, and accesses that
//! fault between them.
//!
//! Every chain ends after a random number of instructions. There, all registers, the
//! flags and the memory have to match those of the interpreter after as many
//! instructions.
//!
//! `RAX_PROGRAM_SEED` and `RAX_PROGRAM_COUNT` replace the defaults.

use std::sync::Arc;

use vm_memory::{Bytes, GuestAddress};

use super::census::differential::{Random, prepare};
use super::census::machine::{Machine, Mode};
use super::host::{run_alone, run_regions, with_spared_registers};
use super::optimized_programs::chains::operation;
use super::optimized_programs::{Generator, Item, assemble, compare_runs, counted_loop};
use super::random_operands::setting;
use super::random_programs::below;
use crate::cpu::X86_64Vcpu;
use crate::flags::bits;

const SEED: u64 = 0x5FA7_2026;
const PROGRAMS: u64 = 1200;
const CODE: u64 = 0x10_0000;
/// Distance between two programs, and offsets of the functions of a program.
const SPACING: u64 = 0x800;
const FUNCTIONS: [u64; 2] = [0x500, 0x680];
const PROGRAMS_PER_MACHINE: u64 = 64;
/// Offset of the operand of CALL behind the data that programs change.
const TARGETS: u64 = 0xB00;
/// Offset of the same in the stack.
const STACK_TARGET: u64 = 0x18;
/// Address without guest memory, and one that is not canonical.
const UNMAPPED: u64 = 0x4000_0000;
const REFUSED: u64 = 0x8000_0000_0000;

/// RAX, RCX, RDX and R8 to R11 have the data. R12 and R13 are pointers, R14 is an index,
/// and R15 counts the iterations.
const DATA_REGISTERS: [u8; 7] = [0, 1, 2, 8, 9, 10, 11];
const INDEX: u64 = 3;

impl Generator {
    /// MOV or an arithmetic operation with an operand in memory whose address has some of
    /// R12 to R14.
    fn access_with_extended_address(&mut self) -> Vec<u8> {
        let register = self.pick(&DATA_REGISTERS);
        let (size, reads_narrow) = (self.below(4), self.below(4) == 0);
        let mut bytes = Vec::new();
        if size == 1 {
            bytes.push(0x66);
        }
        // Base and index, and the bytes behind the opcode without the register field.
        let scale = self.pick(&[0u8, 1, 2, 3]);
        let displacement = self.random.next() as u8 & 0x38;
        let (extensions, operand) = match self.below(5) {
            0 => (1, vec![0x44, 0x24, displacement]),
            1 => (1, vec![0x45, displacement]),
            2 => (3, vec![0x44, scale << 6 | 0x34, displacement]),
            3 => (2, vec![0x04, scale << 6 | 0x36]),
            _ => (3, vec![0x84, 0x35, displacement, 0, 0, 0]),
        };
        let wide = u8::from(size == 3) << 3;
        bytes.push(0x40 | wide | (register >> 3) << 2 | extensions);
        if reads_narrow {
            // MOVZX and MOVSX.
            bytes.extend([0x0F, self.pick(&[0xB6, 0xB7, 0xBE, 0xBF])]);
        } else {
            let opcode = self.pick(&[0x00u8, 0x02, 0x28, 0x32, 0x38, 0x3A, 0x88, 0x8A]);
            bytes.push(opcode | u8::from(size != 0));
        }
        let start = bytes.len();
        bytes.extend(operand);
        bytes[start] |= (register & 7) << 3;
        bytes
    }

    /// An operation that no chain of the other generators has, and a comparison for the
    /// flags that it leaves undefined.
    fn rare_operation(&mut self) -> Vec<u8> {
        let register = self.pick(&DATA_REGISTERS);
        let other = self.pick(&DATA_REGISTERS);
        let wide = self.pick(&[0, 8]);
        let mut bytes = match self.below(8) {
            // MUL and IMUL of RAX.
            0 => operation(wide, &[0xF7], 4, other),
            1 => operation(wide, &[0xF7], 5, other),
            // Shifts and rotates by CL, also of bytes.
            2 | 3 => {
                let shift = self.pick(&[0, 1, 4, 5, 7]);
                let opcode = self.pick(&[0xD2, 0xD3]);
                operation(wide, &[opcode], shift, register)
            }
            // BT of a bit in a register, and of a constant bit.
            4 => operation(wide, &[0x0F, 0xA3], register, other),
            5 => {
                let mut bytes = operation(wide, &[0x0F, 0xBA], 4, other);
                bytes.push(self.random.next() as u8 & 0x1F);
                bytes
            }
            // POPCNT.
            6 => [vec![0xF3], operation(wide, &[0x0F, 0xB8], register, other)].concat(),
            // TEST of an immediate byte.
            _ => {
                let mut bytes = operation(wide, &[0xF6], 0, other);
                bytes.push(self.random.next() as u8);
                bytes
            }
        };
        if self.below(4) == 0 {
            // SETC and CMOVC read the only flag that is defined behind most of them.
            let is_defined = matches!(bytes[..], [_, 0x0F, 0xA3 | 0xBA, ..]);
            if is_defined {
                bytes.extend(operation(0, &[0x0F, 0x92], 0, register));
                bytes.extend(operation(8, &[0x0F, 0x42], register, other));
            }
        }
        bytes.extend(self.comparison());
        bytes
    }

    /// CALL of one of the functions.
    fn call(&mut self) -> Vec<Item> {
        let instruction = |bytes: &[u8]| Item::Instruction(bytes.to_vec());
        match self.below(24) {
            0..=5 => vec![Item::Call(self.pick(&FUNCTIONS) as i32)],
            6..=8 => vec![instruction(&[0xFF, 0xD5])], // CALL RBP
            // MOV R11, RBP and CALL R11
            9 | 10 => vec![
                instruction(&[0x49, 0x89, 0xEB]),
                instruction(&[0x41, 0xFF, 0xD3]),
            ],
            11..=15 => vec![instruction(&[0xFF, 0x54, 0x24, STACK_TARGET as u8])],
            16..=18 => vec![instruction(&[0xFF, 0x13])], // CALL [RBX]
            19..=21 => vec![instruction(&[0xFF, 0x53, 0x08])],
            22 => vec![instruction(&[0xFF, 0x53, 0x10])], // The target is refused.
            _ => vec![instruction(&[0xFF, 0x17])],        // CALL [RDI]
        }
    }

    fn body(&mut self, mut count: usize, calls: bool) -> Vec<Item> {
        let mut items = Vec::new();
        while count > 0 {
            match self.below(10) {
                0..=2 => {
                    items.push(Item::Instruction(self.access_with_extended_address()));
                }
                3 | 4 if calls => items.extend(self.call()),
                5 => items.push(Item::Instruction(self.rare_operation())),
                _ => {
                    let chain = self.chains();
                    items.extend(chain.into_iter().take(count.min(6)));
                    count = count.saturating_sub(5);
                }
            }
            count = count.saturating_sub(1);
        }
        items
    }
}

#[derive(Clone, Debug)]
struct Program {
    /// The items of the loop and of the two functions.
    parts: [Vec<Item>; 3],
    pc: u64,
    state: u64,
    iterations: u64,
    /// Seed of the lengths of the chains.
    stops: u64,
}

impl Program {
    fn new(generator: &mut Generator, pc: u64) -> Self {
        let count = 6 + generator.below(18);
        let functions = [3 + generator.below(8), 1 + generator.below(5)];
        Self {
            parts: [
                generator.body(count, true),
                generator.body(functions[0], false),
                generator.body(functions[1], false),
            ],
            pc,
            state: generator.random.next() & 0x7E,
            iterations: 1 + generator.random.next() % 6,
            stops: generator.random.next(),
        }
    }

    /// Write the program and its operands. Returns the address of its end.
    fn load(&self, machine: &mut Machine) -> u64 {
        const RET: u8 = 0xC3;

        let data = Mode::Long.data();
        let code = counted_loop(&self.parts[0]);
        assert!(code.len() < FUNCTIONS[0] as usize);
        prepare(machine, self.pc, self.state);
        let write = |address: u64, bytes: &[u8]| {
            let written = machine.memory.write_slice(bytes, GuestAddress(address));
            written.expect("the program fits into memory");
        };
        write(self.pc, &code);
        for (offset, items) in FUNCTIONS.into_iter().zip(&self.parts[1..]) {
            let mut code = assemble(items);
            code.push(RET);
            assert!(code.len() < 0x180);
            write(self.pc + offset, &code);
        }
        let functions = FUNCTIONS.map(|offset| self.pc + offset);
        let targets = [functions[0], functions[1], REFUSED];
        for (address, target) in (data + TARGETS..).step_by(8).zip(targets) {
            write(address, &target.to_le_bytes());
        }
        let stack = machine.cpu.regs.rsp;
        write(stack + STACK_TARGET, &functions[0].to_le_bytes());

        // With APX, the program could use R16 to R31.
        const APX: u64 = 1 << 19;
        let cpu = &mut machine.cpu;
        cpu.set_apx_enabled(false);
        let components = cpu.xcr0() & !APX;
        cpu.set_xcr0(components).expect("the components are valid");
        cpu.set_jit_chained_calls(true);
        let regs = &mut cpu.regs;
        (regs.rbx, regs.rbp, regs.rdi) = (data + TARGETS, functions[1], UNMAPPED);
        (regs.r12, regs.r13, regs.r14) = (data + 0x200, data + 0x300, INDEX);
        regs.r15 = self.iterations;
        self.pc + code.len() as u64 - 1
    }

    /// Run the program in both machines. Returns the number of instructions that native
    /// code has executed.
    fn compare(&self, native: &mut Machine, direct: &mut Machine) -> Result<u64, String> {
        self.load(direct);
        let end = self.load(native);
        let mut random = Random(self.stops);
        let run = |cpu: &mut X86_64Vcpu| {
            let key = cpu.jit_cache_key(cpu.regs.rip);
            if !cpu.jit_cache.contains_key(&key) {
                let region = cpu.jit_compile_region_with_edge_exits(true);
                let region = region.map_err(|error| format!("{error:?}"))?.map(Arc::new);
                if let Some(region) = &region {
                    cpu.jit_insert_continuations(region, key.1);
                }
                cpu.jit_cache.insert(key, region);
            }
            let Some(region) = cpu.jit_cache.get(&key).cloned().flatten() else {
                return Ok(());
            };
            if below(&mut random, 4) == 0 {
                run_alone(cpu, &region, 1 + below(&mut random, 4) as u64);
            } else {
                let hops = 1 + below(&mut random, 4);
                run_regions(cpu, &region, hops, 1 + below(&mut random, 90) as u64);
            }
            Ok(())
        };
        compare_runs(native, direct, end, bits::AF, run)
    }

    /// The program without the items that its failure does not need, and the failure that
    /// is left.
    fn reduced(mut self, mut message: String) -> (Self, String) {
        let mut place = (0, 0);
        while place.0 < self.parts.len() {
            if place.1 >= self.parts[place.0].len() {
                place = (place.0 + 1, 0);
                continue;
            }
            let mut smaller = self.clone();
            smaller.parts[place.0].remove(place.1);
            let [mut native, mut direct] = [(); 2].map(|()| Machine::new(Mode::Long));
            match smaller.compare(&mut native, &mut direct) {
                Ok(_) => place.1 += 1,
                Err(left) => (self, message) = (smaller, left),
            }
        }
        (self, message)
    }
}

#[test]
fn loops_with_registers_in_the_state_match_the_interpreter() {
    let seed = setting("RAX_PROGRAM_SEED", SEED);
    let count = setting("RAX_PROGRAM_COUNT", PROGRAMS);
    let mut machines = None;
    let mut in_regions = 0;
    let ((), spared) = with_spared_registers(|| {
        for index in 0..count {
            let slot = index % PROGRAMS_PER_MACHINE;
            if slot == 0 {
                machines = Some([(); 2].map(|()| Machine::new(Mode::Long)));
            }
            let [native, direct] = machines.as_mut().expect("the first program has slot zero");
            let mut generator = Generator {
                random: Random(seed.wrapping_add(index).wrapping_mul(0x9E37_79B9)),
                registers: &DATA_REGISTERS,
            };
            let program = Program::new(&mut generator, CODE + slot * SPACING);
            match program.compare(native, direct) {
                Ok(retired) => in_regions += retired,
                Err(message) => {
                    let (reduced, left) = program.reduced(message.clone());
                    panic!("seed={seed} program={index}: {message}\n{reduced:02x?}\n{left}");
                }
            }
        }
    });
    println!("[programs] spared={count} regions={spared} native instructions={in_regions}");
    assert!(
        spared > count / 2,
        "{spared} regions have registers in the state"
    );
    assert!(in_regions > count * 10, "native code retired {in_regions}");
}
