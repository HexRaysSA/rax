//! Random loops of scalar, floating-point and vector instructions in native
//! regions compared with direct execution.
//!
//! The instructions of a loop use more registers than the host has, reuse
//! results as operands and change the rounding mode and the vector type, so
//! register assignment, NaN boxing and the facts about the vector unit depend
//! on the instructions before them. A hart that runs along while the loop is
//! generated drops most instructions that would trap.

use super::*;

/// Counts the passes of the loop.
const COUNT: u32 = 10;
/// Points to the middle of the data.
const BASE: u32 = 12;
/// Integer registers that instructions read and write.
const FIRST_INTEGER: u32 = 20;
const INTEGERS_USED: u32 = 4;
/// The same in scalar programs that need more registers than the host has.
const MOST_INTEGERS: u32 = 12;
const ECALL: u32 = 0x0000_0073;
/// Instructions that a failing run executes at most.
const LONGEST: u64 = 2_000;

/// Instructions in front of the loop branch.
const BODY: usize = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mix {
    Float,
    Vector,
    /// Both, with scalar operands of vector instructions.
    All,
    /// Every scalar instruction without control flow, including accesses of
    /// all sizes and atomic operations.
    Scalar,
}

/// Generates the instructions of one loop.
struct Generator<'a> {
    random: &'a mut Random,
    xlen: Xlen,
    mix: Mix,
    /// Floating-point registers in use, from `f0`.
    floats: u32,
    /// Integer registers in use, from [`FIRST_INTEGER`].
    integers: u32,
    vector_words: &'a [u32],
    memory_words: &'a [u32],
    integer_words: &'a [u32],
    float_words: &'a [u32],
}

impl Generator<'_> {
    fn below(&mut self, limit: u32) -> u32 {
        self.random.below(u64::from(limit)) as u32
    }

    fn float(&mut self) -> u32 {
        self.below(self.floats)
    }

    fn integer(&mut self) -> u32 {
        FIRST_INTEGER + self.below(self.integers)
    }

    /// A static mode, or the dynamic one.
    fn rounding(&mut self) -> u32 {
        self.random.pick(&[7, 7, 7, 7, 0, 1, 2, 3, 4])
    }

    fn float_word(&mut self) -> u32 {
        let format = self.below(2);
        let (rd, rs1, rs2) = (self.float(), self.float(), self.float());
        let rounding = self.rounding();
        let operation = |funct5: u32, funct3, rd, rs1, rs2| {
            r_type(0x53, funct3, funct5 << 2 | format, rd, rs1, rs2)
        };
        match self.below(20) {
            0..=4 => {
                let funct5 = self.below(4);
                operation(funct5, rounding, rd, rs1, rs2)
            }
            5 => operation(0b01011, rounding, rd, rs1, 0),
            6 | 7 => {
                let opcode = self.random.pick(&[0x43, 0x47, 0x4b, 0x4f]);
                let rs3 = self.float();
                r_type(opcode, rounding, rs3 << 2 | format, rd, rs1, rs2)
            }
            // Sign injection. With equal sources it is a move.
            8 => operation(0b00100, 0, rd, rs1, rs1),
            9 => {
                let funct3 = self.below(3);
                operation(0b00100, funct3, rd, rs1, rs2)
            }
            10 => {
                let funct3 = self.below(2);
                operation(0b00101, funct3, rd, rs1, rs2)
            }
            11 | 12 => operation(0b01000, rounding, rd, rs1, format ^ 1),
            13 => {
                let (rd, funct3) = (self.integer(), self.below(3));
                operation(0b10100, funct3, rd, rs1, rs2)
            }
            14 => {
                let (rd, kind) = (self.integer(), self.below(4));
                operation(0b11000, rounding, rd, rs1, kind)
            }
            15 => {
                let (rs1, kind) = (self.integer(), self.below(4));
                operation(0b11010, rounding, rd, rs1, kind)
            }
            16 => {
                // A move to an integer register, or the class.
                let (rd, funct3) = (self.integer(), self.below(2));
                operation(0b11100, funct3, rd, rs1, 0)
            }
            17 => {
                let rs1 = self.integer();
                operation(0b11110, 0, rd, rs1, 0)
            }
            18 => {
                let offset = self.below(128) * 8;
                i_type(0x07, 2 + format, rd, BASE, offset as i32)
            }
            _ => {
                let offset = self.below(128) * 8;
                s_type(0x27, 2 + format, BASE, rs2, offset)
            }
        }
    }

    /// An access to `fcsr` or one of its fields.
    fn status_word(&mut self) -> u32 {
        const FFLAGS: u32 = 1;
        const FCSR: u32 = 3;
        const FRM: i32 = Csr::Frm as i32;
        let rd = self.integer();
        match self.below(8) {
            0 => i_type(0x73, 5, 0, 0, FFLAGS as i32),
            1 => i_type(0x73, 2, rd, 0, FCSR as i32),
            // Set the mode, which can also return the old one.
            2 | 3 => {
                let mode = self.below(5);
                let rd = self.random.pick(&[0, rd]);
                i_type(0x73, 5, rd, mode, FRM)
            }
            4 => {
                let source = self.integer();
                i_type(0x73, 1, rd, source, FRM)
            }
            5 => i_type(0x73, 2, rd, 0, FRM),
            _ => {
                let mode = self.below(4);
                i_type(0x73, 5, 0, mode, Csr::Vxrm as i32)
            }
        }
    }

    fn integer_word(&mut self) -> u32 {
        let (rd, rs1, rs2) = (self.integer(), self.integer(), self.integer());
        match self.below(4) {
            0 => {
                let value = self.below(0x1000) as i32 - 0x800;
                i_type(0x13, 0, rd, rs1, value)
            }
            1 => r_type(0x33, 0, 0, rd, rs1, rs2),
            2 => {
                let offset = self.below(64) * 8;
                i_type(0x03, 2, rd, BASE, offset as i32)
            }
            // Skip the next instructions or not.
            _ => {
                let distance = 8 + 4 * self.below(3);
                rs2 << 20 | rs1 << 15 | 1 << 12 | (distance >> 1) << 8 | 0x63
            }
        }
    }

    /// A vector register that can start a group for `vtype`, or any one.
    fn group(&mut self, vtype: u64) -> u32 {
        let register = self.below(32);
        let multiplier = match vtype & 7 {
            power @ 0..=3 => power as u32,
            _ => 0,
        };
        match self.below(8) {
            0 => register,
            1..=4 => register & !((1 << multiplier) - 1),
            _ => register & !((2 << multiplier) - 1) & 31,
        }
    }

    fn vector_word(&mut self, vtype: u64) -> u32 {
        let masked = u32::from(self.below(3) != 0) << 25;
        let (vd, vs1, vs2) = (self.group(vtype), self.group(vtype), self.group(vtype));
        if self.below(5) == 0 {
            let word = self.random.pick(self.memory_words) & !(1 << 25) | masked;
            let second = match word >> 26 & 3 {
                0 => 0,
                2 => self.random.pick(&[0, 13]),
                _ => vs2,
            };
            return word | vd << 7 | BASE << 15 | second << 20;
        }
        let word = self.random.pick(self.vector_words) & !(1 << 25) | masked;
        let mut word = word & !(31 << 7) | vd << 7;
        if !has_no_second_source(word) {
            word = word & !(31 << 20) | vs2 << 20;
        }
        if !has_selector(word) {
            let rs1 = match word >> 12 & 7 {
                3 => self.below(32),
                4 | 6 => self.integer(),
                5 => self.float(),
                _ => vs1,
            };
            word = word & !(31 << 15) | rs1 << 15;
        }
        word
    }

    fn configuration_word(&mut self) -> u32 {
        let (vtype, most) = self.random.pick(&vector_types());
        let vtype = vtype | self.below(4) << 6;
        match self.below(5) {
            0 => vsetivli(self.below(most + 1) & 31, vtype),
            // The most elements, whose number goes to a register.
            1 | 2 => vsetvli(0, vtype) | self.integer() << 7,
            // Keep the length.
            3 => vsetvli(0, vtype),
            _ => vsetvli(self.integer(), vtype),
        }
    }

    /// An integer instruction from the table with other registers.
    fn table_integer_word(&mut self) -> u32 {
        let (rd, rs1, rs2) = (self.integer(), self.integer(), self.integer());
        let word = self.random.pick(self.integer_words) & !(31 << 15 | 31 << 7);
        let has_second_register = word & 0x20 != 0 && word >> 20 & 31 != 0;
        let word = if has_second_register {
            word & !(31 << 20) | rs2 << 20
        } else {
            word
        };
        word | rs1 << 15 | rd << 7
    }

    /// A floating-point instruction from the table with other registers.
    fn table_float_word(&mut self) -> u32 {
        let word = self.random.pick(self.float_words) & !(31 << 15 | 31 << 7);
        if word & 0x7f != 0x53 {
            let (rd, rs1, rs2, rs3) = (self.float(), self.float(), self.float(), self.float());
            let word = word & !(31 << 27 | 31 << 20);
            return word | rs3 << 27 | rs2 << 20 | rs1 << 15 | rd << 7;
        }
        // The operations with an integer operand or result and those whose
        // rs2 field selects the operation.
        let funct5 = word >> 27;
        let rd = match funct5 {
            0b10100 | 0b11000 | 0b11100 => self.integer(),
            _ => self.float(),
        };
        let rs1 = match funct5 {
            0b10110 | 0b11010 | 0b11110 => self.integer(),
            _ => self.float(),
        };
        let word = word | rs1 << 15 | rd << 7;
        match funct5 {
            0b01000 | 0b01011 | 0b11000 | 0b11010 | 0b11100 | 0b11110 => word,
            0b10110 => word & !(31 << 20) | self.integer() << 20,
            _ => word & !(31 << 20) | self.float() << 20,
        }
    }

    /// A scalar load or store, which can be misaligned or cross a page.
    fn access_word(&mut self) -> u32 {
        let offset = self.below(0x1000) as i32 - 0x800;
        let offset = match self.below(3) {
            0 => offset,
            _ => offset & !7,
        };
        let is_float = self.below(2) == 0;
        let funct3 = match is_float {
            true => 1 + self.below(3),
            false => self.below(8),
        };
        let register = match is_float {
            true => self.float(),
            false => self.integer(),
        };
        let opcode = u32::from(is_float) * 4 + 0x03;
        match self.below(2) {
            0 => i_type(opcode, funct3, register, BASE, offset),
            _ => s_type(opcode | 0x20, funct3, BASE, register, offset as u32 & 0xfff),
        }
    }

    fn atomic_word(&mut self) -> u32 {
        const LOAD_RESERVED: u32 = 0b00010;
        let funct5 = self.below(32);
        let (rd, rs2) = match funct5 {
            LOAD_RESERVED => (self.integer(), 0),
            _ => (self.integer(), self.integer()),
        };
        let (order, funct3) = (self.below(4), 2 + self.below(2));
        atomic(funct5, order, funct3, rd, BASE, rs2)
    }

    fn scalar_word(&mut self) -> u32 {
        match self.below(16) {
            0 => self.integer_word(),
            1 => self.status_word(),
            2..=5 => self.access_word(),
            6 => self.atomic_word(),
            7..=10 => self.table_float_word(),
            _ => self.table_integer_word(),
        }
    }

    fn word(&mut self, vtype: u64) -> u32 {
        let vectors = match self.mix {
            Mix::Float | Mix::Scalar => 0,
            Mix::Vector => 9,
            Mix::All => 5,
        };
        loop {
            let word = match self.below(12) {
                _ if self.mix == Mix::Scalar => self.scalar_word(),
                0 => self.integer_word(),
                1 if self.below(2) == 0 => self.status_word(),
                1 | 2 if vectors != 0 => self.configuration_word(),
                kind if kind > 2 && kind - 3 < vectors => self.vector_word(vtype),
                _ => self.float_word(),
            };
            if decode(word, self.xlen, &full_isa()).op != Op::Illegal {
                return word;
            }
        }
    }

    /// A loop that ends the program with `ecall`. `probe` executes the
    /// instructions of the first pass.
    fn program(&mut self, probe: &mut RiscVCpu, initial: &State) -> Vec<u32> {
        initial.install(probe);
        let mut words = Vec::with_capacity(BODY + 3);
        while words.len() < BODY {
            let pc = CODE + 4 * words.len() as u64;
            let before = State::read(probe);
            let mut word = self.word(before.vtype);
            if before.pc == pc {
                for _ in 0..40 {
                    probe.write_memory(pc, &word.to_le_bytes()).unwrap();
                    if probe.step() == RiscVExit::Continue {
                        break;
                    }
                    before.install(probe);
                    word = self.word(before.vtype);
                }
                if probe.pc() == pc {
                    // Nothing retired, so the last attempt stays unchecked.
                    probe.set_pc(pc + 4);
                }
            }
            words.push(word);
        }
        words.push(i_type(0x13, 0, COUNT, COUNT, -1));
        words.push(loop_while(COUNT, words.len()));
        words.push(ECALL);
        words
    }
}

/// Run both harts for `count` instructions from `initial` and describe the
/// first difference.
fn difference(harts: &mut Harts, initial: &State, count: u64) -> Option<String> {
    let retired = (harts.native.instret(), harts.direct.instret());
    let mut data = [vec![0; DATA_LEN], vec![0; DATA_LEN]];
    for cpu in [&mut harts.native, &mut harts.direct] {
        initial.install(cpu);
        cpu.write_memory(DATA, &harts.data).unwrap();
    }
    let native_exit = harts.native.run_jit(count, harts.level);
    let direct_exit = harts.direct.run(count);
    let (native, direct) = (State::read(&harts.native), State::read(&harts.direct));
    harts.native.read_memory(DATA, &mut data[0]).unwrap();
    harts.direct.read_memory(DATA, &mut data[1]).unwrap();
    let counts = (
        harts.native.instret() - retired.0,
        harts.direct.instret() - retired.1,
    );
    if native != direct {
        return Some(native.difference(&direct));
    }
    if native_exit != direct_exit {
        return Some(format!("exit {native_exit:?} != {direct_exit:?}"));
    }
    if counts.0 != counts.1 {
        return Some(format!("{} != {} retired", counts.0, counts.1));
    }
    let at = (0..DATA_LEN).find(|&at| data[0][at] != data[1][at])?;
    Some(format!("memory at {:#x}", DATA + at as u64))
}

/// Instructions that the interpreter executed for the native hart while the
/// program ran to its end, or `None` when it trapped. The final `ecall` is not
/// counted.
fn interpreted(harts: &mut Harts, initial: &State) -> Option<u64> {
    let before = harts.native.jit_stats().interpreter_fallbacks;
    let end = CODE + 4 * (BODY as u64 + 2);
    let difference = difference(harts, initial, LONGEST);
    (difference.is_none() && harts.direct.pc() == end)
        .then(|| harts.native.jit_stats().interpreter_fallbacks - before - 1)
}

/// Replace the instructions of a failing program that `fails` does not need.
fn shrink(harts: &mut Harts, program: &[u32], mut fails: impl FnMut(&mut Harts) -> bool) -> String {
    const NOP: u32 = 0x0000_0013;
    let mut words = program.to_vec();
    for index in 0..words.len() - 1 {
        let word = std::mem::replace(&mut words[index], NOP);
        harts.set_code(&words);
        if !fails(harts) {
            words[index] = word;
        }
    }
    harts.set_code(&words);
    let lines: Vec<String> = words
        .iter()
        .enumerate()
        .filter(|(_, word)| **word != NOP)
        .map(|(index, word)| {
            let pc = CODE + 4 * index as u64;
            format!("{pc:#x} {word:#010x} {}", harts.direct.disassemble_at(pc))
        })
        .collect();
    lines.join("\n")
}

/// The smallest failing program and the first count whose result differs.
fn explain(harts: &mut Harts, initial: &State, program: &[u32], budget: u64) -> String {
    let lines = shrink(harts, program, |harts| {
        difference(harts, initial, budget).is_some()
    });
    let first = (1..=budget).find_map(|count| {
        difference(harts, initial, count).map(|what| format!("after {count}: {what}"))
    });
    format!(
        "native != direct {}\n{lines}\n{initial:x?}",
        first.unwrap_or_else(|| "only after other runs".to_string())
    )
}

/// Whether every floating-point register holds a binary32 value. A region that
/// reads such values more than once refuses entries with other ones.
fn holds_singles(state: &State) -> bool {
    state.f.iter().all(|value| value >> 32 == 0xffff_ffff)
}

fn initial_state(random: &mut Random, xlen: Xlen) -> State {
    let mut state = State::new();
    let only_singles = random.below(2) == 0;
    for value in &mut state.f {
        let format = random.below(2) as u32;
        *value = if only_singles {
            0xffff_ffff_0000_0000 | float_operand(random, 0)
        } else {
            float_operand(random, format)
        };
    }
    random_vectors(random, &mut state, 32);
    state.x[13] = random.pick(&[8, 12, 24]);
    for n in FIRST_INTEGER..FIRST_INTEGER + INTEGERS_USED {
        state.x[n as usize] = match random.below(3) {
            0 => random.pick(&INTEGERS),
            _ => random.below(40),
        };
        if xlen == Xlen::Rv32 {
            state.x[n as usize] &= 0xffff_ffff;
        }
    }
    state.x[BASE as usize] = DATA + 0x1000;
    state.x[COUNT as usize] = 1 + random.below(4);
    state.fcsr = random.pick(&[0, 1, 1, 0x21, 0x41, 0x61, 0x81]);
    state.vcsr = random.below(8);
    let (vtype, most) = random.pick(&vector_types());
    state.vtype = u64::from(vtype);
    state.vl = u64::from(most);
    state
}

fn check_sequences(mix: Mix, xlen: Xlen, seed: u64, programs: usize) {
    let seed = std::env::var("RAX_RISCV_NATIVE_SEED")
        .ok()
        .and_then(|offset| offset.parse().ok())
        .map_or(seed, |offset: u64| seed.wrapping_add(offset << 32));
    let mut harts = Harts::new(xlen);
    let mut probe = Harts::new(xlen).direct;
    let mut random = Random(seed);
    let words = vector_words();
    let memory_words = vector_memory_words();
    let integer_words = integer_words(xlen);
    let float_words = scalar_float_words(xlen);
    // Verified runs leave atomic instructions to the interpreter.
    let verifies = std::env::var_os("RAX_JIT_VERIFY").is_some();
    let mut completed = 0;
    for index in 0..scaled(programs) {
        // Ordinary numbers keep the inline forms in use for longer.
        for lane in harts.data.chunks_exact_mut(8) {
            let value = match random.below(4) {
                0 => random.pick(&DOUBLES),
                1 => {
                    let single = f32::from_bits(0x3f80_0000 | random.next() as u32 >> 9);
                    u64::from(single.to_bits()) << 32 | u64::from(random.pick(&SINGLES))
                }
                _ => (1.0 + random.below(1 << 20) as f64 / 64.0).to_bits(),
            };
            lane.copy_from_slice(&value.to_le_bytes());
        }
        let data = harts.data.clone();
        probe.write_memory(DATA, &data).unwrap();
        let mut initial = initial_state(&mut random, xlen);
        let floats = random.pick(&[4, 9, 14, 32, 32]);
        let mut integers = INTEGERS_USED;
        if mix == Mix::Scalar {
            integers = random.pick(&[INTEGERS_USED, MOST_INTEGERS]);
            for n in FIRST_INTEGER + INTEGERS_USED..FIRST_INTEGER + integers {
                initial.x[n as usize] = random.next() >> 33;
            }
        }
        let program = Generator {
            random: &mut random,
            xlen,
            mix,
            floats,
            integers,
            vector_words: &words,
            memory_words: &memory_words,
            integer_words: &integer_words,
            float_words: &float_words,
        }
        .program(&mut probe, &initial);
        harts.level = random.pick(&[OptLevel::O2, OptLevel::O2, OptLevel::O1, OptLevel::O0]);
        harts.set_code(&program);
        let mut budgets = vec![LONGEST, 1, 2];
        for _ in 0..6 {
            budgets.push(1 + random.below(3 * BODY as u64));
        }
        for budget in budgets {
            if difference(&mut harts, &initial, budget).is_some() {
                let level = harts.level;
                panic!(
                    "{mix:?} {xlen:?} {level:?} seed {seed:#x} program {index} budget {budget}: {}",
                    explain(&mut harts, &initial, &program, budget)
                );
            }
        }
        // Every instruction of the generator has native code.
        if let Some(count) = interpreted(&mut harts, &initial) {
            completed += 1;
            if count != 0 && !verifies && holds_singles(&initial) {
                let lines = shrink(&mut harts, &program, |harts| {
                    interpreted(harts, &initial).is_some_and(|count| count != 0)
                });
                panic!(
                    "{mix:?} {xlen:?} seed {seed:#x} program {index}: the interpreter executed \
                     {count} instructions\n{lines}"
                );
            }
        }
    }
    let total = scaled(programs);
    println!("{mix:?} {xlen:?} seed {seed:#x}: {completed} of {total} programs completed");
    assert!(completed * 5 > total, "{completed} of {total}");
}

#[test]
fn float_sequences_match_direct_execution() {
    check_sequences(Mix::Float, Xlen::Rv64, 0xf1_0a75, 60);
    check_sequences(Mix::Float, Xlen::Rv32, 0xf1_0a76, 30);
}

#[test]
fn scalar_sequences_match_direct_execution() {
    check_sequences(Mix::Scalar, Xlen::Rv64, 0x5ca_1a01, 60);
    check_sequences(Mix::Scalar, Xlen::Rv32, 0x5ca_1a02, 30);
}

#[test]
fn vector_sequences_match_direct_execution() {
    check_sequences(Mix::Vector, Xlen::Rv64, 0x7ec_5e01, 60);
    check_sequences(Mix::Vector, Xlen::Rv32, 0x7ec_5e02, 30);
}

#[test]
fn mixed_sequences_match_direct_execution() {
    check_sequences(Mix::All, Xlen::Rv64, 0xa11_5e01, 60);
    check_sequences(Mix::All, Xlen::Rv32, 0xa11_5e02, 30);
}
