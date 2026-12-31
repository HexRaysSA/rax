//! Procedures that call themselves and each other.
//!
//! On an AArch64 host, their calls and returns inside a region are those of the
//! host. The programs return to their callers, to the instruction behind that and
//! out of the region, through both link registers and others.

use super::*;

const RA: u32 = 1;
const SP: u32 = 2;
const T0: u32 = 5;
const TARGET: u32 = 6;
const DEPTH: u32 = 10;
/// Registers for other values.
const FIRST_VALUE: u32 = 16;
const VALUES: u64 = 6;

/// A program with calls of procedures that follow later.
struct Program {
    xlen: Xlen,
    words: Vec<u32>,
    /// Calls: the first instruction, the number of the procedure and the kind.
    calls: Vec<(usize, usize, Call)>,
    procedures: Vec<usize>,
}

#[derive(Clone, Copy)]
enum Call {
    /// `JAL` with the link register.
    Near,
    /// `AUIPC` and `JALR`.
    Far,
    /// `AUIPC`, `ADDI` and `JALR`, whose target only the interpreter knows.
    Computed,
}

impl Program {
    fn load(&self, rd: u32, offset: i32) -> u32 {
        match self.xlen {
            Xlen::Rv32 => lw(rd, SP, offset),
            Xlen::Rv64 => ld(rd, SP, offset),
        }
    }

    fn store(&self, register: u32, offset: i32) -> u32 {
        match self.xlen {
            Xlen::Rv32 => sw(register, SP, offset),
            Xlen::Rv64 => sd(register, SP, offset),
        }
    }

    fn call(&mut self, random: &mut Random, count: usize) {
        let procedure = random.below(count as u64) as usize;
        let (kind, length) = match random.below(6) {
            0 => (Call::Far, 2),
            1 => (Call::Computed, 3),
            _ => (Call::Near, 1),
        };
        self.calls.push((self.words.len(), procedure, kind));
        self.words.extend(vec![NOP; length]);
        // A procedure may return behind this instruction.
        self.compute(random);
    }

    fn compute(&mut self, random: &mut Random) {
        let [rd, left, right] = [(); 3].map(|()| FIRST_VALUE + random.below(VALUES) as u32);
        let offset = 32 + 8 * random.below(8) as i32;
        self.words.push(match random.below(6) {
            0 => add(rd, left, right),
            1 => mul(rd, left, right),
            2 => addi(rd, left, offset),
            3 => self.load(rd, offset),
            4 => self.store(left, offset),
            _ => slli(rd, left, 3),
        });
    }

    /// A procedure that calls some of `count` procedures, itself included, as long
    /// as [`DEPTH`] is not 0. It returns through `link`, like all of them.
    fn procedure(&mut self, random: &mut Random, count: usize, link: u32) {
        self.procedures.push(self.words.len());
        let leaf = self.words.len();
        self.words.extend([NOP, addi(SP, SP, -16)]);
        self.words
            .extend([self.store(link, 0), self.store(DEPTH, 8)]);
        self.compute(random);
        self.words.push(addi(DEPTH, DEPTH, -1));
        self.call(random, count);
        // Which calls there are depends on the data.
        let around = self.words.len();
        self.words.extend([NOP, NOP]);
        self.words
            .extend([self.load(DEPTH, 8), addi(DEPTH, DEPTH, -1)]);
        self.call(random, count);
        let distance = 4 * (self.words.len() - around - 1) as i32;
        self.words[around] = andi(TARGET, FIRST_VALUE, 1 << random.below(8));
        self.words[around + 1] = bne(TARGET, 0, distance);
        self.compute(random);
        self.words.extend([self.load(link, 0), addi(SP, SP, 16)]);
        let distance = 4 * (self.words.len() - leaf) as i32;
        self.words[leaf] = beq(DEPTH, 0, distance);
        if random.one_in(3) {
            self.words.push(addi(link, link, 4));
        }
        if random.one_in(4) {
            self.words
                .extend([addi(TARGET, link, 0), jalr(0, TARGET, 0)]);
        } else {
            self.words.push(jalr(0, link, 0));
        }
    }
}

/// Rounds of calls of a few procedures, again and again.
pub(super) fn program(random: &mut Random, xlen: Xlen) -> Vec<u8> {
    let link = if random.one_in(4) { T0 } else { RA };
    let mut program = Program {
        xlen,
        words: Vec::new(),
        calls: Vec::new(),
        procedures: Vec::new(),
    };
    let count = 1 + random.below(3) as usize;
    let distance = (DATA - PROGRAM) as u32;
    program.words.push(auipc(SP, distance));
    let depth = 1 + random.below(5) as i32;
    program.words.push(addi(DEPTH, 0, depth));
    for _ in 0..1 + random.below(2) {
        program.call(random, count);
    }
    program.compute(random);
    let distance = 4 * program.words.len() as i32;
    program.words.push(jal(0, -distance));
    for _ in 0..count {
        program.procedure(random, count, link);
    }
    for (place, procedure, kind) in std::mem::take(&mut program.calls) {
        let distance = 4 * (program.procedures[procedure] as i32 - place as i32);
        let code = match kind {
            Call::Near => vec![jal(link, distance)],
            Call::Far => vec![auipc(TARGET, 0), jalr(link, TARGET, distance)],
            Call::Computed => vec![
                auipc(TARGET, 0),
                addi(TARGET, TARGET, distance),
                jalr(link, TARGET, 0),
            ],
        };
        program.words[place..place + code.len()].copy_from_slice(&code);
    }
    assemble(&program.words)
}

#[test]
fn recursive_programs_match_direct_execution() {
    let seed = seed_or(0xe_000e);
    for (xlen, privilege, driver, level) in [
        (Xlen::Rv64, Priv::Machine, Driver::Run, OptLevel::O2),
        (Xlen::Rv64, Priv::User, Driver::Run, OptLevel::O2),
        (Xlen::Rv64, Priv::Supervisor, Driver::Run, OptLevel::O0),
        (Xlen::Rv64, Priv::User, Driver::Slices, OptLevel::O2),
        (Xlen::Rv64, Priv::Machine, Driver::Verified, OptLevel::O2),
        (Xlen::Rv32, Priv::Machine, Driver::Run, OptLevel::O2),
    ] {
        let setup = Setup {
            config: config(xlen, full_isa(false)),
            privilege,
            sv39: privilege != Priv::Machine,
            driver,
            level,
            modifies_code: false,
        };
        compare_programs_of(&Pool::programs(program, xlen), setup, seed, 30);
    }
}
