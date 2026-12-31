//! Random programs with calls, exceptions, special registers, exclusives and
//! stores into their own code, stopped after random numbers of instructions.
//!
//! The programs loop until the test stops them. Random register values send
//! some of their accesses and branches astray, which ends in faults. Both
//! processors then continue with new registers.

use rax_model_arm::common::cpu::ArmException;

use super::control::bl;
use super::encodings::{Encoding, VARIANTS};
use super::runtime::{devices, run_by_steps};
use super::semantics::Pool;
use super::*;
use crate::cortex_m::system::systick::csr;

/// The functions of a program start at multiples of this distance.
const FUNCTION_SIZE: u32 = 0x200;
const FUNCTIONS: u32 = 3;
const BX_LR: u16 = 0x4770;

/// The parts of a random program, by address.
pub(in crate::cortex_m) type Program = Vec<(u32, Vec<u16>)>;

/// Makes random programs for one variant.
pub(in crate::cortex_m) struct Generator {
    variant: CortexMVariant,
    pool: Pool,
    /// The functions that code can call.
    functions: Vec<u32>,
    /// Instructions that stores can replace by other 16-bit instructions.
    slots: Vec<u32>,
}

/// A piece of code under construction.
struct Part {
    base: u32,
    code: Vec<u16>,
    /// The instructions that branches can jump to, as indices.
    starts: Vec<usize>,
    /// The conditional branches without a target.
    branches: Vec<usize>,
}

impl Part {
    fn new(base: u32) -> Self {
        Part {
            base,
            code: Vec::new(),
            starts: Vec::new(),
            branches: Vec::new(),
        }
    }

    fn here(&self) -> u32 {
        self.base + 2 * self.code.len() as u32
    }

    /// Puts a 16-bit constant into a low register.
    fn constant(&mut self, register: u16, value: u32) {
        let (high, low) = ((value >> 8) as u16, value as u16 & 0xFF);
        self.code.extend([
            0x2000 | register << 8 | high,     // movs
            0x0200 | register << 3 | register, // lsls #8
            0x3000 | register << 8 | low,      // adds
        ]);
    }

    /// Gives the branches random targets in this part.
    fn finish(mut self, random: &mut Random) -> (u32, Vec<u16>) {
        for index in self.branches {
            let target = self.starts[random.below(self.starts.len() as u32) as usize];
            let offset = target as i32 - (index as i32 + 2);
            self.code[index] |= offset as u16 & 0xFF;
        }
        (self.base, self.code)
    }
}

/// ISB, at which native code can leave a region, or DSB or DMB.
fn barrier(random: &mut Random) -> [u16; 2] {
    let option = [0x8F6F, 0x8F6F, 0x8F4F, 0x8F5F][random.below(4) as usize];
    [0xF3BF, option]
}

impl Generator {
    pub fn new(variant: CortexMVariant, random: &mut Random) -> Self {
        Generator {
            variant,
            pool: Pool::new(variant, random),
            functions: Vec::new(),
            slots: Vec::new(),
        }
    }

    fn narrow(&self, random: &mut Random) -> u16 {
        loop {
            let Encoding { insn, wide } = self.pool.pick(random, 0);
            if !wide {
                return insn as u16;
            }
        }
    }

    /// An IT block, whose last instruction can be a call.
    fn conditional_block(&self, part: &mut Part, random: &mut Random) {
        let length = 1 + random.below(4);
        let mask = 1 << (4 - length);
        let choices = random.next() & 0xF & !(2 * mask - 1);
        let condition = random.below(14);
        part.code
            .push((0xBF00 | condition << 4 | choices | mask) as u16);
        for index in 1..=length {
            if index == length && random.below(4) == 0 {
                self.call(part, random);
            } else if random.below(8) == 0 {
                part.code.extend(barrier(random));
            } else {
                let it = if index == length { 0x08 } else { 0x04 };
                part.code.extend(self.pool.pick(random, it).halfwords());
            }
        }
    }

    fn call(&self, part: &mut Part, random: &mut Random) {
        if self.functions.is_empty() {
            part.code.push(NOP);
            return;
        }
        let function = self.functions[random.below(self.functions.len() as u32) as usize];
        part.code.extend(bl(part.here(), function));
    }

    /// Replaces an instruction that was emitted before, or the next one.
    fn change_code(&mut self, part: &mut Part, random: &mut Random) {
        let next = self.slots.is_empty() || random.below(3) == 0;
        let slot = if next {
            // Behind two constants and the store.
            part.here() + 2 * 7
        } else {
            self.slots[random.below(self.slots.len() as u32) as usize]
        };
        part.constant(6, slot);
        part.constant(5, self.narrow(random).into());
        // strh r5, [r6]
        part.code.push(0x8035);
        if next {
            self.slots.push(part.here());
            part.code.push(NOP);
        }
    }

    fn special_register(&self, part: &mut Part, random: &mut Random) {
        const REGISTERS: [u32; 9] = [0, 3, 8, 9, 16, 17, 18, 19, 20];
        let number = REGISTERS[random.below(9) as usize];
        if random.below(2) == 0 {
            part.code
                .extend(wide(0xF3EF_8000 | random.below(8) << 8 | number));
            return;
        }
        if matches!(number, 8 | 9) {
            part.constant(3, STACK + 4 * random.below(64));
        }
        part.code.extend(wide(0xF383_8800 | number));
    }

    /// An exclusive load and store of one size, mostly of the same bytes, with
    /// up to three other instructions between them.
    fn exclusives(&self, part: &mut Part, random: &mut Random) {
        part.constant(6, DATA + 4 * random.below(16));
        let size = random.below(3) as usize;
        part.code.extend(
            [
                [0xE856, 0x0F00], // ldrex r0, [r6]
                [0xE8D6, 0x0F4F], // ldrexb
                [0xE8D6, 0x0F5F], // ldrexh
            ][size],
        );
        for _ in 0..random.below(4) {
            match random.below(13) {
                0 => part.code.push(0x6071),             // str r1, [r6, #4]
                1 => part.code.extend([0xF3BF, 0x8F2F]), // clrex
                12 => part.code.extend(barrier(random)),
                2..=4 => {
                    part.branches.push(part.code.len());
                    part.code.push(0xD000 | (random.below(14) << 8) as u16);
                }
                5 => self.conditional_block(part, random),
                _ => part.code.extend(self.pool.pick(random, 0).halfwords()),
            }
        }
        part.starts.push(part.code.len());
        let size = if random.below(8) == 0 { 0 } else { size };
        part.code.extend(
            [
                [0xE846, 0x0100], // strex r1, r0, [r6]
                [0xE8C6, 0x0F41], // strexb
                [0xE8C6, 0x0F51], // strexh
            ][size],
        );
    }

    /// A load or store of many registers.
    fn long_list(&self, part: &mut Part, random: &mut Random) {
        part.constant(6, DATA + 0xFC0 + 4 * random.below(32));
        let form = [0xE896, 0xE886, 0xE916, 0xE906][random.below(4) as usize];
        part.code
            .extend([form, (random.next() & 0x5FFF) as u16 | 0x0C03]);
    }

    /// A table branch to one of the two instructions behind the table.
    fn table_branch(&self, part: &mut Part, random: &mut Random) {
        part.code.push(0x2000 | random.below(2) as u16); // movs r0, #index
        part.code.extend([0xE8DF, 0xF000, 0x0201]); // tbb [pc, r0]
        part.code.push(self.narrow(random));
        part.code.push(self.narrow(random));
    }

    fn item(&mut self, part: &mut Part, random: &mut Random) {
        part.starts.push(part.code.len());
        let thumb2 = self.variant.has_thumb2();
        match random.below(27) {
            0..=2 => {
                part.branches.push(part.code.len());
                part.code.push(0xD000 | (random.below(14) << 8) as u16);
            }
            // cbz and cbnz over up to two halfwords.
            3 if thumb2 => part.code.push(0xB100 | (random.next() & 0x0817) as u16),
            4 | 5 if thumb2 => self.conditional_block(part, random),
            6 => self.call(part, random),
            7 if !self.functions.is_empty() => {
                let function = self.functions[random.below(self.functions.len() as u32) as usize];
                part.constant(7, function | 1);
                part.code.push(0x47B8); // blx r7
            }
            8 => self.change_code(part, random),
            9 => self.special_register(part, random),
            10 => {
                let cps = 0xB660 | random.below(2) << 4 | 1 + random.below(3);
                part.code.push(cps as u16);
            }
            11 if thumb2 => self.exclusives(part, random),
            12 if thumb2 => self.long_list(part, random),
            13 if thumb2 => self.table_branch(part, random),
            14 => part
                .code
                .push([0xBF10, 0xBF20, 0xBF40, 0xDF03][random.below(4) as usize]),
            15 => {
                self.slots.push(part.here());
                part.code.push(NOP);
            }
            16 => part.code.extend(barrier(random)),
            _ => part.code.extend(self.pool.pick(random, 0).halfwords()),
        }
    }

    fn items(&mut self, part: &mut Part, random: &mut Random, most: u32) {
        for _ in 0..random.below(most + 1) {
            self.item(part, random);
        }
    }

    /// A function that returns in one of several ways.
    fn function(&mut self, base: u32, random: &mut Random) -> (u32, Vec<u16>) {
        let mut part = Part::new(base);
        part.starts.push(0);
        let ways = if self.variant.has_thumb2() { 5 } else { 2 };
        match random.below(ways) {
            0 => {
                self.items(&mut part, random, 3);
                part.code.push(BX_LR);
            }
            1 => {
                part.code.push(0xB510); // push {r4, lr}
                self.items(&mut part, random, 6);
                part.code.push(0xBD10); // pop {r4, pc}
            }
            2 => {
                part.code.extend([0xE92D, 0x41F0]); // push.w {r4-r8, lr}
                self.items(&mut part, random, 6);
                part.code.extend([0xE8BD, 0x81F0]); // pop.w {r4-r8, pc}
            }
            3 => {
                part.code.extend([0xF84D, 0xED04]); // str lr, [sp, #-4]!
                self.items(&mut part, random, 6);
                part.code.extend([0xF85D, 0xFB04]); // ldr pc, [sp], #4
            }
            _ => {
                part.code.extend([0x2803, 0xBF08, BX_LR]); // cmp r0, #3; bxeq lr
                self.items(&mut part, random, 3);
                part.code.push(BX_LR);
            }
        }
        part.finish(random)
    }

    /// A program that starts at [`CODE`] and loops, with a handler for all
    /// exceptions at [`HANDLER`].
    pub fn program(&mut self, random: &mut Random) -> Program {
        self.functions.clear();
        self.slots.clear();
        let mut program = Vec::new();
        for index in 0..FUNCTIONS {
            let base = CODE + 0x800 + index * FUNCTION_SIZE;
            program.push(self.function(base, random));
            self.functions.push(base);
        }
        let mut main = Part::new(CODE);
        while main.starts.len() < 30 {
            self.item(&mut main, random);
        }
        let offset = -(main.code.len() as i32 + 2);
        main.code.push(0xE000 | offset as u16 & 0x7FF);
        program.push(main.finish(random));

        let mut handler = Part::new(HANDLER);
        handler.starts.push(0);
        handler.code.push(0x3401); // adds r4, #1
        if random.below(2) == 0 {
            handler.code.push(BX_LR);
        } else {
            handler.code.push(0xB500); // push {lr}
            self.items(&mut handler, random, 3);
            handler.code.push(0xBD00); // pop {pc}
        }
        program.push(handler.finish(random));
        program
    }
}

/// A number of instructions that is often small.
pub(in crate::cortex_m) fn budget(random: &mut Random) -> u64 {
    let most = [1, 20, 200, 2000][random.below(4) as usize];
    u64::from(1 + random.below(most))
}

/// Configures the timer, the interrupts and the traps of both processors.
pub(super) fn set_devices(pair: &mut Pair, random: &mut Random) {
    let reload = 1 + random.below(300);
    let timer = random.below(3) != 0;
    let priorities = [random.next(), random.next(), random.next()];
    let traps = random.below(4);
    pair.both(|cpu| {
        set_traps(cpu, traps & 1 != 0, traps & 2 != 0);
        cpu.systick_mut().write_rvr(reload);
        if timer {
            cpu.systick_mut()
                .write_csr(csr::ENABLE | csr::CLKSOURCE | csr::TICKINT);
        }
        let nvic = cpu.nvic_mut();
        nvic.set_system_priority(number::SYS_TICK, priorities[0] as u8);
        nvic.set_system_priority(number::PEND_SV, priorities[1] as u8);
        for irq in 0..4 {
            nvic.enable(irq);
            nvic.set_priority(irq, (priorities[2] >> (8 * irq)) as u8);
        }
    });
}

/// Runs `limit` steps with interrupts and returns the result.
#[track_caller]
pub(super) fn run_with_interrupts(pair: &mut Pair, limit: u64, context: &str) -> String {
    let native = format!("{:?}", pair.native.run_for(limit));
    let interpreted = run_by_steps(&mut pair.interpreted, limit);
    assert_eq!(native, interpreted, "result (native left) {context}");
    pair.compare(|| context.into());
    assert_eq!(
        devices(&pair.native),
        devices(&pair.interpreted),
        "{context}"
    );
    native
}

/// Starts both processors at [`CODE`] with new registers.
pub(super) fn restart(pair: &mut Pair, random: &mut Random) {
    pair.randomize(random);
    pair.both(|cpu| cpu.sleeping = false);
    pair.enter(CODE, 0);
}

#[test]
fn programs_with_interrupts_agree_with_the_interpreter() {
    const PROGRAMS: u32 = 60;
    let mut random = Random::new(0x57E5_5000);
    let mut calls = 0;
    for variant in VARIANTS {
        let mut generator = Generator::new(variant, &mut random);
        let mut pair = Pair::new(variant);
        let (mut native, mut performed, mut cold) = (0, 0, 0);
        let mut taken = 0;
        for number in 0..PROGRAMS {
            let program = generator.program(&mut random);
            pair.prepare(&mut random, &[]);
            for (address, code) in &program {
                pair.code(*address, code);
            }
            set_devices(&mut pair, &mut random);
            let jit = pair.native.jit.as_mut().unwrap();
            // At once, also when the code changes, or after some arrivals.
            let arrivals = random.below(4);
            jit.hot_arrivals = arrivals;
            jit.verify = random.below(4) == 0;
            let interrupts = random.below(3) != 0;
            // Single steps with interrupts leave the exception of an SVC to
            // the embedder.
            let takes_calls = !interrupts && random.below(4) != 0;
            pair.both(|cpu| cpu.takes_calls = takes_calls);
            pair.enter(CODE, 0);
            for round in 0..40 {
                let limit = budget(&mut random);
                let context = || {
                    format!("{variant:?} program {number}, round {round} of {limit}: {program:x?}")
                };
                if interrupts {
                    let result = run_with_interrupts(&mut pair, limit, &context());
                    if ["Err", "Ok(Breakpoint", "Ok(Wf"]
                        .iter()
                        .any(|stop| result.starts_with(stop))
                    {
                        restart(&mut pair, &mut random);
                    }
                    taken += u32::from(result.contains("ExceptionTaken"));
                    let irq = random.below(8) as u16;
                    if irq < 4 {
                        pair.both(|cpu| cpu.inject_exception(ArmException::Irq(irq)).unwrap());
                    }
                } else {
                    let progress = pair.run_described(limit, context);
                    let failed = progress.stop.is_some_and(|stop| !stop.retired());
                    if failed || pair.native.sleeping {
                        restart(&mut pair, &mut random);
                    }
                }
            }
            let counts = stats(&pair.native);
            native += counts.native;
            calls += counts.calls;
            performed += counts.performed;
            cold += counts.cold;
            assert_eq!((counts.failed, counts.interpreted), (0, 0), "{program:x?}");
            assert!(
                arrivals != 0 || counts.cold == 0,
                "{} cold instructions: {program:x?}",
                counts.cold
            );
            compile_eagerly(&mut pair.native);
            pair.native.jit.as_mut().unwrap().stats = Stats::default();
        }
        println!(
            "{variant:?}: {native} native instructions, {performed} of the runtime, {cold} of \
             the interpreter, {taken} exceptions"
        );
        assert!(native > u64::from(PROGRAMS) * 200);
        assert!(taken > PROGRAMS);
    }
    println!("{calls} calls and returns without the interpreter");
    // A few programs make most of them, so the number depends on the seed.
    assert!(calls > 0);
}
