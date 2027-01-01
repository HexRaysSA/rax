//! Instructions that execute on the host address of their memory operand, against
//! the general forms, which other tests compare with the interpreter.

use std::collections::HashMap;

use super::compact::PC;
use super::*;
use crate::SmirLowerer;
use rax_smir::ir::X86LiftMode;

/// How the code of a region is put together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Form {
    /// Instructions execute on the host address of their operand.
    host: bool,
    /// Blocks call the translation.
    compact: bool,
    /// The region uses the registers that it does not name.
    borrows: bool,
    /// The region keeps registers in the state.
    spares: SparedRegisters,
}

const GENERAL: Form = Form {
    host: false,
    compact: false,
    borrows: false,
    spares: SparedRegisters::Never,
};

struct Lowered {
    code: Vec<u8>,
    entry: usize,
    /// Number of borrowed registers.
    borrowed: usize,
    /// Bits of the registers from R8 to R15 in the state.
    spared: u8,
}

fn lift(code: &[u8], mode: X86LiftMode) -> SmirFunction {
    let mut lifter = X86_64Lifter::strict();
    lifter.set_mode(mode);
    lifter.set_interpreter_frontiers(true);
    lifter.set_instruction_retirement(true);
    let mut context = LiftContext::new(SourceArch::X86_64);
    lifter
        .lift_function_from_slice(PC & lift_mask(mode), code, &mut context)
        .unwrap_or_else(|error| panic!("{code:02X?}: {error:?}"))
}

/// Bits of a guest PC.
fn lift_mask(mode: X86LiftMode) -> u64 {
    match mode {
        X86LiftMode::Mode64 => u64::MAX,
        _ => 0xFFFF,
    }
}

/// Lower a program that ends with HLT, where the region leaves.
fn lower(code: &[u8], mode: X86LiftMode, form: Form) -> Lowered {
    try_lower(code, mode, form).unwrap_or_else(|error| panic!("{form:?} {code:02X?}: {error:?}"))
}

fn try_lower(code: &[u8], mode: X86LiftMode, form: Form) -> Result<Lowered, LowerError> {
    let function = lift(code, mode);
    let end = (PC & lift_mask(mode)) + code.len() as u64 - 1;
    let exits: HashMap<_, _> = function
        .blocks
        .iter()
        .filter(|block| block.guest_pc == end)
        .map(|block| (block.id, end))
        .collect();
    assert!(!exits.is_empty(), "{code:02X?}: no block at the end");
    let mut lowerer = X86_64Lowerer::new();
    lowerer.set_host_operands(form.host);
    lowerer.set_compact_code(form.compact);
    lowerer.set_borrowed_registers(form.borrows);
    lowerer.set_spared_registers(form.spares);
    // With more registers for probes, shared lookups find accesses to two pages for
    // which the general forms call a helper. The tests count these calls.
    lowerer.set_shared_pages(form.spares == SparedRegisters::Never);
    lowerer.set_mem_helpers(true);
    lowerer.set_jit_fault_deopt_guards(true);
    lowerer.set_native_exits(exits);
    let result = lowerer.lower_function(&function)?;
    assert!(result.relocations.is_empty());
    Ok(Lowered {
        code: lowerer.finalize()?,
        entry: result.entry_offset,
        borrowed: lowerer.borrowed_registers(),
        spared: lowerer.spared_registers(),
    })
}

/// A program names more of R8 to R15 than a region can without lending too few, if it is
/// worth it: the least used ones go to the state. Only an x86-64 host with LAHF in 64-bit
/// mode lends registers.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_least_used_registers_go_to_the_state() {
    // A loop that names R8 to R13, where R12 and R13 have one use in front of it.
    let lowered = |accesses: usize, spares| {
        let mut code = vec![0x4D, 0x01, 0xEC]; // add r12, r13
        let start = code.len();
        code.extend([0x4D, 0x01, 0xC8].repeat(2)); // add r8, r9
        code.extend([0x4D, 0x01, 0xDA].repeat(2)); // add r10, r11
        code.extend([0x4C, 0x03, 0x07].repeat(accesses)); // add r8, [rdi]
        code.extend([0xFF, 0xC9, 0x75]); // dec ecx and jnz
        let distance = code.len() + 1 - start;
        code.push((distance as u8).wrapping_neg());
        code.push(0xF4); // hlt
        let form = Form {
            host: true,
            compact: false,
            borrows: true,
            spares,
        };
        let lowered = lower(&code, X86LiftMode::Mode64, form);
        (lowered.spared, lowered.borrowed)
    };
    assert_eq!(lowered(3, SparedRegisters::Never), (0, 2));
    assert_eq!(lowered(3, SparedRegisters::IfUseful), (0x30, 4));
    assert_eq!(lowered(3, SparedRegisters::Always), (0x30, 4));
    // Nothing gains time without an access.
    assert_eq!(lowered(0, SparedRegisters::IfUseful), (0, 0));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn an_instruction_with_a_memory_operand_takes_fewer_bytes() {
    let cases: [(&str, &[u8]); 5] = [
        ("cmp byte [rdi], 5", &[0x80, 0x3F, 0x05]),
        ("add rax, [rbx + rcx*8]", &[0x48, 0x03, 0x04, 0xCB]),
        ("add [rbx], rcx", &[0x48, 0x01, 0x0B]),
        ("inc dword [rsi]", &[0xFF, 0x06]),
        ("movzx eax, byte [rsi]", &[0x0F, 0xB6, 0x06]),
    ];
    for (name, instruction) in cases {
        let size = |form, count: usize| {
            let mut code = instruction.repeat(count);
            code.push(0xF4);
            lower(&code, X86LiftMode::Mode64, form).code.len()
        };
        for compact in [false, true] {
            let site = |host| {
                let form = Form {
                    host,
                    compact,
                    borrows: true,
                    spares: SparedRegisters::Never,
                };
                (size(form, 12) - size(form, 4)) / 8
            };
            let (general, host) = (site(false), site(true));
            assert!(
                host * 4 < general * 3,
                "{name} compact={compact}: {host} bytes against {general}"
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod native {
    use super::super::compact::native::{BASE, Memory, STATUS, state};
    use super::*;
    use crate::admission::{ExecMem, GuestRegs};

    /// SplitMix64.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut value = self.0;
            value = (value ^ value >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            value = (value ^ value >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
            value ^ value >> 31
        }

        fn below(&mut self, count: usize) -> usize {
            (self.next() % count as u64) as usize
        }

        fn pick<T: Copy>(&mut self, choices: &[T]) -> T {
            choices[self.below(choices.len())]
        }

        fn one_in(&mut self, count: usize) -> bool {
            self.below(count) == 0
        }
    }

    /// Roles of the registers in a program. A register with an address keeps
    /// its value.
    struct Roles {
        bases: [u8; 2],
        index: u8,
        values: Vec<u8>,
    }

    impl Roles {
        /// `free` registers from R8 to R15 have no role, and those above R15 have one if
        /// the guest has APX.
        fn new(random: &mut Random, mode: X86LiftMode, free: usize, apx: bool) -> Self {
            let mut registers: Vec<u8> = match mode {
                X86LiftMode::Mode64 if apx => (0..=31).collect(),
                X86LiftMode::Mode64 => (0..=15).collect(),
                _ => (0..=7).collect(),
            };
            for position in (1..registers.len()).rev() {
                registers.swap(position, random.below(position + 1));
            }
            let mut left = free;
            registers.retain(|register| {
                let is_free = left > 0 && (8..16).contains(register);
                left -= usize::from(is_free);
                !is_free
            });
            // Most registers with an address are in the host.
            registers.sort_by_key(|&register| register > 15);
            let index = registers
                .iter()
                .position(|&register| register != 4)
                .expect("an index register");
            let index = registers.remove(index);
            let last = registers.pop().expect("a base register");
            let first = registers.remove(0);
            Self {
                bases: [first, last],
                index,
                values: registers,
            }
        }
    }

    /// What an instruction does to the status flags. A CPU gives an undefined flag
    /// any value, for example the one of a host instruction in front.
    #[derive(Clone, Copy)]
    struct FlagEffect {
        defined: u64,
        undefined: u64,
    }

    impl FlagEffect {
        const CF: u64 = 1;
        const AF: u64 = 1 << 4;
        const OF: u64 = 1 << 11;

        const NONE: Self = Self::defining(0);
        const ARITHMETIC: Self = Self::defining(STATUS);
        /// INC and DEC.
        const COUNT: Self = Self::defining(STATUS & !Self::CF);
        const LOGIC: Self = Self {
            defined: STATUS & !Self::AF,
            undefined: Self::AF,
        };
        const MULTIPLICATION: Self = Self {
            defined: Self::CF | Self::OF,
            undefined: STATUS & !(Self::CF | Self::OF),
        };

        const fn defining(defined: u64) -> Self {
            Self {
                defined,
                undefined: 0,
            }
        }

        /// The effect of ADD, OR, ADC, SBB, AND, SUB, XOR and CMP.
        fn of_digit(digit: u8) -> Self {
            match digit {
                1 | 4 | 6 => Self::LOGIC,
                _ => Self::ARITHMETIC,
            }
        }

        /// The undefined flags behind the instruction, with those in front.
        fn after(self, undefined: u64) -> u64 {
            undefined & !self.defined | self.undefined
        }
    }

    struct Generator<'a> {
        random: &'a mut Random,
        roles: Roles,
        mode: X86LiftMode,
        code: Vec<u8>,
        /// The flags without a defined value in front of the next instruction.
        undefined: u64,
    }

    #[derive(Clone, Copy)]
    struct Operand {
        base: u8,
        index: Option<(u8, u8)>,
        displacement: i8,
        /// Address size of 32 bits in 64-bit code.
        narrow: bool,
        /// FS is the segment.
        segment: bool,
    }

    impl Generator<'_> {
        /// Encode an instruction of map 0 or 1. `reg` is a register or a digit.
        fn emit(
            &mut self,
            size: usize,
            escape: bool,
            opcode: u8,
            reg: u8,
            memory: Option<Operand>,
            rm: u8,
        ) {
            let (base, index) = match memory {
                Some(memory) => (memory.base, memory.index),
                None => (rm, None),
            };
            if memory.is_some_and(|memory| memory.segment) {
                self.code.push(0x64);
            }
            if memory.is_some_and(|memory| memory.narrow) {
                self.code.push(0x67);
            }
            if size == 2 {
                self.code.push(0x66);
            }
            let index_register = index.map_or(0, |(register, _)| register);
            let high = |register: u8, bit: u8| u8::from(register & 8 != 0) << bit;
            let higher = |register: u8, bit: u8| u8::from(register & 16 != 0) << bit;
            let low = u8::from(size == 8) << 3
                | high(reg, 2)
                | high(index_register, 1)
                | high(base, 0)
                | higher(reg, 6)
                | higher(index_register, 5)
                | higher(base, 4);
            if self.mode == X86LiftMode::Mode64 {
                if low > 0xF {
                    // REX2 selects the map as well.
                    self.code.extend([0xD5, low | u8::from(escape) << 7]);
                } else {
                    self.code.push(0x40 | low);
                    if escape {
                        self.code.push(0x0F);
                    }
                }
            } else if escape {
                self.code.push(0x0F);
            }
            self.code.push(opcode);
            let field = (reg & 7) << 3;
            let Some(memory) = memory else {
                self.code.push(0xC0 | field | base & 7);
                return;
            };
            match index {
                None if base & 7 != 4 => self.code.push(0x40 | field | base & 7),
                None => self.code.extend([0x44 | field, 0x20 | base & 7]),
                Some((index, shift)) => {
                    let sib = shift << 6 | (index & 7) << 3 | base & 7;
                    self.code.extend([0x44 | field, sib]);
                }
            }
            self.code.push(memory.displacement as u8);
        }

        fn operand(&mut self) -> Operand {
            let random = &mut *self.random;
            let is_long = self.mode == X86LiftMode::Mode64;
            Operand {
                base: random.pick(&self.roles.bases),
                index: random
                    .one_in(3)
                    .then(|| (self.roles.index, random.below(4) as u8)),
                displacement: random.next() as i8 >> 3,
                narrow: is_long && random.one_in(6),
                segment: random.one_in(8),
            }
        }

        fn sizes(&self) -> &'static [usize] {
            match self.mode {
                X86LiftMode::Mode64 => &[1, 2, 4, 8],
                _ => &[1, 2, 4],
            }
        }

        /// Register that an instruction can change. In 32-bit code, the byte
        /// registers behind BL are parts of the first four. At least one of
        /// those holds a value, because an address takes three registers.
        fn value(&mut self, size: usize) -> u8 {
            loop {
                let register = self.random.pick(&self.roles.values);
                if self.mode == X86LiftMode::Mode64 || size > 1 || register < 4 {
                    return register;
                }
            }
        }

        fn immediate(&mut self, size: usize) {
            let value = self.random.next().to_le_bytes();
            self.code.extend(&value[..size.min(4)]);
        }

        /// Encode a random instruction that reads no undefined flag.
        fn instruction(&mut self) -> FlagEffect {
            let sizes = self.sizes();
            let size = self.random.pick(sizes);
            let wide = u8::from(size > 1);
            let choice = self.random.below(19);
            let register = self.value(size);
            let memory = Some(self.operand());
            let digit = self.random.below(8) as u8;
            match choice {
                0 | 1 => {
                    self.emit(size, false, 0x8A | wide, register, memory, 0);
                    FlagEffect::NONE
                }
                2 | 3 => {
                    self.emit(size, false, 0x88 | wide, register, memory, 0);
                    FlagEffect::NONE
                }
                4 => {
                    self.emit(size, false, 0xC6 | wide, 0, memory, 0);
                    self.immediate(size);
                    FlagEffect::NONE
                }
                5 | 6 => {
                    self.emit(size, false, digit << 3 | 2 | wide, register, memory, 0);
                    FlagEffect::of_digit(digit)
                }
                7 | 8 => {
                    self.emit(size, false, digit << 3 | wide, register, memory, 0);
                    FlagEffect::of_digit(digit)
                }
                9 | 10 => {
                    self.emit(size, false, 0x80 | wide, digit, memory, 0);
                    self.immediate(size);
                    FlagEffect::of_digit(digit)
                }
                11 if size > 1 => {
                    self.emit(size, false, 0x83, digit, memory, 0);
                    self.immediate(1);
                    FlagEffect::of_digit(digit)
                }
                11 | 12 => {
                    self.emit(size, false, 0x84 | wide, register, memory, 0);
                    FlagEffect::LOGIC
                }
                13 => {
                    // TEST in two encodings, NOT and NEG.
                    let digit = digit & 3;
                    self.emit(size, false, 0xF6 | wide, digit, memory, 0);
                    match digit {
                        0 | 1 => {
                            self.immediate(size);
                            FlagEffect::LOGIC
                        }
                        2 => FlagEffect::NONE,
                        _ => FlagEffect::ARITHMETIC,
                    }
                }
                14 => {
                    self.emit(size, false, 0xFE | wide, digit & 1, memory, 0);
                    FlagEffect::COUNT
                }
                15 if size > 1 => {
                    // MOVZX and MOVSX.
                    let opcode = 0xB6 | (digit & 1) << 3 | digit >> 1 & 1;
                    self.emit(size, true, opcode, register, memory, 0);
                    FlagEffect::NONE
                }
                16 if size > 1 => {
                    match digit & 3 {
                        0 | 1 => self.emit(size, true, 0xAF, register, memory, 0),
                        2 => {
                            self.emit(size, false, 0x69, register, memory, 0);
                            self.immediate(size);
                        }
                        _ => {
                            self.emit(size, false, 0x6B, register, memory, 0);
                            self.immediate(1);
                        }
                    }
                    FlagEffect::MULTIPLICATION
                }
                15 | 16 => FlagEffect::NONE,
                17 if size == 8 => {
                    self.emit(size, false, 0x63, register, memory, 0);
                    FlagEffect::NONE
                }
                17 => {
                    // SETcc reads the flags. The first four conditions are those
                    // of OF and CF, which every instruction here defines or keeps.
                    let register = self.value(1);
                    let has_all = self.undefined & !FlagEffect::AF == 0;
                    let condition = self.random.below(if has_all { 16 } else { 4 });
                    self.emit(1, true, 0x90 | condition as u8, 0, None, register);
                    FlagEffect::NONE
                }
                _ => {
                    let from = self.value(size);
                    self.emit(size, false, digit << 3 | wide, from, None, register);
                    FlagEffect::of_digit(digit)
                }
            }
        }
    }

    struct Outcome {
        state: GuestRegs,
        memory: Memory,
    }

    fn run(exec: &ExecMem, entry: usize, start: &GuestRegs, refused: usize) -> Outcome {
        let mut memory = Memory::new();
        memory.refused = refused;
        let table = memory.table();
        let mut state = start.clone();
        state.jit_read_tlb = table.as_ptr() as u64;
        state.jit_write_tlb = table.as_ptr() as u64;
        state.ctx = (&mut memory as *mut Memory) as u64;
        exec.run(entry, &mut state);
        Outcome { state, memory }
    }

    /// Run a random program in both forms, which `free` registers from R8 to R15
    /// have no part in. Without APX, the region keeps registers in the state. Returns
    /// the number of borrowed registers.
    fn compare(mode: X86LiftMode, free: usize, apx: bool, seed: u64) -> usize {
        let mut random = Random(seed);
        let roles = Roles::new(&mut random, mode, free, apx);
        let mut start = state();
        start.fs_base = 0x40;
        if mode != X86LiftMode::Mode64 {
            start.gpr = start.gpr.map(|value| u64::from(value as u32));
        }
        // Each of these is near the end of a page or away from it. The table
        // does not have the third page.
        for base in roles.bases {
            let places = [0x800, 0xFF0, 0x1008, 0x1FE8, 0x2100];
            start.gpr[usize::from(base)] = BASE + random.pick(&places);
        }
        start.gpr[usize::from(roles.index)] = random.below(4) as u64;
        let mut code = Vec::new();
        if mode == X86LiftMode::Mode64 {
            for register in 8..16 {
                let is_base = roles.bases.contains(&register);
                if is_base || roles.index == register || roles.values.contains(&register) {
                    let fields = (register & 7) * 9;
                    code.extend([0x4D, 0x89, 0xC0 | fields]); // mov r, r
                }
            }
        }
        let mut generator = Generator {
            random: &mut random,
            roles,
            mode,
            code: Vec::new(),
            undefined: 0,
        };
        // Offsets of instructions and the undefined flags in front of them.
        let mut undefined_flags = vec![(0, 0)];
        for _ in 0..12 {
            generator.code.clear();
            let effect = generator.instruction();
            // A callout executes what the general forms refuse.
            let mut instruction = generator.code.clone();
            instruction.push(0xF4);
            if try_lower(&instruction, mode, GENERAL).is_ok() {
                code.append(&mut generator.code);
                generator.undefined = effect.after(generator.undefined);
                undefined_flags.push((code.len() as u64, generator.undefined));
            }
        }
        code.push(0xF4); // hlt

        let mut borrowed = 0;
        for compact in [false, true] {
            let [general, host] = [false, true].map(|host| {
                let form = Form {
                    host,
                    compact,
                    borrows: host,
                    spares: if host && !apx {
                        SparedRegisters::Always
                    } else {
                        SparedRegisters::Never
                    },
                };
                lower(&code, mode, form)
            });
            borrowed = host.borrowed;
            let in_state = host.spared.count_ones() as usize;
            assert!(apx || in_state == borrowed.saturating_sub(free));
            let executables =
                [&general, &host].map(|lowered| ExecMem::new(&lowered.code).expect("memory"));
            let mut calls = 0;
            let mut refused = 0;
            while refused <= calls {
                let expected = run(&executables[0], general.entry, &start, refused);
                let actual = run(&executables[1], host.entry, &start, refused);
                let context = format!(
                    "seed={seed:#x} free={free} apx={apx} compact={compact} refused={refused} \
                     {mode:?} {code:02X?}"
                );
                // The words behind R15 belong to the region if the guest has no APX.
                let count = if apx { 32 } else { 16 };
                let registers = |outcome: &Outcome| outcome.state.gpr[..count].to_vec();
                assert_eq!(registers(&actual), registers(&expected), "{context}");
                assert_eq!(actual.state.exit_pc, expected.state.exit_pc, "{context}");
                assert_eq!(
                    actual.state.retired_count, expected.state.retired_count,
                    "{context}"
                );
                let offset = expected.state.exit_pc - (PC & lift_mask(mode));
                let undefined = undefined_flags
                    .iter()
                    .rfind(|(start, _)| *start <= offset)
                    .map_or(0, |(_, flags)| *flags);
                assert_eq!(
                    actual.state.rflags & STATUS & !undefined,
                    expected.state.rflags & STATUS & !undefined,
                    "{context} undefined={undefined:#x}"
                );
                assert_eq!(
                    actual.memory.accesses, expected.memory.accesses,
                    "{context}"
                );
                assert!(actual.memory.bytes == expected.memory.bytes, "{context}");
                calls = calls.max(expected.memory.accesses);
                refused += 1;
            }
        }
        borrowed
    }

    #[test]
    fn random_programs_match_the_general_forms() {
        const PROGRAMS: u64 = 400;
        for (mode, free) in [
            (X86LiftMode::Mode64, 0),
            (X86LiftMode::Mode64, 1),
            (X86LiftMode::Mode64, 2),
            (X86LiftMode::Mode64, 3),
            (X86LiftMode::Mode64, 5),
            // 32-bit code has none of these registers.
            (X86LiftMode::Mode32, 8),
        ] {
            let least = free.min(4);
            let borrowing = (0..PROGRAMS)
                .filter(|&index| compare(mode, free, true, index << 16 | free as u64) >= least)
                .count();
            // The other programs have fewer than three such accesses.
            assert!(borrowing > 200, "{mode:?} {free}: {borrowing}");
        }
    }

    #[test]
    fn random_programs_with_registers_in_the_state_match_the_general_forms() {
        const PROGRAMS: u64 = 600;
        for free in 0..4 {
            let lending = (0..PROGRAMS)
                .filter(|&index| {
                    let seed = index << 16 | 0x5A00 | free as u64;
                    compare(X86LiftMode::Mode64, free, false, seed) == 4
                })
                .count();
            // The other programs have an operation whose registers have to stay in the host.
            assert!(lending > 200, "{free}: {lending}");
        }
    }
}
