//! The replacements against the instructions of a host that has the extensions.

use super::steps::{Insn, insn};
use super::{MemoryStep, Replacement, Source, VexInstruction, replace, replace_cipher};

const fn wide(map: u8, prefix: u8, opcode: u8) -> Insn {
    Insn {
        wide: true,
        ..insn(map, prefix, opcode)
    }
}

fn registers(insn: Insn, register: u8, first: u8, source: u8) -> VexInstruction {
    VexInstruction {
        insn,
        register,
        first,
        source: Source::Register(source),
        immediate: None,
    }
}

/// Whether the target of `vpaddd` and its relatives costs one instruction, a copy or a
/// change of the operands.
#[test]
fn legacy_forms_keep_their_sources() {
    let paddd = insn(1, 1, 0xFE);
    let bytes = |instruction| {
        let replacement = replace(instruction).unwrap();
        assert_eq!((&replacement.memory, replacement.after.len()), (&None, 0));
        replacement.before
    };
    // llvm-mc -triple=x86_64 -show-encoding
    // paddd %xmm3, %xmm1
    assert_eq!(bytes(registers(paddd, 1, 1, 3)), [0x66, 0x0F, 0xFE, 0xCB]);
    // movaps %xmm2, %xmm1; paddd %xmm3, %xmm1
    assert_eq!(
        bytes(registers(paddd, 1, 2, 3)),
        [0x0F, 0x28, 0xCA, 0x66, 0x0F, 0xFE, 0xCB]
    );
    // paddd %xmm2, %xmm1
    assert_eq!(bytes(registers(paddd, 1, 2, 1)), [0x66, 0x0F, 0xFE, 0xCA]);
    // movaps %xmm9, %xmm12; pslld $7, %xmm12
    let shift = VexInstruction {
        immediate: Some(7),
        ..registers(insn(1, 1, 0x72), 6, 12, 9)
    };
    assert_eq!(
        bytes(shift),
        [0x45, 0x0F, 0x28, 0xE1, 0x66, 0x41, 0x0F, 0x72, 0xF4, 0x07]
    );
}

#[test]
fn a_memory_operand_that_is_not_aligned_has_a_register() {
    let paddd = insn(1, 1, 0xFE);
    let memory = |is_aligned| {
        replace(VexInstruction {
            source: Source::Memory { is_aligned },
            ..registers(paddd, 1, 1, 0)
        })
        .unwrap()
    };
    let direct = MemoryStep {
        insn: paddd,
        register: 1,
        immediate: None,
        depth: 0,
    };
    assert_eq!(
        memory(true),
        Replacement {
            memory: Some(direct),
            ..Replacement::default()
        }
    );
    let loaded = memory(false);
    let step = loaded.memory.unwrap();
    assert_eq!((step.insn, step.register > 1), (insn(1, 0, 0x10), true));
    assert!(!loaded.before.is_empty() && !loaded.after.is_empty() && step.depth > 0);
}

/// Without a replacement, a lowerer has to refuse the instruction.
#[test]
fn unknown_instructions_have_no_replacement() {
    // PEXT, VPGATHERDD, VPERMQ and VFMADD231PH.
    for insn in [
        wide(2, 2, 0xF5),
        insn(2, 1, 0x90),
        wide(3, 1, 0x00),
        insn(6, 1, 0xB8),
    ] {
        assert_eq!(replace(registers(insn, 1, 2, 3)), None, "{insn:02x?}");
    }
    // PADDUSB has the opcode of AESENC in another map, and SHA256RNDS2 no prefix.
    for insn in [insn(1, 1, 0xDC), insn(2, 0, 0xCB), insn(3, 1, 0x0F)] {
        let replacement = replace_cipher(registers(insn, 1, 2, 3));
        assert_eq!(replacement, None, "{insn:02x?}");
    }
}

#[cfg(all(target_arch = "x86_64", feature = "jit"))]
mod host {
    use rax_core::extensions::x86_64::{Extensions, host};

    use super::*;
    use crate::lower::x86_64::older_hosts::replace_mix_columns;
    use crate::lower::x86_64::older_hosts::sequence::{emit_opcode, emit_registers};
    use crate::lower::x86_64::older_hosts::steps::{
        LDMXCSR_STMXCSR, LOAD, MOVUPS, MOVUPS_STORE, STORE,
    };
    use crate::runtime::ExecMem;

    const RAX: u8 = 0;
    const RCX: u8 = 1;
    const RDI: u8 = 7;

    /// What the code reads and writes.
    #[repr(C, align(16))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct State {
        vectors: [[u64; 2]; 16],
        general: [u64; 2],
        mxcsr: u32,
        padding: [u32; 3],
        memory: [u64; 2],
        /// The second and third one are an operand that is not aligned.
        unaligned: [u64; 4],
    }

    const GENERAL: i32 = 256;
    const MXCSR: i32 = 272;
    const MEMORY: i32 = 288;
    const UNALIGNED: i32 = 312;

    /// `insn` with `[rdi + offset]`.
    fn emit_state(code: &mut Vec<u8>, insn: Insn, register: u8, offset: i32) {
        emit_opcode(code, insn, register, 0);
        code.push(0x80 | (register & 7) << 3 | RDI);
        code.extend(offset.to_le_bytes());
    }

    /// The bytes of a function that takes a pointer to the state and runs `body`.
    fn function(body: &[u8]) -> Vec<u8> {
        let mut code = vec![0x57, 0x48, 0x83, 0xEC, 0x10]; // push rdi; sub rsp, 16
        code.extend([0x0F, 0xAE, 0x1C, 0x24]); // stmxcsr [rsp]
        emit_state(&mut code, LDMXCSR_STMXCSR, LOAD, MXCSR);
        for register in 0..16u8 {
            emit_state(&mut code, MOVUPS, register, 16 * i32::from(register));
        }
        let general = [(RAX, GENERAL), (RCX, GENERAL + 8)];
        for (register, offset) in general {
            code.extend([0x48, 0x8B, 0x80 | register << 3 | RDI]);
            code.extend(offset.to_le_bytes());
        }
        code.extend(body);
        for register in 0..16u8 {
            emit_state(&mut code, MOVUPS_STORE, register, 16 * i32::from(register));
        }
        for (register, offset) in general {
            code.extend([0x48, 0x89, 0x80 | register << 3 | RDI]);
            code.extend(offset.to_le_bytes());
        }
        emit_state(&mut code, LDMXCSR_STMXCSR, STORE, MXCSR);
        code.extend([0x0F, 0xAE, 0x14, 0x24]); // ldmxcsr [rsp]
        code.extend([0x48, 0x83, 0xC4, 0x10, 0x5F, 0xC3]); // add rsp, 16; pop rdi; ret
        code
    }

    /// Where the memory operand of an instruction is.
    fn memory_offset(source: Source) -> Option<i32> {
        match source {
            Source::Register(_) => None,
            Source::Memory { is_aligned: true } => Some(MEMORY),
            Source::Memory { is_aligned: false } => Some(UNALIGNED),
        }
    }

    fn vex_bytes(instruction: VexInstruction) -> Vec<u8> {
        let VexInstruction {
            insn,
            register,
            first,
            source,
            immediate,
        } = instruction;
        let base = match source {
            Source::Register(source) => source,
            Source::Memory { .. } => RDI,
        };
        let inverted = |register: u8| u8::from(register < 8);
        let mut code = vec![
            0xC4,
            inverted(register) << 7 | 0x40 | inverted(base) << 5 | insn.map,
            u8::from(insn.wide) << 7 | (!first & 15) << 3 | insn.prefix,
            insn.opcode,
        ];
        let modrm = (register & 7) << 3 | base & 7;
        match memory_offset(source) {
            None => code.push(0xC0 | modrm),
            Some(offset) => {
                code.push(0x80 | modrm);
                code.extend(offset.to_le_bytes());
            }
        }
        code.extend(immediate);
        code
    }

    fn replaced_bytes(instruction: VexInstruction, replacement: Option<Replacement>) -> Vec<u8> {
        let replacement = replacement.unwrap_or_else(|| panic!("{instruction:02x?}"));
        let mut code = replacement.before;
        if let Some(step) = replacement.memory {
            let offset = memory_offset(instruction.source).unwrap();
            emit_state(&mut code, step.insn, step.register, offset);
            code.extend(step.immediate);
        }
        code.extend(replacement.after);
        code
    }

    fn run(code: &ExecMem, state: &mut State) {
        // SAFETY: the code is a function of this type, which `function` has built. It
        // accesses only the state and its own stack frame.
        let function: unsafe extern "sysv64" fn(*mut State) =
            unsafe { std::mem::transmute(code.mapping_bounds().0) };
        // SAFETY: as above, and the state is valid and exclusive.
        unsafe { function(state) };
    }

    struct Random(u64);

    impl Random {
        /// The generator for `seed`. `RAX_REPLACEMENT_SEED=n` chooses other numbers.
        fn new(seed: u64) -> Self {
            let offset = std::env::var("RAX_REPLACEMENT_SEED")
                .map_or(0, |offset| offset.parse::<u64>().expect("a decimal number"));
            Self(seed ^ offset << 32)
        }

        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn below(&mut self, count: u64) -> u64 {
            self.next() % count
        }

        fn element(&mut self, values: &[u64]) -> u64 {
            values[self.below(values.len() as u64) as usize]
        }

        fn half(&mut self) -> u64 {
            const HALVES: [u64; 20] = [
                0, 0x8000, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF, 0x0001, 0x8001, 0x03FF, 0x0400, 0x7C00,
                0xFC00, 0x7E00, 0xFE01, 0x7C01, 0xFDFF, 0x7DFF, 0x7FFF, 0x3800, 0x83FF,
            ];
            if self.below(3) == 0 {
                self.next() & 0xFFFF
            } else {
                self.element(&HALVES)
            }
        }

        /// A number near `exponent`, or one with a meaning of its own.
        fn single(&mut self, exponent: u64) -> u64 {
            const SINGLES: [u64; 20] = [
                0,
                0x8000_0000,
                0x3F80_0000,
                0xBF80_0000,
                0x7F7F_FFFF,
                0x0000_0001,
                0x807F_FFFF,
                0x0080_0000,
                0x8080_0001,
                0x7F80_0000,
                0xFF80_0000,
                0x7FC0_0001,
                0x7F80_0001,
                0xFFBF_FFFF,
                0x477F_EFFF,
                0x477F_F000,
                0x3880_0000,
                0x387F_E000,
                0x387F_F001,
                0x3300_0000,
            ];
            match self.below(8) {
                0 => self.element(&SINGLES),
                1 => self.next() & 0xFFFF_FFFF,
                2 => self.next() & 0x8000_0000 | exponent << 23,
                kind => {
                    let mask = if kind < 5 { 0x807F_FFFF } else { 0x807F_F000 };
                    self.next() & mask | (exponent + self.below(4)) << 23
                }
            }
        }

        fn double(&mut self, exponent: u64) -> u64 {
            const DOUBLES: [u64; 12] = [
                0,
                1 << 63,
                0x3FF0_0000_0000_0000,
                1,
                0x800F_FFFF_FFFF_FFFF,
                0x0010_0000_0000_0000,
                0x7FEF_FFFF_FFFF_FFFF,
                0x7FF0_0000_0000_0000,
                0xFFF0_0000_0000_0000,
                0x7FF8_0000_0000_0001,
                0x7FF0_0000_0000_0001,
                0xFFF7_FFFF_FFFF_FFFF,
            ];
            match self.below(8) {
                0 => self.element(&DOUBLES),
                1 => self.next(),
                2 => self.next() & 1 << 63 | exponent << 52,
                kind => {
                    let mask = if kind < 5 { 1 } else { 1 << 40 };
                    let fraction = (1 << 52) - mask;
                    self.next() & (1 << 63 | fraction) | (exponent + self.below(4)) << 52
                }
            }
        }

        /// A state whose vectors suit an instruction for numbers of `bits` bits.
        fn state(&mut self, bits: u32) -> State {
            // Factors and addends of a similar size make a sum that cancels.
            let single = [1, 40, 127, 126, 112, 240][self.below(6) as usize];
            let double = [1, 60, 520, 1023, 1500, 2040][self.below(6) as usize];
            let mut vector = || {
                [(); 2].map(|()| match (bits, self.below(16)) {
                    (_, 0) => self.next(),
                    (16, _) => (0..4).fold(0, |all, _| all << 16 | self.half()),
                    (32, _) => (0..2).fold(0, |all, _| all << 32 | self.single(single)),
                    (64, _) => self.double(double),
                    // Counts of a shift for every element.
                    _ => (0..8).fold(0, |all, _| all << 8 | self.below(70)),
                })
            };
            let vectors = std::array::from_fn(|_| vector());
            let [memory, first, second] = [vector(), vector(), vector()];
            const MASKED: u32 = 0x1F80;
            let modes = self.below(4) as u32 & 3;
            let mut state = State {
                vectors,
                general: [self.next(), self.next()],
                mxcsr: MASKED | (self.next() as u32 & 3) << 13,
                padding: [0; 3],
                memory,
                unaligned: [first[0], first[1], second[0], second[1]],
            };
            if modes == 3 {
                // FZ and DAZ.
                state.mxcsr |= (self.next() as u32 & 1) << 15 | (self.next() as u32 & 1) << 6;
            }
            state
        }

        fn register(&mut self, pool: &[u8]) -> u8 {
            pool[self.below(pool.len() as u64) as usize]
        }
    }

    /// Exceptions of `insn` that Rosetta does not report like a processor.
    fn unreliable_exceptions(insn: Insn) -> u32 {
        const DENORMAL: u32 = 1 << 1;
        const ALL: u32 = 0x3F;
        #[cfg(target_os = "macos")]
        let is_translated = crate::runtime::executable_memory::running_under_rosetta();
        #[cfg(not(target_os = "macos"))]
        let is_translated = false;
        if !is_translated {
            return 0;
        }
        match (insn.map, insn.opcode) {
            // It takes FMADDSUB apart into a sum and a difference of all elements, and
            // also reports what an element that it drops raises.
            (2, 0x96 | 0x97 | 0xA6 | 0xA7 | 0xB6 | 0xB7) => ALL,
            // The denormal exception depends on the predicate.
            (1, 0xC2) => DENORMAL,
            _ => 0,
        }
    }

    /// The result of `instruction` against the one of its replacement.
    fn check(random: &mut Random, instruction: VexInstruction, bits: u32, states: usize) {
        let replaced = replaced_bytes(instruction, replace(instruction));
        compare(random, instruction, &replaced, bits, states);
    }

    /// The result of `instruction` against the one of the code `replaced`.
    fn compare(
        random: &mut Random,
        instruction: VexInstruction,
        replaced: &[u8],
        bits: u32,
        states: usize,
    ) {
        let original = ExecMem::new(&function(&vex_bytes(instruction))).unwrap();
        let replaced = ExecMem::new(&function(replaced)).unwrap();
        let ignored = unreliable_exceptions(instruction.insn);
        for _ in 0..states {
            let state = random.state(bits);
            let [mut expected, mut actual] = [state; 2];
            run(&original, &mut expected);
            run(&replaced, &mut actual);
            for result in [&mut expected, &mut actual] {
                result.mxcsr |= ignored;
            }
            if actual == expected {
                continue;
            }
            let VexInstruction {
                register,
                first,
                source,
                ..
            } = instruction;
            let vector = |register: u8| state.vectors[usize::from(register)];
            let second = match source {
                Source::Register(source) => vector(source),
                Source::Memory { is_aligned: true } => state.memory,
                Source::Memory { is_aligned: false } => [state.unaligned[1], state.unaligned[2]],
            };
            for number in 0..16 {
                assert_eq!(
                    actual.vectors[number],
                    expected.vectors[number],
                    "XMM{number} of {instruction:02x?} with {:#018x?}, {:#018x?}, {second:#018x?} \
                     and MXCSR {:#x}",
                    vector(register),
                    vector(first),
                    state.mxcsr
                );
            }
            panic!(
                "{instruction:02x?} with {:#018x?}, {:#018x?}, {second:#018x?}: MXCSR {:#x} \
                 becomes {:#x} in place of {:#x}, RAX and RCX {:#x?} become {:#x?}",
                vector(register),
                vector(first),
                state.mxcsr,
                actual.mxcsr,
                expected.mxcsr,
                expected.general,
                actual.general
            );
        }
    }

    /// All forms with registers and with memory.
    fn check_forms(random: &mut Random, insn: Insn, bits: u32, immediates: &[u8], states: usize) {
        let all: [u8; 16] = std::array::from_fn(|number| number as u8);
        for round in 0..12 {
            // A small choice of registers makes an operand the target.
            let few = [(); 2].map(|()| random.register(&all));
            let pool: &[u8] = if round % 2 == 0 { &few } else { &all };
            let immediate = match immediates {
                [] => None,
                // The register of a mask.
                [0xF0] => Some(random.register(pool) << 4),
                _ => Some(random.register(immediates)),
            };
            let mut instruction = VexInstruction {
                immediate,
                ..registers(
                    insn,
                    random.register(pool),
                    random.register(pool),
                    random.register(pool),
                )
            };
            check(random, instruction, bits, states);
            // VCVTPS2PH stores to memory, which no lowerer does.
            if insn.opcode != 0x1D || insn.map != 3 {
                for is_aligned in [false, true] {
                    instruction.source = Source::Memory { is_aligned };
                    check(random, instruction, bits, states);
                }
            }
        }
    }

    fn has(extensions: Extensions) -> bool {
        // The comparison needs the instructions that the replacements avoid.
        let has = host().contains(extensions);
        if !has {
            println!("skipped, the host has no {extensions:?}");
        }
        has
    }

    #[test]
    fn fused_operations_round_like_those_of_fma() {
        if !has(Extensions::FMA) {
            return;
        }
        let mut random = Random::new(0x5EED_F0A1);
        for order in [0x90, 0xA0, 0xB0] {
            for kind in 6..16 {
                check_forms(&mut random, insn(2, 1, order | kind), 32, &[], 300);
                check_forms(&mut random, wide(2, 1, order | kind), 64, &[], 300);
            }
        }
    }

    #[test]
    fn halves_convert_like_those_of_f16c() {
        if !has(Extensions::F16C) {
            return;
        }
        let mut random = Random::new(0x5EED_F16C);
        check_forms(&mut random, insn(2, 1, 0x13), 16, &[], 20_000);
        let modes = [0, 1, 2, 3, 4];
        check_forms(&mut random, insn(3, 1, 0x1D), 32, &modes, 40_000);
    }

    #[test]
    fn comparisons_have_the_predicates_of_avx() {
        if !has(Extensions::AVX) {
            return;
        }
        let mut random = Random::new(0x5EED_C0D3);
        for predicate in 0..32 {
            for prefix in 0..4 {
                let bits = if prefix & 1 == 0 { 32 } else { 64 };
                check_forms(&mut random, insn(1, prefix, 0xC2), bits, &[predicate], 200);
            }
        }
    }

    #[test]
    fn instructions_of_avx2_have_legacy_steps() {
        if !has(Extensions::AVX2) {
            return;
        }
        let mut random = Random::new(0x5EED_A7C2);
        let shifts = [
            insn(2, 1, 0x45),
            wide(2, 1, 0x45),
            insn(2, 1, 0x46),
            insn(2, 1, 0x47),
            wide(2, 1, 0x47),
        ];
        for shift in shifts {
            check_forms(&mut random, shift, 8, &[], 200);
        }
        for opcode in 0x4A..=0x4C {
            check_forms(&mut random, insn(3, 1, opcode), 32, &[0xF0], 200);
        }
        for immediate in 0..16 {
            check_forms(&mut random, insn(3, 1, 0x02), 32, &[immediate], 5);
            // VPERMILPS and VPERMILPD
            check_forms_of_one(&mut random, insn(3, 1, 0x04), &[immediate * 17]);
            check_forms_of_one(&mut random, insn(3, 1, 0x05), &[immediate & 3]);
        }
        for opcode in [0x18, 0x58, 0x59, 0x78, 0x79] {
            check_forms_of_one(&mut random, insn(2, 1, opcode), &[]);
        }
    }

    /// [`check_forms`] for an instruction without a first source.
    fn check_forms_of_one(random: &mut Random, insn: Insn, immediates: &[u8]) {
        for round in 0..24 {
            let register = random.below(16) as u8;
            let source = if round % 4 == 0 {
                register
            } else {
                random.below(16) as u8
            };
            let mut instruction = VexInstruction {
                immediate: immediates.first().copied(),
                ..registers(insn, register, 0, source)
            };
            check(random, instruction, 32, 20);
            for is_aligned in [false, true] {
                instruction.source = Source::Memory { is_aligned };
                check(random, instruction, 32, 20);
            }
        }
    }

    /// The VEX form of these has two sources and a target of its own.
    #[test]
    fn instructions_of_sse_keep_their_first_source() {
        if !has(Extensions::AVX | Extensions::AES | Extensions::PCLMULQDQ) {
            return;
        }
        let mut random = Random::new(0x5EED_55E2);
        let plain = |map, prefix, opcodes: &[u8]| {
            opcodes
                .iter()
                .map(|opcode| insn(map, prefix, *opcode))
                .collect::<Vec<_>>()
        };
        let arithmetic = [0x51, 0x58, 0x59, 0x5A, 0x5C, 0x5D, 0x5E, 0x5F];
        let packed = [
            0x14, 0x15, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5C, 0x5D, 0x5E, 0x5F,
        ];
        let integers = (0x60..=0x6D)
            .chain(0x74..=0x76)
            .chain(0xD1..=0xD5)
            .chain(0xD8..=0xE5)
            .chain(0xE8..=0xEF)
            .chain(0xF1..=0xF6)
            .chain(0xF8..=0xFE)
            .collect::<Vec<_>>();
        let second = (0x00..=0x0B)
            .chain([0x28, 0x29, 0x2B])
            .chain(0x37..=0x40)
            .chain(0xDC..=0xDF)
            .collect::<Vec<_>>();
        let groups = [
            (32, plain(1, 2, &arithmetic)),
            (64, plain(1, 3, &arithmetic)),
            (32, plain(1, 0, &packed)),
            (64, plain(1, 1, &packed)),
            (64, plain(1, 1, &[0x7C, 0x7D, 0xD0])),
            (32, plain(1, 3, &[0x7C, 0x7D, 0xD0])),
            (16, plain(1, 1, &integers)),
            (16, plain(2, 1, &second)),
        ];
        for (bits, instructions) in groups {
            for insn in instructions {
                check_forms(&mut random, insn, bits, &[], 20);
            }
        }
        for insn in [
            insn(1, 0, 0xC6),
            insn(1, 1, 0xC6),
            insn(3, 1, 0x0A),
            insn(3, 1, 0x0B),
            insn(3, 1, 0x0C),
            insn(3, 1, 0x0D),
            insn(3, 1, 0x0E),
            insn(3, 1, 0x0F),
            insn(3, 1, 0x21),
            insn(3, 1, 0x42),
            insn(3, 1, 0x44),
        ] {
            let immediates = [0, 1, 2, 3, 4, 0x11, 0x5A, 0xF7, 0xFF];
            let immediates = match insn.opcode {
                0x0A | 0x0B => &immediates[..5],
                _ => &immediates[..],
            };
            check_forms(&mut random, insn, 32, immediates, 20);
        }
        let mut single = plain(1, 0, &[0x51, 0x5A, 0x5B]);
        single.extend(plain(1, 1, &[0x51, 0x5A, 0x5B, 0xE6]));
        single.extend(plain(1, 2, &[0x12, 0x16, 0x5B, 0xE6, 0x6F, 0x7E]));
        single.extend(plain(1, 3, &[0x12, 0xE6]));
        single.extend((0x1C..=0x1E).map(|opcode| insn(2, 1, opcode)));
        single.extend((0x20..=0x25).map(|opcode| insn(2, 1, opcode)));
        single.extend((0x30..=0x35).map(|opcode| insn(2, 1, opcode)));
        for insn in single {
            check_forms_of_one(&mut random, insn, &[]);
        }
        for insn in [
            insn(1, 1, 0x70),
            insn(1, 2, 0x70),
            insn(1, 3, 0x70),
            insn(3, 1, 0x08),
            insn(3, 1, 0x09),
            insn(3, 1, 0xDF),
        ] {
            check_forms_of_one(&mut random, insn, &[3]);
        }
    }

    /// Registers for `insn`, which are often the same one, or memory.
    fn cipher_operands(random: &mut Random, insn: Insn, round: usize) -> VexInstruction {
        let all: [u8; 16] = std::array::from_fn(|number| number as u8);
        let few = [(); 2].map(|()| random.register(&all));
        let pool: &[u8] = if round % 2 == 0 { &few } else { &all };
        let [register, first, source] = [(); 3].map(|()| random.register(pool));
        let mut instruction = registers(insn, register, first, source);
        if round % 3 != 0 {
            let is_aligned = round % 3 == 1;
            instruction.source = Source::Memory { is_aligned };
        }
        instruction
    }

    #[test]
    fn ciphers_have_steps_without_aes_and_pclmulqdq() {
        if !has(Extensions::AVX | Extensions::AES | Extensions::PCLMULQDQ) {
            return;
        }
        let mut random = Random::new(0x5EED_AE50);
        for round in 0..48 {
            // AESENC, AESENCLAST, AESDEC, AESDECLAST.
            for opcode in 0xDC..=0xDF {
                let instruction = cipher_operands(&mut random, insn(2, 1, opcode), round);
                let replaced = replaced_bytes(instruction, replace_cipher(instruction));
                compare(&mut random, instruction, &replaced, 32, 200);
            }
            let inverse_mix_columns = VexInstruction {
                first: 0,
                ..cipher_operands(&mut random, insn(2, 1, 0xDB), round)
            };
            let key = VexInstruction {
                first: 0,
                immediate: Some(random.next() as u8),
                ..cipher_operands(&mut random, insn(3, 1, 0xDF), round)
            };
            for instruction in [inverse_mix_columns, key] {
                let replaced = replaced_bytes(instruction, replace_cipher(instruction));
                compare(&mut random, instruction, &replaced, 32, 200);
            }
            for halves in [0x00, 0x01, 0x10, 0x11] {
                // The other bits select nothing.
                let ignored = random.next() as u8 & 0xEE;
                let instruction = VexInstruction {
                    immediate: Some(halves | ignored),
                    ..cipher_operands(&mut random, insn(3, 1, 0x44), round)
                };
                let replaced = replaced_bytes(instruction, replace_cipher(instruction));
                compare(&mut random, instruction, &replaced, 64, 200);
            }
        }
    }

    /// Operands for which a product has the greatest number of terms, or only one.
    #[test]
    fn products_carry_nothing_to_the_next_bit() {
        if !has(Extensions::PCLMULQDQ) {
            return;
        }
        let instruction = VexInstruction {
            immediate: Some(0),
            ..registers(insn(3, 1, 0x44), 1, 2, 3)
        };
        let code = |body: &[u8]| ExecMem::new(&function(body)).unwrap();
        let original = code(&vex_bytes(instruction));
        let replaced = replace_cipher(instruction);
        let replaced = code(&replaced_bytes(instruction, replaced));
        let mut factors = vec![0, u64::MAX, u64::MAX << 32, u64::MAX >> 32];
        factors.extend((0..4).map(|bit| 0x1111_1111_1111_1111 << bit));
        factors.extend((0..64).map(|bit| 1 << bit));
        let mut state = Random::new(0x5EED_0002).state(64);
        for first in &factors {
            for second in &factors {
                state.vectors[2][0] = *first;
                state.vectors[3][0] = *second;
                let [mut expected, mut actual] = [state; 2];
                run(&original, &mut expected);
                run(&replaced, &mut actual);
                assert_eq!(actual, expected, "{first:#x} by {second:#x}");
            }
        }
    }

    #[test]
    fn columns_mix_like_in_two_instructions_of_aes() {
        if !has(Extensions::AES) {
            return;
        }
        let mut random = Random::new(0x5EED_AE51);
        for round in 0..64 {
            let register = random.below(16) as u8;
            let source = if round % 4 == 0 {
                register
            } else {
                random.below(16) as u8
            };
            let zero = (0..16).find(|free| ![register, source].contains(free));
            let zero = zero.unwrap();
            // The register is zero in the initial state, so that it stays as it was.
            let mut original = Vec::new();
            emit_registers(&mut original, insn(1, 0, 0x28), register, source, None);
            emit_registers(&mut original, insn(2, 1, 0xDF), register, zero, None);
            emit_registers(&mut original, insn(2, 1, 0xDC), register, zero, None);
            let replacement = replace_mix_columns(register, source);
            assert_eq!((&replacement.memory, replacement.after.len()), (&None, 0));
            let [original, replaced] =
                [original, replacement.before].map(|body| ExecMem::new(&function(&body)).unwrap());
            for _ in 0..200 {
                let mut state = random.state(32);
                state.vectors[usize::from(zero)] = [0; 2];
                let [mut expected, mut actual] = [state; 2];
                run(&original, &mut expected);
                run(&replaced, &mut actual);
                assert_eq!(actual, expected, "XMM{source} to XMM{register}");
            }
        }
    }

    /// The registers of a legacy instruction, in case that the tests above call the
    /// wrong function twice.
    #[test]
    fn the_harness_sees_a_difference() {
        let mut body = Vec::new();
        emit_registers(&mut body, insn(1, 1, 0xFE), 3, 4, None);
        let mut random = Random::new(0x5EED_0001);
        let mut state = random.state(32);
        let before = state;
        run(&ExecMem::new(&function(&body)).unwrap(), &mut state);
        assert_ne!(state.vectors[3], before.vectors[3]);
        assert_eq!(state.vectors[4..], before.vectors[4..]);
        assert_eq!(state.general, before.general);
    }
}
