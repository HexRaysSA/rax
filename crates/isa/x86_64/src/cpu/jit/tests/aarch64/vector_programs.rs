//! Vector, floating-point, MMX and x87 instructions in longer regions.
//!
//! The programs mix them with scalar instructions, so that values, flags and
//! exception status pass from one instruction to the next. Other tests move the
//! operands to the end of a mapping or to the code that runs next. The machines
//! have to agree in all registers and in the whole memory.
//!
//! `RAX_VECTOR_SEED` replaces the seed and `RAX_VECTOR_PROGRAMS` the number of
//! programs.

use vm_memory::{Bytes, GuestAddress, GuestMemory};

use super::super::census::differential::{Random, prepare};
use super::super::census::encodings::{Map, generate};
use super::super::census::machine::{Direct, Machine, Mode};
use super::vectors::{SEED, is_vector_instruction, maps, modrm_index, randomize, setting, variant};
use super::{Pair, Stop, execute};

const PROGRAMS: u64 = 400;
/// Distance between two programs. No program reaches this size.
const SPACING: u64 = 0x100;
/// Bounds programs that a wild branch or the values of a loop keep running.
pub(super) const LIMIT: u64 = 1000;
/// Bases of FS and GS.
const SEGMENT_BASES: [u64; 2] = [0x40, 0x48];

/// Scalar instructions that produce and consume registers, flags and memory
/// next to the vector instructions. All of them exist in each mode.
pub(super) const SCALAR: &[&[u8]] = &[
    // ADD EAX, 5; ADC EAX, ECX; XOR EDX, EAX; SBB ECX, ECX.
    &[0x83, 0xC0, 0x05],
    &[0x13, 0xC1],
    &[0x33, 0xD0],
    &[0x1B, 0xC9],
    // SETB CL; SETP DL; SETA AL; CMOVE EAX, ECX.
    &[0x0F, 0x92, 0xC1],
    &[0x0F, 0x9A, 0xC2],
    &[0x0F, 0x97, 0xC0],
    &[0x0F, 0x44, 0xC1],
    // LAHF; PUSHF; POP AX.
    &[0x9F],
    &[0x9C, 0x58],
    // Accesses to the operands of the vector instructions.
    &[0x89, 0x07],
    &[0x8B, 0x0F],
    &[0x01, 0x07],
    // Short branches, also into the middle of the next instruction.
    &[0x72, 0x03],
    &[0x74, 0x04],
    &[0x7A, 0x02],
    &[0x75, 0x05],
    &[0x77, 0x01],
];

pub(super) fn code_window(mode: Mode) -> (u64, u64) {
    match mode {
        Mode::Long | Mode::Protected32 => (0x10_0000, 0x1F_F000),
        Mode::Real16 | Mode::Virtual8086 => (0x4000, 0x8000),
    }
}

/// Whether a jump into the middle of an instruction could execute RDTSC, RDPMC,
/// RDTSCP, RDRAND or RDSEED, whose results differ between two runs.
pub(super) fn can_read_host_values(code: &[u8]) -> bool {
    code.windows(3).any(|bytes| {
        matches!(
            bytes,
            [0x0F, 0x31 | 0x33, _] | [0x0F, 0x01, 0xF9] | [0x0F, 0xC7, 0xF0..=0xFF]
        )
    })
}

/// Source of random vector instructions.
pub(super) struct Generator {
    mode: Mode,
    scout: Machine,
    encodings: Vec<(Map, Vec<Vec<u8>>)>,
    pub(super) random: Random,
}

impl Generator {
    pub(super) fn new(mode: Mode, seed: u64) -> Self {
        let encodings = maps()
            .into_iter()
            .map(|map| (map, generate(map, mode)))
            .filter(|(_, encodings)| !encodings.is_empty())
            .collect();
        Self {
            mode,
            scout: Machine::new(mode),
            encodings,
            random: Random(seed),
        }
    }

    pub(super) fn below(&mut self, count: usize) -> usize {
        (self.random.next() % count as u64) as usize
    }

    /// A vector instruction for the address `pc`.
    fn vector(&mut self, pc: u64) -> (Map, Vec<u8>) {
        self.vector_with(pc, |_, _| {})
    }

    /// A vector instruction for the address `pc`, after `change` has modified its
    /// encoding.
    pub(super) fn vector_with(
        &mut self,
        pc: u64,
        change: impl Fn(Map, &mut [u8]),
    ) -> (Map, Vec<u8>) {
        loop {
            let map = self.below(self.encodings.len());
            let encoding = self.below(self.encodings[map].1.len());
            let (map, encodings) = &self.encodings[map];
            let map = *map;
            let mut insn = variant(self.mode, map, &encodings[encoding], &mut self.random);
            change(map, &mut insn);
            if !is_vector_instruction(self.mode, &insn) {
                continue;
            }
            let Direct::Retired(length @ 1..=15) = self.scout.step(&insn) else {
                continue;
            };
            if length as usize > insn.len() {
                continue;
            }
            insn.truncate(length as usize);
            if let Some(insn) = self.with_other_address(map, insn, pc) {
                return (map, insn);
            }
        }
    }

    /// Replace the operand [RBX] of `insn` by another form of an address in the
    /// data. Returns `None` if the instruction becomes too long.
    fn with_other_address(&mut self, map: Map, mut insn: Vec<u8>, pc: u64) -> Option<Vec<u8>> {
        let modrm = modrm_index(map, &insn).filter(|index| {
            // EMMS and VZEROALL have no ModR/M.
            insn.get(*index).is_some_and(|modrm| modrm & 0xC7 == 3)
        });
        let Some(modrm) = modrm.filter(|_| self.mode != Mode::Real16) else {
            return Some(insn);
        };
        let register = insn[modrm] & 0x38;
        let choice = self.random.next();
        // Three of four offsets are aligned.
        let offset = match choice >> 8 & 3 {
            0 => choice >> 16 & 0xFF,
            _ => choice >> 16 & 0x1C0,
        };
        let prefix = match choice & 7 {
            0 => {
                let prefix = [0x64, 0x65][(choice >> 32 & 1) as usize];
                insn.insert(0, prefix);
                1
            }
            1 if self.mode == Mode::Long => {
                insn.insert(0, 0x67);
                1
            }
            _ => 0,
        };
        let modrm = modrm + prefix;
        match choice >> 40 & 3 {
            0 => {
                // [RBX + disp8], where EVEX scales the displacement.
                insn[modrm] = register | 0x43;
                insn.insert(modrm + 1, (choice >> 48) as u8 & 7);
            }
            1 => {
                // [RIP + disp32] or [disp32].
                insn[modrm] = register | 5;
                let mut displacement = self.mode.data() + offset;
                if self.mode == Mode::Long {
                    displacement -= pc + insn.len() as u64 + 4;
                }
                let bytes = (displacement as u32).to_le_bytes();
                insn.splice(modrm + 1..modrm + 1, bytes);
            }
            2 => {
                // [RBX] with a SIB byte.
                insn[modrm] = register | 4;
                insn.insert(modrm + 1, 0x23);
            }
            _ => {}
        }
        (insn.len() <= 15).then_some(insn)
    }

    /// The instructions of a program at `pc`.
    fn program(&mut self, pc: u64) -> Vec<Vec<u8>> {
        loop {
            let count = 3 + self.below(10);
            let mut next = pc;
            let mut instructions = Vec::new();
            for _ in 0..count {
                let insn = if self.below(3) == 0 {
                    SCALAR[self.below(SCALAR.len())].to_vec()
                } else {
                    self.vector(next).1
                };
                next += insn.len() as u64;
                instructions.push(insn);
            }
            if !can_read_host_values(&instructions.concat()) {
                return instructions;
            }
        }
    }
}

/// Page directory of the machine in 64-bit mode. One entry maps 2 MiB.
const PAGE_DIRECTORY: u64 = 0x3000;
/// Supervisor access, user access and the accessed bit, which a processor may set
/// ahead of an instruction that then faults for another reason. The entry maps
/// the second 2 MiB, which hold the data.
const READ_ONLY_DATA: u64 = 0x20_00A5;
const WRITABLE_DATA: u64 = READ_ONLY_DATA | 2;

fn machines_with_data_page(entry: u64) -> Pair {
    let mut pair = Pair::new(Mode::Long);
    pair.both(|machine| {
        machine
            .memory
            .write_obj(entry, GuestAddress(PAGE_DIRECTORY + 8))
            .expect("the page directory is mapped");
    });
    pair
}

pub(super) fn machines(mode: Mode) -> Pair {
    match mode {
        Mode::Long => machines_with_data_page(WRITABLE_DATA),
        // These modes run without paging.
        Mode::Protected32 | Mode::Real16 | Mode::Virtual8086 => Pair::new(mode),
    }
}

/// Run both machines from the state `seed` until the program ends.
fn run(
    pair: &mut Pair,
    pc: u64,
    seed: u64,
    slice: u64,
    instructions: &[Vec<u8>],
) -> (Stop, Vec<String>) {
    let mut code = instructions.concat();
    code.extend([0x90; 8]);
    assert!(code.len() < SPACING as usize);
    pair.load(pc, &code);
    pair.both(|machine| {
        // An even state has valid pointers in RSI and RDI.
        prepare(machine, pc, seed & 0xFE);
        randomize(machine, pc ^ seed << 32);
        machine.cpu.sregs.fs.base = SEGMENT_BASES[0];
        machine.cpu.sregs.gs.base = SEGMENT_BASES[1];
    });
    run_in_slices(pair, slice)
}

/// Run the loaded program until it ends. Native code stops after about `slice`
/// instructions, and the interpreter follows it.
pub(super) fn run_in_slices(pair: &mut Pair, slice: u64) -> (Stop, Vec<String>) {
    let mut retired = 0;
    loop {
        let native = execute(&mut pair.native, slice, true);
        // An instruction that faults does not retire.
        let limit = native.retired + u64::from(native.reason != "limit");
        let direct = execute(&mut pair.direct, limit, false);
        retired += native.retired;
        let mut found = pair.differences();
        if native != direct {
            found.push(format!("native {native:?} interpreter {direct:?}"));
        }
        if !found.is_empty() || native.reason != "limit" || retired >= LIMIT {
            let stop = Stop {
                reason: native.reason,
                retired,
            };
            return (stop, found);
        }
    }
}

/// Replace instructions by NOPs as long as the machines still disagree. All
/// others keep their addresses.
fn minimize(
    mode: Mode,
    pc: u64,
    seed: u64,
    slice: u64,
    mut instructions: Vec<Vec<u8>>,
) -> Vec<Vec<u8>> {
    for index in 0..instructions.len() {
        let nops = vec![0x90; instructions[index].len()];
        let original = std::mem::replace(&mut instructions[index], nops);
        let (_, found) = run(&mut machines(mode), pc, seed, slice, &instructions);
        if found.is_empty() {
            instructions[index] = original;
        }
    }
    instructions
}

fn compare_programs(mode: Mode) {
    let seed = setting("RAX_VECTOR_SEED", SEED);
    let count = setting("RAX_VECTOR_PROGRAMS", PROGRAMS);
    let mut generator = Generator::new(mode, seed);
    let mut pair = machines(mode);
    let (first, last) = code_window(mode);
    let mut pc = first;
    let (mut retired, mut complete) = (0, 0);
    for program in 0..count {
        if pc + SPACING > last {
            pair = machines(mode);
            pc = first;
        }
        let instructions = generator.program(pc);
        let state = generator.random.next() & 0xFFFF_FFFF;
        let slice = if program % 3 == 0 { 1 } else { LIMIT };
        let (stop, found) = run(&mut pair, pc, state, slice, &instructions);
        if !found.is_empty() {
            let shorter = minimize(mode, pc, state, slice, instructions.clone());
            panic!(
                "{} seed={seed} program={program} state={state} pc={pc:#x} slice={slice} \
                 {stop:?}\n{found:#?}\n{instructions:02x?}\nshortest program that \
                 differs:\n{shorter:02x?}",
                mode.name()
            );
        }
        retired += stop.retired;
        pc += SPACING;
        if stop.reason == "end" {
            complete += 1;
        } else {
            // A fault can leave different translations behind.
            pair = machines(mode);
        }
    }
    println!(
        "[vector programs] {} seed={seed:#x} programs={count} complete={complete} \
         retired={retired}",
        mode.name()
    );
    assert!(complete > count / 4 && retired > count);
}

#[test]
fn mode64_vector_programs_match_the_interpreter() {
    compare_programs(Mode::Long);
}

#[test]
fn mode32_vector_programs_match_the_interpreter() {
    compare_programs(Mode::Protected32);
}

#[test]
fn mode16_vector_programs_match_the_interpreter() {
    compare_programs(Mode::Real16);
}

/// Offset of the area that receives stored values. The values of MXCSR that a
/// program loads are in front of it.
const STORED_MXCSR: u8 = 0x40;

/// LDMXCSR, STMXCSR, their VEX forms and the legacy arithmetic.
fn mxcsr_instruction(random: &mut Random) -> Vec<u8> {
    let choice = random.next();
    let offset = (choice >> 8) as u8 & 0x3C;
    let operand = if choice & 2 == 0 {
        // [RBX + disp8] of a load, ModR/M.reg = 2.
        [0x53, offset]
    } else {
        // The same of a store, ModR/M.reg = 3.
        [0x5B, STORED_MXCSR + offset]
    };
    match choice >> 32 & 7 {
        0..=1 => [&[0x0F, 0xAE][..], &operand].concat(),
        2 => [&[0xC5, 0xF8, 0xAE][..], &operand].concat(),
        _ => {
            // SQRT, ADD, MUL, SUB, MIN, DIV and MAX.
            let opcode = [0x51, 0x58, 0x59, 0x5C, 0x5D, 0x5E, 0x5F][(choice >> 16) as usize % 7];
            let prefix = [&[][..], &[0x66], &[0xF3], &[0xF2]][(choice >> 24) as usize & 3];
            let registers = 0xC0 | (choice >> 40) as u8 & 0x3F;
            [prefix, &[0x0F, opcode, registers]].concat()
        }
    }
}

/// A new value of MXCSR changes the next instructions of the region, and a store
/// contains the exceptions of the previous ones.
#[test]
fn mxcsr_modes_and_exceptions_pass_between_instructions() {
    let mut random = Random(setting("RAX_VECTOR_SEED", SEED));
    let random = &mut random;
    let programs = setting("RAX_VECTOR_PROGRAMS", PROGRAMS);
    for mode in [Mode::Long, Mode::Protected32] {
        let (pc, _) = code_window(mode);
        let mut complete = 0;
        for program in 0..programs {
            let mut pair = machines(mode);
            let count = 4 + random.next() % 12;
            let instructions: Vec<_> = (0..count).map(|_| mxcsr_instruction(random)).collect();
            pair.load(pc, &instructions.concat());
            let state = random.next() & 0xFE;
            let values: [u32; 16] = std::array::from_fn(|_| {
                let choice = random.next();
                match choice >> 32 & 0x3F {
                    // An unmasked exception, and a reserved bit.
                    0 => choice as u32 & 0xFFFF,
                    1 => 1 << 16,
                    _ => choice as u32 & 0xFFFF | 0x1F80,
                }
            });
            pair.both(|machine| {
                prepare(machine, pc, state);
                randomize(machine, state ^ program << 8);
                let bytes = values.map(u32::to_le_bytes).concat();
                let start = GuestAddress(mode.data());
                machine.memory.write_slice(&bytes, start).unwrap();
            });
            let slice = if program % 3 == 0 { 1 } else { LIMIT };
            let (stop, mut found) = run_in_slices(&mut pair, slice);
            let status = [&pair.native, &pair.direct].map(|machine| machine.cpu.mxcsr);
            if status[0] != status[1] {
                found.push(format!("MXCSR {status:#x?}"));
            }
            assert!(
                found.is_empty(),
                "{} program={program} {stop:?} {values:x?}\n{found:#?}\n{instructions:02x?}",
                mode.name()
            );
            complete += u64::from(stop.reason == "end");
        }
        assert!(complete > programs / 2, "{complete}");
    }
}

const CR0_WP: u64 = 1 << 16;

/// Compare vector instructions whose operand is up to 72 bytes in front of
/// `end`, between two scalar instructions. `entry` maps the data.
fn compare_accesses(end: u64, entry: u64) {
    let seed = setting("RAX_VECTOR_SEED", SEED);
    let count = setting("RAX_VECTOR_PROGRAMS", PROGRAMS);
    let mut generator = Generator::new(Mode::Long, seed);
    let mut pair = machines_with_data_page(entry);
    let (first, last) = code_window(Mode::Long);
    let mut pc = first;
    let (mut faults, mut compared) = (0, 0);
    while compared < count {
        if pc + SPACING > last {
            pair = machines_with_data_page(entry);
            pc = first;
        }
        let (map, insn) = generator.vector(pc + 3);
        let modrm = modrm_index(map, &insn).and_then(|index| insn.get(index));
        if modrm.is_none_or(|modrm| modrm >> 6 == 3) {
            continue;
        }
        let mut code = vec![0x83, 0xC0, 0x01];
        code.extend_from_slice(&insn);
        code.extend_from_slice(&[0x83, 0xC1, 0x01]);
        let state = generator.random.next();
        // Put the operand in front of the address `end`.
        let start = |machine: &mut Machine, end: u64| {
            prepare(machine, pc, state & 0xFE);
            randomize(machine, state);
            let bytes = machine.data(0x80);
            machine
                .memory
                .write_slice(&bytes, GuestAddress(end - 0x80))
                .expect("the bytes in front of the end are mapped");
            let address = end - state % 73;
            let regs = &mut machine.cpu.regs;
            (regs.rbx, regs.rdi, regs.rsi) = (address, address, address);
            machine.cpu.sregs.cr0 |= CR0_WP;
            machine.cpu.mmu.flush_tlb();
        };
        pair.load(pc, &code);
        pair.both(|machine| start(machine, end));
        let native = execute(&mut pair.native, LIMIT, true);
        let direct = execute(&mut pair.direct, LIMIT, false);
        let label = format!("{insn:02x?} state={state:#x} end={end:#x} {native:?} {direct:?}");
        assert_eq!(native, direct, "{label}");
        let found = pair.differences();
        assert!(found.is_empty(), "{label}: {found:#?}");
        faults += u64::from(native.reason != "end");
        compared += 1;
        pc += SPACING;
    }
    println!("[vector accesses] end={end:#x} compared={compared} faults={faults}");
    assert!(faults > count / 20 && faults < count);
}

#[test]
fn vector_accesses_at_the_end_of_memory_fault_precisely() {
    let end = Machine::new(Mode::Long).memory.last_addr().0 + 1;
    compare_accesses(end, WRITABLE_DATA);
}

#[test]
fn vector_accesses_at_a_read_only_page_fault_precisely() {
    compare_accesses(0x20_0000, READ_ONLY_DATA);
}

/// Stores of register 1 to [RBX] or [RDI], and the offset of their bytes that
/// change the code.
const STORES: &[(&str, &[u8])] = &[
    ("movups [rbx], xmm1", &[0x0F, 0x11, 0x0B]),
    ("movntdq [rbx], xmm1", &[0x66, 0x0F, 0xE7, 0x0B]),
    ("movss [rbx], xmm1", &[0xF3, 0x0F, 0x11, 0x0B]),
    ("movlps [rbx], xmm1", &[0x0F, 0x13, 0x0B]),
    (
        "pextrw [rbx], xmm1, 0",
        &[0x66, 0x0F, 0x3A, 0x15, 0x0B, 0x00],
    ),
    ("movq [rbx], mm1", &[0x0F, 0x7F, 0x0B]),
    ("maskmovq mm1, mm2", &[0x0F, 0xF7, 0xCA]),
    ("maskmovdqu xmm1, xmm2", &[0x66, 0x0F, 0xF7, 0xCA]),
    ("vmovups [rbx], ymm1", &[0xC5, 0xFC, 0x11, 0x0B]),
    (
        "vextracti128 [rbx], ymm1, 0",
        &[0xC4, 0xE3, 0x7D, 0x39, 0x0B, 0x00],
    ),
    (
        "vmovdqu8 [rbx]{k1}, zmm1",
        &[0x62, 0xF1, 0x7F, 0x49, 0x7F, 0x0B],
    ),
    (
        "vpcompressb [rbx], zmm1",
        &[0x62, 0xF2, 0x7D, 0x48, 0x63, 0x0B],
    ),
    (
        "vpscatterdd [rbx+zmm3]{k2}, zmm1",
        &[0x62, 0xF2, 0x7D, 0x4A, 0xA0, 0x0C, 0x1B],
    ),
    (
        "fild qword [rsi]; fistp qword [rbx]",
        &[0xDF, 0x2E, 0xDF, 0x3B],
    ),
];

/// DEC EAX and NOPs, in every register that [`STORES`] use.
fn load_new_code(machine: &mut Machine) {
    const CODE: u64 = 0x9090_9090_9090_C8FF;
    const NOPS: u64 = 0x9090_9090_9090_9090;
    let memory = GuestAddress(machine.mode.data());
    machine.memory.write_obj(CODE, memory).unwrap();
    let regs = &mut machine.cpu.regs;
    regs.rsi = memory.0;
    regs.xmm[1] = [CODE, NOPS];
    regs.ymm_high[1] = [NOPS; 2];
    regs.zmm_high[1] = [NOPS; 4];
    regs.mm[1] = CODE;
    // Only the second byte is new.
    regs.xmm[2] = [0x8000, 0];
    regs.mm[2] = 0x8000;
    regs.k[1] = 2;
    regs.k[2] = 0xFFFF;
    let index = |lane: u64| 4 * lane | (4 * lane + 4) << 32;
    regs.xmm[3] = [index(0), index(2)];
    regs.ymm_high[3] = [index(4), index(6)];
    regs.zmm_high[3] = std::array::from_fn(|lane| index(8 + 2 * lane as u64));
}

/// Each store turns INC EAX behind itself into DEC EAX.
#[test]
fn vector_stores_to_the_running_region_change_it() {
    const CODE: u64 = 0x10_0000;
    let mut pair = Pair::new(Mode::Long);
    for (index, (name, store)) in STORES.iter().enumerate() {
        let start = CODE + 0x100 * index as u64;
        let target = start + 0x10;
        // Store; NOPs; INC EAX and NOPs at the target; DEC ECX; JNZ to the
        // store.
        let mut code = store.to_vec();
        code.resize(0x10, 0x90);
        code.extend([0xFF, 0xC0]);
        code.resize(0x50, 0x90);
        code.extend([0xFF, 0xC9, 0x75]);
        code.push((-(code.len() as i64 + 1)) as u8);
        pair.load(start, &code);
        pair.both(|machine| {
            load_new_code(machine);
            let regs = &mut machine.cpu.regs;
            (regs.rax, regs.rcx) = (100, 5);
            (regs.rbx, regs.rdi) = (target, target);
        });
        let stop = pair.assert_agrees(LIMIT, name);
        assert_eq!(stop.reason, "end", "{name}");
        assert_eq!(pair.native.cpu.regs.rax, 95, "{name}");
    }
}

/// The check of the alignment is a part of the comparison with the tag of the
/// fast TLB. No address may match an entry that is empty, also not in page 0,
/// where only the lowest bits of the address remain in the comparison.
#[test]
fn misaligned_operands_do_not_match_an_empty_translation() {
    // The base register is BX in 16-bit mode.
    const INSTRUCTIONS: [(&str, &[u8]); 3] = [
        ("movaps xmm1, [rdi]", &[0x0F, 0x28, 0x0F]),
        ("movaps [rdi], xmm1", &[0x0F, 0x29, 0x0F]),
        ("paddd xmm1, [rdi]", &[0x66, 0x0F, 0xFE, 0x0F]),
    ];
    for mode in [Mode::Long, Mode::Protected32, Mode::Real16] {
        let (pc, _) = code_window(mode);
        for (name, instruction) in INSTRUCTIONS {
            // INC ECX in front of the instruction and behind it.
            let code = [&[0xFF, 0xC1], instruction, &[0xFF, 0xC1]].concat();
            for address in [0, mode.data()]
                .into_iter()
                .flat_map(|page| page..page + 32)
            {
                let mut pair = Pair::new(mode);
                pair.load(pc, &code);
                pair.both(|machine| {
                    let regs = &mut machine.cpu.regs;
                    (regs.rbx, regs.rdi) = (address, address);
                });
                let label = format!("{} {name} at {address:#x}", mode.name());
                let stop = pair.assert_agrees(LIMIT, &label);
                assert_eq!(stop.reason == "end", address % 16 == 0, "{label} {stop:?}");
            }
        }
    }
}

/// The store begins in a page without code and ends in the page of a function
/// that has already run.
#[test]
fn vector_stores_across_a_page_change_the_code_behind_it() {
    const CODE: u64 = 0x10_0000;
    const NOPS: u64 = 0x9090_9090_9090_9090;
    let mut pair = Pair::new(Mode::Long);
    for (index, (name, store, half)) in [
        ("movups [rbx], xmm1", &[0x0F, 0x11, 0x0B][..], 8),
        ("vmovups [rbx], ymm1", &[0xC5, 0xFC, 0x11, 0x0B], 16),
        (
            "vmovdqu64 [rbx], zmm1",
            &[0x62, 0xF1, 0xFE, 0x48, 0x7F, 0x0B],
            32,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let start = CODE + 0x4000 * index as u64;
        let function = start + 0x2000;
        // CALL function; the store; DEC ECX; JNZ to the call.
        let mut code = vec![0xE8];
        code.extend((0x2000i32 - 5).to_le_bytes());
        code.extend_from_slice(store);
        code.extend([0xFF, 0xC9, 0x75]);
        code.push((-(code.len() as i64 + 1)) as u8);
        pair.load(start, &code);
        pair.both(|machine| {
            // INC EAX; RET, and DEC EAX; RET in the upper half of register 1.
            let old = [0xFFu8, 0xC0, 0xC3, 0x90, 0x90, 0x90, 0x90, 0x90];
            let new = u64::from_le_bytes([0xFF, 0xC8, 0xC3, 0x90, 0x90, 0x90, 0x90, 0x90]);
            machine
                .memory
                .write_slice(&old, GuestAddress(function))
                .unwrap();
            let mut value = [NOPS; 8];
            value[half as usize / 8] = new;
            let regs = &mut machine.cpu.regs;
            regs.xmm[1].copy_from_slice(&value[..2]);
            regs.ymm_high[1].copy_from_slice(&value[2..4]);
            regs.zmm_high[1].copy_from_slice(&value[4..]);
            (regs.rax, regs.rcx, regs.rbx) = (100, 5, function - half);
        });
        let stop = pair.assert_agrees(LIMIT, name);
        assert_eq!(stop.reason, "end", "{name}");
        // The first call runs the old function.
        assert_eq!(pair.native.cpu.regs.rax, 97, "{name}");
    }
}
