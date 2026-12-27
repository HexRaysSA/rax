//! Gathers and scatters of 64-bit code against the interpreter: every general
//! register as the base, all vector registers, elements across two pages, and
//! elements that native code leaves to the interpreter.

use super::super::profile::InsnClass;
use super::census::differential::{Random, differences};
use super::census::machine::{Machine, Mode};
use vm_memory::{Bytes, GuestAddress};

const SEED: u64 = 0x0006_4BAD;
/// `TEST EAX, EAX`, which shows that native code reaches the instruction and
/// changes the flags in front of it.
const LEAD: [u8; 2] = [0x85, 0xC0];
const HLT: u8 = 0xF4;
const STATUS_FLAGS: u64 = 0x8D5;
/// Bases of FS and GS.
const SEGMENTS: [(u8, u64); 2] = [(0x64, 0x1000), (0x65, 0xFFFF_FFFF_FFFF_E000)];

/// The address that the elements lie around, at the border of two pages.
fn center() -> u64 {
    Mode::Long.data() + 0x1000
}

/// Compared memory: all elements around [`center`].
fn window() -> (u64, usize) {
    (center() - 0x200, 0x400)
}

/// One instruction without its operands.
#[derive(Clone, Copy, Debug)]
struct Form {
    is_evex: bool,
    opcode: u8,
    wide_data: bool,
    /// Vector length as in the prefix.
    length: u8,
}

impl Form {
    fn all() -> Vec<Self> {
        let mut forms = Vec::new();
        for opcode in 0x90..=0x93 {
            for wide_data in [false, true] {
                let form = |is_evex, opcode, length| Self {
                    is_evex,
                    opcode,
                    wide_data,
                    length,
                };
                forms.extend((0..2).map(|length| form(false, opcode, length)));
                forms.extend((0..3).map(|length| form(true, opcode, length)));
                forms.extend((0..3).map(|length| form(true, opcode + 0x10, length)));
            }
        }
        forms
    }

    fn is_scatter(self) -> bool {
        self.opcode >= 0xA0
    }

    fn has_wide_index(self) -> bool {
        self.opcode & 1 != 0
    }

    fn lanes(self) -> usize {
        let elements = |is_wide| (16 << self.length) / if is_wide { 8 } else { 4 };
        elements(self.wide_data).min(elements(self.has_wide_index()))
    }
}

#[derive(Clone, Copy, Debug)]
struct Operands {
    data: u8,
    index: u8,
    mask: u8,
    base: Option<u8>,
    /// Shift of the index.
    scale: u8,
    displacement: i32,
    segment: Option<(u8, u64)>,
    address_32: bool,
}

impl Operands {
    fn new(form: Form, base: Option<u8>, random: &mut Random) -> Self {
        let vectors = if form.is_evex { 32 } else { 16 };
        let mut register = |count: u8| random.next() as u8 % count;
        let index = register(vectors);
        let data = loop {
            let data = register(vectors);
            if form.is_scatter() || data != index {
                break data;
            }
        };
        let mask = loop {
            let mask = register(vectors);
            if form.is_evex {
                break 1 + mask % 7;
            }
            if mask != data && mask != index {
                break mask;
            }
        };
        let choice = random.next();
        let mut operands = Self {
            data,
            index,
            mask,
            base,
            scale: choice as u8 & 3,
            displacement: (choice >> 32) as i32,
            segment: SEGMENTS.get((choice >> 8) as usize & 3).copied(),
            address_32: choice >> 16 & 1 != 0,
        };
        if base.is_none() {
            operands.displacement = operands.offset() as i32;
        }
        operands
    }

    /// Effective address of [`center`].
    fn offset(&self) -> u64 {
        center().wrapping_sub(self.segment.map_or(0, |(_, base)| base))
    }

    fn encode(&self, form: Form) -> Vec<u8> {
        let mut code: Vec<u8> = self.segment.iter().map(|&(prefix, _)| prefix).collect();
        if self.address_32 {
            code.push(0x67);
        }
        let (data, index, base) = (self.data, self.index, self.base.unwrap_or(5));
        let inverted = |register: u8, bit: u8, position: u8| (!register >> bit & 1) << position;
        let extensions = inverted(data, 3, 7) | inverted(index, 3, 6) | inverted(base, 3, 5);
        let wide = u8::from(form.wide_data) << 7;
        if form.is_evex {
            code.extend([
                0x62,
                extensions | inverted(data, 4, 4) | (base >> 4) << 3 | 2,
                wide | 0x7D,
                form.length << 5 | inverted(index, 4, 3) | self.mask,
            ]);
        } else {
            let mask = (!self.mask & 0xF) << 3;
            code.extend([0xC4, extensions | 2, wide | mask | form.length << 2 | 1]);
        }
        let mode = if self.base.is_some() { 0x80 } else { 0 };
        code.extend([
            form.opcode,
            mode | (data & 7) << 3 | 4,
            self.scale << 6 | (index & 7) << 3 | base & 7,
        ]);
        code.extend(self.displacement.to_le_bytes());
        code
    }
}

/// Distances of the elements from [`center`] in units of the scale, and the
/// opmask or the sign bits.
struct Elements {
    indices: [i64; 16],
    selected: u64,
}

impl Elements {
    fn new(random: &mut Random) -> Self {
        let choice = random.next();
        Self {
            indices: std::array::from_fn(|_| (random.next() % 63) as i64 - 31),
            // No element, all of them, or some.
            selected: match choice % 8 {
                0 => choice & !0xFFFF,
                1 => u64::MAX,
                _ => choice >> 3,
            },
        }
    }
}

/// Write a vector register.
fn set_vector(machine: &mut Machine, register: u8, words: [u64; 8]) {
    let (regs, index) = (&mut machine.cpu.regs, usize::from(register));
    if index >= 16 {
        regs.zmm_ext[index - 16] = words;
        return;
    }
    regs.xmm[index].copy_from_slice(&words[..2]);
    regs.ymm_high[index].copy_from_slice(&words[2..4]);
    regs.zmm_high[index].copy_from_slice(&words[4..]);
}

/// Random words in which the first elements have the values of `element`.
fn vector(
    random: &mut Random,
    count: usize,
    wide: bool,
    element: impl Fn(usize) -> u64,
) -> [u64; 8] {
    let mut words: [u64; 8] = std::array::from_fn(|_| random.next());
    for lane in 0..count {
        if wide {
            words[lane] = element(lane);
        } else {
            let shift = lane % 2 * 32;
            let word = &mut words[lane / 2];
            *word = *word & !(0xFFFF_FFFF << shift) | (element(lane) & 0xFFFF_FFFF) << shift;
        }
    }
    words
}

/// An instruction with its operands in a machine for native code and one for the
/// interpreter.
struct Harness {
    native: Machine,
    direct: Machine,
    random: Random,
    failures: Vec<String>,
    compared: usize,
}

impl Harness {
    fn new() -> Self {
        Self {
            native: Machine::new(Mode::Long),
            direct: Machine::new(Mode::Long),
            random: Random(SEED),
            failures: Vec::new(),
            compared: 0,
        }
    }

    /// Write the instruction to an unused place. Returns its address.
    fn load(&mut self, form: Form, operands: &Operands) -> u64 {
        let code = [&LEAD[..], &operands.encode(form), &[HLT]].concat();
        let pc = self.native.load(&code);
        assert_eq!(self.direct.load(&code), pc);
        pc
    }

    /// Set the registers and the memory of both machines.
    fn prepare(&mut self, pc: u64, form: Form, operands: &Operands, elements: &Elements) {
        let seed = self.random.next();
        for machine in [&mut self.native, &mut self.direct] {
            let random = &mut Random(seed);
            machine.reset_cpu();
            let (address, len) = window();
            let bytes: Vec<u8> = (0..len).map(|_| random.next() as u8).collect();
            machine
                .memory
                .write_slice(&bytes, GuestAddress(address))
                .unwrap();

            let lanes = form.lanes();
            let data = vector(random, 0, false, |_| 0);
            let index = vector(random, lanes, form.has_wide_index(), |lane| {
                elements.indices[lane] as u64
            });
            let signs = random.next();
            let mask = vector(random, lanes, form.wide_data, |lane| {
                let sign = elements.selected >> lane & 1;
                let bits = signs.rotate_left(lane as u32);
                if form.wide_data {
                    bits & !(1 << 63) | sign << 63
                } else {
                    bits & !(1 << 31) | sign << 31
                }
            });
            let base = operands
                .offset()
                .wrapping_sub(operands.displacement as i64 as u64);
            // The upper half of the registers has no effect on such an address.
            let base = base ^ if operands.address_32 { signs << 32 } else { 0 };
            let flags = random.next() & STATUS_FLAGS;

            let cpu = &mut machine.cpu;
            for register in (0..32).filter(|&register| register != 4) {
                cpu.set_reg(register, random.next(), 8);
            }
            if let Some(register) = operands.base {
                cpu.set_reg(register, base, 8);
            }
            cpu.regs.rflags |= flags;
            cpu.regs.rip = pc;
            [cpu.sregs.fs.base, cpu.sregs.gs.base] = SEGMENTS.map(|(_, base)| base);
            for word in &mut cpu.regs.k {
                *word = random.next();
            }
            if form.is_evex {
                cpu.regs.k[usize::from(operands.mask)] = elements.selected;
            } else {
                set_vector(machine, operands.mask, mask);
            }
            set_vector(machine, operands.data, data);
            set_vector(machine, operands.index, index);
        }
    }

    fn compile(&mut self, pc: u64, label: &str) -> super::super::JitRegion {
        self.native.cpu.regs.rip = pc;
        let region = self
            .native
            .cpu
            .jit_compile_region_with_options(true, true, None)
            .unwrap()
            .unwrap_or_else(|| panic!("no region for {label}"));
        let class = region.profile.class_at(pc + LEAD.len() as u64);
        assert_eq!(class, Some(InsnClass::Native), "{label}");
        region
    }

    fn compare(&mut self, label: &str) {
        self.compared += 1;
        let found = differences(&self.native, &self.direct, 0, &[window()]);
        if let Some(first) = found.first() {
            self.failures.push(format!("{label}: {first}"));
        }
    }

    fn finish(self, test: &str) {
        let Self {
            compared, failures, ..
        } = self;
        let failing = failures.len();
        println!("[vsib] {test} seed={SEED:#x} compared={compared} failing={failing}");
        let shown = &failures[..failing.min(20)];
        assert!(failures.is_empty(), "{}", shown.join("\n"));
    }
}

#[test]
fn gathers_and_scatters_of_64_bit_code_match_the_interpreter() {
    const ROUNDS: usize = 4;
    let mut harness = Harness::new();
    for form in Form::all() {
        let registers = if form.is_evex { 32 } else { 16 };
        for base in (0..registers).map(Some).chain([None]) {
            let operands = Operands::new(form, base, &mut harness.random);
            let label = format!("{form:x?} {operands:x?}");
            let pc = harness.load(form, &operands);
            let region = harness.compile(pc, &label);
            for round in 0..ROUNDS {
                // The first round starts with an empty TLB.
                if round == 0 {
                    harness.native.cpu.mmu.flush_tlb();
                }
                let elements = Elements::new(&mut harness.random);
                harness.prepare(pc, form, &operands, &elements);
                let before = harness.native.cpu.insn_count;
                if round + 1 == ROUNDS {
                    harness.native.cpu.jit_run_region_verified(&region);
                } else {
                    harness.native.cpu.jit_run_region_native(&region);
                    let retired = harness.native.cpu.insn_count - before;
                    assert_eq!(retired, 2, "{label}");
                }
                for _ in 0..2 {
                    harness.direct.cpu.step().unwrap();
                }
                harness.compare(&label);
            }
        }
    }
    assert_eq!(harness.compared, (16 * 17 + 48 * 33) * ROUNDS);
    harness.finish("mode64");
}

/// Memory that native code does not access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stop {
    /// A page without a translation.
    MissingPage,
    /// The page of the instruction itself, for stores.
    CodePage,
}

/// The elements of an EVEX instruction in front of the refused one stay
/// completed, and the opmask says so. The interpreter continues with the others.
/// A VEX gather leaves its registers alone.
#[test]
fn a_refused_element_leaves_the_completed_ones_recorded() {
    const ROUNDS: usize = 12;
    /// Distance of the missing page from the elements.
    const MISSING: i64 = 0x20_0000;
    /// Accesses that the verifier of a test program can record.
    const VERIFIED: u32 = 4;
    let mut harness = Harness::new();
    let mut partial = 0;
    for form in Form::all() {
        for stop in [Stop::MissingPage, Stop::CodePage] {
            if stop == Stop::CodePage && !form.is_scatter() {
                continue;
            }
            for round in 0..ROUNDS {
                let base = [Some(3), Some(4), Some(9), None][round % 4];
                let operands = Operands::new(form, base, &mut harness.random);
                let pc = harness.load(form, &operands);
                let mut elements = Elements::new(&mut harness.random);
                let refused = harness.random.next() as usize % form.lanes();
                let distance = match stop {
                    Stop::MissingPage => MISSING,
                    // Behind the instructions of the region.
                    Stop::CodePage => (pc + 0x38).wrapping_sub(center()) as i64,
                };
                elements.indices[refused] = distance >> operands.scale;
                elements.selected |= 1 << refused;
                let label = format!("{form:x?} {operands:x?} {stop:?} at {refused}");
                let region = harness.compile(pc, &label);
                harness.prepare(pc, form, &operands, &elements);

                let completed = (1u64 << refused) - 1;
                let accesses = (elements.selected & completed).count_ones();
                let cpu = &mut harness.native.cpu;
                let before = cpu.insn_count;
                if round % 3 == 2 && accesses < VERIFIED {
                    cpu.jit_run_region_verified(&region);
                } else {
                    cpu.jit_run_region_native(&region);
                    assert_eq!(cpu.insn_count - before, 1, "{label}");
                }
                assert_eq!(cpu.regs.rip, pc + LEAD.len() as u64, "{label}");
                if form.is_evex {
                    let mask = cpu.regs.k[usize::from(operands.mask)];
                    assert_eq!(mask, elements.selected & !completed, "{label}");
                    partial += usize::from(accesses != 0);
                }

                harness.direct.cpu.step().unwrap();
                if !form.is_evex {
                    // The interpreter repeats the instruction from its start.
                    harness.compare(&label);
                }
                let direct = harness.direct.cpu.step();
                harness.direct.cpu.drain_smc();
                if stop == Stop::MissingPage {
                    assert!(direct.is_err(), "{label}: {direct:?}");
                }
                if stop == Stop::MissingPage && form.is_evex {
                    // Native code has left the state of the fault, apart from the
                    // register that its delivery changes.
                    harness.native.cpu.sregs.cr2 = harness.direct.cpu.sregs.cr2;
                    harness.compare(&label);
                }
                let native = harness.native.cpu.step();
                harness.native.cpu.drain_smc();
                assert_eq!(format!("{native:?}"), format!("{direct:?}"), "{label}");
                harness.compare(&label);
            }
        }
    }
    assert!(partial > 200, "only {partial} instructions with progress");
    harness.finish("refused");
}
