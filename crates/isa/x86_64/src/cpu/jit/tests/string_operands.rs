//! String instructions through the inline TLB.

use super::super::profile::InsnClass;
use super::batches::repeats_native_code;
use super::census::machine::{Machine, Mode};
use super::*;
use vm_memory::{Bytes, GuestAddress};

const DF: u64 = 1 << 10;
/// Interrupt enable, the fixed bit, and CF, PF, AF, ZF, SF and OF.
const FLAGS: u64 = 0x202 | 0x8D5;
/// Bytes of the operand data that the tests fill and compare.
const DATA: usize = 0x3000;

/// Opcode of the byte form. The next one is the form with the operand size.
const MOVS: u8 = 0xA4;
const CMPS: u8 = 0xA6;
const STOS: u8 = 0xAA;
const LODS: u8 = 0xAC;
const SCAS: u8 = 0xAE;

const REPE: u8 = 0xF3;
const REPNE: u8 = 0xF2;
const ADDRESS_SIZE: u8 = 0x67;

const MODES: [Mode; 3] = [Mode::Long, Mode::Protected32, Mode::Real16];

/// Offsets of bytes that differ from those 0x100 bytes away.
const CHANGED: [usize; 3] = [0x0C45, 0x14F3, 0x2801];
/// Length of the elements at [`equal_elements`].
const EQUAL_BYTES: usize = 0x40;

/// Offset of consecutive elements that are equal to the accumulator.
fn equal_elements(size: u64) -> u64 {
    0x2C00 + 0x80 * u64::from(size.trailing_zeros())
}

/// One form of a string instruction.
#[derive(Clone, Copy, Debug)]
struct Form {
    mode: Mode,
    kind: u8,
    /// Bytes of an element.
    size: u64,
    /// [`REPE`] or [`REPNE`].
    repeat: Option<u8>,
    /// Segment or address-size prefix.
    prefix: Option<u8>,
}

impl Form {
    fn code(self) -> Vec<u8> {
        let mut code: Vec<u8> = self.prefix.into_iter().collect();
        let overridden = if self.mode.is_16_bit() { 4 } else { 2 };
        if self.size == overridden {
            code.push(0x66);
        }
        code.extend(self.repeat);
        if self.size == 8 {
            code.push(0x48);
        }
        code.push(self.kind + u8::from(self.size > 1));
        code
    }

    /// Width of the index registers and the count.
    fn index_bits(self) -> u32 {
        let is_overridden = self.prefix == Some(ADDRESS_SIZE);
        match self.mode {
            Mode::Long => 64 >> u32::from(is_overridden),
            Mode::Protected32 => 32 >> u32::from(is_overridden),
            Mode::Real16 | Mode::Virtual8086 => 16 << u32::from(is_overridden),
        }
    }

    /// Whether the registers have bits above the index and the count.
    fn has_bits_above(self) -> bool {
        let bits = self.index_bits();
        bits == 16 || bits == 32 && self.mode == Mode::Long
    }

    /// Whether native code runs the instruction once the TLB has the pages.
    fn runs_inline(self, operands: Operands) -> bool {
        /// Most elements that the host moves downwards.
        const LONGEST_DOWNWARDS: u64 = 64;
        /// Most elements that every host moves upwards.
        const LONGEST_UPWARDS: u64 = 640;
        let is_repeated = self.repeat.is_some();
        let count = if is_repeated { operands.count } else { 1 };
        if count == 0 {
            return !self.has_bits_above();
        }
        let writes_memory = matches!(self.kind, MOVS | STOS);
        if is_repeated
            && (operands.downwards && count > LONGEST_DOWNWARDS
                || writes_memory && count > LONGEST_UPWARDS)
        {
            return false;
        }
        let len = count.saturating_mul(self.size);
        let below = if operands.downwards {
            len - self.size
        } else {
            0
        };
        let is_in_page = |offset: u64| {
            let first = offset % 0x1000;
            first >= below && (first - below).saturating_add(len) <= 0x1000
        };
        // The index behind the last element does not wrap, and that behind a
        // single one would not in either direction.
        let is_in_segment = |offset: u64, base: u64| {
            let index = self.mode.data() + offset - base;
            let below = if operands.downwards || !is_repeated {
                len
            } else {
                0
            };
            let above = if operands.downwards { self.size } else { len };
            self.index_bits() != 16 || index >= below && index + above <= 0xFFFF
        };
        let [ds, es] = segment_bases(self.mode);
        let has_source = !matches!(self.kind, STOS | SCAS);
        let has_destination = self.kind != LODS;
        (!has_source || is_in_page(operands.rsi) && is_in_segment(operands.rsi, ds))
            && (!has_destination || is_in_page(operands.rdi) && is_in_segment(operands.rdi, es))
    }
}

/// Bases of DS and ES, with which offsets differ from linear addresses.
fn segment_bases(mode: Mode) -> [u64; 2] {
    match mode {
        Mode::Long => [0; 2],
        Mode::Protected32 => [0x1_0000, 0x2_0000],
        Mode::Real16 | Mode::Virtual8086 => [0x8000, 0x7000],
    }
}

/// Offsets of the elements in the operand data, and the other inputs.
#[derive(Clone, Copy, Debug)]
struct Operands {
    rsi: u64,
    rdi: u64,
    count: u64,
    downwards: bool,
}

fn place(machine: &mut Machine, pc: u64, operands: Operands) {
    let data = machine.mode.data();
    let mut accumulator = 0x7766_5544;
    if machine.mode == Mode::Long {
        accumulator |= 0xBBAA_9988 << 32;
    }
    let mut bytes: Vec<u8> = (0..DATA as u32).map(|n| (n * 13 + 5) as u8).collect();
    for offset in CHANGED {
        bytes[offset] ^= 0xFF;
    }
    let element = u64::to_le_bytes(accumulator);
    bytes[0x0D80..0x0D88].copy_from_slice(&element);
    for &size in sizes(machine.mode) {
        let start = equal_elements(size) as usize;
        for chunk in bytes[start..start + EQUAL_BYTES].chunks_mut(size as usize) {
            chunk.copy_from_slice(&element[..size as usize]);
        }
    }
    machine
        .memory
        .write_slice(&bytes, GuestAddress(data))
        .unwrap();
    machine.reset_cpu();
    let cpu = &mut machine.cpu;
    cpu.regs.rip = pc;
    cpu.regs.rax = accumulator;
    [cpu.sregs.ds.base, cpu.sregs.es.base] = segment_bases(machine.mode);
    cpu.regs.rsi = data + operands.rsi - cpu.sregs.ds.base;
    cpu.regs.rdi = data + operands.rdi - cpu.sregs.es.base;
    cpu.regs.rcx = operands.count;
    cpu.regs.rflags = FLAGS | if operands.downwards { DF } else { 0 };
}

/// Set bits of the index registers and the count that `form` ignores.
fn set_bits_above(machine: &mut Machine, form: Form) {
    if form.has_bits_above() {
        let above = 0x5A5A << form.index_bits();
        let regs = &mut machine.cpu.regs;
        for register in [&mut regs.rsi, &mut regs.rdi, &mut regs.rcx] {
            *register |= above;
        }
    }
}

fn state(machine: &mut Machine) -> (String, Vec<u8>) {
    machine.cpu.materialize_flags();
    let memory = machine.data(DATA);
    (format!("{:x?}", machine.cpu.regs), memory)
}

fn compile(machine: &mut Machine, code: &[u8]) -> (u64, JitRegion) {
    let mut with_exit = code.to_vec();
    with_exit.push(0xF4); // hlt
    let pc = machine.load(&with_exit);
    let region = machine
        .cpu
        .jit_compile_region_with_options(true, true, None)
        .unwrap()
        .unwrap_or_else(|| panic!("{code:02X?}: region"));
    (pc, region)
}

/// Run `form` natively and in the interpreter with all `operands`.
fn assert_matches(form: Form, operands: &[Operands]) {
    let code = form.code();
    let mut native = Machine::new(form.mode);
    let mut direct = Machine::new(form.mode);
    let (pc, region) = compile(&mut native, &code);
    assert_eq!(direct.load(&code), pc);
    assert_eq!(
        region.profile.class_at(pc),
        Some(InsnClass::Native),
        "{form:?}: the hot path calls no helper"
    );
    // A run that records its stores for the interpreter has no inline accesses.
    let inline = !repeats_native_code();
    for &operands in operands {
        for run in 0..2 {
            let what = format!("{form:?} {operands:x?} run {run}");
            // The first run has filled the TLB. A helper would stop in front of
            // the instruction now.
            let helper = native
                .cpu
                .jit_guest_regs_pool
                .last_mut()
                .filter(|_| inline && run == 1 && form.runs_inline(operands))
                .map(|state| std::mem::take(&mut state.string_op_fn));
            for machine in [&mut native, &mut direct] {
                place(machine, pc, operands);
                set_bits_above(machine, form);
            }
            native.cpu.jit_run_region(&region);
            if let Some(helper) = helper {
                let state = native.cpu.jit_guest_regs_pool.last_mut().unwrap();
                state.string_op_fn = helper;
            }

            let end = pc + code.len() as u64;
            assert_eq!(native.cpu.regs.rip, end, "{what}");
            while direct.cpu.regs.rip != end {
                assert!(matches!(direct.cpu.step(), Ok(None)), "{what}");
            }
            let (native_state, native_memory) = state(&mut native);
            let (direct_state, direct_memory) = state(&mut direct);
            assert_eq!(native_state, direct_state, "{what}");
            assert!(native_memory == direct_memory, "{what}: memory");
        }
    }
}

/// Element sizes in `mode`.
fn sizes(mode: Mode) -> &'static [u64] {
    match mode {
        Mode::Long => &[1, 2, 4, 8],
        _ => &[1, 2, 4],
    }
}

#[test]
fn single_elements_match_the_interpreter_in_both_directions() {
    let mut operands = Vec::new();
    for downwards in [false, true] {
        for (rsi, rdi) in [
            (0x100, 0x400),
            (0x101, 0x403),
            (0x208, 0x208),   // equal elements
            (0xFFF, 0x1800),  // the source crosses a page with several bytes
            (0x800, 0x1FFD),  // the destination crosses one
            (0x1000, 0x0FF8), // both at the boundary
        ] {
            operands.push(Operands {
                rsi,
                rdi,
                count: 7,
                downwards,
            });
        }
    }
    let form = |mode, kind, size, prefix| Form {
        mode,
        kind,
        size,
        repeat: None,
        prefix,
    };
    for mode in MODES {
        for kind in [MOVS, CMPS, STOS, LODS, SCAS] {
            for &size in sizes(mode) {
                assert_matches(form(mode, kind, size, None), &operands);
            }
        }
    }
    // 32-bit indices in 64-bit code, and a segment base.
    for (prefix, kind) in [
        (ADDRESS_SIZE, MOVS),
        (ADDRESS_SIZE, STOS),
        (ADDRESS_SIZE, LODS),
        (0x64, MOVS),
    ] {
        assert_matches(form(Mode::Long, kind, 1, Some(prefix)), &operands);
    }
}

/// The first and the last offsets of a segment with 16-bit indices.
#[test]
fn single_elements_wrap_their_16_bit_indices() {
    for kind in [MOVS, CMPS, STOS, LODS, SCAS] {
        for size in [1, 2, 4] {
            let form = Form {
                mode: Mode::Real16,
                kind,
                size,
                repeat: None,
                prefix: None,
            };
            let mut native = Machine::new(form.mode);
            let mut direct = Machine::new(form.mode);
            let (pc, region) = compile(&mut native, &form.code());
            assert_eq!(direct.load(&form.code()), pc);
            for index in [0, 1, size, 0x10000 - 2 * size, 0x10000 - size] {
                for downwards in [false, true] {
                    let what = format!("{form:?} index {index:#x} downwards {downwards}");
                    for _ in 0..2 {
                        for machine in [&mut native, &mut direct] {
                            let operands = Operands {
                                rsi: 0x100,
                                rdi: 0x400,
                                count: 1,
                                downwards,
                            };
                            place(machine, pc, operands);
                            let cpu = &mut machine.cpu;
                            // The same operands at other offsets.
                            for (register, base) in [
                                (&mut cpu.regs.rsi, &mut cpu.sregs.ds.base),
                                (&mut cpu.regs.rdi, &mut cpu.sregs.es.base),
                            ] {
                                *base = (*base + *register).wrapping_sub(index) & 0xFFFF_FFFF;
                                *register = index;
                            }
                            set_bits_above(machine, form);
                        }
                        native.cpu.jit_run_region(&region);
                        assert!(matches!(direct.cpu.step(), Ok(None)), "{what}");
                        assert_eq!(state(&mut native), state(&mut direct), "{what}");
                    }
                }
            }
        }
    }
}

#[test]
fn repeated_moves_and_stores_match_the_interpreter() {
    let narrow = [Mode::Long, Mode::Protected32].map(|mode| (mode, Some(ADDRESS_SIZE)));
    for (mode, prefix) in MODES.map(|mode| (mode, None)).into_iter().chain(narrow) {
        if mode == Mode::Protected32 && prefix.is_some() {
            // The operands are too high for 16-bit indices with these bases.
            continue;
        }
        for &size in sizes(mode) {
            let page = 0x1000 / size;
            let upwards = |rsi, rdi, count| Operands {
                rsi,
                rdi,
                count,
                downwards: false,
            };
            let downwards = |rsi, rdi, count| Operands {
                rsi,
                rdi,
                count,
                downwards: true,
            };
            let operands = [
                upwards(0x100, 0x400, 1),
                upwards(0x100, 0x400, 0),
                upwards(0x103, 0x401, 9),
                upwards(0x1000, 0x2000, page),
                upwards(0x1000, 0x1800, page + 1),
                upwards(0x1000 - 8 * size, 0x2000 - 8 * size, 8), // up to the last byte
                upwards(0x1000 - 8 * size, 0x2800, 9),
                upwards(0x800, 0x2000 - 8 * size, 9),
                // Overlapping operands repeat the first elements.
                upwards(0x100, 0x100 + size, 20),
                upwards(0x100, 0x101, 20),
                upwards(0x100 + size, 0x100, 20),
                downwards(0x900, 0x1900, 0),
                downwards(0x900, 0x1900, 1),
                downwards(0x900, 0x1900, 20),
                downwards(0x903, 0x1901, 64),
                downwards(0xB00, 0x1B00, 65),
                downwards(0x1000 + 7 * size, 0x2000 + 7 * size, 8), // down to the first byte
                downwards(0x1000 + 7 * size, 0x2800, 9),
                downwards(0x1000 - size, 0x2000 - size, 8), // from the last one
                downwards(0x1001 - size, 0x2000 - size, 8),
                downwards(0x2800, 0x1000 + 7 * size, 9),
                downwards(0x400, 0x400 - size, 20),
                downwards(0x400, 0x3FF, 20),
                downwards(0x400, 0x400 + size, 20),
            ];
            for kind in [MOVS, STOS] {
                let form = Form {
                    mode,
                    kind,
                    size,
                    repeat: Some(REPE),
                    prefix,
                };
                assert_matches(form, &operands);
            }
        }
    }
}

/// The data repeats after 0x100 bytes, except at [`CHANGED`] and in the
/// elements that are equal to the accumulator.
#[test]
fn repeated_comparisons_match_the_interpreter() {
    for mode in MODES {
        for &size in sizes(mode) {
            let page = 0x1000 / size;
            let equal = equal_elements(size);
            let all = match mode {
                Mode::Long => u64::MAX,
                Mode::Protected32 => u64::from(u32::MAX),
                Mode::Real16 | Mode::Virtual8086 => u64::from(u16::MAX),
            };
            let upwards = [
                (0x100, 0x400, 0),
                (0x100, 0x400, 1),
                (0x100, 0x400, 9),
                (0x103, 0x401, 9),
                (0x100, 0xC00, 0x100 / size), // ends at the first changed byte
                (0x100, 0xC00, 0x45 / size + 1), // and with the last element there
                (0x100, 0xD00, 0x100 / size), // one element of the accumulator
                (0x1000 - 8 * size, 0x2000 - 8 * size, 8), // up to the last byte
                (0x1000 - 8 * size, 0x2000 - 8 * size, 9),
                (0x0F80, 0x1880, page),
                (0x0F81, 0x1881, page),         // elements that cross a page
                (0x0F00, 0x0E00, 0x800 / size), // a changed byte in the second page
                (0x100, equal, 8),
                (equal, equal, EQUAL_BYTES as u64 / size + 3),
                (0x100, 0xC00, all),
                (0x100, 0x100, all & 0x3FF),
            ];
            let operands: Vec<Operands> = upwards
                .iter()
                .map(|&(rsi, rdi, count)| Operands {
                    rsi,
                    rdi,
                    count,
                    downwards: false,
                })
                .chain(
                    [
                        (0x1F0, 0xCF0, 0x100 / size),
                        (0x1F0, 0xDF0, 0x100 / size),
                        (0x1080, 0x2080, 0x200 / size),
                        (0x1081, 0x2081, 0x200 / size),
                        (0x1580, 0x1680, 0x700 / size),
                        (0x100, equal + 0x40 - size, 0x40 / size + 1),
                        (0x7F0, 0xCF0, 3),
                    ]
                    .iter()
                    .map(|&(rsi, rdi, count)| Operands {
                        rsi,
                        rdi,
                        count,
                        downwards: true,
                    }),
                )
                .collect();
            for kind in [CMPS, SCAS] {
                for repeat in [REPE, REPNE] {
                    let form = Form {
                        mode,
                        kind,
                        size,
                        repeat: Some(repeat),
                        prefix: None,
                    };
                    assert_matches(form, &operands);
                }
            }
        }
    }
}

/// A comparison reads no element behind the one that ends it, and an element
/// that faults leaves the progress in front of it.
#[test]
fn a_repeated_comparison_faults_only_at_the_elements_that_it_reaches() {
    /// Both operands are the same three frames, at pages 0 and 4.
    const PAGES: u64 = 4;
    let mut faults = 0;
    for (kind, repeat) in [(CMPS, REPE), (CMPS, REPNE), (SCAS, REPE), (SCAS, REPNE)] {
        for downwards in [false, true] {
            for first in [0, 0x07C, 0xF80] {
                let start = if downwards { 0x2FFF - first } else { first };
                let operands = Operands {
                    rsi: start,
                    rdi: PAGES * 0x1000 + start,
                    count: 0x3000 - first,
                    downwards,
                };
                for refused in 0..2 * PAGES {
                    let rights = |page| if page == refused { 0 } else { WRITABLE };
                    let run = |is_native| {
                        run_with_pages(&[repeat, kind], operands, is_native, 2 * PAGES, |page| {
                            (page % PAGES, rights(page))
                        })
                    };
                    let (native, direct) = (run(true), run(false));
                    let what = format!("{repeat:#x} {kind:#x} {operands:x?} page {refused}");
                    assert_eq!(native, direct, "{what}");
                    faults += usize::from(native.1.is_some());
                }
            }
        }
    }
    assert!(faults > 20, "{faults}");
}

/// The linear address behind an index that wraps at 32 bits is not the next one.
#[test]
fn a_repeated_instruction_with_fs_and_32_bit_indices_in_64_bit_code_calls_the_helper() {
    let mut machine = Machine::new(Mode::Long);
    let (pc, region) = compile(&mut machine, &[0x64, ADDRESS_SIZE, 0xF3, MOVS]);
    assert_eq!(region.profile.class_at(pc), Some(InsnClass::Helper));
    let operands = Operands {
        rsi: 0x100,
        rdi: 0x400,
        count: 0xF_0000_0003,
        downwards: false,
    };
    place(&mut machine, pc, operands);
    let source = machine.data(0x110);
    machine.cpu.jit_run_region(&region);
    assert_eq!(machine.cpu.regs.rcx, 0);
    assert_eq!(machine.cpu.regs.rdi, Mode::Long.data() + 0x403);
    assert_eq!(machine.data(0x410)[0x400..0x403], source[0x100..0x103]);
}

/// Rights of a page that is present and accessible to user code.
const READ_ONLY: u64 = 0x5;
const WRITABLE: u64 = 0x7;

/// Run `code` in 64-bit code with a page table for the first `pages` pages of
/// the operands. `map` returns the frame of a page, counted from the operand
/// data, and its rights. Returns the dirty pages, the fault and the registers.
fn run_with_pages(
    code: &[u8],
    operands: Operands,
    is_native: bool,
    pages: u64,
    map: impl Fn(u64) -> (u64, u64),
) -> (Vec<u64>, Option<String>, String) {
    const CR0_WP: u64 = 1 << 16;
    /// Unused memory for the page table of the operands.
    const TABLE: u64 = 0x5000;
    const DIRECTORY_ENTRY: u64 = 0x3008;
    const DIRTY: u64 = 0x40;

    let mut machine = Machine::new(Mode::Long);
    let (pc, region) = compile(&mut machine, code);
    place(&mut machine, pc, operands);
    let mut write = |value: u64, address| {
        machine
            .memory
            .write_obj(value, GuestAddress(address))
            .unwrap();
    };
    write(TABLE | WRITABLE, DIRECTORY_ENTRY);
    for page in 0..pages {
        let (frame, rights) = map(page);
        let address = Mode::Long.data() + frame * 0x1000;
        write(address | rights, TABLE + page * 8);
    }
    machine.cpu.sregs.cr0 |= CR0_WP;
    machine.cpu.mmu.flush_tlb();
    if is_native {
        machine.cpu.jit_run_region(&region);
    }
    let end = pc + code.len() as u64;
    let mut fault = None;
    while machine.cpu.regs.rip != end && fault.is_none() {
        fault = machine.cpu.step().err().map(|error| format!("{error:?}"));
    }
    let dirty: Vec<u64> = (0..pages)
        .filter(|page| {
            let address = GuestAddress(TABLE + page * 8);
            let entry: u64 = machine.memory.read_obj(address).unwrap();
            entry & DIRTY != 0
        })
        .collect();
    let registers = state(&mut machine).0;
    (dirty, fault, registers)
}

/// An element on a page that refuses it ends the instruction with a fault. Only
/// the pages of the elements in front of it are dirty then.
#[test]
fn a_refused_element_leaves_the_pages_behind_it_clean() {
    /// Pages of each operand.
    const LEN: u64 = 3;
    /// First page of the destination. The source starts at page 0.
    const DESTINATION: u64 = 4;
    const PAGES: u64 = DESTINATION + LEN;

    let run = |code: &[u8], operands: Operands, refused: u64, is_native: bool| {
        run_with_pages(code, operands, is_native, PAGES, |page| {
            let rights = match page {
                _ if page != refused => WRITABLE,
                DESTINATION.. => READ_ONLY,
                _ => 0,
            };
            (page, rights)
        })
    };
    for kind in [MOVS, STOS] {
        for downwards in [false, true] {
            let first = if downwards { LEN * 0x1000 - 1 } else { 0 };
            let operands = Operands {
                rsi: first,
                rdi: DESTINATION * 0x1000 + first,
                count: LEN * 0x1000,
                downwards,
            };
            // Page 3 lies between the operands, so that nothing is refused.
            for refused in 0..PAGES {
                let what = format!("{kind:#x} downwards {downwards} page {refused}");
                let mut order: Vec<u64> = (0..LEN).collect();
                if downwards {
                    order.reverse();
                }
                let refuses =
                    |page: &u64| *page + DESTINATION == refused || kind == MOVS && *page == refused;
                let completed = order.iter().position(refuses).unwrap_or(order.len());
                let mut expected: Vec<u64> = order[..completed]
                    .iter()
                    .map(|page| page + DESTINATION)
                    .collect();
                expected.sort_unstable();

                let [native, direct] =
                    [true, false].map(|is_native| run(&[0xF3, kind], operands, refused, is_native));
                assert_eq!(direct.0, expected, "{what}: dirty pages, interpreter");
                assert_eq!(native.0, expected, "{what}: dirty pages, native code");
                assert_eq!(native.1.is_some(), completed < order.len(), "{what}");
                assert_eq!(native, direct, "{what}");
            }
        }
    }
}

#[test]
fn a_string_store_to_a_code_page_stops_in_front_of_the_instruction() {
    let mut machine = Machine::new(Mode::Long);
    let (pc, region) = compile(&mut machine, &[0xF3, STOS]);
    let operands = Operands {
        rsi: 0x100,
        rdi: 0x1000,
        count: 0x20,
        downwards: false,
    };
    for _ in 0..2 {
        place(&mut machine, pc, operands);
        machine.cpu.jit_run_region(&region);
        assert_eq!(machine.cpu.regs.rip, pc + 2);
    }

    // Execute a NOP in the destination page, whose entry is in the TLB.
    let code = Mode::Long.data() + 0x1800;
    machine
        .memory
        .write_slice(&[0x90], GuestAddress(code))
        .unwrap();
    machine.cpu.regs.rip = code;
    machine.cpu.step().unwrap();

    place(&mut machine, pc, operands);
    machine.cpu.jit_run_region(&region);
    assert_eq!(machine.cpu.regs.rip, pc, "the interpreter runs the stores");
    assert_eq!(machine.cpu.regs.rcx, 0x20);
}
