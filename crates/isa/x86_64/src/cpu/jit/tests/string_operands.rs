//! String instructions through the inline TLB.

use super::super::profile::InsnClass;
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
        if self.size == 2 {
            code.push(0x66);
        }
        code.extend(self.repeat);
        if self.size == 8 {
            code.push(0x48);
        }
        code.push(self.kind + u8::from(self.size > 1));
        code
    }

    /// Whether native code runs the instruction once the TLB has the pages.
    fn runs_inline(self, operands: Operands) -> bool {
        let len = if self.repeat.is_some() {
            operands.count.saturating_mul(self.size)
        } else {
            self.size
        };
        let is_in_page = |offset: u64| (offset % 0x1000).saturating_add(len) <= 0x1000;
        let has_source = !matches!(self.kind, STOS | SCAS);
        let has_destination = self.kind != LODS;
        len == 0
            || !(self.repeat.is_some() && operands.downwards)
                && (!has_source || is_in_page(operands.rsi))
                && (!has_destination || is_in_page(operands.rdi))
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
    if machine.mode != Mode::Long {
        // Offsets that differ from the linear addresses.
        cpu.sregs.ds.base = 0x1_0000;
        cpu.sregs.es.base = 0x2_0000;
    }
    cpu.regs.rsi = data + operands.rsi - cpu.sregs.ds.base;
    cpu.regs.rdi = data + operands.rdi - cpu.sregs.es.base;
    cpu.regs.rcx = operands.count;
    cpu.regs.rflags = FLAGS | if operands.downwards { DF } else { 0 };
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
    for &operands in operands {
        for run in 0..2 {
            let what = format!("{form:?} {operands:x?} run {run}");
            // The first run has filled the TLB. A helper would stop in front of
            // the instruction now.
            let helper = native
                .cpu
                .jit_guest_regs_pool
                .last_mut()
                .filter(|_| run == 1 && form.runs_inline(operands))
                .map(|state| std::mem::take(&mut state.string_op_fn));
            place(&mut native, pc, operands);
            place(&mut direct, pc, operands);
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
    for mode in [Mode::Long, Mode::Protected32] {
        for kind in [MOVS, CMPS, STOS, LODS, SCAS] {
            for &size in sizes(mode) {
                assert_matches(form(mode, kind, size, None), &operands);
            }
        }
    }
    // 32-bit indices in 64-bit code, and a segment base.
    for (prefix, kind) in [(0x67, MOVS), (0x67, STOS), (0x67, LODS), (0x64, MOVS)] {
        assert_matches(form(Mode::Long, kind, 1, Some(prefix)), &operands);
    }
}

#[test]
fn repeated_moves_and_stores_match_the_interpreter() {
    for mode in [Mode::Long, Mode::Protected32] {
        for &size in sizes(mode) {
            let page = 0x1000 / size;
            let upwards = |rsi, rdi, count| Operands {
                rsi,
                rdi,
                count,
                downwards: false,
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
                Operands {
                    rsi: 0x900,
                    rdi: 0x1900,
                    count: 20,
                    downwards: true,
                },
            ];
            for kind in [MOVS, STOS] {
                let form = Form {
                    mode,
                    kind,
                    size,
                    repeat: Some(REPE),
                    prefix: None,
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
    for mode in [Mode::Long, Mode::Protected32] {
        for &size in sizes(mode) {
            let page = 0x1000 / size;
            let equal = equal_elements(size);
            let all = match mode {
                Mode::Long => u64::MAX,
                _ => u64::from(u32::MAX),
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

/// ECX is the count, and bits 63:32 of RCX do not take part.
#[test]
fn a_repeated_instruction_with_32_bit_indices_in_64_bit_code_calls_the_helper() {
    let mut machine = Machine::new(Mode::Long);
    let (pc, region) = compile(&mut machine, &[0x67, 0xF3, MOVS]);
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
