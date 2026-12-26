//! x87 data instructions on the FPU of the host.

use super::super::profile::InsnClass;
use super::census::differential::Random;
use super::census::machine::{Machine, Mode};
use super::*;
use crate::cpu::FpuState;
use vm_memory::{Bytes, GuestAddress};

/// Interrupt enable, the fixed bit, and CF, PF, AF, ZF, SF and OF.
const FLAGS: u64 = 0x202;
const STATUS_FLAGS: u64 = 0x8D5;
const EXCEPTION_MASKS: u16 = 0x3F;
const DENORMAL_OPERAND: u16 = 0x02;
const DIVISION_BY_ZERO: u16 = 0x04;
const STACK_FAULT: u16 = 0x40;
const ERROR_SUMMARY: u16 = 0x80;
/// Offset of the memory operand in the data.
const OPERAND: u64 = 0x208;
/// Base of DS outside 64-bit mode.
const DS_BASE: u64 = 0x1_0000;
/// Reported differences of an instruction.
const EXAMPLES: usize = 2;

/// Every rounding mode with every precision, and controls that unmask one
/// exception or all of them.
const CONTROLS: [u16; 19] = [
    0x037F, 0x077F, 0x0B7F, 0x0F7F, 0x027F, 0x067F, 0x0A7F, 0x0E7F, 0x007F, 0x047F, 0x087F, 0x0C7F,
    0x037E, 0x037D, 0x037B, 0x0377, 0x036F, 0x035F, 0x0340,
];

const fn binary80(sign_exponent: u16, significand: u64) -> [u8; 10] {
    let low = significand.to_le_bytes();
    let high = sign_exponent.to_le_bytes();
    [
        low[0], low[1], low[2], low[3], low[4], low[5], low[6], low[7], high[0], high[1],
    ]
}

/// Register values around each boundary of the binary80 format and of the
/// formats that a store converts to.
const VALUES: [[u8; 10]; 32] = [
    binary80(0x0000, 0),
    binary80(0x8000, 0),
    binary80(0x3FFF, 0x8000_0000_0000_0000), // 1
    binary80(0xBFFF, 0xC000_0000_0000_0000), // -1.5
    binary80(0x4000, 0xC90F_DAA2_2168_C235), // pi
    binary80(0x3FFD, 0xAAAA_AAAA_AAAA_AAAB), // 1/3
    binary80(0x3FBE, 0xFFFF_FFFF_FFFF_FFFF),
    binary80(0x0000, 0x0000_0000_0000_0001), // smallest denormal
    binary80(0x8000, 0x7FFF_FFFF_FFFF_FFFF), // largest denormal
    binary80(0x0000, 0x8000_0000_0000_0001), // pseudo-denormal
    binary80(0x0001, 0x8000_0000_0000_0000), // smallest normal
    binary80(0x8001, 0xFFFF_FFFF_FFFF_FFFF),
    binary80(0x7FFE, 0xFFFF_FFFF_FFFF_FFFF), // largest normal
    binary80(0xFFFE, 0x8000_0000_0000_0001),
    binary80(0x7FFF, 0x8000_0000_0000_0000), // infinity
    binary80(0xFFFF, 0x8000_0000_0000_0000),
    binary80(0x7FFF, 0xC000_0000_0000_0000), // quiet NaN
    binary80(0xFFFF, 0xC000_0000_0000_1234),
    binary80(0x7FFF, 0x8000_0000_0000_0001), // signaling NaN
    binary80(0xFFFF, 0xBFFF_FFFF_FFFF_FFFF),
    binary80(0x3FFF, 0x0000_0000_0000_0001), // unnormal
    binary80(0x7FFF, 0x0000_0000_0000_0000), // pseudo-infinity
    binary80(0x7FFF, 0x4000_0000_0000_0000), // pseudo-NaN
    binary80(0x403E, 0x8000_0000_0000_0000), // 2^63
    binary80(0xC03E, 0x8000_0000_0000_0000), // -2^63
    binary80(0x401D, 0xFFFF_FFFE_0000_0000), // 2^31 - 0.5
    binary80(0xC00D, 0xFFFF_0000_0000_0000), // -(2^15 - 0.5)
    binary80(0x43FE, 0xFFFF_FFFF_FFFF_FBFF), // rounds up to the largest binary64
    binary80(0x3C00, 0xFFFF_FFFF_FFFF_FFFF), // below the smallest normal binary64
    binary80(0x3BCD, 0x8000_0000_0000_0000), // half of the smallest binary64
    binary80(0x407F, 0x8000_0000_0000_0000), // too large for binary32
    binary80(0x3F80, 0xFFFF_FF80_0000_0000), // below the smallest normal binary32
];

const DOUBLES: [u64; 14] = [
    0,
    0x8000_0000_0000_0000,
    0x3FF0_0000_0000_0000,
    0xC009_21FB_5444_2D18,
    0x3FD5_5555_5555_5555,
    0x0000_0000_0000_0001, // denormal
    0x800F_FFFF_FFFF_FFFF,
    0x7FEF_FFFF_FFFF_FFFF,
    0x7FF0_0000_0000_0000, // infinity
    0xFFF0_0000_0000_0000,
    0x7FF8_0000_0000_0123, // quiet NaN
    0xFFF0_0000_0000_0001, // signaling NaN
    0x7FFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
];

const SINGLES: [u32; 12] = [
    0x8000_0000,
    0x3F80_0000,
    0xC049_0FDB,
    0x3EAA_AAAB,
    0x0000_0001, // denormal
    0x807F_FFFF,
    0x7F7F_FFFF,
    0x7F80_0000, // infinity
    0x7FC0_0123, // quiet NaN
    0xFF80_0001, // signaling NaN
    0x7FFF_8000,
    0x8000_FFFF,
];

/// Bytes of a memory operand for the formats of every instruction.
fn memory_operands() -> Vec<[u8; 10]> {
    let doubles = DOUBLES.iter().map(|&bits| binary80(0x4321, bits));
    let singles = SINGLES
        .iter()
        .map(|&bits| binary80(0x4321, 0x5555_5555_0000_0000 | u64::from(bits)));
    VALUES.into_iter().chain(doubles).chain(singles).collect()
}

/// Values of ST(0), ST(i) and the memory operand, and the environment.
#[derive(Clone, Copy, Debug)]
struct Inputs {
    first: [u8; 10],
    second: [u8; 10],
    memory: [u8; 10],
    control: u16,
    status: u16,
    /// Physical register that is ST(0).
    top: u8,
    /// Logical registers that are empty.
    empty: u8,
    flags: u64,
}

/// One instruction. Its last byte is a ModRM byte with a register or `[rbx]`.
struct Form<'a> {
    code: &'a [u8],
    pc: u64,
}

impl Form<'_> {
    fn modrm(&self) -> u8 {
        self.code[self.code.len() - 1]
    }

    fn has_memory(&self) -> bool {
        self.modrm() < 0xC0
    }

    fn place(&self, machine: &mut Machine, inputs: Inputs) {
        let mode = machine.mode;
        machine.reset_cpu();
        let cpu = &mut machine.cpu;
        cpu.regs.rip = self.pc;
        cpu.regs.rflags = FLAGS | inputs.flags;
        cpu.regs.rbx = mode.data() + OPERAND;
        if mode != Mode::Long {
            // An offset that differs from the linear address.
            cpu.sregs.ds.base = DS_BASE;
            cpu.regs.rbx -= DS_BASE;
        }
        let register = if self.has_memory() {
            0
        } else {
            self.modrm() & 7
        };
        cpu.fpu = fpu(inputs, register);
        machine
            .memory
            .write_slice(&inputs.memory, GuestAddress(mode.data() + OPERAND))
            .unwrap();
    }

    /// State behind the native code, with the DE flag of `expected` where
    /// processors differ.
    ///
    /// A division by zero has priority over a denormal operand (SDM Vol. 1,
    /// 4.9.2). For a denormal operand in memory, some processors then record ZE
    /// alone, and others both flags.
    fn result(&self, machine: &mut Machine, inputs: Inputs, expected: &State) -> State {
        let mut result = State::of(machine);
        let raised = expected.status & !inputs.status;
        if self.has_memory() && raised & DIVISION_BY_ZERO != 0 {
            result.status |= expected.status & DENORMAL_OPERAND;
        }
        result
    }
}

/// Everything that an x87 instruction can change.
#[derive(Debug, PartialEq)]
struct State {
    status: u16,
    control: u16,
    tags: u16,
    top: u8,
    opcode: u16,
    pointers: [u64; 2],
    stack: [[u8; 10]; 8],
    memory: Vec<u8>,
    /// RIP, RFLAGS and the registers that the code uses.
    general: [u64; 9],
}

impl State {
    fn of(machine: &mut Machine) -> Self {
        machine.cpu.materialize_flags();
        let memory = machine.data(OPERAND as usize + 16);
        let fpu = &machine.cpu.fpu;
        let regs = &machine.cpu.regs;
        Self {
            status: fpu.status_word,
            control: fpu.control_word,
            tags: fpu.tag_word,
            top: fpu.top,
            opcode: fpu.last_opcode,
            pointers: [fpu.instr_ptr, fpu.data_ptr],
            stack: fpu.st,
            memory: memory[OPERAND as usize - 4..].to_vec(),
            general: [
                regs.rip,
                regs.rflags,
                regs.rax,
                regs.rbx,
                regs.rcx,
                regs.rdx,
                regs.rsi,
                regs.rdi,
                regs.r8,
            ],
        }
    }
}

/// Run `region` without the helper. A site that needs it stops in front of its
/// instruction.
fn run_without_helper(machine: &mut Machine, region: &JitRegion) {
    let pool = &mut machine.cpu.jit_guest_regs_pool;
    let helper = std::mem::take(&mut pool.last_mut().unwrap().x87_op_fn);
    machine.cpu.jit_run_region(region);
    let pool = &mut machine.cpu.jit_guest_regs_pool;
    pool.last_mut().unwrap().x87_op_fn = helper;
}

fn compile(machine: &mut Machine, code: &[u8]) -> (u64, JitRegion) {
    let mut with_exit = code.to_vec();
    with_exit.push(0xF4); // hlt
    let pc = machine.load(&with_exit);
    if machine.mode != Mode::Long {
        machine.cpu.sregs.ds.base = DS_BASE;
    }
    let region = machine
        .cpu
        .jit_compile_region_with_options(true, true, None)
        .unwrap()
        .unwrap_or_else(|| panic!("{code:02X?}: region"));
    (pc, region)
}

/// Run `code` natively and in the interpreter with all `inputs`. The second run
/// has its operand in the TLB and no helper. Print and count the differences.
fn differences(mode: Mode, code: &[u8], inputs: &[Inputs]) -> usize {
    let mut native = Machine::new(mode);
    let mut direct = Machine::new(mode);
    let (pc, region) = compile(&mut native, code);
    assert_eq!(direct.load(code), pc);
    assert_eq!(
        region.profile.class_at(pc),
        Some(InsnClass::Native),
        "{code:02X?}: the hot path calls no helper"
    );
    let form = Form { code, pc };
    let end = pc + code.len() as u64;
    let mut completed = 0;
    let mut differences = Vec::new();
    for &inputs in inputs {
        form.place(&mut direct, inputs);
        assert!(matches!(direct.cpu.step(), Ok(None)), "{inputs:02X?}");
        let expected = State::of(&mut direct);
        let has_error = expected.status & ERROR_SUMMARY != 0;
        let needs_helper = inputs.control & EXCEPTION_MASKS != EXCEPTION_MASKS
            || expected.status & STACK_FAULT != 0
            || (code == FXAM && inputs.empty & 1 != 0);

        form.place(&mut native, inputs);
        native.cpu.jit_run_region(&region);
        let result = form.result(&mut native, inputs, &expected);
        // The interpreter runs an instruction with an unmasked exception.
        let is_pending = has_error && result.general[0] == pc;
        if !is_pending && result != expected {
            differences.push((inputs, "first run", result, expected));
            continue;
        }

        form.place(&mut native, inputs);
        run_without_helper(&mut native, &region);
        let result = form.result(&mut native, inputs, &expected);
        if result.general[0] == end {
            completed += 1;
        } else if needs_helper {
            assert_eq!(result.general[0], pc, "{code:02X?} {inputs:02X?}");
            continue;
        }
        if result != expected {
            differences.push((inputs, "without the helper", result, expected));
        }
    }
    if !differences.is_empty() {
        println!("{mode:?} {code:02X?}: {} differences", differences.len());
    }
    for (inputs, run, result, expected) in differences.iter().take(EXAMPLES) {
        println!("{run} {inputs:02X?}\nnative   {result:X?}\nexpected {expected:X?}\n");
    }
    assert!(completed * 3 >= inputs.len(), "{code:02X?}: {completed}");
    differences.len()
}

fn fpu(inputs: Inputs, register: u8) -> FpuState {
    let mut fpu = FpuState::default();
    let physical = |logical: u8| usize::from((inputs.top + logical) & 7);
    for logical in 0..8 {
        fpu.st[physical(logical)] = VALUES[2 + usize::from(logical)];
    }
    fpu.st[physical(register)] = inputs.second;
    fpu.st[physical(0)] = inputs.first;
    let mut present = 0u8;
    for logical in 0..8 {
        if inputs.empty & (1 << logical) == 0 {
            present |= 1 << physical(logical);
        }
    }
    fpu.top = inputs.top;
    fpu.restore_abridged_tag_word(present);
    fpu.control_word = inputs.control;
    fpu.status_word = inputs.status | u16::from(inputs.top) << 11;
    fpu.data_ptr = 0x1122_3344;
    fpu.instr_ptr = 0x5566_7788;
    fpu.last_opcode = 0x123;
    fpu
}

/// Inputs with the value pairs of `pairs` and a random environment. A push
/// needs an empty register, which `pushes` provides in most cases.
fn inputs(pairs: &[([u8; 10], [u8; 10])], pushes: bool, seed: u64) -> Vec<Inputs> {
    const STATUS: [u16; 6] = [0, 0x4700, 0x0200, 0x003F, 0x0120, 0x4501];
    const EMPTY: [u8; 5] = [0x7C, 0x01, 0x02, 0xA0, 0xFF];
    let mut random = Random(seed);
    let mut pick = |count: usize| (random.next() % count as u64) as usize;
    pairs
        .iter()
        .map(|&(first, other)| {
            let is_masked = pick(4) != 0;
            let empty = match pick(6) {
                0 => EMPTY[pick(EMPTY.len())],
                _ => 0,
            };
            let is_full = pushes && pick(8) == 0;
            Inputs {
                first,
                second: other,
                memory: other,
                control: CONTROLS[pick(if is_masked { 12 } else { CONTROLS.len() })],
                status: STATUS[pick(STATUS.len())],
                top: pick(8) as u8,
                empty: if pushes && !is_full {
                    empty | 0x80
                } else {
                    empty
                },
                flags: if pick(2) == 0 { 0 } else { STATUS_FLAGS },
            }
        })
        .collect()
}

/// Every `stride`-th pair of a register value and one of `others`.
fn pairs(others: &[[u8; 10]], stride: usize) -> Vec<([u8; 10], [u8; 10])> {
    let all = VALUES
        .iter()
        .flat_map(|&first| others.iter().map(move |&other| (first, other)));
    all.step_by(stride).collect()
}

/// Opcode and second byte of each instruction with the operand ST(i).
const WITH_REGISTER: [(u8, u8); 35] = [
    (0xD8, 0xC0), // fadd
    (0xD8, 0xC8), // fmul
    (0xD8, 0xD0), // fcom
    (0xD8, 0xD8), // fcomp
    (0xD8, 0xE0), // fsub
    (0xD8, 0xE8), // fsubr
    (0xD8, 0xF0), // fdiv
    (0xD8, 0xF8), // fdivr
    (0xD9, 0xC0), // fld
    (0xD9, 0xC8), // fxch
    (0xDA, 0xC0), // fcmovb
    (0xDA, 0xC8), // fcmove
    (0xDA, 0xD0), // fcmovbe
    (0xDA, 0xD8), // fcmovu
    (0xDB, 0xC0), // fcmovnb
    (0xDB, 0xC8), // fcmovne
    (0xDB, 0xD0), // fcmovnbe
    (0xDB, 0xD8), // fcmovnu
    (0xDB, 0xE8), // fucomi
    (0xDB, 0xF0), // fcomi
    (0xDC, 0xC0), // fadd
    (0xDC, 0xC8), // fmul
    (0xDC, 0xE0), // fsubr
    (0xDC, 0xE8), // fsub
    (0xDC, 0xF0), // fdivr
    (0xDC, 0xF8), // fdiv
    (0xDD, 0xE0), // fucom
    (0xDD, 0xE8), // fucomp
    (0xDE, 0xC0), // faddp
    (0xDE, 0xC8), // fmulp
    (0xDE, 0xE0), // fsubrp
    (0xDE, 0xE8), // fsubp
    (0xDE, 0xF0), // fdivrp
    (0xDE, 0xF8), // fdivp
    (0xDF, 0xE8), // fucomip
];

/// It examines an empty register without a stack fault.
const FXAM: [u8; 2] = [0xD9, 0xE5];

/// Instructions with implied operands.
const WITHOUT_OPERAND: [[u8; 2]; 14] = [
    [0xDF, 0xF1], // fcomip st, st(1)
    [0xDE, 0xD9], // fcompp
    [0xDA, 0xE9], // fucompp
    [0xD9, 0xE4], // ftst
    FXAM,
    [0xD9, 0xE8], // fld1
    [0xD9, 0xE9], // fldl2t
    [0xD9, 0xEA], // fldl2e
    [0xD9, 0xEB], // fldpi
    [0xD9, 0xEC], // fldlg2
    [0xD9, 0xED], // fldln2
    [0xD9, 0xEE], // fldz
    [0xD9, 0xFA], // fsqrt
    [0xD9, 0xFC], // frndint
];

/// Opcode and digit of each instruction with a memory operand.
fn with_memory() -> Vec<(u8, u8)> {
    let mut forms = Vec::new();
    for opcode in [0xD8, 0xDA, 0xDC, 0xDE] {
        forms.extend((0..8).map(|digit| (opcode, digit)));
    }
    forms.extend([(0xD9, 0), (0xD9, 2), (0xD9, 3)]);
    forms.extend([0, 1, 2, 3, 5, 7].map(|digit| (0xDB, digit)));
    forms.extend([0, 1, 2, 3].map(|digit| (0xDD, digit)));
    forms.extend([0, 1, 2, 3, 5, 7].map(|digit| (0xDF, digit)));
    forms
}

fn is_push(opcode: u8, digit: u8) -> bool {
    match opcode {
        0xD9 | 0xDD => digit == 0,
        0xDB | 0xDF => matches!(digit, 0 | 5),
        _ => false,
    }
}

#[test]
fn register_forms_match_the_interpreter() {
    let mut count = 0;
    for (opcode, second_byte) in WITH_REGISTER {
        for (register, stride) in [(1, 1), (0, 23), (5, 7)] {
            let code = [opcode, second_byte + register];
            let pushes = (opcode, second_byte) == (0xD9, 0xC0);
            let inputs = inputs(&pairs(&VALUES, stride), pushes, u64::from(second_byte));
            count += differences(Mode::Long, &code, &inputs);
        }
    }
    for code in WITHOUT_OPERAND {
        let pushes = code[0] == 0xD9 && (0xE8..0xF0).contains(&code[1]);
        let inputs = inputs(&pairs(&VALUES, 1), pushes, u64::from(code[1]));
        count += differences(Mode::Long, &code, &inputs);
    }
    assert_eq!(count, 0);
}

#[test]
fn memory_forms_match_the_interpreter() {
    let mut count = 0;
    for (opcode, digit) in with_memory() {
        let code = [opcode, digit << 3 | 3]; // [rbx]
        let seed = u64::from(opcode) << 8 | u64::from(digit);
        let inputs = inputs(&pairs(&memory_operands(), 1), is_push(opcode, digit), seed);
        count += differences(Mode::Long, &code, &inputs);
    }
    assert_eq!(count, 0);
}

/// `FLDCW`, `FNSTCW` and `FNSTSW` with every combination of a set flag and an
/// unmasked exception. Only an exception that `FLDCW` unmasks needs the helper.
#[test]
fn control_and_status_words_match_the_interpreter() {
    const LOAD: u8 = 0x2B; // fldcw [rbx]
    let words = |mode, second_byte, opcode| {
        let code = [opcode, second_byte];
        let mut native = Machine::new(mode);
        let mut direct = Machine::new(mode);
        let (pc, region) = compile(&mut native, &code);
        assert_eq!(direct.load(&code), pc);
        assert_eq!(region.profile.class_at(pc), Some(InsnClass::Native));
        let form = Form { code: &code, pc };
        let masks = (0..6).map(|flag| 0x037F & !(1 << flag));
        for control in masks.chain([0x037F, 0x0C7F, 0x0340]) {
            for flag in [0, 1, 2, 4, 8, 16, 32, 0x3F] {
                let inputs = Inputs {
                    memory: binary80(0, control.into()),
                    status: 0x4500 | flag,
                    ..PLAIN
                };
                form.place(&mut direct, inputs);
                assert!(matches!(direct.cpu.step(), Ok(None)));
                let expected = State::of(&mut direct);
                let is_pending = flag & !control & EXCEPTION_MASKS != 0;
                let is_unmasked = second_byte == LOAD && is_pending;
                assert_eq!(expected.status & ERROR_SUMMARY != 0, is_unmasked);
                for has_helper in [true, false] {
                    form.place(&mut native, inputs);
                    if has_helper {
                        native.cpu.jit_run_region(&region);
                    } else {
                        run_without_helper(&mut native, &region);
                    }
                    let what = format!("{mode:?} {code:02X?} {control:X} {flag:X} {has_helper}");
                    let result = State::of(&mut native);
                    if is_unmasked {
                        assert_eq!(result.general[0], pc, "{what}");
                        assert_eq!(result.status, inputs.status | 3 << 11, "{what}");
                    } else {
                        assert_eq!(result, expected, "{what}");
                    }
                }
            }
        }
    };
    for mode in [Mode::Long, Mode::Protected32] {
        words(mode, LOAD, 0xD9);
        words(mode, 0x3B, 0xD9); // fnstcw [rbx]
        words(mode, 0x3B, 0xDD); // fnstsw [rbx]
    }
}

/// The next waiting instruction delivers an exception that `FLDCW` unmasks.
#[test]
fn an_unmasked_flag_is_pending_behind_fldcw() {
    // fldcw [rbx]; fnstsw ax; fld1
    let code = [0xD9, 0x2B, 0xDF, 0xE0, 0xD9, 0xE8];
    let inputs = Inputs {
        memory: binary80(0, 0x037B),
        status: 0x0004, // division by zero
        ..PLAIN
    };
    let mut machine = Machine::new(Mode::Long);
    let (pc, _) = compile(&mut machine, &code);
    let form = Form { code: &code, pc };
    form.place(&mut machine, inputs);
    machine.cpu.sregs.cr0 |= 1 << 5; // NE
    for next in [pc + 2, pc + 4] {
        assert!(matches!(machine.cpu.step(), Ok(None)));
        assert_eq!(machine.cpu.regs.rip, next);
    }
    assert_eq!(machine.cpu.regs.rax & 0xFFFF, 0x8084 | 3 << 11);
    // The machine has no handler for the #MF.
    let _ = machine.cpu.step();
    assert_eq!(machine.cpu.fpu.st[2], fpu(inputs, 1).st[2]);
    assert_ne!(machine.cpu.regs.rip, pc + 6);
}

#[test]
fn protected_mode_forms_match_the_interpreter() {
    let mut count = 0;
    for (opcode, digit) in with_memory() {
        let code = [opcode, digit << 3 | 3]; // [ebx]
        let inputs = inputs(&pairs(&memory_operands(), 29), is_push(opcode, digit), 1);
        count += differences(Mode::Protected32, &code, &inputs);
    }
    for (opcode, second_byte) in WITH_REGISTER {
        let pushes = (opcode, second_byte) == (0xD9, 0xC0);
        let inputs = inputs(&pairs(&VALUES, 13), pushes, 2);
        count += differences(Mode::Protected32, &[opcode, second_byte + 1], &inputs);
    }
    assert_eq!(count, 0);
}

/// 1 in ST(0), -1.5 in ST(1), and an empty register for a push.
const PLAIN: Inputs = Inputs {
    first: VALUES[2],
    second: VALUES[3],
    memory: binary80(0, 0x3FF8_0000_0000_0000), // binary64 1.5
    control: 0x037F,
    status: 0,
    top: 3,
    empty: 0x80,
    flags: STATUS_FLAGS,
};

/// Iterations of a loop.
const PLAIN_COUNT: u64 = 40;

/// Run a program that ends behind its last byte in both engines. `class` is that
/// of the instructions at `offsets`.
fn assert_program_matches(code: &[u8], offsets: &[u64], class: InsnClass) {
    let mut native = Machine::new(Mode::Long);
    let mut direct = Machine::new(Mode::Long);
    let (pc, region) = compile(&mut native, code);
    assert_eq!(direct.load(code), pc);
    let form = Form { code, pc };
    let end = pc + code.len() as u64;
    for offset in offsets {
        let found = region.profile.class_at(pc + offset);
        assert_eq!(found, Some(class), "offset {offset}");
    }

    for _ in 0..2 {
        for machine in [&mut native, &mut direct] {
            form.place(machine, PLAIN);
            machine.cpu.regs.rcx = PLAIN_COUNT;
        }
        // A region may return to its start.
        for _ in 0..PLAIN_COUNT {
            if native.cpu.regs.rip == pc {
                native.cpu.jit_run_region(&region);
            }
        }
        while direct.cpu.regs.rip != end {
            assert!(matches!(direct.cpu.step(), Ok(None)));
        }
        assert_eq!(State::of(&mut native), State::of(&mut direct));
    }
}

#[test]
fn a_loop_with_x87_instructions_matches_the_interpreter() {
    let code = [
        0xDD, 0x03, // fld qword [rbx]
        0xD8, 0xC8, // fmul st, st(0)
        0xDC, 0x03, // fadd qword [rbx]
        0xD9, 0xFA, // fsqrt
        0xD9, 0xC9, // fxch st(1)
        0xDE, 0xC1, // faddp st(1), st
        0xDD, 0x13, // fst qword [rbx]
        0xDB, 0xF1, // fcomi st, st(1)
        0x19, 0xC0, // sbb eax, eax
        0xFF, 0xC9, // dec ecx
        0x75, 0xEA, // jne to the start
    ];
    assert_program_matches(&code, &[0, 2, 4, 6, 8, 10, 12, 14], InsnClass::Native);
}

/// C1 is set behind a result that was rounded up. The conversion of an integer
/// is exact.
#[test]
fn an_integer_load_clears_the_rounding_direction() {
    let inputs = Inputs {
        first: binary80(0x3FFF, 0x8000_0000_0000_0001),
        control: 0x0B7F, // rounds up
        ..PLAIN
    };
    for load in [[0xDF, 0x03], [0xDB, 0x03], [0xDF, 0x2B]] {
        let code = [0xD9, 0x13, load[0], load[1]]; // fst dword [rbx]; fild
        let mut native = Machine::new(Mode::Long);
        let mut direct = Machine::new(Mode::Long);
        let (pc, region) = compile(&mut native, &code);
        assert_eq!(direct.load(&code), pc);
        let form = Form { code: &code, pc };
        form.place(&mut direct, inputs);
        assert!(matches!(direct.cpu.step(), Ok(None)));
        assert_ne!(direct.cpu.fpu.status_word & 0x0200, 0);
        assert!(matches!(direct.cpu.step(), Ok(None)));
        assert_eq!(direct.cpu.fpu.status_word & 0x0200, 0);

        let expected = State::of(&mut direct);

        // The second run finds its operand in the TLB.
        form.place(&mut native, inputs);
        native.cpu.jit_run_region(&region);
        assert_eq!(State::of(&mut native), expected, "{load:02X?}");
        form.place(&mut native, inputs);
        run_without_helper(&mut native, &region);
        assert_eq!(State::of(&mut native), expected, "{load:02X?}");
    }
}

/// The MMX registers of such a region are in the FPU of the host.
#[test]
fn x87_instructions_next_to_mmx_instructions_call_the_helper() {
    let code = [
        0x0F, 0xFC, 0xC1, // paddb mm0, mm1
        0x0F, 0x77, // emms
        0xDD, 0x03, // fld qword [rbx]
        0xDC, 0x03, // fadd qword [rbx]
        0xDD, 0x1B, // fstp qword [rbx]
    ];
    assert_program_matches(&code, &[5, 7, 9], InsnClass::Helper);
}

/// MMX registers in the FPU of the host do not outlive their region.
#[test]
fn an_x87_region_runs_after_an_mmx_region() {
    let mut machine = Machine::new(Mode::Long);
    let (_, mmx) = compile(&mut machine, &[0x0F, 0xFC, 0xC1]); // paddb mm0, mm1
    let (pc, x87) = compile(&mut machine, &[0xDD, 0x03]); // fld qword [rbx]
    let form = Form {
        code: &[0xDD, 0x03],
        pc,
    };
    for _ in 0..2 {
        machine.cpu.regs.rip = pc - 0x40;
        machine.cpu.jit_run_region(&mmx);
        form.place(&mut machine, PLAIN);
        machine.cpu.jit_run_region(&x87);
        assert_eq!(machine.cpu.regs.rip, pc + 2);
        assert_eq!(machine.cpu.fpu.st[2], binary80(0x3FFF, 3 << 62)); // 1.5
    }
}

#[test]
fn an_unavailable_fpu_and_a_pending_exception_stop_in_front_of_the_instruction() {
    let pending = Inputs {
        control: 0x037E,
        status: 0x8081,
        ..PLAIN
    };
    for code in [[0xDD, 0x03], [0xD8, 0xC1], [0xD9, 0xE8], [0xD9, 0xC9]] {
        let mut machine = Machine::new(Mode::Long);
        let (pc, region) = compile(&mut machine, &code);
        let form = Form { code: &code, pc };
        // The first run fills the TLB.
        for (inputs, cr0, stop) in [
            (PLAIN, 0, pc + 2),
            (PLAIN, 1 << 2, pc),
            (PLAIN, 1 << 3, pc),
            (pending, 0, pc),
        ] {
            form.place(&mut machine, inputs);
            machine.cpu.sregs.cr0 |= cr0;
            let before = State::of(&mut machine);
            machine.cpu.jit_run_region(&region);
            let what = format!("{code:02X?} {cr0:X} {:X}", inputs.status);
            assert_eq!(machine.cpu.regs.rip, stop, "{what}");
            if stop == pc {
                assert_eq!(State::of(&mut machine), before, "{what}");
            }
        }
    }
}

/// The helper has the decision about a store to a page with code, although the
/// page is in the TLB.
#[test]
fn an_x87_store_to_a_code_page_stops_in_front_of_the_instruction() {
    let code = [0xDD, 0x13]; // fst qword [rbx]
    let mut machine = Machine::new(Mode::Long);
    let (pc, region) = compile(&mut machine, &code);
    let form = Form { code: &code, pc };
    for _ in 0..2 {
        form.place(&mut machine, PLAIN);
        machine.cpu.jit_run_region(&region);
        assert_eq!(machine.cpu.regs.rip, pc + 2);
    }

    // Execute a NOP in the page of the operand.
    let target = Mode::Long.data() + 0x800;
    machine
        .memory
        .write_slice(&[0x90], GuestAddress(target))
        .unwrap();
    machine.cpu.regs.rip = target;
    machine.cpu.step().unwrap();

    form.place(&mut machine, PLAIN);
    machine.cpu.jit_run_region(&region);
    assert_eq!(machine.cpu.regs.rip, pc);
}
