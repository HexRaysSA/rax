//! Adjacent loads and stores that share one probe of the inline TLB.

use super::compact::{Form, at, count, counted, gpr, load, lower};
use super::*;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{MemWidth, SignExtend};

#[derive(Clone, Copy, Debug)]
enum Source {
    Register(u8),
    Immediate(i64),
}

impl Source {
    fn operand(self) -> VReg {
        match self {
            Self::Register(register) => gpr(register),
            Self::Immediate(value) => VReg::Imm(value),
        }
    }
}

/// One instruction. The base register of the moves belongs to the [`Program`].
#[derive(Clone, Copy, Debug)]
enum Step {
    Push(Source),
    Pop(u8),
    Load(u8, i64, MemWidth),
    Store(i64, Source, MemWidth),
    /// MOV of 1 to a register.
    Set(u8),
}

#[derive(Clone, Debug)]
struct Program {
    /// Base register of the moves, and RSP if there is a PUSH or POP.
    base: u8,
    /// Addresses wrap at 32 bits, and PUSH and POP move 4 bytes.
    is_narrow: bool,
    steps: Vec<Step>,
}

const RSP: u8 = 4;

impl Program {
    /// `steps` and an instruction that counts them. A block in front of an exit
    /// cannot leave its count to it, and has a probe of its own. The others
    /// behind it use the state, so that lending registers has a gain.
    fn new(base: u8, steps: &[Step]) -> Self {
        let end = [Step::Set(11), Step::Set(31), Step::Set(31), Step::Set(31)];
        Self {
            base,
            is_narrow: false,
            steps: [steps, &end].concat(),
        }
    }

    fn narrow(self) -> Self {
        Self {
            is_narrow: true,
            ..self
        }
    }

    fn stack_width(&self) -> MemWidth {
        if self.is_narrow {
            MemWidth::B4
        } else {
            MemWidth::B8
        }
    }

    fn address(&self, address: Address) -> Address {
        if self.is_narrow {
            Address::X86Addr32(Box::new(address))
        } else {
            address
        }
    }

    /// Operations of an instruction, as the lifter emits them.
    fn operations(&self, step: Step) -> Vec<OpKind> {
        let width = self.stack_width();
        let stack = || self.address(Address::Direct(gpr(RSP)));
        let amount = SrcOperand::Imm(i64::from(width.bytes()));
        let stack_width = width.to_op_width().expect("a scalar width");
        let (dst, src1, flags) = (gpr(RSP), gpr(RSP), FlagUpdate::None);
        match step {
            Step::Push(source) => vec![
                OpKind::Sub {
                    dst,
                    src1,
                    src2: amount,
                    width: stack_width,
                    flags,
                },
                OpKind::Store {
                    src: source.operand(),
                    addr: stack(),
                    width,
                },
            ],
            Step::Pop(register) => vec![
                load(register, stack(), width, SignExtend::Zero),
                OpKind::Add {
                    dst,
                    src1,
                    src2: amount,
                    width: stack_width,
                    flags,
                },
            ],
            Step::Load(register, offset, width) => {
                let addr = self.address(at(self.base, offset));
                vec![load(register, addr, width, SignExtend::Zero)]
            }
            Step::Store(offset, source, width) => vec![OpKind::Store {
                src: source.operand(),
                addr: self.address(at(self.base, offset)),
                width,
            }],
            Step::Set(register) => vec![OpKind::Mov {
                dst: gpr(register),
                src: SrcOperand::Imm(1),
                width: OpWidth::W64,
            }],
        }
    }

    fn function(&self, backedge: Option<(usize, usize)>) -> SmirFunction {
        let operations: Vec<_> = self
            .steps
            .iter()
            .map(|&step| self.operations(step))
            .collect();
        counted(&operations, backedge)
    }
}

/// `push rax; push rsi; push rdi`, which starts each probe outside the shared
/// sequences.
const FRAME: [u8; 3] = [0x50, 0x56, 0x57];

#[test]
fn a_run_ends_where_one_probe_cannot_cover_it() {
    use MemWidth::{B1, B4, B8};
    use Source::Register;
    let probes = |program: &Program, backedge| {
        let (code, _) = lower(Form::Shared, &program.function(backedge));
        count(&code, &FRAME)
    };
    let pops = Program::new(RSP, &[Step::Pop(3), Step::Pop(5), Step::Pop(12)]);
    assert_eq!(probes(&pops, None), 1);
    assert_eq!(probes(&pops.clone().narrow(), None), 1);
    let pushes = Program::new(RSP, &[Step::Push(Register(3)); 4]);
    assert_eq!(probes(&pushes, None), 1);
    // The instruction behind them jumps to the third one. The second one does
    // not know how often that happens, and counts itself.
    assert_eq!(probes(&pushes, Some((4, 2))), 3);

    let cases = [
        // 64 bytes, and one more.
        (vec![Step::Load(1, 0, B8), Step::Load(2, 56, B8)], 1),
        (vec![Step::Load(1, 0, B8), Step::Load(2, 57, B8)], 2),
        (
            vec![Step::Load(1, 0, B4), Step::Store(-60, Register(2), B4)],
            1,
        ),
        // The base register changes.
        (vec![Step::Load(3, 0, B8), Step::Load(2, 8, B8)], 2),
        (
            vec![
                Step::Load(1, 0, B8),
                Step::Load(3, 8, B8),
                Step::Load(2, 8, B8),
                Step::Load(6, 16, B8),
            ],
            2,
        ),
        // A register keeps the rest of its value behind a byte.
        (vec![Step::Load(1, 0, B1), Step::Load(2, 8, B1)], 2),
    ];
    for (steps, expected) in cases {
        let program = Program::new(3, &steps);
        assert_eq!(probes(&program, None), expected, "{program:?}");
    }

    // The stored RSP is the one that the PUSH in front of it has changed.
    let steps = [Step::Push(Register(1)), Step::Store(-8, Register(4), B8)];
    assert_eq!(probes(&Program::new(RSP, &steps), None), 2);
}

/// Code of a region that lends registers to its probes, and its entry. A region
/// that names too many of them lends fewer than four.
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
fn lower_lent(function: &SmirFunction) -> Option<(Vec<u8>, usize)> {
    use crate::SmirLowerer;

    let mut lowerer = X86_64Lowerer::new();
    lowerer.set_mem_helpers(true);
    lowerer.set_jit_fault_deopt_guards(true);
    lowerer.set_borrowed_registers(true);
    lowerer.set_shared_pages(false);
    let exit = function.blocks.last().expect("an exit block");
    lowerer.set_native_exits([(exit.id, exit.guest_pc)].into_iter().collect());
    let result = lowerer.lower_function(function).expect("lowered code");
    assert!(result.relocations.is_empty());
    let code = lowerer.finalize().expect("finalize");
    (lowerer.borrowed_registers() == 4).then_some((code, result.entry_offset))
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
#[test]
fn a_run_saves_no_register_if_the_region_lends_them() {
    /// `jne rel32`, which leaves the probe for its slow path.
    const MISS: [u8; 2] = [0x0F, 0x85];
    let push = Step::Push(Source::Register(3));
    for steps in [
        vec![push, Step::Set(1), Step::Pop(5)],
        vec![push, push, push],
        vec![Step::Pop(0), Step::Pop(5), Step::Pop(6)],
    ] {
        let function = Program::new(RSP, &steps).function(None);
        let saves = |(code, entry): (Vec<u8>, usize)| {
            let probe = &code[entry..];
            let find = |bytes: &[u8]| probe.windows(bytes.len()).position(|found| found == bytes);
            let miss = find(&MISS).expect("a probe");
            find(&FRAME).is_some_and(|frame| frame < miss)
        };
        assert!(saves(lower(Form::Shared, &function)), "{steps:?}");
        let lent = lower_lent(&function).expect("lent registers");
        assert!(!saves(lent), "{steps:?}");
    }
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod native {
    use super::super::compact::PC;
    use super::super::compact::native::{BASE, Memory, STATUS, state};
    use super::*;
    use crate::admission::ExecMem;

    /// Registers and memory that the instructions work on, one by one.
    struct Model {
        gpr: [u64; 32],
        memory: Memory,
        /// Instructions that have completed.
        completed: u64,
    }

    impl Model {
        /// The table has the first two pages, and a helper performs all other
        /// accesses.
        fn accepts(&mut self, address: u64, size: usize) -> bool {
            let in_page = (address as usize & 0xFFF) + size <= 0x1000;
            if in_page && address < BASE + 0x2000 {
                return true;
            }
            self.memory.accesses += 1;
            self.memory.accesses != self.memory.refused
        }

        fn value(&self, source: Source) -> u64 {
            match source {
                Source::Register(register) => self.gpr[usize::from(register)],
                Source::Immediate(value) => value as u64,
            }
        }

        /// Execute `step`, or return false without a change.
        fn execute(&mut self, program: &Program, step: Step) -> bool {
            let mask = if program.is_narrow {
                u64::from(u32::MAX)
            } else {
                u64::MAX
            };
            let stack_size = program.stack_width().bytes() as usize;
            let rsp = usize::from(RSP);
            let at = |base: u8, offset: i64, gpr: &[u64; 32]| {
                gpr[usize::from(base)].wrapping_add(offset as u64) & mask
            };
            match step {
                Step::Push(source) => {
                    let address = at(RSP, -(stack_size as i64), &self.gpr);
                    let value = self.value(source);
                    if !self.accepts(address, stack_size) {
                        return false;
                    }
                    self.memory.write(address, value, stack_size);
                    self.gpr[rsp] = address;
                }
                Step::Pop(register) => {
                    let address = at(RSP, 0, &self.gpr);
                    if !self.accepts(address, stack_size) {
                        return false;
                    }
                    self.gpr[usize::from(register)] = self.memory.read(address, stack_size);
                    self.gpr[rsp] = at(RSP, stack_size as i64, &self.gpr);
                }
                Step::Load(register, offset, width) => {
                    let (address, size) = (at(program.base, offset, &self.gpr), width.bytes());
                    if !self.accepts(address, size as usize) {
                        return false;
                    }
                    self.gpr[usize::from(register)] = self.memory.read(address, size as usize);
                }
                Step::Set(register) => self.gpr[usize::from(register)] = 1,
                Step::Store(offset, source, width) => {
                    let (address, size) = (at(program.base, offset, &self.gpr), width.bytes());
                    let value = self.value(source);
                    if !self.accepts(address, size as usize) {
                        return false;
                    }
                    self.memory.write(address, value, size as usize);
                }
            }
            self.completed += 1;
            true
        }
    }

    fn check(program: &Program, form: &str, exec: &ExecMem, entry: usize, base: u64) {
        // The first run refuses nothing and counts the calls of the helpers.
        let mut calls = 0;
        let mut refused = 0;
        while refused <= calls {
            let context = format!("{form} base={base:#x} refused={refused} {program:?}");
            let mut memory = Memory::new();
            memory.refused = refused;
            let table = memory.table();
            let mut state = state();
            if program.is_narrow && program.base == RSP {
                state.gpr = state.gpr.map(|value| u64::from(value as u32));
            }
            state.gpr[usize::from(program.base)] = if program.is_narrow && program.base != RSP {
                base | 0xABCD_0000_0000_0000
            } else {
                base
            };
            state.jit_read_tlb = table.as_ptr() as u64;
            state.jit_write_tlb = table.as_ptr() as u64;
            state.ctx = (&mut memory as *mut Memory) as u64;

            let mut model = Model {
                gpr: state.gpr,
                memory: Memory::new(),
                completed: 0,
            };
            model.memory.refused = refused;
            for &step in &program.steps {
                if !model.execute(program, step) {
                    break;
                }
            }

            exec.run(entry, &mut state);
            assert_eq!(state.gpr, model.gpr, "{context}");
            assert!(memory.bytes == model.memory.bytes, "{context}: memory");
            assert_eq!(state.retired_count, model.completed, "{context}");
            assert_eq!(state.exit_pc, PC + model.completed, "{context}");
            assert_eq!(state.rflags & STATUS, STATUS, "{context}");
            assert_eq!(memory.accesses, model.memory.accesses, "{context}");
            calls = calls.max(memory.accesses);
            refused += 1;
        }
    }

    /// Execute the program with its first and last byte at different distances
    /// from the ends of the pages.
    fn check_all(program: &Program, lowest: i64) {
        let mut function = program.function(None);
        function.attrs.x86_mode32 = program.is_narrow && program.base == RSP;
        let mut forms = vec![
            ("shared", lower(Form::Shared, &function), program.clone()),
            ("compact", lower(Form::Compact, &function), program.clone()),
        ];
        let lent = lower_lent(&function).expect("lent registers");
        forms.push(("lent", lent, program.clone()));
        // R14, R15 and R13 are for the probes here, and R12 has the state pointer.
        // The last two have their own encodings as a base register. A program that
        // names one of the four leaves too few registers.
        let mut other = program.clone();
        other.steps.extend([8, 9, 10].map(Step::Set));
        let mut function = other.function(None);
        function.attrs.x86_mode32 = other.is_narrow && other.base == RSP;
        if let Some(lent) = lower_lent(&function) {
            forms.push(("other lent", lent, other));
        }
        for (form, (code, entry), program) in &forms {
            let exec = ExecMem::new(code).expect("executable memory");
            let boundaries = [BASE + 0x1000, BASE + 0x2000];
            let starts = boundaries
                .into_iter()
                .flat_map(|boundary| (0..=68).step_by(4).map(move |below| boundary - below))
                .chain([BASE + 0x123, BASE + 0x2345]);
            for start in starts {
                let base = start.wrapping_sub(lowest as u64);
                check(program, form, &exec, *entry, base);
            }
        }
    }

    #[test]
    fn a_run_has_the_effect_of_its_instructions() {
        use MemWidth::{B4, B8};
        use Source::{Immediate, Register};
        let pushes = [3, 5, 12, 0, 6, 7, 16].map(|register| Step::Push(Register(register)));
        let pops = [7, 6, 0, 5, 12, 3, 16, 1].map(Step::Pop);
        let programs = [
            (Program::new(RSP, &pushes), -56),
            (Program::new(RSP, &pushes).narrow(), -28),
            (Program::new(RSP, &pops), 0),
            (Program::new(RSP, &pops).narrow(), 0),
            // Each PUSH and POP is a run of its own in a region that lends
            // registers, and none in another one.
            (
                Program::new(
                    RSP,
                    &[
                        Step::Push(Register(5)),
                        Step::Set(1),
                        Step::Push(Immediate(-3)),
                        Step::Set(2),
                        Step::Pop(5),
                        Step::Set(6),
                        Step::Pop(17),
                    ],
                ),
                -16,
            ),
            (
                Program::new(
                    RSP,
                    &[
                        Step::Push(Immediate(-5)),
                        Step::Push(Immediate(0x1234_5678_9ABC)),
                        Step::Pop(0),
                        Step::Push(Register(5)),
                        Step::Pop(2),
                        Step::Pop(5),
                    ],
                ),
                -16,
            ),
            // Moves relative to RSP between PUSH and POP.
            (
                Program::new(
                    RSP,
                    &[
                        Step::Store(-8, Register(1), B8),
                        Step::Push(Register(2)),
                        Step::Load(0, 8, B4),
                        Step::Pop(6),
                        Step::Store(0, Immediate(7), B8),
                    ],
                ),
                -8,
            ),
            // A register of the run is loaded and stored again.
            (
                Program::new(
                    3,
                    &[
                        Step::Store(0, Register(0), B8),
                        Step::Load(0, 4, B4),
                        Step::Store(12, Register(0), B8),
                        Step::Store(20, Immediate(-1), B4),
                        Step::Load(9, 16, B4),
                        Step::Load(3, 0, B8),
                    ],
                ),
                0,
            ),
            // The base is in the state, or in the frame of the probe.
            (
                Program::new(5, &[Step::Load(1, -16, B8), Step::Load(5, -8, B8)]),
                -16,
            ),
            (
                Program::new(0, &[Step::Load(1, 0, B8), Step::Load(0, 8, B4)]),
                0,
            ),
            (
                Program::new(
                    17,
                    &[Step::Load(18, 8, B8), Step::Store(0, Register(18), B8)],
                ),
                0,
            ),
            // The upper half of the base has no effect.
            (
                Program::new(3, &[Step::Load(1, 8, B4), Step::Store(-8, Register(1), B8)]).narrow(),
                -8,
            ),
        ];
        for (program, lowest) in &programs {
            check_all(program, *lowest);
        }
    }
}
