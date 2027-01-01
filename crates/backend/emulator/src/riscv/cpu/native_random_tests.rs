//! Random machine programs with devices, timer and software interrupts, both
//! privileged modes and self-modifying code, compared with the interpreter. One
//! or two harts take turns and share their data. Their owner runs them with exact
//! budgets and in batches that end in front of observed addresses.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use rax_contracts::{RetirementStop, StopRanges, VCpu, VcpuExit};
use rax_core::timing::{ClockMode, TimingContext};
use rax_isa_riscv::cpu::Priv;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::RiscVVcpu;
use super::native_machine_tests::{
    ALIAS, HANDLER, MCOUNTEREN, MTVEC, PAGE_TABLE, PROGRAM, RAM, RAM_LEN, SATP, TIME, hart, machine,
};
use crate::riscv::platform::{BASE as CLINT, Platform, UART_BASE};
use crate::riscv::test_asm::{
    EBREAK, ECALL, FENCE, MRET, WFI, add, addi, amoadd_w, amoswap_w, andi, bge, blt, bne, csrr,
    csrrw, csrw, jalr, jump, ld, lr_w, lw, sc_w, sd, sfence_vma, sub, sw, write_words,
};

const SEED: u64 = 0xa_000a;
const PROGRAMS: u64 = 60;
const CALLS: u64 = 60;

const DATA: u64 = RAM + 0x8000;
const FENCE_I: u32 = 0x0000_100f;
const ILLEGAL: u32 = 0;

const MSTATUS: u32 = 0x300;
const MIE: u16 = 0x304;
const MEPC: u32 = 0x341;
const MCAUSE: u32 = 0x342;
const FFLAGS: u32 = 0x001;
const FRM: u32 = 0x002;
const FCSR: u32 = 0x003;
const CYCLE: u32 = 0xc00;
const INSTRET: u32 = 0xc02;
const MTIE_AND_MSIE: u64 = 1 << 7 | 1 << 3;
const MPP_SUPERVISOR: u64 = 1 << 11;
const MIE_BIT: u64 = 1 << 3;

// Registers with a fixed role. x5 to x8 are scratch registers, x9 counts loops
// and the handler uses x30 and x31.
const POINTER: u32 = 10;
const TIMER: u32 = 11;
const COMPARE: u32 = 12;
const SOFTWARE: u32 = 13;
const UART: u32 = 14;
const PATCH_POINTER: u32 = 15;
const PATCH: u32 = 16;
const PERIOD: u32 = 17;
const ONE: u32 = 18;
const TARGET: u32 = 19;
const MODE: u32 = 20;
const INTERRUPTS: u32 = 21;
const FUNCTION: u32 = 22;
const PEER: u32 = 23;
const MOVING: u32 = 24;
const COUNT: u32 = 25;
const TABLE: u32 = 26;

struct Random(u64);

impl Random {
    fn below(&mut self, bound: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) % bound
    }

    fn pick<T: Copy>(&mut self, choices: &[T]) -> T {
        choices[self.below(choices.len() as u64) as usize]
    }
}

/// Acknowledges interrupts, skips instructions that trapped and returns from
/// calls in the mode that `x20` selects.
fn handler() -> Vec<u32> {
    vec![
        csrr(31, MCAUSE),
        bge(31, 0, 40),
        andi(30, 31, 7),
        addi(30, 30, -7),
        bne(30, 0, 20),
        ld(30, TIMER, 0),
        add(30, 30, PERIOD),
        sd(30, COMPARE),
        MRET,
        sw(0, SOFTWARE),
        MRET,
        // Exceptions, from index 11
        csrr(30, MEPC),
        addi(30, 30, 4),
        csrw(MEPC, 30),
        addi(31, 31, -9),
        bne(31, 0, 8),
        csrw(MSTATUS, MODE),
        MRET,
    ]
}

/// A loop that moves a pointer through the data and, half of the time, between
/// an LR and an SC.
fn pointer_loop(random: &mut Random) -> Vec<u32> {
    let value = 5 + random.below(4) as u32;
    let float = 1 + random.below(3) as u32;
    let mut words = Vec::new();
    let is_reserved = random.below(2) == 0;
    if is_reserved {
        words.push(lr_w(value, POINTER));
    }
    words.push(addi(MOVING, POINTER, 8 * random.below(9) as i32 - 32));
    words.push(addi(COUNT, 0, 1 + random.below(40) as i32));
    let head = words.len();
    for _ in 0..1 + random.below(3) {
        let operation = float_operation(random);
        words.push(random.pick(&[
            ld(value, MOVING, 0),
            lw(value, MOVING, 4),
            sw(value, MOVING),
            sd(COUNT, MOVING),
            fld(float, MOVING),
            fsd(float, MOVING),
            operation,
        ]));
    }
    words.push(addi(MOVING, MOVING, random.pick(&[8, 8, 4, 0, -8])));
    words.push(addi(COUNT, COUNT, -1));
    words.push(bne(COUNT, 0, 4 * (head as i32 - words.len() as i32)));
    if is_reserved {
        words.push(sc_w(value, POINTER, ONE));
    }
    words
}

/// A jump through one of the four addresses in the table of the hart.
fn table_jump(random: &mut Random) -> Vec<u32> {
    const LAST: i32 = 3;
    let value = 5 + random.below(4) as u32;
    let link = random.below(2) as u32;
    vec![
        andi(5, value, 8 * LAST),
        add(5, 5, TABLE),
        ld(5, 5, 0),
        jalr(link, 5),
    ]
}

fn fld(rd: u32, rs1: u32) -> u32 {
    rs1 << 15 | 3 << 12 | rd << 7 | 0x07
}

fn fsd(rs2: u32, rs1: u32) -> u32 {
    rs2 << 20 | rs1 << 15 | 3 << 12 | 0x27
}

/// A floating-point instruction, most of which can raise flags.
fn float_operation(random: &mut Random) -> u32 {
    const DYNAMIC: u32 = 7;
    let mut register = || 1 + random.below(3) as u32;
    let (rd, rs1, rs2) = (register(), register(), register());
    let integer = 5 + random.below(4) as u32;
    let encode = |funct7: u32, rs2: u32, rs1: u32, rounding: u32, rd: u32| {
        funct7 << 25 | rs2 << 20 | rs1 << 15 | rounding << 12 | rd << 7 | 0x53
    };
    match random.below(12) {
        // FADD.D, FSUB.D, FMUL.D and FDIV.D
        0..=4 => encode(random.pick(&[1, 5, 9, 13]), rs2, rs1, DYNAMIC, rd),
        // FADD.S, whose operands are mostly not NaN-boxed
        5 => encode(0, rs2, rs1, DYNAMIC, rd),
        // FCVT.S.D and FCVT.D.S
        6 => random.pick(&[
            encode(0x20, 1, rs1, DYNAMIC, rd),
            encode(0x21, 0, rs1, DYNAMIC, rd),
        ]),
        // FCVT.D.L and FCVT.D.W
        7 | 8 => encode(0x69, random.pick(&[0, 2]), integer, DYNAMIC, rd),
        // FCVT.L.D and FCVT.W.D
        9 => encode(0x61, random.pick(&[0, 2]), rs1, DYNAMIC, integer),
        // FSQRT.D
        10 => encode(0x2d, 0, rs1, DYNAMIC, rd),
        // FEQ.D, FLT.D and FLE.D
        _ => encode(0x51, rs2, rs1, random.below(3) as u32, integer),
    }
}

/// An atomic instruction, a misaligned access or CBO.ZERO at a register of a
/// device or in RAM. Devices refuse most of them.
fn unusual_access(random: &mut Random) -> Vec<u32> {
    // SWAP, ADD, XOR, AND, OR, MIN, MAX, MINU and MAXU
    const OPERATIONS: [u32; 9] = [1, 0, 4, 12, 8, 16, 20, 24, 28];
    let pointer = random.pick(&[POINTER, COMPARE, TIMER, SOFTWARE, PEER, UART]);
    let value = 5 + random.below(4) as u32;
    let other = 5 + random.below(4) as u32;
    let width = random.pick(&[2, 3]);
    let atomic = |operation: u32, operand: u32| {
        operation << 27 | operand << 20 | pointer << 15 | width << 12 | value << 7 | 0x2f
    };
    match random.below(6) {
        0..=2 => vec![atomic(random.pick(&OPERATIONS), other)],
        // LR and SC
        3 => vec![atomic(2, 0), atomic(3, other)],
        4 => {
            let distance = random.pick(&[1, 4, 6, 7]);
            let access = [ld(value, MOVING, 0), sd(value, MOVING), sw(value, MOVING)];
            vec![addi(MOVING, pointer, distance), random.pick(&access)]
        }
        // CBO.ZERO
        _ => vec![4 << 20 | pointer << 15 | 2 << 12 | 0x0f],
    }
}

/// Loads or stores of vectors that a mask, a stride, an index or several fields
/// spread over the registers of a device or over RAM. V0 and V16 have new values
/// before some of them.
fn vector_transfer(random: &mut Random) -> Vec<u32> {
    const INDICES: u32 = 16;
    let pointer = random.pick(&[POINTER, COMPARE, TIMER, SOFTWARE, UART]);
    let is_load = random.below(2) == 0;
    // The width of the elements in an access, and in a vector type.
    let [(width, element), (_, data)] = [(); 2].map(|()| {
        let size = random.below(4) as u32;
        ([0, 5, 6, 7][size as usize], size << 3)
    });
    let stride = random.pick(&[0, ONE, PERIOD, COUNT]);
    let form = match random.below(6) {
        0 => 0b10 << 26 | stride << 20,
        1 | 2 => random.pick(&[0b01, 0b11]) << 26 | INDICES << 20,
        // Fault-only-first
        3 if is_load => 0b1_0000 << 20,
        _ => 0,
    };
    let is_indexed = form >> 26 & 1 != 0;
    let fields = random.pick(&[0, 0, 0, 1, 2]);
    let unmasked = random.below(2) as u32;
    let opcode = if is_load { 0x07 } else { 0x27 };
    let access =
        fields << 29 | form | unmasked << 25 | pointer << 15 | width << 12 | 8 << 7 | opcode;
    // The registers of a group: one, two or half of one.
    let group = random.pick(&[0, 0, 1, 7]);
    let setting = if is_indexed { data } else { element } | group;
    let count = 1 + random.below(8) as u32;
    let vector = |operation: u32, vs2: u32, vs1: u32, kind: u32, vd: u32| {
        operation << 26 | 1 << 25 | vs2 << 20 | vs1 << 15 | kind << 12 | vd << 7 | 0x57
    };
    // vsetivli x0, count, setting
    let mut words = vec![0b11 << 30 | setting << 20 | count << 15 | 7 << 12 | 0x57];
    if random.below(2) == 0 {
        let mask = 5 + random.below(4) as u32;
        let scale = random.below(4) as u32;
        words.extend([
            // vmv.v.x v0, mask
            vector(0b01_0111, 0, mask, 0b100, 0),
            // vid.v v16 and vsll.vi v16, v16, scale
            vector(0b01_0100, 0, 0b1_0001, 0b010, INDICES),
            vector(0b10_0101, INDICES, scale, 0b011, INDICES),
        ]);
    }
    words.push(access);
    words
}

/// A sequence without branches to other ones, except for the jump through the
/// table.
fn item(random: &mut Random) -> Vec<u32> {
    let value = 5 + random.below(4) as u32;
    let other = 5 + random.below(4) as u32;
    match random.below(37) {
        26..=28 => pointer_loop(random),
        29 | 30 => table_jump(random),
        31 => vec![float_operation(random), float_operation(random)],
        33 | 34 => unusual_access(random),
        35 | 36 => vector_transfer(random),
        32 => {
            let rounding = random.below(5) as u32;
            // csrrwi x0, frm, rounding
            let select_rounding = FRM << 20 | rounding << 15 | 5 << 12 | 0x73;
            vec![random.pick(&[
                csrr(value, FFLAGS),
                csrrw(value, FFLAGS, 0),
                csrrw(value, FCSR, other),
                select_rounding,
            ])]
        }
        0..=2 => vec![random.pick(&[ld(value, POINTER, 0), lw(value, POINTER, 12)])],
        3..=5 => vec![random.pick(&[sd(value, POINTER), sw(value, POINTER)])],
        6 | 7 => vec![add(value, value, other), addi(other, other, 3)],
        8 => vec![sub(value, value, other)],
        9 => vec![lr_w(value, POINTER)],
        10 => vec![sc_w(value, POINTER, other)],
        11 => vec![lr_w(value, POINTER), sc_w(other, POINTER, ONE)],
        12 => vec![random.pick(&[
            amoadd_w(value, POINTER, other),
            amoswap_w(value, POINTER, other),
        ])],
        13 | 14 => vec![csrr(value, random.pick(&[TIME, TIME, CYCLE, INSTRET]))],
        15 => vec![random.pick(&[ld(value, TIMER, 0), lw(value, TIMER, 0)])],
        16 => vec![ld(5, TIMER, 0), add(5, 5, PERIOD), sd(5, COMPARE)],
        17 => vec![sw(ONE, random.pick(&[SOFTWARE, PEER]))],
        18 => vec![random.pick(&[sw(value, UART), lw(value, UART, 5), lw(value, UART, 0)])],
        19 => vec![sw(PATCH, PATCH_POINTER), FENCE_I],
        20 => vec![csrrw(value, MSTATUS, random.pick(&[INTERRUPTS, MODE, 0]))],
        21 => vec![csrw(MEPC, TARGET), csrw(MSTATUS, MODE), MRET],
        22 => vec![random.pick(&[ECALL, ECALL, EBREAK, WFI, ILLEGAL])],
        23 => vec![random.pick(&[FENCE, FENCE_I, sfence_vma(0, 0), sfence_vma(POINTER, 0)])],
        24 => vec![jalr(1, FUNCTION)],
        // vsetvli x0, x0, e32, m1 after vsetivli, and a load or store of
        // the timer registers or of RAM.
        _ => {
            let pointer = random.pick(&[POINTER, POINTER, COMPARE, TIMER]);
            let opcode = random.pick(&[0x07, 0x27]);
            let (width, setting) = random.pick(&[(6, 2 << 3), (7, 3 << 3)]);
            let count = 1 + random.below(2) as u32;
            let access = 1 << 25 | pointer << 15 | width << 12 | 8 << 7 | opcode;
            // vsetivli x0, count, setting
            let configure = 0b11 << 30 | setting << 20 | count << 15 | 7 << 12 | 0x57;
            vec![configure, access]
        }
    }
}

struct Program {
    words: Vec<u32>,
    starts: Vec<u64>,
}

impl Program {
    fn new(random: &mut Random) -> Self {
        let mut words = vec![addi(9, 0, 10)];
        let mut starts = vec![0];
        for _ in 0..12 + random.below(40) {
            let here = 4 * words.len() as u64;
            match random.below(8) {
                // Repeats earlier items.
                0 => {
                    let first = starts.len().saturating_sub(1 + random.below(6) as usize);
                    words.push(addi(9, 9, -1));
                    words.push(blt(0, 9, starts[first] as i32 - here as i32 - 4));
                }
                // Skips an item, whose length is known only now.
                1 => {
                    let skipped = item(random);
                    let register = 5 + random.below(4) as u32;
                    words.push(bne(register, 0, 4 + 4 * skipped.len() as i32));
                    words.extend(skipped);
                }
                _ => words.extend(item(random)),
            }
            starts.push(here);
        }
        words.push(jump(-4 * words.len() as i32));
        Self { words, starts }
    }
}

/// What the owner of the hart does next.
#[derive(Clone, Copy, Debug)]
enum Call {
    Budget(u64),
    /// `step_insns` with an optional end address.
    Steps(u64, Option<u64>),
    /// `continue_insns` with an optional end address.
    Continue(u64, Option<u64>),
    /// Stop batches in front of the instructions in these ranges.
    Stops([(u64, u64); 2]),
    /// Continue on a hart that restores the checkpoint of this one.
    Replace,
}

impl Call {
    fn new(random: &mut Random, start: &Start, follows_batch: bool) -> Self {
        let budget = match random.below(4) {
            0 => 1 + random.below(4),
            1 => 1 + random.below(100),
            _ => 1 + random.below(3000),
        };
        let address = |random: &mut Random| start.base + random.pick(&start.program.starts);
        match random.below(16) {
            0 => Call::Replace,
            1 => Call::Stops([(); 2].map(|()| {
                let first = match random.below(4) {
                    0 => HANDLER + 4 * random.below(18),
                    _ => address(random),
                };
                // The first range is empty.
                random.pick(&[(1, 0), (first, first), (first, first), (first, first + 40)])
            })),
            2..=7 => {
                let end = address(random);
                let until = random.pick(&[None, Some(end)]);
                if follows_batch && random.below(4) != 0 {
                    Call::Continue(budget, until)
                } else {
                    Call::Steps(budget, until)
                }
            }
            _ => Call::Budget(budget),
        }
    }
}

/// The code of a hart and the state in which it starts.
struct Start {
    program: Program,
    /// Address of the program in the address space that the hart starts in.
    base: u64,
    privilege: Priv,
    registers: Vec<(u8, u64)>,
    /// Addresses for [`table_jump`].
    targets: [u64; 4],
}

impl Start {
    fn new(random: &mut Random, id: u64) -> Self {
        let program = Program::new(random);
        let physical = program_address(id);
        let supervises = random.below(2) == 0;
        let mode = random.pick(&[
            MPP_SUPERVISOR,
            MPP_SUPERVISOR | MIE_BIT,
            3 << 11 | MIE_BIT,
            3 << 11 | 1 << 7,
        ]);
        let start = |random: &mut Random| physical + random.pick(&program.starts);
        let registers = vec![
            (POINTER, DATA + random.pick(&[0, 0, 0x40, 0xff8])),
            (TIMER, CLINT + 0xbff8),
            (COMPARE, CLINT + 0x4000 + 8 * id),
            (SOFTWARE, CLINT + 4 * id),
            (UART, UART_BASE),
            (PATCH_POINTER, start(random)),
            (PATCH, u64::from(addi(6, 6, random.below(9) as i32))),
            (PERIOD, 1 + random.below(4)),
            (ONE, 1),
            (TARGET, start(random)),
            (MODE, mode),
            (INTERRUPTS, 3 << 11 | MIE_BIT),
            (FUNCTION, HANDLER + 0x100),
            // The access faults on a machine with one hart.
            (PEER, CLINT + 4 * (1 - id)),
            (TABLE, table_address(id)),
        ]
        .into_iter()
        .map(|(register, value)| (register as u8, value))
        .collect();
        let (privilege, base) = if !supervises {
            (Priv::Machine, physical)
        } else {
            // Machine mode has no alias.
            let bases = [physical, physical - RAM + ALIAS];
            (Priv::Supervisor, random.pick(&bases))
        };
        let targets = [(); 4].map(|()| physical + random.pick(&program.starts));
        Self {
            program,
            base,
            privilege,
            registers,
            targets,
        }
    }

    fn hart(
        &self,
        id: u32,
        memory: &Arc<GuestMemoryMmap>,
        platform: &Arc<Platform>,
        native: bool,
    ) -> RiscVVcpu {
        let mut hart = hart(id, memory, platform);
        for (csr, value) in [
            (MTVEC, HANDLER),
            (MIE, MTIE_AND_MSIE),
            (MCOUNTEREN, 7),
            (SATP, 8 << 60 | PAGE_TABLE >> 12),
        ] {
            hart.cpu.csr_write(csr, value).unwrap();
        }
        for &(register, value) in &self.registers {
            hart.cpu.set_x(register, value);
        }
        hart.cpu.set_privilege(self.privilege);
        hart.cpu.set_pc(self.base);
        hart.set_jit_enabled(native);
        hart
    }
}

/// The harts share their data but no code that changes, because a hart sees the
/// changes of another one only after its own `FENCE.I`.
fn program_address(hart: u64) -> u64 {
    PROGRAM + 0x2000 * hart
}

fn table_address(hart: u64) -> u64 {
    HANDLER + 0x200 + 0x40 * hart
}

struct System {
    harts: Vec<Start>,
    /// `RetiredWithIdle` stops a hart that waits for an interrupt.
    clock: ClockMode,
    calls: Vec<(usize, Call)>,
    data: Vec<u8>,
}

impl System {
    fn new(random: &mut Random) -> Self {
        let harts: Vec<_> = (0..1 + random.below(2))
            .map(|id| Start::new(random, id))
            .collect();
        let mut follows_batch = [false; 2];
        let calls = (0..CALLS).map(|_| {
            let id = random.below(harts.len() as u64) as usize;
            let call = Call::new(random, &harts[id], follows_batch[id]);
            follows_batch[id] = matches!(call, Call::Steps(..) | Call::Continue(..));
            (id, call)
        });
        Self {
            calls: calls.collect(),
            harts,
            clock: random.pick(&[ClockMode::Retired, ClockMode::RetiredWithIdle]),
            data: (0..0x2000).map(|_| random.below(256) as u8).collect(),
        }
    }

    fn describe(&self) -> String {
        let harts = self.harts.iter().map(|start| {
            let (words, registers) = (&start.program.words, &start.registers);
            format!(
                "{:#x} {registers:x?} {:x?} {words:08x?}",
                start.base, start.targets
            )
        });
        harts.collect::<Vec<_>>().join("\n")
    }

    fn machine(&self, timing: Arc<TimingContext>) -> (Arc<GuestMemoryMmap>, Arc<Platform>) {
        let (memory, platform) = machine(self.harts.len() as u8, timing);
        // Supervisor mode reaches the devices as well.
        memory
            .write_slice(&0xcfu64.to_le_bytes(), GuestAddress(PAGE_TABLE))
            .unwrap();
        memory.write_slice(&self.data, GuestAddress(DATA)).unwrap();
        for (id, start) in (0..).zip(&self.harts) {
            write_words(&memory, program_address(id), &start.program.words);
            for (address, target) in (table_address(id)..).step_by(8).zip(start.targets) {
                memory
                    .write_slice(&target.to_le_bytes(), GuestAddress(address))
                    .unwrap();
            }
        }
        write_words(&memory, HANDLER, &handler());
        let function = [addi(7, 7, 1), ld(8, POINTER, 0), jalr(0, 1)];
        write_words(&memory, HANDLER + 0x100, &function);
        (memory, platform)
    }

    /// What the owner of the harts observes after each call.
    fn run(&self, native: bool) -> (Vec<Observation>, u64) {
        let timing = Arc::new(TimingContext::with_mode(self.clock));
        let (memory, platform) = self.machine(Arc::clone(&timing));
        let harts = (0..).zip(&self.harts);
        let mut harts: Vec<_> = harts
            .map(|(id, start)| start.hart(id, &memory, &platform, native))
            .collect();
        let _guard = timing.enter();
        let mut observations = Vec::new();
        let mut executions = 0;
        for &(id, call) in &self.calls {
            let current = &mut harts[id];
            let (retired, outcome) = match call {
                Call::Budget(budget) => {
                    let run = current.run_retirement_budget(budget).unwrap();
                    if matches!(run.stop, RetirementStop::Exit(VcpuExit::Hlt)) {
                        current.wake();
                    }
                    (run.retired, format!("{:?}", run.stop))
                }
                Call::Steps(budget, until) | Call::Continue(budget, until) => {
                    let mut attempted = 0;
                    let result = match call {
                        Call::Continue(..) => current.continue_insns(budget, until, &mut attempted),
                        _ => current.step_insns(budget, until, &mut attempted),
                    };
                    if matches!(result, Ok(Some(VcpuExit::Hlt))) {
                        current.wake();
                    }
                    let is_stop = current.stop_ranges.contains(current.current_pc());
                    let place = if is_stop { " in front of a stop" } else { "" };
                    (attempted, format!("{result:?}{place}"))
                }
                Call::Stops(ranges) => {
                    assert!(current.set_stop_ranges(&Arc::new(StopRanges::new(ranges))));
                    (0, "stops".to_string())
                }
                Call::Replace => {
                    executions += current.jit_stats().native_executions;
                    let context = current.save_context().unwrap();
                    *current = hart(id as u32, &memory, &platform);
                    current.restore_context(&context).unwrap();
                    current.set_jit_enabled(native);
                    (0, "replaced".to_string())
                }
            };
            let mut bytes = vec![0; RAM_LEN];
            memory.read_slice(&mut bytes, GuestAddress(RAM)).unwrap();
            let mut hasher = DefaultHasher::new();
            bytes.hash(&mut hasher);
            observations.push(Observation {
                retired,
                outcome,
                registers: format!("{:x?} {:?}", current.get_state(), current.cpu.privilege()),
                context: current.save_context().unwrap(),
                memory: hasher.finish(),
            });
        }
        for hart in &harts {
            executions += hart.jit_stats().native_executions;
        }
        (observations, executions)
    }
}

#[derive(PartialEq, Eq)]
struct Observation {
    /// Instructions that the call retired or attempted.
    retired: u64,
    outcome: String,
    registers: String,
    context: Vec<u8>,
    memory: u64,
}

fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |value| value.parse().unwrap())
}

/// `RAX_RISCV_JIT_SEED` and `RAX_RISCV_JIT_PROGRAMS` replace the first seed and
/// the number of programs.
#[test]
fn random_machines_match_direct_execution() {
    let first = setting("RAX_RISCV_JIT_SEED", SEED);
    let programs = setting("RAX_RISCV_JIT_PROGRAMS", PROGRAMS);
    let mut executions = 0;
    let mut results = std::collections::BTreeMap::<String, u64>::new();
    for index in 0..programs {
        let seed = first
            .wrapping_add(index)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            | 1;
        let system = System::new(&mut Random(seed));
        let (native, entries) = system.run(true);
        let (direct, _) = system.run(false);
        executions += entries;
        for (call, (native, direct)) in native.iter().zip(&direct).enumerate() {
            assert!(
                native == direct,
                "seed {seed:#x}, call {call} {:x?} of {:x?}, contexts equal {}, memories equal \
                 {}\nnative {} {} {}\ndirect {} {} {}\n{}",
                system.calls[call],
                &system.calls[..call],
                native.context == direct.context,
                native.memory == direct.memory,
                native.retired,
                native.outcome,
                native.registers,
                direct.retired,
                direct.outcome,
                direct.registers,
                system.describe(),
            );
            // Without the operands of an exit.
            let outcome = direct.outcome.split(" {").next().unwrap_or_default();
            *results.entry(outcome.to_string()).or_default() += 1;
        }
    }
    println!("seed {first:#x}: {executions} native executions, {results:?}");
    assert!(executions > 0);
    // Only the default programs are known to end in every way.
    if (first, programs) != (SEED, PROGRAMS) {
        return;
    }
    for outcome in [
        "BudgetExhausted",
        "StateChange",
        "Exit(Hlt)",
        "Exit(MmioWrite",
        "Ok(None)",
        "Ok(None) in front of a stop",
        "Ok(Some(Hlt))",
        "Ok(Some(MmioWrite",
        "replaced",
    ] {
        assert!(
            results.contains_key(outcome),
            "no call ended with {outcome}"
        );
    }
}
