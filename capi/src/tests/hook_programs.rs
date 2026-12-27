//! Random programs in engines with hooks, compared with a model that knows what
//! each instruction does. In contrast to the comparison with single steps in
//! [`super::hook_order`], this shows errors that both ways of execution have.
//!
//! The data lies on both sides of a page boundary, and many accesses cross it.
//! User-mode engines lose access to the second page now and then, so that an
//! instruction in the middle of native code faults. Encodings are from the Intel
//! SDM Vol. 2, the Arm ARM (DDI 0487 and DDI 0406) and the RISC-V unprivileged
//! specification.
//!
//! SAFETY of all blocks here: As in [`super::hook_order`].
use super::hook_order::Random;
use super::*;
use crate::arch::{RAX_MODE_ARM, RAX_MODE_THUMB, RAX_MODE_USER};
use crate::hook::{
    MemCb, RAX_HOOK_MEM_READ, RAX_HOOK_MEM_WRITE, RAX_MEM_READ, RAX_MEM_WRITE, rax_hook_add_block,
    rax_hook_add_mem, rax_hook_add_syscall, rax_hook_del,
};
use crate::mem::{RAX_PROT_NONE, RAX_PROT_WRITE};
use crate::run::{
    RAX_STOP_ERROR, RAX_STOP_EXCEPTION, RAX_STOP_STOPPED, RAX_STOP_SYSCALL, rax_emu_stop,
};

const CODE: u64 = 0x1_0000;
/// The boundary of the two pages with data, to which the base register points.
const DATA: u64 = 0x1_9000;
/// Bytes with data on each side of the boundary.
const SIDE: usize = 64;
const PAGE: u64 = 0x1000;
const VALUES: usize = 4;
/// What the hook for system calls adds to the first value.
const CALL_RESULT: u64 = 0x1357;

/// The values of the program, and the number of turns that are left.
type Registers = [u64; VALUES + 1];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Load {
        size: usize,
        value: usize,
        offset: i64,
    },
    Store {
        size: usize,
        value: usize,
        offset: i64,
    },
    Add {
        to: usize,
        from: usize,
    },
    /// Prepares the next `Skip` on guests where it needs flags or a register.
    Test {
        value: usize,
    },
    /// Continues behind the next instruction if `value` is odd.
    Skip {
        value: usize,
    },
    Call,
    CountDown,
    /// Continues with the first instruction unless the count is zero.
    Repeat,
}

#[derive(Clone, Copy, Debug)]
struct Insn {
    pc: u64,
    len: u64,
    op: Op,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Isa {
    X86,
    A64,
    A32,
    Thumb,
    CortexM,
    Rv64,
}

#[derive(Clone, Copy, Debug)]
struct Target {
    isa: Isa,
    is_user: bool,
    /// Whether the guest admits accesses that are not aligned.
    is_unaligned: bool,
}

impl Target {
    const ALL: [Target; 11] = {
        const fn target(isa: Isa, is_user: bool, is_unaligned: bool) -> Target {
            Target {
                isa,
                is_user,
                is_unaligned,
            }
        }
        [
            target(Isa::X86, false, true),
            target(Isa::X86, true, true),
            // Data accesses without an MMU are to Device memory.
            target(Isa::A64, false, false),
            target(Isa::A64, true, true),
            target(Isa::A32, false, false),
            target(Isa::A32, true, true),
            target(Isa::Thumb, false, false),
            target(Isa::Thumb, true, true),
            target(Isa::CortexM, false, true),
            target(Isa::Rv64, false, true),
            target(Isa::Rv64, true, true),
        ]
    };

    /// The API numbers of the values and the counter, and those of the base and PC.
    fn registers(self) -> ([i32; VALUES + 1], i32, i32) {
        match self.isa {
            Isa::X86 => ([0x100, 0x102, 0x106, 0x107, 0x105], 0x103, RIP),
            Isa::Rv64 => ([0x10a, 0x10b, 0x10c, 0x10d, 0x10f], 0x10e, RISCV_PC),
            _ => ([0x100, 0x101, 0x102, 0x103, 0x105], 0x104, 0x11),
        }
    }

    fn has_32_bits(self) -> bool {
        matches!(self.isa, Isa::A32 | Isa::Thumb | Isa::CortexM)
    }

    fn mask(self) -> u64 {
        if self.has_32_bits() {
            u64::from(u32::MAX)
        } else {
            u64::MAX
        }
    }

    fn open(self) -> *mut Engine {
        let (arch, mode) = match self.isa {
            Isa::X86 => (RaxArch::X86, RAX_MODE_64),
            Isa::A64 => (RaxArch::Arm64, 0),
            Isa::A32 => (RaxArch::Arm, RAX_MODE_ARM),
            Isa::Thumb => (RaxArch::Arm, RAX_MODE_THUMB),
            Isa::CortexM => (RaxArch::CortexM, RAX_MODE_THUMB),
            Isa::Rv64 => (RaxArch::Riscv64, 0),
        };
        let config = RaxEngineConfig {
            size: std::mem::size_of::<RaxEngineConfig>() as u32,
            arch: arch as i32,
            mode: mode | if self.is_user { RAX_MODE_USER } else { 0 },
            backend: crate::arch::RAX_BACKEND_DEFAULT,
            mem_base: 0,
            mem_size: 0x2_0000,
            mem_perms: RAX_PROT_ALL,
            flags: 0,
            riscv_ext: 0,
        };
        let mut engine = ptr::null_mut();
        let status = rax_engine_open_config(&config, &mut engine);
        assert_eq!(status, RaxStatus::Ok, "{self:?}");
        engine
    }

    fn random_op(self, random: &mut Random) -> Op {
        let size_limit = if self.has_32_bits() { 3 } else { 4 };
        let size = 1 << random.below(size_limit);
        let mut offset = random.below(2 * SIDE - 8) as i64 - SIDE as i64;
        if random.below(3) == 0 {
            // Around the boundary of the pages.
            offset = random.below(size + 1) as i64 - size as i64;
        }
        if !self.is_unaligned {
            offset &= -(size as i64);
        }
        let value = random.below(VALUES);
        match random.below(7) {
            0..=2 => Op::Load {
                size,
                value,
                offset,
            },
            3..=4 => Op::Store {
                size,
                value,
                offset,
            },
            _ => Op::Add {
                to: value,
                from: random.below(VALUES),
            },
        }
    }

    fn random_ops(self, random: &mut Random) -> Vec<Op> {
        let mut ops = Vec::new();
        for _ in 0..4 + random.below(24) {
            match random.below(12) {
                0..=2 => {
                    let value = random.below(VALUES);
                    if self.isa != Isa::A64 {
                        ops.push(Op::Test { value });
                    }
                    ops.push(Op::Skip { value });
                    ops.push(self.random_op(random));
                }
                3 if self.is_user => ops.push(Op::Call),
                _ => ops.push(self.random_op(random)),
            }
        }
        ops.extend([Op::CountDown, Op::Repeat]);
        ops
    }

    /// Encodes `op` for `pc`. `next_len` is the length of the next instruction.
    fn encode(self, op: Op, pc: u64, next_len: u64) -> Vec<u8> {
        match self.isa {
            Isa::X86 => encode_x86(op, pc, next_len),
            Isa::A64 => encode_a64(op, pc).to_le_bytes().to_vec(),
            Isa::A32 => encode_a32(op, pc).to_le_bytes().to_vec(),
            Isa::Thumb | Isa::CortexM => encode_thumb(op, pc),
            Isa::Rv64 => encode_rv64(op, pc).to_le_bytes().to_vec(),
        }
    }

    fn assemble(self, ops: &[Op]) -> (Vec<Insn>, Vec<u8>) {
        let mut insns = Vec::new();
        let mut code = Vec::new();
        for (index, &op) in ops.iter().enumerate() {
            let pc = CODE + code.len() as u64;
            // The length does not depend on the address.
            let next_len = match (op, ops.get(index + 1)) {
                (Op::Skip { .. }, Some(&next)) => self.encode(next, pc, 0).len() as u64,
                _ => 0,
            };
            let bytes = self.encode(op, pc, next_len);
            insns.push(Insn {
                pc,
                len: bytes.len() as u64,
                op,
            });
            code.extend(bytes);
        }
        (insns, code)
    }
}

/// The values are in RAX, RDX, RSI and RDI, the base in RBX and the count in RBP.
fn encode_x86(op: Op, pc: u64, next_len: u64) -> Vec<u8> {
    const NUMBERS: [u8; VALUES] = [0, 2, 6, 7];
    let memory = |value: usize, offset: i64| [0x43 | NUMBERS[value] << 3, offset as i8 as u8];
    match op {
        Op::Load {
            size,
            value,
            offset,
        } => {
            let opcode: &[u8] = match size {
                1 => &[0x0f, 0xb6],
                2 => &[0x0f, 0xb7],
                4 => &[0x8b],
                _ => &[0x48, 0x8b],
            };
            [opcode, &memory(value, offset)].concat()
        }
        Op::Store {
            size,
            value,
            offset,
        } => {
            let opcode: &[u8] = match size {
                1 => &[0x40, 0x88],
                2 => &[0x66, 0x89],
                4 => &[0x89],
                _ => &[0x48, 0x89],
            };
            [opcode, &memory(value, offset)].concat()
        }
        Op::Add { to, from } => {
            vec![0x48, 0x01, 0xc0 | NUMBERS[from] << 3 | NUMBERS[to]]
        }
        Op::Test { value } => vec![0x40, 0xf6, 0xc0 | NUMBERS[value], 1],
        Op::Skip { .. } => vec![0x75, next_len as u8],
        Op::Call => vec![0x0f, 0x05],
        Op::CountDown => vec![0x48, 0xff, 0xcd],
        Op::Repeat => {
            let distance = CODE.wrapping_sub(pc + 6) as u32;
            [&[0x0f, 0x85], &distance.to_le_bytes()[..]].concat()
        }
    }
}

/// The values are in X0 to X3, the base in X4 and the count in X5.
fn encode_a64(op: Op, pc: u64) -> u32 {
    let unscaled = |opc: u32, size: usize, value: usize, offset: i64| {
        let offset = (offset as u32 & 0x1ff) << 12;
        size.trailing_zeros() << 30 | 0x3800_0000 | opc << 22 | offset | 4 << 5 | value as u32
    };
    match op {
        Op::Load {
            size,
            value,
            offset,
        } => unscaled(1, size, value, offset),
        Op::Store {
            size,
            value,
            offset,
        } => unscaled(0, size, value, offset),
        Op::Add { to, from } => 0x8b00_0000 | (from as u32) << 16 | (to as u32) << 5 | to as u32,
        Op::Test { .. } => unreachable!("TBNZ looks at the register"),
        Op::Skip { value } => 0x3700_0000 | 2 << 5 | value as u32,
        Op::Call => 0xd400_0001,
        Op::CountDown => 0xf100_04a5,
        Op::Repeat => {
            let distance = CODE.wrapping_sub(pc) as u32 >> 2;
            0x5400_0001 | (distance & 0x7_ffff) << 5
        }
    }
}

/// The values are in R0 to R3, the base in R4 and the count in R5.
fn encode_a32(op: Op, pc: u64) -> u32 {
    let memory = |is_load: bool, size: usize, value: usize, offset: i64| {
        let up = u32::from(offset >= 0) << 23;
        let load = u32::from(is_load) << 20;
        let distance = offset.unsigned_abs() as u32;
        let fields = up | load | 4 << 16 | (value as u32) << 12;
        match size {
            1 => 0xe540_0000 | fields | distance,
            2 => 0xe140_00b0 | fields | (distance & 0xf0) << 4 | distance & 0xf,
            _ => 0xe500_0000 | fields | distance,
        }
    };
    match op {
        Op::Load {
            size,
            value,
            offset,
        } => memory(true, size, value, offset),
        Op::Store {
            size,
            value,
            offset,
        } => memory(false, size, value, offset),
        Op::Add { to, from } => 0xe080_0000 | (to as u32) << 16 | (to as u32) << 12 | from as u32,
        Op::Test { value } => 0xe310_0001 | (value as u32) << 16,
        Op::Skip { .. } => 0x1a00_0000,
        Op::Call => 0xef00_0000,
        Op::CountDown => 0xe255_5001,
        Op::Repeat => {
            let distance = CODE.wrapping_sub(pc + 8) as u32 >> 2;
            0x1a00_0000 | distance & 0xff_ffff
        }
    }
}

/// The registers of A32. All loads, stores and additions are 32 bits long.
fn encode_thumb(op: Op, pc: u64) -> Vec<u8> {
    let memory = |is_load: bool, size: usize, value: usize, offset: i64| {
        let first = 0xf804 | (size.trailing_zeros() << 5) as u16 | u16::from(is_load) << 4;
        let distance = offset.unsigned_abs() as u16;
        let second = (value as u16) << 12 | distance;
        if offset >= 0 {
            vec![first | 0x80, second]
        } else {
            vec![first, second | 0xc00]
        }
    };
    let halfwords = match op {
        Op::Load {
            size,
            value,
            offset,
        } => memory(true, size, value, offset),
        Op::Store {
            size,
            value,
            offset,
        } => memory(false, size, value, offset),
        Op::Add { to, from } => vec![0xeb00 | to as u16, (to as u16) << 8 | from as u16],
        Op::Test { value } => vec![0xf010 | value as u16, 0x0f01],
        Op::Skip { .. } => vec![0xd101],
        Op::Call => vec![0xdf00],
        Op::CountDown => vec![0xf1b5, 0x0501],
        Op::Repeat => {
            // The distance is negative, so S, J1 and J2 are set.
            let distance = CODE.wrapping_sub(pc + 4) as u32 >> 1;
            let high = 0xf440 | (distance >> 11 & 0x3f) as u16;
            vec![high, 0xa800 | (distance & 0x7ff) as u16]
        }
    };
    halfwords
        .into_iter()
        .flat_map(|half| half.to_le_bytes())
        .collect()
}

/// The values are in A0 to A3, the base in A4, the count in A5, and T0 is used by
/// the branches over an instruction.
fn encode_rv64(op: Op, pc: u64) -> u32 {
    let value_register = |value: usize| 10 + value as u32;
    let branch = |rs1: u32, distance: u32| {
        let high = (distance >> 12 & 1) << 31 | (distance >> 5 & 0x3f) << 25;
        let low = (distance >> 1 & 0xf) << 8 | (distance >> 11 & 1) << 7;
        high | rs1 << 15 | 1 << 12 | low | 0x63
    };
    match op {
        Op::Load {
            size,
            value,
            offset,
        } => {
            let funct3 = [4, 5, 6, 3][size.trailing_zeros() as usize];
            (offset as u32) << 20 | 14 << 15 | funct3 << 12 | value_register(value) << 7 | 0x03
        }
        Op::Store {
            size,
            value,
            offset,
        } => {
            let offset = offset as u32 & 0xfff;
            let registers = value_register(value) << 20 | 14 << 15;
            (offset >> 5) << 25
                | registers
                | size.trailing_zeros() << 12
                | (offset & 0x1f) << 7
                | 0x23
        }
        Op::Add { to, from } => {
            let to = value_register(to);
            value_register(from) << 20 | to << 15 | to << 7 | 0x33
        }
        Op::Test { value } => 1 << 20 | value_register(value) << 15 | 7 << 12 | 5 << 7 | 0x13,
        Op::Skip { .. } => branch(5, 8),
        Op::Call => 0x73,
        Op::CountDown => 0xfff7_8793,
        Op::Repeat => branch(15, CODE.wrapping_sub(pc) as u32),
    }
}

type Access = (i32, u64, u32, u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Event {
    hook: usize,
    pc: u64,
    registers: Registers,
    access: Option<Access>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Block,
    Code,
    /// A code hook that continues with the next instruction.
    Omit,
    Memory(u32),
}

#[derive(Clone, Copy, Debug)]
struct Hook {
    kind: Kind,
    first: u64,
    last: u64,
}

impl Hook {
    fn matches(&self, address: u64) -> bool {
        (self.first..=self.last).contains(&address)
    }

    /// Hooks compare the first address of an access.
    fn reports(&self, (kind, address, ..): Access) -> bool {
        let bit = if kind == RAX_MEM_READ {
            RAX_HOOK_MEM_READ
        } else {
            RAX_HOOK_MEM_WRITE
        };
        matches!(self.kind, Kind::Memory(types) if types & bit != 0) && self.matches(address)
    }
}

struct Limits {
    until: Option<u64>,
    count: u64,
    events: usize,
}

#[derive(Debug, PartialEq, Eq)]
enum End {
    Until,
    Count,
    Stopped,
    Call,
    Fault,
}

/// The state that the instructions of a program change.
#[derive(Clone, PartialEq, Eq)]
struct Model {
    /// The index of the next instruction.
    next: usize,
    registers: Registers,
    data: [u8; 2 * SIDE],
    /// The access that the program has to the second page.
    perms: u32,
}

impl Model {
    /// Executes one instruction and returns its access, or `None` for a fault.
    fn step(&mut self, target: Target, insn: Insn) -> Option<Option<Access>> {
        let mask = target.mask();
        let mut next = self.next + 1;
        let mut access = None;
        match insn.op {
            Op::Load {
                size,
                value,
                offset,
            } => {
                let range = self.range(size, offset, RAX_PROT_READ)?;
                let mut bytes = [0; 8];
                bytes[..size].copy_from_slice(&self.data[range]);
                self.registers[value] = u64::from_le_bytes(bytes);
                access = Some((RAX_MEM_READ, offset, size, self.registers[value]));
            }
            Op::Store {
                size,
                value,
                offset,
            } => {
                let range = self.range(size, offset, RAX_PROT_WRITE)?;
                let bytes = self.registers[value].to_le_bytes();
                self.data[range].copy_from_slice(&bytes[..size]);
                let mut stored = [0; 8];
                stored[..size].copy_from_slice(&bytes[..size]);
                access = Some((RAX_MEM_WRITE, offset, size, u64::from_le_bytes(stored)));
            }
            Op::Add { to, from } => {
                self.registers[to] = self.registers[to].wrapping_add(self.registers[from]) & mask;
            }
            Op::Test { .. } | Op::Call => {}
            Op::Skip { value } => {
                if self.registers[value] & 1 != 0 {
                    next += 1;
                }
            }
            Op::CountDown => self.registers[VALUES] = self.registers[VALUES].wrapping_sub(1) & mask,
            Op::Repeat => {
                if self.registers[VALUES] != 0 {
                    next = 0;
                }
            }
        }
        self.next = next;
        Some(access.map(|(kind, offset, size, value)| {
            (kind, DATA.wrapping_add_signed(offset), size as u32, value)
        }))
    }

    fn range(&self, size: usize, offset: i64, perms: u32) -> Option<std::ops::Range<usize>> {
        let first = (offset + SIDE as i64) as usize;
        let is_admitted = first + size <= SIDE || self.perms & perms == perms;
        is_admitted.then_some(first..first + size)
    }

    /// What a run has to report, and how many instructions it executes.
    fn run(
        &mut self,
        target: Target,
        insns: &[Insn],
        hooks: &[Hook],
        limits: &Limits,
        has_call_hook: bool,
    ) -> (Vec<Event>, u64, End) {
        let mut events = Vec::new();
        let mut executed = 0;
        let mut is_block_head = true;
        loop {
            let pc = insns[self.next].pc;
            if events.len() >= limits.events {
                return (events, executed, End::Stopped);
            }
            if limits.until == Some(pc) {
                return (events, executed, End::Until);
            }
            if executed == limits.count {
                return (events, executed, End::Count);
            }
            for is_block in [true, false] {
                if is_block && !is_block_head {
                    continue;
                }
                for (hook, observed) in hooks.iter().enumerate() {
                    let is_called = match observed.kind {
                        Kind::Block => is_block,
                        Kind::Code | Kind::Omit => !is_block,
                        Kind::Memory(_) => false,
                    };
                    if is_called && observed.matches(pc) {
                        events.push(Event {
                            hook,
                            pc: insns[self.next].pc,
                            registers: self.registers,
                            access: None,
                        });
                        if observed.kind == Kind::Omit {
                            self.next += 1;
                        }
                    }
                }
                if events.len() >= limits.events {
                    return (events, executed, End::Stopped);
                }
            }
            let insn = insns[self.next];
            if limits.until == Some(insn.pc) {
                // A hook has moved the PC there.
                return (events, executed, End::Until);
            }
            let Some(access) = self.step(target, insn) else {
                return (events, executed, End::Fault);
            };
            executed += 1;
            if insn.op == Op::Call {
                if !has_call_hook {
                    return (events, executed, End::Call);
                }
                self.registers[0] = self.registers[0].wrapping_add(CALL_RESULT) & target.mask();
            }
            let next_pc = insns[self.next].pc;
            if let Some(access) = access {
                for (hook, observed) in hooks.iter().enumerate() {
                    if observed.reports(access) {
                        events.push(Event {
                            hook,
                            pc: next_pc,
                            registers: self.registers,
                            access: Some(access),
                        });
                    }
                }
            }
            is_block_head = next_pc < insn.pc || next_pc > insn.pc + 15;
        }
    }
}

struct Log {
    target: Target,
    events: Vec<Event>,
    limit: usize,
}

struct Observer {
    log: *mut Log,
    hook: usize,
    /// For [`Kind::Omit`], the instruction and the next one.
    omitted: Option<(u64, u64)>,
}

fn registers(target: Target, engine: *mut Engine) -> Registers {
    let (registers, _, _) = target.registers();
    registers.map(|register| unsafe { rd_u64(engine, register) })
}

/// # Safety
///
/// `user` is an observer whose log nobody uses.
unsafe fn observe(engine: *mut Engine, user: *mut c_void, access: Option<Access>) {
    // SAFETY: the caller guarantees it.
    let observer = unsafe { &*user.cast::<Observer>() };
    // SAFETY: as above.
    let log = unsafe { &mut *observer.log };
    let (_, _, pc) = log.target.registers();
    log.events.push(Event {
        hook: observer.hook,
        pc: unsafe { rd_u64(engine, pc) },
        registers: registers(log.target, engine),
        access,
    });
    if let Some((_, next)) = observer.omitted {
        assert_eq!(rax_reg_write_u64(engine, pc, next), RaxStatus::Ok);
    }
    if log.events.len() >= log.limit {
        assert_eq!(rax_emu_stop(engine), RaxStatus::Ok);
    }
}

extern "C" fn observe_code(engine: *mut Engine, _pc: u64, _size: u32, user: *mut c_void) {
    // SAFETY: `check_program` keeps the observers and the log until it has removed
    // the hooks, and uses the engine on one thread.
    unsafe { observe(engine, user, None) };
}

extern "C" fn observe_access(
    engine: *mut Engine,
    kind: i32,
    address: u64,
    size: u32,
    value: u64,
    user: *mut c_void,
) {
    // SAFETY: as in `observe_code`.
    unsafe { observe(engine, user, Some((kind, address, size, value))) };
}

extern "C" fn answer_call(engine: *mut Engine, _pc: u64, _insn: u32, _imm: u32, user: *mut c_void) {
    // SAFETY: `check_program` passes a target that outlives the engine.
    let target = unsafe { *user.cast::<Target>() };
    let (registers, _, _) = target.registers();
    let value = unsafe { rd_u64(engine, registers[0]) }.wrapping_add(CALL_RESULT) & target.mask();
    assert_eq!(
        rax_reg_write_u64(engine, registers[0], value),
        RaxStatus::Ok
    );
}

fn supports_memory_hooks(engine: *mut Engine) -> bool {
    let types = RAX_HOOK_MEM_READ;
    let callback = Some(observe_access as MemCb);
    let mut id = 0;
    // The address is in no access.
    let status = rax_hook_add_mem(engine, types, 0, 0, callback, ptr::null_mut(), &mut id);
    if status == RaxStatus::Unsupported {
        return false;
    }
    assert_eq!(status, RaxStatus::Ok);
    assert_eq!(rax_hook_del(engine, id), RaxStatus::Ok);
    true
}

fn random_hooks(random: &mut Random, insns: &[Insn]) -> Vec<Hook> {
    let mut hooks = Vec::new();
    for _ in 0..random.below(4) {
        let insn = insns[random.below(insns.len())];
        let kind = [Kind::Block, Kind::Code][random.below(2)];
        let last = insn.pc + [0, 0, 0, 3, 12][random.below(5)];
        hooks.push(Hook {
            kind,
            first: insn.pc,
            last,
        });
    }
    for _ in 0..random.below(3) {
        let types = [
            RAX_HOOK_MEM_READ,
            RAX_HOOK_MEM_WRITE,
            RAX_HOOK_MEM_READ | RAX_HOOK_MEM_WRITE,
        ][random.below(3)];
        let first = DATA - SIDE as u64 + random.below(2 * SIDE) as u64;
        let last = first + [0, 0, 1, 7, 40][random.below(5)];
        hooks.push(Hook {
            kind: Kind::Memory(types),
            first,
            last,
        });
    }
    let omitted = insns[random.below(insns.len())];
    let is_simple = matches!(omitted.op, Op::Load { .. } | Op::Store { .. });
    if is_simple && random.below(2) == 0 {
        // Behind the other hooks, which see the PC in front of the instruction.
        hooks.push(Hook {
            kind: Kind::Omit,
            first: omitted.pc,
            last: omitted.pc,
        });
    }
    hooks
}

fn add_hooks(engine: *mut Engine, hooks: &[Hook], observers: &[Observer]) -> Vec<u32> {
    let mut ids = Vec::new();
    for (hook, observer) in hooks.iter().zip(observers) {
        let (first, last) = (hook.first, hook.last);
        let user = std::ptr::from_ref(observer).cast_mut().cast();
        let mut id = 0;
        let status = match hook.kind {
            Kind::Block => {
                rax_hook_add_block(engine, first, last, Some(observe_code), user, &mut id)
            }
            Kind::Code | Kind::Omit => {
                rax_hook_add_code(engine, first, last, Some(observe_code), user, &mut id)
            }
            Kind::Memory(types) => {
                let callback = Some(observe_access as MemCb);
                rax_hook_add_mem(engine, types, first, last, callback, user, &mut id)
            }
        };
        assert_eq!(status, RaxStatus::Ok);
        ids.push(id);
    }
    ids
}

/// Counts how often the runs ended for each reason.
#[derive(Debug, Default)]
struct Census {
    events: usize,
    executed: u64,
    faults: usize,
    calls: usize,
    omitted: usize,
}

fn check_program(target: Target, random: &mut Random, census: &mut Census, name: &str) {
    const RUNS: usize = 60;
    let ops = target.random_ops(random);
    let (insns, code) = target.assemble(&ops);
    let engine = target.open();
    let has_memory_hooks = supports_memory_hooks(engine);
    let needs_memory_hooks = target.is_user && target.isa != Isa::Rv64;
    assert!(has_memory_hooks || !needs_memory_hooks, "{target:?}");
    let mut model = Model {
        next: 0,
        registers: [0; VALUES + 1].map(|_| random.next() & target.mask()),
        data: std::array::from_fn(|_| random.next() as u8),
        perms: RAX_PROT_ALL,
    };
    // The program does not end.
    model.registers[VALUES] = 0x7fff_ffff;
    let (values, base, pc_register) = target.registers();
    unsafe {
        write(engine, CODE, &code);
        write(engine, DATA - SIDE as u64, &model.data);
    }
    for (register, value) in values.iter().zip(model.registers).chain([(&base, DATA)]) {
        assert_eq!(
            rax_reg_write_u64(engine, *register, value),
            RaxStatus::Ok,
            "{target:?}"
        );
    }

    for run in 0..RUNS {
        if target.is_user && random.below(4) == 0 {
            model.perms = [
                RAX_PROT_ALL,
                RAX_PROT_READ | RAX_PROT_WRITE,
                RAX_PROT_READ,
                RAX_PROT_NONE,
            ][random.below(4)];
            let status = rax_mem_protect(engine, DATA, PAGE, model.perms);
            assert_eq!(status, RaxStatus::Ok);
        }
        let mut hooks = random_hooks(random, &insns);
        hooks.retain(|hook| has_memory_hooks || !matches!(hook.kind, Kind::Memory(_)));
        let longest = [4, 40, 900, 4000][random.below(4)];
        let limits = Limits {
            until: (random.below(4) == 0).then(|| insns[random.below(insns.len())].pc),
            count: 1 + random.below(longest) as u64,
            events: if random.below(4) == 0 {
                1 + random.below(40)
            } else {
                usize::MAX
            },
        };
        let has_call_hook = random.below(3) != 0;
        let start = insns[model.next].pc;
        let place = format!("{name} run {run} from {start:#x} with {hooks:x?} in {insns:x?}");
        let (expected, executed, end) = model.run(target, &insns, &hooks, &limits, has_call_hook);

        let mut log = Log {
            target,
            events: Vec::new(),
            limit: limits.events,
        };
        let log_pointer = &raw mut log;
        let observers: Vec<_> = hooks
            .iter()
            .enumerate()
            .map(|(hook, observed)| Observer {
                log: log_pointer,
                hook,
                omitted: (observed.kind == Kind::Omit).then(|| {
                    let insn = insns.iter().find(|insn| insn.pc == observed.first);
                    let insn = insn.expect("the hook is on an instruction");
                    (insn.pc, insn.pc + insn.len)
                }),
            })
            .collect();
        let mut ids = add_hooks(engine, &hooks, &observers);
        if target.is_user && has_call_hook {
            let user = std::ptr::from_ref(&target).cast_mut().cast();
            let mut id = 0;
            let status = rax_hook_add_syscall(engine, Some(answer_call), user, &mut id);
            assert_eq!(status, RaxStatus::Ok);
            ids.push(id);
        }
        let until = limits.until.unwrap_or(RAX_NO_ADDR);
        let status = rax_emu_start(engine, start, until, 0, limits.count);
        for id in ids {
            assert_eq!(rax_hook_del(engine, id), RaxStatus::Ok);
        }

        let mut exit = ExitInfo::none();
        assert_eq!(rax_emu_last_exit(engine, &mut exit), RaxStatus::Ok);
        for (index, (seen, expected)) in log.events.iter().zip(&expected).enumerate() {
            assert_eq!(seen, expected, "event {index} of {place}");
        }
        assert_eq!(
            log.events.len(),
            expected.len(),
            "{} instructions instead of {executed}, {end:?} {place}, last {:x?}",
            exit.value,
            log.events.last()
        );
        let is_expected = match end {
            End::Until => exit.reason == RAX_STOP_UNTIL,
            End::Count => exit.reason == RAX_STOP_COUNT,
            End::Stopped => exit.reason == RAX_STOP_STOPPED,
            End::Call => exit.reason == RAX_STOP_SYSCALL,
            End::Fault => [RAX_STOP_ERROR, RAX_STOP_EXCEPTION].contains(&exit.reason),
        };
        assert!(is_expected, "{end:?} is {} {status:?} {place}", exit.reason);
        assert_eq!(exit.value, executed, "{end:?} {place}");
        let state = (
            unsafe { rd_u64(engine, pc_register) },
            registers(target, engine),
        );
        assert_eq!(
            state,
            (insns[model.next].pc, model.registers),
            "{end:?} {place}"
        );
        // Not after each run, because the next one compares the memory then.
        if run % 4 == 0 || end == End::Fault {
            let mut data = [0; 2 * SIDE];
            let status = rax_mem_read(engine, DATA - SIDE as u64, data.as_mut_ptr(), data.len());
            assert_eq!(status, RaxStatus::Ok);
            assert_eq!(data, model.data, "{end:?} {place}");
        }

        census.events += expected.len();
        census.executed += executed;
        census.faults += usize::from(end == End::Fault);
        census.calls += usize::from(end == End::Call);
        census.omitted += expected
            .iter()
            .filter(|event| hooks[event.hook].kind == Kind::Omit)
            .count();
        if end == End::Fault {
            model.perms = RAX_PROT_ALL;
            let status = rax_mem_protect(engine, DATA, PAGE, model.perms);
            assert_eq!(status, RaxStatus::Ok);
        }
    }
    rax_engine_close(engine);
}

fn check_programs(isa: Isa, seed: u64) {
    const PROGRAMS: usize = 40;
    for target in Target::ALL.into_iter().filter(|target| target.isa == isa) {
        let mut random = Random(seed);
        let mut census = Census::default();
        for program in 0..PROGRAMS {
            check_program(
                target,
                &mut random,
                &mut census,
                &format!("{target:?} program {program}"),
            );
        }
        println!("{target:?} {census:?}");
        assert!(census.events > 5_000, "{target:?} {census:?}");
        assert!(census.executed > 200_000, "{target:?} {census:?}");
        assert!(census.omitted > 100, "{target:?} {census:?}");
        if target.is_user {
            assert!(census.faults > 20, "{target:?} {census:?}");
            assert!(census.calls > 20, "{target:?} {census:?}");
        }
    }
}

#[test]
fn random_x86_programs_with_hooks_do_what_a_model_does() {
    check_programs(Isa::X86, 0x5eed_0000_0000_0021);
}

#[test]
fn random_a64_programs_with_hooks_do_what_a_model_does() {
    check_programs(Isa::A64, 0x5eed_0000_0000_0022);
}

#[test]
fn random_a32_programs_with_hooks_do_what_a_model_does() {
    check_programs(Isa::A32, 0x5eed_0000_0000_0023);
}

#[test]
fn random_thumb_programs_with_hooks_do_what_a_model_does() {
    check_programs(Isa::Thumb, 0x5eed_0000_0000_0025);
    check_programs(Isa::CortexM, 0x5eed_0000_0000_0026);
}

#[test]
fn random_riscv_programs_with_hooks_do_what_a_model_does() {
    check_programs(Isa::Rv64, 0x5eed_0000_0000_0024);
}
