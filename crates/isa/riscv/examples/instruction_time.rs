//! Host time of single instructions and privilege round trips in native slices.
//!
//! usage: instruction_time [PASSES] [NAME]
//!
//! Every line reports the time of one pass through a loop with the instructions,
//! the entries into native code and the instructions that the interpreter
//! executed. `empty` is the time of the loop itself.

use std::sync::atomic::AtomicU64;
use std::time::Instant;

use rax_isa_riscv::{NativeOutcome, RiscVCpu, SliceOptions};
use rax_model_riscv::{FlatMemory, Isa, MemResult, Memory, Priv, RiscVConfig, RiscVExit, Trap};

const CODE: u64 = 0x1000;
const HANDLER: u64 = 0x2000;
const TABLE: u64 = 0x3000;
const DATA: u64 = 0x8000;
/// One page table for each task, and the ring of the tasks in the data.
const TASK_TABLES: u64 = 0x1_0000;
const TASKS: u64 = DATA + 0x800;
/// Virtual address of physical address 0 in user mode.
const USER: u64 = 1 << 30;
/// Address behind the memory. An access ends the run.
const OUTSIDE: u64 = 1 << 29;
const REPETITIONS: usize = 5;

/// A word that no instruction has.
const UNKNOWN: u32 = 0xffff_ffff;
const ECALL: u32 = 0x0000_0073;
const SRET: u32 = 0x1020_0073;
const MRET: u32 = 0x3020_0073;
/// `auipc t1, 0`
const AUIPC_T1: u32 = 0x0000_0317;
const FENCE_I: u32 = 0x0000_100f;
const SFENCE_VMA: u32 = 0x1200_0073;
const SFENCE_VMA_A5: u32 = 0x1207_8073;
const PAUSE: u32 = 0x0100_000f;
const CBO_FLUSH_A5: u32 = 0x0027_a00f;

const SCOUNTEREN: u32 = 0x106;
const STVEC: u32 = 0x105;
const SSCRATCH: u32 = 0x140;
const SEPC: u32 = 0x141;
const SIP: u32 = 0x144;
const SATP: u32 = 0x180;
const MEDELEG: u32 = 0x302;
const MSTATUS: u32 = 0x300;
const MISA: u32 = 0x301;
const MIP: u32 = 0x344;
const MTVEC: u32 = 0x305;
const MEPC: u32 = 0x341;

fn i_type(opcode: u32, funct3: u32, rd: u32, rs1: u32, imm: i32) -> u32 {
    (imm as u32) << 20 | rs1 << 15 | funct3 << 12 | rd << 7 | opcode
}

fn addi(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(0x13, 0, rd, rs1, imm)
}

fn ld(rd: u32, rs1: u32) -> u32 {
    i_type(0x03, 3, rd, rs1, 0)
}

fn bne(rs1: u32, rs2: u32, offset: i32) -> u32 {
    let imm = offset as u32;
    (imm >> 12 & 1) << 31
        | (imm >> 5 & 0x3f) << 25
        | rs2 << 20
        | rs1 << 15
        | 1 << 12
        | (imm >> 1 & 0xf) << 8
        | (imm >> 11 & 1) << 7
        | 0x63
}

/// `csrrw`, `csrrs` or `csrrc` for `funct3` 1, 2 and 3.
fn csr(funct3: u32, rd: u32, csr: u32, rs1: u32) -> u32 {
    csr << 20 | rs1 << 15 | funct3 << 12 | rd << 7 | 0x73
}

/// A binary64 operation `fa0 = f(fa1, fa2)` with the rounding mode `mode`.
fn float(funct7: u32, rs2: u32, mode: u32) -> u32 {
    funct7 << 25 | rs2 << 20 | 11 << 15 | mode << 12 | 10 << 7 | 0x53
}

/// `lr.w` and `sc.w` at the address in `a5`.
fn lr_w(rd: u32) -> u32 {
    0b00010 << 27 | 15 << 15 | 2 << 12 | rd << 7 | 0x2f
}

fn sc_w(rd: u32, rs2: u32) -> u32 {
    0b00011 << 27 | rs2 << 20 | 15 << 15 | 2 << 12 | rd << 7 | 0x2f
}

/// Flat memory of a hart with address translation.
#[derive(Debug)]
struct Ram(FlatMemory);

impl Memory for Ram {
    fn read(&self, address: u64, buffer: &mut [u8]) -> MemResult<()> {
        self.0.read(address, buffer)
    }

    fn write(&mut self, address: u64, data: &[u8]) -> MemResult<()> {
        self.0.write(address, data)
    }

    fn probe(&self, address: u64, size: usize, write: bool) -> MemResult<()> {
        self.0.probe(address, size, write)
    }

    fn supports_sv39(&self) -> bool {
        true
    }

    fn jit_ram_page_host_ptr(&self, page: u64, write: bool) -> Option<*mut u8> {
        self.0.jit_ram_page_host_ptr(page, write)
    }

    fn watch_code_page(&mut self, host_page: *const u8) {
        self.0.watch_code_page(host_page);
    }

    fn unwatch_code_page(&mut self, host_page: *const u8) {
        self.0.unwatch_code_page(host_page);
    }

    fn code_epoch(&self) -> u64 {
        self.0.code_epoch()
    }

    fn code_epoch_counter(&self) -> Option<&AtomicU64> {
        self.0.code_epoch_counter()
    }
}

struct Case {
    name: &'static str,
    body: Vec<u32>,
    /// Code at the trap vectors of both privileges.
    handler: Vec<u32>,
    privilege: Priv,
    /// Sv39 with a supervisor and a user mapping of all memory.
    translated: bool,
    /// Address spaces with these mappings. Register `s2` points to the value of
    /// `satp` for the next one, which the address of the one after it follows.
    tasks: u64,
    /// The supervisor handles traps of user mode.
    delegates: bool,
    /// Value of `frm`.
    rounding: u32,
    /// Bits of `fa1` and `fa2`, and of the elements of `v24` and `v25`.
    operands: [u64; 2],
}

impl Case {
    fn new(name: &'static str, privilege: Priv, body: &[u32]) -> Self {
        Self {
            name,
            body: body.to_vec(),
            handler: Vec::new(),
            privilege,
            translated: false,
            tasks: 0,
            delegates: true,
            rounding: 0,
            operands: [1.5f64, 0.1].map(f64::to_bits),
        }
    }

    fn translated(self) -> Self {
        Self {
            translated: true,
            ..self
        }
    }
}

struct Measurement {
    nanoseconds: f64,
    entries: u64,
    interpreted: u64,
}

fn hart(case: &Case, passes: u64) -> RiscVCpu {
    let mut config = RiscVConfig::rv64gc();
    config.isa = Isa {
        zicbom: true,
        zfh: true,
        ..config.isa
    };
    let mut cpu = RiscVCpu::new(config, Box::new(Ram(FlatMemory::new(0, 0x4_0000))));
    let mut program = case.body.clone();
    let back = -4 * (program.len() as i32 + 1);
    program.push(addi(5, 5, -1));
    program.push(bne(5, 0, back));
    program.push(ld(6, 31));
    for (start, words) in [(CODE, &program), (HANDLER, &case.handler)] {
        for (address, word) in (start..).step_by(4).zip(words) {
            cpu.write_memory(address, &word.to_le_bytes()).unwrap();
        }
    }
    if case.translated {
        // Gigapage 0 for the supervisor and gigapage 1 for the user.
        for (index, flags) in [(0, 0xcfu64), (1, 0xdf)] {
            cpu.write_memory(TABLE + 8 * index, &flags.to_le_bytes())
                .unwrap();
        }
        cpu.csr_write(SATP as u16, 8 << 60 | TABLE >> 12).unwrap();
    }
    for task in 0..case.tasks {
        // All address spaces have the mapping of the supervisor.
        let table = TASK_TABLES + 0x1000 * task;
        for (index, flags) in [(0, 0xefu64), (1, 0xdf)] {
            cpu.write_memory(table + 8 * index, &flags.to_le_bytes())
                .unwrap();
        }
        let satp = 8 << 60 | (task + 1) << 44 | table >> 12;
        let next = TASKS + 16 * ((task + 1) % case.tasks);
        for (offset, value) in [(0, satp), (8, next)] {
            cpu.write_memory(TASKS + 16 * task + offset, &value.to_le_bytes())
                .unwrap();
        }
    }
    cpu.set_x(18, TASKS);
    cpu.set_x(19, USER + DATA);
    cpu.csr_write(STVEC as u16, HANDLER).unwrap();
    cpu.csr_write(MTVEC as u16, HANDLER).unwrap();
    if case.delegates {
        cpu.csr_write(MEDELEG as u16, 0xb1ff).unwrap();
    }
    cpu.set_x(5, passes);
    cpu.set_x(14, DATA + 0x1000 - 12);
    cpu.set_x(15, DATA);
    cpu.set_x(16, 8);
    // The machine as the previous privilege in `mstatus`.
    cpu.set_x(17, 0b11 << 11);
    cpu.set_x(31, OUTSIDE);
    cpu.set_vreg(0, &[0xff; 16]);
    cpu.set_vreg(16, &(8u128 << 64).to_le_bytes());
    let [first, second] = case.operands;
    for (index, value) in (0..).zip([first, second, 3.25f64.to_bits()]) {
        cpu.set_f(11 + index, value);
        let element = u128::from(value);
        cpu.set_vreg(24 + index, &(element << 64 | element).to_le_bytes());
    }
    cpu.set_fcsr(case.rounding << 5);
    cpu.set_privilege(case.privilege);
    let is_mapped_user = case.translated && case.privilege == Priv::User;
    cpu.set_pc(CODE + if is_mapped_user { USER } else { 0 });
    cpu
}

fn run(case: &Case, passes: u64) -> Measurement {
    let mut cpu = hart(case, passes);
    let options = SliceOptions {
        continues_in_handlers: true,
        ..SliceOptions::default()
    };
    let start = Instant::now();
    while cpu.x(5) != 0 {
        let exit = match cpu.run_native_slice(1 << 20, &options).outcome {
            NativeOutcome::Boundary | NativeOutcome::Device(_) => continue,
            NativeOutcome::Interpret => cpu.step(),
            NativeOutcome::Exit(exit) => exit,
        };
        match exit {
            RiscVExit::Continue => {}
            RiscVExit::Trap(trap) if trap == Trap::illegal(UNKNOWN) => {}
            RiscVExit::Ecall => cpu.deliver_ecall_trap(),
            _ if cpu.x(5) == 0 => {}
            other => panic!("{}: {other:?} at {:#x}", case.name, cpu.pc()),
        }
    }
    let nanoseconds = start.elapsed().as_nanos() as f64 / passes as f64;
    let stats = cpu.jit_stats();
    Measurement {
        nanoseconds,
        entries: stats.native_executions,
        interpreted: stats.interpreter_fallbacks - stats.runtime_instructions,
    }
}

fn privileged_cases() -> Vec<Case> {
    use Priv::{Machine, Supervisor, User};
    let supervisor_handler = vec![
        csr(1, 6, SSCRATCH, 6),
        csr(2, 7, SEPC, 0),
        addi(7, 7, 4),
        csr(1, 0, SEPC, 7),
        csr(1, 6, SSCRATCH, 6),
        SRET,
    ];
    // The supervisor returns to the next task.
    let switching = |name, tasks, fence: Option<u32>| {
        let mut handler = vec![
            csr(1, 6, SSCRATCH, 6),
            csr(2, 7, SEPC, 0),
            addi(7, 7, 4),
            csr(1, 0, SEPC, 7),
            ld(7, 18),
            i_type(0x03, 3, 18, 18, 8),
            csr(1, 0, SATP, 7),
        ];
        handler.extend(fence);
        handler.extend([csr(1, 6, SSCRATCH, 6), SRET]);
        Case {
            handler,
            tasks,
            ..Case::new(name, User, &[ld(6, 19), ECALL]).translated()
        }
    };
    let machine_handler = vec![csr(2, 7, MEPC, 0), addi(7, 7, 4), csr(1, 0, MEPC, 7), MRET];
    let read = |register| [csr(2, 6, register, 0)];
    vec![
        Case::new("empty", Supervisor, &[addi(6, 6, 1)]),
        Case {
            handler: supervisor_handler.clone(),
            ..Case::new("ecall u-s-u sv39", User, &[ECALL]).translated()
        },
        Case {
            handler: supervisor_handler.clone(),
            ..Case::new("ecall u-s-u", User, &[ECALL])
        },
        Case {
            handler: supervisor_handler,
            ..Case::new("illegal u-s-u", User, &[UNKNOWN])
        },
        Case {
            handler: machine_handler,
            delegates: false,
            ..Case::new("ecall s-m-s sv39", Supervisor, &[ECALL]).translated()
        },
        switching("switch 2 tasks", 2, None),
        switching("switch 2, sfence", 2, Some(SFENCE_VMA)),
        switching("switch 6 tasks", 6, None),
        switching("switch 32 tasks", 32, None),
        Case::new("fence.i", Supervisor, &[FENCE_I]),
        Case::new("sfence.vma", Supervisor, &[SFENCE_VMA]).translated(),
        Case::new("sfence.vma a5", Supervisor, &[SFENCE_VMA_A5]).translated(),
        Case::new("pause", Supervisor, &[PAUSE]),
        Case::new("cbo.flush sv39", Supervisor, &[CBO_FLUSH_A5]).translated(),
        Case::new("csrr sscratch", Supervisor, &read(SSCRATCH)),
        Case::new("csrr stvec", Supervisor, &read(STVEC)),
        Case::new("csrr scounteren", Supervisor, &read(SCOUNTEREN)),
        Case::new("csrr sip", Supervisor, &read(SIP)),
        Case::new("csrsi sip", Supervisor, &[csr(6, 0, SIP, 2)]),
        Case::new("csrr satp", Supervisor, &read(SATP)).translated(),
        Case::new(
            "csrrw satp",
            Supervisor,
            &[csr(2, 6, SATP, 0), csr(1, 0, SATP, 6)],
        )
        .translated(),
        Case::new(
            "csrc csrs mpp",
            Machine,
            &[csr(3, 0, MSTATUS, 17), csr(2, 0, MSTATUS, 17)],
        ),
        Case::new(
            "mret m-m",
            Machine,
            &[
                csr(2, 0, MSTATUS, 17),
                AUIPC_T1,
                addi(6, 6, 16),
                csr(1, 0, MEPC, 6),
                MRET,
            ],
        ),
        Case::new("csrr medeleg", Machine, &read(MEDELEG)),
        Case::new("csrr misa", Machine, &read(MISA)),
        Case::new("csrr mip", Machine, &read(MIP)),
    ]
}

/// `vsetivli x0, 16 / (8 << sew), e(8 << sew), m1, ta, ma`
fn one_register(sew: u32) -> u32 {
    0b11 << 30 | (3 << 6 | sew << 3) << 20 | (16 >> sew) << 15 | 7 << 12 | 0x57
}

/// Accesses at `a4` to two vector elements, `a6` bytes apart or at the offsets
/// in `v16`. One of them lies in two pages.
fn vector_cases() -> Vec<Case> {
    const DOUBLES: u32 = 14 << 15 | 7 << 12 | 8 << 7;
    const UNMASKED: u32 = 1 << 25;
    const STRIDED: u32 = 0b10 << 26 | UNMASKED | 16 << 20;
    const INDEXED: u32 = 0b01 << 26 | UNMASKED | 16 << 20;
    const LOAD: u32 = 0x07;
    const STORE: u32 = 0x27;
    let case = |name, form, opcode| {
        let body = [one_register(3), form | DOUBLES | opcode];
        Case::new(name, Priv::User, &body)
    };
    vec![
        case("vle64.v", UNMASKED, LOAD),
        case("vle64.v masked", 0, LOAD),
        case("vse64.v masked", 0, STORE),
        case("vlse64.v", STRIDED, LOAD),
        case("vsse64.v", STRIDED, STORE),
        case("vluxei64.v", INDEXED, LOAD),
        case("vsuxei64.v", INDEXED, STORE),
        case("vlseg3e64.v", 2 << 29 | UNMASKED, LOAD),
        case("vsseg3e64.v", 2 << 29 | UNMASKED, STORE),
    ]
}

/// Arithmetic in rounding modes that the host does not use: the ones that an
/// instruction names, and ties away from zero in `frm`.
fn rounding_cases() -> Vec<Case> {
    const AWAY: u32 = 4;
    const DYNAMIC: u32 = 7;
    /// `fa0 = fa1 * fa2 + fa3`
    const FMADD_D: u32 = 13 << 27 | 1 << 25 | 12 << 20 | 11 << 15 | 10 << 7 | 0x43;
    /// Unmasked operation on `v24` and `v25` with the destination `v26`.
    const VECTOR: u32 = 1 << 25 | 24 << 20 | 25 << 15 | 1 << 12 | 26 << 7 | 0x57;
    const VFADD: u32 = VECTOR;
    const VFMUL: u32 = 0b100100 << 26 | VECTOR;
    const VFDIV: u32 = 0b100000 << 26 | VECTOR;
    const VFMACC: u32 = 0b101100 << 26 | VECTOR;
    const VFREDUSUM: u32 = 0b000001 << 26 | VECTOR;
    const TOWARD_ZERO: u32 = 1;
    /// `fa0 = fa1`, converted from binary64 to binary32.
    const FCVT_S_D: u32 = 0x20;
    let scalar = |name, word| Case::new(name, Priv::User, &[word]);
    // The instruction names another mode than `frm` does.
    let mixed = |name, word| Case {
        rounding: TOWARD_ZERO,
        ..Case::new(name, Priv::User, &[word])
    };
    let away = |name, body: &[u32]| Case {
        rounding: AWAY,
        ..Case::new(name, Priv::User, body)
    };
    let vector = |name, word| away(name, &[one_register(3), word]);
    /// `fmv.x.d a1, fa1`, which has too many digits for a binary64 number, and
    /// `fcvt.d.l fa0, a1` or `fcvt.s.l fa0, a1`.
    const MOVE: u32 = 0x71 << 25 | 11 << 15 | 11 << 7 | 0x53;
    let from_integer = |format: u32, rm| [MOVE, float(0x68 | format, 2, rm)];
    vec![
        scalar("fmadd.d rtz", FMADD_D | 1 << 12),
        scalar("fmadd.d rmm", FMADD_D | AWAY << 12),
        scalar("fcvt.s.d rtz", float(FCVT_S_D, 1, TOWARD_ZERO)),
        Case::new("fcvt.d.l rtz", Priv::User, &from_integer(1, TOWARD_ZERO)),
        Case::new("fcvt.s.l rtz", Priv::User, &from_integer(0, TOWARD_ZERO)),
        Case {
            rounding: TOWARD_ZERO,
            ..Case::new(
                "fcvt.d.l rtz/rtz",
                Priv::User,
                &from_integer(1, TOWARD_ZERO),
            )
        },
        Case {
            rounding: TOWARD_ZERO,
            ..Case::new(
                "fcvt.s.l rtz/rtz",
                Priv::User,
                &from_integer(0, TOWARD_ZERO),
            )
        },
        mixed("fsqrt.d rne/rtz", float(0x2d, 0, 0)),
        mixed("fmul.s rne/rtz", float(0x08, 12, 0)),
        mixed("fadd.d rne/rtz", float(0x01, 12, 0)),
        mixed("fadd.d rtz/rtz", float(0x01, 12, TOWARD_ZERO)),
        mixed("fmul.d rup/rtz", float(0x09, 12, 3)),
        mixed("fdiv.d rne/rtz", float(0x0d, 12, 0)),
        mixed("fmadd.d rne/rtz", FMADD_D),
        mixed("fmadd.d rmm/rtz", FMADD_D | AWAY << 12),
        mixed("fcvt.s.d rne/rtz", float(FCVT_S_D, 1, 0)),
        away("fadd.d frm", &[float(0x01, 12, DYNAMIC)]),
        away("fmul.d frm", &[float(0x09, 12, DYNAMIC)]),
        away("fmadd.d frm", &[FMADD_D | DYNAMIC << 12]),
        vector("vfadd.vv frm", VFADD),
        vector("vfmul.vv frm", VFMUL),
        vector("vfdiv.vv frm", VFDIV),
        vector("vfmacc.vv frm", VFMACC),
        vector("vfredusum.vs frm", VFREDUSUM),
        away("vfadd.vv e32 frm", &[one_register(2), VFADD]),
        away("vfmacc.vv e32 frm", &[one_register(2), VFMACC]),
        away("vfadd.vv e16 frm", &[one_register(1), VFADD]),
    ]
}

/// Results at the lower end of the normal range, and elements out of the range
/// of binary16.
fn range_cases() -> Vec<Case> {
    /// The exact product of these is `2^-1022 * (1 - 2^-55.5)`, which rounds to
    /// the smallest normal number.
    const FACTORS: [u64; 2] = [0x1f4a_3174_cbc5_5bb2, 0x20b3_8c0c_8f87_03d1];
    /// The exponents of these are near the ends of the range.
    const LARGE: [u64; 2] = [0x7fd4_3174_cbc5_5bb2, 0x7fc3_8c0c_8f87_03d1];
    const SMALL: [u64; 2] = [0x000a_3174_cbc5_5bb2, 0x0023_8c0c_8f87_03d1];
    /// `v28 = v24 * v25`
    const VFMUL: u32 = 0b100100 << 26 | 1 << 25 | 24 << 20 | 25 << 15 | 1 << 12 | 28 << 7 | 0x57;
    /// `vfncvt.rod.f.f.w v28, v24`
    const TO_ODD: u32 =
        0b010010 << 26 | 1 << 25 | 24 << 20 | 0b10101 << 15 | 1 << 12 | 28 << 7 | 0x57;
    let case = |name, body: &[u32], operands| Case {
        operands,
        ..Case::new(name, Priv::User, body)
    };
    let singles = |low: f32, high: f32| {
        let [low, high] = [low, high].map(|number| u64::from(number.to_bits()));
        [high << 32 | low; 2]
    };
    vec![
        case("fmul.d least", &[float(0x09, 12, 7)], FACTORS),
        case("fmul.d least rtz", &[float(0x09, 12, 1)], FACTORS),
        case("fadd.d most rtz", &[float(0x01, 12, 1)], LARGE),
        case("fdiv.d small rtz", &[float(0x0d, 12, 1)], SMALL),
        case("fsqrt.d small rtz", &[float(0x2d, 0, 1)], SMALL),
        case(
            "fmadd.d small rtz",
            &[12 << 27 | 1 << 25 | 12 << 20 | 11 << 15 | 1 << 12 | 10 << 7 | 0x43],
            SMALL,
        ),
        case(
            "fcvt.s.d end rtz",
            &[float(0x20, 1, 1)],
            [(0.999_999_999 * f64::from(f32::MIN_POSITIVE)).to_bits(), 0],
        ),
        case(
            "fcvt.s.d least rtz",
            &[float(0x20, 1, 1)],
            [1e-40f64.to_bits(), 0],
        ),
        case(
            "fcvt.s.d least rmm",
            &[float(0x20, 1, 4)],
            [1e-40f64.to_bits(), 0],
        ),
        case(
            "fcvt.h.d least rtz",
            &[float(0x22, 1, 1)],
            [1e-6f64.to_bits(), 0],
        ),
        case(
            "fcvt.s.d most rdn",
            &[float(0x20, 1, 2)],
            [1e40f64.to_bits(), 0],
        ),
        case("vfmul.vv least", &[one_register(3), VFMUL], FACTORS),
        case(
            "vfncvt.rod e16",
            &[one_register(1), TO_ODD],
            singles(1.5, 0.1),
        ),
        case(
            "vfncvt.rod e16 inf",
            &[one_register(1), TO_ODD],
            singles(1.5, f32::INFINITY),
        ),
    ]
}

fn unprivileged_cases() -> Vec<Case> {
    const FADD_D: u32 = 0x01;
    const FMUL_D: u32 = 0x09;
    const FDIV_D: u32 = 0x0d;
    const FMIN_D: u32 = 0x15;
    const FMAX: u32 = 1;
    let user = |name, body: &[u32]| Case::new(name, Priv::User, body);
    vec![
        user("fadd.d", &[float(FADD_D, 12, 7)]),
        user("fmul.d", &[float(FMUL_D, 12, 7)]),
        user("fadd.d rtz", &[float(FADD_D, 12, 1)]),
        user("fmul.d rup", &[float(FMUL_D, 12, 3)]),
        user("fdiv.d rdn", &[float(FDIV_D, 12, 2)]),
        user("fadd.d rmm", &[float(FADD_D, 12, 4)]),
        user("fmax.d", &[float(FMIN_D, 12, FMAX)]),
        user("lr.w", &[lr_w(6)]),
        user("sc.w", &[sc_w(6, 0)]),
        user("lr.w sc.w", &[lr_w(6), sc_w(7, 6)]),
    ]
}

fn main() {
    let mut arguments = std::env::args().skip(1);
    let passes = arguments
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1 << 20);
    let wanted = arguments.next();
    let cases = privileged_cases()
        .into_iter()
        .chain(unprivileged_cases())
        .chain(rounding_cases())
        .chain(range_cases())
        .chain(vector_cases());
    for case in cases {
        if wanted.as_ref().is_some_and(|name| name != case.name) {
            continue;
        }
        let least = (0..REPETITIONS)
            .map(|_| run(&case, passes))
            .min_by(|a, b| a.nanoseconds.total_cmp(&b.nanoseconds))
            .expect("at least one repetition");
        println!(
            "{:18} {:8.1} ns  entries {:8} interpreted {:8}",
            case.name, least.nanoseconds, least.entries, least.interpreted
        );
    }
}
