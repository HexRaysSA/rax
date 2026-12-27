//! Host time of single instructions and privilege round trips in native slices.
//!
//! usage: instruction_time [PASSES] [NAME]
//!
//! Every line reports the time of one pass through a loop with the instructions,
//! the entries into native code and the instructions that the interpreter
//! executed. `empty` is the time of the loop itself.

use std::time::Instant;

use rax_isa_riscv::{NativeOutcome, RiscVCpu, SliceOptions};
use rax_model_riscv::{FlatMemory, Isa, MemResult, Memory, Priv, RiscVConfig, RiscVExit};

const CODE: u64 = 0x1000;
const HANDLER: u64 = 0x2000;
const TABLE: u64 = 0x3000;
const DATA: u64 = 0x8000;
/// Virtual address of physical address 0 in user mode.
const USER: u64 = 1 << 30;
/// Address behind the memory. An access ends the run.
const OUTSIDE: u64 = 1 << 29;
const REPETITIONS: usize = 5;

const ECALL: u32 = 0x0000_0073;
const SRET: u32 = 0x1020_0073;
const MRET: u32 = 0x3020_0073;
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
}

struct Case {
    name: &'static str,
    body: Vec<u32>,
    /// Code at the trap vectors of both privileges.
    handler: Vec<u32>,
    privilege: Priv,
    /// Sv39 with a supervisor and a user mapping of all memory.
    translated: bool,
    /// The supervisor handles traps of user mode.
    delegates: bool,
}

impl Case {
    fn new(name: &'static str, privilege: Priv, body: &[u32]) -> Self {
        Self {
            name,
            body: body.to_vec(),
            handler: Vec::new(),
            privilege,
            translated: false,
            delegates: true,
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
    cpu.csr_write(STVEC as u16, HANDLER).unwrap();
    cpu.csr_write(MTVEC as u16, HANDLER).unwrap();
    if case.delegates {
        cpu.csr_write(MEDELEG as u16, 0xb1ff).unwrap();
    }
    cpu.set_x(5, passes);
    cpu.set_x(15, DATA);
    cpu.set_x(31, OUTSIDE);
    for (register, value) in [(11, 1.5f64), (12, 0.1), (13, 3.25)] {
        cpu.set_f(register, value.to_bits());
    }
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
            NativeOutcome::Boundary => continue,
            NativeOutcome::Interpret => cpu.step(),
            NativeOutcome::Exit(exit) => exit,
        };
        match exit {
            RiscVExit::Continue => {}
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
        interpreted: stats.interpreter_fallbacks,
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
    let machine_handler = vec![csr(2, 7, MEPC, 0), addi(7, 7, 4), csr(1, 0, MEPC, 7), MRET];
    let read = |register| [csr(2, 6, register, 0)];
    vec![
        Case::new("empty", Supervisor, &[addi(6, 6, 1)]),
        Case {
            handler: supervisor_handler.clone(),
            ..Case::new("ecall u-s-u sv39", User, &[ECALL]).translated()
        },
        Case {
            handler: supervisor_handler,
            ..Case::new("ecall u-s-u", User, &[ECALL])
        },
        Case {
            handler: machine_handler,
            delegates: false,
            ..Case::new("ecall s-m-s sv39", Supervisor, &[ECALL]).translated()
        },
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
        Case::new("csrr medeleg", Machine, &read(MEDELEG)),
        Case::new("csrr misa", Machine, &read(MISA)),
        Case::new("csrr mip", Machine, &read(MIP)),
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
    let cases = privileged_cases().into_iter().chain(unprivileged_cases());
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
