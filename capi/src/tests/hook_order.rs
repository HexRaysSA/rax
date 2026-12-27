//! Engines with hooks execute the code between two hooks in batches, natively in
//! a build with the `jit` feature. The hooks have to see what they see when each
//! instruction runs alone, so every test here compares with an engine that
//! executes single steps.
//!
//! The programs contain a loop with a conditional branch over one instruction, an
//! indirect call, and a function that begins at another address, so that blocks
//! begin behind taken and behind untaken branches, calls and returns. Encodings
//! are from LLVM 23 `llvm-mc`.
//!
//! SAFETY of all blocks here: A test creates its engines, uses them in its own
//! thread, also inside of hooks, and closes them at the end. Hooks receive a
//! pointer to a record that lives longer than the engine.
use super::*;
use crate::arch::{RAX_MODE_ARM, RAX_MODE_THUMB, RAX_MODE_USER};
use crate::hook::{
    MemCb, RAX_HOOK_MEM_FETCH, RAX_HOOK_MEM_READ, RAX_HOOK_MEM_WRITE, RAX_MEM_FETCH, RAX_MEM_READ,
    RAX_MEM_WRITE, rax_hook_add_block, rax_hook_add_mem, rax_hook_del,
};
use crate::run::{RAX_STOP_STOPPED, rax_emu_stop};

/// The program begins here, and its function 64 or 96 bytes later.
const CODE: u64 = 0x1_0000;
/// The word that the loop changes.
const DATA: u64 = 0x1_8000;
const STACK: u64 = 0x1_F000;
/// The longest distance to the next instruction that does not begin a block.
const LONGEST_INSTRUCTION: u64 = 15;

const LAST_REGISTER: usize = 7;

struct Guest {
    name: &'static str,
    arch: RaxArch,
    mode: u32,
    code: Vec<u8>,
    /// The offset of the function from [`CODE`], and its instructions.
    function: (u64, Vec<u8>),
    /// Another first instruction for the function.
    other_entry: Vec<u8>,
    /// Registers with a value at the start.
    inputs: Vec<(i32, u64)>,
    pc: i32,
    /// Registers that the program changes. The first one counts the turns.
    registers: [i32; LAST_REGISTER],
}

fn words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn halfwords(halfwords: &[u16]) -> Vec<u8> {
    halfwords
        .iter()
        .flat_map(|half| half.to_le_bytes())
        .collect()
}

fn x86(mode: u32) -> Guest {
    Guest {
        name: "x86-64",
        arch: RaxArch::X86,
        mode: RAX_MODE_64 | mode,
        code: vec![
            0x31, 0xc0, // xor eax, eax
            0xb9, 0xb8, 0x0b, 0x00, 0x00, // mov ecx, 3000
            0xff, 0xc0, // inc eax
            0xa8, 0x03, // test al, 3
            0x75, 0x03, // jne +3
            0x83, 0xc2, 0x05, // add edx, 5
            0xff, 0xd6, // call rsi
            0x01, 0x07, // add [rdi], eax
            0xff, 0xc9, // dec ecx
            0x75, 0xef, // jne -17
            0xeb, 0xfe, // jmp to itself
        ],
        function: (
            0x40,
            vec![
                0x01, 0xc3, // add ebx, eax
                0xc1, 0xc3, 0x03, // rol ebx, 3
                0xf6, 0xc3, 0x01, // test bl, 1
                0x74, 0x02, // je +2
                0x31, 0xc3, // xor ebx, eax
                0xc3, // ret
            ],
        ),
        other_entry: vec![0x29, 0xc3], // sub ebx, eax
        inputs: vec![(0x106, CODE + 0x40), (0x107, DATA), (0x104, STACK)],
        pc: RIP,
        registers: [0x101, 0x100, 0x102, 0x103, 0x104, 0x106, 0x107],
    }
}

fn arm64(mode: u32) -> Guest {
    Guest {
        name: "AArch64",
        arch: RaxArch::Arm64,
        mode,
        code: words(&[
            0x5281_7702, // mov w2, #3000
            0x1100_0400, // add w0, w0, #1
            0x7200_041f, // tst w0, #3
            0x5400_0041, // b.ne +8
            0x1100_1463, // add w3, w3, #5
            0xd63f_00a0, // blr x5
            0xb940_0086, // ldr w6, [x4]
            0x0b00_00c6, // add w6, w6, w0
            0xb900_0086, // str w6, [x4]
            0x7100_0442, // subs w2, w2, #1
            0x54ff_fee1, // b.ne -36
            0x1400_0000, // b to itself
        ]),
        function: (
            0x40,
            words(&[
                0x0b00_0021, // add w1, w1, w0
                0x1381_0c21, // ror w1, w1, #3
                0x3600_0041, // tbz w1, #0, +8
                0x4a00_0021, // eor w1, w1, w0
                0xd65f_03c0, // ret
            ]),
        ),
        other_entry: words(&[0x4b00_0021]), // sub w1, w1, w0
        inputs: vec![(0x105, CODE + 0x40), (0x104, DATA)],
        pc: 0x11,
        registers: [0x102, 0x100, 0x101, 0x103, 0x104, 0x106, 0x11e],
    }
}

fn arm(mode: u32) -> Guest {
    Guest {
        name: "A32",
        arch: RaxArch::Arm,
        mode: RAX_MODE_ARM | mode,
        code: words(&[
            0xe3a0_2d2f, // mov r2, #3008
            0xe280_0001, // add r0, r0, #1
            0xe310_0003, // tst r0, #3
            0x1a00_0000, // bne +8
            0xe283_3005, // add r3, r3, #5
            0xe12f_ff35, // blx r5
            0xe594_6000, // ldr r6, [r4]
            0xe086_6000, // add r6, r6, r0
            0xe584_6000, // str r6, [r4]
            0xe252_2001, // subs r2, r2, #1
            0x1aff_fff5, // bne -36
            0xeaff_fffe, // b to itself
        ]),
        function: (
            0x40,
            words(&[
                0xe081_1000, // add r1, r1, r0
                0xe1a0_11e1, // ror r1, r1, #3
                0xe311_0001, // tst r1, #1
                0x1021_1000, // eorne r1, r1, r0
                0xe12f_ff1e, // bx lr
            ]),
        ),
        other_entry: words(&[0xe041_1000]), // sub r1, r1, r0
        inputs: vec![(0x105, CODE + 0x40), (0x104, DATA)],
        pc: 0x11,
        registers: [0x102, 0x100, 0x101, 0x103, 0x104, 0x106, 0x13],
    }
}

fn thumb(arch: RaxArch, mode: u32) -> Guest {
    Guest {
        name: "Thumb",
        arch,
        mode: RAX_MODE_THUMB | mode,
        code: halfwords(&[
            0xf640, 0x32b8, // movw r2, #3000
            0x3001, // adds r0, #1
            0xf010, 0x0f03, // tst.w r0, #3
            0xd100, // bne +4
            0x3305, // adds r3, #5
            0x47a8, // blx r5
            0x6826, // ldr r6, [r4]
            0x1836, // adds r6, r6, r0
            0x6026, // str r6, [r4]
            0x3a01, // subs r2, #1
            0xd1f4, // bne -20
            0xe7fe, // b to itself
        ]),
        function: (
            0x40,
            halfwords(&[
                0x1809, // adds r1, r1, r0
                0xea4f, 0x01f1, // ror.w r1, r1, #3
                0x07cf, // lsls r7, r1, #31
                0xd000, // beq +4
                0x4041, // eors r1, r0
                0x4770, // bx lr
            ]),
        ),
        other_entry: halfwords(&[0x1a09]), // subs r1, r1, r0
        inputs: vec![(0x105, CODE + 0x41), (0x104, DATA)],
        pc: 0x11,
        registers: [0x102, 0x100, 0x101, 0x103, 0x104, 0x106, 0x13],
    }
}

fn riscv(mode: u32) -> Guest {
    Guest {
        name: "RV64",
        arch: RaxArch::Riscv64,
        mode,
        code: words(&[
            0x7d00_0393, // li t2, 2000
            0x0015_0513, // addi a0, a0, 1
            0x0035_7e13, // andi t3, a0, 3
            0x000e_1463, // bnez t3, +8
            0x0056_8693, // addi a3, a3, 5
            0x0007_80e7, // jalr a5
            0x0007_2803, // lw a6, 0(a4)
            0x00a8_0833, // add a6, a6, a0
            0x0107_2023, // sw a6, 0(a4)
            0xfff3_8393, // addi t2, t2, -1
            0xfc03_9ee3, // bnez t2, -36
            0x0000_006f, // j to itself
        ]),
        function: (
            0x40,
            words(&[
                0x00a5_85b3, // add a1, a1, a0
                0x0035_9e93, // slli t4, a1, 3
                0x01d5_c5b3, // xor a1, a1, t4
                0x0000_8067, // ret
            ]),
        ),
        other_entry: words(&[0x40a5_85b3]), // sub a1, a1, a0
        inputs: vec![(0x10f, CODE + 0x40), (0x10e, DATA)],
        pc: RISCV_PC,
        registers: [0x107, 0x10a, 0x10b, 0x10d, 0x110, 0x11c, 0x101],
    }
}

fn hexagon() -> Guest {
    Guest {
        name: "Hexagon",
        arch: RaxArch::Hexagon,
        mode: 0,
        code: words(&[
            0x7805_f702, // { r2 = #3000 }
            0xb000_c020, // { r0 = add(r0, #1) }
            0x7600_c066, // { r6 = and(r0, #3) }
            0x7506_c000, // { p0 = cmp.eq(r6, #0) }
            0x5c20_c004, // { if (!p0) jump +8 }
            0xb003_c0a3, // { r3 = add(r3, #5) }
            0x50a5_c000, // { callr r5 }
            0x9184_c007, // { r7 = memw(r4) }
            0xf307_c007, // { r7 = add(r7, r0) }
            0xa184_c700, // { memw(r4) = r7 }
            0xbfe2_ffe2, // { r2 = add(r2, #-1) }
            0x7502_c001, // { p1 = cmp.eq(r2, #0) }
            0x5cff_e1ea, // { if (!p1) jump -44 }
            0x5800_c000, // { jump to itself }
        ]),
        function: (
            0x60,
            words(&[
                0x8c01_4348, // { r8 = asl(r1, #3)
                0xf301_c001, //   r1 = add(r1, r0) }
                0xf161_c801, // { r1 = xor(r1, r8) }
                0x529f_c000, // { jumpr r31 }
            ]),
        ),
        other_entry: words(&[0x8c01_4448]), // asl(r1, #4)
        inputs: vec![(0x105, CODE + 0x60), (0x104, DATA)],
        pc: 0x309,
        registers: [0x102, 0x100, 0x101, 0x103, 0x106, 0x107, 0x108],
    }
}

fn guests() -> Vec<(&'static str, Guest)> {
    vec![
        ("machine", x86(0)),
        ("user", x86(RAX_MODE_USER)),
        ("machine", arm64(0)),
        ("user", arm64(RAX_MODE_USER)),
        ("machine", arm(0)),
        ("user", arm(RAX_MODE_USER)),
        ("machine", thumb(RaxArch::Arm, 0)),
        ("user", thumb(RaxArch::Arm, RAX_MODE_USER)),
        ("Cortex-M", thumb(RaxArch::CortexM, 0)),
        ("machine", riscv(0)),
        ("user", riscv(RAX_MODE_USER)),
        ("machine", hexagon()),
    ]
}

type Registers = [u64; LAST_REGISTER];

/// Kind, address, size and value of a memory access.
type Access = (i32, u64, u32, u64);

/// An instruction, with the state before it.
struct Step {
    pc: u64,
    registers: Registers,
    /// What the instruction does, if the engine has memory hooks.
    accesses: Vec<Access>,
}

const ALL_ACCESSES: u32 = RAX_HOOK_MEM_READ | RAX_HOOK_MEM_WRITE | RAX_HOOK_MEM_FETCH;

extern "C" fn collect(
    _engine: *mut Engine,
    kind: i32,
    address: u64,
    size: u32,
    value: u64,
    user: *mut c_void,
) {
    // SAFETY: `Guest::trace` passes this vector and does not use it while the
    // engine runs.
    let accesses = unsafe { &mut *user.cast::<Vec<Access>>() };
    accesses.push((kind, address, size, value));
}

impl Guest {
    fn open(&self) -> *mut Engine {
        let config = RaxEngineConfig {
            size: std::mem::size_of::<RaxEngineConfig>() as u32,
            arch: self.arch as i32,
            mode: self.mode,
            backend: crate::arch::RAX_BACKEND_DEFAULT,
            mem_base: 0,
            mem_size: 0x2_0000,
            mem_perms: RAX_PROT_ALL,
            flags: 0,
            riscv_ext: 0,
        };
        let mut engine = ptr::null_mut();
        assert_eq!(
            rax_engine_open_config(&config, &mut engine),
            RaxStatus::Ok,
            "{}",
            self.name
        );
        unsafe {
            write(engine, CODE, &self.code);
            write(engine, CODE + self.function.0, &self.function.1);
        }
        self.restart(engine);
        engine
    }

    /// Sets the state before the first instruction.
    fn restart(&self, engine: *mut Engine) {
        unsafe { write(engine, DATA, &[0; 4]) };
        for &register in &self.registers {
            assert_eq!(rax_reg_write_u64(engine, register, 0), RaxStatus::Ok);
        }
        for &(register, value) in &self.inputs {
            assert_eq!(rax_reg_write_u64(engine, register, value), RaxStatus::Ok);
        }
        assert_eq!(rax_reg_write_u64(engine, self.pc, CODE), RaxStatus::Ok);
    }

    fn registers(&self, engine: *mut Engine) -> Registers {
        self.registers
            .map(|register| unsafe { rd_u64(engine, register) })
    }

    /// All instructions, each executed alone.
    fn trace(&self) -> Vec<Step> {
        let engine = self.open();
        let last = CODE + (self.code.len() - self.jump_to_itself()) as u64;
        let mut accesses: Vec<Access> = Vec::new();
        let user = &raw mut accesses;
        let status = rax_hook_add_mem(
            engine,
            ALL_ACCESSES,
            1,
            0,
            Some(collect),
            user.cast(),
            ptr::null_mut(),
        );
        assert!(matches!(status, RaxStatus::Ok | RaxStatus::Unsupported));
        let has_memory_hooks = status == RaxStatus::Ok;
        let mut trace: Vec<Step> = Vec::new();
        loop {
            let pc = unsafe { rd_u64(engine, self.pc) };
            let registers = self.registers(engine);
            if pc != last {
                assert!(trace.len() < 100_000, "{} does not end", self.name);
                let mut executed = 0;
                assert_eq!(rax_emu_step(engine, 1, &mut executed), RaxStatus::Ok);
                assert_eq!(executed, 1, "{} at {pc:#x}", self.name);
            }
            // SAFETY: the engine uses the vector only while it runs.
            let accesses = std::mem::take(unsafe { &mut *user });
            trace.push(Step {
                pc,
                registers,
                accesses,
            });
            if pc == last {
                break;
            }
            if has_memory_hooks {
                // Long Thumb instructions have a fetch for each halfword.
                let mut next = pc;
                let accesses = &trace[trace.len() - 1].accesses;
                for fetch in accesses.iter().filter(|access| access.0 == RAX_MEM_FETCH) {
                    assert_eq!(fetch.1, next, "{} at {pc:#x}", self.name);
                    next += u64::from(fetch.2);
                }
                assert_ne!(next, pc, "{} at {pc:#x}: no fetch", self.name);
            }
        }
        rax_engine_close(engine);
        assert!(trace.len() > 20_000, "{} ends early", self.name);
        trace
    }

    /// The address behind the instruction that sets the counter.
    fn loop_head(&self) -> u64 {
        CODE + if self.arch == RaxArch::X86 { 7 } else { 4 }
    }

    /// The length of the last instruction.
    fn jump_to_itself(&self) -> usize {
        let is_short = self.arch == RaxArch::X86 || self.mode & RAX_MODE_THUMB != 0;
        if is_short { 2 } else { 4 }
    }
}

/// A sequence of numbers that is the same in each run (xorshift64*).
pub(super) struct Random(pub(super) u64);

impl Random {
    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub(super) fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit as u64) as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Event {
    /// The index of the hook.
    hook: usize,
    pc: u64,
    registers: Registers,
    /// What a memory hook reports, which it does behind the instruction.
    access: Option<Access>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Block,
    Code,
    /// The kinds of accesses.
    Memory(u32),
}

#[derive(Debug)]
struct Hook {
    kind: Kind,
    first: u64,
    last: u64,
}

impl Hook {
    fn matches(&self, address: u64) -> bool {
        self.first > self.last || (self.first..=self.last).contains(&address)
    }

    fn reports(&self, (kind, address, ..): Access) -> bool {
        let bit = match kind {
            RAX_MEM_READ => RAX_HOOK_MEM_READ,
            RAX_MEM_WRITE => RAX_HOOK_MEM_WRITE,
            _ => RAX_HOOK_MEM_FETCH,
        };
        matches!(self.kind, Kind::Memory(types) if types & bit != 0) && self.matches(address)
    }
}

struct Log {
    guest: *const Guest,
    events: Vec<Event>,
    /// The engine stops when the log has this length.
    limit: usize,
}

struct Observer {
    log: *mut Log,
    hook: usize,
}

impl Observer {
    /// # Safety
    ///
    /// `user` is an observer whose log nobody uses.
    unsafe fn log(user: *mut c_void, engine: *mut Engine, access: Option<Access>) {
        // SAFETY: the caller guarantees it.
        let observer = unsafe { &*user.cast::<Observer>() };
        // SAFETY: as above. The log keeps its guest alive.
        let (log, guest) = unsafe { (&mut *observer.log, &*(*observer.log).guest) };
        log.events.push(Event {
            hook: observer.hook,
            pc: unsafe { rd_u64(engine, guest.pc) },
            registers: guest.registers(engine),
            access,
        });
        if log.events.len() >= log.limit {
            assert_eq!(rax_emu_stop(engine), RaxStatus::Ok);
        }
    }
}

extern "C" fn observe(engine: *mut Engine, pc: u64, _size: u32, user: *mut c_void) {
    // SAFETY: `check_random_runs` keeps the observers and the log until it has
    // removed the hooks, and calls the engine on one thread.
    unsafe {
        let guest = &*(*(*user.cast::<Observer>()).log).guest;
        assert_eq!(pc, rd_u64(engine, guest.pc));
        Observer::log(user, engine, None);
    }
}

extern "C" fn observe_access(
    engine: *mut Engine,
    kind: i32,
    address: u64,
    size: u32,
    value: u64,
    user: *mut c_void,
) {
    // SAFETY: as in `observe`.
    unsafe { Observer::log(user, engine, Some((kind, address, size, value))) };
}

struct Limits {
    until: Option<u64>,
    count: u64,
    events: usize,
}

/// What a run from `position` has to report: the events, the reason for its end
/// and the position there.
fn expected_run(
    trace: &[Step],
    mut position: usize,
    hooks: &[Hook],
    limits: &Limits,
) -> (Vec<Event>, i32, usize) {
    let mut events = Vec::new();
    let mut executed = 0;
    let mut is_block_head = true;
    loop {
        let step = &trace[position];
        let pc = step.pc;
        if events.len() >= limits.events {
            return (events, RAX_STOP_STOPPED, position);
        }
        if limits.until == Some(pc) {
            return (events, RAX_STOP_UNTIL, position);
        }
        if executed == limits.count {
            return (events, RAX_STOP_COUNT, position);
        }
        for kind in [Kind::Block, Kind::Code] {
            if kind == Kind::Block && !is_block_head {
                continue;
            }
            for (hook, observed) in hooks.iter().enumerate() {
                if observed.kind == kind && observed.matches(pc) {
                    events.push(Event {
                        hook,
                        pc,
                        registers: step.registers,
                        access: None,
                    });
                }
            }
            if events.len() >= limits.events {
                return (events, RAX_STOP_STOPPED, position);
            }
        }
        position += 1;
        executed += 1;
        let next = &trace[position];
        for &access in &step.accesses {
            for (hook, observed) in hooks.iter().enumerate() {
                if observed.reports(access) {
                    events.push(Event {
                        hook,
                        pc: next.pc,
                        registers: next.registers,
                        access: Some(access),
                    });
                }
            }
        }
        is_block_head = next.pc < pc || next.pc > pc + LONGEST_INSTRUCTION;
    }
}

fn random_hooks(random: &mut Random, trace: &[Step]) -> Vec<Hook> {
    let mut hooks = Vec::new();
    let mut add = |random: &mut Random, kind, first, lengths: [u64; 7]| {
        let last = first + lengths[random.below(lengths.len())];
        let is_everywhere = random.below(24) == 0;
        let (first, last) = if is_everywhere { (1, 0) } else { (first, last) };
        hooks.push(Hook { kind, first, last });
    };
    for (kind, limit) in [(Kind::Block, 3), (Kind::Code, 4)] {
        for _ in 0..random.below(limit) {
            let first = trace[random.below(trace.len())].pc;
            add(random, kind, first, [0, 0, 0, 1, 4, 12, 40]);
        }
    }
    let has_memory_hooks = !trace[0].accesses.is_empty();
    if has_memory_hooks && random.below(2) == 0 {
        for _ in 0..1 + random.below(2) {
            // Addresses in and around the word and the stack slot that the
            // program uses, or its instructions.
            let types = [
                RAX_HOOK_MEM_READ,
                RAX_HOOK_MEM_WRITE,
                RAX_HOOK_MEM_READ | RAX_HOOK_MEM_WRITE,
                RAX_HOOK_MEM_FETCH,
                ALL_ACCESSES,
            ][random.below(5)];
            let first = if types == RAX_HOOK_MEM_FETCH {
                trace[random.below(trace.len())].pc
            } else {
                [DATA, DATA, DATA - 8, DATA + 4, STACK - 8, STACK - 0x1000][random.below(6)]
            };
            add(random, Kind::Memory(types), first, [0, 0, 3, 7, 8, 9, 40]);
        }
    }
    hooks
}

fn add_hooks(engine: *mut Engine, hooks: &[Hook], observers: &[Observer]) -> Vec<u32> {
    hooks
        .iter()
        .zip(observers)
        .map(|(hook, observer)| {
            let (first, last) = (hook.first, hook.last);
            let user = std::ptr::from_ref(observer).cast_mut().cast();
            let mut id = 0;
            let status = match hook.kind {
                Kind::Block => {
                    rax_hook_add_block(engine, first, last, Some(observe), user, &mut id)
                }
                Kind::Code => rax_hook_add_code(engine, first, last, Some(observe), user, &mut id),
                Kind::Memory(types) => {
                    let callback = Some(observe_access as MemCb);
                    rax_hook_add_mem(engine, types, first, last, callback, user, &mut id)
                }
            };
            assert_eq!(status, RaxStatus::Ok);
            id
        })
        .collect()
}

/// Runs `guest` with random hooks and limits, and returns the number of events.
fn check_random_runs(mode: &str, guest: &Guest, random: &mut Random) -> usize {
    const RUNS: usize = 80;
    let trace = guest.trace();
    let engine = guest.open();
    let mut position = 0;
    let mut events = 0;
    for run in 0..RUNS {
        // Each count fits into the rest of the trace.
        if position + 3_001 >= trace.len() {
            guest.restart(engine);
            position = 0;
        }
        let hooks = random_hooks(random, &trace);
        let limits = Limits {
            until: (random.below(3) == 0).then(|| trace[random.below(trace.len())].pc),
            count: 1 + random.below(3_000) as u64,
            events: if random.below(4) == 0 {
                1 + random.below(60)
            } else {
                usize::MAX
            },
        };
        let (expected, reason, end) = expected_run(&trace, position, &hooks, &limits);

        let mut log = Log {
            guest,
            events: Vec::new(),
            limit: limits.events,
        };
        let log_pointer = &raw mut log;
        let observers: Vec<_> = (0..hooks.len())
            .map(|hook| Observer {
                log: log_pointer,
                hook,
            })
            .collect();
        let ids = add_hooks(engine, &hooks, &observers);
        let pc = unsafe { rd_u64(engine, guest.pc) };
        let status = rax_emu_start(
            engine,
            pc,
            limits.until.unwrap_or(RAX_NO_ADDR),
            0,
            limits.count,
        );
        let place = format!(
            "{} {mode} run {run} from {pc:#x} with {hooks:x?}",
            guest.name
        );
        assert_eq!(status, RaxStatus::Ok, "{place}");
        for id in ids {
            assert_eq!(rax_hook_del(engine, id), RaxStatus::Ok);
        }

        let mut exit = ExitInfo::none();
        assert_eq!(rax_emu_last_exit(engine, &mut exit), RaxStatus::Ok);
        for (index, (seen, expected)) in log.events.iter().zip(&expected).enumerate() {
            assert_eq!(seen, expected, "{place}, event {index}");
        }
        assert_eq!(log.events.len(), expected.len(), "{place}");
        assert_eq!(exit.reason, reason, "{place}");
        assert_eq!(exit.value, (end - position) as u64, "{place}");
        let state = (unsafe { rd_u64(engine, guest.pc) }, guest.registers(engine));
        assert_eq!(state, (trace[end].pc, trace[end].registers), "{place}");
        events += expected.len();
        position = end;
    }
    rax_engine_close(engine);
    events
}

#[test]
fn hooks_of_batches_see_what_hooks_of_single_steps_see() {
    let mut random = Random(0x5eed_0000_0000_0011);
    for (mode, guest) in guests() {
        let events = check_random_runs(mode, &guest, &mut random);
        assert!(events > 2_000, "{} {mode}: {events} events", guest.name);
    }
}

/// Changes the first instruction of the function in each call.
struct Patcher {
    guest: *const Guest,
    calls: usize,
}

impl Patcher {
    fn patch(&mut self, engine: *mut Engine) {
        // SAFETY: the guest outlives the runs of its engines.
        let guest = unsafe { &*self.guest };
        self.calls += 1;
        let entry = if self.calls % 2 == 1 {
            &guest.other_entry
        } else {
            &guest.function.1[..guest.other_entry.len()]
        };
        unsafe { write(engine, CODE + guest.function.0, entry) };
    }
}

extern "C" fn patch(engine: *mut Engine, _pc: u64, _size: u32, user: *mut c_void) {
    // SAFETY: the test keeps the patcher until its engine is closed.
    unsafe { (*user.cast::<Patcher>()).patch(engine) };
}

/// The code of a function changes while the caller has already been executed
/// natively, and has to change for the next call.
#[test]
fn a_hook_that_writes_code_changes_the_next_call() {
    const STEPS: u64 = 12_000;
    for (mode, guest) in guests() {
        // Two addresses, so that the engine has more than one stop address.
        let stops = [guest.loop_head(), CODE + guest.function.0 + 0x20];

        let single = guest.open();
        let mut patcher = Patcher {
            guest: &guest,
            calls: 0,
        };
        for _ in 0..STEPS {
            if stops.contains(&unsafe { rd_u64(single, guest.pc) }) {
                patcher.patch(single);
            }
            assert_eq!(rax_emu_step(single, 1, ptr::null_mut()), RaxStatus::Ok);
        }

        let batched = guest.open();
        let mut hooked = Patcher {
            guest: &guest,
            calls: 0,
        };
        let user = (&raw mut hooked).cast();
        for stop in stops {
            let mut id = 0;
            assert_eq!(
                rax_hook_add_code(batched, stop, stop, Some(patch), user, &mut id),
                RaxStatus::Ok
            );
        }
        assert_eq!(
            rax_emu_start(batched, CODE, RAX_NO_ADDR, 0, STEPS),
            RaxStatus::Ok
        );
        assert!(patcher.calls > 500, "{} {mode}", guest.name);
        assert_eq!(hooked.calls, patcher.calls, "{} {mode}", guest.name);
        assert_eq!(
            guest.registers(batched),
            guest.registers(single),
            "{} {mode}",
            guest.name
        );
        rax_engine_close(single);
        rax_engine_close(batched);
    }
}

/// What the caller changes between two short runs is there in the next one, also
/// if runs too short for native code are in between.
#[test]
fn changes_between_short_runs_take_effect() {
    const STEPS: usize = 12_000;
    let mut random = Random(0x5eed_0000_0000_0013);
    for (mode, guest) in guests() {
        let engines = [guest.open(), guest.open()];
        let [batched, single] = engines;
        let mut patchers = [0, 0].map(|calls| Patcher {
            guest: &guest,
            calls,
        });
        let mut executed = 0;
        let mut compare = |count: usize, what: &str| {
            let status = rax_emu_step(batched, count as u64, ptr::null_mut());
            assert_eq!(status, RaxStatus::Ok, "{} {mode} {what}", guest.name);
            for _ in 0..count {
                assert_eq!(rax_emu_step(single, 1, ptr::null_mut()), RaxStatus::Ok);
            }
            executed += count;
            let state = |engine| unsafe { (rd_u64(engine, guest.pc), guest.registers(engine)) };
            assert_eq!(
                state(batched),
                state(single),
                "{} {mode} {what} at {executed}",
                guest.name
            );
            executed
        };
        while compare(1 + random.below(60), "short") < STEPS {
            match random.below(12) {
                0 => {
                    for (patcher, engine) in patchers.iter_mut().zip(engines) {
                        patcher.patch(engine);
                    }
                }
                1 => {
                    let value = random.next() as u8;
                    engines.map(|engine| unsafe { write(engine, DATA, &[value]) });
                }
                2 => {
                    let mut byte = 0;
                    let status = rax_mem_read(batched, DATA, &mut byte, 1);
                    assert_eq!(status, RaxStatus::Ok);
                }
                3 => {
                    compare(700, "long");
                }
                4 => {
                    // Not the stack pointer or a register with an address.
                    let register = guest.registers[random.below(4)];
                    let value = random.next() & 0xffff_ffff;
                    for engine in engines {
                        let status = rax_reg_write_u64(engine, register, value);
                        assert_eq!(status, RaxStatus::Ok, "{}", guest.name);
                    }
                }
                _ => {}
            }
        }
        if guest.mode & RAX_MODE_USER != 0 {
            // The loop stores to the page.
            for engine in engines {
                let status = rax_mem_protect(engine, DATA & !0xfff, 0x1000, RAX_PROT_READ);
                assert_eq!(status, RaxStatus::Ok);
            }
            let mut done = 0;
            let mut last = ExitInfo::none();
            let batched_status = rax_emu_step(batched, 1000, &mut done);
            assert!(done < 1000, "{} stores to a read-only page", guest.name);
            assert_eq!(rax_emu_last_exit(batched, &mut last), RaxStatus::Ok);
            for _ in 0..done {
                assert_eq!(rax_emu_step(single, 1, ptr::null_mut()), RaxStatus::Ok);
            }
            let single_status = rax_emu_step(single, 1, ptr::null_mut());
            assert_eq!(batched_status, single_status, "{}", guest.name);
            assert_eq!(guest.registers(batched), guest.registers(single));
            assert_ne!(last.reason, RAX_STOP_COUNT, "{}", guest.name);
        }
        for engine in engines {
            rax_engine_close(engine);
        }
    }
}

extern "C" fn ignore(_engine: *mut Engine, _pc: u64, _size: u32, _user: *mut c_void) {}

extern "C" fn ignore_access(
    _engine: *mut Engine,
    _kind: i32,
    _address: u64,
    _size: u32,
    _value: u64,
    _user: *mut c_void,
) {
}

/// Prints the speed of engines whose hooks are on addresses that the loop does
/// not reach, and of one with a block hook at the head of the loop.
#[test]
#[ignore = "measurement"]
fn speed_of_engines_with_hooks() {
    const INSTRUCTIONS: u64 = 20_000_000;
    let never = CODE + 0x4000;
    for (mode, guest) in guests() {
        let loop_head = guest.loop_head();
        let turn = guest.trace().len() as u64 - 1;
        let data = Kind::Memory(RAX_HOOK_MEM_READ | RAX_HOOK_MEM_WRITE);
        for (name, hooks) in [
            ("no hook", vec![]),
            ("1 code hook", vec![(Kind::Code, never, never)]),
            (
                "2 code hooks",
                vec![
                    (Kind::Code, never, never),
                    (Kind::Code, never + 0x100, never + 0x100),
                ],
            ),
            ("block hook", vec![(Kind::Block, never, never)]),
            (
                "block hook in the loop",
                vec![(Kind::Block, loop_head, loop_head)],
            ),
            ("every block", vec![(Kind::Block, 1, 0)]),
            ("memory hook", vec![(data, DATA + 0x2000, DATA + 0x2007)]),
            (
                "memory hook in the page",
                vec![(data, DATA + 0x100, DATA + 0x107)],
            ),
            ("memory hook in the loop", vec![(data, DATA, DATA + 3)]),
            ("every access", vec![(data, 1, 0)]),
        ] {
            let engine = guest.open();
            let mut is_supported = true;
            for (kind, first, last) in hooks {
                let user = ptr::null_mut();
                let mut id = 0;
                let status = match kind {
                    Kind::Block => {
                        rax_hook_add_block(engine, first, last, Some(ignore), user, &mut id)
                    }
                    Kind::Code => {
                        rax_hook_add_code(engine, first, last, Some(ignore), user, &mut id)
                    }
                    Kind::Memory(types) => {
                        let callback = Some(ignore_access as MemCb);
                        rax_hook_add_mem(engine, types, first, last, callback, user, &mut id)
                    }
                };
                is_supported &= status == RaxStatus::Ok;
            }
            if !is_supported {
                rax_engine_close(engine);
                continue;
            }
            let start = std::time::Instant::now();
            let mut executed = 0;
            while executed < INSTRUCTIONS && start.elapsed().as_secs() < 2 {
                guest.restart(engine);
                let status = rax_emu_start(engine, CODE, RAX_NO_ADDR, 0, turn);
                assert_eq!(status, RaxStatus::Ok);
                executed += turn;
            }
            let rate = executed as f64 / start.elapsed().as_secs_f64() / 1e6;
            println!("{:8} {mode:8} {name:23} {rate:8.1} M/s", guest.name);
            rax_engine_close(engine);
        }
    }
}

/// Prints how long a run takes for which the caller writes the arguments, the stack
/// pointer and the PC, as for the call of a guest function.
#[test]
#[ignore = "measurement"]
fn speed_of_guest_calls() {
    for (mode, guest) in guests() {
        let engine = guest.open();
        guest.restart(engine);
        for count in [20, 200, 2000] {
            let mut runs = 0;
            let start = std::time::Instant::now();
            while start.elapsed().as_millis() < 300 {
                for &(register, value) in guest.inputs.iter().chain([&(guest.pc, CODE)]) {
                    let status = rax_reg_write_u64(engine, register, value);
                    assert_eq!(status, RaxStatus::Ok);
                }
                let status = rax_emu_step(engine, count, ptr::null_mut());
                assert_eq!(status, RaxStatus::Ok);
                runs += 1;
            }
            let time = start.elapsed().as_nanos() as f64 / runs as f64;
            println!(
                "{:8} {mode:8} {count:5} instructions {time:8.0} ns/call",
                guest.name
            );
        }
        rax_engine_close(engine);
    }
}

/// Prints how fast runs of a few instructions are, each of which is a call, with
/// and without a change of the memory in front of each run.
#[test]
#[ignore = "measurement"]
fn speed_of_short_runs() {
    for (mode, guest) in guests() {
        let turn = guest.trace().len() as u64 - 1;
        let engine = guest.open();
        let cases = [1, 4, 8, 12, 16, 24, 32, 64, 128, 512, 4096];
        for count in cases {
            let times = [false, true].map(|changes| {
                let mut runs = 0;
                let start = std::time::Instant::now();
                while start.elapsed().as_millis() < 200 {
                    guest.restart(engine);
                    for _ in 0..turn / count {
                        if changes {
                            unsafe { write(engine, STACK + 0x800, &[0]) };
                        }
                        let status = rax_emu_step(engine, count, ptr::null_mut());
                        assert_eq!(status, RaxStatus::Ok);
                    }
                    runs += turn / count;
                }
                start.elapsed().as_nanos() as f64 / runs as f64
            });
            println!(
                "{:8} {mode:8} {count:5} instructions {:8.0} ns/run {:8.0} ns/run with changes",
                guest.name, times[0], times[1]
            );
        }
        rax_engine_close(engine);
    }
}
