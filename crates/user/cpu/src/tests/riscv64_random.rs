//! Random RV64 processes whose mappings, permissions and code change between
//! runs, compared with the interpreter after every run.

use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use rax_core::error::MemoryAccessKind;
use rax_isa_riscv::RiscVConfig;
use rax_user_core::mm::{
    AddressSpace, Backing, Mapping, MmError, PAGE_SIZE, Perms, SharedObject, SpaceConfig,
};

use super::riscv64_threads::{addi, bnez, i_type};
use super::{RvExit, RvUserCpu};

const SEED: u64 = 0xb_000b;
const PROGRAMS: u64 = 60;
const RUNS: usize = 60;

/// Two pages of code, which a shared object can back as well.
const CODE: u64 = 0x1_0000;
const FUNCTIONS: u64 = CODE + PAGE_SIZE;
/// A function whose second instruction crosses into the page of [`FUNCTIONS`].
const CROSSING: u64 = FUNCTIONS - 4;
const DATA: u64 = 0x2_0000;
const DATA_PAGES: u64 = 5;
const CODE_PAGES: u64 = 2;
/// A writable mapping of the code in the shared object.
const ALIAS: u64 = 0x3_0000;
/// Pages of the shared object. The first ones have the code, and only
/// instructions with a `FENCE.I` after them write there.
const OBJECT_PAGES: u64 = 4;

const FENCE_I: u32 = 0x0000_100f;
const ECALL: u32 = 0x0000_0073;
const EBREAK: u32 = 0x0010_0073;
const RET: u32 = 0x0000_8067;

// Registers with a fixed role. x5 to x8 are scratch registers, x9 counts loops,
// x10 to x12 are pointers and x18 to x20 their first values.
const POINTERS: u32 = 10;
const PATCH_POINTER: u32 = 15;
const PATCH: u32 = 16;
const STRIDE: u32 = 17;
const BASES: u32 = 18;
const FUNCTION: u32 = 21;

const READ_WRITE: Perms = Perms::READ.union(Perms::WRITE);
const PERMISSIONS: [Perms; 6] = [
    READ_WRITE,
    READ_WRITE,
    Perms::READ,
    Perms::WRITE,
    Perms::all(),
    Perms::empty(),
];
const CODE_PERMISSIONS: [Perms; 5] = [
    Perms::READ.union(Perms::EXEC),
    Perms::all(),
    Perms::all(),
    Perms::EXEC,
    READ_WRITE,
];

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, bound: u64) -> u64 {
        (self.next() >> 8) % bound
    }

    fn pick<T: Copy>(&mut self, choices: &[T]) -> T {
        choices[self.below(choices.len() as u64) as usize]
    }

    fn scratch(&mut self) -> u32 {
        5 + self.below(4) as u32
    }

    fn pointer(&mut self) -> u32 {
        POINTERS + self.below(3) as u32
    }
}

fn store(opcode: u32, funct3: u32, rs2: u32, rs1: u32, imm: i32) -> u32 {
    let imm = imm as u32;
    (imm >> 5 & 0x7f) << 25 | rs2 << 20 | rs1 << 15 | funct3 << 12 | (imm & 0x1f) << 7 | opcode
}

fn atomic(funct5: u32, order: u32, width: u32, rd: u32, rs1: u32, rs2: u32) -> u32 {
    funct5 << 27 | order << 25 | rs2 << 20 | rs1 << 15 | width << 12 | rd << 7 | 0x2f
}

/// `blt x0, rs, offset`.
fn bgtz(rs: u32, offset: i32) -> u32 {
    bnez(0, offset) & !(7 << 12) | 4 << 12 | rs << 20
}

/// `vsetivli` and a load or store of v8 with the unit, first-fault or strided
/// addressing mode.
fn vector(random: &mut Random) -> Vec<u32> {
    // Width field of the access and the same element width in `vtype`.
    let (width, element) = random.pick(&[(0, 0), (5, 1), (6, 2), (7, 3)]);
    let count = 1 + random.below(16) as u32;
    let grouping = random.below(2) as u32;
    let configure = 0b11 << 30 | (element << 3 | grouping) << 20 | count << 15 | 7 << 12 | 0x57;
    let addressing = random.pick(&[0, 0, 0b10000 << 20, 0b10 << 26 | STRIDE << 20]);
    // Stores have no first-fault form.
    let is_load = addressing == 0b10000 << 20 || random.below(2) == 0;
    let opcode = if is_load { 0x07 } else { 0x27 };
    let access = addressing | 1 << 25 | random.pointer() << 15 | width << 12 | 8 << 7 | opcode;
    // vadd.vi v8, v8, 1
    let add = 1 << 25 | 8 << 20 | 1 << 15 | 0b011 << 12 | 8 << 7 | 0x57;
    vec![configure, access, add]
}

/// A sequence without branches to other ones.
fn item(random: &mut Random) -> Vec<u32> {
    let (value, other) = (random.scratch(), random.scratch());
    let pointer = random.pointer();
    let offset = random.below(49) as i32 - 24;
    match random.below(20) {
        0..=3 => vec![i_type(0x03, random.below(7) as u32, value, pointer, offset)],
        4..=6 => vec![store(0x23, random.below(4) as u32, value, pointer, offset)],
        7 => vec![i_type(0x07, 1 + random.below(3) as u32, 1, pointer, offset)],
        8 => vec![store(0x27, 1 + random.below(3) as u32, 1, pointer, offset)],
        9 => {
            let operation = random.pick(&[0, 1, 4, 5, 8, 12, 16, 20, 24, 28]);
            let (order, width) = (random.below(4) as u32, 2 + random.below(2) as u32);
            vec![atomic(operation, order, width, value, pointer, other)]
        }
        10 => {
            let width = 2 + random.below(2) as u32;
            let between = random.pick(&[
                addi(value, value, 1),
                store(0x23, 2, value, pointer, 0),
                store(0x23, 2, value, POINTERS, 8),
            ]);
            vec![
                atomic(0b00010, 0, width, value, pointer, 0),
                between,
                atomic(0b00011, 0, width, other, pointer, value),
            ]
        }
        11 | 12 => vector(random),
        13 => vec![addi(value, other, offset)],
        14 => vec![addi(
            pointer,
            pointer,
            random.pick(&[-64, -8, -3, -1, 1, 4, 8]),
        )],
        15 => vec![addi(pointer, pointer - POINTERS + BASES, 0)],
        16 => vec![store(0x23, 2, PATCH, PATCH_POINTER, 0), FENCE_I],
        17 => vec![i_type(0x67, 0, 1, FUNCTION + random.below(2) as u32, 0)],
        18 => {
            // cbo.zero (pointer)
            let zero_block = 4 << 20 | pointer << 15 | 2 << 12 | 0x0f;
            vec![random.pick(&[zero_block, ECALL, EBREAK, 0, FENCE_I])]
        }
        // add value, value, other
        _ => vec![other << 20 | value << 15 | value << 7 | 0x33],
    }
}

/// The bytes of both code pages, and the offsets at which patches and threads
/// may start.
fn code(random: &mut Random) -> (Vec<u8>, Vec<u64>) {
    let mut words = vec![addi(9, 0, 12)];
    let mut starts = vec![0];
    for _ in 0..10 + random.below(40) {
        let here = 4 * words.len() as u64;
        match random.below(7) {
            // Repeats earlier items.
            0 => {
                let first = starts.len().saturating_sub(1 + random.below(6) as usize);
                words.push(addi(9, 9, -1));
                words.push(bgtz(9, starts[first] as i32 - here as i32 - 4));
            }
            1 => {
                let skipped = item(random);
                words.push(bnez(random.scratch(), 4 + 4 * skipped.len() as i32));
                words.extend(skipped);
            }
            _ => words.extend(item(random)),
        }
        starts.push(here);
    }
    // Endless. beq x0, x0, start
    words.push(bnez(0, -4 * words.len() as i32) & !(7 << 12));
    let mut bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    assert!(bytes.len() < (CROSSING - CODE) as usize);
    bytes.resize((CROSSING - CODE) as usize, 0);
    // c.addi x7, 1
    bytes.extend(0x0385u16.to_le_bytes());
    for word in [addi(8, 8, 3), i_type(0x03, 3, 5, POINTERS, 0), RET] {
        bytes.extend(word.to_le_bytes());
    }
    bytes.resize((FUNCTIONS + 64 - CODE) as usize, 0);
    for word in [addi(6, 6, 1), store(0x23, 3, 6, POINTERS, 0), RET] {
        bytes.extend(word.to_le_bytes());
    }
    bytes.resize((CODE_PAGES * PAGE_SIZE) as usize, 0);
    (bytes, starts)
}

/// What a system call of some thread, or another process, does before a run.
#[derive(Clone, Copy, Debug)]
enum Change {
    Protect(u64, Perms),
    Map(u64, Perms),
    /// Map a page of the object, optionally with a private copy on write.
    MapObject(u64, Perms, u64, bool),
    Unmap(u64),
    Discard(u64),
    Move(u64, u64),
    /// Write regardless of permissions, as a debugger does.
    Write(u64, u32),
    /// The thread was told that code or mappings changed.
    Refresh,
    /// The thread continues as a clone.
    Clone,
}

#[derive(Clone, Copy, Debug)]
struct Run {
    thread: usize,
    budget: u64,
    change: Option<Change>,
    /// Make the page of a data access that failed usable, or skip the access.
    repairs: bool,
}

struct Process {
    code: Vec<u8>,
    data: Vec<u8>,
    /// The object backs the code at first.
    shares_code: bool,
    /// The threads take part in the reclamation of memory, as in `rax-user`.
    participates: bool,
    /// First registers and PC of each thread.
    threads: Vec<(Vec<(u8, u64)>, u64)>,
    runs: Vec<Run>,
}

impl Process {
    fn new(random: &mut Random) -> Self {
        let (code, starts) = code(random);
        let start = |random: &mut Random| CODE + random.pick(&starts);
        let data_page = |random: &mut Random| DATA + random.below(DATA_PAGES) * PAGE_SIZE;
        let threads = (0..1 + random.below(2)).map(|_| {
            let mut registers = Vec::new();
            for index in 0..3 {
                let base = data_page(random) + random.pick(&[0, 0, 8, 64, 0xffc, 0x1000 - 16]);
                registers.push((POINTERS + index, base));
                registers.push((BASES + index, base));
            }
            let patched = start(random) - CODE;
            let view = random.pick(&[CODE, ALIAS]);
            registers.extend([
                (PATCH_POINTER, view + patched),
                (PATCH, u64::from(addi(6, 6, random.below(9) as i32))),
                (STRIDE, random.pick(&[8, 0, 1, 1024, 8u64.wrapping_neg()])),
                (FUNCTION, CROSSING),
                (FUNCTION + 1, FUNCTIONS + 64),
            ]);
            let registers = registers.into_iter();
            let registers = registers.map(|(register, value)| (register as u8, value));
            (registers.collect(), start(random))
        });
        let threads: Vec<_> = threads.collect();
        let count = threads.len() as u64;
        let runs = (0..RUNS).map(|_| Run {
            thread: random.below(count) as usize,
            budget: match random.below(4) {
                0 => 1 + random.below(4),
                1 => 1 + random.below(100),
                _ => 1 + random.below(5000),
            },
            change: (random.below(2) == 0).then(|| Self::change(random, &starts)),
            repairs: random.below(3) == 0,
        });
        Self {
            runs: runs.collect(),
            threads,
            data: (0..OBJECT_PAGES * PAGE_SIZE)
                .map(|_| random.next() as u8)
                .collect(),
            shares_code: random.below(3) == 0,
            participates: random.below(2) == 0,
            code,
        }
    }

    fn change(random: &mut Random, starts: &[u64]) -> Change {
        let data_page = |random: &mut Random| DATA + random.below(DATA_PAGES) * PAGE_SIZE;
        let code_page = |random: &mut Random| CODE + random.below(CODE_PAGES) * PAGE_SIZE;
        match random.below(18) {
            0..=2 => Change::Protect(data_page(random), random.pick(&PERMISSIONS)),
            3 => Change::Protect(code_page(random), random.pick(&CODE_PERMISSIONS)),
            4 => Change::Map(data_page(random), random.pick(&PERMISSIONS)),
            5 | 6 => Change::MapObject(
                data_page(random),
                random.pick(&PERMISSIONS),
                CODE_PAGES + random.below(OBJECT_PAGES - CODE_PAGES),
                random.below(2) == 0,
            ),
            7 => {
                let page = random.below(CODE_PAGES);
                let permissions = random.pick(&CODE_PERMISSIONS);
                let copies = random.below(2) == 0;
                Change::MapObject(CODE + page * PAGE_SIZE, permissions, page, copies)
            }
            8 => Change::Unmap(data_page(random)),
            9 => Change::Discard(data_page(random)),
            10 => Change::Move(data_page(random), data_page(random)),
            11 | 12 => {
                let address = data_page(random) + 4 * random.below(1024);
                Change::Write(address, random.next() as u32)
            }
            13 => Change::Write(CODE + random.pick(starts), addi(7, 7, 5)),
            14 => Change::Unmap(code_page(random)),
            15 => Change::Clone,
            _ => Change::Refresh,
        }
    }

    fn space(&self) -> (AddressSpace, Arc<SharedObject>) {
        let space = AddressSpace::new(SpaceConfig {
            va_limit: 1 << 32,
            arena_bytes: 8 << 20,
            reserved_phys: Vec::new(),
        })
        .unwrap();
        let object = SharedObject::anonymous(OBJECT_PAGES * PAGE_SIZE).unwrap();
        object.write_all_at(0, &self.data).unwrap();
        object.write_all_at(0, &self.code).unwrap();
        let object = Arc::new(object);
        for page in 0..CODE_PAGES {
            let alias = ALIAS + page * PAGE_SIZE;
            map_object(&space, &object, alias, READ_WRITE, page, false).unwrap();
            let address = CODE + page * PAGE_SIZE;
            if self.shares_code {
                map_object(&space, &object, address, Perms::all(), page, false).unwrap();
            } else {
                self.map_code(&space, address);
            }
        }
        for page in 0..DATA_PAGES {
            let address = DATA + page * PAGE_SIZE;
            space
                .map(address, PAGE_SIZE, Mapping::anonymous(READ_WRITE))
                .unwrap();
            // Another page stays unpopulated until its first access.
            if page % 2 == 0 {
                let bytes = &self.data[(page as usize % 4) * 0x1000..][..0x1000];
                space.write(address, bytes).unwrap();
            }
        }
        (space, object)
    }

    fn map_code(&self, space: &AddressSpace, page: u64) {
        let mapping = Mapping::anonymous(Perms::all());
        space.map(page, PAGE_SIZE, mapping).unwrap();
        let bytes = &self.code[(page - CODE) as usize..][..PAGE_SIZE as usize];
        space.write(page, bytes).unwrap();
    }

    /// What the threads and the owner of the process observe after each run.
    fn run(&self, native: bool) -> (Vec<Observation>, u64) {
        let (space, object) = self.space();
        let participant = self.participates.then(|| space.ebr_domain().register());
        let threads = self.threads.iter().map(|(registers, pc)| {
            let mut cpu = RvUserCpu::new(&space, RiscVConfig::rv64gc());
            for &(register, value) in registers {
                cpu.core_mut().set_x(register, value);
            }
            cpu.core_mut().set_pc(*pc);
            cpu.set_jit(native);
            cpu
        });
        let mut threads: Vec<_> = threads.collect();
        let mut executions = 0;
        let observations = self.runs.iter().map(|run| {
            let cpu = &mut threads[run.thread];
            let changed = match run.change {
                None => Ok(()),
                Some(Change::Refresh) => {
                    cpu.refresh_native_code();
                    Ok(())
                }
                Some(Change::Clone) => {
                    executions += cpu.core().jit_stats().native_executions;
                    *cpu = cpu.clone_thread();
                    Ok(())
                }
                Some(change) => apply(&space, &object, change),
            };
            let pin = participant.as_ref().map(|participant| participant.pin());
            let exit = cpu.run(run.budget);
            drop(pin);
            let observation = Observation {
                changed,
                registers: registers(cpu),
                pages: pages(&space),
                exit,
            };
            self.resolve(&space, cpu, &observation.exit, run.repairs);
            observation
        });
        let observations = observations.collect();
        for cpu in &threads {
            executions += cpu.core().jit_stats().native_executions;
        }
        (observations, executions)
    }

    /// Continue as the personality would after `exit`.
    fn resolve(&self, space: &AddressSpace, cpu: &mut RvUserCpu, exit: &RvExit, repairs: bool) {
        match exit {
            RvExit::Yield => {}
            RvExit::Fault(fault) if fault.access == MemoryAccessKind::Fetch => {
                self.map_code(space, fault.addr & !(PAGE_SIZE - 1));
            }
            RvExit::Fault(fault)
                if repairs && (DATA..DATA + DATA_PAGES * PAGE_SIZE).contains(&fault.addr) =>
            {
                let page = fault.addr & !(PAGE_SIZE - 1);
                if space.protect(page, PAGE_SIZE, READ_WRITE).is_err() {
                    let mapping = Mapping::anonymous(READ_WRITE);
                    space.map(page, PAGE_SIZE, mapping).unwrap();
                }
            }
            RvExit::Internal(error) => panic!("{error}"),
            // Every instruction that can end a run has 4 bytes.
            _ => {
                let next = cpu.pc() + 4;
                cpu.core_mut().set_pc(next);
            }
        }
    }
}

fn map_object(
    space: &AddressSpace,
    object: &Arc<SharedObject>,
    address: u64,
    perms: Perms,
    page: u64,
    copies: bool,
) -> Result<(), MmError> {
    let mut mapping = Mapping::anonymous(perms);
    mapping.backing = Backing::Shared {
        object: object.clone(),
        offset: page * PAGE_SIZE,
    };
    if copies {
        return space.map_copy_on_write(address, PAGE_SIZE, mapping);
    }
    mapping.shared = true;
    space.map(address, PAGE_SIZE, mapping)
}

fn apply(space: &AddressSpace, object: &Arc<SharedObject>, change: Change) -> Result<(), String> {
    match change {
        Change::Protect(page, perms) => space.protect(page, PAGE_SIZE, perms),
        Change::Map(page, perms) => space.map(page, PAGE_SIZE, Mapping::anonymous(perms)),
        Change::MapObject(address, perms, page, copies) => {
            map_object(space, object, address, perms, page, copies)
        }
        Change::Unmap(page) => space.unmap(page, PAGE_SIZE),
        Change::Discard(page) => space.discard(page, PAGE_SIZE),
        Change::Move(from, to) => space.remap(from, PAGE_SIZE, to),
        Change::Write(address, word) => {
            let result = space.write_raw(address, &word.to_le_bytes());
            return result.map_err(|fault| format!("{fault:?}"));
        }
        Change::Refresh | Change::Clone => Ok(()),
    }
    .map_err(|error| error.to_string())
}

fn registers(cpu: &RvUserCpu) -> String {
    let core = cpu.core();
    let integers: Vec<u64> = (0..32).map(|index| core.x(index)).collect();
    let vectors: Vec<_> = (0..32).map(|index| core.vreg(index)).collect();
    let mut hasher = DefaultHasher::new();
    vectors.hash(&mut hasher);
    format!(
        "pc {:x} x {integers:x?} f1 {:x} fcsr {:x} vl {} vtype {:x} vstart {} v {:x} instret {}",
        cpu.pc(),
        core.f(1),
        core.fcsr(),
        core.vl(),
        core.vtype(),
        core.vstart(),
        hasher.finish(),
        core.instret(),
    )
}

/// A digest of every populated page.
fn pages(space: &AddressSpace) -> Vec<Option<u64>> {
    let code = (0..CODE_PAGES).map(|page| CODE + page * PAGE_SIZE);
    let data = (0..DATA_PAGES).map(|page| DATA + page * PAGE_SIZE);
    code.chain(data)
        .map(|address| {
            space.is_resident(address).then(|| {
                let mut bytes = vec![0; PAGE_SIZE as usize];
                space.read_raw(address, &mut bytes).unwrap();
                let mut hasher = DefaultHasher::new();
                bytes.hash(&mut hasher);
                hasher.finish()
            })
        })
        .collect()
}

#[derive(Debug, PartialEq, Eq)]
struct Observation {
    changed: Result<(), String>,
    exit: RvExit,
    registers: String,
    pages: Vec<Option<u64>>,
}

fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |value| value.parse().unwrap())
}

/// `RAX_RISCV_JIT_SEED` and `RAX_RISCV_JIT_PROGRAMS` replace the first seed and
/// the number of programs.
#[test]
fn random_processes_match_direct_execution() {
    let first = setting("RAX_RISCV_JIT_SEED", SEED);
    let mut executions = 0;
    let mut exits = BTreeMap::<&str, u64>::new();
    for index in 0..setting("RAX_RISCV_JIT_PROGRAMS", PROGRAMS) {
        let seed = first
            .wrapping_add(index)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            | 1;
        let process = Process::new(&mut Random(seed));
        let (native, entries) = process.run(true);
        let (direct, _) = process.run(false);
        executions += entries;
        for (index, (native, direct)) in native.iter().zip(&direct).enumerate() {
            assert!(
                native == direct,
                "seed {seed:#x}, run {index} {:x?}\nof {:x?}\nnative {native:x?}\ndirect \
                 {direct:x?}\nthreads {:x?}",
                process.runs[index],
                &process.runs[..index],
                process.threads,
            );
            let name = match &direct.exit {
                RvExit::Ecall { .. } => "ecall",
                RvExit::Ebreak { .. } => "ebreak",
                RvExit::Illegal { .. } => "illegal",
                RvExit::Misaligned { .. } => "misaligned",
                RvExit::Yield => "yield",
                RvExit::Internal(_) => "internal",
                RvExit::Fault(fault) => match fault.access {
                    MemoryAccessKind::Read => "read fault",
                    MemoryAccessKind::Write => "write fault",
                    MemoryAccessKind::Fetch => "fetch fault",
                },
            };
            *exits.entry(name).or_default() += 1;
        }
    }
    println!("seed {first:#x}: {executions} native executions, {exits:?}");
    assert!(executions > 0);
    for name in [
        "ecall",
        "ebreak",
        "illegal",
        "misaligned",
        "yield",
        "read fault",
        "write fault",
        "fetch fault",
    ] {
        assert!(exits.contains_key(name), "no run ended with {name}");
    }
}
