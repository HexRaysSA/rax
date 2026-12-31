//! Stores to compiled code that nobody reports to the CPU, on both hosts.
//!
//! The owner of a CPU can store to the guest memory directly while the CPU does
//! not run, for example to load a program. The guest has to execute the new
//! code behind its next serializing instruction.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Barrier, Mutex};

use rax_contracts::{VCpu, VcpuExit};
use rax_core::sync::kick::{BackendKick, VcpuKick};
use rax_memory::code_pages::CodePageDirectory;
#[cfg(target_arch = "aarch64")]
use rax_memory::ordering::HostOrdering;
use rax_memory::reservations::DeviceMemory;
use vm_memory::{Bytes, GuestAddress, GuestMemory, GuestMemoryMmap};

use super::batches::repeats_native_code;
use super::census::machine::{Machine, Mode};
use super::level_changes::runtime_changes;
use super::*;

const HLT: u8 = 0xF4;
/// Present, writable, user-accessible, accessed and dirty 2 MiB page.
const LARGE_PAGE: u64 = 0xE7;
/// Linear address of the first physical page behind [`LARGE_PAGE`] in
/// [`ALIAS_ENTRY`].
const ALIAS: u64 = 511 * 0x20_0000;
const ALIAS_ENTRY: u64 = 0x3000 + 511 * 8;

const PAGE: u64 = 0x1000;
const MAIN: u64 = 0x10_0000;
const PASSES: u32 = 2000;

/// Places of a function relative to the pages. The operand of its MOV is the
/// first byte of a page in the last two of them.
const FUNCTIONS: [(&str, u64); 4] = [
    ("the page of the caller", MAIN + 0x200),
    ("another page", MAIN + 3 * PAGE + 0x20),
    ("two pages", MAIN + 5 * PAGE - 3),
    ("two pages, one with the operand", MAIN + 7 * PAGE - 1),
];
/// Distance of the operand from the start of the function: MOV EAX, imm32
/// behind as many NOP as are necessary.
const FUNCTION_LENGTH: usize = 9;

/// Serializing instructions with everything that they need. They keep RSI, R15
/// and RSP.
const SERIALIZING: [(&str, &[u8]); 14] = [
    // MOV RAX, CR3; MOV CR3, RAX.
    ("mov cr3", &[0x0F, 0x20, 0xD8, 0x0F, 0x22, 0xD8]),
    // MOV RAX, CR0; MOV CR0, RAX.
    ("mov cr0", &[0x0F, 0x20, 0xC0, 0x0F, 0x22, 0xC0]),
    ("invlpg of the code", &[0x41, 0x0F, 0x01, 0x3E]),
    ("invlpg of other data", &[0x0F, 0x01, 0x3B]),
    // MOV EAX, 2; INVPCID RAX, [RBX].
    ("invpcid", &[0xB8, 2, 0, 0, 0, 0x66, 0x0F, 0x38, 0x82, 0x03]),
    ("cpuid", &CPUID),
    ("serialize", &[0x0F, 0x01, 0xE8]),
    ("wbinvd", &[0x0F, 0x09]),
    ("invd", &[0x0F, 0x08]),
    // SGDT [RBX]; LGDT [RBX].
    ("lgdt", &[0x0F, 0x01, 0x03, 0x0F, 0x01, 0x13]),
    // SIDT [RBX]; LIDT [RBX].
    ("lidt", &[0x0F, 0x01, 0x0B, 0x0F, 0x01, 0x1B]),
    // XOR EAX, EAX; LLDT AX.
    ("lldt", &[0x31, 0xC0, 0x0F, 0x00, 0xD0]),
    // XOR EAX, EAX; MOV DR0, RAX.
    ("mov dr0", &[0x31, 0xC0, 0x0F, 0x23, 0xC0]),
    // MOV ECX, C0000102h; RDMSR; WRMSR.
    (
        "wrmsr",
        &[0xB9, 0x02, 0x01, 0x00, 0xC0, 0x0F, 0x32, 0x0F, 0x30],
    ),
];

/// XOR EAX, EAX; CPUID.
const CPUID: [u8; 4] = [0x31, 0xC0, 0x0F, 0xA2];

/// Descriptors of the code and the data segment of [`Machine`], for [`IRET`], and
/// of the same segments with DPL 3 in the other order.
const GDT: u64 = 0x5000;
const GDT_LIMIT: u16 = 0x27;
const KERNEL_CODE: u16 = 0x08;
const PROGRAM_DATA: u16 = 0x1B;
const PROGRAM_CODE: u16 = 0x23;

fn write_descriptors(memory: &GuestMemoryMmap) {
    let descriptors = [
        0x00AF_9B00_0000_FFFFu64,
        0x00CF_9300_0000_FFFF,
        0x00CF_F300_0000_FFFF,
        0x00AF_FB00_0000_FFFF,
    ];
    memory
        .write_obj(descriptors, GuestAddress(GDT + 8))
        .unwrap();
}

/// MOV RAX, RSP; PUSH 10h; PUSH RAX; PUSHFQ; PUSH 8; LEA RCX, [RIP+3]; PUSH
/// RCX; IRETQ.
const IRET: [u8; 19] = [
    0x48, 0x89, 0xE0, 0x6A, 0x10, 0x50, 0x9C, 0x6A, 0x08, 0x48, 0x8D, 0x0D, 0x03, 0x00, 0x00, 0x00,
    0x51, 0x48, 0xCF,
];

/// SYSCALL of a program whose kernel is [`SYSTEM_CALL_HANDLER`].
const SYSTEM_CALL: [u8; 2] = [0x0F, 0x05];
/// TEST R10D, R10D; JNZ behind HLT; HLT; MOV RAX, RSP; PUSH 1Bh; PUSH RAX; PUSH
/// R11; PUSH 23h; PUSH RCX; IRETQ. The program halts with R10D = 0.
const SYSTEM_CALL_HANDLER: [u8; 19] = [
    0x45, 0x85, 0xD2, 0x75, 0x01, 0xF4, 0x48, 0x89, 0xE0, 0x6A, 0x1B, 0x50, 0x41, 0x53, 0x6A, 0x23,
    0x51, 0x48, 0xCF,
];

/// How the pages of the memory are mapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pages {
    Large,
    Small,
    /// Small pages that a load of CR3 keeps in the TLB.
    Global,
}

/// Page table of [`map_small_pages`].
pub(super) const PAGE_TABLE: u64 = 0x7000;

/// Map the first 2 MiB with pages of 4 KiB.
pub(super) fn map_small_pages(machine: &Machine, is_global: bool) {
    const PAGE_DIRECTORY: u64 = 0x3000;
    const GLOBAL: u64 = 1 << 8;
    let memory = &machine.memory;
    for index in 0..512 {
        // Present, writable, accessed and dirty.
        let entry = (index * PAGE) | 0x63 | if is_global { GLOBAL } else { 0 };
        let address = GuestAddress(PAGE_TABLE + index * 8);
        memory.write_obj(entry, address).unwrap();
    }
    let entry = PAGE_TABLE | 0x63;
    memory
        .write_obj(entry, GuestAddress(PAGE_DIRECTORY))
        .unwrap();
}

/// A caller that starts with `prelude` and calls a function in a loop.
struct Program {
    machine: Machine,
    /// Address of the byte that the function returns.
    operand: u64,
    function: u64,
}

impl Program {
    fn new(prelude: &[u8], function: u64, pages: Pages) -> Self {
        const CR4_PGE: u64 = 1 << 7;
        let machine = Machine::new(Mode::Long);
        let mut program = Self {
            machine,
            operand: 0,
            function,
        };
        let machine = &mut program.machine;
        if pages != Pages::Large {
            map_small_pages(machine, pages == Pages::Global);
        }
        // NOP brings the operand to the start of a page.
        let next_page = (function | (PAGE - 1)) + 1;
        let padding = if next_page - function < FUNCTION_LENGTH as u64 {
            (next_page - function - 1) as usize
        } else {
            0
        };
        program.operand = function + padding as u64 + 1;
        // MOV EAX, 2; ADD R15, RAX; RET.
        let body = [0xB8, 2, 0, 0, 0, 0x49, 0x01, 0xC7, 0xC3];
        let code = [&vec![0x90; padding][..], &body].concat();
        let write = |code: &[u8], address: u64| {
            let address = GuestAddress(address);
            machine.memory.write_slice(code, address).unwrap();
        };
        write(&code, function);

        // The prelude; MOV ESI, PASSES; L: CALL function; DEC ESI; JNZ L; HLT.
        let mut main = prelude.to_vec();
        main.push(0xBE);
        main.extend(PASSES.to_le_bytes());
        let call = MAIN + main.len() as u64;
        main.push(0xE8);
        main.extend((function.wrapping_sub(call + 5) as u32).to_le_bytes());
        main.extend([0xFF, 0xCE, 0x75, 0xF7, HLT]);
        write(&main, MAIN);
        write_descriptors(&machine.memory);
        write(&[0; 64], machine.mode.data());

        machine.cpu.regs.rip = MAIN;
        let sregs = &mut machine.cpu.sregs;
        (sregs.gdt.base, sregs.gdt.limit) = (GDT, GDT_LIMIT);
        if pages == Pages::Global {
            sregs.cr4 |= CR4_PGE;
        }
        program
    }

    /// Run until the guest halts, and return what the function has returned on
    /// average.
    fn run(&mut self) -> f64 {
        let data = self.machine.mode.data();
        let cpu = &mut self.machine.cpu;
        cpu.halted = false;
        cpu.regs.rip = MAIN;
        cpu.regs.rbx = data;
        cpu.regs.r14 = self.function;
        cpu.regs.r15 = 0;
        while !cpu.halted {
            // The run loop also returns `Hlt` at the end of a time slice.
            let exit = cpu.run().unwrap();
            assert!(matches!(exit, VcpuExit::Hlt), "{exit:?}");
        }
        cpu.regs.r15 as f64 / f64::from(PASSES)
    }

    /// The region of the function.
    fn region(&self) -> Option<Arc<JitRegion>> {
        let cpu = &self.machine.cpu;
        let key = cpu.jit_cache_key(self.function);
        cpu.jit_cache.get(&key).cloned().flatten()
    }

    /// Store `value` as an owner that does not know the CPU.
    fn change_operand(&self, value: u8) {
        let address = GuestAddress(self.operand);
        self.machine.memory.write_obj(value, address).unwrap();
    }
}

/// Regions of the region table, regions that native code enters by itself and
/// regions in two pages observe a store behind every serializing instruction.
#[test]
fn serializing_instructions_complete_stores_from_outside() {
    let iret: (&str, &[u8]) = ("iretq", &IRET);
    for (name, prelude) in SERIALIZING.into_iter().chain([iret]) {
        for (place, function) in FUNCTIONS {
            for pages in [Pages::Large, Pages::Small, Pages::Global] {
                let label = format!("{name}, function in {place}, {pages:?} pages");
                let mut program = Program::new(prelude, function, pages);
                assert_eq!(program.run(), 2.0, "{label}");
                let region = program.region();
                assert!(region.is_some(), "{label}: no native code");
                for value in [3, 4] {
                    program.change_operand(value);
                    assert_eq!(program.run(), f64::from(value), "{label}");
                }
            }
        }
    }
}

/// The comparison finds the same code and keeps the region.
#[test]
fn serializing_instructions_keep_regions_with_the_same_code() {
    for (name, prelude) in SERIALIZING {
        let mut program = Program::new(prelude, FUNCTIONS[2].1, Pages::Small);
        program.run();
        let region = program.region().unwrap();
        // Another byte of the page is not code of the region.
        let other = GuestAddress(program.function & !(PAGE - 1));
        program.machine.memory.write_obj(0x90u8, other).unwrap();
        assert_eq!(program.run(), 2.0, "{name}");
        assert!(
            Arc::ptr_eq(&region, &program.region().unwrap()),
            "{name}: compiled again"
        );
    }
}

/// An owner that reports its stores costs no comparison, and the guest observes
/// the stores of its devices.
#[test]
fn an_owner_that_reports_its_stores_needs_no_comparison() {
    for reports in [false, true] {
        let mut program = Program::new(&CPUID, FUNCTIONS[1].1, Pages::Small);
        let device = DeviceMemory::new(program.machine.memory.clone());
        program.machine.cpu.set_owner_reports_stores(reports);
        for _ in 0..2 {
            // A new page with code is compared once more, for stores of peers.
            assert_eq!(program.run(), 2.0);
        }
        let checks = |program: &Program| {
            let cpu = &program.machine.cpu;
            cpu.mmu.jit_exec_validation_key(&cpu.sregs)
        };
        let before = checks(&program);
        assert!(before.is_some());
        assert_eq!(program.run(), 2.0);
        assert_eq!(checks(&program) == before, reports, "reports: {reports}");

        for value in [3, 4] {
            device.write(program.operand, &[value]).unwrap();
            assert_eq!(program.run(), f64::from(value), "reports: {reports}");
        }
    }
}

/// The region table is empty while a debugger is attached. A store of the guest
/// at that time still has to reach the regions that native code enters by itself.
#[cfg(feature = "debug")]
#[test]
fn stores_under_a_debugger_change_the_code_behind_it() {
    for (place, function) in FUNCTIONS {
        let mut program = Program::new(&[], function, Pages::Small);
        assert_eq!(program.run(), 2.0, "{place}");
        for value in [3, 4] {
            let cpu = &mut program.machine.cpu;
            cpu.set_debugger_active(true);
            let sregs = cpu.sregs.clone();
            cpu.mmu.write_u8(program.operand, value, &sregs).unwrap();
            cpu.drain_smc();
            cpu.set_debugger_active(false);
            assert_eq!(program.run(), f64::from(value), "{place}");
        }
    }
}

/// Executes its program when a CPU reports a store of 3 to
/// [`Self::REPORTED`]. That CPU is still in the middle of the store.
struct Peer {
    memory: Arc<GuestMemoryMmap>,
    program: Mutex<Program>,
    /// How often the program runs. From the second time on, its CPUID comes
    /// behind the compilation.
    runs: u32,
    has_run: AtomicBool,
}

impl Peer {
    /// Counts as code of somebody else, so that every store is reported.
    const REPORTED: GuestAddress = GuestAddress(MAIN + 10 * PAGE);
}

impl BackendKick for Peer {
    fn kick_backend(&self) {
        let value: u8 = self.memory.read_obj(Self::REPORTED).unwrap();
        // The program causes notifications as well.
        if value == 3 && !self.has_run.swap(true, Relaxed) {
            let mut program = self.program.lock().unwrap();
            for _ in 0..self.runs {
                assert_eq!(program.run(), 2.0);
            }
            assert!(program.region().is_some(), "no native code");
        }
    }
}

/// Native code stores through a translation that it has looked up before another
/// CPU has compiled the code in that page. It does not know yet that it has to
/// report the store, but the other CPU observes it behind CPUID. A CPUID in front
/// of the store must not count as the last one that needs a comparison.
#[test]
fn stores_beside_the_compilation_of_a_peer_reach_its_code() {
    const WRITER: GuestAddress = GuestAddress(MAIN + 9 * PAGE);
    // L: CMP ESI, 1; SETE AL; ADD AL, 2; MOV [RCX], AL; MOV [RBX], AL; DEC ESI;
    // JNZ L; HLT. The last pass stores 3, the others store 2.
    const CODE: [u8; 17] = [
        0x83, 0xFE, 0x01, 0x0F, 0x94, 0xC0, 0x04, 0x02, 0x88, 0x01, 0x88, 0x03, 0xFF, 0xCE, 0x75,
        0xF0, HLT,
    ];

    let cases = [1, 2].map(|runs| FUNCTIONS.map(|function| (runs, function)));
    for (runs, (place, function)) in cases.into_iter().flatten() {
        let mut program = Program::new(&CPUID, function, Pages::Small);
        program.machine.cpu.set_owner_reports_stores(true);
        let memory = Arc::clone(&program.machine.memory);
        memory.write_slice(&CODE, WRITER).unwrap();
        let mut writer = Machine::with_memory(Mode::Long, Arc::clone(&memory));
        writer.cpu.regs.rip = WRITER.0;
        writer.cpu.regs.rbx = program.operand;
        writer.cpu.regs.rcx = Peer::REPORTED.0;
        writer.cpu.regs.rsi = u64::from(PASSES);

        let pages = CodePageDirectory::for_memory(&memory);
        let reported = memory.get_host_address(Peer::REPORTED).unwrap();
        pages.mark_code_page(reported as usize, None);
        let peer = Arc::new(Peer {
            memory,
            program: Mutex::new(program),
            runs,
            has_run: AtomicBool::new(false),
        });
        let kick = Arc::new(VcpuKick::new());
        kick.set_backend(Some(peer.clone()));
        pages.register_kick(&kick);

        while !writer.cpu.halted {
            let exit = writer.cpu.run().unwrap();
            assert!(matches!(exit, VcpuExit::Hlt), "{exit:?}");
        }
        assert!(peer.has_run.load(Relaxed), "{place}");
        let result = peer.program.lock().unwrap().run();
        assert_eq!(result, 3.0, "{place}, {runs} runs beside the store");
    }
}

/// Replaces a number in the code of a CPU while that one is in the middle of its
/// store of [`Self::PASS`] to [`Peer::REPORTED`].
struct Author {
    device: DeviceMemory,
    number: u64,
    has_stored: AtomicBool,
}

impl Author {
    const PASS: u32 = PASSES / 2;
}

impl BackendKick for Author {
    fn kick_backend(&self) {
        let mut pass = [0; 4];
        self.device.read(Peer::REPORTED.0, &mut pass).unwrap();
        // Its own store causes a notification as well.
        if u32::from_le_bytes(pass) == Self::PASS && !self.has_stored.swap(true, Relaxed) {
            self.device.write(self.number, &[3]).unwrap();
        }
    }
}

/// Native code does not look for requests between its store and the serializing
/// instruction, but has to execute the new code behind it.
#[test]
fn a_reported_store_reaches_the_code_behind_a_serializing_instruction() {
    check_reported_store(true);
    #[cfg(target_arch = "x86_64")]
    check_reported_store(false);
}

/// On x86-64 hosts, `chains_calls` selects whether a region ends at a CALL or
/// runs the callee through a helper.
fn check_reported_store(chains_calls: bool) {
    let iret: (&str, &[u8]) = ("iretq", &IRET);
    let (_, function) = FUNCTIONS[1];
    for (name, instruction) in SERIALIZING.into_iter().chain([iret]) {
        for (place, serializes_in_callee, is_number_in_callee) in [
            ("the same region", false, false),
            ("the callee", false, true),
            ("the caller", true, false),
        ] {
            let mut program = Program::new(&[], function, Pages::Small);
            let memory = Arc::clone(&program.machine.memory);
            let write = |code: &[u8], address: u64| {
                memory.write_slice(code, GuestAddress(address)).unwrap();
            };
            // MOV ESI, PASSES; L: MOV [R12], ESI
            let mut code = vec![0xBE];
            code.extend(PASSES.to_le_bytes());
            let start = code.len();
            code.extend([0x41, 0x89, 0x34, 0x24]);
            if serializes_in_callee {
                // The serializing instruction; RET
                write(&[instruction, &[0xC3]].concat(), function);
            } else {
                code.extend(instruction);
            }
            if serializes_in_callee || is_number_in_callee {
                // CALL function
                let next = MAIN + code.len() as u64 + 5;
                code.push(0xE8);
                code.extend((function.wrapping_sub(next) as u32).to_le_bytes());
            }
            let number = if is_number_in_callee {
                program.operand
            } else {
                // MOV EAX, 2; ADD R15, RAX
                code.extend([0xB8, 2, 0, 0, 0, 0x49, 0x01, 0xC7]);
                MAIN + code.len() as u64 - 7
            };
            // DEC ESI; JNZ L; HLT
            code.extend([0xFF, 0xCE, 0x75]);
            code.push((start as u8).wrapping_sub(code.len() as u8 + 1));
            code.push(HLT);
            write(&code, MAIN);

            let pages = CodePageDirectory::for_memory(&memory);
            let reported = memory.get_host_address(Peer::REPORTED).unwrap();
            pages.mark_code_page(reported as usize, None);
            let kick = Arc::new(VcpuKick::new());
            kick.set_backend(Some(Arc::new(Author {
                device: DeviceMemory::new(memory),
                number,
                has_stored: AtomicBool::new(false),
            })));
            pages.register_kick(&kick);

            let cpu = &mut program.machine.cpu;
            cpu.set_owner_reports_stores(true);
            cpu.regs.r12 = Peer::REPORTED.0;
            #[cfg(target_arch = "x86_64")]
            cpu.set_jit_chained_calls(chains_calls);
            #[cfg(target_arch = "aarch64")]
            {
                // The author stores once, so the interpreter cannot repeat a run
                // from the code in front of its store.
                cpu.jit_host.verify = false;
            }
            let result = program.run();
            assert_eq!(
                result, 2.5,
                "{name}, code in {place}, chains calls: {chains_calls}"
            );
        }
    }
}

/// What the CPU that stores does between two stores.
#[derive(Clone, Copy, Debug)]
enum Pause {
    /// It counts to 5000.
    Count,
    /// It waits until the other CPU has executed the last store.
    Answer,
    /// It waits until the other CPU has made enough passes to compile its loop
    /// again. The next store then comes while native code runs.
    Passes,
}

/// How the CPU of [`stale_results`] stores to the code of the other one.
#[derive(Clone, Copy, Debug)]
struct Writer {
    /// Added to the address of the code.
    mapping: u64,
    pause: Pause,
}

/// Two CPUs run at the same time. One stores the numbers 1 to `VERSIONS` into
/// the function at `function` and after each of them to a variable. The other
/// one loads the variable, executes `serializing` and calls the function, as in
/// the algorithm for cross-modifying code (Intel SDM Vol. 3A, "Handling Self- and
/// Cross-Modifying Code"). Without a function, the MOV of the number follows
/// behind `serializing`, in one region with CPUID. With [`SYSTEM_CALL`], the
/// reader is a program at CPL 3, and the IRETQ of its kernel serializes. Returns
/// how often the number was older than the variable.
fn stale_results(function: Option<u64>, writer: Writer, serializing: &[u8]) -> u64 {
    const VERSIONS: u8 = 100;
    const HANDLER: u64 = MAIN + 13 * PAGE;
    const VARIABLE: u64 = MAIN + 11 * PAGE;
    const ANSWER: u64 = VARIABLE + 0x100;
    const PASSES: u64 = VARIABLE + 0x180;
    const WRITER: u64 = MAIN + 9 * PAGE;
    /// Passes of the reader behind the last store.
    const MORE_PASSES: u64 = 3000;
    let absolute =
        |opcode: &[u8], address: u64| [opcode, &[0x25], &(address as u32).to_le_bytes()].concat();
    let is_program = serializing == SYSTEM_CALL;

    // L: 10 times XOR EAX, EAX; CPUID. The stores of the other CPU come most
    // likely here, behind the start of the pass, where native code looks for
    // requests.
    let mut reader_code = CPUID.repeat(10);
    // MOV R8D, [variable]
    reader_code.extend(absolute(&[0x44, 0x8B, 0x04], VARIABLE));
    reader_code.extend(serializing);
    // MOV EAX, 0
    let load_number = [0xB8, 0, 0, 0, 0];
    let mut entries = vec![MAIN];
    let number = if let Some(function) = function {
        // CALL function
        let next = MAIN + reader_code.len() as u64 + 5;
        reader_code.push(0xE8);
        reader_code.extend((function.wrapping_sub(next) as u32).to_le_bytes());
        entries.push(function);
        function + 1
    } else {
        reader_code.extend(load_number);
        MAIN + reader_code.len() as u64 - 4
    };
    // CMP EAX, R8D; ADC R9D, 0; MOV [answer], R8D; INC DWORD PTR [passes]
    reader_code.extend([0x44, 0x39, 0xC0, 0x41, 0x83, 0xD1, 0x00]);
    reader_code.extend(absolute(&[0x44, 0x89, 0x04], ANSWER));
    reader_code.extend(absolute(&[0xFF, 0x04], PASSES));
    // CMP R8D, VERSIONS; JNE L; DEC R10D; JNZ L; HLT or SYSCALL
    reader_code.extend([0x41, 0x83, 0xF8, VERSIONS, 0x75]);
    reader_code.push(0u8.wrapping_sub(reader_code.len() as u8 + 1));
    reader_code.extend([0x41, 0xFF, 0xCA, 0x75]);
    reader_code.push(0u8.wrapping_sub(reader_code.len() as u8 + 1));
    reader_code.extend(if is_program { serializing } else { &[HLT] });

    // L: INC EBX; MOV [number], BL; MOV [variable], EBX
    let mut writer_code = vec![0xFF, 0xC3];
    writer_code.extend(absolute(&[0x88, 0x1C], number + writer.mapping));
    writer_code.extend(absolute(&[0x89, 0x1C], VARIABLE));
    match writer.pause {
        Pause::Count => {
            // MOV ECX, 5000; W: DEC ECX; JNZ W
            writer_code.extend([0xB9, 0x88, 0x13, 0x00, 0x00, 0xFF, 0xC9, 0x75, 0xFC]);
        }
        Pause::Answer => {
            // W: CMP [answer], EBX; JNE W
            writer_code.extend(absolute(&[0x39, 0x1C], ANSWER));
            writer_code.extend([0x75, 0xF7]);
        }
        Pause::Passes => {
            // MOV EDX, [passes]; ADD EDX, 400; W: CMP EDX, [passes]; JNS W
            writer_code.extend(absolute(&[0x8B, 0x14], PASSES));
            writer_code.extend([0x81, 0xC2, 0x90, 0x01, 0x00, 0x00]);
            writer_code.extend(absolute(&[0x3B, 0x14], PASSES));
            writer_code.extend([0x79, 0xF7]);
        }
    }
    // CMP EBX, VERSIONS; JNE L; HLT
    writer_code.extend([0x83, 0xFB, VERSIONS, 0x75]);
    writer_code.push(0u8.wrapping_sub(writer_code.len() as u8 + 1));
    writer_code.push(HLT);

    let memory = Arc::clone(&Machine::new(Mode::Long).memory);
    let write = |code: &[u8], address| memory.write_slice(code, GuestAddress(address)).unwrap();
    if let Some(function) = function {
        write(&load_number, function);
        write(&[0xC3], function + load_number.len() as u64); // RET
    }
    write(&reader_code, MAIN);
    write(&writer_code, WRITER);
    write(&SYSTEM_CALL_HANDLER, HANDLER);
    write(&[0; 0x200], VARIABLE);
    write(&LARGE_PAGE.to_le_bytes(), ALIAS_ENTRY);
    write_descriptors(&memory);

    let start = Barrier::new(2);
    let run = |entry: u64| {
        let mut machine = Machine::with_memory(Mode::Long, Arc::clone(&memory));
        let cpu = &mut machine.cpu;
        // The start of `run` must not hide a store that nobody has observed.
        cpu.set_owner_reports_stores(true);
        #[cfg(target_arch = "aarch64")]
        {
            cpu.mmu.set_host_ordering(HostOrdering::AcquireRelease);
            // The interpreter cannot repeat what the other thread observed.
            cpu.jit_host.verify = false;
        }
        let regs = &mut cpu.regs;
        (regs.rip, regs.rbx, regs.r9, regs.r10) = (entry, 0, 0, MORE_PASSES);
        regs.rsp += (entry - MAIN) / 2;
        let sregs = &mut cpu.sregs;
        (sregs.gdt.base, sregs.gdt.limit) = (GDT, GDT_LIMIT);
        (sregs.star, sregs.lstar) = (u64::from(KERNEL_CODE) << 32, HANDLER);
        if is_program && entry == MAIN {
            (sregs.cs.selector, sregs.cs.dpl) = (PROGRAM_CODE, 3);
            (sregs.ss.selector, sregs.ss.dpl) = (PROGRAM_DATA, 3);
        }
        start.wait();
        while !cpu.halted {
            let exit = cpu.run().unwrap();
            assert!(matches!(exit, VcpuExit::Hlt), "{exit:?}");
        }
        machine
    };
    let reader = std::thread::scope(|scope| {
        scope.spawn(|| run(WRITER));
        run(MAIN)
    });
    for pc in entries {
        let key = reader.cpu.jit_cache_key(pc);
        let region = reader.cpu.jit_cache.get(&key);
        assert!(region.is_some_and(Option::is_some), "no code at {pc:#x}");
    }
    if is_program {
        let passes: u32 = memory.read_obj(GuestAddress(PASSES)).unwrap();
        let changes = runtime_changes(&reader);
        // Native code makes the others, two in each pass.
        assert!(
            changes < u64::from(passes) || repeats_native_code(),
            "{changes} changes of the level by the runtime in {passes} passes"
        );
    }
    reader.cpu.regs.r9
}

#[test]
fn a_cpu_executes_what_another_one_has_stored_at_the_same_time() {
    let functions = FUNCTIONS.map(|(place, function)| (place, Some(function)));
    let places = [("behind CPUID", None)].into_iter().chain(functions);
    for (place, function) in places {
        for mapping in [0, ALIAS] {
            for (pause, rounds) in [(Pause::Count, 8), (Pause::Answer, 8), (Pause::Passes, 1)] {
                let writer = Writer { mapping, pause };
                for round in 0..rounds {
                    let stale = stale_results(function, writer, &CPUID);
                    assert_eq!(stale, 0, "{place}, {writer:x?}, round {round}");
                }
            }
        }
    }
}

/// IRETQ also serializes. It ends its region, and native code goes on behind it
/// without the run loop.
#[test]
fn a_cpu_behind_iretq_executes_what_another_one_has_stored_at_the_same_time() {
    let functions = FUNCTIONS.map(|(place, function)| (place, Some(function)));
    let places = [("behind IRETQ", None)].into_iter().chain(functions);
    for (place, function) in places {
        for (pause, rounds) in [(Pause::Count, 8), (Pause::Answer, 8), (Pause::Passes, 1)] {
            let writer = Writer { mapping: 0, pause };
            for round in 0..rounds {
                let stale = stale_results(function, writer, &IRET);
                assert_eq!(stale, 0, "{place}, {writer:x?}, round {round}");
            }
        }
    }
}

/// The same with an IRETQ that returns to a program. Native code changes the
/// privilege level and the translation tables with it.
#[test]
fn a_program_behind_a_system_call_executes_what_another_cpu_has_stored_at_the_same_time() {
    let functions = FUNCTIONS.map(|(place, function)| (place, Some(function)));
    let places = [("behind SYSCALL", None)].into_iter().chain(functions);
    for (place, function) in places {
        for (pause, rounds) in [(Pause::Count, 8), (Pause::Answer, 8), (Pause::Passes, 1)] {
            let writer = Writer { mapping: 0, pause };
            for round in 0..rounds {
                let stale = stale_results(function, writer, &SYSTEM_CALL);
                assert_eq!(stale, 0, "{place}, {writer:x?}, round {round}");
            }
        }
    }
}

/// The runtime drops translations for the guest, for example in INVPCID.
#[test]
fn dropped_translations_complete_stores_from_outside() {
    let drops: [(&str, fn(&mut X86_64Vcpu)); 3] = [
        ("process context", |cpu| {
            cpu.invalidate_process_context(2, 0, 0);
        }),
        ("one page", |cpu| cpu.invalidate_linear_translation(0x5000)),
        ("cr3", |cpu| {
            let cr3 = cpu.sregs.cr3;
            cpu.mmu.flush_tlb_after_control_write(3, cr3);
            // The flush alone makes no comparison due. A MOV to CR3 is also a
            // serializing instruction.
            cpu.serialize_instructions();
        }),
    ];
    for (name, drop_translations) in drops {
        for (place, function) in FUNCTIONS {
            let mut program = Program::new(&[], function, Pages::Small);
            program.run();
            for value in [3, 4] {
                program.change_operand(value);
                drop_translations(&mut program.machine.cpu);
                let label = format!("{name}, function in {place}");
                assert_eq!(program.run(), f64::from(value), "{label}");
            }
        }
    }
}
