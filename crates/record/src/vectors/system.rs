//! Recordings with every kind of system event: two programs, one of which was
//! forked from the other, and a machine with two CPUs.

use crate::arch::{Architecture, Isa};
use crate::chunk::{Capture, Event, FIRST_OPTIONAL, Outcome};
use crate::file::{Capabilities, Config, EndReason, LaneWriter, Profile, Recording, Writer};
use crate::flow::classify;
use crate::form::Site;
use crate::image::Format;
use crate::page::Compression;
use crate::system::{Access, Call, Cause, Change, End, Exception, Mapping, Module, Return};
use crate::system::{SystemEvent, Tables, code};
use rax_core::guest::ArchKind;

/// Instructions of a lane and what happens between them.
struct Script {
    isa: Isa,
    /// The static instructions of the lane, in the order of their numbers.
    sites: Vec<(u64, u32)>,
    capture: Capture,
}

impl Script {
    fn new(isa: Isa) -> Self {
        Self {
            isa,
            sites: Vec::new(),
            capture: Capture::default(),
        }
    }

    fn tell(&mut self, event: SystemEvent) {
        self.capture.event(event.encode());
    }

    fn switch(&mut self, context: u64) {
        self.capture.event(Event::Switch { context });
    }

    /// Runs an instruction whose bytes are those of `code`, first byte first.
    /// Zeros at its start only fill the number, so the first byte is another.
    fn run(&mut self, address: u64, code: u32) {
        let known = self.sites.iter().position(|site| *site == (address, code));
        let number = known.unwrap_or_else(|| {
            let bytes = code.to_be_bytes();
            let first = bytes.iter().position(|byte| *byte != 0).unwrap_or(3);
            let mode = if self.isa == Isa::X86_64 { 64 } else { 0 };
            let bytes = &bytes[first..];
            self.capture.site(Site {
                address,
                mode,
                flow: classify(self.isa, mode, bytes),
                bytes: bytes.to_vec(),
            });
            self.sites.push((address, code));
            self.sites.len() - 1
        });
        self.capture.finish(number as u32);
    }

    fn run_with(&mut self, address: u64, code: u32, outcome: Outcome) {
        self.capture.event(Event::Outcome(outcome));
        self.run(address, code);
    }

    /// The x86 instruction SYSCALL and what the system makes of it.
    fn call(&mut self, address: u64, context: u64, number: u64, name: &str, arguments: &[u64]) {
        self.run_with(address, 0x0f05, Outcome::Emulated);
        self.tell(SystemEvent::Called(Call {
            context,
            number: Some(number),
            name: name.into(),
            arguments: arguments.to_vec(),
        }));
    }

    fn answer(&mut self, context: u64, number: u64, value: u64) {
        self.tell(SystemEvent::Returned(Return {
            context,
            number: Some(number),
            value,
            has_failed: value > u64::MAX - 4096,
        }));
    }
}

fn config(architecture: &Architecture, reports: Capabilities, program: &str) -> Config {
    let common = Capabilities::INSTRUCTION_BYTES
        .with(Capabilities::EXCEPTIONS)
        .with(Capabilities::OUTCOMES)
        .with(Capabilities::TRANSITIONS)
        .with(Capabilities::LIFECYCLE);
    Config {
        architecture: architecture.clone(),
        profile: Profile::Instructions,
        capabilities: common.with(reports),
        chunk_instructions: 100,
        properties: vec![("program".into(), program.into())],
    }
}

/// A position-independent program loads a library twice, at different addresses,
/// starts a thread, forks, gets a signal and runs another program. The child
/// ends early.
pub fn programs() -> Vec<u8> {
    const PROGRAM: u64 = 0x5581_2340_0000;
    const LIBRARY: u64 = 0x7f00_0000_0000;
    const LIBRARY_AGAIN: u64 = 0x7f00_0010_0000;
    const NEXT: u64 = 0x40_0000;
    const NOP: u32 = 0x90;
    const RET: u32 = 0xc3;
    let program = Module {
        number: 0,
        base: PROGRAM,
        size: 0x4000,
        preferred: 0,
        is_program: true,
        format: Format::Elf,
        identity: (1..=20).collect(),
        digest: Some([0x11; 32]),
        path: "/usr/bin/first".into(),
    };
    let library = |number, base| Module {
        number,
        base,
        size: 0x3000,
        preferred: 0x1_0000,
        is_program: false,
        format: Format::Elf,
        identity: vec![0xaa, 0xbb],
        digest: None,
        path: "/usr/lib/libgröße.so".into(),
    };
    let mapped = |address, length, access, offset, name: &str| {
        SystemEvent::Mapped(Mapping {
            address,
            length,
            access,
            offset,
            name: name.into(),
        })
    };
    let code = Access::READ.with(Access::EXECUTE);
    let data = Access::READ.with(Access::WRITE);

    let architecture = Architecture::x86_64();
    let compression = Compression::Balanced;
    let reports = Capabilities::MODULES
        .with(Capabilities::MAPPINGS)
        .with(Capabilities::SYSTEM_CALLS);
    let config = config(&architecture, reports, "first");
    let mut writer = Writer::new(Vec::new(), &config, compression).unwrap();
    let start = LaneWriter::new(0, "process 100", &architecture, compression);
    let (mut lane, pages) = start.unwrap();
    writer.append(&pages).unwrap();

    let mut script = Script::new(Isa::X86_64);
    script.tell(SystemEvent::Process {
        process: 100,
        space: 1,
    });
    script.tell(SystemEvent::Loaded(program.clone()));
    script.tell(SystemEvent::Loaded(library(1, LIBRARY)));
    script.tell(mapped(
        PROGRAM,
        0x1000,
        Access::READ,
        Some(0),
        &program.path,
    ));
    script.tell(mapped(
        PROGRAM + 0x1000,
        0x1000,
        code,
        Some(0x1000),
        &program.path,
    ));
    script.tell(mapped(
        LIBRARY,
        0x3000,
        code,
        Some(0),
        "/usr/lib/libgröße.so",
    ));
    script.tell(mapped(0x7ffd_0000_0000, 0x2_1000, data, None, "[stack]"));
    script.run(PROGRAM + 0x1000, NOP);
    script.call(
        PROGRAM + 0x1001,
        100,
        257,
        "openat",
        &[u64::MAX - 99, 0x7ffd_0000_1000, 0],
    );
    script.answer(100, 257, u64::MAX - 1);
    script.run(LIBRARY + 0x500, NOP);
    script.run(LIBRARY + 0x501, RET);
    script.call(PROGRAM + 0x1001, 100, 11, "munmap", &[LIBRARY, 0x3000]);
    script.tell(SystemEvent::Unloaded { module: 1 });
    script.tell(SystemEvent::Unmapped {
        address: LIBRARY,
        length: 0x3000,
    });
    script.answer(100, 11, 0);
    script.run(PROGRAM + 0x1003, NOP);
    script.call(PROGRAM + 0x1001, 100, 9, "mmap", &[0, 0x3000, 5, 2, 3, 0]);
    script.tell(SystemEvent::Loaded(library(2, LIBRARY_AGAIN)));
    script.tell(mapped(
        LIBRARY_AGAIN,
        0x3000,
        code,
        Some(0),
        "/usr/lib/libgröße.so",
    ));
    script.answer(100, 9, LIBRARY_AGAIN);
    script.run(LIBRARY_AGAIN + 0x500, NOP);
    script.run(LIBRARY_AGAIN + 0x501, RET);
    script.call(PROGRAM + 0x1001, 100, 56, "clone", &[0x5_0f00]);
    script.tell(SystemEvent::ThreadStarted { context: 101 });
    script.answer(100, 56, 101);
    script.run(PROGRAM + 0x1003, NOP);
    script.switch(101);
    script.run(PROGRAM + 0x1003, NOP);
    script.switch(100);
    script.call(PROGRAM + 0x1001, 100, 57, "fork", &[]);
    let pages = lane.write(std::mem::take(&mut script.capture), 0).unwrap();
    writer.append(&pages).unwrap();

    let (mut child, pages) = lane.clone().separate(1, "process 102").unwrap();
    writer.append(&pages).unwrap();
    let mut forked = Script {
        sites: script.sites.clone(),
        ..Script::new(Isa::X86_64)
    };
    forked.tell(SystemEvent::Process {
        process: 102,
        space: 1,
    });
    // It has the number of the thread that called.
    forked.switch(102);
    forked.answer(102, 57, 0);
    forked.run(PROGRAM + 0x1003, NOP);
    forked.run(LIBRARY_AGAIN + 0x500, NOP);
    forked.run_with(PROGRAM + 0x1004, 0x0f0b, Outcome::Faulted);
    forked.tell(SystemEvent::ProcessEnded {
        process: 102,
        end: End::Killed(4),
    });
    writer
        .append(&child.write(forked.capture, 1).unwrap())
        .unwrap();
    let end = child.finish(EndReason::GuestExit, Some(0), "signal 4");
    writer.append(&end.unwrap()).unwrap();

    script.answer(100, 57, 102);
    script.call(
        PROGRAM + 0x1001,
        100,
        10,
        "mprotect",
        &[PROGRAM + 0x1000, 0x1000, 7],
    );
    script.tell(SystemEvent::Protected {
        address: PROGRAM + 0x1000,
        length: 0x1000,
        access: code.with(Access::WRITE),
    });
    script.answer(100, 10, 0);
    // mov (%rax), %al
    script.run_with(PROGRAM + 0x1006, 0x8a00, Outcome::Faulted);
    script.tell(SystemEvent::Exception(Exception {
        context: 100,
        cause: Cause::Signal,
        number: 11,
        name: "SIGSEGV".into(),
        detail: 1,
        address: Some(0x10),
        source: PROGRAM + 0x1006,
    }));
    script.run(PROGRAM + 0x1003, NOP);
    script.call(PROGRAM + 0x1001, 100, 15, "rt_sigreturn", &[]);
    script.tell(SystemEvent::Resumed { context: 100 });
    script.run(PROGRAM + 0x1006, 0x8a00);
    // A function that the emulator provides has no number.
    script.run(PROGRAM + 0x1003, NOP);
    script.tell(SystemEvent::Called(Call {
        context: 100,
        name: "LIBRARY.DLL!Function".into(),
        ..Call::default()
    }));
    script.tell(SystemEvent::Returned(Return {
        context: 100,
        value: 7,
        ..Return::default()
    }));
    script.call(PROGRAM + 0x1001, 100, 59, "execve", &[0x7ffd_0000_2000]);
    script.tell(SystemEvent::ThreadEnded {
        context: 101,
        end: End::Exited(0),
    });
    script.tell(SystemEvent::Process {
        process: 100,
        space: 2,
    });
    script.tell(SystemEvent::Loaded(Module {
        number: 3,
        base: NEXT,
        size: 0x2000,
        preferred: NEXT,
        is_program: true,
        format: Format::Elf,
        identity: Vec::new(),
        digest: Some([0x22; 32]),
        path: "/usr/bin/second".into(),
    }));
    script.tell(mapped(NEXT, 0x2000, code, Some(0), "/usr/bin/second"));
    script.run(NEXT + 0x1000, NOP);
    script.call(NEXT + 0x1001, 100, 231, "exit_group", &[3]);
    script.tell(SystemEvent::ProcessEnded {
        process: 100,
        end: End::Exited(3),
    });
    let pages = lane.write(script.capture, 2).unwrap();
    writer.append(&pages).unwrap();
    let end = lane.finish(EndReason::GuestExit, Some(0), "status 3");
    writer.append(&end.unwrap()).unwrap();
    writer.finish().unwrap().0
}

/// A kernel turns on translation, starts the second CPU and runs two programs
/// at the same address, until it stops the second CPU and resets the first.
pub fn machine() -> Vec<u8> {
    const PHYSICAL: u64 = 0x4020_0000;
    const KERNEL: u64 = 0xffff_8000_8000_0000;
    const USER: u64 = 0x40_1000;
    // The bytes of the instructions in the order of their addresses.
    const NOP: u32 = 0x1f20_03d5;
    const SVC: u32 = 0x0100_00d4;
    const ERET: u32 = 0xe003_9fd6;
    // ldr x0, [x1]
    const LOAD: u32 = 0x2000_40f9;

    let architecture = Architecture::of(ArchKind::Aarch64);
    let compression = Compression::Balanced;
    let config = config(&architecture, Capabilities::DOMAINS, "machine");
    let mut writer = Writer::new(Vec::new(), &config, compression).unwrap();
    let start = LaneWriter::new(0, "machine", &architecture, compression);
    let (mut lane, pages) = start.unwrap();
    writer.append(&pages).unwrap();

    let tables = |root, tag| {
        SystemEvent::Space(Some(Tables {
            root,
            upper: 0x4100_0000,
            tag,
        }))
    };
    let privilege = |level| SystemEvent::Privilege { level };
    let cpu = |number, change| SystemEvent::Cpu { number, change };
    let exception = |cause, number, detail, address, source| {
        SystemEvent::Exception(Exception {
            context: 0,
            cause,
            number,
            name: String::new(),
            detail,
            address,
            source,
        })
    };
    let mut script = Script::new(Isa::Aarch64);
    script.tell(SystemEvent::Loaded(Module {
        number: 0,
        base: KERNEL,
        size: 0x20_0000,
        preferred: KERNEL,
        is_program: true,
        format: Format::Elf,
        identity: vec![0xcc; 20],
        digest: Some([0x33; 32]),
        path: "vmlinux".into(),
    }));
    script.tell(SystemEvent::Space(None));
    script.tell(privilege(1));
    script.run(PHYSICAL, NOP);
    script.tell(tables(0x4200_0000, 0));
    script.run(KERNEL + 0x1000, NOP);
    script.tell(cpu(1, Change::Started));
    script.switch(1);
    script.tell(SystemEvent::Space(None));
    script.run(PHYSICAL, NOP);
    script.switch(0);
    script.tell(tables(0x4300_0000, 1));
    script.run(KERNEL + 0x1004, ERET);
    script.tell(SystemEvent::Resumed { context: 0 });
    script.tell(privilege(0));
    script.run(USER, NOP);
    script.run(USER + 4, SVC);
    script.tell(exception(
        Cause::Instruction,
        0,
        0x5600_0000,
        None,
        USER + 8,
    ));
    script.tell(privilege(1));
    script.run(KERNEL + 0x2400, NOP);
    script.tell(tables(0x4400_0000, 2));
    script.run(KERNEL + 0x1004, ERET);
    script.tell(SystemEvent::Resumed { context: 0 });
    script.tell(privilege(0));
    // Another program has other code at the same address.
    script.run_with(USER, LOAD, Outcome::Faulted);
    let fault = exception(Cause::Instruction, 0, 0x9200_0004, Some(0x10), USER);
    script.tell(fault);
    script.tell(privilege(1));
    script.run(KERNEL + 0x2400, NOP);
    script.run(KERNEL + 0x1004, ERET);
    script.tell(SystemEvent::Resumed { context: 0 });
    script.tell(privilege(0));
    script.run(USER, LOAD);
    script.tell(exception(Cause::Interrupt, 1, 0, None, USER + 4));
    script.tell(privilege(1));
    script.run(KERNEL + 0x2480, NOP);
    script.tell(cpu(0, Change::Saved));
    script.tell(cpu(1, Change::Saved));
    script.tell(cpu(1, Change::Stopped));
    script.run(KERNEL + 0x1000, NOP);
    script.tell(cpu(0, Change::Reset));
    script.tell(SystemEvent::Space(None));
    script.run(PHYSICAL, NOP);
    let pages = lane.write(script.capture, 0).unwrap();
    writer.append(&pages).unwrap();
    let end = lane.finish(EndReason::InstructionLimit, Some(0), "");
    writer.append(&end.unwrap()).unwrap();
    writer.finish().unwrap().0
}

#[test]
fn the_recordings_together_have_every_system_event() {
    let mut codes = Vec::new();
    for name in [
        "programs.rxt",
        "machine.rxt",
        "paged.rxt",
        "checkpoints.rxt",
    ] {
        let file = std::fs::read(super::folder().join(name)).unwrap();
        let recording = Recording::open(&file).unwrap();
        for lane in &recording.lanes {
            for number in 0..lane.chunks() {
                for (_, event) in &recording.chunk(lane, number).unwrap().events {
                    if let Event::Other { code, payload } = event {
                        let event = SystemEvent::decode(*code, payload).unwrap();
                        assert_eq!(event.map(|event| event.code()), Some(*code));
                        codes.push(*code);
                    }
                }
            }
        }
    }
    codes.sort_unstable();
    codes.dedup();
    let known: Vec<u16> = (FIRST_OPTIONAL..=code::REGISTERS).collect();
    assert_eq!(codes, known);
}
