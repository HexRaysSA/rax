//! Programs in 64-bit and in 32-bit code that enter a 64-bit kernel in every way,
//! and 64-bit code that calls 32-bit code. Native code goes on behind each of
//! these transfers, and no instruction needs the interpreter.

use rax_contracts::VcpuExit;
use rax_state::x86_64::Segment;
use vm_memory::{Bytes, GuestAddress};

use super::batches::repeats_native_code;
use super::census::differential::differences;
use super::census::machine::{Machine, Mode};
use crate::flags;

pub(super) const GDT: u64 = 0x5000;
pub(super) const IDT: u64 = 0x6000;
const TSS: u64 = 0x7000;
pub(super) const POINTER: u64 = 0x8000;
pub(super) const PROGRAM: u64 = 0x10_0000;
pub(super) const KERNEL: u64 = 0x10_1000;
/// 32-bit code at offset [`FUNCTION_OFFSET`] of a segment with a base.
const FUNCTION: u64 = NARROW_BASE + FUNCTION_OFFSET;
const NARROW_BASE: u64 = 0x10_0000;
const FUNCTION_OFFSET: u64 = 0x2000;
const KERNEL_STACK: u64 = 0x30_0000;
pub(super) const PROGRAM_STACK: u64 = 0x31_0000;
/// The used parts of both.
const STACKS: [(u64, usize); 2] = [(KERNEL_STACK - 0x80, 0x80), (PROGRAM_STACK - 0x80, 0x80)];

/// The descriptors from 08h on. SYSCALL, SYSENTER and their returns need this
/// order of all but the first one.
pub(super) const DESCRIPTORS: [u64; 6] = [
    0x00CF_9B10_0000_FFFF, // 32-bit code of the kernel at NARROW_BASE
    0x00AF_9B00_0000_FFFF, // 64-bit code of the kernel
    0x00CF_9300_0000_FFFF, // data of the kernel
    0x00CF_FB00_0000_FFFF, // code of a 32-bit program
    0x00CF_F300_0000_FFFF, // data of the programs
    0x00AF_FB00_0000_FFFF, // code of a 64-bit program
];
const NARROW_KERNEL_CODE: u16 = 0x08;
pub(super) const KERNEL_CODE: u16 = 0x10;
pub(super) const KERNEL_DATA: u16 = 0x18;
pub(super) const NARROW_PROGRAM_CODE: u16 = 0x23;
pub(super) const PROGRAM_DATA: u16 = 0x2B;
pub(super) const PROGRAM_CODE: u16 = 0x33;

const VECTOR: u8 = 0x60;
pub(super) const PASSES: u64 = 2000;

/// How a program enters the kernel, and how the kernel returns to it.
struct Entry {
    name: &'static str,
    /// Whether the program is 32-bit code.
    is_narrow: bool,
    enter: &'static [u8],
    leave: &'static [u8],
}

/// Behind the instructions of `enter`.
const RETURN: u8 = 5;
/// MOV EDX, the return address; MOV ECX, the stack of the program.
const EXIT_REGISTERS: [u8; 10] = [0xBA, RETURN, 0, 0x10, 0, 0xB9, 0, 0, 0x31, 0];

const ENTRIES: [Entry; 12] = [
    entry("INT", false, &[0xCD, VECTOR], &[0x48, 0xCF]),
    entry("INT from 32-bit code", true, &[0xCD, VECTOR], &[0x48, 0xCF]),
    entry("INT and STI", false, &[0xCD, VECTOR], &[0xFB, 0x48, 0xCF]),
    entry("INT and IRETD", true, &[0xCD, VECTOR], &[0xCF]),
    entry("INT3", false, &[0xCC], &[0x48, 0xCF]),
    entry("INT3 from 32-bit code", true, &[0xCC], &[0x48, 0xCF]),
    entry("INT1", false, &[0xF1], &[0x48, 0xCF]),
    entry("SYSCALL", false, &[0x0F, 0x05], &[0x48, 0x0F, 0x07]),
    entry(
        "SYSCALL and STI",
        false,
        &[0x0F, 0x05],
        &[0xFB, 0x48, 0x0F, 0x07],
    ),
    entry(
        "SYSCALL to 32-bit code",
        false,
        &[0x0F, 0x05],
        &[0x0F, 0x07],
    ),
    entry("SYSENTER", false, &[0x0F, 0x34], &[0x48, 0x0F, 0x35]),
    entry(
        "SYSENTER from 32-bit code",
        true,
        &[0x0F, 0x34],
        &[0x0F, 0x35],
    ),
];

const fn entry(
    name: &'static str,
    is_narrow: bool,
    enter: &'static [u8],
    leave: &'static [u8],
) -> Entry {
    Entry {
        name,
        is_narrow,
        enter,
        leave,
    }
}

impl Entry {
    fn is_sysenter(&self) -> bool {
        self.enter == [0x0F, 0x34]
    }

    /// Whether the kernel returns from a system call to 32-bit code, which
    /// cannot make another one.
    fn narrows(&self) -> bool {
        self.leave == [0x0F, 0x07]
    }

    /// The program: ADD ESI, 1, the entry and a branch to the start. All bytes
    /// but those of a far branch mean the same in 64-bit and 32-bit code.
    fn program(&self) -> Vec<u8> {
        let mut code = [&[0x83, 0xC6, 1], self.enter].concat();
        code.resize(RETURN.into(), 0x90);
        if self.narrows() {
            // JMP 33h:PROGRAM
            code.push(0xEA);
            code.extend_from_slice(&(PROGRAM as u32).to_le_bytes());
            code.extend_from_slice(&PROGRAM_CODE.to_le_bytes());
        } else {
            code.extend_from_slice(&[0xEB, 0xF9]);
        }
        code
    }

    /// The kernel: ADD ESI, 100 and DEC EDI, then HLT at zero and the return
    /// to the program otherwise. IRETD needs a frame of its own.
    fn kernel(&self) -> Vec<u8> {
        let mut leave = Vec::new();
        if self.is_sysenter() {
            leave.extend_from_slice(&EXIT_REGISTERS);
        }
        if self.leave == [0xCF] {
            // The frame of the entry with 32-bit slots, on the same stack:
            // MOV EAX, [RSP + 8n]; MOV [RSP + 4n], EAX for each of the slots.
            for slot in 1..5 {
                leave.extend_from_slice(&[0x8B, 0x44, 0x24, 8 * slot]);
                leave.extend_from_slice(&[0x89, 0x44, 0x24, 4 * slot]);
            }
        }
        leave.extend_from_slice(self.leave);
        let mut code = vec![0x83, 0xC6, 100, 0xFF, 0xCF, 0x74, leave.len() as u8];
        code.extend_from_slice(&leave);
        code.push(0xF4);
        code
    }

    fn machine(&self) -> Machine {
        let mut machine = kernel_machine();
        write(&machine, PROGRAM, &self.program());
        write(&machine, KERNEL, &self.kernel());
        let cpu = &mut machine.cpu;
        let code = if self.is_narrow {
            NARROW_PROGRAM_CODE
        } else {
            PROGRAM_CODE
        };
        cpu.sregs.cs = segment(code);
        cpu.sregs.ss = segment(PROGRAM_DATA);
        cpu.regs.rsp = PROGRAM_STACK;
        machine
    }
}

pub(super) fn write(machine: &Machine, address: u64, bytes: &[u8]) {
    let memory = &machine.memory;
    memory.write_slice(bytes, GuestAddress(address)).unwrap();
}

/// The register for `selector`, from [`DESCRIPTORS`].
pub(super) fn segment(selector: u16) -> Segment {
    let raw = DESCRIPTORS[usize::from(selector >> 3) - 1];
    let has = |bit: u32| raw >> bit & 1 != 0;
    Segment {
        base: raw >> 16 & 0xFF_FFFF,
        limit: u32::MAX,
        selector,
        type_: (raw >> 40 & 0xF) as u8,
        present: true,
        dpl: (raw >> 45 & 3) as u8,
        db: has(54),
        s: true,
        l: has(53),
        g: true,
        avl: false,
        unusable: false,
    }
}

/// A CPU at CPL 0 at the start of [`PROGRAM`] whose system calls and interrupts
/// go to [`KERNEL`].
pub(super) fn kernel_machine() -> Machine {
    let mut machine = Machine::new(Mode::Long);
    for (index, descriptor) in (1..).zip(DESCRIPTORS) {
        write(&machine, GDT + 8 * index, &descriptor.to_le_bytes());
    }
    let gate =
        KERNEL & 0xFFFF | u64::from(KERNEL_CODE) << 16 | 0xEE << 40 | (KERNEL >> 16 & 0xFFFF) << 48;
    for vector in [1, 3, VECTOR] {
        let address = IDT + 16 * u64::from(vector);
        write(&machine, address, &gate.to_le_bytes());
        write(&machine, address + 8, &(KERNEL >> 32).to_le_bytes());
    }
    write(&machine, TSS + 4, &KERNEL_STACK.to_le_bytes());

    // The CPU has APX, so that the transfers have to keep R16 to R31.
    let cpu = &mut machine.cpu;
    for register in 16..32 {
        cpu.set_reg(register, 0x0101_0101_0101 * u64::from(register), 8);
    }
    let sregs = &mut cpu.sregs;
    (sregs.gdt.base, sregs.gdt.limit) = (GDT, 0x37);
    (sregs.idt.base, sregs.idt.limit) = (IDT, 0xFFF);
    // Nothing reads the descriptor again.
    sregs.tr.selector = 0x38;
    (sregs.tr.base, sregs.tr.limit) = (TSS, 0x67);
    sregs.star = 0x0023_0010 << 32;
    sregs.lstar = KERNEL;
    sregs.fmask = flags::bits::IF;
    sregs.sysenter_cs = KERNEL_CODE.into();
    sregs.sysenter_eip = KERNEL;
    sregs.sysenter_esp = KERNEL_STACK;
    sregs.cs = segment(KERNEL_CODE);
    sregs.ss = segment(KERNEL_DATA);
    cpu.regs.rip = PROGRAM;
    (cpu.regs.rsi, cpu.regs.rdi) = (0, PASSES);
    machine
}

/// 64-bit code that calls `selector`:`offset` in every pass. The function has
/// the same bytes in 64-bit and 32-bit code.
fn far_calls(selector: u16, offset: u64) -> Machine {
    let mut machine = kernel_machine();
    // CALL FAR [RBX]; ADD ESI, 1; DEC EDI; JNZ to the start; HLT
    let program = [0xFF, 0x1B, 0x83, 0xC6, 1, 0xFF, 0xCF, 0x75, 0xF7, 0xF4];
    write(&machine, PROGRAM, &program);
    // ADD ESI, 100; RETF
    write(&machine, FUNCTION, &[0x83, 0xC6, 100, 0xCB]);
    write_pointer(&mut machine, selector, offset);
    machine
}

/// 64-bit code and 32-bit code that jump to each other.
fn far_jumps() -> Machine {
    let mut machine = kernel_machine();
    // ADD ESI, 1; JMP FAR [RBX]
    write(&machine, PROGRAM, &[0x83, 0xC6, 1, 0xFF, 0x2B]);
    // ADD ESI, 100; DEC EDI; JZ to the HLT; JMP 10h:PROGRAM; HLT
    let function = [
        0x83, 0xC6, 100, 0xFF, 0xCF, 0x74, 7, 0xEA, 0, 0, 0x10, 0, 0x10, 0, 0xF4,
    ];
    write(&machine, FUNCTION, &function);
    write_pointer(&mut machine, NARROW_KERNEL_CODE, FUNCTION_OFFSET);
    machine
}

fn write_pointer(machine: &mut Machine, selector: u16, offset: u64) {
    write(machine, POINTER, &(offset as u32).to_le_bytes());
    write(machine, POINTER + 4, &selector.to_le_bytes());
    machine.cpu.regs.rbx = POINTER;
    machine.cpu.regs.rsp = KERNEL_STACK;
}

pub(super) type Build = Box<dyn Fn() -> Machine>;

fn programs() -> Vec<(&'static str, Build)> {
    let mut programs = Vec::<(&'static str, Build)>::new();
    for entry in ENTRIES {
        programs.push((entry.name, Box::new(move || entry.machine())));
    }
    programs.push((
        "far CALL of 64-bit code",
        Box::new(|| far_calls(KERNEL_CODE, FUNCTION)),
    ));
    programs.push((
        "far CALL of 32-bit code",
        Box::new(|| far_calls(NARROW_KERNEL_CODE, FUNCTION_OFFSET)),
    ));
    programs.push(("far JMP", Box::new(far_jumps)));
    programs
}

/// Execute the program until it halts. Its instructions are native code or in
/// the decode cache then.
pub(super) fn run_to_halt(name: &str, machine: &mut Machine) {
    let cpu = &mut machine.cpu;
    while !cpu.halted {
        // The run loop also returns `Hlt` at the end of a time slice.
        let exit = cpu.run_loop().unwrap_or_else(|error| {
            panic!(
                "{name}: {error} at {:x}:{:x}",
                cpu.sregs.cs.selector, cpu.regs.rip
            )
        });
        assert!(matches!(exit, VcpuExit::Hlt), "{name}: {exit:?}");
    }
}

/// Start the program of a halted machine again.
pub(super) fn restart(machine: &mut Machine, build: &dyn Fn() -> Machine) {
    let fresh = build();
    for (address, length) in STACKS {
        write(machine, address, &vec![0; length]);
    }
    let cpu = &mut machine.cpu;
    cpu.regs = fresh.cpu.regs.clone();
    cpu.sregs = fresh.cpu.sregs.clone();
    cpu.fpu = fresh.cpu.fpu.clone();
    cpu.halted = false;
}

pub(super) fn assert_same(name: &str, native: &Machine, direct: &Machine) {
    let found = differences(native, direct, 0, &STACKS);
    assert!(found.is_empty(), "{name}: {found:?}");
    let (native, direct) = (&native.cpu.sregs, &direct.cpu.sregs);
    assert_eq!(native, direct, "{name}");
}

/// The run loop needs the interpreter for a few instructions at the start and
/// at the end.
#[test]
fn every_way_into_the_kernel_stays_in_native_code() {
    const FEW: u64 = 8;
    for (name, build) in programs() {
        let (mut machine, mut direct) = (build(), build());
        run_to_halt(name, &mut machine);
        while !direct.cpu.halted {
            direct.cpu.step().unwrap();
        }
        direct.cpu.materialize_flags();
        assert_eq!(machine.cpu.regs.rsi & 0xFFFF_FFFF, PASSES * 101, "{name}");
        assert_eq!(machine.cpu.insn_count, direct.cpu.insn_count, "{name}");
        assert_same(name, &machine, &direct);

        restart(&mut machine, &build);
        let interpreted = machine.cpu.interpreted;
        run_to_halt(name, &mut machine);
        let interpreted = machine.cpu.interpreted - interpreted;
        assert!(
            interpreted < FEW || repeats_native_code(),
            "{name}: {interpreted}"
        );
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) mod chained {
    use super::super::chain::{run_batch, run_chain};
    use super::*;
    use crate::cpu::X86_64Vcpu;

    /// Ready to run without the interpreter.
    fn warm_machine(name: &str, build: &Build) -> Machine {
        let mut machine = build();
        run_to_halt(name, &mut machine);
        restart(&mut machine, build);
        machine.cpu.insn_count = 0;
        machine
    }

    fn has_region(cpu: &X86_64Vcpu) -> bool {
        let key = cpu.jit_cache_key(cpu.regs.rip);
        cpu.jit_cache.get(&key).is_some_and(Option::is_some)
    }

    /// Check that one chain executes the whole program up to its HLT, and that
    /// the interpreter executes none of the instructions.
    pub(in super::super) fn check_whole_program(name: &str, build: &Build) {
        let mut machine = warm_machine(name, build);
        let mut direct = build();
        while !direct.cpu.halted {
            direct.cpu.step().unwrap();
        }
        let cpu = &mut machine.cpu;
        while !has_region(cpu) {
            // No branch leads to the first instructions.
            cpu.step().unwrap();
        }
        let interpreted = cpu.interpreted;
        run_chain(cpu, usize::MAX, u64::MAX);
        // HLT is the last instruction.
        assert_eq!(cpu.insn_count, direct.cpu.insn_count - 1, "{name}");
        assert_eq!(cpu.interpreted, interpreted, "{name}");
        cpu.step().unwrap();
        cpu.materialize_flags();
        direct.cpu.materialize_flags();
        assert_same(name, &machine, &direct);
    }

    /// End the chain at every instruction of a program with at most `pass` of
    /// them in a pass, and compare the state there.
    pub(in super::super) fn check_strides(name: &str, build: &Build, pass: u64) {
        let mut machine = warm_machine(name, build);
        let mut direct = build();
        for stride in (1..3 * pass).chain([40 * pass]) {
            let cpu = &mut machine.cpu;
            let retired = if has_region(cpu) {
                let retired = run_chain(cpu, usize::MAX, stride);
                let expected = stride..stride + pass;
                assert!(expected.contains(&retired), "{name} {stride}: {retired}");
                retired
            } else {
                cpu.step().unwrap();
                1
            };
            for _ in 0..retired {
                direct.cpu.step().unwrap();
            }
            machine.cpu.materialize_flags();
            direct.cpu.materialize_flags();
            assert_same(&format!("{name}, {stride}"), &machine, &direct);
        }
    }

    /// Check that a batch ends at its last instruction, whatever this is.
    pub(in super::super) fn check_batches(name: &str, build: &Build) {
        let mut machine = warm_machine(name, build);
        let mut direct = build();
        // The regions for a limit are other ones.
        run_batch(&mut machine.cpu, &mut direct.cpu, 1000, None);
        for count in (2..48).chain([640]) {
            run_batch(&mut machine.cpu, &mut direct.cpu, count, None);
            assert_same(&format!("{name}, {count}"), &machine, &direct);
        }
    }

    #[test]
    fn a_chain_goes_on_behind_every_transfer() {
        for (name, build) in programs() {
            check_whole_program(name, &build);
        }
    }

    #[test]
    fn a_chain_ends_behind_every_transfer() {
        for (name, build) in programs() {
            check_strides(name, &build, 16);
        }
    }

    #[test]
    fn a_batch_of_transfers_has_its_exact_length() {
        for (name, build) in programs() {
            check_batches(name, &build);
        }
    }

    /// Time of one pass.
    #[test]
    #[ignore = "measurement"]
    fn measure_mode_changes() {
        for (name, build) in programs() {
            let mut machine = warm_machine(name, &build);
            machine.cpu.regs.rdi = 100_000;
            let start = std::time::Instant::now();
            run_to_halt(name, &mut machine);
            let nanoseconds = start.elapsed().as_nanos() / 100_000;
            println!("[mode] {name}: {nanoseconds} ns per pass");
        }
    }
}
