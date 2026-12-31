//! Memory operands that cross the end of the linear address space.
//!
//! A linear address has 32 bits outside 64-bit mode, so the byte behind
//! 0xFFFF_FFFF is at address 0. In 64-bit mode it is behind 2^64 - 1.
//!
//! Each instruction runs twice from the same registers. One FS base puts its
//! operand across the end, another one across [`MIDDLE`], where nothing wraps.
//! The page tables map the same frames in both places, so everything but the
//! linear address of a page fault has to agree.

use super::differential::{
    HANDED_OVER, MAX_REPETITIONS, Random, check_from, differences, is_repeated, prepare,
    write_random,
};
use super::encodings::{Map, generate};
use super::group;
use super::machine::{Direct, Machine, Mode};
use crate::cpu::X86_64Vcpu;
use rax_contracts::VcpuExit;
use rax_core::error::Error;
use std::collections::BTreeMap;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const FS_OVERRIDE: u8 = 0x64;
const THREADS: usize = 4;
const PAGE: u64 = 0x1000;
/// The frame below the boundary. The one behind it is at address 0.
const FIRST_FRAME: u64 = 0x3F_F000;
/// A page boundary with the same frames as the end of the address space.
pub(super) const MIDDLE: u64 = 0x8000_0000;
/// Bytes of the operand in front of the boundary.
const DISTANCES: [u64; 16] = [1, 8, 16, 4, 2, 12, 24, 32, 3, 6, 48, 64, 15, 40, 128, 512];

const CR0_PG: u64 = 1 << 31;
const CR4_PSE: u64 = 1 << 4;
/// Present, writable and accessible at CPL 3.
const TABLE: u64 = 0x7;
const LARGE_PAGE: u64 = 0x87;

/// Tables of 64-bit code that [`Machine::new`] writes.
const PML4: u64 = 0x1000;
const PDPT: u64 = 0x2000;
const PAGE_DIRECTORY: u64 = 0x3000;
/// Tables of this test.
const LEGACY_DIRECTORY: u64 = 0x5000;
const LOW_TABLE: u64 = 0x6000;
const MIDDLE_TABLE: u64 = 0x7000;
const LAST_PDPT: u64 = 0x8000;
const LAST_DIRECTORY: u64 = 0x9000;
const MIDDLE_DIRECTORY: u64 = 0xA000;

/// End of the linear address space of `mode`.
fn end(mode: Mode) -> u64 {
    if mode == Mode::Long { 0 } else { 1 << 32 }
}

fn linear(mode: Mode, address: u64) -> u64 {
    if mode == Mode::Long {
        address
    } else {
        address & u64::from(u32::MAX)
    }
}

/// Map the frames around both boundaries. The page behind them is absent unless
/// `is_present`.
fn write_page_tables(mode: Mode, memory: &GuestMemoryMmap, is_present: bool) {
    let is_long = mode == Mode::Long;
    let write = |table: u64, index: u64, entry: u64| {
        if is_long {
            memory
                .write_obj(entry, GuestAddress(table + 8 * index))
                .unwrap();
        } else {
            memory
                .write_obj(entry as u32, GuestAddress(table + 4 * index))
                .unwrap();
        }
    };
    for index in 0..if is_long { 512 } else { 1024 } {
        let is_table = (PML4 / PAGE..=MIDDLE_DIRECTORY / PAGE).contains(&index);
        let entry = match index {
            0 if !is_present => 0,
            // A bit string or MOVDIR64B can store far away from its operand.
            _ if is_table => 0,
            _ => index * PAGE | TABLE,
        };
        write(LOW_TABLE, index, entry);
        write(MIDDLE_TABLE, index, entry);
    }
    if is_long {
        write(PML4, 511, LAST_PDPT | TABLE);
        write(LAST_PDPT, 511, LAST_DIRECTORY | TABLE);
        write(LAST_DIRECTORY, 511, 0x20_0000 | LARGE_PAGE);
        write(PDPT, 1, LAST_DIRECTORY | TABLE);
        write(PDPT, 2, MIDDLE_DIRECTORY | TABLE);
        write(MIDDLE_DIRECTORY, 0, MIDDLE_TABLE | TABLE);
        write(PAGE_DIRECTORY, 0, LOW_TABLE | TABLE);
    } else {
        write(LEGACY_DIRECTORY, 0, LOW_TABLE | TABLE);
        write(LEGACY_DIRECTORY, 511, LARGE_PAGE);
        write(LEGACY_DIRECTORY, 512, MIDDLE_TABLE | TABLE);
        write(LEGACY_DIRECTORY, 1023, LARGE_PAGE);
    }
}

/// A machine with the page tables of [`write_page_tables`]. An operand in front of
/// the boundary is at the end of guest RAM, with a guard page of the host behind
/// it.
pub(super) fn machine(mode: Mode, is_present: bool) -> Machine {
    let machine = Machine::in_front_of_a_guard_page(mode);
    write_page_tables(mode, &machine.memory, is_present);
    machine
}

/// Turn on paging and let the operand of an instruction with an FS override
/// start `distance` bytes in front of `boundary`.
pub(super) fn place_operand(cpu: &mut X86_64Vcpu, mode: Mode, boundary: u64, distance: u64) {
    if mode != Mode::Long {
        cpu.sregs.cr0 |= CR0_PG;
        cpu.sregs.cr4 |= CR4_PSE;
        cpu.sregs.cr3 = LEGACY_DIRECTORY;
    }
    let root = cpu.sregs.cr3;
    cpu.mmu.flush_tlb_after_control_write(3, root);
    // The address registers of the generated operands and of string sources.
    for register in [3, 6] {
        cpu.set_reg(register, mode.data(), 8);
    }
    // A repeated store elsewhere would destroy the page tables or the code.
    cpu.set_reg(7, mode.data() + 0x100, 8);
    if mode == Mode::Long {
        cpu.regs.r19 = mode.data();
    }
    let base = boundary.wrapping_sub(distance).wrapping_sub(mode.data());
    cpu.sregs.fs.base = linear(mode, base);
}

/// Memory that the instructions use: both frames of the operand, the implicit
/// string operands and the stack. An XSAVE area reaches far behind the boundary.
pub(super) fn windows(mode: Mode) -> [(u64, usize); 4] {
    [
        (0, 0xC00),
        (FIRST_FRAME + PAGE - 0x200, 0x200),
        (mode.data(), 0xA00),
        (mode.stack() - 0x100, 0x200),
    ]
}

/// Bytes of the operands around the boundary: edge values, or zeros, which are
/// valid XSAVE headers.
pub(super) fn write_operands(memory: &GuestMemoryMmap, seed: u64, is_zero: bool) {
    const LENGTH: u64 = 0x200;
    let mut random = Random(seed);
    for address in [FIRST_FRAME + PAGE - LENGTH, 0] {
        if is_zero {
            let zeros = [0; LENGTH as usize];
            memory.write_slice(&zeros, GuestAddress(address)).unwrap();
        } else {
            write_random(memory, address, LENGTH as usize, &mut random);
        }
    }
}

/// Write the instruction with an FS override to the next code slot.
pub(super) fn load(machine: &mut Machine, insn: &[u8]) -> u64 {
    let code = [&[FS_OVERRIDE], insn].concat();
    machine.load(&code[..code.len().min(15)])
}

/// Give `target` the registers and the memory of `source`.
pub(super) fn copy_state(source: &Machine, target: &mut Machine) {
    let (from, to) = (&source.cpu, &mut target.cpu);
    to.regs = from.regs.clone();
    to.sregs = from.sregs.clone();
    to.fpu = from.fpu.clone();
    to.lazy_flags = Default::default();
    to.mxcsr = from.mxcsr;
    to.xcr0 = from.xcr0;
    to.pkru = from.pkru;
    to.interrupt_inhibit = false;
    let mut bytes = [0; PAGE as usize];
    for (address, length) in windows(source.mode) {
        let bytes = &mut bytes[..length];
        let address = GuestAddress(address);
        source.memory.read_slice(bytes, address).unwrap();
        target.memory.write_slice(bytes, address).unwrap();
    }
}

/// How an instruction ends.
struct Outcome {
    /// The address of a page fault is a distance from the boundary.
    text: String,
    /// Address of a page fault, which does not depend on the boundary if an
    /// implicit operand is absent.
    fault: Option<u64>,
}

impl Outcome {
    fn agrees_with(&self, other: &Self) -> bool {
        self.text == other.text || (self.fault.is_some() && self.fault == other.fault)
    }
}

/// Execute the instruction with its operand at `boundary`.
fn step(machine: &mut Machine, boundary: u64) -> Outcome {
    let mode = machine.mode;
    let operand = linear(mode, machine.cpu.sregs.fs.base.wrapping_add(mode.data()));
    let result = machine.cpu.step();
    machine.cpu.drain_smc();
    machine.cpu.sregs.fs.base = 0;
    let distance = |address: u64| linear(mode, address.wrapping_sub(boundary));
    // An x87 instruction stores the address of its operand.
    if machine.cpu.fpu.data_ptr == operand {
        machine.cpu.fpu.data_ptr = distance(operand);
    }
    match result {
        Err(Error::PageFault { vaddr, error_code }) => Outcome {
            text: format!("page fault {error_code:#x} at {:#x}", distance(vaddr)),
            fault: Some(vaddr),
        },
        result => Outcome {
            text: describe(&result),
            fault: None,
        },
    }
}

/// How an instruction ends that raises no page fault. The machines have no IDT,
/// so a handler that delivers an exception causes a triple fault. A handler can
/// also leave the delivery of #GP to its caller.
pub(super) fn describe(result: &Result<Option<VcpuExit>, Error>) -> String {
    const DELIVERY: &str = "triple fault while delivering vector ";
    match result {
        Err(Error::GeneralProtection { .. }) => "exception 13".to_string(),
        Err(Error::Emulator(text)) if text.starts_with(DELIVERY) => {
            let vector = text[DELIVERY.len()..].split(';').next();
            format!("exception {}", vector.unwrap_or_default())
        }
        result => format!("{result:?}"),
    }
}

/// Whether a register holds a bit offset, which selects bytes far away from the
/// operand: BT, BTS, BTR and BTC.
fn is_bit_string(insn: &[u8]) -> bool {
    insn.windows(2)
        .any(|bytes| matches!(*bytes, [0x0F, 0xA3 | 0xAB | 0xB3 | 0xBB]))
}

/// Whether a fault can leave a part of the instruction complete: repeated string
/// instructions, gathers and scatters.
fn has_partial_progress(insn: &[u8]) -> bool {
    match *insn {
        [0xC4, map, _, opcode, ..] => map & 0x1F == 2 && matches!(opcode, 0x90..=0x93),
        [0x62, map, _, _, opcode, ..] => {
            map & 7 == 2 && matches!(opcode, 0x90..=0x93 | 0xA0..=0xA3)
        }
        _ => insn
            .iter()
            .find(|byte| !matches!(byte, 0x66 | 0xF2 | 0xF3 | 0x48))
            .is_some_and(|opcode| matches!(opcode, 0x6C..=0x6F | 0xA4..=0xA7 | 0xAA..=0xAF)),
    }
}

/// The two runs share neither the base that RDFSBASE returns nor the time that
/// RDTSC and RDPMC return.
fn has_other_result(insn: &[u8]) -> bool {
    insn.windows(3).any(|bytes| match *bytes {
        [0x0F, 0xAE, modrm] => modrm >> 3 == 0b11_000,
        [0x0F, opcode, _] => matches!(opcode, 0x31 | 0x33),
        _ => false,
    })
}

/// The machines of one worker.
struct Machines {
    wrapped: Machine,
    ordinary: Machine,
    /// State in front of the instruction.
    initial: Machine,
}

impl Machines {
    fn new(mode: Mode, is_present: bool) -> Self {
        let [wrapped, ordinary, initial] = [(); 3].map(|()| machine(mode, is_present));
        Self {
            wrapped,
            ordinary,
            initial,
        }
    }

    /// Differences between the two runs of `insn`, and changes in front of a
    /// page fault. Returns the number of page faults as well.
    fn compare(&mut self, insn: &[u8]) -> (Vec<String>, usize) {
        let mode = self.wrapped.mode;
        let windows = windows(mode);
        let pc = load(&mut self.wrapped, insn);
        assert_eq!(load(&mut self.ordinary, insn), pc);
        assert_eq!(load(&mut self.initial, insn), pc);
        let mut found = Vec::new();
        let mut faults = 0;
        for (state, distance) in DISTANCES.into_iter().enumerate() {
            // Even states have valid pointers for implicit operands.
            prepare(&mut self.initial, pc, 2 * state as u64);
            write_operands(&self.initial.memory, pc ^ state as u64, state % 4 == 3);
            if is_repeated(insn) {
                self.initial.cpu.regs.rcx &= MAX_REPETITIONS;
            }
            if is_bit_string(insn) {
                let regs = &mut self.initial.cpu.regs;
                for offset in [&mut regs.rax, &mut regs.rcx, &mut regs.rdx] {
                    *offset = *offset as i8 as u64;
                }
            }
            for (machine, boundary) in
                [(&mut self.wrapped, end(mode)), (&mut self.ordinary, MIDDLE)]
            {
                copy_state(&self.initial, machine);
                place_operand(&mut machine.cpu, mode, boundary, distance);
            }
            let outcome = step(&mut self.wrapped, end(mode));
            let expected = step(&mut self.ordinary, MIDDLE);
            let mut texts = differences(&self.wrapped, &self.ordinary, 0, &windows);
            if !outcome.agrees_with(&expected) {
                texts.push(format!(
                    "ends with {} instead of {}",
                    outcome.text, expected.text
                ));
            }
            if expected.fault.is_some() && !has_partial_progress(insn) {
                let expected = expected.text;
                faults += 1;
                place_operand(&mut self.initial.cpu, mode, 0, 0);
                self.initial.cpu.sregs.fs.base = 0;
                let changes = differences(&self.ordinary, &self.initial, 0, &windows);
                texts.extend(
                    changes
                        .iter()
                        .map(|text| format!("before {expected}: {text}")),
                );
            }
            found.extend(
                texts
                    .into_iter()
                    .take(2)
                    .map(|text| format!("{distance} bytes in front: {text}")),
            );
        }
        (found, faults)
    }
}

/// Encodings with a memory operand.
pub(super) fn encodings(mode: Mode) -> Vec<(Map, Vec<u8>)> {
    Map::ALL
        .into_iter()
        .flat_map(|map| generate(map, mode).into_iter().map(move |insn| (map, insn)))
        .filter(|(map, insn)| group(*map, insn).ends_with("/m") && !has_other_result(insn))
        .collect()
}

/// Results of a worker for each chunk of `work`.
pub(super) fn in_parallel<T: Send>(
    work: &[(Map, Vec<u8>)],
    worker: impl Fn(&[(Map, Vec<u8>)]) -> T + Sync,
) -> Vec<T> {
    std::thread::scope(|scope| {
        let workers: Vec<_> = work
            .chunks(work.len().div_ceil(THREADS))
            .map(|chunk| scope.spawn(|| worker(chunk)))
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect()
    })
}

/// Fail with the first examples of each opcode group.
pub(super) fn assert_none(mode: Mode, found: Vec<BTreeMap<String, String>>) {
    let found: BTreeMap<_, _> = found.into_iter().flatten().collect();
    for (name, text) in &found {
        println!("{} {name}: {text}", mode.name());
    }
    assert!(
        found.is_empty(),
        "{} opcode groups differ in {}",
        found.len(),
        mode.name()
    );
}

fn assert_operands_wrap(mode: Mode, is_present: bool) {
    let results = in_parallel(&encodings(mode), |chunk| {
        let mut machines = Machines::new(mode, is_present);
        let mut groups = BTreeMap::new();
        let mut faults = 0;
        for (map, insn) in chunk {
            let (found, count) = machines.compare(insn);
            faults += count;
            if !found.is_empty() {
                groups.insert(
                    group(*map, insn),
                    format!("{insn:02x?} {}", found.join("; ")),
                );
            }
        }
        (groups, faults)
    });
    let (groups, faults): (Vec<_>, Vec<usize>) = results.into_iter().unzip();
    let faults: usize = faults.into_iter().sum();
    println!("{}: {faults} page faults", mode.name());
    assert!(is_present || faults > 0);
    assert_none(mode, groups);
}

#[test]
fn mode64_operands_wrap_at_the_end_of_the_address_space() {
    assert_operands_wrap(Mode::Long, true);
}

#[test]
fn mode32_operands_wrap_at_4_gib() {
    assert_operands_wrap(Mode::Protected32, true);
}

/// The fault has the address of the first byte behind the end, and the
/// instruction changes nothing.
#[test]
fn mode64_operands_fault_behind_the_end_of_the_address_space() {
    assert_operands_wrap(Mode::Long, false);
}

#[test]
fn mode32_operands_fault_behind_4_gib() {
    assert_operands_wrap(Mode::Protected32, false);
}

/// The stack is an operand as well, and IRETQ reads five elements of it.
#[test]
fn the_frame_of_an_interrupt_wraps_at_the_end_of_the_address_space() {
    const IRETQ: [u8; 2] = [0x48, 0xCF];
    const GDT: u64 = 0xA00;
    let mode = Mode::Long;
    let frame = [0x1234, 0x08, 0x246, 0x5678, 0x10_u64];
    for distance in (0..=40).step_by(8) {
        let mut machine = machine(mode, true);
        machine.load(&IRETQ);
        // Code and data of CPL 0.
        for (index, descriptor) in [0, 0x00AF_9B00_0000_FFFF, 0x00CF_9300_0000_FFFF_u64]
            .into_iter()
            .enumerate()
        {
            let address = GuestAddress(mode.data() + GDT + index as u64 * 8);
            machine.memory.write_obj(descriptor, address).unwrap();
        }
        machine.cpu.sregs.gdt.base = mode.data() + GDT;
        machine.cpu.sregs.gdt.limit = 23;
        for (index, value) in frame.into_iter().enumerate() {
            let position = index as u64 * 8;
            let address = if position < distance {
                FIRST_FRAME + PAGE - distance + position
            } else {
                position - distance
            };
            machine
                .memory
                .write_obj(value, GuestAddress(address))
                .unwrap();
        }
        machine.cpu.regs.rsp = end(mode).wrapping_sub(distance);

        let result = machine.cpu.step();

        assert!(matches!(result, Ok(None)), "{distance}: {result:?}");
        let regs = &machine.cpu.regs;
        assert_eq!(
            (regs.rip, regs.rflags, regs.rsp),
            (frame[0], frame[2], frame[3]),
            "{distance}"
        );
    }
}

/// Compare native code with the interpreter, which the other tests check, for
/// every memory operand of the census. `adjust` places the operand. Native code
/// may leave it to the interpreter.
pub(super) fn assert_native_operands_agree(mode: Mode, adjust: impl Fn(&mut Machine, u64) + Sync) {
    let groups = in_parallel(&encodings(mode), |chunk| {
        let mut scout = Machine::new(mode);
        let mut native = machine(mode, true);
        let mut direct = machine(mode, true);
        // A verified run leaves in front of the element of a string that crosses
        // a page, after the elements before it.
        #[cfg(target_arch = "aarch64")]
        {
            native.cpu.jit_host.verify = false;
        }
        let mut groups = BTreeMap::new();
        for (map, insn) in chunk {
            let outcome = scout.step(insn);
            if matches!(outcome, Direct::Undefined | Direct::Missing(_)) {
                continue;
            }
            let length = super::length(mode, insn, &outcome);
            let insn = [&[FS_OVERRIDE], &insn[..length]].concat();
            let found = check_from(&mut native, &mut direct, &insn, &adjust).unwrap_or_default();
            let defect = found.iter().find(|text| !text.contains(HANDED_OVER));
            if let Some(text) = defect {
                groups.insert(group(*map, &insn), format!("{insn:02x?} {text}"));
            }
        }
        groups
    });
    assert_none(mode, groups);
}

fn assert_native_operands_wrap(mode: Mode) {
    assert_native_operands_agree(mode, |machine, seed| {
        let state = (seed >> 48) as usize & 3;
        let distance = DISTANCES[4 * state + (seed >> 6) as usize % 4];
        place_operand(&mut machine.cpu, mode, end(mode), distance);
    });
}

#[test]
fn mode64_native_operands_wrap_at_the_end_of_the_address_space() {
    assert_native_operands_wrap(Mode::Long);
}

#[test]
fn mode32_native_operands_wrap_at_4_gib() {
    assert_native_operands_wrap(Mode::Protected32);
}
