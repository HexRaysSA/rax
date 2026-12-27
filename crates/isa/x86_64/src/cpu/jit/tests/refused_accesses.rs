//! Every memory operand that native code has to leave to the interpreter.
//!
//! A store can change the code that runs it, also through another mapping of its
//! page. The interpreter then executes the new bytes, so native code has to end
//! in front of the store or behind it. A run also has to end behind an access to
//! memory that an embedder watches. The census has no such operands, and the
//! random programs change their code with a `MOV`.
//!
//! In half of the runs, native code has stored to the pages before. The TLB then
//! has entries that must not permit the access any more.
//!
//! `RAX_REFUSED_SEED` and `RAX_REFUSED_STRIDE` replace the defaults. The stride
//! selects one of so many encodings.

use std::sync::Arc;

use rax_contracts::{MemWatch, StopRanges};
use vm_memory::{Bytes, GuestAddress};

use super::super::JitRegion;
use super::census::differential::{
    Random, accept_host_exceptions, differences, follow, host_deviates, is_repeated, prepare,
    undefined_flags,
};
use super::census::encodings::{Map, generate};
use super::census::group;
use super::census::machine::{Machine, Mode};
use super::random_operands::{Failures, retires, setting};

const SEED: u64 = 0x0C0D_E570;
const STRIDE: u64 = 24;
const THREADS: usize = 4;
/// Reported encodings per opcode.
const EXAMPLES: usize = 2;
const PAGE_SIZE: u64 = 0x1000;
/// Bytes in front of the page of the code that are compared.
const IN_FRONT: u64 = 0x100;
/// Offset of the code in its page.
const ENTRY: u64 = 0x400;
/// `ADD EDX, EDX`, or `ADD DX, DX`. It shows that native code reaches the access,
/// and changes the flags that the interpreter takes over there.
const LEAD: [u8; 2] = [0x01, 0xD2];
/// Offset of the instruction with the access.
const ACCESS: u64 = ENTRY + LEAD.len() as u64;
/// Size of the instructions that a store changes.
const TARGET: usize = 96;
/// Distance of the second mapping of all pages of the code and the data.
const OTHER_MAPPING: u64 = 0x40_0000;
/// First and last watched byte, relative to the operand data.
const WATCHED: (u64, u64) = (0x700, 0x9FF);
const HLT: u8 = 0xF4;
const NOP: u8 = 0x90;

/// Where the operands lie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// In the instructions behind the store.
    Behind,
    /// At the end of the page in front and at the start of the page of the code,
    /// where the store continues.
    AcrossPages,
    /// In the instructions behind the store, at the other address of their page.
    /// Only 64-bit code has one here.
    OtherMapping,
    /// In the watched data.
    Watched,
}

const PLACES: [Place; 4] = [
    Place::Behind,
    Place::AcrossPages,
    Place::OtherMapping,
    Place::Watched,
];

/// Map the large page of the code and the data a second time.
fn map_pages_twice(machine: &Machine) {
    const DIRECTORY: u64 = 0x3000;
    const LARGE_PAGE: u64 = 0x20_0000;
    /// Present, writable, user and large.
    const RIGHTS: u64 = 0x87;

    let page = code_page(machine.mode) / LARGE_PAGE * LARGE_PAGE;
    let address = GuestAddress(DIRECTORY + (page + OTHER_MAPPING) / LARGE_PAGE * 8);
    machine.memory.write_obj(page | RIGHTS, address).unwrap();
}

/// Page of the code. The page in front of it holds data.
fn code_page(mode: Mode) -> u64 {
    if mode.is_16_bit() { 0x6000 } else { 0x21_0000 }
}

/// Additions to EDX or DX with different immediates, and a HLT.
fn additions(mode: Mode) -> Vec<u8> {
    const ADD_EDX: [u8; 2] = [0x81, 0xC2];
    let width = if mode.is_16_bit() { 2 } else { 4 };
    let mut code = Vec::new();
    for value in 0x0102_0304u32.. {
        if code.len() == TARGET {
            break;
        }
        code.extend(ADD_EDX);
        code.extend(&value.rotate_left(value & 7).to_le_bytes()[..width]);
    }
    code.push(HLT);
    code
}

/// The bytes from [`IN_FRONT`] of the page of the code to its end.
fn image(mode: Mode, insn: &[u8], place: Place) -> Vec<u8> {
    let mut image = vec![NOP; (IN_FRONT + PAGE_SIZE) as usize];
    let mut write = |offset: u64, code: &[u8]| {
        let start = (IN_FRONT + offset) as usize;
        image[start..start + code.len()].copy_from_slice(code);
    };
    write(ENTRY, &LEAD);
    write(ACCESS, insn);
    let next = ACCESS + insn.len() as u64;
    if place == Place::AcrossPages {
        write(0, &additions(mode));
        let width = if mode.is_16_bit() { 2 } else { 4 };
        let distance = -((next + 1 + width as u64) as i32);
        write(next, &[0xE9]);
        write(next + 1, &distance.to_le_bytes()[..width]);
    } else {
        write(next, &additions(mode));
    }
    image
}

/// Prepare the registers for an access to `place`.
fn point_operands(machine: &mut Machine, insn: &[u8], place: Place, state: u64) {
    const DISTANCES: [u64; 9] = [1, 2, 3, 4, 7, 8, 16, 32, 63];
    /// Distance of the stack. A push changes the instructions below it.
    const STACK: u64 = 0x28;

    let page = code_page(machine.mode);
    prepare(machine, page + ENTRY, state);
    let choice = Random(state).next() >> 8;
    let distance = DISTANCES[choice as usize % DISTANCES.len()];
    let next = page + ACCESS + insn.len() as u64;
    let watched = machine.mode.data() + 0x800;
    let (operand, stack) = match place {
        Place::Behind => (next, next + STACK),
        Place::AcrossPages => (page - distance, page + distance.min(4)),
        Place::OtherMapping => (next + OTHER_MAPPING, next + STACK + OTHER_MAPPING),
        Place::Watched => (watched, watched + STACK),
    };
    let regs = &mut machine.cpu.regs;
    if place == Place::Watched {
        regs.rsi = watched;
        regs.rbp = stack;
    }
    regs.rbx = operand;
    regs.rdi = operand;
    regs.r16 = operand;
    regs.r19 = operand;
    regs.rsp = stack;
    if is_repeated(insn) {
        regs.rcx &= 0x1F;
    }
}

/// A native and a direct CPU, each with its own memory.
struct Pair {
    native: Machine,
    direct: Machine,
    /// `MOV [RBX], CL` in a page of its own, and its address.
    data_store: (JitRegion, u64),
    watch: Arc<MemWatch>,
}

/// What a comparison has found.
struct Outcome {
    differences: Vec<String>,
    /// Whether native code has reached the access.
    is_native: bool,
}

impl Pair {
    fn new(mode: Mode) -> Self {
        let mut native = Machine::new(mode);
        let modrm = if mode.is_16_bit() { 0x0F } else { 0x0B };
        let pc = native.load(&[0x88, modrm, HLT]);
        let region = native.cpu.jit_compile_region().unwrap();
        let direct = Machine::new(mode);
        if mode == Mode::Long {
            map_pages_twice(&native);
            map_pages_twice(&direct);
        }
        let (first, last) = WATCHED;
        let watched = (mode.data() + first, mode.data() + last);
        Self {
            native,
            direct,
            data_store: (region.expect("a store has native code"), pc),
            watch: Arc::new(MemWatch {
                data: StopRanges::new([watched]),
                fetches: StopRanges::default(),
            }),
        }
    }

    /// Forget the last program and start the watch if `place` needs it. If
    /// `is_warm`, native code has stored to the pages of the operands before.
    fn release_pages(&mut self, place: Place, is_warm: bool) {
        let mode = self.native.mode;
        let page = code_page(mode);
        for machine in [&mut self.native, &mut self.direct] {
            machine.cpu.invalidate_code_page(page);
            machine.cpu.mmu.set_mem_recording(false);
            if place == Place::Watched {
                machine.cpu.mmu.set_mem_watch(&self.watch);
            }
        }
        let native = &mut self.native;
        if !is_warm {
            native.cpu.mmu.flush_tlb();
            return;
        }
        let (region, pc) = &self.data_store;
        native.reset_cpu();
        let other = (mode == Mode::Long).then_some(page + OTHER_MAPPING);
        for page in [Some(page), other, Some(mode.data())].into_iter().flatten() {
            native.cpu.regs.rbx = page + 0x10;
            for _ in 0..2 {
                native.cpu.regs.rip = *pc;
                native.cpu.jit_run_region_native(region);
            }
        }
    }

    /// Compare `insn` with an access to `place`. `None` when it does not have
    /// one that native code has to refuse, or has no native code.
    fn compare(&mut self, insn: &[u8], place: Place, state: u64) -> Option<Outcome> {
        let mode = self.native.mode;
        let start = code_page(mode) - IN_FRONT;
        let image = image(mode, insn, place);
        self.release_pages(place, state >> 32 & 1 != 0);
        for machine in [&mut self.native, &mut self.direct] {
            let memory = &machine.memory;
            memory.write_slice(&image, GuestAddress(start)).unwrap();
            point_operands(machine, insn, place, state);
        }
        let Self { native, direct, .. } = self;
        let undefined = undefined_flags(mode, insn, direct.cpu.regs.rcx as u8);
        let page_bytes = |machine: &Machine| {
            let mut bytes = vec![0; image.len()];
            let memory = &machine.memory;
            memory.read_slice(&mut bytes, GuestAddress(start)).unwrap();
            bytes
        };

        follow(&mut direct.cpu, 2).ok()?;
        let has_access = if place == Place::Watched {
            direct.cpu.mmu.has_watched_access()
        } else {
            let first = match place {
                Place::AcrossPages => 0,
                _ => ACCESS as usize + insn.len(),
            };
            let target = IN_FRONT as usize + first..IN_FRONT as usize + first + TARGET;
            page_bytes(direct)[target.clone()] != image[target]
        };
        if !has_access {
            return None;
        }

        let compiled = native.cpu.jit_compile_region_with_options(true, true, None);
        let region = compiled.unwrap()?;
        if region.uses_timestamp || region.uses_io {
            return None;
        }
        let before = native.cpu.insn_count;
        native.cpu.jit_run_region_native_with_budget(&region, 4);
        native.cpu.drain_smc();
        let retired = native.cpu.insn_count - before;
        let mut found = Vec::new();
        if place == Place::Watched && retired > 2 {
            found.push("the run does not end behind the access".into());
        }
        // The interpreter completes what native code has left.
        let left = 2u64.saturating_sub(retired);
        found.extend(follow(&mut native.cpu, left).err());
        found.extend(follow(&mut direct.cpu, retired.saturating_sub(2)).err());
        accept_host_exceptions(native, direct, insn);
        let windows = [(mode.data(), 0xA00)];
        found.extend(differences(native, direct, undefined, &windows));
        if page_bytes(native) != page_bytes(direct) {
            found.push("the page of the code".into());
        }
        let records = |machine: &mut Machine| {
            let mut records = Vec::new();
            machine.cpu.mmu.drain_mem_records(&mut records);
            format!("{records:x?}")
        };
        if records(native) != records(direct) {
            found.push("the records of the watched accesses".into());
        }
        for text in &mut found {
            *text = format!("{retired} retired: {text}");
        }
        Some(Outcome {
            differences: found,
            is_native: retired != 0,
        })
    }

    /// Whether the last instructions have left the page tables of the code. A
    /// scatter store with random indices can hit them.
    fn has_code_mapping(&mut self) -> bool {
        if self.native.mode != Mode::Long {
            return true;
        }
        let machines = [&mut self.native, &mut self.direct];
        let are_intact = machines.map(|machine| {
            let is_intact = machine.restore_code_mapping();
            if !is_intact {
                machine.cpu.mmu.flush_tlb();
            }
            is_intact
        });
        are_intact == [true; 2]
    }
}

/// Results of some encodings.
#[derive(Default)]
struct Summary {
    failures: Failures,
    compared: usize,
    native: usize,
}

fn sweep_chunk(mode: Mode, places: &[Place], seed: u64, work: &[(Map, Vec<u8>)]) -> Summary {
    let mut scout = Machine::new(mode);
    let mut pair = Pair::new(mode);
    let mut random = Random(seed);
    let mut summary = Summary::default();
    for (map, encoding) in work {
        let Some(length) = retires(&mut scout, encoding) else {
            continue;
        };
        let insn = &encoding[..length];
        if host_deviates(insn) {
            continue;
        }
        for &place in places {
            // The register states with even numbers keep the operand pointers.
            let state = random.next() & !1;
            let outcome = pair.compare(insn, place, state);
            if !pair.has_code_mapping() {
                continue;
            }
            let Some(mut outcome) = outcome else {
                continue;
            };
            summary.compared += 1;
            summary.native += usize::from(outcome.is_native);
            if outcome.differences.is_empty() {
                continue;
            }
            let examples = summary.failures.entry(group(*map, insn)).or_default();
            if examples.len() < EXAMPLES {
                outcome.differences.truncate(4);
                let found = outcome.differences.join("; ");
                examples.push(format!("{insn:02x?} {place:?} {state:#x}: {found}"));
            }
        }
    }
    summary
}

fn sweep(mode: Mode) {
    let seed = setting("RAX_REFUSED_SEED", SEED);
    let stride = setting("RAX_REFUSED_STRIDE", STRIDE).max(1);
    let places: Vec<_> = PLACES
        .into_iter()
        .filter(|&place| place != Place::OtherMapping || mode == Mode::Long)
        .collect();
    let mut selection = Random(seed);
    let work: Vec<_> = Map::ALL
        .into_iter()
        .flat_map(|map| {
            generate(map, mode)
                .into_iter()
                .map(move |bytes| (map, bytes))
        })
        .filter(|_| selection.next() % stride == 0)
        .collect();
    let mut all = Summary::default();
    std::thread::scope(|scope| {
        let places = &places;
        let workers: Vec<_> = work
            .chunks(work.len().div_ceil(THREADS))
            .map(|chunk| scope.spawn(move || sweep_chunk(mode, places, seed, chunk)))
            .collect();
        for worker in workers {
            let summary = worker.join().unwrap();
            all.compared += summary.compared;
            all.native += summary.native;
            for (name, examples) in summary.failures {
                all.failures.entry(name).or_default().extend(examples);
            }
        }
    });
    println!(
        "[refused-accesses] {} seed={seed} stride={stride} compared={} native={} failing groups={}",
        mode.name(),
        all.compared,
        all.native,
        all.failures.len()
    );
    for (name, examples) in &all.failures {
        for example in examples {
            println!("{} differs {name}: {example}", mode.name());
        }
    }
    assert!(all.failures.is_empty());
    assert!(all.compared > 200, "{}", all.compared);
    assert!(all.native > all.compared / 2, "{}", all.native);
}

#[test]
fn mode64_accesses_to_code_and_watched_memory_leave_native_code() {
    sweep(Mode::Long);
}

#[test]
fn mode32_accesses_to_code_and_watched_memory_leave_native_code() {
    sweep(Mode::Protected32);
}

#[test]
fn mode16_accesses_to_code_and_watched_memory_leave_native_code() {
    sweep(Mode::Real16);
}

#[test]
fn virtual_8086_accesses_to_code_and_watched_memory_leave_native_code() {
    sweep(Mode::Virtual8086);
}
