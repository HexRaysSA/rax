//! Random loops of all instruction classes in native code and in the interpreter.
//!
//! A loop mixes scalar, vector, x87, MMX and system instructions of the census
//! with calls, short branches and stores into its own code, so that register
//! files move between native code, helpers, split and staged blocks and the
//! interpreter inside one region. The segments can have bases, the stack another
//! size, and alignment checks or SMAP can be active. Many programs change the
//! flags of the system and exchange the bases of GS. Native code runs in regions
//! with a random number of iterations, in chains and under an instruction budget
//! that can be a single instruction. In front of a slice it can lose its
//! translations or receive a request. The interpreter then runs the same number
//! of instructions, and all registers, flags and the memory have to agree.
//!
//! A comparison follows every instruction that leaves flags undefined.
//!
//! `RAX_MIX_SEED` and `RAX_MIX_COUNT` replace the defaults.

use std::sync::Arc;

use rax_contracts::{RetirementRun, RetirementStop, VcpuExit};
use rax_core::sync::kick::kick_bits;
use vm_memory::{Bytes, GuestAddress, GuestMemory};

use super::census::differential::{
    Random, differences, host_deviates, prepare, undefined_flags, unreliable_exceptions,
};
use super::census::encodings::{Map, generate, has_relative_target, has_vector_index};
use super::census::length;
use super::census::machine::{Direct, Machine, Mode, set_apx};
use super::host::{HostLevel, REDUCED, compile_region, forget_regions, run_regions, with_sparing};
use super::random_operands::{host_name, on_level, randomize, setting, with_random_registers};
use crate::cpu::X86_64Vcpu;
use crate::flags;

const SEED: u64 = 0x3171_2026;
const PROGRAMS: u64 = 250;
/// Instructions after which a program ends at the latest.
const LIMIT: u64 = 600;
/// Distance between two programs. No program reaches this size.
const SPACING: u64 = 0x300;
/// Offset of the loop counter behind the operands of the programs.
const COUNTER: u64 = 0xB00;
/// Offsets of a save area for FXSAVE, one in the standard format of XSAVE and one
/// in its compacted format behind the operands of the programs. Each one crosses
/// the end of a page.
const AREAS: [u64; 3] = [0x1F40, 0x2DC0, 0x3A00];
/// Size of the largest one, in the standard format with PKRU.
const AREA_SIZE: usize = 2696;
/// Interrupt vectors of real mode, and the HLT that all of them point to.
const VECTORS: u64 = 0x2000;
const HANDLER: u64 = 0x2800;
const HLT: u8 = 0xF4;
const ICEBP: u8 = 0xF1;
const NOP: u8 = 0x90;
const XGETBV: [u8; 3] = [0x0F, 0x01, 0xD0];
const CR0_AM: u64 = 1 << 18;
const CR4_SMAP: u64 = 1 << 21;
const AC: u64 = 1 << 18;
/// Linear address of the operand data in user pages. The other pages belong to
/// the supervisor if SMAP is active.
const USER_ALIAS: u64 = 0x40_0000;

/// Execution mode of the CPU and of the code. They differ in compatibility mode.
#[derive(Clone, Copy)]
struct Target {
    machine: Mode,
    code: Mode,
}

impl Target {
    fn name(self) -> &'static str {
        if self.machine == self.code {
            self.code.name()
        } else {
            "compatibility"
        }
    }
}

pub(super) fn below(random: &mut Random, count: usize) -> usize {
    ((random.next() >> 8) % count as u64) as usize
}

pub(super) fn pick<T: Copy>(random: &mut Random, choices: &[T]) -> T {
    choices[below(random, choices.len())]
}

#[derive(Clone, Debug)]
pub(super) enum Item {
    /// An instruction and whether it leaves flags undefined.
    Instruction(Vec<u8>, bool),
    /// A call of the second list of items.
    Call,
    /// `ADD EAX, immediate`. The next [`Item::Patch`] replaces the immediate.
    Patched(u32),
    /// A store of AL or EAX into the immediate of the nearest `Patched`.
    Patch(bool),
}

/// Generator of instructions that continue behind themselves.
pub(super) struct Pool {
    target: Target,
    scout: Machine,
    maps: Vec<(Map, Vec<Vec<u8>>)>,
    random: Random,
    /// Whether the CPU of the program has APX.
    apx: bool,
    /// Whether to use the one-byte and two-byte opcodes only. Regions of these
    /// instructions follow one another most often.
    pub(super) common: bool,
    controls: Controls,
    /// Whether the [`AREAS`] have the alignment that XSAVE needs.
    has_areas: bool,
}

/// Which instructions of [`Pool::control`] a program can have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Controls {
    /// None.
    Off,
    /// PUSHF and POPF, which need no privilege.
    StackFlags,
    /// All of them.
    Supervisor,
}

/// Whether two executions of `insn` can give different results, or change the
/// environment of the rest of the program.
fn is_unsuitable(insn: &[u8]) -> bool {
    let skip = insn
        .iter()
        .take_while(|byte| matches!(byte, 0x66 | 0xF2 | 0xF3 | 0x48))
        .count();
    let (map1, opcode, modrm) = match insn[skip..] {
        [0x0F, opcode, modrm, ..] => (true, opcode, modrm),
        [0xD5, payload, opcode, modrm, ..] => (payload & 0x80 != 0, opcode, modrm),
        [opcode, modrm, ..] => (false, opcode, modrm),
        _ => return false,
    };
    if map1 {
        match opcode {
            // Page tables, control and debug registers, time and MSRs.
            0x06 | 0x20..=0x23 | 0x30..=0x37 => true,
            0x00 | 0x01 => modrm >> 6 == 3 || matches!(modrm >> 3 & 7, 2 | 3 | 6 | 7),
            // Bit offsets in a register reach far away in memory.
            0xA3 | 0xAB | 0xB3 | 0xBB => modrm >> 6 != 3,
            // Segment registers and WAITPKG.
            0xA1 | 0xA9 | 0xB2 | 0xB4 | 0xB5 => true,
            0xAE => modrm >> 6 == 3 && matches!(modrm >> 3 & 7, 0..=3 | 6),
            // RDRAND, RDSEED and RDPID.
            0xC7 => modrm >> 6 == 3,
            _ => false,
        }
    } else {
        // Segment registers, POPF and the interrupt flag. `Pool::control` has
        // the last two.
        matches!(
            opcode,
            0x07 | 0x17 | 0x1F | 0x8E | 0x9D | 0xCA..=0xCF | 0xF4 | 0xFA | 0xFB
        ) || opcode == 0xFF && matches!(modrm >> 3 & 7, 2..=5)
    }
}

impl Pool {
    fn new(target: Target, seed: u64) -> Self {
        let maps = Map::ALL
            .into_iter()
            .map(|map| (map, generate(map, target.code)))
            .filter(|(_, encodings)| !encodings.is_empty())
            .collect();
        Self {
            target,
            scout: Machine::new(target.code),
            maps,
            random: Random(seed),
            apx: true,
            common: false,
            controls: Controls::Off,
            has_areas: false,
        }
    }

    /// Generator for a CPU of `mode` without APX.
    pub(super) fn of_mode(mode: Mode, seed: u64) -> Self {
        let target = Target {
            machine: mode,
            code: mode,
        };
        Self {
            apx: false,
            ..Self::new(target, seed)
        }
    }

    /// Generate the same instructions as another generator with this `seed`.
    pub(super) fn restart(&mut self, seed: u64) {
        self.random = Random(seed);
    }

    /// Instructions of a kernel that change flags of the system or exchange the
    /// bases of GS, with an access that depends on them.
    fn control(&mut self) -> Item {
        let random = &mut self.random;
        let is_long = self.target.code == Mode::Long;
        let choice = match self.controls {
            Controls::StackFlags if self.target.code == Mode::Virtual8086 => below(random, 8),
            Controls::StackFlags => 0,
            Controls::Off | Controls::Supervisor => below(random, 8),
        };
        let code = match choice {
            // Every selector is valid in virtual-8086 mode and gives a base in the RAM.
            5..=7 if self.target.code == Mode::Virtual8086 => pick(
                random,
                &[
                    &[0x8E, 0xC1][..],               // MOV ES, CX
                    &[0x8E, 0xE2],                   // MOV FS, DX
                    &[0x8E, 0xE8],                   // MOV GS, AX
                    &[0x06, 0x0F, 0xA1],             // PUSH ES; POP FS
                    &[0x66, 0x0F, 0xA0, 0x66, 0x07], // PUSH FS; POP ES with 32 bits
                    &[0xC4, 0x4F, 0x11],             // LES CX, [BX + 11h]
                    &[0x66, 0x0F, 0xB4, 0x57, 0x20], // LFS EDX, [BX + 20h]
                    &[0x26, 0x01, 0x0F],             // ADD ES:[BX], CX
                    &[0x64, 0x66, 0x13, 0x17],       // ADC EDX, FS:[BX]
                    &[0x65, 0x28, 0x57, 0xFF],       // SUB GS:[BX - 1], DL
                ],
            )
            .to_vec(),
            0..=2 => {
                // PUSHF; XOR [ESP], flags; POPF. TF would start a trace.
                let flags = pick(
                    random,
                    &[
                        0,
                        flags::bits::IF,
                        flags::bits::IF | flags::bits::CF | flags::bits::ZF,
                        flags::bits::DF | flags::bits::SF | flags::bits::OF,
                        flags::bits::NT,
                        flags::bits::IOPL_MASK,
                        flags::bits::AC,
                        flags::bits::ID | flags::bits::VIF | flags::bits::VIP,
                        flags::bits::RF | flags::bits::VM | 1 << 15,
                    ],
                ) as u32;
                let mut code = vec![0x9C];
                match self.target.code {
                    Mode::Long => code.extend([0x48, 0x81, 0x34, 0x24]),
                    Mode::Protected32 => code.extend([0x81, 0x34, 0x24]),
                    Mode::Real16 | Mode::Virtual8086 => code.extend([0x67, 0x81, 0x34, 0x24]),
                }
                let size = if self.target.code.is_16_bit() { 2 } else { 4 };
                code.extend(&flags.to_le_bytes()[..size]);
                code.push(0x9D);
                code
            }
            // PUSHF; CLI; NOP; POPF.
            3 => vec![0x9C, 0xFA, NOP, 0x9D],
            4 => pick(random, &[&[0xFA][..], &[0xFB], &[0xFA, 0xFB], &[0xFB, NOP]]).to_vec(),
            5 if is_long => vec![0x0F, 0x01, 0xF8], // SWAPGS
            _ if self.target.machine == Mode::Long => {
                // STAC; MOV ECX, [address]; ADD [address + 8], ECX; CLAC.
                let address = USER_ALIAS as u32 + below(random, 0x800) as u32;
                let mut code = vec![0x0F, 0x01, 0xCB, 0x8B];
                let absolute: &[u8] = if is_long { &[0x0C, 0x25] } else { &[0x0D] };
                code.extend(absolute);
                code.extend(address.to_le_bytes());
                code.push(0x01);
                code.extend(absolute);
                code.extend((address + 8).to_le_bytes());
                code.extend([0x0F, 0x01, 0xCA]);
                if below(random, 16) == 0 {
                    // Without STAC the access can fault.
                    code.drain(..3);
                }
                code
            }
            _ => vec![0x0F, 0x01, pick(random, &[0xCA, 0xCB])], // CLAC or STAC
        };
        Item::Instruction(code, false)
    }

    /// Whether `insn` retires, falls through and keeps the pointer registers and
    /// the environment.
    fn is_usable(&mut self, insn: &[u8]) -> bool {
        let mode = self.target.code;
        let reads = |cpu: &X86_64Vcpu| [3, 4, 5, 6, 7].map(|register| cpu.get_reg(register, 8));
        let pc = self.scout.load(insn);
        let cpu = &mut self.scout.cpu;
        if !self.apx {
            set_apx(cpu, false);
        }
        let before = reads(cpu);
        let environment = format!("{:?} {}", cpu.sregs, cpu.xcr0);
        if !matches!(cpu.step(), Ok(None)) {
            return false;
        }
        cpu.drain_smc();
        let distance = cpu.regs.rip.wrapping_sub(pc) as i64;
        let size = length(mode, insn, &Direct::Retired(distance)) as i64;
        size == insn.len() as i64
            && (distance == size || distance == size + 2)
            && environment == format!("{:?} {}", cpu.sregs, cpu.xcr0)
            && !cpu.halted
            && reads(cpu)
                .into_iter()
                .zip(before)
                .all(|(after, before)| after.abs_diff(before) <= 0x100)
    }

    pub(super) fn instruction(&mut self) -> Item {
        loop {
            let maps = if self.common { 2 } else { self.maps.len() };
            let (map, encodings) = &self.maps[below(&mut self.random, maps)];
            let encoding = &encodings[below(&mut self.random, encodings.len())];
            let random = &mut self.random;
            let insn = if below(random, 4) != 0 {
                with_random_registers(*map, encoding, random)
            } else {
                None
            };
            let mut insn = insn.unwrap_or_else(|| encoding.clone());
            // Random vector indices rarely address memory.
            let is_vector_index = matches!(map, Map::Evex) && insn[5] & 0xC7 == 4
                || matches!(map, Map::Vex) && insn[4] & 0xC7 == 4;
            if is_vector_index || is_unsuitable(&insn) {
                continue;
            }
            let Direct::Retired(distance) = self.scout.step(&insn) else {
                continue;
            };
            insn.truncate(length(self.target.code, &insn, &Direct::Retired(distance)));
            if host_deviates(&insn) || unreliable_exceptions(&insn) != 0 || !self.is_usable(&insn) {
                continue;
            }
            let mut code = Vec::new();
            let opcode = insn
                .iter()
                .find(|byte| !matches!(byte, 0x66 | 0x67 | 0x48 | 0xF2 | 0xF3));
            let most_elements = match opcode {
                // MOVS and STOS, which should not reach the code.
                Some(0xA4 | 0xA5 | 0xAA | 0xAB) => Some(12),
                // CMPS, LODS and SCAS, which native code executes in blocks.
                Some(0xA6 | 0xA7 | 0xAC..=0xAF) => Some(100),
                _ => None,
            };
            if let Some(most) = most_elements {
                // MOV ECX, count.
                code.extend([0xB9, below(&mut self.random, most) as u8, 0]);
                if !self.target.code.is_16_bit() {
                    code.extend([0, 0]);
                }
            }
            let undefined = undefined_flags(self.target.code, &insn, 7) != 0;
            // The loop can take a branch that the scout did not take. Its target
            // must not be inside the next instruction, because no comparison
            // would follow the instructions there.
            let is_branch = has_relative_target(&insn) || distance as usize != insn.len();
            code.extend(insn);
            if is_branch {
                code.extend([NOP; 2]);
            }
            return Item::Instruction(code, undefined);
        }
    }

    /// A gather or scatter around `[RBX]`, behind instructions that give it
    /// indices below 64 and a new mask. It clears its mask, so the next pass of
    /// the loop needs another one.
    fn gather_or_scatter(&mut self) -> Item {
        let is_long = self.target.code == Mode::Long;
        let random = &mut self.random;
        let is_evex = below(random, 2) == 0;
        let mut free: Vec<u8> = match (is_long, is_evex) {
            (true, true) => (0..32).collect(),
            (true, false) => (0..16).collect(),
            (false, _) => (0..8).collect(),
        };
        let mut register = || free.swap_remove(below(random, free.len()));
        let [data, index, mask, source] = std::array::from_fn(|_| register());
        let kind = below(random, 4) as u8;
        let wide = (below(random, 2) as u8) << 7;
        let shift = below(random, 32) as u8;
        // The scale and the displacement in front of the fields of the index.
        let address = [(below(random, 4) as u8) << 6, below(random, 64) as u8];
        let prefix = pick(random, &[None, None, Some(0x64)]);
        let inverted = |value: u8, bit: u8, position: u8| (!value >> bit & 1) << position;
        // VPSRLD and VPSRLQ leave six bits of each index.
        let (wide_index, opcode, count) = match kind & 1 {
            0 => (0, 0x72, 26),
            _ => (0x80, 0x73, 58),
        };
        let mut code = Vec::new();
        let vsib = [0x44 | (data & 7) << 3, address[0] | (index & 7) << 3 | 3];
        if is_evex {
            let length = (below(random, 3) as u8) << 5;
            let opmask = 1 + below(random, 7) as u8;
            let is_scatter = below(random, 2) == 0;
            code.extend([
                0x62,
                0x91 | inverted(index, 4, 6) | inverted(index, 3, 5),
                wide_index | (!index & 0xF) << 3 | 5,
                0x40 | inverted(index, 4, 3),
                opcode,
                0xD0 | index & 7,
                count,
            ]);
            // KMOVW K, EAX, ECX or EDX.
            let value = below(random, 3) as u8;
            code.extend([0xC5, 0xF8, 0x92, 0xC0 | opmask << 3 | value]);
            code.extend(prefix);
            code.extend([
                0x62,
                0x22 | inverted(data, 3, 7) | inverted(index, 3, 6) | inverted(data, 4, 4),
                wide | 0x7D,
                length | inverted(index, 4, 3) | opmask,
                0x90 | kind | u8::from(is_scatter) << 4,
            ]);
        } else {
            let length = (below(random, 2) as u8) << 2;
            code.extend([
                0xC4,
                0xC1 | inverted(index, 3, 5),
                (!index & 0xF) << 3 | 5,
                opcode,
                0xD0 | index & 7,
                count,
            ]);
            // VPSLLD moves other bits of the source to the signs of the mask.
            code.extend([
                0xC4,
                0xC1 | inverted(source, 3, 5),
                (!mask & 0xF) << 3 | 5,
                0x72,
                0xF0 | source & 7,
                shift,
            ]);
            code.extend(prefix);
            code.extend([
                0xC4,
                0x22 | inverted(data, 3, 7) | inverted(index, 3, 6),
                wide | (!mask & 0xF) << 3 | length | 1,
                0x90 | kind,
            ]);
        }
        code.extend(vsib);
        code.push(address[1]);
        Item::Instruction(code, false)
    }

    /// An instruction that saves the state of the x87 FPU, of the vector registers
    /// and of APX in one of the [`AREAS`], that restores it from there, or that
    /// reports which of it is in use.
    fn save_or_restore(&mut self) -> Item {
        let mode = self.target.code;
        let random = &mut self.random;
        if below(random, 4) == 0 {
            // MOV ECX, 1 or 0; XGETBV.
            let mut code = if mode.is_16_bit() {
                vec![0x66]
            } else {
                Vec::new()
            };
            code.extend([0xB9, u8::from(below(random, 4) != 0), 0, 0, 0]);
            code.extend(XGETBV);
            return Item::Instruction(code, false);
        }
        // Only software of CPL 0 can use XSAVES and XRSTORS.
        let is_supervisor = self.controls == Controls::Supervisor;
        let kinds: &[(usize, u8, u8)] = match below(random, 3) {
            // FXSAVE and FXRSTOR.
            0 => &[(0, 0xAE, 0), (0, 0xAE, 1)],
            // XSAVE, XSAVEOPT and XRSTOR.
            1 => &[(1, 0xAE, 4), (1, 0xAE, 6), (1, 0xAE, 5)],
            // XSAVEC, XRSTOR, XSAVES and XRSTORS.
            _ if is_supervisor => &[(2, 0xC7, 4), (2, 0xAE, 5), (2, 0xC7, 5), (2, 0xC7, 3)],
            _ => &[(2, 0xC7, 4), (2, 0xAE, 5)],
        };
        let (area, opcode, extension) = pick(random, kinds);
        let requested = match below(random, 4) {
            0 => 0x7,
            1 => 0x8_02E7,
            _ => random.next() as u32 & 0x8_02E7,
        };
        let mut code = Vec::new();
        for (register, value) in [(0, requested), (2, 0)] {
            // MOV EAX, requested; MOV EDX, 0.
            if mode.is_16_bit() {
                code.push(0x66);
            }
            code.push(0xB8 | register);
            code.extend(value.to_le_bytes());
        }
        if mode == Mode::Long && below(random, 2) == 0 {
            code.push(0x48);
        }
        code.extend([0x0F, opcode]);
        let address = (self.target.machine.data() + AREAS[area]).to_le_bytes();
        let extension = extension << 3;
        match mode {
            Mode::Long => code.extend([extension | 4, 0x25]),
            Mode::Protected32 => code.push(extension | 5),
            Mode::Real16 | Mode::Virtual8086 => code.push(extension | 6),
        }
        code.extend(&address[..if mode.is_16_bit() { 2 } else { 4 }]);
        Item::Instruction(code, false)
    }

    fn items(&mut self, count: usize, calls: bool) -> Vec<Item> {
        let has_vectors = !self.common && !self.target.code.is_16_bit();
        let mut items: Vec<_> = (0..count)
            .map(|_| match below(&mut self.random, 12) {
                0 | 1 if calls => Item::Call,
                2..=5 if self.controls != Controls::Off => self.control(),
                6 if has_vectors => self.gather_or_scatter(),
                7 if self.has_areas => self.save_or_restore(),
                _ => self.instruction(),
            })
            .collect();
        if below(&mut self.random, 6) == 0 {
            // The store can be in front of its target or behind it.
            let value = self.random.next() as u32;
            let index = below(&mut self.random, items.len() + 1);
            items.insert(index, Item::Patched(value));
            let index = below(&mut self.random, items.len() + 1);
            let is_byte = below(&mut self.random, 2) == 0;
            items.insert(index, Item::Patch(is_byte));
        }
        items
    }
}

/// Segment bases and other properties of the CPU that runs a program.
#[derive(Clone, Copy, Debug)]
struct Environment {
    /// CS, DS, ES, SS, FS and GS.
    bases: [u64; 6],
    protected: bool,
    other_stack_size: bool,
    alignment_checks: bool,
    /// Whether the CPU has APX.
    apx: bool,
    controls: Controls,
    /// Whether the operand data and the stack are in pages of the supervisor
    /// and the CPU has SMAP.
    smap: bool,
    /// The base that SWAPGS loads.
    other_gs_base: u64,
    state: u64,
    slices: u64,
}

impl Environment {
    fn new(target: Target, random: &mut Random) -> Self {
        let bases: &[u64] = match target.code {
            Mode::Real16 | Mode::Virtual8086 => &[0, 0x10, 0x100, 0xFF0],
            Mode::Long | Mode::Protected32 => &[0, 0, 0x10, 0x801, 0x5000, 0xFFFF_FFF0],
        };
        let mut base = [0; 6];
        base[4] = pick(random, bases) & 0xFFFF;
        base[5] = pick(random, bases) & 0xFFFF;
        let is_segmented = target.code != Mode::Long && below(random, 2) == 0;
        if is_segmented {
            base = std::array::from_fn(|_| pick(random, bases));
            base[0] = pick(random, &[0, 0x10, 0x3000]);
        }
        // These run at CPL 3.
        let alignment_checks = target.code != Mode::Real16 && below(random, 8) == 0;
        let controls = match below(random, 3) {
            0 => Controls::Off,
            _ if alignment_checks || target.code == Mode::Virtual8086 => Controls::StackFlags,
            _ => Controls::Supervisor,
        };
        Self {
            bases: base,
            protected: below(random, 2) == 0,
            other_stack_size: is_segmented
                && target.code != Mode::Virtual8086
                && below(random, 4) == 0,
            alignment_checks,
            apx: target.machine == Mode::Long && below(random, 2) == 0,
            controls,
            smap: target.machine == Mode::Long && !alignment_checks && below(random, 2) == 0,
            other_gs_base: pick(random, bases) & 0xFFFF,
            state: random.next(),
            slices: random.next(),
        }
    }

    fn apply(&self, target: Target, cpu: &mut X86_64Vcpu, pc: u64) {
        if target.machine != target.code {
            // Compatibility mode has 32-bit registers.
            (cpu.sregs.cs.l, cpu.sregs.cs.db) = (false, true);
            for register in 0..8 {
                let value = cpu.get_reg(register, 8);
                cpu.set_reg(register, value & 0xFFFF_FFFF, 8);
            }
        }
        let sregs = &mut cpu.sregs;
        let segments = [
            &mut sregs.cs,
            &mut sregs.ds,
            &mut sregs.es,
            &mut sregs.ss,
            &mut sregs.fs,
            &mut sregs.gs,
        ];
        for (index, (segment, base)) in segments.into_iter().zip(self.bases).enumerate() {
            segment.base = base;
            if target.machine != target.code && index != 0 {
                segment.db = true;
            }
        }
        if target.code == Mode::Real16 {
            sregs.cr0 |= u64::from(self.protected);
            sregs.idt.base = VECTORS;
            sregs.idt.limit = 0x3FF;
        }
        sregs.ss.db ^= self.other_stack_size;
        if self.smap {
            sregs.cr4 |= CR4_SMAP;
        }
        cpu.kernel_gs_base = self.other_gs_base;
        set_apx(cpu, self.apx);
        cpu.regs.rip = pc - self.bases[0];
        if self.alignment_checks {
            cpu.sregs.cr0 |= CR0_AM;
            cpu.regs.rflags |= AC;
        }
        if self.alignment_checks && target.code != Mode::Virtual8086 {
            cpu.sregs.cs.selector |= 3;
            cpu.sregs.ss.selector |= 3;
        }
        if target.code == Mode::Virtual8086 {
            // IOPL and CR4.VME decide whether the program can change IF, or VIF
            // instead of it. Most programs have an IOPL of 3, because the first
            // exception ends a program.
            const CR4_VME: u64 = 1 << 0;
            let choice = self.state >> 44;
            if choice & 3 == 0 {
                let iopl = choice >> 2 & 3;
                cpu.regs.rflags = cpu.regs.rflags & !flags::bits::IOPL_MASK | iopl << 12;
            }
            if choice >> 4 & 1 != 0 {
                cpu.sregs.cr4 |= CR4_VME;
            }
        }
    }

    /// Map the memory of a machine in long mode, and its operand data a second
    /// time for the user.
    fn map_pages(&self, machine: &Machine) {
        const PAGE_DIRECTORY: u64 = 0x3000;
        const LARGE_PAGE: u64 = 0x83;
        const USER: u64 = 4;
        let rights = LARGE_PAGE | if self.smap { 0 } else { USER };
        let entries = [rights, 0x20_0000 | rights, 0x20_0000 | LARGE_PAGE | USER];
        for (index, entry) in entries.into_iter().enumerate() {
            let address = GuestAddress(PAGE_DIRECTORY + index as u64 * 8);
            machine.memory.write_obj(entry, address).unwrap();
        }
    }
}

#[derive(Clone)]
struct Program {
    body: Vec<Item>,
    callee: Vec<Item>,
    iterations: u8,
    released: u16,
    environment: Environment,
}

/// Machine code and the offsets behind instructions that leave flags undefined.
struct Code {
    bytes: Vec<u8>,
    undefined: Vec<u64>,
}

impl Program {
    /// Whether regions keep registers of the guest in the state where they can.
    fn spares(&self) -> bool {
        self.environment.state >> 50 & 1 != 0
    }

    /// Code at the linear address `pc`. The loop starts with the pointers:
    ///
    /// `MOV BYTE [counter], n; L: pointers; body; DEC BYTE [counter]; JNZ L; HLT;
    /// callee; RET released; HLT`.
    ///
    /// Additions in front of the body name R8 to R15 if the program
    /// [spares](Self::spares) registers, because only regions without a free register
    /// do so.
    fn assemble(&self, target: Target, pc: u64) -> Code {
        let mode = target.code;
        let word = if mode.is_16_bit() { 2 } else { 4 };
        let memory = |opcode: u8, reg: u8, address: u64| {
            let mut bytes = vec![opcode];
            match mode {
                Mode::Long => bytes.extend([reg | 0x04, 0x25]),
                Mode::Protected32 => bytes.push(reg | 0x05),
                Mode::Real16 | Mode::Virtual8086 => bytes.push(reg | 0x06),
            }
            bytes.extend(&address.to_le_bytes()[..word]);
            bytes
        };
        let counter = target.machine.data() + COUNTER;
        let mut bytes = memory(0xC6, 0, counter);
        bytes.push(self.iterations);
        let start = bytes.len();
        // EBX, ESP, EBP, ESI and EDI.
        let (data, stack) = (target.machine.data(), Self::stack(target));
        for (register, value) in [
            (3, data),
            (4, stack),
            (5, stack + 0x80),
            (6, data + 0x100),
            (7, data + 0x400),
        ] {
            bytes.push(0xB8 | register);
            bytes.extend(&value.to_le_bytes()[..word]);
        }
        // CLD.
        bytes.push(0xFC);
        if mode == Mode::Long && self.spares() {
            // ADD R8, R9; ADD R10, R11; ADD R12, R13; ADD R14, R15.
            for register in [0, 2, 4, 6] {
                bytes.extend([0x4D, 0x01, 0xC8 | register << 3 | register]);
            }
        }
        let mut undefined = Vec::new();
        let (mut calls, mut patched, mut patches) = (Vec::new(), None, Vec::new());
        let mut emit = |bytes: &mut Vec<u8>, items: &[Item]| {
            for item in items {
                match item {
                    Item::Instruction(insn, has_undefined) => {
                        bytes.extend(insn);
                        if *has_undefined {
                            undefined.push(bytes.len() as u64);
                            // CMP ECX, EDX.
                            bytes.extend([0x39, 0xD1]);
                        }
                    }
                    Item::Call => {
                        bytes.push(0xE8);
                        calls.push(bytes.len());
                        bytes.extend(&[0; 4][..word]);
                    }
                    Item::Patched(value) => {
                        bytes.push(0x05);
                        patched = Some(bytes.len());
                        bytes.extend(&value.to_le_bytes()[..word]);
                    }
                    Item::Patch(is_byte) => {
                        let code = memory(0x89 - u8::from(*is_byte), 0, 0);
                        bytes.extend(code);
                        patches.push(bytes.len() - word);
                    }
                }
            }
        };
        emit(&mut bytes, &self.body);
        bytes.extend([NOP; 4]);
        bytes.extend(memory(0xFE, 0x08, counter));
        bytes.extend([0x0F, 0x85]);
        let back = start as i64 - (bytes.len() + word) as i64;
        bytes.extend(&back.to_le_bytes()[..word]);
        bytes.push(HLT);
        let callee = bytes.len();
        emit(&mut bytes, &self.callee);
        bytes.extend([NOP; 4]);
        bytes.push(0xC2);
        bytes.extend(self.released.to_le_bytes());
        bytes.push(HLT);
        for call in calls {
            let distance = callee as i64 - (call + word) as i64;
            bytes[call..call + word].copy_from_slice(&distance.to_le_bytes()[..word]);
        }
        for patch in patches {
            // Without a target, the store goes to the operand data.
            let address = patched.map_or(data, |offset| {
                (pc + offset as u64).wrapping_sub(self.environment.bases[1])
            });
            bytes[patch..patch + word].copy_from_slice(&address.to_le_bytes()[..word]);
        }
        assert!(bytes.len() < SPACING as usize, "{}", bytes.len());
        Code { bytes, undefined }
    }

    fn stack(target: Target) -> u64 {
        match target.machine {
            Mode::Long | Mode::Protected32 => 0x30_0000,
            Mode::Real16 | Mode::Virtual8086 => 0xF000,
        }
    }
}

struct Pair {
    native: Machine,
    direct: Machine,
}

impl Pair {
    fn new(target: Target) -> Self {
        let mut pair = Self {
            native: Machine::new(target.machine),
            direct: Machine::new(target.machine),
        };
        pair.direct.cpu.jit_disabled_by_embedder = true;
        for machine in [&mut pair.native, &mut pair.direct] {
            let vector = (HANDLER as u32).to_le_bytes().repeat(0x100);
            let write = |bytes: &[u8], address| {
                machine
                    .memory
                    .write_slice(bytes, GuestAddress(address))
                    .unwrap();
            };
            if target.machine == Mode::Real16 {
                write(&vector, VECTORS);
                write(&[HLT; 16], HANDLER);
            }
        }
        pair
    }

    fn start(&mut self, target: Target, program: &Program, pc: u64, code: &[u8]) {
        for machine in [&mut self.native, &mut self.direct] {
            machine.memory.write_slice(code, GuestAddress(pc)).unwrap();
            prepare(machine, pc, program.environment.state & 0xFF);
            randomize(machine, program.environment.state);
            let has_memory_code = program.environment.state >> 40 & 0xF != 0;
            machine.cpu.set_jit_mem(has_memory_code);
            machine.cpu.set_jit_call(has_memory_code);
            program.environment.apply(target, &mut machine.cpu, pc);
            if target.machine == Mode::Long {
                program.environment.map_pages(machine);
            }
            fill_areas(machine, &program.environment);
            machine.cpu.mmu.flush_tlb();
        }
        // Another program was at this address.
        forget_regions(&mut self.native.cpu);
        self.direct.cpu.drain_smc();
    }
}

/// Write a valid image with random registers to each of the [`AREAS`].
fn fill_areas(machine: &Machine, environment: &Environment) {
    /// x87, SSE, AVX and AVX-512.
    const COMPONENTS: u64 = 0xE7;
    let mut random = Random(environment.state ^ 0xA4EA);
    for (index, offset) in AREAS.into_iter().enumerate() {
        let mut image: Vec<u8> = (0..AREA_SIZE / 8)
            .flat_map(|_| random.next().to_le_bytes())
            .collect();
        let choice = random.next();
        // All exceptions are masked, and FSW.ES and FSW.B are clear.
        let mxcsr = 0x1F80 | choice as u32 & 0xE07F;
        image[..2].copy_from_slice(&0x037Fu16.to_le_bytes());
        image[2] &= 0x7F;
        image[3] &= 0x7F;
        image[24..28].copy_from_slice(&mxcsr.to_le_bytes());
        let format = if index == 2 { 1 << 63 | COMPONENTS } else { 0 };
        let header = [choice >> 32 & COMPONENTS, format, 0, 0, 0, 0, 0, 0];
        for (field, bytes) in header.iter().zip(image[512..576].chunks_exact_mut(8)) {
            bytes.copy_from_slice(&u64::to_le_bytes(*field));
        }
        let address = environment.bases[1] + machine.mode.data() + offset;
        machine
            .memory
            .write_slice(&image, GuestAddress(address & 0xFFFF_FFFF))
            .unwrap();
    }
}

/// Bytes of the guest memory without the page tables. The two CPUs may mark
/// translations as accessed at different times.
///
/// # Safety
///
/// Nothing may write to the memory while the slices exist.
unsafe fn image(machine: &Machine) -> [&[u8]; 2] {
    let len = machine.memory.last_addr().0 as usize + 1;
    let slice = machine.memory.get_slice(GuestAddress(0), len).unwrap();
    // SAFETY: the mapping holds `len` bytes, lives as long as `machine`, and the
    // caller excludes writes.
    let bytes = unsafe { std::slice::from_raw_parts(slice.ptr_guard().as_ptr(), len) };
    [&bytes[..0x1000], &bytes[0x4000..]]
}

fn compare_machines(pair: &Pair, undefined: u64) -> Vec<String> {
    let mut found = differences(&pair.native, &pair.direct, undefined, &[]);
    let [native, direct] = [&pair.native, &pair.direct].map(|machine| &machine.cpu.sregs);
    if native != direct {
        found.push(format!("native {native:x?}\ninterpreter {direct:x?}"));
    }
    // SAFETY: no vCPU runs while the slices exist.
    let (native, direct) = unsafe { (image(&pair.native), image(&pair.direct)) };
    for (part, start) in [(0, 0), (1, 0x4000)] {
        if native[part] == direct[part] {
            continue;
        }
        let differs = |&offset: &usize| native[part][offset] != direct[part][offset];
        let offset = (0..native[part].len()).find(differs).unwrap();
        found.push(format!(
            "memory at {:#x}: native={:02x?} interpreter={:02x?}",
            start + offset,
            &native[part][offset..(offset + 16).min(native[part].len())],
            &direct[part][offset..(offset + 16).min(direct[part].len())]
        ));
    }
    found
}

/// Region at RIP, from the region table or compiled now. Regions at odd addresses
/// are optimized.
fn ensure_region(cpu: &mut X86_64Vcpu, allow_call: bool) -> Option<Arc<super::JitRegion>> {
    let rip = cpu.regs.rip;
    let key = cpu.jit_cache_key(rip);
    if !cpu.jit_cache.contains_key(&key) {
        let region = compile_region(cpu, allow_call, rip % 2 == 1);
        cpu.jit_cache.insert(key, region);
    }
    let region = cpu.jit_cache.get(&key).cloned().flatten();
    region.filter(|region| cpu.jit_source_pages_accessible(region))
}

/// Whether the regions behind `region` can follow it.
fn has_successors(region: &super::JitRegion) -> bool {
    #[cfg(target_arch = "x86_64")]
    return region.fast_chainable;
    #[cfg(target_arch = "aarch64")]
    return region.max_slice_insns.is_some();
}

/// Whether the status flag of an exception is set that MXCSR does not mask.
fn reports_unmasked_exception(mxcsr: u32) -> bool {
    mxcsr & !(mxcsr >> 7) & 0x3F != 0
}

/// Run a slice of native code. Returns the retired instructions and the reason
/// for the end, or `None` for a region that returned by itself. `chained` counts
/// the instructions of regions that can follow one another.
fn run_slice(
    cpu: &mut X86_64Vcpu,
    random: &mut Random,
    chained: &mut u64,
) -> (u64, Option<RetirementStop>) {
    let before = cpu.insn_count;
    cpu.drain_smc();
    let choice = below(random, 14);
    let region = ensure_region(cpu, below(random, 4) != 0);
    match (choice, region) {
        (0..=5, Some(region)) => {
            let iterations = 1 + random.next() % 4;
            cpu.jit_run_region_native_with_budget(&region, iterations);
            if let Some(exit) = cpu.jit_callout_exit.take() {
                return (cpu.insn_count - before, Some(RetirementStop::Exit(exit)));
            }
            if reports_unmasked_exception(cpu.mxcsr) {
                // The run drops a fault that the guest has no handler for, but the
                // instruction has changed MXCSR. The interpreter repeats it.
                let run = cpu.run_retirement_budget_inner(1).unwrap();
                return (cpu.insn_count - before, Some(run.stop));
            }
        }
        (6..=9, Some(region)) if has_successors(&region) => {
            let hops = pick(random, &[1, 3, 128]);
            let limit = pick(random, &[1, 7, 64, 1000]);
            run_regions(cpu, &region, hops, limit);
            *chained += cpu.insn_count - before;
            if let Some(exit) = cpu.jit_callout_exit.take() {
                // OUTS behind a region of the chain.
                return (cpu.insn_count - before, Some(RetirementStop::Exit(exit)));
            }
            if cpu.jit_has_fault() {
                // The interpreter repeats the instruction.
                let run = cpu.run_retirement_budget_inner(1).unwrap();
                return (cpu.insn_count - before, Some(run.stop));
            }
        }
        _ => {
            let budget = pick(random, &[1, 1, 2, 3, 7, 20, 50, 200]);
            let run = cpu.run_retirement_budget_inner(budget).unwrap();
            assert!(run.retired <= budget, "{} > {budget}", run.retired);
            return (run.retired, Some(run.stop));
        }
    }
    (cpu.insn_count - before, None)
}

/// Run up to `budget` instructions in the interpreter. The delivery of the first
/// `delivered` exceptions does not end the run.
fn follow(cpu: &mut X86_64Vcpu, budget: u64, delivered: u64) -> RetirementRun {
    let (mut retired, mut left) = (0, delivered);
    loop {
        let attempts = budget.saturating_sub(retired).max(1);
        let run = cpu.run_retirement_budget_inner(attempts).unwrap();
        retired += run.retired;
        match run.stop {
            RetirementStop::StateChange if left != 0 => left -= 1,
            // The next instruction raises the exception.
            RetirementStop::BudgetExhausted if left != 0 && retired <= budget => {}
            stop => return RetirementRun { retired, stop },
        }
        if left == 0 && retired == budget {
            let stop = RetirementStop::BudgetExhausted;
            return RetirementRun { retired, stop };
        }
    }
}

/// Whether an instruction of [`Pool::gather_or_scatter`] with a vector index is
/// at the start of `code`.
fn is_gather_or_scatter(code: &[u8]) -> bool {
    has_vector_index(code.strip_prefix(&[0x64]).unwrap_or(code))
}

struct Outcome {
    retired: u64,
    chained: u64,
    /// Regions that keep registers in the state.
    spared: u64,
    reached_end: bool,
}

fn run(
    pair: &mut Pair,
    target: Target,
    program: &Program,
    pc: u64,
) -> Result<Outcome, Vec<String>> {
    let code = program.assemble(target, pc);
    pair.start(target, program, pc, &code.bytes);
    let mut random = Random(program.environment.slices);
    let (mut retired, mut chained, mut spared) = (0, 0, 0);
    let entry = pc - program.environment.bases[0];
    loop {
        let cpu = &mut pair.native.cpu;
        match below(&mut random, 24) {
            0 => cpu.mmu.flush_tlb(),
            1 => cpu.kick.raise(kick_bits::TLB),
            2 => cpu.kick.raise(kick_bits::TLB | kick_bits::SMC),
            3 => cpu.kick.raise(kick_bits::IRQ),
            _ => {}
        }
        let from = cpu.regs.rip;
        let delivered = cpu.exception_entries;
        let slice = || run_slice(cpu, &mut random, &mut chained);
        let ((mut count, mut stop), regions) = with_sparing(program.spares(), slice);
        spared += regions;
        // Native code of an AArch64 host delivers exceptions itself.
        let delivered = cpu.exception_entries - delivered;
        cpu.kick.take(kick_bits::IRQ);
        // The helper of a CALL yields to the VMM after 1 ms with this exit.
        if matches!(stop, Some(RetirementStop::Exit(VcpuExit::Hlt))) && !cpu.halted {
            stop = None;
        }
        let is_stuck = count == 0 && delivered == 0;
        let next = code.bytes.get(cpu.regs.rip.wrapping_sub(entry) as usize..);
        // Native code can return with a part of the elements.
        let is_partial = next.is_some_and(is_gather_or_scatter);
        if stop.is_none() && (is_stuck || is_partial) {
            // The interpreter executes the instruction, which may fault.
            let run = cpu.run_retirement_budget_inner(1).unwrap();
            (count, stop) = (count + run.retired, Some(run.stop));
        }
        let budget = match stop {
            Some(RetirementStop::Fault(_) | RetirementStop::StateChange) => count + 1,
            _ => count,
        };
        let direct = follow(&mut pair.direct.cpu, budget, delivered);
        let stop = stop.unwrap_or(RetirementStop::BudgetExhausted);
        retired += direct.retired;
        let rip = pair.direct.cpu.regs.rip;
        let address = GuestAddress((program.environment.bases[0] + rip) & 0xFFFF_FFFF);
        let next: Option<u8> = pair.direct.memory.read_obj(address).ok();
        if next == Some(ICEBP) && pair.native.cpu.regs.rip == rip + 1 {
            // A callee attempted INT1. RIP stays behind it when the delivery
            // fails, which ends the program in both machines.
            pair.native.cpu.regs.rip = rip;
        }
        let behind = rip.wrapping_sub(entry);
        let undefined = if code.undefined.contains(&behind) {
            0x8D5
        } else {
            0
        };
        let mut found = compare_machines(pair, undefined);
        let (native, interpreted) = (format!("{stop:?}"), format!("{:?}", direct.stop));
        if native != interpreted || count != direct.retired {
            found.push(format!(
                "native ends with {native} after {count}, interpreter with {interpreted} after {}",
                direct.retired
            ));
        }
        if !found.is_empty() {
            found.push(format!(
                "slice of {count} from offset {:#x} up to instruction {retired}",
                from.wrapping_sub(entry)
            ));
            return Err(found);
        }
        let at_end = matches!(next, None | Some(HLT));
        let is_running = matches!(direct.stop, RetirementStop::BudgetExhausted);
        if !is_running || at_end || retired >= LIMIT || behind >= code.bytes.len() as u64 {
            return Ok(Outcome {
                retired,
                chained,
                spared,
                reached_end: at_end && is_running,
            });
        }
    }
}

/// Remove instructions as long as the machines still disagree.
fn minimize(target: Target, pc: u64, program: &Program) -> (Program, Vec<String>) {
    let mut program = program.clone();
    let fails = |program: &Program| run(&mut Pair::new(target), target, program, pc).err();
    let mut message = fails(&program).unwrap_or_else(|| vec!["fails only in sequence".into()]);
    let parts: [fn(&mut Program) -> &mut Vec<Item>; 2] =
        [|program| &mut program.body, |program| &mut program.callee];
    for _ in 0..2 {
        for part in parts {
            let mut index = 0;
            while index < part(&mut program).len() {
                let mut shorter = program.clone();
                part(&mut shorter).remove(index);
                if let Some(found) = fails(&shorter) {
                    (program, message) = (shorter, found);
                } else {
                    index += 1;
                }
            }
        }
    }
    (program, message)
}

fn compare(target: Target) {
    compare_on(target, None);
}

/// Compare with native code for a processor of `level`, or for this host.
fn compare_on(target: Target, level: Option<HostLevel>) {
    on_level(level, || compare_programs(target, &host_name(level)));
}

fn compare_programs(target: Target, host: &str) {
    let seed = setting("RAX_MIX_SEED", SEED);
    let count = setting("RAX_MIX_COUNT", PROGRAMS);
    let mut pool = Pool::new(target, seed);
    let mut random = Random(seed ^ 0xC0DE);
    let (first, last) = match target.machine {
        Mode::Long | Mode::Protected32 => (0x10_0000, 0x1F_F000),
        Mode::Real16 | Mode::Virtual8086 => (0x4000, 0x8000),
    };
    let mut pair = Pair::new(target);
    let mut pc = first;
    let (mut retired, mut chained, mut complete, mut failures) = (0, 0, 0, Vec::new());
    let mut spared = 0;
    for index in 0..count {
        if pc + 2 * SPACING > last {
            pair = Pair::new(target);
            pc = first;
        }
        let entry = pc + below(&mut random, 0x40) as u64;
        pc += SPACING + 0x40;
        let environment = Environment::new(target, &mut random);
        pool.apx = environment.apx;
        pool.common = !pool.apx && index % 2 == 0;
        pool.controls = environment.controls;
        pool.has_areas = environment.bases[1] % 64 == 0;
        let program = Program {
            body: pool.items(2 + index as usize % 9, true),
            callee: pool.items(1 + index as usize % 4, false),
            iterations: 1 + below(&mut random, 9) as u8,
            released: pick(&mut random, &[0, 0, 0, 8]),
            environment,
        };
        match run(&mut pair, target, &program, entry) {
            Ok(outcome) => {
                retired += outcome.retired;
                chained += outcome.chained;
                spared += outcome.spared;
                complete += u64::from(outcome.reached_end);
                if !outcome.reached_end {
                    pair = Pair::new(target);
                }
            }
            Err(found) => {
                let (shorter, message) = minimize(target, entry, &program);
                failures.push(format!(
                    "program={index} pc={entry:#x} {found:#?}\nshortest: body {:02x?}\n\
                     callee {:02x?}\n{} iterations, RET {}, {:x?}\n{message:#?}",
                    shorter.body,
                    shorter.callee,
                    shorter.iterations,
                    shorter.released,
                    shorter.environment
                ));
                pair = Pair::new(target);
                if failures.len() >= 4 {
                    break;
                }
            }
        }
    }
    println!(
        "[random-programs] {} host={host} seed={seed} programs={count} complete={complete} \
         retired={retired} chained={chained} spared={spared}",
        target.name()
    );
    assert!(
        failures.is_empty(),
        "{} seed={seed}:\n{}",
        target.name(),
        failures.join("\n\n")
    );
    assert!(complete > count / 5 && retired > 10 * count);
    // Verification compares regions one by one and does not chain them.
    let chains = std::env::var_os("RAX_JIT_VERIFY").is_none();
    assert!(chained > count || !chains, "{chained}");
    // Regions for AArch64 hosts hold all registers.
    let can_spare = target.code == Mode::Long && cfg!(target_arch = "x86_64");
    assert!(spared > count / 10 || !can_spare, "{spared}");
}

#[test]
fn a_rotate_of_apx_keeps_the_registers_of_the_loop() {
    let target = Target {
        machine: Mode::Long,
        code: Mode::Long,
    };
    for slices in 0..64u64 {
        let program = Program {
            // {NF} ROR RAX, [RBX], 1
            body: vec![Item::Instruction(
                vec![0x62, 0xF4, 0xFF, 0x1C, 0xC1, 0x0B, 0x01],
                false,
            )],
            callee: Vec::new(),
            iterations: 4,
            released: 0,
            environment: Environment {
                bases: [0; 6],
                protected: true,
                other_stack_size: false,
                alignment_checks: false,
                apx: true,
                controls: Controls::Off,
                smap: false,
                other_gs_base: 0,
                state: 0x0DD3_B76C_B80C_0EC1,
                slices: slices.wrapping_mul(0x9E37_79B9_7F4A_7C15),
            },
        };
        if let Err(found) = run(&mut Pair::new(target), target, &program, 0x10_0000) {
            panic!("slices {slices}: {found:#?}");
        }
    }
}

/// The instructions of [`Pool::gather_or_scatter`] retire, most of them access
/// memory, and all of them are part of a region.
#[test]
fn gathers_and_scatters_of_a_program_access_the_operands() {
    const COUNT: u64 = 400;
    for code in [Mode::Long, Mode::Protected32] {
        let mut pool = Pool::of_mode(code, SEED);
        let mut machine = Machine::new(code);
        let mut accesses = 0;
        for seed in 0..COUNT {
            let Item::Instruction(bytes, false) = pool.gather_or_scatter() else {
                unreachable!("the instructions change no flags");
            };
            let pc = machine.load(&[&bytes[..], &[HLT]].concat());
            let end = pc + bytes.len() as u64;
            randomize(&mut machine, seed);
            machine.cpu.set_jit_mem(true);
            machine.cpu.regs.rip = pc;
            let region = ensure_region(&mut machine.cpu, true).expect("a region");
            assert!(region.profile.class_at(pc).is_some(), "{bytes:02x?}");
            let mut step = |machine: &mut Machine| {
                let pc = machine.cpu.regs.rip;
                matches!(machine.step_at(pc), Direct::Retired(_))
            };
            assert!(step(&mut machine) && step(&mut machine), "{bytes:02x?}");
            // The last instruction needs RBX, unless its mask is empty.
            let access = machine.cpu.regs.rip;
            machine.cpu.regs.rbx = 0xFFFF_0000;
            accesses += u64::from(!step(&mut machine));
            machine.cpu.regs.rip = access;
            machine.cpu.regs.rbx = code.data();
            assert!(step(&mut machine), "{bytes:02x?}");
            assert_eq!(machine.cpu.regs.rip, end, "{bytes:02x?}");
        }
        println!("[random-programs] {} accesses={accesses}", code.name());
        assert!(accesses > COUNT / 2, "{} {accesses}", code.name());
    }
}

/// Restores work with the first contents of the areas and behind each save.
#[test]
fn saves_and_restores_of_a_program_retire() {
    for code in [Mode::Long, Mode::Protected32, Mode::Real16] {
        let mut pool = Pool::of_mode(code, SEED);
        pool.controls = Controls::Supervisor;
        let mut environment = Environment::new(pool.target, &mut Random(SEED));
        environment.bases = [0; 6];
        let mut machine = Machine::new(code);
        fill_areas(&machine, &environment);
        let mut kinds = std::collections::BTreeSet::new();
        for seed in 0..200 {
            let Item::Instruction(bytes, false) = pool.save_or_restore() else {
                unreachable!("the instructions change no flags");
            };
            let start = machine.load(&[&bytes[..], &[HLT]].concat());
            randomize(&mut machine, seed);
            machine.cpu.set_jit_mem(true);
            machine.cpu.regs.rip = start;
            let region = ensure_region(&mut machine.cpu, true).expect("a region");
            let is_query = bytes.ends_with(&XGETBV);
            let mut last = 0;
            for _ in 0..if is_query { 2 } else { 3 } {
                let pc = machine.cpu.regs.rip;
                assert!(region.profile.class_at(pc).is_some(), "{bytes:02x?}");
                let outcome = machine.step_at(pc);
                assert!(matches!(outcome, Direct::Retired(_)), "{bytes:02x?}");
                last = (pc - start) as usize;
            }
            let end = start + bytes.len() as u64;
            assert_eq!(machine.cpu.regs.rip, end, "{bytes:02x?}");
            let address = match code {
                _ if is_query => 0,
                Mode::Real16 => 2,
                _ => 4,
            };
            kinds.insert(bytes[last..bytes.len() - address].to_vec());
        }
        // XGETBV and eight other instructions, and in 64-bit mode their forms
        // with REX.W.
        let expected = if code == Mode::Long { 17 } else { 9 };
        assert_eq!(kinds.len(), expected, "{kinds:02x?}");
    }
}

/// Without the padding, a branch leads into the instruction behind it.
#[test]
fn every_branch_of_a_program_has_its_padding() {
    for code in [Mode::Long, Mode::Protected32, Mode::Real16] {
        let mut pool = Pool::new(
            Target {
                machine: code,
                code,
            },
            SEED,
        );
        pool.common = true;
        let mut branches = 0;
        for _ in 0..4000 {
            let Item::Instruction(bytes, _) = pool.instruction() else {
                unreachable!("the pool returns instructions");
            };
            let is_padded = bytes.ends_with(&[NOP; 2]);
            let insn = bytes.strip_suffix(&[NOP; 2]).unwrap_or(&bytes);
            if has_relative_target(insn) {
                let displacement = insn.iter().rfind(|&&byte| byte != 0);
                let reaches_padding = displacement == Some(&2);
                assert!(is_padded && reaches_padding, "{} {bytes:02x?}", code.name());
                branches += 1;
            }
        }
        assert!(branches > 10, "{} {branches}", code.name());
    }
}

#[test]
fn mode64_mixed_loops_match_the_interpreter() {
    compare(Target {
        machine: Mode::Long,
        code: Mode::Long,
    });
}

#[cfg(target_arch = "x86_64")]
#[test]
fn mode64_mixed_loops_match_the_interpreter_without_avx() {
    compare_reduced_mode64();
}

#[cfg(target_arch = "aarch64")]
#[test]
fn mode64_mixed_loops_match_the_interpreter_on_armv8() {
    compare_reduced_mode64();
}

fn compare_reduced_mode64() {
    let target = Target {
        machine: Mode::Long,
        code: Mode::Long,
    };
    compare_on(target, Some(REDUCED));
}

#[test]
fn compatibility_mode_mixed_loops_match_the_interpreter() {
    compare(Target {
        machine: Mode::Long,
        code: Mode::Protected32,
    });
}

#[test]
fn mode32_mixed_loops_match_the_interpreter() {
    compare(Target {
        machine: Mode::Protected32,
        code: Mode::Protected32,
    });
}

#[test]
fn mode16_mixed_loops_match_the_interpreter() {
    compare(Target {
        machine: Mode::Real16,
        code: Mode::Real16,
    });
}

/// These programs also load segment registers, and at some IOPL the first
/// instruction that depends on it ends them.
#[test]
fn virtual_8086_mixed_loops_match_the_interpreter() {
    compare(Target {
        machine: Mode::Virtual8086,
        code: Mode::Virtual8086,
    });
}
