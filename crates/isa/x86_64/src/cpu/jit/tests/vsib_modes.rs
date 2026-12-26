//! Gathers and scatters of 32-bit and 16-bit code segments against the
//! interpreter: 32-bit effective addresses, every segment, and linear addresses
//! that wrap at 4 GiB.

use super::super::profile::InsnClass;
use super::census::differential::{Random, differences};
use super::census::machine::{Machine, Mode};

/// Operand data in the middle of the indexed range.
const CENTER: u64 = 0x400;
const WINDOW: usize = 0xA00;
const SEED: u64 = 0x0005_1BAD;

/// Memory operand with vector register 4 as its index.
#[derive(Clone, Copy, Debug)]
enum Operand {
    /// `[EBX+index*1]`
    Base,
    /// `[EBX+index*4+disp8]`
    Disp8,
    /// `[index*8+disp32]`
    Disp32,
    /// `[EBP+index*2+disp32]`, in SS by default
    Frame,
    /// `[ESP+index*1]`, in SS by default
    Stack,
}

impl Operand {
    const ALL: [Self; 5] = [
        Self::Base,
        Self::Disp8,
        Self::Disp32,
        Self::Frame,
        Self::Stack,
    ];

    /// ModR/M with vector register 2, SIB and displacement.
    fn bytes(self, displacement: u32) -> Vec<u8> {
        let [a, b, c, d] = displacement.to_le_bytes();
        match self {
            Self::Base => vec![0x14, 0x23],
            Self::Disp8 => vec![0x54, 0xA3, 0xFC],
            Self::Disp32 => vec![0x14, 0xE5, a, b, c, d],
            Self::Frame => vec![0x94, 0x65, a, b, c, d],
            Self::Stack => vec![0x14, 0x24],
        }
    }

    fn in_stack_segment(self) -> bool {
        matches!(self, Self::Frame | Self::Stack)
    }
}

/// Every gather and scatter without its operand. In half of the VEX forms and
/// EVEX forms, register extensions without an effect in this mode are set.
fn instructions() -> Vec<Vec<u8>> {
    let mut forms = Vec::new();
    for opcode in 0x90..=0x93u8 {
        for payload in [0x79, 0x7D, 0xF9, 0xFD] {
            let extended = opcode & 1 != 0;
            forms.push(if extended {
                vec![0xC4, 0xC2, payload & !0x40, opcode]
            } else {
                vec![0xC4, 0xE2, payload, opcode]
            });
        }
        for opcode in [opcode, opcode ^ 0x30] {
            for payload in [0x7D, 0xFD] {
                for length in [0x09, 0x29, 0x49] {
                    let extensions = if length == 0x29 { 0xC2 } else { 0xF2 };
                    forms.push(vec![0x62, extensions, payload, length, opcode]);
                }
            }
        }
    }
    forms
}

/// Segment bases of a configuration in the order of DS, ES, SS, FS and GS.
const FLAT: [u64; 5] = [0, 0, 0, 0x1000, 0xFFFF_E000];
const SEGMENTED: [u64; 5] = [0xFFFF_F000, 0x3000, 0x1_2340, 0x1000, 0xFFFF_E000];

fn set_segments(machine: &mut Machine, bases: [u64; 5], code_32: bool) {
    let sregs = &mut machine.cpu.sregs;
    let [ds, es, ss, fs, gs] = bases;
    sregs.ds.base = ds;
    sregs.es.base = es;
    sregs.ss.base = ss;
    sregs.fs.base = fs;
    sregs.gs.base = gs;
    sregs.cs.db = code_32;
}

/// Indices between -31 and 31 and random masks. The upper half of a quadword
/// index has no effect on a 32-bit address.
fn set_vectors(machine: &mut Machine, quadword_index: bool, random: &mut Random) {
    let small = |value: u64| (value % 63) as u32 as u64;
    let mut index = || {
        let low = small(random.next()).wrapping_sub(31) & 0xFFFF_FFFF;
        let high = if quadword_index {
            random.next()
        } else {
            small(random.next()).wrapping_sub(31)
        };
        low | (high << 32)
    };
    let words: [u64; 8] = std::array::from_fn(|_| index());
    let regs = &mut machine.cpu.regs;
    regs.xmm[4] = [words[0], words[1]];
    regs.ymm_high[4] = [words[2], words[3]];
    regs.zmm_high[4] = [words[4], words[5], words[6], words[7]];
    regs.xmm[0] = std::array::from_fn(|_| random.next());
    regs.ymm_high[0] = std::array::from_fn(|_| random.next());
    regs.k[1] = random.next();
}

struct Harness {
    native: Machine,
    direct: Machine,
    random: Random,
    failures: Vec<String>,
    compared: usize,
}

impl Harness {
    fn run(&mut self, insn: &[u8], operand: Operand, prefix: Option<u8>, bases: [u64; 5]) {
        let code_32 = !insn.starts_with(&[0x67]);
        let [ds, es, ss, fs, gs] = bases;
        let base = match prefix {
            Some(0x26) => es,
            Some(0x36) => ss,
            Some(0x64) => fs,
            Some(0x65) => gs,
            _ if operand.in_stack_segment() && prefix.is_none() => ss,
            _ => ds,
        };
        let target = Mode::Protected32.data() + CENTER;
        let effective = target.wrapping_sub(base) as u32;
        let frame = 0x8000_0000u32;
        let displacement = match operand {
            Operand::Frame => effective.wrapping_sub(frame),
            _ => effective,
        };
        let mut code = insn.to_vec();
        code.extend(operand.bytes(displacement));
        let length = code.len() as u64;
        code.push(0xF4);

        let seed = self.random.next();
        let quadword_index = insn[insn.len() - 1] & 1 != 0;
        for machine in [&mut self.native, &mut self.direct] {
            machine.load(&code);
            set_segments(machine, bases, code_32);
            set_vectors(machine, quadword_index, &mut Random(seed));
            let regs = &mut machine.cpu.regs;
            // The upper half of a register has no effect.
            regs.rbx = u64::from(effective) | (seed << 32);
            regs.rbp = u64::from(frame);
            if matches!(operand, Operand::Stack) {
                regs.rsp = effective.into();
            }
        }
        let pc = self.native.cpu.regs.rip;
        let label = format!("{code:02x?} {operand:?} code32={code_32} bases={bases:x?}");
        let region = self
            .native
            .cpu
            .jit_compile_region_with_options(false, true, None)
            .unwrap()
            .unwrap_or_else(|| panic!("no region for {label}"));
        assert_eq!(
            region.profile.class_at(pc),
            Some(InsnClass::Helper),
            "{label}"
        );
        self.native.cpu.jit_run_region(&region);
        assert_eq!(self.native.cpu.regs.rip, pc + length, "{label}");
        self.direct.cpu.step().unwrap();
        self.compared += 1;
        let windows = [(Mode::Protected32.data(), WINDOW)];
        let found = differences(&self.native, &self.direct, 0, &windows);
        if let Some(first) = found.first() {
            self.failures.push(format!("{label}: {first}"));
        }
    }
}

#[test]
fn gathers_and_scatters_outside_64_bit_mode_match_the_interpreter() {
    let mut harness = Harness {
        native: Machine::new(Mode::Protected32),
        direct: Machine::new(Mode::Protected32),
        random: Random(SEED),
        failures: Vec::new(),
        compared: 0,
    };
    for form in instructions() {
        for operand in Operand::ALL {
            for segment in [0, 0x64, 0x65, 0x26, 0x36, 0x3E] {
                let prefix = (segment != 0).then_some(segment);
                for bases in [FLAT, SEGMENTED] {
                    let mut insn: Vec<u8> = prefix.into_iter().collect();
                    insn.extend_from_slice(&form);
                    harness.run(&insn, operand, prefix, bases);
                }
            }
            // The address size prefix selects 32-bit addresses in 16-bit code.
            let insn = [&[0x67][..], &form].concat();
            harness.run(&insn, operand, None, SEGMENTED);
        }
    }
    let Harness {
        compared, failures, ..
    } = harness;
    println!(
        "[vsib] seed={SEED:#x} compared={compared} failing={}",
        failures.len()
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(compared, (16 + 48) * 5 * 13);
}
