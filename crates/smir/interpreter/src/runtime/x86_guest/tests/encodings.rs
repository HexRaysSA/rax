//! Enumeration of the x86 vector, floating-point, MMX and x87 encodings.
//!
//! The enumeration walks the opcode maps instead of an instruction list, so an
//! encoding that the lifter learns to accept is tested without a change here.

use rax_smir::ir::ops::SmirOp;
use rax_smir::ir::types::SourceArch;
use rax_smir::lift::x86_64::X86_64Lifter;
use rax_smir::lift::{ControlFlow, LiftContext, SmirLifter};
use rax_smir::lower::aarch64::is_x86_vector_op;

/// Guest address of every tested instruction.
pub(super) const PC: u64 = 0x40_0000;

/// SplitMix64.
pub(super) struct Rng(pub(super) u64);

impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    pub(super) fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }

    pub(super) fn one_in(&mut self, bound: u64) -> bool {
        self.below(bound) == 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Prefix {
    /// Mandatory prefix 0, 66h, F3h or F2h.
    Legacy(u8),
    Vex {
        pp: u8,
        long: bool,
    },
    Evex {
        pp: u8,
        length: u8,
        broadcast: bool,
        masked: bool,
        zeroing: bool,
    },
    Xop {
        long: bool,
    },
    /// D8h..DFh with the ModRM byte in `Template::opcode`, or [`FWAIT`], which
    /// has no ModRM byte.
    X87(u8),
}

const FWAIT: u8 = 0x9b;

/// One instruction form. Registers, addresses and immediates vary per test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Template {
    pub(super) prefix: Prefix,
    pub(super) map: u8,
    pub(super) opcode: u8,
    pub(super) w: bool,
    pub(super) memory: bool,
    /// Fixed ModRM.reg of an opcode group.
    pub(super) group: Option<u8>,
    /// The instruction has no register in `vvvv`.
    vvvv_reserved: bool,
}

/// An instruction and its lifted operations.
#[derive(Debug)]
pub(super) struct Lifted {
    pub(super) bytes: Vec<u8>,
    pub(super) ops: Vec<SmirOp>,
}

/// Whether the opcode selects its instruction with ModRM.reg.
fn is_group(prefix: Prefix, map: u8, opcode: u8) -> bool {
    match prefix {
        Prefix::X87(_) => false,
        Prefix::Xop { .. } => map == 9 && matches!(opcode, 0x01 | 0x02 | 0x12),
        _ => {
            (map == 1 && matches!(opcode, 0x71..=0x73 | 0xae | 0xc7 | 0x18 | 0x0d))
                || (map == 2 && matches!(opcode, 0xc6 | 0xc7 | 0xf3))
        }
    }
}

/// Whether the memory operand is a VSIB operand.
fn is_vsib(prefix: Prefix, map: u8, opcode: u8) -> bool {
    match prefix {
        Prefix::Vex { .. } => map == 2 && matches!(opcode, 0x90..=0x93),
        Prefix::Evex { .. } => {
            map == 2 && matches!(opcode, 0x90..=0x93 | 0xa0..=0xa3 | 0xc6 | 0xc7)
        }
        _ => false,
    }
}

impl Template {
    /// Encode the instruction with random operands.
    pub(super) fn encode(&self, rng: &mut Rng) -> Vec<u8> {
        let evex = matches!(self.prefix, Prefix::Evex { .. });
        let limit = if evex { 32 } else { 16 };
        let mut reg = rng.below(limit) as u8;
        let mut rm = rng.below(limit) as u8;
        let mut vvvv = rng.below(limit) as u8;
        if rng.one_in(4) {
            rm = reg;
        }
        if rng.one_in(4) {
            vvvv = if rng.one_in(2) { reg } else { rm };
        }
        self.encode_registers(rng, [reg, rm, vvvv])
    }

    /// Encode the instruction with the registers in ModRM.reg, ModRM.rm and
    /// `vvvv`, and with other random operands.
    pub(super) fn encode_registers(&self, rng: &mut Rng, registers: [u8; 3]) -> Vec<u8> {
        let [mut reg, rm, mut vvvv] = registers;
        if let Some(group) = self.group {
            reg = group;
        }
        if self.vvvv_reserved {
            vvvv = 0;
        }
        let mut immediate = rng.next() as u8;
        if rng.one_in(3) {
            immediate &= 0x1f;
        }

        // The memory operand is [rbx + index * scale + disp8] or, without an
        // index, [rbx + disp8]. RBX points into the test memory.
        let vsib = is_vsib(self.prefix, self.map, self.opcode);
        let indexed = vsib || (self.memory && rng.one_in(3));
        let index = if vsib { rm } else { 14 };
        let scale = if vsib {
            rng.below(2) as u8
        } else {
            rng.below(4) as u8
        };
        let mut modrm = vec![];
        if self.memory {
            let low = if indexed { 4 } else { 3 };
            modrm.push(0x40 | ((reg & 7) << 3) | low);
            if indexed {
                modrm.push((scale << 6) | ((index & 7) << 3) | 3);
            }
            modrm.push((rng.below(16) as u8).wrapping_sub(8));
        } else {
            modrm.push(0xc0 | ((reg & 7) << 3) | (rm & 7));
        }
        let (r, r4) = (reg & 8 != 0, reg & 16 != 0);
        let (x, b) = if self.memory {
            (indexed && index & 8 != 0, false)
        } else {
            (rm & 16 != 0, rm & 8 != 0)
        };

        let mut bytes = vec![];
        match self.prefix {
            Prefix::Legacy(prefix) => {
                if prefix != 0 {
                    bytes.push(prefix);
                }
                let rex = (u8::from(self.w) << 3)
                    | (u8::from(r) << 2)
                    | (u8::from(self.memory && x) << 1)
                    | u8::from(b);
                if rex != 0 {
                    bytes.push(0x40 | rex);
                }
                bytes.push(0x0f);
                match self.map {
                    2 => bytes.push(0x38),
                    3 => bytes.push(0x3a),
                    _ => {}
                }
                bytes.push(self.opcode);
            }
            Prefix::Vex { pp, long } => {
                let rxb = (u8::from(!r) << 7) | (u8::from(!(self.memory && x)) << 6);
                bytes.extend([
                    0xc4,
                    rxb | (u8::from(!b) << 5) | self.map,
                    (u8::from(self.w) << 7) | ((!vvvv & 15) << 3) | (u8::from(long) << 2) | pp,
                    self.opcode,
                ]);
            }
            Prefix::Xop { long } => {
                let rxb = (u8::from(!r) << 7) | (u8::from(!(self.memory && x)) << 6);
                bytes.extend([
                    0x8f,
                    rxb | (u8::from(!b) << 5) | self.map,
                    (u8::from(self.w) << 7) | ((!vvvv & 15) << 3) | (u8::from(long) << 2),
                    self.opcode,
                ]);
            }
            Prefix::Evex {
                pp,
                length,
                broadcast,
                masked,
                zeroing,
            } => {
                let mask = if masked { 1 + rng.below(7) as u8 } else { 0 };
                // V' extends the index of a VSIB operand instead of vvvv.
                let high = if vsib {
                    index & 16 != 0
                } else {
                    vvvv & 16 != 0
                };
                bytes.extend([
                    0x62,
                    (u8::from(!r) << 7)
                        | (u8::from(!x) << 6)
                        | (u8::from(!b) << 5)
                        | (u8::from(!r4) << 4)
                        | self.map,
                    (u8::from(self.w) << 7) | ((!vvvv & 15) << 3) | 4 | pp,
                    (u8::from(zeroing) << 7)
                        | (length << 5)
                        | (u8::from(broadcast) << 4)
                        | (u8::from(!high) << 3)
                        | mask,
                    self.opcode,
                ]);
            }
            Prefix::X87(escape) => {
                bytes.push(escape);
                if self.memory {
                    bytes.extend([0x40 | (self.opcode & 0x38) | 3, rng.below(16) as u8]);
                } else {
                    bytes.push(self.opcode);
                }
                return bytes;
            }
        }
        bytes.extend(modrm);
        // Immediates, or bytes that the lifter does not consume.
        bytes.extend([immediate, 0, 0, 0]);
        bytes
    }

    /// Encode and lift the instruction. Returns `None` if the lifter rejects
    /// the chosen operands.
    pub(super) fn lift(&self, rng: &mut Rng) -> Option<Lifted> {
        Lifted::new(self.encode(rng))
    }

    /// Whether the lifter accepts the form and produces a vector operation.
    fn is_vector_instruction(&self, rng: &mut Rng) -> bool {
        (0..6).any(|_| {
            self.lift(rng)
                .is_some_and(|lifted| lifted.ops.iter().any(is_x86_vector_op))
        })
    }
}

impl Lifted {
    /// Lift the first instruction of `bytes`.
    pub(super) fn new(mut bytes: Vec<u8>) -> Option<Self> {
        let mut lifter = X86_64Lifter::strict();
        lifter.set_interpreter_frontiers(true);
        lifter.set_x87_availability_checks(true);
        lifter.set_sse_alignment_checks(true);
        let mut context = LiftContext::new(SourceArch::X86_64);
        let result = lifter.lift_insn(PC, &bytes, &mut context).ok()?;
        if !matches!(result.control_flow, ControlFlow::Fallthrough) {
            return None;
        }
        bytes.truncate(result.bytes_consumed);
        Some(Self {
            bytes,
            ops: result.ops,
        })
    }
}

/// Every form of every vector, floating-point, MMX and x87 instruction that the
/// lifter accepts.
pub(super) fn templates() -> Vec<Template> {
    let mut prefixes = vec![];
    for prefix in [0, 0x66, 0xf3, 0xf2] {
        prefixes.push((Prefix::Legacy(prefix), 1..=3u8));
    }
    for pp in 0..4 {
        for long in [false, true] {
            prefixes.push((Prefix::Vex { pp, long }, 1..=3));
        }
    }
    for long in [false, true] {
        prefixes.push((Prefix::Xop { long }, 8..=10));
    }
    for pp in 0..4 {
        // L'L=3 is only valid as the static rounding mode {rz-sae}.
        for length in 0..4 {
            for broadcast in [false, true] {
                if length == 3 && !broadcast {
                    continue;
                }
                for (masked, zeroing) in [(false, false), (true, false), (true, true)] {
                    let prefix = Prefix::Evex {
                        pp,
                        length,
                        broadcast,
                        masked,
                        zeroing,
                    };
                    prefixes.push((prefix, 1..=6));
                }
            }
        }
    }

    let mut rng = Rng(1);
    let mut templates = vec![];
    for (prefix, maps) in prefixes {
        for (map, opcode, w, memory) in maps.flat_map(|map| {
            (0..=255u8).flat_map(move |opcode| {
                [false, true]
                    .into_iter()
                    .flat_map(move |w| [false, true].map(|memory| (map, opcode, w, memory)))
            })
        }) {
            // 0F 38 and 0F 3A start the opcodes of the other two maps.
            if matches!((prefix, map, opcode), (Prefix::Legacy(_), 1, 0x38 | 0x3a)) {
                continue;
            }
            let groups = if is_group(prefix, map, opcode) {
                (0..8).map(Some).collect()
            } else {
                vec![None]
            };
            for group in groups {
                let form = [false, true].map(|vvvv_reserved| Template {
                    prefix,
                    map,
                    opcode,
                    w,
                    memory,
                    group,
                    vvvv_reserved,
                });
                templates.extend(
                    form.into_iter()
                        .find(|template| template.is_vector_instruction(&mut rng)),
                );
            }
        }
    }
    for escape in [FWAIT].into_iter().chain(0xd8..=0xdf) {
        for modrm in 0..=255u8 {
            if escape == FWAIT && modrm != 0xc0 {
                continue;
            }
            let memory = modrm < 0xc0;
            if memory && modrm & 0xc7 != 0 {
                continue;
            }
            let template = Template {
                prefix: Prefix::X87(escape),
                map: 0,
                opcode: modrm,
                w: false,
                memory,
                group: None,
                vvvv_reserved: true,
            };
            if template.is_vector_instruction(&mut rng) {
                templates.push(template);
            }
        }
    }
    templates
}
