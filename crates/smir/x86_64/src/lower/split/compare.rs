//! Instructions with an opmask destination, and moves between opmasks and
//! vector elements.

use super::emit::{Operand, Split, VPAND, VPXOR, compare_equal, vex};
use super::encoding::Evex;
use super::integer::compare_greater;
use crate::{LowerError, X86_GUEST_K_OFFSET};

/// Condition that a comparison tests per element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Compare {
    /// Integer predicate of `VPCMP`: bit 2 complements equal, less than, less
    /// or equal and false.
    Integer {
        predicate: u8,
        unsigned: bool,
    },
    Greater,
    /// `VPTESTM`, or `VPTESTNM` with `none`.
    Test {
        none: bool,
    },
    /// `VCMPPS`, `VCMPPD`.
    FloatingPoint,
    /// `VPMOVB2M`, `VPMOVW2M`, `VPMOVD2M`, `VPMOVQ2M`.
    Signs,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Comparison {
    compare: Compare,
    element: u32,
}

impl Comparison {
    pub(super) fn raises_exceptions(self) -> bool {
        self.compare == Compare::FloatingPoint
    }

    pub(super) fn memory_bytes(self, insn: &Evex) -> u32 {
        if insn.b {
            self.element
        } else {
            insn.vector_bytes()
        }
    }
}

/// Comparison that `insn` performs.
pub(super) fn comparison(insn: &Evex) -> Option<Comparison> {
    let wide = insn.wide_element();
    let equal = Compare::Integer {
        predicate: 0,
        unsigned: false,
    };
    let (compare, element) = match (insn.map, insn.pp, insn.opcode) {
        (1, 1, 0x64) => (Compare::Greater, 1),
        (1, 1, 0x65) => (Compare::Greater, 2),
        (1, 1, 0x66) => (Compare::Greater, 4),
        (2, 1, 0x37) => (Compare::Greater, 8),
        (1, 1, 0x74) => (equal, 1),
        (1, 1, 0x75) => (equal, 2),
        (1, 1, 0x76) => (equal, 4),
        (2, 1, 0x29) => (equal, 8),
        (1, 0 | 1, 0xC2) => (Compare::FloatingPoint, wide),
        (2, 1 | 2, 0x26) => (Compare::Test { none: insn.pp == 2 }, wide / 4),
        (2, 1 | 2, 0x27) => (Compare::Test { none: insn.pp == 2 }, wide),
        (2, 2, 0x29) => (Compare::Signs, wide / 4),
        (2, 2, 0x39) => (Compare::Signs, wide),
        (3, 1, 0x1E | 0x1F | 0x3E | 0x3F) => (
            Compare::Integer {
                predicate: insn.immediate & 7,
                unsigned: insn.opcode & 1 == 0,
            },
            if insn.opcode < 0x20 { wide } else { wide / 4 },
        ),
        _ => return None,
    };
    Some(Comparison { compare, element })
}

impl Split<'_> {
    pub(super) fn comparison(&mut self, comparison: Comparison) -> Result<(), LowerError> {
        let Comparison { compare, element } = comparison;
        let overrides = self.insn.overrides_mxcsr();
        if overrides {
            self.override_mxcsr(None)?;
        }
        self.scoped(|split| {
            let second = split.second(element)?;
            let mut lanes = Vec::with_capacity(2);
            for half in 0..split.halves() {
                let mask = split.writemask(half, element)?;
                lanes.push(split.compare_half(comparison, half, second[half], mask)?);
            }
            split.collect(element, &lanes)
        })?;
        if overrides {
            debug_assert_eq!(compare, Compare::FloatingPoint);
            self.restore_mxcsr();
        }
        Ok(())
    }

    /// All ones in the elements that `mask` selects and that satisfy the
    /// condition.
    fn compare_half(
        &mut self,
        comparison: Comparison,
        half: usize,
        second: Operand,
        mask: Option<u8>,
    ) -> Result<u8, LowerError> {
        let Comparison { compare, element } = comparison;
        if compare == Compare::Signs {
            return self.load(second);
        }
        let mut first = self.first(half);
        let mut second = second;
        if compare == Compare::FloatingPoint
            && let Some(mask) = mask
        {
            // Unselected elements must not raise exceptions.
            first = self.keep_selected(mask, first)?;
            second = self.keep_selected(mask, second)?;
        }
        let first = self.load(first)?;
        let (value, complemented) = match compare {
            Compare::FloatingPoint => {
                let value = self.temporary()?;
                let insn = vex(1, self.insn.pp, 0xC2);
                let predicate = self.insn.immediate & 0x1F;
                self.half_op_imm(insn, value, first, second, predicate);
                (value, false)
            }
            Compare::Greater => {
                let value = self.temporary()?;
                self.half_op(compare_greater(element), value, first, second);
                (value, false)
            }
            Compare::Test { none } => (self.is_zero(element, first, second)?, !none),
            Compare::Integer {
                predicate,
                unsigned,
            } => {
                let value = match predicate & 3 {
                    0 => {
                        let value = self.temporary()?;
                        self.half_op(compare_equal(element), value, first, second);
                        value
                    }
                    // `second > first`, and the complement of `first > second`.
                    1 => {
                        let second = self.load(second)?;
                        self.greater(element, unsigned, second, first)?
                    }
                    2 => {
                        let second = self.load(second)?;
                        self.greater(element, unsigned, first, second)?
                    }
                    _ => {
                        let value = self.temporary()?;
                        self.half_op(VPXOR, value, value, Operand::Register(value));
                        value
                    }
                };
                (value, (predicate & 3 == 2) != (predicate & 4 != 0))
            }
            Compare::Signs => unreachable!("returned above"),
        };
        if complemented {
            self.complement(value, mask);
        } else if let Some(mask) = mask {
            self.half_op(VPAND, value, value, Operand::Register(mask));
        }
        Ok(value)
    }

    /// Write the sign bits of the elements to the destination opmask and clear
    /// its other bits.
    pub(super) fn collect(&mut self, element: u32, lanes: &[u8]) -> Result<(), LowerError> {
        // RCX and RDX are free in here. Only instructions without an effect on
        // the flags combine the parts.
        self.lowerer.code.emit_bytes(&[0x51, 0x52]); // push rcx; push rdx
        let (rcx, rdx) = (1, 2);
        let long = self.long();
        let (reduced, moves) = match element {
            1 => (lanes.to_vec(), vex(1, 1, 0xD7)), // vpmovmskb
            2 => {
                // Saturation keeps the sign when the words become bytes.
                let packed = self.temporary()?;
                let first = lanes[0];
                if let &[_, second] = lanes {
                    let second = Operand::Register(second);
                    self.op(vex(1, 1, 0x63), true, packed, first, second, None);
                    let source = Operand::Register(packed);
                    let order = Some(0xD8);
                    self.op(
                        super::emit::vex_w1(3, 1, 0x00),
                        true,
                        packed,
                        0,
                        source,
                        order,
                    );
                    self.op(vex(1, 1, 0xD7), true, rcx, 0, source, None);
                } else {
                    let high = self.temporary()?;
                    if long {
                        let source = Operand::Register(high);
                        self.op(vex(3, 1, 0x39), true, first, 0, source, Some(1));
                    } else {
                        self.op(VPXOR, false, high, high, Operand::Register(high), None);
                    }
                    let high = Operand::Register(high);
                    self.op(vex(1, 1, 0x63), false, packed, first, high, None);
                    let source = Operand::Register(packed);
                    self.op(vex(1, 1, 0xD7), false, rcx, 0, source, None);
                }
                (Vec::new(), vex(1, 1, 0xD7))
            }
            4 => (lanes.to_vec(), vex(1, 0, 0x50)), // vmovmskps
            _ => (lanes.to_vec(), vex(1, 1, 0x50)), // vmovmskpd
        };
        for (&lane, target) in reduced.iter().zip([rcx, rdx]) {
            self.op(moves, long, target, 0, Operand::Register(lane), None);
        }
        let destination = X86_GUEST_K_OFFSET + i32::from(self.insn.extension) * 8;
        if reduced.len() == 2 && element == 1 {
            let joined = self.temporary()?;
            // vmovd joined, ecx; vpinsrd joined, joined, edx, 1; vmovq
            let (low, high) = (Operand::Register(rcx), Operand::Register(rdx));
            self.op(vex(1, 1, 0x6E), false, joined, 0, low, None);
            self.op(vex(3, 1, 0x22), false, joined, joined, high, Some(1));
            let target = Operand::State(destination);
            self.op(vex(1, 1, 0xD6), false, joined, 0, target, None);
        } else {
            if reduced.len() == 2 {
                let code = &mut self.lowerer.code;
                if element == 4 {
                    // rcx += rdx << 8
                    code.emit_bytes(&[0x48, 0x8D, 0x14, 0xD5, 0, 0, 0, 0]); // lea rdx, [rdx*8]
                    code.emit_bytes(&[0x48, 0x8D, 0x14, 0xD5, 0, 0, 0, 0]);
                    code.emit_bytes(&[0x48, 0x8D, 0x0C, 0x91]); // lea rcx, [rcx+rdx*4]
                } else {
                    // rcx += rdx << 4
                    code.emit_bytes(&[0x48, 0x8D, 0x14, 0xD5, 0, 0, 0, 0]);
                    code.emit_bytes(&[0x48, 0x8D, 0x0C, 0x51]); // lea rcx, [rcx+rdx*2]
                }
            }
            self.lowerer.code.emit_bytes(&[0x48, 0x89, 0x88]); // mov [rax+disp32], rcx
            self.lowerer.code.emit_i32(destination);
        }
        self.lowerer.code.emit_bytes(&[0x5A, 0x59]); // pop rdx; pop rcx
        Ok(())
    }

    /// `VPMOVM2B`, `VPMOVM2W`, `VPMOVM2D`, `VPMOVM2Q`.
    pub(super) fn mask_to_vector(&mut self, element: u32) -> Result<(), LowerError> {
        let mask = self.insn.rm & 7;
        self.each_half(element, |split, half| {
            split.expand_mask(mask, half, element)
        })
    }

    /// `VPBROADCASTMB2Q`, `VPBROADCASTMW2D`: repeat an opmask as an integer.
    pub(super) fn broadcast_mask(&mut self, element: u32) -> Result<(), LowerError> {
        let offset = X86_GUEST_K_OFFSET + i32::from(self.insn.rm & 7) * 8;
        self.each_half(element, |split, _| {
            let value = split.temporary()?;
            let source = Operand::State(offset);
            // vpmovzxbq or vpmovzxwd of the lowest element, then repeat it.
            let extend = if element == 8 {
                vex(2, 1, 0x32)
            } else {
                vex(2, 1, 0x33)
            };
            split.op(extend, false, value, 0, source, None);
            let source = Operand::Register(value);
            split.half_op(super::emit::broadcast(element), value, 0, source);
            Ok(value)
        })
    }
}
