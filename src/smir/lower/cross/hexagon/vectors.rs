//! Allocate immutable V/Q values from the top of the private frame.
//! The low end holds scalar temporaries and expression scratch. Check
//! for overlap once the entire packet has been lowered, before mapping.
use super::*;
use crate::smir::ir::types::{ArchReg, HexagonReg};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Shape {
    Vector,
    Predicate,
}

// A predicate bit becomes a full 0x00 or 0xff byte in the private
// frame. V and Q values then use the same chunk index. Guest Q state
// remains four u32 words and only uses one bit per byte.
const CELLS: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Span {
    base: usize,
    shape: Shape,
}

impl Span {
    pub(super) fn cells(self) -> usize {
        CELLS
    }

    /// All iterations of the emitted loop must be within this span.
    pub(super) fn base(self, count: usize) -> Option<usize> {
        (count != 0 && self.cells() == count).then_some(self.base)
    }
}

/// An exclusive, contiguous copy of 32 original vectors. Each indexed
/// host access masks the dynamic offset to exactly nine bits.
#[derive(Clone, Copy)]
pub(super) struct Bins {
    base: usize,
}

// Both host emitters use a nine-bit cell index.
const _: () = assert!(Bins::CELLS == 1 << 9);

impl Bins {
    const CELLS: usize = 32 * CELLS;

    pub(super) fn base(self) -> usize {
        self.base
    }

    pub(super) fn register(self, index: u8) -> Option<Span> {
        (index < 32).then_some(Span {
            base: self.base + usize::from(index) * CELLS,
            shape: Shape::Vector,
        })
    }
}

#[derive(Clone, Copy)]
enum Bank {
    Vector(usize),
    Predicate(usize),
}

impl Bank {
    fn check(reg: VReg, shape: Shape) -> Option<Self> {
        match (reg, shape) {
            (VReg::Arch(ArchReg::Hexagon(HexagonReg::V(i @ 0..=31))), Shape::Vector) => {
                Some(Self::Vector(i.into()))
            }
            (VReg::Arch(ArchReg::Hexagon(HexagonReg::Q(i @ 0..=3))), Shape::Predicate) => {
                Some(Self::Predicate(i.into()))
            }
            _ => None,
        }
    }
}

fn unpack_mask(byte: u8) -> u64 {
    u64::from_le_bytes(std::array::from_fn(|i| 0u8.wrapping_sub((byte >> i) & 1)))
}

pub(super) fn pack_mask(value: u64) -> u8 {
    // Fold one bit from each byte into the high byte of the product.
    let low = value & 0x0101_0101_0101_0101;
    (low.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

#[derive(Default)]
pub(super) struct Plan {
    inputs: Vec<(Bank, Span)>,
    outputs: Vec<(Bank, Span)>,
}

impl Plan {
    pub(super) fn load(&self, regs: &HexagonRegisters, frame: &mut [u64]) {
        for &(bank, span) in &self.inputs {
            let cells = &mut frame[span.base..span.base + CELLS];
            match bank {
                Bank::Vector(r) => {
                    for (dst, pair) in cells.iter_mut().zip(regs.v[r].chunks_exact(2)) {
                        *dst = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
                    }
                }
                Bank::Predicate(r) => {
                    for (dst, byte) in cells
                        .iter_mut()
                        .zip(regs.q[r].into_iter().flat_map(u32::to_le_bytes))
                    {
                        *dst = unpack_mask(byte);
                    }
                }
            }
        }
    }

    pub(super) fn publish(&self, regs: &mut HexagonRegisters, frame: &[u64]) {
        for &(bank, span) in &self.outputs {
            let cells = &frame[span.base..span.base + CELLS];
            match bank {
                Bank::Vector(r) => {
                    for (pair, &value) in regs.v[r].chunks_exact_mut(2).zip(cells) {
                        pair[0] = value as u32;
                        pair[1] = (value >> 32) as u32;
                    }
                }
                Bank::Predicate(r) => {
                    for (word, group) in regs.q[r].iter_mut().zip(cells.chunks_exact(4)) {
                        *word = u32::from_le_bytes(std::array::from_fn(|i| pack_mask(group[i])));
                    }
                }
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Allocator {
    used: usize,
    // At most a few names per issued instruction. Rebinding a name never
    // invalidates an earlier span, even across reversed pair writes.
    bindings: Vec<(VReg, Span, bool)>,
    inputs: Vec<(Bank, Span)>,
}

impl Allocator {
    pub(super) fn contains(&self, reg: VReg) -> bool {
        self.bindings.iter().any(|&(r, _, _)| r == reg)
    }

    pub(super) fn allocate(&mut self, shape: Shape) -> Option<Span> {
        self.used += CELLS;
        Some(Span {
            base: MAX_CELLS.checked_sub(self.used)?,
            shape,
        })
    }

    pub(super) fn allocate_bins(&mut self) -> Option<Bins> {
        let used = self.used.checked_add(Bins::CELLS)?;
        let base = MAX_CELLS.checked_sub(used)?;
        self.used = used;
        Some(Bins { base })
    }

    pub(super) fn read(&mut self, reg: VReg, shape: Shape) -> Option<Span> {
        if let Some(&(_, span, _)) = self.bindings.iter().find(|&&(r, _, _)| r == reg) {
            return (span.shape == shape).then_some(span);
        }
        // An undefined virtual cannot acquire an architectural input.
        let bank = Bank::check(reg, shape)?;
        let span = self.allocate(shape)?;
        self.inputs.push((bank, span));
        self.bindings.push((reg, span, false));
        Some(span)
    }

    pub(super) fn bind(&mut self, reg: VReg, span: Span) -> Option<()> {
        if !matches!(reg, VReg::Virtual(_)) {
            Bank::check(reg, span.shape)?;
        }
        if let Some(entry) = self.bindings.iter_mut().find(|entry| entry.0 == reg) {
            if entry.1.shape != span.shape {
                return None;
            }
            *entry = (reg, span, true);
        } else {
            self.bindings.push((reg, span, true));
        }
        Some(())
    }

    pub(super) fn finish(self, scalar_end: usize) -> Option<(usize, Plan)> {
        if scalar_end > MAX_CELLS - self.used {
            return None;
        }
        let mut plan = Plan {
            inputs: self.inputs,
            outputs: Vec::new(),
        };
        for (reg, span, written) in self.bindings {
            if written && !matches!(reg, VReg::Virtual(_)) {
                plan.outputs.push((Bank::check(reg, span.shape)?, span));
            }
        }
        Some((
            if self.used == 0 {
                scalar_end
            } else {
                MAX_CELLS
            },
            plan,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicate_frame_expands_and_packs_every_byte_in_guest_order() {
        let q = |i| VReg::Arch(ArchReg::Hexagon(HexagonReg::Q(i)));
        let mut allocator = Allocator::default();
        let mask = allocator.read(q(3), Shape::Predicate).unwrap();
        allocator.bind(q(0), mask).unwrap();
        let (size, plan) = allocator.finish(FIRST_TEMP).unwrap();
        let mut frame = vec![0x5555_5555_5555_5555; size];
        let mut regs = HexagonRegisters::default();
        for start in (0u16..=255).step_by(16) {
            regs.q[3] = std::array::from_fn(|i| {
                u32::from_le_bytes(std::array::from_fn(|j| start as u8 + (4 * i + j) as u8))
            });
            plan.load(&regs, &mut frame);
            for offset in 0..16 {
                let byte = start as u8 + offset as u8;
                let expanded = frame[mask.base + offset].to_le_bytes();
                for (i, &lane) in expanded.iter().enumerate() {
                    assert_eq!(lane, if byte & (1 << i) == 0 { 0 } else { 0xff });
                }
            }
            plan.publish(&mut regs, &frame);
            assert_eq!(regs.q[0], regs.q[3]);
            assert_eq!(regs.q[1], [0; 4]);
            assert_eq!(regs.q[2], [0; 4]);
            assert_eq!(frame[mask.base - 1], 0x5555_5555_5555_5555);
        }
    }
}
