//! VFP and Advanced SIMD operations of an AArch32 region.
//!
//! The extension registers are one array of 64 words: S0-S31 are words 0-31
//! and D0-D31 are word pairs. An operand here is a word or byte offset into
//! that array, so the overlap of S, D and Q registers needs no other rule.

use super::copies::{View, registers};
use super::op::Address;
use super::scalar::Scalar;
use super::vector::Vector;
use rax_model_arm::decoder::Condition;

/// The effect of one VFP or Advanced SIMD instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdOp {
    /// The runtime's floating-point and SIMD helper runs the instruction. It
    /// writes only extension registers, core registers and FPSCR.
    Helper,
    /// Loads consecutive words (VLDR, VLDM, VPOP and VLD1). They consist of
    /// elements of `1 << element` bytes, each in the byte order of data. Other
    /// code is likely to use registers of `unit` words of them.
    LoadWords {
        first: u8,
        words: u8,
        element: u8,
        unit: u8,
        address: Address,
    },
    /// Stores consecutive words (VSTR, VSTM, VPUSH and VST1).
    StoreWords {
        first: u8,
        words: u8,
        element: u8,
        unit: u8,
        address: Address,
    },
    /// Writes one word, or two consecutive words, from core registers.
    CoreToWords { first: u8, rt: u8, rt2: Option<u8> },
    /// Reads one word, or two consecutive words, into core registers.
    WordsToCore { first: u8, rt: u8, rt2: Option<u8> },
    /// Loads a halfword into a word and clears its upper half (VLDR.16).
    LoadHalf { first: u8, address: Address },
    /// Stores the low halfword of a word (VSTR.16).
    StoreHalf { first: u8, address: Address },
    /// Writes a word with the low halfword of a core register (VMOV.F16).
    CoreToHalf { first: u8, rt: u8 },
    /// Writes `size` bytes at a byte offset of the register array.
    InsertLane { byte: u8, size: u8, rt: u8 },
    /// Reads `size` bytes at a byte offset of the register array.
    ExtractLane {
        byte: u8,
        size: u8,
        signed: bool,
        rt: u8,
    },
    /// Copies the low `size` bytes of a core register to each element of
    /// one D register or two.
    Duplicate { d: u8, quad: bool, size: u8, rt: u8 },
    /// Copies one or two words (scalar VMOV).
    CopyWords { to: u8, from: u8, words: u8 },
    /// FPSCR.NZCV to the condition flags.
    FlagsFromFpscr,
    /// VMRS of the FPSCR.
    ReadFpscr { rt: u8 },
    /// VMSR of the FPSCR. The runtime runs it if it changes one of the
    /// [`FPSCR_MODES`](super::FPSCR_MODES), under which this region was
    /// compiled.
    WriteFpscr { rt: u8 },
    /// Loads structures of two to four elements, each into another register
    /// (VLD2, VLD3 and VLD4).
    LoadStructures {
        layout: Structures,
        address: Address,
    },
    /// Stores structures (VST2, VST3 and VST4).
    StoreStructures {
        layout: Structures,
        address: Address,
    },
    /// Loads one structure into one lane of each register, or into all of
    /// them.
    LoadLane {
        lane: LaneTransfer,
        address: Address,
    },
    /// Stores one structure from one lane of each register. The target is
    /// always [`LaneTarget::One`].
    StoreLane {
        lane: LaneTransfer,
        address: Address,
    },
    /// Scalar VFP data processing. The helper runs it for operands that the
    /// host treats differently.
    Scalar(Scalar),
    /// Advanced SIMD data processing. The helper runs it if the host has no
    /// equivalent.
    Vector(Vector),
}

/// The registers of a list of words. `unit_at` tells how many words a register
/// can have at the next four words.
pub(super) fn parts(list: View, unit_at: impl Fn(View) -> u8) -> impl Iterator<Item = View> {
    let mut done = 0;
    std::iter::from_fn(move || {
        let words = (list.words - done).min(4);
        let first = list.first + done;
        let words = words.min(unit_at(View { first, words }));
        let words = 1 << words.checked_ilog2()?;
        done += words;
        Some(View { first, words })
    })
}

/// The registers of a structure load or store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Structures {
    /// The first D register.
    pub d: u8,
    /// Elements per structure, 2 to 4.
    pub streams: u8,
    /// Distance between the registers of consecutive streams.
    pub spacing: u8,
    /// Consecutive registers per stream.
    pub registers: u8,
    /// Logarithm of the element size in bytes.
    pub size: u8,
}

impl Structures {
    /// The size of the access in bytes.
    pub fn bytes(&self) -> u8 {
        self.streams * self.registers * 8
    }

    /// The registers of one stream.
    pub(super) fn stream(&self, stream: u8) -> View {
        registers(self.d + stream * self.spacing, self.registers == 2)
    }

    /// The elements in memory order, as byte offsets into the register file.
    pub fn elements(self) -> impl Iterator<Item = u8> {
        let elements = 8u8 >> self.size;
        (0..self.registers)
            .flat_map(move |group| (0..elements).map(move |element| (group, element)))
            .flat_map(move |(group, element)| {
                (0..self.streams).map(move |stream| {
                    (self.d + group + stream * self.spacing) * 8 + (element << self.size)
                })
            })
    }
}

/// The registers of a transfer of one structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneTransfer {
    /// The first D register.
    pub d: u8,
    /// Elements per structure, 1 to 4.
    pub streams: u8,
    /// Distance between the registers of consecutive streams.
    pub spacing: u8,
    /// Logarithm of the element size in bytes.
    pub size: u8,
    pub target: LaneTarget,
}

/// The elements that a [`LaneTransfer`] names in each register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneTarget {
    One(u8),
    /// All elements of this many consecutive registers.
    All {
        registers: u8,
    },
}

impl LaneTransfer {
    /// The size of the access in bytes.
    pub fn bytes(&self) -> u8 {
        self.streams << self.size
    }

    /// The first D register of each stream.
    pub fn registers(self) -> impl Iterator<Item = u8> {
        (0..self.streams).map(move |stream| self.d + stream * self.spacing)
    }
}

impl SimdOp {
    /// The condition whose flags the instruction reads.
    pub fn condition(&self) -> Option<Condition> {
        match self {
            SimdOp::Scalar(Scalar::Select { condition, .. }) => Some(*condition),
            _ => None,
        }
    }

    /// The bytes that the instruction transfers and whether it stores them.
    pub fn access(&self) -> Option<(u32, bool)> {
        let (bytes, stores) = match self {
            SimdOp::LoadWords { words, .. } => (words * 4, false),
            SimdOp::StoreWords { words, .. } => (words * 4, true),
            SimdOp::LoadHalf { .. } => (2, false),
            SimdOp::StoreHalf { .. } => (2, true),
            SimdOp::LoadStructures { layout, .. } => (layout.bytes(), false),
            SimdOp::StoreStructures { layout, .. } => (layout.bytes(), true),
            SimdOp::LoadLane { lane, .. } => (lane.bytes(), false),
            SimdOp::StoreLane { lane, .. } => (lane.bytes(), true),
            _ => return None,
        };
        Some((u32::from(bytes), stores))
    }

    /// Whether the instruction writes the condition flags.
    pub fn writes_flags(&self) -> bool {
        matches!(self, SimdOp::FlagsFromFpscr)
    }
}
