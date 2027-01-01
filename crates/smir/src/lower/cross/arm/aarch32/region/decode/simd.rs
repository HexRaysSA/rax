//! VFP and Advanced SIMD instructions.

use super::super::op::{Address, Index, Offset, Op, Value};
use super::super::simd::{LaneTarget, LaneTransfer, SimdOp, Structures};
use super::{Decoder, core_register};
use rax_model_arm::decoder::{Aarch32Decoder, Mnemonic, ThumbDecoder};

/// Logarithms of element sizes in bytes.
const WORD: u8 = 2;
const DOUBLEWORD: u8 = 3;

/// The D register that the split field `extra:number` names.
fn double_register(number: u32, extra: u32) -> u8 {
    (extra << 4 | number) as u8
}

/// The S register that the split field `number:extra` names.
fn single_register(number: u32, extra: u32) -> u8 {
    (number << 1 | extra) as u8
}

impl Decoder<'_> {
    pub(super) fn simd(&self) -> Option<Op> {
        if !self.config.fp.enabled {
            return None;
        }
        let word = if self.thumb {
            if self.insn.size != 4 {
                return None;
            }
            ThumbDecoder::a32_equivalent(self.raw)?
        } else {
            self.raw
        };
        let a32 = Decoder { raw: word, ..*self };
        a32.simd_operation().map(Op::Simd)
    }

    fn simd_operation(&self) -> Option<SimdOp> {
        match self.insn.mnemonic {
            Mnemonic::VLDR | Mnemonic::VSTR => self.vector_transfer(),
            Mnemonic::VLDM | Mnemonic::VSTM | Mnemonic::VPUSH | Mnemonic::VPOP => {
                self.vector_block()
            }
            Mnemonic::VLD1
            | Mnemonic::VLD2
            | Mnemonic::VLD3
            | Mnemonic::VLD4
            | Mnemonic::VST1
            | Mnemonic::VST2
            | Mnemonic::VST3
            | Mnemonic::VST4 => self.vector_elements(),
            Mnemonic::VMRS => self.read_fp_status(),
            Mnemonic::VMSR if self.field(16, 4) == 1 => {
                let rt = core_register(self.field(12, 4))?;
                Some(SimdOp::WriteFpscr { rt })
            }
            Mnemonic::VMSR => None,
            mnemonic
                if mnemonic.as_str().starts_with('v')
                    || mnemonic.aarch32_crypto_feature().is_some() =>
            {
                Some(self.data_processing().unwrap_or(SimdOp::Helper))
            }
            _ => None,
        }
    }

    /// Moves and arithmetic, which cannot fault once the core admits them.
    fn data_processing(&self) -> Option<SimdOp> {
        match self.insn.mnemonic {
            Mnemonic::VMOV => self.vector_move(),
            Mnemonic::VMOV_F16_CORE => self.half_move(),
            Mnemonic::VDUP => self.duplicate(),
            _ => None,
        }
        .or_else(|| self.scalar_operation())
        .or_else(|| self.vector_operation())
    }

    /// The base of a vector transfer. The PC reads as its aligned value.
    fn vector_base(&self) -> Value {
        match self.source(self.field(16, 4)) {
            Value::Const(pc) => Value::Const(pc & !3),
            base => base,
        }
    }

    fn vector_transfer(&self) -> Option<SimdOp> {
        let (number, extra) = (self.field(12, 4), self.field(22, 1));
        let address = |scale: u32| {
            let offset = self.field(0, 8) * scale;
            Address {
                base: self.vector_base(),
                offset: Offset::Const(if self.bit(23) {
                    offset
                } else {
                    offset.wrapping_neg()
                }),
                index: Index::Offset,
                align_mask: scale as u8 - 1,
                as_user: false,
            }
        };
        match self.field(8, 2) {
            1 if self.raw >> 28 == 14 && !self.in_it => {
                let first = single_register(number, extra);
                let address = address(2);
                Some(if self.insn.mnemonic == Mnemonic::VLDR {
                    SimdOp::LoadHalf { first, address }
                } else {
                    SimdOp::StoreHalf { first, address }
                })
            }
            2 => self.word_transfer(single_register(number, extra), 1, WORD, address(4)),
            3 => {
                let first = double_register(number, extra) * 2;
                self.word_transfer(first, 2, DOUBLEWORD, address(4))
            }
            _ => None,
        }
    }

    fn vector_block(&self) -> Option<SimdOp> {
        let (width, first, count) = Aarch32Decoder::vfp_block_registers(self.raw)?;
        let (first, words, element) = if width == 32 {
            (first, count, WORD)
        } else {
            (first * 2, count * 2, DOUBLEWORD)
        };
        let bytes = self.field(0, 8) * 4;
        let (up, writeback) = (self.bit(23), self.bit(21));
        let base = self.vector_base();
        if matches!(base, Value::Const(_)) && (writeback || self.thumb) {
            return None;
        }
        let (offset, index) = match (up, writeback) {
            (true, false) => (0, Index::Offset),
            (true, true) => (bytes, Index::Post),
            (false, true) => (bytes.wrapping_neg(), Index::Pre),
            (false, false) => return None,
        };
        self.word_transfer(
            first,
            words,
            element,
            Address {
                base,
                offset: Offset::Const(offset),
                index,
                align_mask: 3,
                as_user: false,
            },
        )
    }

    /// VLD1 to VLD4 and VST1 to VST4.
    fn vector_elements(&self) -> Option<SimdOp> {
        if !self.bit(23) {
            self.whole_registers()
        } else if self.field(10, 2) == 3 {
            self.all_lanes()
        } else {
            self.one_lane()
        }
    }

    /// The address of a transfer of `bytes` in elements of `1 << size` bytes,
    /// which has to be a multiple of `alignment`. With SCTLR.A, it has to be a
    /// multiple of the size of an element, too.
    fn element_address(&self, bytes: u8, size: u8, alignment: u32) -> Option<Address> {
        let alignment = if self.config.strict_alignment {
            alignment.max(1 << size)
        } else {
            alignment
        };
        let base = Value::Reg(core_register(self.field(16, 4))?);
        let (offset, index) = match self.field(0, 4) {
            15 => (Offset::Const(0), Index::Offset),
            13 => (Offset::Const(u32::from(bytes)), Index::Post),
            rm => (
                Offset::Reg {
                    rm: rm as u8,
                    shift: None,
                    rrx: false,
                    subtract: false,
                },
                Index::Post,
            ),
        };
        Some(Address {
            base,
            offset,
            index,
            align_mask: alignment as u8 - 1,
            as_user: false,
        })
    }

    /// Transfers of whole registers.
    fn whole_registers(&self) -> Option<SimdOp> {
        let (streams, registers, spacing) = match self.field(8, 4) {
            0b0111 => (1, 1, 1),
            0b1010 => (1, 2, 1),
            0b0110 => (1, 3, 1),
            0b0010 => (1, 4, 1),
            0b1000 => (2, 1, 1),
            0b1001 => (2, 1, 2),
            0b0011 => (2, 2, 2),
            0b0100 => (3, 1, 1),
            0b0101 => (3, 1, 2),
            0b0000 => (4, 1, 1),
            0b0001 => (4, 1, 2),
            _ => return None,
        };
        let alignment = self.field(4, 2);
        let is_reserved = match (streams, registers) {
            (1, 1 | 3) | (3, _) => alignment & 2 != 0,
            (1, 2) | (2, 1) => alignment == 3,
            _ => false,
        };
        let d = double_register(self.field(12, 4), self.field(22, 1));
        if is_reserved || d + (streams - 1) * spacing + registers > 32 {
            return None;
        }
        let alignment = if alignment == 0 { 1 } else { 4 << alignment };
        let size = self.field(6, 2) as u8;
        let address = self.element_address(streams * registers * 8, size, alignment)?;
        if streams == 1 {
            return self.word_transfer(d * 2, registers * 2, size, address);
        }
        if size == 3 {
            return None;
        }
        let layout = Structures {
            d,
            streams,
            spacing,
            registers,
            size,
        };
        Some(if self.bit(21) {
            SimdOp::LoadStructures { layout, address }
        } else {
            SimdOp::StoreStructures { layout, address }
        })
    }

    /// Loads of one structure to all lanes.
    fn all_lanes(&self) -> Option<SimdOp> {
        let streams = self.field(8, 2) as u8 + 1;
        let (second, is_aligned) = (self.bit(5), self.bit(4));
        let (size, alignment) = match (streams, self.field(6, 2) as u8) {
            (4, 3) if is_aligned => (2, 16),
            (_, 3) => return None,
            (1, 0) | (3, _) if is_aligned => return None,
            (4, 2) if is_aligned => (2, 8),
            (_, size) if is_aligned => (size, u32::from(streams) << size),
            (_, size) => (size, 1),
        };
        // The bit adds a register to VLD1 and doubles the spacing otherwise.
        let (spacing, registers) = match (streams, second) {
            (1, true) => (1, 2),
            (_, true) => (2, 1),
            (_, false) => (1, 1),
        };
        let d = double_register(self.field(12, 4), self.field(22, 1));
        if !self.bit(21) || d + (streams - 1) * spacing + registers > 32 {
            return None;
        }
        let lane = LaneTransfer {
            d,
            streams,
            spacing,
            size,
            target: LaneTarget::All { registers },
        };
        let address = self.element_address(lane.bytes(), size, alignment)?;
        Some(SimdOp::LoadLane { lane, address })
    }

    /// Transfers of one structure to or from one lane.
    fn one_lane(&self) -> Option<SimdOp> {
        let streams = self.field(8, 2) as u8 + 1;
        let size = self.field(10, 2) as u8;
        let low = self.field(4, u32::from(size) + 1);
        let index = self.field(5 + u32::from(size), 3 - u32::from(size)) as u8;
        // The bits below the index hold the spacing and the alignment.
        let spaced = size != 0 && low >> size & 1 != 0;
        let aligned = low & ((1 << size.max(1)) - 1);
        let alignment = match (streams, size, aligned) {
            (_, _, 0) => 1,
            (1, 1, 1) => 2,
            (1, 2, 3) => 4,
            (2, _, 1) => 2 << size,
            (4, 0 | 1, 1) => 4 << size,
            (4, 2, 1 | 2) => 4 << aligned,
            _ => return None,
        };
        if spaced && streams == 1 {
            return None;
        }
        let spacing = if spaced { 2 } else { 1 };
        let d = double_register(self.field(12, 4), self.field(22, 1));
        if d + (streams - 1) * spacing > 31 {
            return None;
        }
        let lane = LaneTransfer {
            d,
            streams,
            spacing,
            size,
            target: LaneTarget::One(index),
        };
        let address = self.element_address(lane.bytes(), size, alignment)?;
        Some(if self.bit(21) {
            SimdOp::LoadLane { lane, address }
        } else {
            SimdOp::StoreLane { lane, address }
        })
    }

    /// A transfer of consecutive words in elements of `1 << element` bytes.
    fn word_transfer(&self, first: u8, words: u8, element: u8, address: Address) -> Option<SimdOp> {
        let load = match self.insn.mnemonic {
            Mnemonic::VLDR | Mnemonic::VLDM | Mnemonic::VPOP | Mnemonic::VLD1 => true,
            _ => false,
        };
        // VLD1 and VST1 have D registers, too, but vectors are often longer.
        let unit = match self.insn.mnemonic {
            Mnemonic::VLD1 | Mnemonic::VST1 => 4,
            _ if element == DOUBLEWORD => 2,
            _ => 1,
        };
        Some(if load {
            SimdOp::LoadWords {
                first,
                words,
                element,
                unit,
                address,
            }
        } else {
            SimdOp::StoreWords {
                first,
                words,
                element,
                unit,
                address,
            }
        })
    }

    /// VMRS of the FPSCR, to a core register or the flags.
    fn read_fp_status(&self) -> Option<SimdOp> {
        if self.field(16, 4) != 1 {
            return None;
        }
        Some(match core_register(self.field(12, 4)) {
            Some(rt) => SimdOp::ReadFpscr { rt },
            None => SimdOp::FlagsFromFpscr,
        })
    }

    /// The register forms of VMOV between core and extension registers and
    /// between scalar registers.
    fn vector_move(&self) -> Option<SimdOp> {
        let raw = self.raw;
        if raw & 0x0fe0_0ed0 == 0x0c40_0a10 {
            return self.move_pair();
        }
        if raw & 0x0fe0_0f7f == 0x0e00_0a10 {
            let first = single_register(self.field(16, 4), self.field(7, 1));
            let rt = core_register(self.field(12, 4))?;
            return Some(if self.bit(20) {
                SimdOp::WordsToCore {
                    first,
                    rt,
                    rt2: None,
                }
            } else {
                SimdOp::CoreToWords {
                    first,
                    rt,
                    rt2: None,
                }
            });
        }
        if raw >> 28 != 15
            && raw & 0x0f00_0010 == 0x0e00_0010
            && let Some(lane) = Aarch32Decoder::vmov_lane_transfer(raw)
        {
            let byte = lane.d * 8 + lane.lane * lane.bytes;
            let rt = core_register(u32::from(lane.rt))?;
            return Some(if lane.to_core {
                SimdOp::ExtractLane {
                    byte,
                    size: lane.bytes,
                    signed: !lane.unsigned,
                    rt,
                }
            } else {
                SimdOp::InsertLane {
                    byte,
                    size: lane.bytes,
                    rt,
                }
            });
        }
        if raw >> 28 != 15 && raw & 0x0fbf_0ed0 == 0x0eb0_0a40 && self.config.fp.scalar {
            let double = self.bit(8);
            let register = |number: u32, extra: u32| {
                if double {
                    double_register(number, extra) * 2
                } else {
                    single_register(number, extra)
                }
            };
            return Some(SimdOp::CopyWords {
                to: register(self.field(12, 4), self.field(22, 1)),
                from: register(self.field(0, 4), self.field(5, 1)),
                words: if double { 2 } else { 1 },
            });
        }
        None
    }

    /// VMOV.F16 between a core register and the low half of an S register.
    fn half_move(&self) -> Option<SimdOp> {
        if self.in_it {
            return None;
        }
        let first = single_register(self.field(16, 4), self.field(7, 1));
        let rt = core_register(self.field(12, 4))?;
        Some(if self.bit(20) {
            SimdOp::ExtractLane {
                byte: first * 4,
                size: 2,
                signed: false,
                rt,
            }
        } else {
            SimdOp::CoreToHalf { first, rt }
        })
    }

    fn move_pair(&self) -> Option<SimdOp> {
        let rt = core_register(self.field(12, 4))?;
        let rt2 = core_register(self.field(16, 4))?;
        let first = if self.bit(8) {
            double_register(self.field(0, 4), self.field(5, 1)) * 2
        } else {
            single_register(self.field(0, 4), self.field(5, 1))
        };
        let to_core = self.bit(20);
        if to_core && rt == rt2 || !self.bit(8) && first == 31 {
            return None;
        }
        Some(if to_core {
            SimdOp::WordsToCore {
                first,
                rt,
                rt2: Some(rt2),
            }
        } else {
            SimdOp::CoreToWords {
                first,
                rt,
                rt2: Some(rt2),
            }
        })
    }

    /// VDUP from a core register.
    fn duplicate(&self) -> Option<SimdOp> {
        if self.raw >> 28 == 15 || self.raw & 0x0f90_0f5f != 0x0e80_0b10 {
            return None;
        }
        let size = match (self.bit(22), self.bit(5)) {
            (false, false) => 4,
            (false, true) => 2,
            (true, false) => 1,
            (true, true) => return None,
        };
        let d = double_register(self.field(16, 4), self.field(7, 1));
        let quad = self.bit(21);
        if quad && d & 1 != 0 {
            return None;
        }
        Some(SimdOp::Duplicate {
            d,
            quad,
            size,
            rt: core_register(self.field(12, 4))?,
        })
    }
}
