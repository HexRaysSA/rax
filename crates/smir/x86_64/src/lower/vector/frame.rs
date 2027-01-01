//! Guest vector registers that a region loads and stores itself.
//!
//! A region without a frame expects every guest vector register and MXCSR in the
//! host. The entry trampoline, or a routine between two regions, transfers all
//! of them at each entry and each exit. A region with a [`X86VectorFrame`]
//! starts and ends with the vector registers in `GuestRegs`, like a region
//! without vector operations. It loads the registers that it names, and stores
//! those that it changes in front of every exit.

use std::collections::{HashMap, HashSet};

use super::super::jit::{Boundary, SharedCode};
use super::{X86_64Lowerer, X86Emitter};
use crate::regalloc::PhysReg;
use rax_smir::ir::SmirFunction;
use rax_smir::ir::ops::{OpKind, X86OpHint};
use rax_smir::ir::types::{ArchReg, BlockId, VReg, X86Reg};

/// Registers in the host that the code of a transfer handles in place.
const INLINE_REGISTERS: u32 = 2;

/// Guest registers in the vector registers and opmasks of the host, one bit for
/// each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Registers {
    vectors: u32,
    opmasks: u8,
}

impl Registers {
    /// The set with `register`, which is empty for one of another file.
    fn of(register: X86Reg) -> Self {
        let mut set = Self::default();
        match register {
            X86Reg::Xmm(index) | X86Reg::Ymm(index) | X86Reg::Zmm(index) => {
                set.vectors = 1 << (index & 31);
            }
            X86Reg::K(index) => set.opmasks = 1 << (index & 7),
            _ => {}
        }
        set
    }

    fn add(&mut self, other: Self) {
        self.vectors |= other.vectors;
        self.opmasks |= other.opmasks;
    }

    fn len(self) -> u32 {
        self.vectors.count_ones() + self.opmasks.count_ones()
    }

    /// Whether 16 vector registers of the host can hold the vectors.
    fn fits_without_evex(self) -> bool {
        self.vectors <= u32::from(u16::MAX)
    }

    /// The part in the 16 vector registers of a host without opmasks. Everything
    /// else is always up to date in the state.
    fn without_evex(self) -> Self {
        Self {
            vectors: self.vectors & u32::from(u16::MAX),
            opmasks: 0,
        }
    }
}

/// Guest vector registers and opmasks of a region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86VectorFrame {
    /// This includes `changed`. An instruction can keep a part of its result.
    used: Registers,
    changed: Registers,
    /// Whether an operation depends on MXCSR or sets a flag in it.
    mxcsr: bool,
}

impl X86VectorFrame {
    /// Frame for the blocks of `func` outside `exits`. `is_scalar` says whether
    /// an operation depends neither on a vector register nor on MXCSR.
    /// `has_zmm` says that the host registers of the region hold ZMM0 to ZMM31
    /// and K0 to K7. Without it, they hold XMM0 to XMM15 or YMM0 to YMM15. The
    /// [split blocks](super::super::split) take everything else from the state,
    /// and this returns `None` if another block needs a register above these.
    pub fn of(
        func: &SmirFunction,
        exits: &HashMap<BlockId, u64>,
        split_blocks: &HashSet<BlockId>,
        is_scalar: fn(&OpKind) -> bool,
        has_zmm: bool,
    ) -> Option<Self> {
        debug_assert!(split_blocks.is_empty() || !has_zmm);
        // The callee-saved vector registers of this host are not saved at the
        // entry of a region without vector registers.
        if cfg!(windows) {
            return None;
        }
        let mut frame = Self {
            used: Registers::default(),
            changed: Registers::default(),
            mxcsr: false,
        };
        func.blocks
            .iter()
            .filter(|block| !exits.contains_key(&block.id))
            .flat_map(|block| {
                let is_split = split_blocks.contains(&block.id);
                block.ops.iter().map(move |op| (op, is_split))
            })
            .all(|(op, is_split)| {
                frame.mxcsr |= !is_scalar(&op.kind) && !is_independent_of_mxcsr(&op.kind);
                let changed = registers_of(op.kind.dests());
                let mut used = registers_of(op.kind.source_vregs());
                used.add(changed);
                if has_zmm {
                    frame.add(used, changed);
                    // A helper performs such an operation on the state.
                    return !super::super::avx10::x86_avx10_sw_bridge_active_on_host(op);
                }
                frame.add(used.without_evex(), changed.without_evex());
                is_split
                    || used.fits_without_evex()
                        && !matches!(op.x86_hint, Some(X86OpHint::EvexOp { .. }))
                        && !super::super::avx10::x86_avx10_sw_bridge_eligible(op)
            })
            .then_some(frame)
    }

    fn add(&mut self, used: Registers, changed: Registers) {
        self.used.add(used);
        self.changed.add(changed);
    }

    /// Whether an operation of the region depends on MXCSR or sets a flag in it.
    pub fn uses_mxcsr(&self) -> bool {
        self.mxcsr
    }
}

/// The guest vector registers and opmasks among `registers`.
fn registers_of(registers: Vec<VReg>) -> Registers {
    let mut set = Registers::default();
    for register in registers {
        if let VReg::Arch(ArchReg::X86(register)) = register {
            set.add(Registers::of(register));
        }
    }
    set
}

/// Whether a vector operation neither reads nor changes MXCSR. Every operation
/// that is not named here counts as one that does.
fn is_independent_of_mxcsr(kind: &OpKind) -> bool {
    match kind {
        OpKind::VLoad { .. }
        | OpKind::VStore { .. }
        | OpKind::PredVLoad { .. }
        | OpKind::PredStore { .. }
        | OpKind::VMov { .. }
        | OpKind::VAnd { .. }
        | OpKind::VAndNot { .. }
        | OpKind::VOr { .. }
        | OpKind::VXor { .. }
        | OpKind::VInterleave { .. }
        | OpKind::VShuffle { .. }
        | OpKind::VByteShuffle { .. }
        | OpKind::VPermute { .. }
        | OpKind::VAlign { .. }
        | OpKind::VCompress { .. }
        | OpKind::VExpand { .. }
        | OpKind::VBlend { .. }
        | OpKind::VBitSelect { .. }
        | OpKind::VLane { .. }
        | OpKind::VMulShiftSat { .. }
        | OpKind::VBroadcast { .. }
        | OpKind::VInsertLane { .. }
        | OpKind::VExtractLane { .. }
        | OpKind::VShift { .. }
        | OpKind::VPackSat { .. }
        | OpKind::VAddSubSat { .. }
        | OpKind::VSadBytes { .. }
        | OpKind::VPopcnt { .. }
        | OpKind::VLeadingZeros { .. }
        | OpKind::VConflict { .. }
        | OpKind::VMultiplyAdd52 { .. }
        | OpKind::VDotProduct { .. }
        | OpKind::VDotProductExt { .. }
        | OpKind::VShuffleBitQM { .. }
        | OpKind::X86Aes { .. }
        | OpKind::X86Sha32 { .. }
        | OpKind::X86MovMask { .. }
        | OpKind::X86MovdQ { .. }
        | OpKind::X86MultiShiftQB { .. }
        | OpKind::X86NarrowInt { .. }
        | OpKind::X86Opmask(..)
        | OpKind::X86PackedAlignRight { .. }
        | OpKind::X86PackedFunnelShift { .. }
        | OpKind::X86PackedRotate { .. }
        | OpKind::X86PackedShift { .. }
        | OpKind::X86PackedShiftImm { .. }
        | OpKind::X86PackedShiftVariable { .. }
        | OpKind::X86PackedShuffleImm { .. }
        | OpKind::X86PermuteBytesWords { .. }
        | OpKind::X86TernaryLogic { .. } => true,
        OpKind::VAdd { elem, .. }
        | OpKind::VSub { elem, .. }
        | OpKind::VMul { elem, .. }
        | OpKind::VDiv { elem, .. }
        | OpKind::VMax { elem, .. }
        | OpKind::VMin { elem, .. }
        | OpKind::VUnary { elem, .. }
        | OpKind::VCmp { elem, .. } => !elem.is_float(),
        _ => false,
    }
}

/// The indices of the bits that `set` has.
fn members(set: u32) -> impl Iterator<Item = u8> + use<> {
    (0..32u8).filter(move |index| set >> index & 1 != 0)
}

impl X86_64Lowerer {
    /// Let the region load and store its vector registers. The caller enters it
    /// without vector registers in the host.
    pub fn set_vector_frame(&mut self, frame: Option<X86VectorFrame>) {
        self.vector_frame = frame;
    }

    /// Whether host vector registers have guest values at the exits of the
    /// region.
    pub(in super::super) fn exits_with_vectors(&self) -> bool {
        self.preserve_vector_mem_helpers && self.vector_frame.is_none()
    }

    /// Registers to store in the state or to load from it. Those that the
    /// region does not change are always up to date there.
    fn transferred_registers(&self, store: bool) -> Registers {
        match self.vector_frame {
            Some(frame) if store => frame.changed,
            Some(frame) => frame.used,
            None if self.sse_xmm16_vector_state || self.avx_ymm16_vector_state => Registers {
                vectors: u16::MAX.into(),
                opmasks: 0,
            },
            None => Registers {
                vectors: u32::MAX,
                opmasks: u8::MAX,
            },
        }
    }

    /// Vector registers of [`Self::transferred_registers`].
    pub(super) fn frame_registers(&self, store: bool) -> impl Iterator<Item = u8> + use<> {
        members(self.transferred_registers(store).vectors)
    }

    /// Opmasks of [`Self::transferred_registers`].
    pub(super) fn frame_opmasks(&self, store: bool) -> impl Iterator<Item = u8> + use<> {
        members(self.transferred_registers(store).opmasks.into())
    }

    /// XMM0 to XMM15 of the host that have no guest value in the region, with a
    /// bit for each. An instruction can use them without a restore.
    pub(in super::super) fn unused_vector_registers(&self) -> u16 {
        self.vector_frame
            .map_or(0, |frame| !frame.used.without_evex().vectors as u16)
    }

    /// Whether the host has the guest MXCSR within the region.
    pub(super) fn has_guest_mxcsr(&self) -> bool {
        self.vector_frame.is_none_or(|frame| frame.mxcsr)
    }

    /// Load the registers of the frame at an entry, or store them where the region
    /// ends. No general register and no flag changes. The code between two regions
    /// takes care of MXCSR (see `jit/chain.rs`).
    pub(in super::super) fn emit_vector_frame(&mut self, boundary: Boundary) {
        let Some(frame) = self.vector_frame else {
            return;
        };
        let store = boundary != Boundary::Entry;
        let mxcsr = frame.mxcsr && (boundary == Boundary::Exit || !self.links_with_mxcsr());
        let count = self.transferred_registers(store).len();
        if count == 0 && !mxcsr {
            if store {
                self.emit_clear_upper_halves();
            }
        } else if count <= INLINE_REGISTERS && !mxcsr {
            self.emit_vector_frame_transfer(store, false);
        } else {
            self.emit_shared_call(SharedCode::VectorFrame { store, mxcsr });
        }
    }

    /// Clear the bits above the XMM registers, which slow down the legacy
    /// instructions behind the region.
    fn emit_clear_upper_halves(&mut self) {
        if !self.sse_xmm16_vector_state {
            self.code.emit_bytes(&[0xC5, 0xF8, 0x77]); // vzeroupper
        }
    }

    /// Body of [`SharedCode::VectorFrame`].
    pub(in super::super) fn emit_vector_frame_transfer(&mut self, store: bool, mxcsr: bool) {
        X86Emitter::new(&mut self.code).emit_push(PhysReg::Rax);
        self.emit_load_state_ptr_rax();
        self.emit_vector_register_state(PhysReg::Rax, store);
        if mxcsr {
            self.emit_mxcsr_state(PhysReg::Rax, store);
        }
        if store {
            self.emit_clear_upper_halves();
        }
        X86Emitter::new(&mut self.code).emit_pop(PhysReg::Rax);
    }
}

#[cfg(all(test, not(windows)))]
mod tests {
    use super::*;
    use rax_smir::ir::FunctionBuilder;
    use rax_smir::ir::Terminator;
    use rax_smir::ir::ops::X86OpmaskOp;
    use rax_smir::ir::types::{FunctionId, OpWidth, VecElementType, VecWidth};

    const PC: u64 = 0x1000;

    fn guest(register: X86Reg) -> VReg {
        VReg::Arch(ArchReg::X86(register))
    }

    fn copy(dst: X86Reg, src: X86Reg, width: VecWidth) -> OpKind {
        OpKind::VMov {
            dst: guest(dst),
            src: guest(src),
            width,
        }
    }

    fn invert_opmask(dst: u8, src: u8) -> OpKind {
        OpKind::X86Opmask(X86OpmaskOp::Not {
            dst: guest(X86Reg::K(dst)),
            src: guest(X86Reg::K(src)),
            width: OpWidth::W16,
        })
    }

    fn frame(ops: Vec<OpKind>, has_zmm: bool) -> Option<X86VectorFrame> {
        frame_of_blocks(vec![(ops, false)], has_zmm)
    }

    /// Frame of a function with the operations of each block, and whether the
    /// block is split.
    fn frame_of_blocks(blocks: Vec<(Vec<OpKind>, bool)>, has_zmm: bool) -> Option<X86VectorFrame> {
        let mut builder = FunctionBuilder::new(FunctionId(0), PC);
        let mut split_blocks = HashSet::new();
        let last = blocks.len() - 1;
        for (index, (ops, is_split)) in blocks.into_iter().enumerate() {
            if is_split {
                split_blocks.insert(builder.current_block());
            }
            for op in ops {
                builder.push_op(PC, op);
            }
            if index == last {
                builder.set_terminator(Terminator::Return { values: vec![] });
            } else {
                let next = builder.create_block(PC);
                builder.set_terminator(Terminator::Branch { target: next });
                builder.switch_to_block(next);
            }
        }
        let function = builder.finish();
        X86VectorFrame::of(
            &function,
            &HashMap::new(),
            &split_blocks,
            |_| false,
            has_zmm,
        )
    }

    /// The set with these registers, one bit for each.
    fn bits(indices: &[u32]) -> u32 {
        indices.iter().fold(0, |set, index| set | 1 << index)
    }

    #[test]
    fn only_a_host_with_zmm_registers_has_all_of_the_guest() {
        let low = || copy(X86Reg::Ymm(1), X86Reg::Ymm(15), VecWidth::V256);
        for op in [
            copy(X86Reg::Xmm(16), X86Reg::Xmm(1), VecWidth::V128),
            copy(X86Reg::Zmm(1), X86Reg::Zmm(31), VecWidth::V512),
        ] {
            assert_eq!(frame(vec![low(), op.clone()], false), None, "{op:?}");
            assert!(frame(vec![low(), op.clone()], true).is_some(), "{op:?}");
        }
        assert!(frame(vec![low()], false).is_some());
    }

    #[test]
    fn a_split_block_keeps_only_the_low_registers_in_the_host() {
        let high = copy(X86Reg::Zmm(17), X86Reg::Zmm(4), VecWidth::V512);
        let low = copy(X86Reg::Ymm(1), X86Reg::Ymm(15), VecWidth::V256);
        let blocks = |is_split| {
            vec![
                (vec![high.clone(), invert_opmask(1, 2)], is_split),
                (vec![low.clone(), invert_opmask(3, 4)], false),
            ]
        };
        assert_eq!(frame_of_blocks(blocks(false), false), None);
        let frame = frame_of_blocks(blocks(true), false).expect("a frame");
        assert_eq!(frame.used.vectors, bits(&[1, 4, 15]));
        assert_eq!(frame.changed.vectors, bits(&[1]));
        assert_eq!((frame.used.opmasks, frame.changed.opmasks), (0, 0));

        let mut lowerer = X86_64Lowerer::new();
        lowerer.set_avx_ymm16_vector_state(true);
        assert_eq!(lowerer.unused_vector_registers(), 0);
        lowerer.set_vector_frame(Some(frame));
        let unused = u32::from(lowerer.unused_vector_registers());
        assert_eq!(unused, 0xFFFF & !frame.used.vectors);
    }

    #[test]
    fn a_frame_of_zmm_registers_and_opmasks_transfers_what_the_region_names() {
        let ops = vec![
            copy(X86Reg::Zmm(17), X86Reg::Zmm(4), VecWidth::V512),
            copy(X86Reg::Xmm(4), X86Reg::Xmm(30), VecWidth::V128),
            invert_opmask(3, 5),
        ];
        let frame = frame(ops, true).expect("a frame");
        assert_eq!(frame.used.vectors, bits(&[4, 17, 30]));
        assert_eq!(frame.changed.vectors, bits(&[4, 17]));
        assert_eq!(u32::from(frame.used.opmasks), bits(&[3, 5]));
        assert_eq!(u32::from(frame.changed.opmasks), bits(&[3]));
        assert!(!frame.mxcsr);

        for (store, narrow) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut lowerer = X86_64Lowerer::new();
            lowerer.set_narrow_vector_opmask_helpers(narrow);
            lowerer.set_vector_frame(Some(frame));
            lowerer.emit_vector_frame_transfer(store, false);
            let code = lowerer.code.as_slice();
            let set = if store { frame.changed } else { frame.used };
            // VMOVDQU64 with an 8-bit displacement, KMOVW or KMOVQ.
            let opcode = if store { 0x7F } else { 0x6F };
            let count = |matches: &dyn Fn(&[u8]) -> bool, length| {
                code.windows(length).filter(|bytes| matches(bytes)).count() as u32
            };
            let vectors = count(&|bytes| bytes[0] == 0x62 && bytes[4] == opcode, 5);
            let opcode = if store { 0x91 } else { 0x90 };
            let opmasks = if narrow {
                count(&|bytes| bytes == [0xC5, 0xF8, opcode], 3)
            } else {
                count(&|bytes| bytes == [0xC4, 0xE1, 0xF8, opcode], 4)
            };
            let what = format!("store={store} narrow={narrow}");
            assert_eq!(vectors, set.vectors.count_ones(), "{what}");
            assert_eq!(opmasks, set.opmasks.count_ones(), "{what}");
            // VZEROUPPER behind the stores.
            let clears = count(&|bytes| bytes == [0xC5, 0xF8, 0x77], 3);
            assert_eq!(clears, u32::from(store), "{what}");
        }
    }

    #[test]
    fn floating_point_operations_need_the_guest_mxcsr() {
        let add = |elem| OpKind::VAdd {
            dst: guest(X86Reg::Zmm(1)),
            src1: guest(X86Reg::Zmm(2)),
            src2: guest(X86Reg::Zmm(3)),
            elem,
            lanes: 8,
        };
        let needs = |elem| frame(vec![add(elem)], true).expect("a frame").mxcsr;
        assert!(!needs(VecElementType::I64));
        assert!(needs(VecElementType::F64));
    }
}
