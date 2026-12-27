//! Guest vector registers that a region loads and stores itself.
//!
//! A region without a frame expects every guest vector register and MXCSR in the
//! host. The entry trampoline, or a routine between two regions, transfers all
//! of them at each entry and each exit. A region with a [`X86VectorFrame`]
//! starts and ends with the vector registers in `GuestRegs`, like a region
//! without vector operations. It loads the registers that it names, and stores
//! those that it changes in front of every exit.

use std::collections::HashMap;

use super::super::jit::SharedCode;
use super::{X86_64Lowerer, X86Emitter};
use crate::regalloc::PhysReg;
use rax_smir::ir::SmirFunction;
use rax_smir::ir::ops::{OpKind, SmirOp, X86OpHint};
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

    /// Whether 16 vector registers of the host can hold the set.
    fn fits_without_evex(self) -> bool {
        self.vectors <= u32::from(u16::MAX) && self.opmasks == 0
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
    /// and K0 to K7. Without it, they hold XMM0 to XMM15 or YMM0 to YMM15, and
    /// this returns `None` if the region needs another register.
    pub fn of(
        func: &SmirFunction,
        exits: &HashMap<BlockId, u64>,
        is_scalar: fn(&OpKind) -> bool,
        has_zmm: bool,
    ) -> Option<Self> {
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
            .flat_map(|block| &block.ops)
            .all(|op| {
                frame.mxcsr |= !is_scalar(&op.kind) && !is_independent_of_mxcsr(&op.kind);
                frame.add_registers(op);
                if has_zmm {
                    // A helper performs such an operation on the state.
                    !super::super::avx10::x86_avx10_sw_bridge_active_on_host(op)
                } else {
                    frame.used.fits_without_evex()
                        && !matches!(op.x86_hint, Some(X86OpHint::EvexOp { .. }))
                        && !super::super::avx10::x86_avx10_sw_bridge_eligible(op)
                }
            })
            .then_some(frame)
    }

    /// Add the registers of `op`.
    fn add_registers(&mut self, op: &SmirOp) {
        let set = |registers: Vec<VReg>| {
            let mut set = Registers::default();
            for register in registers {
                if let VReg::Arch(ArchReg::X86(register)) = register {
                    set.add(Registers::of(register));
                }
            }
            set
        };
        let changed = set(op.kind.dests());
        self.changed.add(changed);
        self.used.add(changed);
        self.used.add(set(op.kind.source_vregs()));
    }
}

/// Whether a vector operation neither reads nor changes MXCSR. Every operation
/// that is not named here counts as one that does.
fn is_independent_of_mxcsr(kind: &OpKind) -> bool {
    match kind {
        OpKind::VLoad { .. }
        | OpKind::VStore { .. }
        | OpKind::VMov { .. }
        | OpKind::VAnd { .. }
        | OpKind::VAndNot { .. }
        | OpKind::VOr { .. }
        | OpKind::VXor { .. }
        | OpKind::VInterleave { .. }
        | OpKind::VShuffle { .. }
        | OpKind::VByteShuffle { .. }
        | OpKind::VBroadcast { .. }
        | OpKind::VInsertLane { .. }
        | OpKind::VExtractLane { .. }
        | OpKind::VShift { .. }
        | OpKind::VPackSat { .. }
        | OpKind::VAddSubSat { .. }
        | OpKind::VSadBytes { .. }
        | OpKind::X86MovMask { .. }
        | OpKind::X86MovdQ { .. }
        | OpKind::X86Opmask(..)
        | OpKind::X86PackedAlignRight { .. }
        | OpKind::X86PackedShift { .. }
        | OpKind::X86PackedShiftImm { .. }
        | OpKind::X86PackedShuffleImm { .. } => true,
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

    /// Whether the host has the guest MXCSR within the region.
    pub(super) fn has_guest_mxcsr(&self) -> bool {
        self.vector_frame.is_none_or(|frame| frame.mxcsr)
    }

    /// Load the registers of the frame at an entry, or store them at an exit.
    /// No general register and no flag changes.
    pub(in super::super) fn emit_vector_frame(&mut self, store: bool) {
        let Some(frame) = self.vector_frame else {
            return;
        };
        let count = self.transferred_registers(store).len();
        if count == 0 && !frame.mxcsr && !(store && self.leaves_upper_halves()) {
            return;
        }
        if count <= INLINE_REGISTERS && !frame.mxcsr {
            self.emit_vector_frame_transfer(store);
        } else {
            self.emit_shared_call(SharedCode::VectorFrame { store });
        }
    }

    /// Whether the code of the region can leave bits above an XMM register that
    /// slow down the legacy instructions behind it.
    fn leaves_upper_halves(&self) -> bool {
        !self.sse_xmm16_vector_state
    }

    /// Body of [`SharedCode::VectorFrame`].
    pub(in super::super) fn emit_vector_frame_transfer(&mut self, store: bool) {
        X86Emitter::new(&mut self.code).emit_push(PhysReg::Rax);
        self.emit_load_state_ptr_rax();
        self.emit_helper_vector_state(PhysReg::Rax, store);
        if store && self.leaves_upper_halves() {
            self.code.emit_bytes(&[0xC5, 0xF8, 0x77]); // vzeroupper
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
        let mut builder = FunctionBuilder::new(FunctionId(0), PC);
        for op in ops {
            builder.push_op(PC, op);
        }
        builder.set_terminator(Terminator::Return { values: vec![] });
        X86VectorFrame::of(&builder.finish(), &HashMap::new(), |_| false, has_zmm)
    }

    #[test]
    fn only_a_host_with_zmm_registers_has_all_of_the_guest() {
        let low = || copy(X86Reg::Ymm(1), X86Reg::Ymm(15), VecWidth::V256);
        for op in [
            copy(X86Reg::Xmm(16), X86Reg::Xmm(1), VecWidth::V128),
            copy(X86Reg::Zmm(1), X86Reg::Zmm(31), VecWidth::V512),
            invert_opmask(1, 0),
        ] {
            assert_eq!(frame(vec![low(), op.clone()], false), None, "{op:?}");
            assert!(frame(vec![low(), op.clone()], true).is_some(), "{op:?}");
        }
        assert!(frame(vec![low()], false).is_some());
    }

    #[test]
    fn a_frame_of_zmm_registers_and_opmasks_transfers_what_the_region_names() {
        let ops = vec![
            copy(X86Reg::Zmm(17), X86Reg::Zmm(4), VecWidth::V512),
            copy(X86Reg::Xmm(4), X86Reg::Xmm(30), VecWidth::V128),
            invert_opmask(3, 5),
        ];
        let frame = frame(ops, true).expect("a frame");
        let bits = |indices: &[u32]| indices.iter().fold(0u32, |set, index| set | 1 << index);
        assert_eq!(frame.used.vectors, bits(&[4, 17, 30]));
        assert_eq!(frame.changed.vectors, bits(&[4, 17]));
        assert_eq!(u32::from(frame.used.opmasks), bits(&[3, 5]));
        assert_eq!(u32::from(frame.changed.opmasks), bits(&[3]));
        assert!(!frame.mxcsr);

        for (store, narrow) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut lowerer = X86_64Lowerer::new();
            lowerer.set_narrow_vector_opmask_helpers(narrow);
            lowerer.set_vector_frame(Some(frame));
            lowerer.emit_vector_frame_transfer(store);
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
