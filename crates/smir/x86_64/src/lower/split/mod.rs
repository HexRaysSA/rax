//! Native lowering of EVEX instructions to VEX instructions of a host with AVX2.
//!
//! A 512-bit operation runs as two 256-bit VEX operations, and an opmask is
//! expanded to a vector whose elements are all ones or zero. Guest YMM0 to
//! YMM15 live in the host registers. The upper halves, registers 16 to 31 and
//! the opmasks live in the guest state.
//!
//! A host without AVX2 executes SSE instructions in the place of each VEX
//! instruction, see [`sse`]. Its registers hold guest XMM0 to XMM15.
//!
//! The lowerer works from the instruction bytes. The planner chooses a split
//! block after [`X86_64Lowerer::check_split_block`] has emitted it once. The
//! bytes describe the complete instruction only in a graph that the optimizer
//! has not changed.
//!
//! VEX and legacy instructions that the other lowerers refuse on these hosts use
//! the same code, see [`narrow`]. Without AVX2, these are almost all VEX
//! instructions on vectors.

mod bf16;
mod bytes;
mod compare;
mod complex;
mod compress;
mod convert;
mod elements;
mod emit;
mod encoding;
mod estimate;
mod four;
mod fp16;
mod integer;
mod intersect;
mod lanes;
mod narrow;
mod number;
mod ordering;
mod permute;
mod products;
mod quadratic;
mod scalar;
mod software;
mod special;
mod sse;

use super::X86_64Lowerer;
use super::jit::VectorMemAccess;
use crate::{LowerError, X86_JIT_VECTOR_SCRATCH_INDEX};
use bf16::BrainFloat;
use bytes::Bytes;
use compare::Comparison;
use complex::Complex;
use compress::Compression;
use convert::Conversion;
pub(super) use emit::PoolConstant;
use emit::{Split, VMOVDQU_LOAD, memory_operand};
use encoding::Evex;
use four::FourSteps;
use fp16::Half;
use integer::Integer;
use intersect::PairIntersection;
use lanes::Lane;
use narrow::{Direct, Narrow};
use number::NumberConversion;
use permute::{Permutation, Permute};
use products::Product;
use rax_model_x86_64::simd::operand_size::w_sizes_general_operand;
use rax_smir::abi::x86_64::{
    X86_JIT_VECTOR_CHECKED_SCRATCH_BASE, X86_JIT_VECTOR_COMPRESSED_SCRATCH_BASE,
    X86_JIT_VECTOR_MASKED_SCRATCH_BASE,
};
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{Address, BlockId};
use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};
use scalar::Scalar;
use software::Software;
use special::Special;
use sse::VexOnly;
use std::collections::HashSet;

fn unsupported(what: &str) -> LowerError {
    LowerError::UnsupportedOp {
        op: format!("split block: {what}"),
    }
}

/// Emission strategy of one instruction.
#[derive(Clone, Copy, Debug)]
enum Plan {
    Lane(Lane),
    Integer(Integer),
    Comparison(Comparison),
    /// `VPBLENDM`, `VBLENDM` with elements of this many bytes.
    Blend(u32),
    TernaryLogic(u32),
    MaskToVector(u32),
    BroadcastMask(u32),
    Permutation(Permutation),
    Compression(Compression),
    Conversion(Conversion),
    Scalar(Scalar),
    Product(Product),
    Bytes(Bytes),
    BrainFloat(BrainFloat),
    /// FP16 arithmetic and comparisons.
    Half(Half),
    Complex(Complex),
    /// Conversion without a VEX instruction for it.
    Number(NumberConversion),
    /// Function of the exponent and the significand, or a comparison that
    /// selects a number.
    Special(Special),
    /// Four operations with registers from a block of four.
    FourSteps(FourSteps),
    /// `VP2INTERSECTD`, `VP2INTERSECTQ`.
    PairIntersection(PairIntersection),
    /// Store of a complete register with elements of this many bytes.
    Store(u32),
    /// Load or store of a word, `VMOVW` and `VMOVSH`.
    Word {
        store: bool,
    },
    /// VEX or legacy SSE instruction that the host executes.
    Direct(Direct),
    /// Legacy instruction for SHA or GF(2^8) arithmetic that the host lacks.
    Software(Software),
    /// VEX instruction without an EVEX form, on a host without AVX2.
    VexOnly(VexOnly),
}

impl Plan {
    /// Plan for `insn`, and its fields with `ModRM.reg` as the destination of
    /// every register move.
    fn new(mut insn: Evex) -> Option<(Self, Evex)> {
        let wide = insn.wide_element();
        let store = match (insn.map, insn.pp, insn.opcode) {
            // VMOVUPS, VMOVUPD, VMOVAPS, VMOVAPD.
            (1, 0 | 1, 0x11 | 0x29) => Some((wide, insn.opcode - 1)),
            // VMOVDQA32/64, VMOVDQU32/64, VMOVDQU8/16.
            (1, 1 | 2, 0x7F) => Some((wide, 0x6F)),
            (1, 3, 0x7F) => Some((wide / 4, 0x6F)),
            // VMOVNTPS, VMOVNTPD, VMOVNTDQ.
            (1, 0 | 1, 0x2B) | (1, 1, 0xE7) if insn.memory => Some((wide, insn.opcode)),
            _ => None,
        };
        if let Some((element, load)) = store {
            if insn.memory {
                return Some((Self::Store(element), insn));
            }
            insn.opcode = load;
            std::mem::swap(&mut insn.reg, &mut insn.rm);
        } else if matches!((insn.map, insn.opcode), (1 | 5, 0x11)) && !insn.memory {
            // VMOVSS, VMOVSD and VMOVSH between registers.
            insn.opcode = 0x10;
            std::mem::swap(&mut insn.reg, &mut insn.rm);
        } else if (insn.map, insn.pp, insn.w, insn.opcode) == (1, 2, false, 0xE6)
            && insn.overrides_mxcsr()
        {
            // VCVTDQ2PD is exact and ignores embedded rounding.
            insn.b = false;
            insn.length = 2;
        }

        let plan = match (insn.map, insn.pp, insn.opcode) {
            (5, 2, 0x10 | 0x11) | (5, 1, 0x6E | 0x7E) if insn.memory && insn.mask == 0 => {
                insn.length = 0;
                Self::Word {
                    store: matches!(insn.opcode, 0x11 | 0x7E),
                }
            }
            (2, 1, 0x64 | 0x65) => Self::Blend(wide),
            (2, 1, 0x66) => Self::Blend(wide / 4),
            (3, 1, 0x25) => Self::TernaryLogic(wide),
            (2, 2, 0x28) => Self::MaskToVector(wide / 4),
            (2, 2, 0x38) => Self::MaskToVector(wide),
            (2, 2, 0x2A) => Self::BroadcastMask(8),
            (2, 2, 0x3A) => Self::BroadcastMask(4),
            _ => lanes::lane(&insn)
                .map(Self::Lane)
                .or_else(|| integer::integer(&insn).map(Self::Integer))
                .or_else(|| compare::comparison(&insn).map(Self::Comparison))
                .or_else(|| permute::permutation(&insn).map(Self::Permutation))
                .or_else(|| compress::compression(&insn).map(Self::Compression))
                .or_else(|| convert::conversion(&insn).map(Self::Conversion))
                .or_else(|| scalar::scalar(&insn).map(Self::Scalar))
                .or_else(|| products::product(&insn).map(Self::Product))
                .or_else(|| bytes::bytes(&insn).map(Self::Bytes))
                .or_else(|| bf16::brain_float(&insn).map(Self::BrainFloat))
                .or_else(|| fp16::half(&insn).map(Self::Half))
                .or_else(|| complex::complex(&insn).map(Self::Complex))
                .or_else(|| number::number_conversion(&insn).map(Self::Number))
                .or_else(|| special::special(&insn).map(Self::Special))
                .or_else(|| four::four_steps(&insn).map(Self::FourSteps))
                .or_else(|| intersect::pair_intersection(&insn).map(Self::PairIntersection))?,
        };
        if insn.overrides_mxcsr() && !plan.raises_exceptions() {
            return None;
        }
        Some((plan, insn))
    }

    /// Whether the instruction can raise a SIMD floating-point exception.
    fn raises_exceptions(&self) -> bool {
        match self {
            Self::Lane(lane) => lane.raises_exceptions(),
            Self::Comparison(comparison) => comparison.raises_exceptions(),
            Self::Conversion(conversion) => conversion.raises_exceptions(),
            Self::Scalar(scalar) => scalar.raises_exceptions(),
            Self::Direct(direct) => direct.raises_exceptions,
            Self::Half(half) => half.raises_exceptions(),
            Self::Complex(_) => true,
            Self::Number(conversion) => conversion.raises_exceptions(),
            Self::Special(special) => special.raises_exceptions(),
            Self::FourSteps(operation) => operation.raises_exceptions(),
            _ => false,
        }
    }

    /// Whether the result goes to `r/m`.
    fn writes_operand(&self) -> bool {
        match self {
            Self::Permutation(permutation) => matches!(permutation.permute, Permute::Extract(_)),
            Self::Compression(compression) => compression.writes_operand(),
            Self::Conversion(conversion) => conversion.writes_operand(),
            Self::Scalar(scalar) => scalar.writes_operand(),
            Self::Store(_) => true,
            Self::Word { store } => *store,
            _ => false,
        }
    }

    /// Bytes of the memory operand.
    fn memory_bytes(&self, insn: &Evex) -> u32 {
        match self {
            Self::Lane(lane) => lane.memory_bytes(insn),
            Self::Integer(integer) => integer.memory_bytes(insn),
            Self::Comparison(comparison) => comparison.memory_bytes(insn),
            Self::Permutation(permutation) => permutation.memory_bytes(insn),
            Self::Conversion(conversion) => conversion.memory_bytes(insn),
            Self::Scalar(scalar) => scalar.memory_bytes(),
            Self::Product(product) => product.memory_bytes(insn),
            Self::Bytes(bytes) => bytes.memory_bytes(insn),
            Self::BrainFloat(operation) => operation.memory_bytes(insn),
            Self::Half(half) => half.memory_bytes(insn),
            Self::Complex(complex) => complex.memory_bytes(insn),
            Self::Number(conversion) => conversion.memory_bytes(insn),
            Self::Special(special) => special.memory_bytes(insn),
            Self::FourSteps(_) => FourSteps::MEMORY_BYTES,
            Self::PairIntersection(intersection) => intersection.memory_bytes(insn),
            Self::Direct(direct) => direct.memory_bytes(),
            Self::Software(_) => Software::MEMORY_BYTES,
            Self::VexOnly(operation) => operation.memory_bytes(insn),
            Self::Word { .. } => 2,
            Self::Blend(element) | Self::TernaryLogic(element) if insn.b => *element,
            _ => insn.vector_bytes(),
        }
    }

    /// Bytes per element of a masked store.
    fn stored_element(&self) -> u32 {
        match self {
            Self::Permutation(permutation) => permutation.element,
            Self::Conversion(conversion) => conversion.element(),
            Self::Scalar(scalar) => scalar.element(),
            Self::Store(element) => *element,
            _ => 8,
        }
    }
}

impl Split<'_> {
    /// Emit the instruction without its memory access.
    fn execute(&mut self, plan: Plan) -> Result<(), LowerError> {
        match plan {
            Plan::Lane(lane) => self.lane_operation(lane),
            Plan::Integer(integer) => self.integer_operation(integer),
            Plan::Comparison(comparison) => self.comparison(comparison),
            Plan::Blend(element) => self.blend(element),
            Plan::TernaryLogic(element) => self.ternary_logic(element),
            Plan::MaskToVector(element) => self.mask_to_vector(element),
            Plan::BroadcastMask(element) => self.broadcast_mask(element),
            Plan::Permutation(permutation) => self.permute_elements(permutation),
            Plan::Compression(compression) => self.compress(compression),
            Plan::Conversion(conversion) => self.convert(conversion),
            Plan::Scalar(scalar) => self.scalar_operation(scalar),
            Plan::Product(product) => self.sum_products(product),
            Plan::Bytes(bytes) => self.byte_operation(bytes),
            Plan::BrainFloat(operation) => self.brain_float(operation),
            Plan::Half(half) => self.half_arithmetic(half),
            Plan::Complex(complex) => self.complex_product(complex),
            Plan::Number(conversion) => self.convert_number(conversion),
            Plan::Special(special) => self.special_function(special),
            Plan::FourSteps(operation) => self.four_step_operation(operation),
            Plan::PairIntersection(intersection) => self.intersect_pair(intersection),
            Plan::Store(_) | Plan::Word { store: true } => self.stage_register(),
            // The rest of the transfer slot is zero.
            Plan::Word { store: false } => self.each_half(16, |split, half| {
                let value = split.result(half)?;
                split.half_op(VMOVDQU_LOAD, value, 0, memory_operand(0));
                Ok(value)
            }),
            Plan::Direct(direct) => self.direct(direct),
            Plan::Software(operation) => self.software_operation(operation),
            Plan::VexOnly(operation) => self.vex_only(operation),
        }
    }
}

/// Index of the transfer slot for the memory form of a compress instruction.
/// It writes as many elements as the writemask selects.
fn compressed_store_index(insn: &Evex) -> u8 {
    let element = match insn.opcode {
        // VPCOMPRESSB, VPCOMPRESSW.
        0x63 => insn.wide_element() / 4,
        _ => insn.wide_element(),
    };
    let index = match u32::from(insn.mask) {
        0 => X86_JIT_VECTOR_SCRATCH_INDEX,
        mask => X86_JIT_VECTOR_COMPRESSED_SCRATCH_BASE + 8 * element.trailing_zeros() + mask,
    };
    index as u8
}

/// Address of the memory operand. The lifter evaluates it once and derives the
/// addresses of single elements from the result.
fn operand_address(block: &SmirBlock) -> Option<&Address> {
    let evaluated = block.ops.iter().find_map(|op| match &op.kind {
        OpKind::Lea { addr, .. } => Some(addr),
        _ => None,
    });
    evaluated.or_else(|| {
        block.ops.iter().find_map(|op| match &op.kind {
            OpKind::Load { addr, .. }
            | OpKind::PredLoad { addr, .. }
            | OpKind::Store { addr, .. }
            | OpKind::PredStore { addr, .. }
            | OpKind::VLoad { addr, .. }
            | OpKind::PredVLoad { addr, .. }
            | OpKind::VStore { addr, .. }
            | OpKind::X86PackedFpConvertStore { addr, .. } => Some(addr),
            _ => None,
        })
    })
}

impl X86_64Lowerer {
    /// Whether native code consists of split blocks for EVEX instructions: this
    /// host has the instructions that they use, and its vector registers do not
    /// hold AVX-512 state, see [`crate::host::WithoutAvx512`].
    pub fn host_splits_evex() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            // AVX2 comes with FMA and F16C, see [`crate::host`].
            let has_replacements = crate::host_feature_detected!("ssse3")
                && crate::host_feature_detected!("sse4.1")
                && crate::host_feature_detected!("sse4.2")
                && crate::host_feature_detected!("popcnt");
            (crate::host_feature_detected!("avx2") || has_replacements)
                && !crate::host_feature_detected!("avx512f")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Whether split blocks expect YMM0 to YMM15 in the host registers. Those for
    /// a host without AVX2 expect XMM0 to XMM15 there.
    pub fn split_blocks_use_ymm() -> bool {
        !sse::is_needed()
    }

    /// Whether the usual lowerer calls the software bridge for `block` of the
    /// unoptimized `func`, while the split form needs no call.
    pub fn gains_by_splitting(func: &SmirFunction, block: &SmirBlock) -> bool {
        if !block
            .ops
            .iter()
            .any(super::avx10::x86_avx10_sw_bridge_active_on_host)
        {
            return false;
        }
        Self::for_split_plan(func, block).split_plan(block).is_ok()
    }

    /// Lowerer that knows the mode and the instruction of `block`.
    fn for_split_plan(func: &SmirFunction, block: &SmirBlock) -> Self {
        let mut lowerer = Self::new();
        lowerer.x86_mode32 = func.attrs.x86_mode32;
        lowerer.x86_mode16 = func.attrs.x86_mode16;
        let key = (block.id, block.guest_pc);
        if let Some(&insn) = func.x86_instruction_bytes.get(&key) {
            lowerer.x86_instruction_bytes.insert(key, insn);
        }
        lowerer
    }

    /// Whether AVX-512 code is the better code for the unoptimized `func` on a
    /// host that has AVX-512.
    ///
    /// Its host registers hold ZMM0 to ZMM31 and K0 to K7, and a helper that the
    /// code calls saves all of them. An access to guest memory and an operation
    /// that this host lacks are such calls. Split blocks do both inline. Without
    /// an EVEX instruction, there is nothing to gain from AVX-512.
    pub fn prefers_avx512(func: &SmirFunction) -> bool {
        /// The map of the APX forms of integer instructions.
        const INTEGER_MAP: u8 = 4;

        let mode64 = !func.attrs.x86_mode32 && !func.attrs.x86_mode16;
        let mut has_evex = false;
        for insn in func.x86_instruction_bytes.values() {
            let evex = Evex::parse(insn, mode64).filter(|insn| insn.map != INTEGER_MAP);
            if evex.is_some_and(|insn| insn.memory) {
                return false;
            }
            has_evex |= evex.is_some();
        }
        let is_missing = super::avx10::x86_avx10_sw_bridge_active_on_host;
        has_evex
            && !func
                .blocks
                .iter()
                .flat_map(|block| &block.ops)
                .any(is_missing)
    }

    /// Lower `blocks` from the bytes of their instructions. Each must have passed
    /// [`Self::check_split_block`].
    pub fn set_split_blocks(&mut self, blocks: HashSet<BlockId>) {
        self.split_blocks = blocks;
    }

    /// Check that `block` of the unoptimized `func` has a split form on a host
    /// for which [`Self::host_splits_evex`] holds. Returns whether the block
    /// accesses memory.
    ///
    /// `exceptions_masked` states that the guest masks all SIMD floating-point
    /// exceptions.
    pub fn check_split_block(
        func: &SmirFunction,
        block: &SmirBlock,
        exceptions_masked: bool,
    ) -> Result<bool, LowerError> {
        let mut lowerer = Self::for_split_plan(func, block);
        lowerer.jit_fault_deopt_guards = true;
        lowerer.mem_helpers = true;
        lowerer.preserve_vector_mem_helpers = true;
        lowerer.native_vector_state_active = true;
        lowerer.avx_ymm16_vector_state = Self::split_blocks_use_ymm();
        lowerer.sse_xmm16_vector_state = !Self::split_blocks_use_ymm();
        lowerer.x86_instruction_retirement = func.attrs.x86_instruction_retirement;
        lowerer.x86_stack16 = func.attrs.x86_stack16;
        lowerer.x86_segmented = func.attrs.x86_segmented;
        let (plan, insn) = lowerer.split_plan(block)?;
        if plan.raises_exceptions() && !exceptions_masked {
            return Err(unsupported("unmasked floating-point exceptions"));
        }
        lowerer.lower_split_block(block)?;
        Ok(insn.memory)
    }

    fn split_plan(&self, block: &SmirBlock) -> Result<(Plan, Evex), LowerError> {
        if block.ops.is_empty()
            || !block.phis.is_empty()
            || block.ops.iter().any(|op| op.guest_pc != block.guest_pc)
            || !matches!(block.terminator, Terminator::Branch { .. })
        {
            return Err(unsupported("not a single instruction"));
        }
        let mode64 = !self.x86_mode32 && !self.x86_mode16;
        let bytes = self
            .x86_instruction_bytes
            .get(&(block.id, block.guest_pc))
            .ok_or_else(|| unsupported("no instruction bytes"))?;
        if let Some(insn) = Evex::parse(bytes, mode64) {
            return Self::evex_plan(insn, mode64);
        }

        let narrow =
            Narrow::parse(bytes, mode64).ok_or_else(|| unsupported("no vector instruction"))?;
        if let Some(direct) = narrow.direct() {
            return Ok((Plan::Direct(direct), narrow.insn));
        }
        if let Some(insn) = narrow.evex() {
            return Self::evex_plan(insn, mode64);
        }
        if narrow.legacy
            && let Some(operation) = software::software(&narrow.insn)
        {
            return Ok((Plan::Software(operation), narrow.insn));
        }
        if !narrow.legacy
            && let Some(operation) = sse::vex_only(&narrow.insn)
        {
            let insn = narrow.insn;
            Self::check_general_operand(&insn, mode64)?;
            return Ok((Plan::VexOnly(operation), insn));
        }
        Err(unsupported("no split form"))
    }

    /// Plan for the EVEX instruction `insn`.
    fn evex_plan(insn: Evex, mode64: bool) -> Result<(Plan, Evex), LowerError> {
        Self::check_general_operand(&insn, mode64)?;
        Plan::new(insn).ok_or_else(|| unsupported("no split form"))
    }

    /// Outside 64-bit mode, W is clear where it would select a 64-bit general
    /// register, see [`X86InstructionBytes::simd_canonical`].
    fn check_general_operand(insn: &Evex, mode64: bool) -> Result<(), LowerError> {
        if insn.w && !mode64 && w_sizes_general_operand(insn.map, insn.pp, insn.opcode) {
            return Err(unsupported("W outside 64-bit mode"));
        }
        Ok(())
    }

    pub(super) fn lower_split_block(&mut self, block: &SmirBlock) -> Result<(), LowerError> {
        let (plan, insn) = self.split_plan(block)?;
        self.block_offsets.insert(block.id, self.code.position());
        self.block_guest_pcs.insert(block.id, block.guest_pc);
        for op in &block.ops {
            if op.is_x86_apx_guard() {
                self.lower_op(op)?;
            }
        }
        self.split_instruction(block, plan, insn)?;
        self.finish_block(block)
    }

    fn split_instruction(
        &mut self,
        block: &SmirBlock,
        plan: Plan,
        insn: Evex,
    ) -> Result<(), LowerError> {
        let alignment = block.ops.iter().find_map(|op| match op.kind {
            OpKind::X86CheckAlignment { alignment, .. } => Some(alignment),
            _ => None,
        });
        let transfer = VectorMemAccess {
            guest_pc: block.guest_pc,
            is_load: true,
            index: X86_JIT_VECTOR_SCRATCH_INDEX as u8,
            size: plan.memory_bytes(&insn),
            alignment: alignment.unwrap_or(1),
            zero_upper: true,
            preserve_vectors: true,
            publish: false,
            plain_ram: insn.mask != 0,
        };
        let address = match operand_address(block) {
            Some(address) if insn.memory => address,
            None if insn.memory => return Err(unsupported("operand address")),
            _ => &Address::Absolute(0),
        };
        let stores = insn.memory && plan.writes_operand();
        if let Plan::VexOnly(VexOnly::MaskedMove(masked)) = plan {
            return self.emit_split_masked_move(insn, masked, block.guest_pc, address);
        }

        // Moves of a complete register need no other instruction.
        if insn.memory && insn.mask == 0 && !insn.b {
            let index = insn.reg;
            match plan {
                Plan::Lane(lane) if lane.is_move() => {
                    let access = VectorMemAccess { index, ..transfer };
                    return self.emit_vector_mem_access(access, address);
                }
                Plan::Scalar(scalar) if !scalar.is_store() => {}
                Plan::Store(_) | Plan::Scalar(_) => {
                    let access = VectorMemAccess {
                        index,
                        is_load: false,
                        ..transfer
                    };
                    return self.emit_vector_mem_access(access, address);
                }
                _ => {}
            }
        }

        if insn.memory && !stores {
            self.emit_vector_mem_access(transfer, address)?;
        }
        let mut split = Split::new(self, insn);
        split.open();
        if stores && plan.raises_exceptions() {
            split.without_exceptions(|split| split.execute(plan))?;
        } else {
            split.execute(plan)?;
        }
        split.check_replacements()?;
        split.close();
        if !stores {
            return Ok(());
        }
        // VEXTRACT* has no fault suppression (exception class E6NF): the complete
        // operand must be writable, although only selected elements change.
        let extracts = matches!(
            plan,
            Plan::Permutation(Permutation {
                permute: Permute::Extract(_),
                ..
            })
        );
        let masked_base = if extracts {
            X86_JIT_VECTOR_CHECKED_SCRATCH_BASE
        } else {
            X86_JIT_VECTOR_MASKED_SCRATCH_BASE
        };
        let index = match u32::from(insn.mask) {
            _ if matches!(plan, Plan::Compression(_)) => compressed_store_index(&insn),
            0 => X86_JIT_VECTOR_SCRATCH_INDEX as u8,
            mask => (masked_base + 8 * plan.stored_element().trailing_zeros() + mask) as u8,
        };
        let access = VectorMemAccess {
            index,
            is_load: false,
            ..transfer
        };
        self.emit_vector_mem_access(access, address)?;
        if plan.raises_exceptions() {
            // The store can fault, and the instruction then records nothing in
            // MXCSR. Now it can, so execute it again for its exceptions.
            let mut split = Split::new(self, insn);
            split.open();
            split.execute(plan)?;
            split.close();
        }
        Ok(())
    }
}
