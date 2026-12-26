//! Guest addresses and memory accesses of a staged block.
//!
//! An access leaves the staged state as it is on both paths. The fast path
//! probes the inline TLB. The slow path restores the architectural entry state,
//! calls the memory helper and returns to the block with the frame still open.
//! A failed access therefore exits with the state of the block's entry.

use super::super::jit::SlowPathAddress;
use super::super::jit::x86_guest_segment_base_offset;
use super::super::{X86_64Lowerer, X86Cond};
use super::atomic::Atomic;
use super::frame::{ADDRESS, Location, StagedBlock, VALUE, unsupported};
use crate::regalloc::PhysReg;
use crate::{
    LowerError, X86_GUEST_READ_TLB_OFFSET, X86_GUEST_WRITE_TLB_OFFSET, X86_STATE_PTR_AT_RBP,
};
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{Address, DispSize, MemWidth, OpWidth, SignExtend, VReg};

/// Bytes that the slow path pushes before it evaluates stack operands.
const SLOW_PATH_FRAME: i32 = 16;

/// Direction and value of one access.
#[derive(Clone, Copy, Debug)]
pub(super) enum Access {
    /// Leaves the extended value in RAX.
    Load(SignExtend),
    Store(Location),
    /// Leaves the previous value in RAX.
    Atomic(Atomic),
}

/// Slow path of an access that the block emits after its hot code.
#[derive(Debug)]
pub(in super::super) struct DeferredStagedAccess {
    /// `rel32` field of the jump from the fast path. RAX holds the address.
    miss: usize,
    /// Position after the fast path.
    resume: usize,
    access: SlowAccess,
}

#[derive(Clone, Copy, Debug)]
struct SlowAccess {
    guest_pc: u64,
    frame_size: i32,
    access: Access,
    width: MemWidth,
}

/// Address expression without its address-size wrapper.
#[derive(Default)]
struct AddressParts {
    segment: Option<VReg>,
    base: Option<VReg>,
    index: Option<(VReg, u8)>,
    displacement: i64,
}

fn address_parts(address: &Address) -> Result<AddressParts, LowerError> {
    Ok(match address {
        Address::Direct(base) => AddressParts {
            base: Some(*base),
            ..Default::default()
        },
        Address::BaseOffset { base, offset, .. } => AddressParts {
            base: Some(*base),
            displacement: *offset,
            ..Default::default()
        },
        Address::BaseIndexScale {
            base,
            index,
            scale,
            disp,
            ..
        } => AddressParts {
            base: *base,
            index: Some((*index, *scale)),
            displacement: i64::from(*disp),
            ..Default::default()
        },
        Address::PcRel {
            offset,
            base: Some(base),
            ..
        } => AddressParts {
            displacement: base.wrapping_add(*offset as u64) as i64,
            ..Default::default()
        },
        Address::Absolute(address) => AddressParts {
            displacement: *address as i64,
            ..Default::default()
        },
        Address::SegmentRel {
            segment,
            base,
            index,
            scale,
            disp,
        } => AddressParts {
            segment: Some(*segment),
            base: *base,
            index: index.map(|index| (index, *scale)),
            displacement: *disp,
        },
        _ => return Err(unsupported("address form")),
    })
}

impl StagedBlock<'_> {
    /// Evaluate a guest address into RAX. Changes RCX, but not the flags.
    pub(super) fn address(&mut self, address: &Address) -> Result<(), LowerError> {
        let (address, size) = match address {
            Address::X86Addr16(inner) => (inner.as_ref(), OpWidth::W16),
            Address::X86Addr32(inner) => (inner.as_ref(), OpWidth::W32),
            address => (address, OpWidth::W64),
        };
        let AddressParts {
            segment,
            base,
            index,
            displacement,
        } = address_parts(address)?;
        let (rax, rcx) = (PhysReg::Rax, PhysReg::Rcx);
        // 16-bit offsets are computed in 32 bits and wrap at the end.
        let lea_width = if size == OpWidth::W64 {
            OpWidth::W64
        } else {
            OpWidth::W32
        };
        let displacement = if size == OpWidth::W64 {
            displacement
        } else {
            i64::from(displacement as i32)
        };
        let short = i32::try_from(displacement).ok();

        if base.is_none() && index.is_none() {
            let offset = displacement as u64 & size.mask();
            self.load_immediate(rax, offset as i64);
        } else {
            if let Some((index, scale)) = index {
                if !matches!(scale, 1 | 2 | 4 | 8) {
                    return Err(unsupported("address scale"));
                }
                self.read(rcx, index)?;
                if let Some(base) = base {
                    self.read(rax, base)?;
                }
                self.emit().emit_lea_sib_disp_width(
                    rax,
                    base.map(|_| rax),
                    rcx,
                    scale,
                    short.unwrap_or(0),
                    DispSize::Auto,
                    lea_width,
                );
            } else if let Some(base) = base {
                self.read(rax, base)?;
                if short.is_some_and(|value| value != 0) || size != OpWidth::W64 {
                    self.emit().emit_lea_disp_width(
                        rax,
                        rax,
                        short.unwrap_or(0),
                        DispSize::Auto,
                        lea_width,
                    );
                }
            }
            if short.is_none() {
                self.load_immediate(rcx, displacement);
                self.add_rcx_to_address();
            }
            if size == OpWidth::W16 {
                self.truncate(rax, size);
            }
        }
        if let Some(segment) = segment {
            let offset = x86_guest_segment_base_offset(segment)
                .ok_or_else(|| unsupported(format!("segment base {segment:?}")))?;
            self.load(rcx, Location::State(offset));
            self.add_rcx_to_address();
        }
        Ok(())
    }

    fn add_rcx_to_address(&mut self) {
        self.emit().emit_lea_sib_disp_width(
            PhysReg::Rax,
            Some(PhysReg::Rax),
            PhysReg::Rcx,
            1,
            0,
            DispSize::Auto,
            OpWidth::W64,
        );
    }

    pub(super) fn memory_operation(&mut self, kind: &OpKind) -> Result<(), LowerError> {
        match kind {
            OpKind::Load {
                dst,
                addr,
                width,
                sign,
            } => self.load_memory(*dst, addr, *width, *sign),
            OpKind::PredLoad {
                dst,
                cond,
                addr,
                width,
                signed,
            } => {
                self.seed(*dst);
                let skip = self.skip_unless(*cond)?;
                self.load_memory(*dst, addr, *width, *signed)?;
                self.lowerer.patch_rel32_to_current(skip)
            }
            OpKind::Store { src, addr, width } => {
                let value = self.locate(*src)?;
                self.access(Access::Store(value), addr, *width)
            }
            OpKind::PredStore {
                src,
                cond,
                addr,
                width,
            } => {
                let value = self.locate_operand(src)?;
                let skip = self.skip_unless(*cond)?;
                self.access(Access::Store(value), addr, *width)?;
                self.lowerer.patch_rel32_to_current(skip)
            }
            _ => Err(unsupported("memory operation")),
        }
    }

    fn load_memory(
        &mut self,
        dst: VReg,
        address: &Address,
        width: MemWidth,
        sign: SignExtend,
    ) -> Result<(), LowerError> {
        self.access(Access::Load(sign), address, width)?;
        let written = match sign {
            SignExtend::Zero => scalar_width(width)?,
            SignExtend::Sign => OpWidth::W64,
        };
        self.write(dst, written)
    }

    /// Jump when bit 0 of `cond` is clear. Returns the `rel32` field.
    fn skip_unless(&mut self, cond: VReg) -> Result<usize, LowerError> {
        self.release_flags();
        self.read(PhysReg::Rcx, cond)?;
        self.bytes(&[0xF6, 0xC1, 0x01]); // test cl, 1
        Ok(self.lowerer.emit_jcc_placeholder(X86Cond::E))
    }

    /// Access guest memory. A load or an atomic access leaves the value in RAX.
    /// Changes RAX, RCX and RDX and releases the host flags.
    pub(super) fn access(
        &mut self,
        access: Access,
        address: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let value_width = scalar_width(width)?;
        self.release_flags();
        self.address(address)?;
        let slow = SlowAccess {
            guest_pc: self.guest_pc,
            frame_size: self.frame_size(),
            access,
            width,
        };
        if !self.lowerer.in_lower_function {
            return self.lowerer.emit_staged_slow_access(slow);
        }
        if self.lowerer.x86_mode32 || self.lowerer.x86_mode16 {
            // Linear addresses wrap at 4 GiB outside 64-bit mode.
            self.emit()
                .emit_mov_rr(PhysReg::Rax, PhysReg::Rax, OpWidth::W32);
        }

        let size = width.bytes() as i32;
        let table = match access {
            Access::Load(_) => X86_GUEST_READ_TLB_OFFSET,
            Access::Store(_) | Access::Atomic(_) => X86_GUEST_WRITE_TLB_OFFSET,
        };
        let (rax, rcx, rdx) = (PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx);
        // The probe is the one of `emit_jit_mem_fast_tlb`, which proves that
        // the comparison also rejects accesses that cross a page.
        let mut emitter = self.emit();
        emitter.emit_mov_rm(rcx, PhysReg::Rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
        emitter.emit_mov_rm(rcx, rcx, table, OpWidth::W64);
        emitter.emit_mov_rr(rdx, rax, OpWidth::W32);
        emitter.emit_shr_ri(rdx, 8, OpWidth::W32);
        emitter.emit_and_ri(rdx, 0x3FF0, OpWidth::W32);
        emitter.emit_add_rr(rcx, rdx, OpWidth::W64);
        if matches!(access, Access::Atomic(_)) {
            // A misaligned address misses, because its low bits differ from
            // those of every tag. The helper excludes the accesses of other
            // processors to such an operand with a lock of the emulator, which
            // an instruction of the host does not observe.
            emitter.emit_mov_rr(rdx, rax, OpWidth::W64);
            emitter.emit_and_ri(rdx, i64::from(-0x1000 | (size - 1)), OpWidth::W64);
        } else {
            emitter.emit_lea(rdx, rax, size - 1);
            emitter.emit_and_ri(rdx, -0x1000, OpWidth::W64);
        }
        self.bytes(&[0x48, 0x3B, 0x11]); // cmp rdx, [rcx]
        let miss = self.lowerer.emit_jcc_placeholder(X86Cond::Ne);
        self.bytes(&[0x48, 0x03, 0x41, 0x08]); // add rax, [rcx + 8]
        match access {
            Access::Load(sign) => self.load_host(value_width, sign),
            Access::Store(value) => {
                self.load(rdx, value);
                self.emit().emit_mov_mr(rax, 0, rdx, value_width);
            }
            Access::Atomic(atomic) => self.atomic_on_host(atomic, value_width),
        }
        let resume = self.lowerer.code.position();
        self.lowerer
            .deferred_staged_accesses
            .push(DeferredStagedAccess {
                miss,
                resume,
                access: slow,
            });
        Ok(())
    }

    /// `RAX = extend([RAX])`.
    fn load_host(&mut self, width: OpWidth, sign: SignExtend) {
        let rax = PhysReg::Rax;
        let mut emitter = self.emit();
        match (width, sign) {
            (OpWidth::W32, SignExtend::Zero) | (OpWidth::W64, _) => {
                emitter.emit_mov_rm(rax, rax, 0, width);
            }
            (_, SignExtend::Zero) => {
                emitter.emit_movzx_rm_disp(rax, rax, 0, DispSize::Auto, width, OpWidth::W32);
            }
            (_, SignExtend::Sign) => {
                emitter.emit_movsx_rm_disp(rax, rax, 0, DispSize::Auto, width, OpWidth::W64);
            }
        }
    }
}

pub(super) fn scalar_width(width: MemWidth) -> Result<OpWidth, LowerError> {
    match width {
        MemWidth::B1 | MemWidth::B2 | MemWidth::B4 | MemWidth::B8 => width
            .to_op_width()
            .ok_or_else(|| unsupported("access width")),
        _ => Err(unsupported("access width")),
    }
}

impl X86_64Lowerer {
    /// Perform an access through the memory helper. RAX holds the address and
    /// the frame is open, before and after the call. A load leaves its value in
    /// RAX.
    fn emit_staged_slow_access(&mut self, slow: SlowAccess) -> Result<(), LowerError> {
        let SlowAccess {
            guest_pc,
            frame_size,
            access,
            width,
        } = slow;
        self.emit_staged_store(ADDRESS, PhysReg::Rax);
        let (is_load, sign) = match access {
            Access::Load(sign) => (true, sign),
            Access::Store(value) => {
                self.emit_staged_load(PhysReg::Rax, value);
                self.emit_staged_store(VALUE, PhysReg::Rax);
                (false, SignExtend::Zero)
            }
            Access::Atomic(atomic) => {
                return self.emit_staged_atomic_call(guest_pc, frame_size, atomic, width);
            }
        };
        self.emit_staged_entry_state();
        let value = VALUE + SLOW_PATH_FRAME;
        self.emit_jit_mem_slow_path(
            guest_pc,
            is_load,
            None,
            is_load.then_some(value),
            None,
            None,
            (!is_load).then_some(value),
            SlowPathAddress::Staged(ADDRESS + SLOW_PATH_FRAME),
            width,
            sign,
            width.bytes() as i32,
            i32::from(sign == SignExtend::Sign),
            frame_size,
            false,
            None,
            0,
            false,
            None,
            None,
            None,
        )?;
        if is_load {
            self.emit_staged_load(PhysReg::Rax, Location::Slot(VALUE));
        }
        Ok(())
    }

    /// Emit the slow paths of all staged accesses at the tail of the function.
    pub(in super::super) fn emit_deferred_staged_accesses(&mut self) -> Result<(), LowerError> {
        for deferred in std::mem::take(&mut self.deferred_staged_accesses) {
            self.patch_rel32_to_current(deferred.miss)?;
            self.emit_staged_slow_access(deferred.access)?;
            let jump = self.code.position() + 1;
            self.code.emit_u8(0xE9);
            self.code.emit_i32(0);
            let displacement = deferred.resume as i64 - (jump as i64 + 4);
            self.code.patch_i32(jump, displacement as i32);
        }
        Ok(())
    }
}
